"""Freight rate model: cleaning, feature engineering, trend estimation and XGBoost fit.

Model summary
-------------
target   : log(posted_rate) minus a damped linear time trend (0.5 * beta * years since 2025-01-01)
learner  : XGBoost regressor (squared error on the log scale), averaged over seeds
features : distance, equipment, |weight| (+cap / missing flags), pickup & delivery
           coordinates, great-circle distance, load-level market_index / quote_signal
           and their same-day averages across all loads.
predict  : exp(tree prediction + 0.5 * beta * t)

The trend is added back explicitly because tree models cannot extrapolate in time,
and the validation period (Nov-Dec 2025) lies entirely after the training period.
It is damped by half: in every backtest fold the no-trend model is biased low and the
full-trend model is biased high, and the half-trend model has the best score in all folds.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import xgboost as xgb

T0 = pd.Timestamp("2025-01-01")
WEIGHT_CAP = 47_500.0
EQUIPMENT = {"Dry Van": 0, "Reefer": 1, "Flatbed": 2}
FEATURES = [
    "distance", "weight", "weight_cap", "weight_missing", "equipment",
    "pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon", "gc_miles",
    "market_index", "market_index_missing", "day_market_index",
    "quote_signal", "day_quote_signal",
]
STATIC_FEATURES = [
    "distance", "weight", "weight_cap", "weight_missing", "equipment",
    "pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon", "gc_miles",
]
XGB_PARAMS = dict(
    n_estimators=2000, learning_rate=0.03, max_depth=8, subsample=0.8,
    colsample_bytree=0.8, min_child_weight=5, tree_method="hist", n_jobs=-1,
)
# A label is treated as corrupted if it is more than 40% away from an
# out-of-fold prediction (clean residuals have ~1.7% standard deviation).
OUTLIER_LOG_THRESHOLD = np.log(1.4)


# --------------------------------------------------------------------------- data
def load_csv(path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["date"] = pd.to_datetime(df["date"])
    for col in ("pickup", "delivery", "equipment"):
        if col in df:
            df[col] = df[col].astype(str).str.strip()
    return df


def years_since_start(dates: pd.Series) -> np.ndarray:
    return ((pd.to_datetime(dates) - T0).dt.days / 365.0).to_numpy()


def haversine_miles(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 3958.8 * 2 * np.arcsin(np.sqrt(a))


@dataclass
class DailyMarket:
    """Same-day averages of the market signals across every load (labels never used).

    market_index and quote_signal are noisy per-load readings of a daily market level;
    averaging the ~150-200 loads of each day recovers that level far more precisely.
    """

    market_index: pd.Series
    quote_signal: pd.Series

    @classmethod
    def from_frames(cls, *frames: pd.DataFrame) -> "DailyMarket":
        allf = pd.concat([f[["date", "market_index", "quote_signal"]] for f in frames])
        daily = allf.groupby("date")[["market_index", "quote_signal"]].mean()
        full = pd.date_range(daily.index.min(), daily.index.max(), freq="D")
        daily = daily.reindex(full).interpolate().ffill().bfill()
        return cls(daily["market_index"], daily["quote_signal"])

    def lookup(self, dates: pd.Series, which: str) -> np.ndarray:
        s = getattr(self, which)
        idx = s.index.get_indexer(pd.to_datetime(dates), method="nearest")
        return s.to_numpy()[idx]


def city_coordinates(*frames: pd.DataFrame) -> pd.DataFrame:
    """City -> (lat, lon) table; each city has a single coordinate pair in the data."""
    parts = []
    for f in frames:
        for end in ("pickup", "delivery"):
            parts.append(f[[end, f"{end}_lat", f"{end}_lon"]].set_axis(["city", "lat", "lon"], axis=1))
    return pd.concat(parts).groupby("city")[["lat", "lon"]].first()


def build_features(df: pd.DataFrame, market: DailyMarket) -> pd.DataFrame:
    X = pd.DataFrame(index=df.index)
    X["distance"] = df["distance"].astype(float)
    weight = df["weight"].astype(float)
    # Negative weights carry the same rate profile as positive ones -> sign error.
    X["weight"] = weight.abs()
    X["weight_cap"] = (X["weight"] >= WEIGHT_CAP).astype(int)
    X["weight_missing"] = weight.isna().astype(int)  # XGBoost handles the NaN natively
    X["equipment"] = df["equipment"].map(EQUIPMENT).astype(float)
    for col in ("pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon"):
        X[col] = df[col].astype(float)
    X["gc_miles"] = haversine_miles(df.pickup_lat, df.pickup_lon, df.delivery_lat, df.delivery_lon)
    day_mi = market.lookup(df["date"], "market_index")
    X["market_index_missing"] = df["market_index"].isna().astype(int)
    X["market_index"] = df["market_index"].fillna(pd.Series(day_mi, index=df.index))
    X["day_market_index"] = day_mi
    day_qs = market.lookup(df["date"], "quote_signal")
    X["quote_signal"] = df["quote_signal"].astype(float).fillna(pd.Series(day_qs, index=df.index))
    X["day_quote_signal"] = day_qs
    X = X[FEATURES]
    # Only weight may be missing (handled natively); anything else would silently
    # send rows down XGBoost's 'missing' branch, a path never seen in training.
    unexpected = X.drop(columns=["weight"]).isna().sum()
    assert not unexpected.any(), f"unexpected missing features: {unexpected[unexpected > 0].to_dict()}"
    return X


# ------------------------------------------------------------------ data quality
def flag_corrupted_labels(df: pd.DataFrame, X: pd.DataFrame, n_folds: int = 5, seed: int = 0) -> np.ndarray:
    """Return a boolean mask of rows whose posted_rate looks corrupted.

    Out-of-fold predictions from a model fitted on plausible rate-per-mile rows are
    compared with each label; labels > 40% away are flagged. Corrupted labels in this
    data sit at 0.17-0.6x or 2-5.5x the expected rate, so the split is unambiguous.
    """
    y = np.log(df["posted_rate"].to_numpy())
    rpm = df["posted_rate"].to_numpy() / df["distance"].to_numpy()
    plausible = (rpm > 1.5) & (rpm < 4.0)
    folds = np.random.default_rng(seed).integers(0, n_folds, len(df))
    oof = np.zeros(len(df))
    for k in range(n_folds):
        fit = (folds != k) & plausible
        m = xgb.XGBRegressor(n_estimators=600, learning_rate=0.05, max_depth=6, subsample=0.8,
                             tree_method="hist", n_jobs=-1, random_state=seed)
        m.fit(X[fit], y[fit])
        oof[folds == k] = m.predict(X[folds == k])
    return np.abs(y - oof) > OUTLIER_LOG_THRESHOLD


# ------------------------------------------------------------------------- trend
def estimate_trend(df: pd.DataFrame, X: pd.DataFrame, n_iter: int = 3, seed: int = 0) -> dict:
    """Estimate the linear time trend in log rates, separated from market moves.

    1. Back-fit  log(rate) = static_tree(lane, equipment, weight) + day_effect[date].
    2. Regress the day effects on log(day market_index), log(day quote_signal) and t.
    The coefficient on t is the trend that tree models cannot extrapolate.
    """
    y = pd.Series(np.log(df["posted_rate"].to_numpy()), index=df.index)
    Xs = X[STATIC_FEATURES]
    offset = np.zeros(len(df))
    for _ in range(n_iter):
        m = xgb.XGBRegressor(n_estimators=400, learning_rate=0.05, max_depth=6, subsample=0.8,
                             tree_method="hist", n_jobs=-1, random_state=seed)
        m.fit(Xs, y - offset)
        day_effect = (y - m.predict(Xs)).groupby(df["date"]).mean()
        offset = df["date"].map(day_effect).to_numpy()
    first = X.groupby(df["date"])[["day_market_index", "day_quote_signal"]].first().loc[day_effect.index]
    t = years_since_start(pd.Series(day_effect.index))
    A = np.column_stack([np.ones(len(t)), np.log(first.day_market_index), np.log(first.day_quote_signal), t])
    coef, *_ = np.linalg.lstsq(A, day_effect.to_numpy(), rcond=None)
    fitted = A @ coef
    r2 = 1 - np.var(day_effect.to_numpy() - fitted) / np.var(day_effect.to_numpy())
    return {
        "beta_per_year": float(coef[3]),
        "coef_log_day_market_index": float(coef[1]),
        "coef_log_day_quote_signal": float(coef[2]),
        "day_effect_r2": float(r2),
        "day_effects": day_effect,
        "day_effect_fitted": pd.Series(fitted, index=day_effect.index),
    }


# ------------------------------------------------------------------------- model
@dataclass
class FreightRateModel:
    detrend: bool = True
    trend_damping: float = 0.5   # 1.0 = full linear extrapolation, 0.0 = no trend
    seeds: tuple = (0, 1, 2)
    params: dict = field(default_factory=lambda: dict(XGB_PARAMS))
    beta: float = 0.0          # trend actually applied (damped)
    beta_raw: float = 0.0      # estimated trend before damping
    models: list = field(default_factory=list)
    trend_info: dict = field(default_factory=dict)

    def fit(self, df: pd.DataFrame, X: pd.DataFrame) -> "FreightRateModel":
        y = np.log(df["posted_rate"].to_numpy())
        if self.detrend:
            self.trend_info = estimate_trend(df, X)
            self.beta_raw = self.trend_info["beta_per_year"]
            self.beta = self.trend_damping * self.beta_raw
        target = y - self.beta * years_since_start(df["date"])
        self.models = []
        for seed in self.seeds:
            m = xgb.XGBRegressor(**self.params, random_state=seed)
            m.fit(X, target)
            self.models.append(m)
        return self

    def predict(self, df: pd.DataFrame, X: pd.DataFrame) -> np.ndarray:
        log_pred = np.mean([m.predict(X) for m in self.models], axis=0)
        return np.exp(log_pred + self.beta * years_since_start(df["date"]))

    def feature_importance(self) -> pd.Series:
        imp = [pd.Series(m.get_booster().get_score(importance_type="gain")) for m in self.models]
        return pd.concat(imp, axis=1).mean(axis=1).reindex(FEATURES).fillna(0).sort_values(ascending=False)


# ----------------------------------------------------------------------- metrics
def regression_metrics(actual, pred) -> dict:
    actual, pred = np.asarray(actual, float), np.asarray(pred, float)
    ape = np.abs(pred - actual) / actual
    return {
        "n": int(len(actual)),
        "MAE": float(np.mean(np.abs(pred - actual))),
        "RMSE": float(np.sqrt(np.mean((pred - actual) ** 2))),
        "MAPE_pct": float(np.mean(ape) * 100),
        "MedianAPE_pct": float(np.median(ape) * 100),
        "bias_pct": float(np.mean(np.log(pred / actual)) * 100),
        "R2": float(1 - np.sum((pred - actual) ** 2) / np.sum((actual - actual.mean()) ** 2)),
    }
