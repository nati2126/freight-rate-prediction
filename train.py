"""End-to-end pipeline: EDA -> data-quality checks -> backtests -> final model -> predictions.

Usage:
    python train.py                 # full run (~5-10 min on a laptop CPU)
    python train.py --fast          # single seed, fewer backtest variants

Outputs:
    validation_predictions.csv          load_id,predicted_rate for the 12,000 validation loads
    data/december_chart_inputs.csv      predicted_rate filled for the 31 fixed December rows
    reports/metrics.json                all validation numbers used in the report
    reports/figures/*.png               figures used in the report
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from freight_model import (
    DailyMarket, FreightRateModel, build_features, city_coordinates, flag_corrupted_labels,
    load_csv, regression_metrics,
)

DATA = Path("data")
REPORTS = Path("reports")
FIG = REPORTS / "figures"
# Rolling-origin backtest: every fold trains only on the past and predicts the next
# two months, mirroring the real task (Jan-Oct history -> Nov-Dec predictions).
FOLDS = [("2025-09-01", "2025-11-01"), ("2025-07-01", "2025-09-01"), ("2025-05-01", "2025-07-01")]
PRIMARY = FOLDS[0]
NO_TREND, FULL_TREND, FINAL = "XGBoost, no trend", "XGBoost, full linear trend", "XGBoost, damped trend (final)"


def naive_baseline(train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
    """Median rate-per-mile by equipment x distance band, times distance."""
    bands = [0, 250, 500, 1000, 1500, 2000, 5000]
    key = lambda d: d["equipment"] + "|" + pd.cut(d["distance"], bands).astype(str)
    rpm = (train["posted_rate"] / train["distance"]).groupby(key(train)).median()
    return key(test).map(rpm).fillna(rpm.median()).to_numpy() * test["distance"].to_numpy()


def eda(train: pd.DataFrame, val: pd.DataFrame, corrupted: np.ndarray) -> dict:
    rpm = train["posted_rate"] / train["distance"]
    new_cities = sorted((set(val.pickup) | set(val.delivery)) - (set(train.pickup) | set(train.delivery)))
    touches_new = val.pickup.isin(new_cities) | val.delivery.isin(new_cities)
    return {
        "train_rows": len(train), "validation_rows": len(val),
        "train_dates": [str(train.date.min().date()), str(train.date.max().date())],
        "validation_dates": [str(val.date.min().date()), str(val.date.max().date())],
        "missing_weight": {"train": int(train.weight.isna().sum()), "validation": int(val.weight.isna().sum())},
        "missing_market_index": {"train": int(train.market_index.isna().sum()), "validation": int(val.market_index.isna().sum())},
        "negative_weight": {"train": int((train.weight < 0).sum()), "validation": int((val.weight < 0).sum())},
        "weight_at_cap_47500": {"train": int((train.weight.abs() == 47500).sum()), "validation": int((val.weight.abs() == 47500).sum())},
        "distance_floor_70": int((train.distance == 70).sum()),
        "corrupted_labels": int(corrupted.sum()),
        "corrupted_equals_rpm_rule_1p5_4": bool((corrupted == ~rpm.between(1.5, 4.0, inclusive="neither").to_numpy()).all()),
        "corrupted_low": int((corrupted & (rpm < 1.5)).sum()),
        "corrupted_high": int((corrupted & (rpm >= 1.5)).sum()),
        "rpm_clean_p01_p99": [float(rpm[~corrupted].quantile(.01)), float(rpm[~corrupted].quantile(.99))],
        "rpm_by_equipment": (rpm[~corrupted].groupby(train.equipment[~corrupted]).median()).round(3).to_dict(),
        "cities_train": int(len(set(train.pickup) | set(train.delivery))),
        "unseen_cities_in_validation": new_cities,
        "validation_rows_touching_unseen_city": int(touches_new.sum()),
        "duplicate_load_ids": int(train.load_id.duplicated().sum()),
    }


def backtest(train, X, clean, fast: bool) -> dict:
    seeds = (0,)
    out = {"folds": [], "random_kfold": None, "unseen_city": None}
    primary_detail = None
    for start, end in FOLDS:
        past = (train.date < start).to_numpy()
        hold = ((train.date >= start) & (train.date < end)).to_numpy()
        fit_mask, hold_clean = past & clean, hold & clean
        a = train.posted_rate.to_numpy()
        fold = {"train_period": f"2025-01-01 to {pd.Timestamp(start) - pd.Timedelta(days=1):%Y-%m-%d}",
                "holdout_period": f"{start} to {pd.Timestamp(end) - pd.Timedelta(days=1):%Y-%m-%d}",
                "n_train": int(fit_mask.sum()), "models": {}}
        fold["models"]["Naive rate-per-mile baseline"] = regression_metrics(
            a[hold_clean], naive_baseline(train[fit_mask], train[hold_clean]))
        variants = [(NO_TREND, False, 0.0), (FULL_TREND, True, 1.0), (FINAL, True, 0.5)]
        if fast and (start, end) != PRIMARY:
            variants = variants[-1:]
        for name, detrend, damping in variants:
            m = FreightRateModel(detrend=detrend, trend_damping=damping, seeds=seeds).fit(train[fit_mask], X[fit_mask])
            p_all = m.predict(train[hold], X[hold])
            p_clean = p_all[clean[hold]]
            fold["models"][name] = regression_metrics(a[hold_clean], p_clean)
            if detrend:
                fold["models"][name]["trend_beta_applied"] = m.beta
                fold["models"][name]["trend_beta_estimated"] = m.beta_raw
            if name == FINAL:
                fold["final_model_on_all_labels_incl_corrupted"] = regression_metrics(a[hold], p_all)
                if (start, end) == PRIMARY:
                    out["permutation_importance"] = permutation_importance(
                        m, train[hold_clean], X[hold_clean], a[hold_clean])
                    primary_detail = pd.DataFrame({"date": train.date[hold_clean].to_numpy(),
                                                   "actual": a[hold_clean], "pred": p_clean,
                                                   "equipment": train.equipment[hold_clean].to_numpy()})
        out["folds"].append(fold)
        print(f"  fold {fold['holdout_period']}: " + ", ".join(
            f"{k}: MAPE {v['MAPE_pct']:.2f}%" for k, v in fold["models"].items()))

    # Random K-fold, for contrast only: shuffled splits put loads from the same day
    # (same market conditions) on both sides and hide the time-extrapolation problem.
    rng = np.random.default_rng(42)
    k = rng.integers(0, 5, len(train))
    preds = np.full(len(train), np.nan)
    for i in range(5):
        fit_mask, hold = (k != i) & clean, (k == i) & clean
        m = FreightRateModel(detrend=True, seeds=seeds).fit(train[fit_mask], X[fit_mask])
        preds[hold] = m.predict(train[hold], X[hold])
        if fast:
            break
    ok = ~np.isnan(preds)
    out["random_kfold"] = regression_metrics(train.posted_rate.to_numpy()[ok], preds[ok])
    print(f"  random k-fold (optimistic): MAPE {out['random_kfold']['MAPE_pct']:.2f}%")

    # Unseen-city stress test: 8 cities removed from training entirely (validation has 8 new cities).
    start, end = PRIMARY
    cities = sorted(set(train.pickup))
    held_cities = list(np.random.default_rng(0).choice(cities, 8, replace=False))
    touch = (train.pickup.isin(held_cities) | train.delivery.isin(held_cities)).to_numpy()
    past = (train.date < start).to_numpy() & clean & ~touch
    hold = ((train.date >= start) & (train.date < end)).to_numpy() & clean
    m = FreightRateModel(detrend=True, seeds=seeds).fit(train[past], X[past])
    p = m.predict(train[hold], X[hold])
    a = train.posted_rate.to_numpy()[hold]
    t = touch[hold]
    out["unseen_city"] = {"held_out_cities": held_cities,
                          "lanes_with_unseen_city": regression_metrics(a[t], p[t]),
                          "lanes_with_seen_cities": regression_metrics(a[~t], p[~t])}
    print(f"  unseen-city lanes MAPE {out['unseen_city']['lanes_with_unseen_city']['MAPE_pct']:.2f}% "
          f"vs seen {out['unseen_city']['lanes_with_seen_cities']['MAPE_pct']:.2f}%")
    return out, primary_detail


def permutation_importance(model, df, X, actual, seed=0) -> dict:
    """Increase in holdout MAPE (percentage points) when one feature is shuffled."""
    rng = np.random.default_rng(seed)
    base = regression_metrics(actual, model.predict(df, X))["MAPE_pct"]
    out = {}
    for col in X.columns:
        Xp = X.copy()
        Xp[col] = rng.permutation(Xp[col].to_numpy())
        out[col] = regression_metrics(actual, model.predict(df, Xp))["MAPE_pct"] - base
    return dict(sorted(out.items(), key=lambda kv: -kv[1]))


def december_frame(dec: pd.DataFrame, coords: pd.DataFrame, market: DailyMarket) -> pd.DataFrame:
    """Expand the 7-column December inputs into the model's input schema.

    market_index and quote_signal are not given; both are set to that day's average across
    all loads of that date (the validation loads, for December).
    """
    d = dec.copy()
    d["date"] = pd.to_datetime(d["date"])
    for end in ("pickup", "delivery"):
        d[f"{end}_lat"] = d[end].map(coords["lat"])
        d[f"{end}_lon"] = d[end].map(coords["lon"])
    d["market_index"] = market.lookup(d["date"], "market_index")
    d["quote_signal"] = market.lookup(d["date"], "quote_signal")
    return d


def make_figures(train, corrupted, trend_info, detail, importance, dec_pred):
    FIG.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "font.size": 9})
    teal, orange, grey = "#064A56", "#D9822B", "#9DAFB3"
    rpm = train.posted_rate / train.distance

    # 1. Label quality: rate vs distance, corrupted labels highlighted
    fig, ax = plt.subplots(figsize=(7.5, 3.6), dpi=160)
    ax.scatter(train.distance[~corrupted], train.posted_rate[~corrupted], s=1, alpha=.15, color=teal, label="kept")
    ax.scatter(train.distance[corrupted], train.posted_rate[corrupted], s=6, alpha=.8, color=orange,
               label=f"flagged as corrupted ({corrupted.sum()})")
    ax.set_yscale("log"); ax.set_xlabel("Distance (miles)"); ax.set_ylabel("Posted rate ($, log scale)")
    ax.set_title("Posted rate vs distance: corrupted labels sit at 0.2-0.6x or 2-5.5x the expected rate", loc="left")
    ax.legend(markerscale=4, frameon=False)
    fig.tight_layout(); fig.savefig(FIG / "label_quality.png"); plt.close(fig)

    # 2. Market and trend: daily rate effect vs market index, with linear trend
    de, fitted = trend_info["day_effects"], trend_info["day_effect_fitted"]
    day_mi = train.groupby("date").market_index.mean()
    fig, ax = plt.subplots(figsize=(7.5, 3.4), dpi=160)
    ax.plot(de.index, de.rolling(7, center=True, min_periods=1).mean(), color=teal, lw=1.8,
            label="Daily rate level (7-day avg, from data)")
    ax.plot(fitted.index, fitted.rolling(7, center=True, min_periods=1).mean(), color=orange, lw=1.4, ls="--",
            label=f"Explained by market index + quote signal + trend (R² {trend_info['day_effect_r2']:.2f})")
    ax.set_ylabel("Log-rate day effect")
    ax2 = ax.twinx(); ax2.plot(day_mi.index, day_mi.rolling(7, center=True, min_periods=1).mean(), color=grey, lw=1)
    ax2.set_ylabel("Market index (grey)", color=grey); ax2.spines["right"].set_visible(True)
    ax.set_title(f"Day-level rate moves track the market index plus a "
                 f"{(np.exp(trend_info['beta_per_year']) - 1) * 100:.1f}%/yr trend",
                 loc="left")
    ax.legend(frameon=False, loc="upper left", fontsize=7.5)
    fig.tight_layout(); fig.savefig(FIG / "market_trend.png"); plt.close(fig)

    # 3. Primary holdout: predicted vs actual, and daily bias
    fig, axes = plt.subplots(1, 2, figsize=(7.5, 3.3), dpi=160)
    ax = axes[0]
    ax.scatter(detail.actual, detail.pred, s=1.5, alpha=.25, color=teal)
    lim = [0, detail.actual.quantile(.995)]
    ax.plot(lim, lim, color=orange, lw=1); ax.set_xlim(lim); ax.set_ylim(lim)
    ax.set_xlabel("Actual rate ($)"); ax.set_ylabel("Predicted rate ($)"); ax.set_title("Sep-Oct holdout", loc="left")
    ax = axes[1]
    err = (np.log(detail.pred / detail.actual) * 100).groupby(detail.date).mean()
    ax.bar(err.index, err.values, color=teal, width=.9); ax.axhline(0, color="black", lw=.6)
    ax.set_ylabel("Mean error per day (%)"); ax.set_title("Daily bias on holdout", loc="left")
    ax.tick_params(axis="x", rotation=35)
    fig.tight_layout(); fig.savefig(FIG / "holdout.png"); plt.close(fig)

    # 4. Permutation importance on the primary holdout (log scale: effects span 3 orders of magnitude)
    fig, ax = plt.subplots(figsize=(7.5, 3.4), dpi=160)
    imp = pd.Series(importance).clip(lower=1e-3).sort_values()
    ax.barh(imp.index, imp.values, color=teal)
    ax.set_xscale("log")
    for i, v in enumerate(imp.values):
        ax.text(v * 1.08, i, f"+{v:.2f}" if v >= 0.01 else "<0.01", va="center", fontsize=7, color="#455A60")
    ax.set_xlabel("Increase in holdout MAPE when feature is shuffled (percentage points, log scale)")
    ax.set_title("Permutation importance, Sep-Oct holdout", loc="left")
    fig.tight_layout(); fig.savefig(FIG / "feature_importance.png"); plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fast", action="store_true", help="single seed and fewer backtest variants")
    args = ap.parse_args()
    REPORTS.mkdir(exist_ok=True)

    train = load_csv(DATA / "train_test.csv")
    val = load_csv(DATA / "validation.csv")
    template = pd.read_csv(DATA / "validation_predictions_template.csv")
    dec_raw = pd.read_csv(DATA / "december_chart_inputs.csv")
    market = DailyMarket.from_frames(train, val)
    X = build_features(train, market)

    print("1/4 Flagging corrupted labels (out-of-fold)")
    corrupted = flag_corrupted_labels(train, X)
    clean = ~corrupted
    summary = eda(train, val, corrupted)
    print(f"  flagged {corrupted.sum()} of {len(train)} labels")

    print("2/4 Time-based backtests")
    bt, detail = backtest(train, X, clean, args.fast)

    print("3/4 Fitting final model on all clean Jan-Oct data")
    seeds = (0,) if args.fast else (0, 1, 2)
    final = FreightRateModel(detrend=True, seeds=seeds).fit(train[clean], X[clean])
    print(f"  trend beta estimated {final.beta_raw:.4f}, applied {final.beta:.4f} log/yr; day-effect R2 = {final.trend_info['day_effect_r2']:.3f}")

    print("4/4 Predicting validation + December")
    Xv = build_features(val, market)
    val_pred = pd.Series(final.predict(val, Xv), index=val.load_id)
    out = template[["load_id"]].copy()
    out["predicted_rate"] = out.load_id.map(val_pred).round(2)
    assert out.predicted_rate.notna().all() and (out.predicted_rate > 0).all()
    out.to_csv("validation_predictions.csv", index=False)

    dec = december_frame(dec_raw[[c for c in dec_raw.columns if c != "predicted_rate"]],
                         city_coordinates(train, val), market)
    dec_pred = final.predict(dec, build_features(dec, market))
    dec_out = dec_raw.copy()
    dec_out["predicted_rate"] = np.round(dec_pred, 2)
    dec_out.to_csv(DATA / "december_chart_inputs.csv", index=False)

    no_trend = FreightRateModel(detrend=False, seeds=(0,)).fit(train[clean], X[clean])
    shift = pd.Series(np.log(val_pred.to_numpy() / no_trend.predict(val, Xv)) * 100, index=val.index)
    trend_effect = shift.groupby(val.date.dt.strftime("%Y-%m")).mean().round(2).to_dict()
    full = FreightRateModel(detrend=True, trend_damping=1.0, seeds=(0,)).fit(train[clean], X[clean])
    shift_full = pd.Series(np.log(full.predict(val, Xv) / no_trend.predict(val, Xv)) * 100, index=val.index)
    trend_effect_full = shift_full.groupby(val.date.dt.strftime("%Y-%m")).mean().round(2).to_dict()
    print(f"  final vs no-trend on validation (%): {trend_effect}; full trend would be {trend_effect_full}")

    importance = final.feature_importance()
    make_figures(train, corrupted, final.trend_info, detail, bt["permutation_importance"], dec_pred)
    metrics = {
        "eda": summary,
        "backtest": bt,
        "final_model": {
            "train_rows_used": int(clean.sum()),
            "trend_beta_estimated_per_year": final.beta_raw,
            "trend_pct_per_year_estimated": float((np.exp(final.beta_raw) - 1) * 100),
            "trend_damping": final.trend_damping,
            "trend_beta_applied_per_year": final.beta,
            "validation_pct_above_no_trend_model": trend_effect,
            "validation_pct_above_no_trend_model_if_full_trend": trend_effect_full,
            "day_effect_r2": final.trend_info["day_effect_r2"],
            "coef_log_day_market_index": final.trend_info["coef_log_day_market_index"],
            "coef_log_day_quote_signal": final.trend_info["coef_log_day_quote_signal"],
            "seeds": list(seeds),
            "params": final.params,
            "feature_importance_gain_share": (importance / importance.sum()).round(4).to_dict(),
        },
        "validation_predictions": {"n": len(out), "mean": float(out.predicted_rate.mean()),
                                   "min": float(out.predicted_rate.min()), "max": float(out.predicted_rate.max())},
        "december": {"min": float(dec_pred.min()), "max": float(dec_pred.max()), "mean": float(dec_pred.mean())},
    }
    (REPORTS / "metrics.json").write_text(json.dumps(metrics, indent=2, default=str))
    print("Done. Wrote validation_predictions.csv, data/december_chart_inputs.csv, reports/")


if __name__ == "__main__":
    main()
