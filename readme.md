# Freight Rate Prediction

Predicts `posted_rate` for 12,000 freight loads in Nov-Dec 2025 from 48,000 labelled loads in Jan-Oct 2025.

**Result (time-based holdout, train Jan-Aug, predict Sep-Oct):** MAPE 1.48%, MAE $33, RMSE $47.
The rate-per-mile baseline scores MAPE 3.82%. The final model is also the best variant in all three backtest folds. Full write-up: [`reports/report.docx`](reports/report.docx).

## Approach in brief

| Step | What | Why |
|---|---|---|
| Data quality | 677 corrupted labels (0.2-0.6x or 2-5.5x the true rate) flagged out-of-fold and dropped (the same rows as a $1.50-$4.00 rate-per-mile rule); negative weights → absolute value; weight cap and missing flags; missing `market_index` filled with the same-day average | Corrupted labels would pull the fit toward impossible rates |
| Features | distance, great-circle miles, pickup/delivery lat/lon, equipment, weight, load-level and **same-day average** `market_index` / `quote_signal` | Coordinates handle the 8 cities that appear only in validation; daily averages recover the daily market level from noisy per-load readings |
| Trend | Rates rise ~8.6%/yr beyond what the market signals explain. **Half** of that trend is removed from the log target before fitting and added back at prediction time | Trees cannot extrapolate in time. With no trend the model is biased low in every fold; with the full trend it is biased high in every fold; half the trend scores best in all three |
| Model | XGBoost on log rate, 2,000 trees, depth 8, averaged over 3 seeds | Smooth, interacting non-linear effects; seed averaging for stability |
| Validation | Rolling-origin backtest (train on all earlier months, predict the next 2), plus an unseen-city stress test; random K-fold reported only as an optimistic contrast | Mirrors the real task: 10 months of history, then 2 months ahead |

## Project layout

```
freight_model.py      cleaning, features, outlier filter, trend estimate, model class, metrics
train.py              EDA -> label filter -> backtests -> final fit -> predictions + figures
make_report.py        builds reports/report.docx (2 pages) from metrics.json and the December chart
score.py              provided scorer (unchanged)
data/                 inputs; december_chart_inputs.csv gets filled in by train.py
validation_predictions.csv     final submission file (load_id,predicted_rate)
reports/              report.docx, metrics.json, figures/
scorer_results/       candidate_december.png produced by score.py
```

## Run

Python 3.10+.

```bash
python -m pip install -r requirements.txt        # or use an existing env with pandas, numpy, matplotlib, xgboost

python train.py                                  # ~5 min on a laptop CPU (add --fast for ~1 min)
python score.py --predictions validation_predictions.csv --december-predictions data/december_chart_inputs.csv
python make_report.py                            # optional: rebuild reports/report.docx (needs python-docx)
```

`train.py` writes `validation_predictions.csv` and fills `data/december_chart_inputs.csv`. It also writes
`reports/metrics.json` (every number in the report) and `reports/figures/`. `score.py` validates both
prediction files and creates `scorer_results/candidate_december.png`. All randomness is seeded.

## Assessment instructions (original)

1. Train and validate your model using `data/train_test.csv`.
2. Predict every load in `data/validation.csv`. Each load has a unique `load_id`.
3. Fill the matching `predicted_rate` values in `data/validation_predictions_template.csv` and save it as `validation_predictions.csv`.
4. Predict every row in `data/december_chart_inputs.csv` by filling its `predicted_rate` column.
5. Run the scorer, which validates both files and creates `scorer_results/candidate_december.png`.
