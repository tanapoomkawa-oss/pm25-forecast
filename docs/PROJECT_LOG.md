# Project log

Newest entries at the bottom. Each entry: what was done, decisions, and open items.

---

## 2026-12-09 · Phase 0: scope

**Decisions**
- Topic: forecast **tomorrow's daily mean PM2.5 in Chiang Mai**. We chose Chiang Mai over
  Bangkok because its burning season (Jan–Apr) gives a clear story for the results analysis.
- Metrics: RMSE (main), MAE, R². Every model must beat the "tomorrow = today" persistence baseline.
- Split: chronological train / val / test of one or two full years each, so every split
  contains a burning season (see `docs/DATA.md`).

## 2026-12-09 · Phase 1: data sources checked

**What we tried**
- Air4Thai history API: works, but only has data from 2026-10-01. Every older date we tried
  returned 0 rows, so it is too short for training. → used for **validation** only.
- Air4Thai web "Download" page: only annual PDF reports, no hourly tables.
- Open-Meteo Air Quality (CAMS): hourly PM2.5 for Chiang Mai, complete from 2022-09-01.
  → **main dataset**, 4 burning seasons.
- Open-Meteo Historical Weather: hourly weather, same location and period. → features.

**Decision:** main data = Open-Meteo (raw JSON, no API key, not Kaggle). Its PM2.5 is model
data, so we quantify how it differs from the Air4Thai sensors and report it as a limitation.

## 2026-12-09 · Phase 1: pipeline code

**Done**
- `src/download.py`: downloads the raw JSON per calendar year (Open-Meteo) and per week
  (Air4Thai), with retries. Saves files unchanged in `data/raw/`.
- `src/clean.py`: 6 cleaning steps, each counted in a report (see `docs/DATA.md`).
  Design choices:
  - interpolate only gaps of ≤ 3 h (custom function, because pandas' `limit=` would also
    partly fill long gaps)
  - Hampel spike filter with a large k (6) so real haze episodes aren't removed
  - wind averaged as a u/v vector (the mean of 350° and 10° should be 0°, not 180°)
  - a day with fewer than 18 valid hours is missing rather than a biased mean
- `src/features.py`: lag 0–6, rolling 3/7, diff, weather, target-day calendar, burning flag.
  Target = PM2.5(t+1). No future information is used in the features.
- `src/eda.py`: time series with split shading, monthly box plot, correlation heatmap,
  missing-data bar chart, model vs station validation plot.
- `tests/test_pipeline.py`: 4 tests on synthetic data in the exact Open-Meteo JSON format
  (duplicates, out-of-range, spike, short vs long gaps, wind vector, no leakage, split order).
  **All 4 pass.**
- `notebooks/01_data_pipeline.ipynb`: Colab notebook that runs all of Phase 1.

**Open items**
- [ ] Run notebook 01 in Colab to download the real data, then commit `data/raw/` and
      `results/` and paste the cleaning-report numbers here
- [ ] Check the validation numbers (CAMS vs Air4Thai bias) once real data is in
- [ ] Fill in team names in `docs/RUBRIC.md`

## 2026-12-09 · Repo on GitHub + raw data downloaded

- Pushed to `tanapoomkawa-oss/pm25-forecast` (private).
- The private repo can't be cloned in Colab without a token, so the raw data was fetched in a
  browser using the same requests as `src/download.py`, and saved as two bundles:
  - `pm25_openmeteo_raw_bundle.json`: 10 chunks (air quality + weather × 5 periods),
    2022-09-01 → 2026-11-30, 37,248 hours, **0 missing PM2.5 values**
  - `pm25_air4thai_raw_bundle.json`: stations 35t and 36t, 2026-10-01 → 2026-12-08,
    1,656 hours each (1 and 2 missing values)
- `src/unbundle.py` splits a bundle back into the per-chunk files in `data/raw/`.

## 2026-12-09 · Phase 2: baseline code

- `src/metrics.py`: RMSE / MAE / R², also split into burning season vs other months.
  Every run is appended to `results/experiments.csv`.
- `src/baselines.py`:
  1. persistence (tomorrow = today)
  2. seasonal curve fit (3 sine/cosine harmonics of day-of-year, `scipy.optimize.curve_fit`)
  3. Decision Tree, grid search on val over max_depth × min_samples_leaf (32 settings)
  4. Random Forest, grid search on val over n_estimators × max_depth × min_samples_leaf (24 settings)
  - ablation: the tree models again with PM2.5-only features (no weather)
  - saves tuning tables, test predictions and feature importances to `results/`
- Smoke test on synthetic data: runs end to end. (Synthetic numbers aren't results and aren't kept.)
