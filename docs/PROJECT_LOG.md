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

## 2026-12-09 · Phase 1 run on REAL data

Only the Open-Meteo bundle reached the workspace. The Air4Thai bundle didn't land in Downloads
(Chrome probably blocked the second automatic download), so **validation is still to do**.

Cleaning report (`results/cleaning_report.json`):

| Step | Count |
|---|---|
| raw hourly rows | 37,248 (2022-09-01 → 2026-11-30) |
| duplicate timestamps | 0 |
| missing hours (grid gaps) | 0 |
| out-of-range PM2.5 | 0 |
| single-hour spikes removed (Hampel) | 116 (0.3 %) |
| short gaps (≤ 3 h) filled | 73 |
| hours still missing | 43 |
| days | 1,552; none dropped for < 18 valid hours |
| rows per split | train 725 · val 365 · test 365 |

**Checks**
- The spikes look like model artefacts: one hour jumps far above both neighbours, e.g.
  2023-03-30 18:00 = 121 while the hours around it are 64–86. The highest raw hour (149.5,
  2026-04-17) was kept, so real peaks survive the filter.
- Daily PM2.5: mean 21.7, max 99.4 µg/m³; 127 days are above the Thai standard (37.5).
- Yearly peaks: 2023 = 68.5, 2024 = 47.5, 2025 = 91.2, 2026 = 99.4. **The test year has
  higher peaks than anything in training.** This matters for the tree models (see below).
- One odd day: late Dec 2022 has a daily mean of 0.7. Kept for now; it's a possible model artefact.

## 2026-12-09 · Phase 2 results on REAL data (test year Sep 2025 → Aug 2026)

| Model | RMSE | MAE | R² | RMSE burning | RMSE other |
|---|---|---|---|---|---|
| **random_forest_delta** | **6.03** | **4.01** | **0.829** | **8.64** | 4.20 |
| decision_tree_delta | 6.28 | 4.25 | 0.814 | 8.90 | 4.48 |
| persistence (tomorrow = today) | 6.49 | 4.42 | 0.802 | 9.17 | 4.64 |
| random_forest | 6.49 | 4.23 | 0.801 | 9.58 | 4.23 |
| random_forest_pm25_only | 6.53 | 4.25 | 0.799 | 9.57 | 4.33 |
| decision_tree_pm25_only | 6.64 | 4.43 | 0.793 | 9.46 | 4.67 |
| decision_tree | 7.81 | 4.91 | 0.713 | 11.91 | 4.62 |
| curve_fit_seasonal | 10.08 | 6.52 | 0.521 | 15.89 | 5.28 |

**Findings (for the analysis section)**
1. **Persistence is hard to beat.** Tomorrow's PM2.5 is mostly today's PM2.5
   (`pm25_lag0` has 80–84 % of the tree importance).
2. **Trees can't extrapolate.** A tree predicts averages of training targets, so it can't
   go above the training maximum (68.5). On the 2026 test peaks (~99) the plain forest stops
   at ~56: see `results/figures/07_test_burning_zoom.png`. On the top 5 % of days its RMSE is
   19.6, against 15.6 for persistence.
3. **Fix: predict the change, not the level.** Training on (tomorrow − today) and adding
   today back removes the cap (max prediction 93). It is the best model so far: 7 % lower
   RMSE than persistence and 6 % lower in the burning season. This counts for the
   "add other techniques to improve" rubric row.
4. **Weather helps only a little** for the plain forest (6.49 vs 6.53 without weather).
   We'll check this again with the LSTM.
5. **The seasonal curve alone is weak** (R² 0.52). Season sets the level, but not day-to-day changes.
6. **All models lag one day behind sudden jumps** (see the zoom plot). The LSTM and CNN-LSTM
   should be judged on whether they reduce this lag.

**Next:** Phase 3, LSTM + tuning. Retry the Air4Thai download for validation.

## 2026-12-09 · Handoff to Claude Code
- Added `CLAUDE.md` with the current state, commands, repo rules and the Phase 3 plan, so work
  can continue in Claude Code from a local clone.

## 2026-12-09 · Local setup check (Claude Code)

- Fresh clone, `pip install -r requirements.txt` + TensorFlow 2.22 (CPU, Windows, Python 3.13,
  scikit-learn 1.9.1). `pytest`: **4/4 pass**.
- `build_dataset` + `baselines` reproduce the reference numbers: **random_forest_delta test RMSE
  6.031, persistence 6.488** (same as the Phase 2 table).
- Only difference: plain `random_forest` gave 6.47 instead of 6.49. On val, several settings tie
  within 0.03 RMSE, and the newer scikit-learn picked a different one (100 trees, no depth limit).
  Neither reference model changes, so the committed Phase 2 outputs are kept as they were.
- Fixed a bug: `baselines.py` called `plots()` before it was defined, so the script crashed
  after `main()`. The function now comes before the `__main__` block.

## 2026-12-09 · Air4Thai validation (Phase 1 open item closed)

**Done**
- Ran only `download_air4thai()`: stations 35t and 36t, 2026-09-24 → 2026-12-08, 1,656 hourly
  rows each. The API has nothing before 2026-10-01, which matches what we found earlier.
- Air4Thai's HTTPS certificate chain is incomplete, so Python's default `certifi` check failed.
  `download.py` now uses `truststore` (the OS certificate store) when it is installed.
  Verification stays **on**.
- Reran `build_dataset` → `results/validation_air4thai.json`, figures `05_validation_35t.png`
  and `05_validation_36t.png`.

**Results** (daily means, 61 overlap days 2026-10-01 → 2026-11-30; our Open-Meteo data ends 11-30)

| | 35t | 36t |
|---|---|---|
| station mean (µg/m³) | 17.36 | 13.40 |
| CAMS mean | 15.15 | 15.15 |
| bias (CAMS − station) | **−2.20** | **+1.75** |
| MAE | 4.02 | 4.31 |
| correlation | **0.29** | **0.13** |

**Checks**
- The two stations agree with each other: r = 0.79 daily, 0.90 for weekly means. So the low r is
  not just sensor noise. CAMS does not track the real day-to-day changes in this period
  (weekly r is −0.04 and −0.30).
- This is a quiet, low-pollution period (station daily range 9–25 µg/m³, std ≈ 3.5). There is no
  overlap with any burning season, so we **can't** say how well CAMS gets the Jan–Apr peaks.

**What this means for our results**
- On average, CAMS matches the sensors in level (bias ±2 µg/m³, within the 4 µg/m³ gap between the
  two stations).
- But day-to-day, CAMS is a different signal. Our models learn to forecast **CAMS PM2.5**,
  not what a Chiang Mai sensor will read. An RMSE of ~6 against CAMS says nothing about the
  error against stations. We state this as the main limitation in the analysis and video.
- Next: Phase 3, LSTM.

## 2026-12-09 · Phase 3: LSTM + tuning

**Done**
- `src/lstm.py`: windows of W days → tomorrow's PM2.5. Each day in the window has today's PM2.5,
  the 7 weather columns and the target-day calendar (doy sin/cos, burning flag). The window
  replaces the hand-made lags. MinMax scalers are fitted on train only. Keras `LSTM(units) →
  Dropout → Dense(1)`, Adam, MSE, batch 32, up to 300 epochs, early stopping on val loss
  (patience 20, best weights kept). Seed 42 with deterministic ops: the same run twice gives the
  same RMSE.
- Windows may start in the previous split (inputs are past days only), but every target day is
  inside its split. Val and test are scored on **exactly the same 365 + 365 dates as the
  baselines** (asserted in code). New test `test_lstm_windows_no_leakage`: **5/5 tests pass**.
- Two target versions, like the trees: `lstm` (level) and `lstm_delta` (change, then add today).
- Grid on val: window {3, 7, 14} × units {16, 32, 64} × lr {1e-2, 1e-3, 1e-4} × dropout {0, 0.2}
  = 54 settings × 2 targets = 108 trainings (≈ 1 h on CPU). → `results/tuning_lstm.csv`,
  `figures/lstm_tuning.png`, loss curves `figures/lstm_level_loss.png`, `lstm_delta_loss.png`.

**Tuning results (val)**
- Best level: window 14, 64 units, lr 1e-2, dropout 0.2 → **val RMSE 5.47** (stopped at
  epoch 113, best epoch 93).
- Best delta: window 7, 16 units, lr 1e-2, dropout 0.2 → **val RMSE 5.42**.
- For comparison, on val: random_forest_delta 5.86, persistence 6.18.
- Learning rate matters most: 1e-4 is clearly too slow (median val RMSE 6.27 for level), while
  1e-3 and 1e-2 are close. Window, units and dropout change val RMSE by only ~0.1, which is about
  the size of seed noise (seeds 1–5: level 5.62 ± 0.07, delta 5.49 ± 0.04).

**Test (scored once)**

| Model | RMSE | MAE | R² | RMSE burning | RMSE other | RMSE top 5 % | max pred |
|---|---|---|---|---|---|---|---|
| **lstm (level)** | **5.84** | 4.11 | **0.84** | **8.24** | 4.19 | **15.00** | 94.7 |
| random_forest_delta | 6.03 | 4.01 | 0.83 | 8.64 | 4.20 | 16.45 | 93.4 |
| persistence | 6.49 | 4.42 | 0.80 | 9.17 | 4.64 | 15.58 | 99.4 |
| lstm_delta | 6.77 | 4.41 | 0.78 | 9.99 | 4.40 | 20.20 | 82.0 |

- The LSTM (level) beats both references overall (−3 % vs RF delta, −10 % vs persistence) and in
  the burning season. It is also the first model better than persistence on the top 5 % days.
- Unlike the trees, the delta version is **worse** for the LSTM. A Dense output is linear and
  not capped at the training max, so the LSTM level model can reach 94.7 without the delta trick.
  On val the two versions tie (5.47 vs 5.42), so on test this may be partly seed luck. To be
  checked with other seeds in Phase 4.
- MAE: RF delta is still slightly lower (4.01 vs 4.11), so the LSTM's gain comes from the big
  errors on peak days, not typical days.

**Next:** CNN-LSTM, weather ablation, seed robustness, final comparison.
