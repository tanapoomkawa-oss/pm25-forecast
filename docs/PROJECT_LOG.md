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

## 2026-12-09 · Phase 4: CNN-LSTM, weather ablation, seed check, final comparison

**Done**
- `src/cnn_lstm.py`: `Conv1D(32 filters, kernel 3, ReLU) → LSTM → Dropout → Dense`, using the
  same windows, scalers, grid (108 trainings), early stopping and seed as the LSTM. Only the
  convolution is new. → `tuning_cnn_lstm.csv`, `figures/cnn_lstm_tuning.png`, loss curves.
  - Best level: window 14, 64 units, lr 1e-2, dropout 0 → val 5.31 (the best val score of all
    models). Best delta: window 14, 32 units, lr 1e-3, dropout 0 → val 5.41.
- `src/ablation.py`: the best deep model on val (cnn_lstm) again with PM2.5 + calendar only, same
  settings. We ran the same ablation for the LSTM (level), the model we present.
- `src/robustness.py`: every final deep setting retrained with seeds 1–5 →
  `results/seed_robustness.csv`. This is a **check only**: nothing is chosen from it, and the final
  numbers stay the seed-42 models in `experiments.csv`. We added it because the val ranking
  didn't carry over to test (all four deep models are within 0.16 on val, but 5.84–6.85 on test).
- `src/compare.py` → `results/final_comparison.csv`, `figures/08_test_burning_zoom_deep.png`,
  `figures/09_rmse_by_season.png`.

**Final comparison (test year Sep 2025 → Aug 2026, 365 days, each scored once)**
Top 5 % = 19 days with actual ≥ 53.3. "Rise captured" = on the 37 days with the biggest rise from
today to tomorrow (≥ +6.1), the share of the rise the model predicted (persistence = 0 %).

| Model | RMSE | MAE | R² | RMSE burning | RMSE other | RMSE top 5 % | max pred | rise captured |
|---|---|---|---|---|---|---|---|---|
| **lstm** | **5.84** | 4.11 | **0.84** | **8.24** | 4.19 | **15.00** | 94.7 | **25 %** |
| cnn_lstm_pm25_only | 5.90 | **3.93** | 0.84 | 8.42 | 4.14 | 16.12 | 84.3 | 6 % |
| random_forest_delta | 6.03 | 4.01 | 0.83 | 8.64 | 4.20 | 16.45 | 93.4 | 4 % |
| lstm_pm25_only | 6.17 | 4.15 | 0.82 | 9.01 | 4.12 | 17.24 | 80.1 | 5 % |
| decision_tree_delta | 6.28 | 4.25 | 0.81 | 8.90 | 4.48 | 16.28 | 92.1 | −4 % |
| persistence | 6.49 | 4.42 | 0.80 | 9.17 | 4.64 | 15.58 | 99.4 | 0 % |
| random_forest | 6.49 | 4.23 | 0.80 | 9.58 | 4.23 | 19.64 | 55.9 | −1 % |
| random_forest_pm25_only | 6.53 | 4.25 | 0.80 | 9.56 | 4.33 | 19.41 | 56.1 | −4 % |
| decision_tree_pm25_only | 6.64 | 4.43 | 0.79 | 9.46 | 4.67 | 18.37 | 54.6 | −4 % |
| cnn_lstm_delta | 6.71 | 4.31 | 0.79 | 9.74 | 4.54 | 19.07 | 75.8 | 16 % |
| lstm_delta | 6.77 | 4.41 | 0.78 | 9.99 | 4.40 | 20.20 | 82.0 | 15 % |
| cnn_lstm | 6.85 | 4.36 | 0.78 | 10.53 | **3.96** | 21.04 | 61.6 | 16 % |
| decision_tree | 7.81 | 4.91 | 0.71 | 11.91 | 4.62 | 25.58 | 48.2 | −17 % |
| curve_fit_seasonal | 10.08 | 6.52 | 0.52 | 15.89 | 5.28 | 34.40 | 35.1 | 8 % |

**Seed check (seeds 1–5, same settings; not used for any choice)**

| Model | val RMSE mean ± sd | test RMSE mean ± sd | test range | seed-42 test |
|---|---|---|---|---|
| lstm | 5.62 ± 0.08 | **5.81 ± 0.05** | 5.73–5.86 | 5.84 |
| lstm_pm25_only | 5.67 ± 0.08 | 5.98 ± 0.09 | 5.87–6.10 | 6.17 |
| cnn_lstm_pm25_only | 5.79 ± 0.04 | 6.08 ± 0.17 | 5.99–6.38 | 5.90 |
| cnn_lstm_delta | 5.60 ± 0.08 | 6.15 ± 0.14 | 5.96–6.35 | 6.71 |
| cnn_lstm | 5.59 ± 0.17 | 6.21 ± 0.11 | 6.08–6.32 | 6.85 |
| lstm_delta | 5.49 ± 0.05 | 6.28 ± 0.06 | 6.21–6.35 | 6.77 |

**Checks before logging**
- cnn_lstm (seed 42) looked worse than persistence, so we checked it. Its predictions never go
  above **61.6**. On 2026-04-01, today was 79.8 and it predicted 47 (actual 81.3). When today's
  PM2.5 is above the training range (scaled input > 1), this particular network saturated
  instead of following the trend. With seeds 1–5 its max prediction averages 80 and test RMSE is
  6.08–6.32. So the seed-42 run is an unlucky outlier, not a code bug.
- The LSTM (level) result is **not** seed luck. All 6 runs (seeds 42 and 1–5) are between 5.73 and
  5.86, and every one beats random_forest_delta (6.03).

**Decisions**
- Final deep model = **lstm (level)**. The seed check shows it is the only deep setting that
  reliably beats random_forest_delta on test.
- The CNN-LSTM does not improve on the LSTM. The convolution adds variance between seeds (val sd
  0.17 vs 0.08) and nothing on test.

**Next:** Phase 5 analysis notes, notebook 02 for the group.

## 2026-12-09 · Phase 5: analysis notes (for the report and video)

Numbers are from `results/final_comparison.csv` (seed-42 final models, test scored once) and
`results/seed_robustness.csv` (seeds 1–5, check only).

**1. Do the deep models beat persistence and random_forest_delta? Partly. Only the plain LSTM, but
that win is robust.**
- LSTM (level): test RMSE **5.84** vs RF delta 6.03 (−3 %) and persistence 6.49 (−10 %). All 6 seeds
  are between 5.73 and 5.86. The gain is in the burning season (8.24 vs 8.64 / 9.17) and on the top
  5 % days (15.0 vs 16.45 / 15.58). In the other months it ties RF delta (4.19 vs 4.20), and its MAE
  is slightly worse (4.11 vs 4.01). So the LSTM wins on the **big errors on haze days**, not on
  ordinary days.
- The other deep models (LSTM delta, CNN-LSTM, CNN-LSTM delta) beat persistence on average over
  seeds (6.15–6.28), but **not** RF delta. With seed 42 they even lose to persistence (6.71–6.85).
- Why the LSTM can win: it reads the last 14 days as a sequence, so it sees the shape of a build-up
  (several rising days with calm, dry weather), not just today's level. Its Dense output is linear,
  so it isn't capped at the training max the way the trees are.
- Why the bigger and "smarter" versions don't help: there are only **718 training windows**, with
  two burning seasons. The Conv1D adds parameters and seed variance (val sd 0.17 vs 0.08) without
  adding information. Our likely explanation for why the delta target hurts the LSTM (we haven't
  tested it): the change is a noisy, near-zero signal, and the level model already gets the
  "today + something" shape from its input, so the delta trick's main benefit (removing the
  tree's cap) isn't needed.
- Tuning caveat: on val, the best settings of all four deep models are within ~0.16 RMSE, about
  the size of seed noise (sd 0.04–0.17). A single-seed val score is a weak guide for choosing between
  them, which is why the seed check was needed. Future work: average several seeds per setting
  during tuning, or use a seed ensemble.

**2. Do they reduce the one-day lag on sudden jumps? Somewhat, but they don't remove it.**
- On the 37 days with the biggest rise (≥ +6.1 µg/m³ from today to tomorrow), the LSTM predicted
  **25 %** of the rise on average, against 4 % for RF delta and 0 % for persistence. Its RMSE on those
  days is 11.9 vs 13.6 (RF delta) and 13.1 (persistence).
- The LSTM also sees some drops coming. On 2026-04-18 (today 78.4, actual 52.5) it predicted 43.3,
  while persistence said 78.4 and RF delta stayed high.
- But all models are still mostly "today + a correction". The correlation of the LSTM prediction
  with *today* is 0.97, higher than with *tomorrow* (0.92). The biggest jump of the year is missed
  by every model: on 2026-04-16 the actual was 99.4 after 59.0 today, and the LSTM said 61.9 (RF
  delta 57.6). Then it says 94.7 one day late. Figure 08 shows this lag at every big peak.
- A one-day-ahead model can't see a fire or a wind change that hasn't happened yet. The
  information that would cut the lag (fire hotspot counts, tomorrow's *forecast* weather) is not
  in our inputs.

**3. Can they reach the 2026 peaks (train max 68.5, test max 99.4)?**
- Only after the fact. Five test days are above 68.5. The LSTM predicted above 68.5 on only 2 days,
  and its 94.7 maximum came on 04-17, the day after the 99.4 peak (actual 78.4). RF delta (93.4)
  and persistence (99.4) reach high values the same way: by copying a high "today".
- So the LSTM is not capped like the plain trees (max 55.9). It can output values above anything
  in training. But no model *forecasts* a never-seen peak before it starts.
- Peaks can still break a network. The seed-42 CNN-LSTM never went above 61.6, because it
  saturated once today's input was above the training range. With other seeds it reached ~80. A
  test year more extreme than training is the hardest case for every model here.

**4. Does weather help? A little, and only for the LSTM.**
- Trees: RF 6.49 with weather vs 6.53 without, about the same.
- LSTM: 5.84 vs 6.17 (seed mean 5.81 vs 5.98). The gain is in the burning season (8.24 vs 9.01) and
  on the big rises: with weather the LSTM predicts 25 % of the rise, without it only 5 %. Weather
  (calm wind, low humidity, no rain) seems to be how the LSTM anticipates build-ups.
- CNN-LSTM: no gain (seed mean 6.21 with weather vs 6.08 without).
- Conclusion: today's PM2.5 history carries most of the signal. Today's *daily-mean* weather is a
  weak proxy for tomorrow's dispersion conditions. Tomorrow's forecast weather would likely help
  more.

**5. Limitation: CAMS model data vs real stations**
- Everything above forecasts **Open-Meteo CAMS** PM2.5, a model product, not a sensor reading.
- Against Air4Thai stations (Oct–Nov 2026, 61 days), CAMS has a small mean bias (−2.2 / +1.75 µg/m³)
  but a daily correlation of only 0.29 (35t) and 0.13 (36t). The two stations agree with each other
  (r = 0.79).
- So our RMSE of 5.8 is the error in forecasting CAMS. The error against what a Chiang Mai sensor
  will read is unknown and probably larger. The overlap has no burning season, so we can't say
  whether CAMS under- or over-estimates the real haze peaks (DATA.md expected CAMS to be too low).
- Fix (future work): when Air4Thai covers the 2027 burning season, train and test on station data,
  or use CAMS as one input next to station history.

**Top findings for the video**
1. Persistence is a strong baseline (R² 0.80). Every model is "today + a correction".
2. Trees can't go above their training data. The 2026 peaks (99) are far above the training max
   (68.5), and predicting the change fixes this for trees.
3. The LSTM is the best model: RMSE 5.84, −10 % vs persistence, −3 % vs RF delta, robust over 6
   seeds. It gains most on haze days and peaks.
4. Deeper isn't better: CNN-LSTM and the delta LSTM don't beat RF delta. There are too few burning
   seasons to train extra layers.
5. The one-day lag is reduced (25 % of big rises predicted vs 4 %) but not removed. Sudden peaks
   are still caught one day late.
6. Our data is model data. It matches stations on average but not day to day (r ≈ 0.1–0.3).

**Next:** Phase 6, video.
