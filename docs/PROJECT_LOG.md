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
