# Data

## Sources

| # | Source | What | Period | Use |
|---|---|---|---|---|
| 1 | [Open-Meteo Air Quality API](https://open-meteo.com/en/docs/air-quality-api) (CAMS global model) | hourly PM2.5, PM10 at 18.79 N, 98.98 E | 2022-09-01 → 2026-11-30 | **main dataset** |
| 2 | [Open-Meteo Historical Weather API](https://open-meteo.com/en/docs/historical-weather-api) | hourly temperature, RH, wind speed and direction, rain, pressure | same | features |
| 3 | [Air4Thai](https://air4thai.pcd.go.th/) (Pollution Control Department) | hourly PM2.5 measured at stations 35t and 36t (Chiang Mai) | last ~75 days only | **validation** of source 1 |

All three are raw API responses (JSON) that we download and process ourselves. **None of it
comes from Kaggle.** This targets the "raw data from the internet with processing / PM2.5 data"
level of the rubric.

## What we checked before choosing (2026-12-09)

- The Air4Thai history API (`/forweb/getHistoryData.php`) returns data for 2026-10-01 onward,
  but empty results for every earlier date we tried (2024-12 → 2026-09). It only keeps
  recent months, so it can't be the training set.
- Open-Meteo CAMS PM2.5 for Chiang Mai is empty on 2022-08-01 and complete from 2022-09-01.
  That gives 4 burning seasons (2023–2026).
- Both Open-Meteo APIs need no API key.

## Known limitation: model data vs sensors

Source 1 comes from an atmospheric model, not a sensor. On a sample day (2024-03-15) the
hourly maximum was 66 µg/m³. Real Chiang Mai stations often read well above 100 on peak
haze days, so CAMS probably **underestimates the peaks**. We measure this against Air4Thai
in `results/validation_air4thai.json` (bias, MAE, correlation) and discuss it in the results.

**Measured (2026-12-09, 61 days, 2026-10-01 → 11-30):** CAMS − station bias −2.2 (35t) and +1.75
(36t) µg/m³, MAE ≈ 4, but daily correlation only 0.29 and 0.13, while the two stations agree
with each other (r = 0.79). In this quiet period CAMS gets the level right but not the
day-to-day changes. There is no overlap with a burning season yet, so the peak bias is still
unmeasured.

## Processing steps (src/clean.py)

1. Remove duplicate timestamps
2. Put every hour on a full regular grid, so missing hours become visible
3. Remove impossible values (PM2.5 outside 0–1000, RH outside 0–100, ...)
4. Remove single-hour spikes with a Hampel filter (window 25 h, k = 6). The large k keeps real
   multi-hour haze episodes.
5. Linearly interpolate **only** gaps of 3 hours or less; longer gaps stay missing
6. Hourly → daily: mean (rain = daily sum; wind = mean of the u/v vector, not of the angle).
   A day with fewer than 18 valid PM2.5 hours is set to missing.

Each step's count is written to `results/cleaning_report.json`.

## Features (src/features.py)

Row = day *t*. Target = PM2.5 on day *t+1*.

- `pm25_lag0..6`: PM2.5 today and the 6 days before
- `pm25_roll3`, `pm25_roll7`: rolling means; `pm25_diff1`: today minus yesterday
- weather today: `temp, rh, wind_speed, wind_u, wind_v, precip, pressure`
- calendar of the target day: `doy_sin, doy_cos, month, burning_season`

## Split (chronological, never shuffled)

| Split | Dates | Burning season inside |
|---|---|---|
| train | 2022-09-01 → 2024-08-31 | 2023, 2024 |
| val | 2024-09-01 → 2025-08-31 | 2025 |
| test | 2025-09-01 → 2026-08-31 | 2026 |

Scalers and model choices are fitted on **train** only and tuned on **val**. The test set is used
once, at the end.
