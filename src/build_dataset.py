"""Run Phase 1 end to end: raw JSON -> clean daily table -> features -> splits -> plots.

    python -m src.download        # once, needs internet (Colab is fine)
    python -m src.build_dataset

Outputs:
  data/processed/hourly_clean.csv, daily.csv, features.csv
  results/cleaning_report.json, results/validation_air4thai.json
  results/figures/01..05_*.png
"""
import json

import pandas as pd

from src import config, eda
from src.clean import build_daily, load_air4thai, load_open_meteo
from src.features import make_features, split


def validate_against_air4thai(daily):
    """Compare model PM2.5 with real station PM2.5 on the days both exist."""
    out = {}
    for st in config.AIR4THAI_STATIONS:
        a4t = load_air4thai(st)
        if a4t is None or a4t["pm25"].notna().sum() == 0:
            continue
        counts = a4t["pm25"].resample("D").count()
        st_daily = a4t["pm25"].resample("D").mean()[counts >= config.MIN_HOURS_PER_DAY]
        cmp = pd.DataFrame({"station": st_daily, "model": daily["pm25"]}).dropna()
        if len(cmp) < 5:
            continue
        diff = cmp["model"] - cmp["station"]
        out[st] = {
            "days_compared": int(len(cmp)),
            "period": [str(cmp.index.min().date()), str(cmp.index.max().date())],
            "station_mean": round(cmp["station"].mean(), 2),
            "model_mean": round(cmp["model"].mean(), 2),
            "bias_model_minus_station": round(diff.mean(), 2),
            "mae": round(diff.abs().mean(), 2),
            "correlation": round(cmp.corr().iloc[0, 1], 3),
        }
        eda.plot_validation(cmp, st)
    return out


def main():
    raw = load_open_meteo()
    raw_grid = raw.drop_duplicates("time").set_index("time").asfreq("h")

    hourly, daily, report = build_daily()
    feat = make_features(daily)
    parts = split(feat)
    report["rows_per_split_after_dropna"] = {k: int(len(v)) for k, v in parts.items()}
    report["date_range"] = [str(daily.index.min().date()), str(daily.index.max().date())]

    hourly.to_csv(config.PROCESSED_DIR / "hourly_clean.csv")
    daily.to_csv(config.PROCESSED_DIR / "daily.csv")
    feat.to_csv(config.PROCESSED_DIR / "features.csv")

    (config.RESULTS_DIR / "cleaning_report.json").write_text(json.dumps(report, indent=2))
    val = validate_against_air4thai(daily)
    (config.RESULTS_DIR / "validation_air4thai.json").write_text(json.dumps(val, indent=2))

    eda.plot_timeseries(daily)
    eda.plot_monthly_box(daily)
    eda.plot_correlation(feat)
    eda.plot_missing(raw_grid)

    print(json.dumps(report, indent=2))
    print("validation:", json.dumps(val, indent=2))
    return hourly, daily, feat, parts, report, val


if __name__ == "__main__":
    main()
