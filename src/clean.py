"""Step 2: turn raw JSON into a clean daily table.

Every cleaning action is counted in a report dict, so the numbers can be put
on a slide ("we removed X duplicates, filled Y short gaps, ...").
"""
import json

import numpy as np
import pandas as pd

from src import config

RENAME = {
    "pm2_5": "pm25", "pm10": "pm10",
    "temperature_2m": "temp", "relative_humidity_2m": "rh",
    "wind_speed_10m": "wind_speed", "wind_direction_10m": "wind_dir",
    "precipitation": "precip", "surface_pressure": "pressure",
}


# ---------------------------------------------------------------- loading
def _load_chunks(pattern):
    frames = []
    for f in sorted(config.RAW_DIR.glob(pattern)):
        h = json.loads(f.read_text())["hourly"]
        frames.append(pd.DataFrame(h))
    if not frames:
        raise FileNotFoundError(f"No raw files match {pattern}. Run src.download first.")
    df = pd.concat(frames, ignore_index=True)
    df["time"] = pd.to_datetime(df["time"])
    return df.rename(columns=RENAME)


def load_open_meteo():
    """Merge the air-quality and weather files into one hourly table."""
    aq = _load_chunks("openmeteo_air_quality_*.json")
    wx = _load_chunks("openmeteo_weather_*.json")
    return aq.merge(wx, on="time", how="outer").sort_values("time")


def load_air4thai(station):
    files = sorted(config.RAW_DIR.glob(f"air4thai_{station}_*.json"))
    if not files:
        return None
    rows = json.loads(files[-1].read_text())["data"]
    df = pd.DataFrame(rows).rename(columns={"DATETIMEDATA": "time", "PM25": "pm25"})
    df["time"] = pd.to_datetime(df["time"])
    df["pm25"] = pd.to_numeric(df["pm25"], errors="coerce")
    df.loc[df["pm25"] < 0, "pm25"] = np.nan  # Air4Thai uses negative codes for "no data"
    return df.drop_duplicates("time").set_index("time").sort_index()


# ---------------------------------------------------------------- cleaning
def _fill_short_gaps(s, max_gap):
    """Linear interpolation, but ONLY for gaps of <= max_gap consecutive NaNs.
    (pandas' `limit=` would also partly fill long gaps, which we don't want.)"""
    isna = s.isna()
    run_id = (isna != isna.shift()).cumsum()
    run_len = isna.groupby(run_id).transform("sum")
    fillable = isna & (run_len <= max_gap)
    filled = s.interpolate(method="time", limit_area="inside")
    out = s.copy()
    out[fillable] = filled[fillable]
    return out, int(fillable.sum())


def _hampel_spikes(s, window=25, k=6.0):
    """Flag single-hour sensor spikes: points far from the rolling median.
    k is large on purpose so real haze episodes (which last many hours) stay."""
    med = s.rolling(window, center=True, min_periods=5).median()
    mad = (s - med).abs().rolling(window, center=True, min_periods=5).median()
    return (s - med).abs() > k * 1.4826 * mad.replace(0, np.nan)


def clean_hourly(df):
    report = {"raw_rows": int(len(df))}

    # 1. duplicates
    dup = df.duplicated("time")
    report["duplicate_timestamps_removed"] = int(dup.sum())
    df = df[~dup].set_index("time").sort_index()

    # 2. put every hour on a full regular grid so gaps become visible NaNs
    full = pd.date_range(df.index.min(), df.index.max(), freq="h")
    report["missing_hours_added"] = int(len(full) - len(df))
    df = df.reindex(full)
    df.index.name = "time"

    # 3. physically impossible values -> NaN
    lo, hi = config.PM25_VALID_RANGE
    bad = (df["pm25"] < lo) | (df["pm25"] > hi)
    report["pm25_out_of_range"] = int(bad.sum())
    df.loc[bad, "pm25"] = np.nan
    for col, (lo, hi) in {"rh": (0, 100), "precip": (0, 500), "wind_speed": (0, 200)}.items():
        if col in df:
            b = (df[col] < lo) | (df[col] > hi)
            df.loc[b, col] = np.nan

    # 4. single-hour spikes
    spikes = _hampel_spikes(df["pm25"])
    report["pm25_spikes_removed"] = int(spikes.sum())
    df.loc[spikes, "pm25"] = np.nan

    report["pm25_missing_before_fill"] = int(df["pm25"].isna().sum())

    # 5. fill only short gaps
    filled_total = 0
    for col in [c for c in df.columns if c != "wind_dir"]:
        df[col], n = _fill_short_gaps(df[col], config.MAX_INTERP_GAP_HOURS)
        if col == "pm25":
            report["pm25_short_gaps_filled"] = n
        filled_total += n
    report["all_columns_values_filled"] = filled_total
    report["pm25_missing_after_fill"] = int(df["pm25"].isna().sum())
    return df, report


# ---------------------------------------------------------------- daily
def to_daily(hourly, report=None):
    """Hourly -> daily. Means for most columns, sum for rain, vector mean for wind.
    A day with fewer than MIN_HOURS_PER_DAY valid PM2.5 hours becomes NaN."""
    h = hourly.copy()
    rad = np.deg2rad(h["wind_dir"])
    # wind as a vector: u = east-west, v = north-south (avoids the 359 deg vs 1 deg problem)
    h["wind_u"] = -h["wind_speed"] * np.sin(rad)
    h["wind_v"] = -h["wind_speed"] * np.cos(rad)

    agg = {c: "mean" for c in ["pm25", "pm10", "temp", "rh", "wind_speed",
                               "wind_u", "wind_v", "pressure"] if c in h}
    agg["precip"] = "sum"
    daily = h.resample("D").agg(agg)
    daily["pm25_max_hour"] = h["pm25"].resample("D").max()
    valid_hours = h["pm25"].resample("D").count()
    too_few = valid_hours < config.MIN_HOURS_PER_DAY
    daily.loc[too_few, ["pm25", "pm25_max_hour"]] = np.nan
    daily.index.name = "date"
    if report is not None:
        report["days_total"] = int(len(daily))
        report["days_dropped_too_few_hours"] = int(too_few.sum())
    return daily


def build_daily():
    hourly, report = clean_hourly(load_open_meteo())
    daily = to_daily(hourly, report)
    return hourly, daily, report
