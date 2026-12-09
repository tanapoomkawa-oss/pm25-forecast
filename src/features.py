"""Step 3: features and the chronological train / val / test split.

Each row is "today" (day t). The target is tomorrow's daily mean PM2.5, pm25(t+1).
Only information available at the end of day t is used, so there is no leakage:
  - PM2.5 of today and the 6 previous days (lags 0..6)
  - rolling means of PM2.5 over the last 3 and 7 days
  - today's weather (temperature, humidity, wind vector, rain, pressure)
  - calendar of the target day (known in advance): day-of-year sin/cos, month,
    burning-season flag
"""
import numpy as np
import pandas as pd

from src import config

WEATHER_COLS = ["temp", "rh", "wind_speed", "wind_u", "wind_v", "precip", "pressure"]


def make_features(daily):
    df = pd.DataFrame(index=daily.index)
    pm = daily["pm25"]

    for k in config.LAGS:
        df[f"pm25_lag{k}"] = pm.shift(k)
    for w in config.ROLL_WINDOWS:
        # min_periods=w: a rolling mean is NaN if any day in the window is missing
        df[f"pm25_roll{w}"] = pm.rolling(w, min_periods=w).mean()
    df["pm25_diff1"] = pm - pm.shift(1)          # trend: rising or falling?

    for c in WEATHER_COLS:
        if c in daily:
            df[c] = daily[c]

    target_day = df.index + pd.Timedelta(days=1)
    doy = target_day.dayofyear
    df["doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
    df["doy_cos"] = np.cos(2 * np.pi * doy / 365.25)
    df["month"] = target_day.month
    df["burning_season"] = target_day.month.isin(config.BURNING_MONTHS).astype(int)

    df["target"] = pm.shift(-1)
    return df


def split(df, drop_na=True):
    """Chronological split from config.SPLITS. Never shuffled."""
    parts = {}
    for name, (s, e) in config.SPLITS.items():
        p = df.loc[s:e]
        parts[name] = p.dropna() if drop_na else p
    return parts


def feature_columns(df):
    return [c for c in df.columns if c != "target"]


def pm25_only_columns(df):
    """Feature set without weather, used for the ablation experiment."""
    return [c for c in feature_columns(df) if c not in WEATHER_COLS]
