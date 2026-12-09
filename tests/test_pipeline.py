"""Checks the Phase 1 pipeline on SYNTHETIC data in the exact Open-Meteo JSON format.
The synthetic data is only for testing the code; no result in the report uses it.

    python -m pytest -q
"""
import json

import numpy as np
import pandas as pd
import pytest

from src import clean, config, features


@pytest.fixture
def fake_raw(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "RAW_DIR", tmp_path)
    rng = np.random.default_rng(0)
    t = pd.date_range("2022-09-01", "2026-11-30 23:00", freq="h")
    doy = t.dayofyear.values
    pm = 20 + 40 * np.exp(-((doy - 75) / 30.0) ** 2) + rng.normal(0, 3, len(t))
    pm = np.clip(pm, 1, None)
    pm[100:102] = np.nan            # 2-hour gap  -> should be filled
    pm[500:530] = np.nan            # 30-hour gap -> should stay missing
    pm[1000] = 900.0                # single-hour spike -> removed
    pm[2000] = -5.0                 # impossible value -> removed
    times = [x.strftime("%Y-%m-%dT%H:%M") for x in t]
    aq = {"time": times, "pm2_5": [None if np.isnan(v) else float(v) for v in pm],
          "pm10": list(map(float, pm * 1.3))}
    wx = {"time": times,
          "temperature_2m": list(map(float, 25 + 5 * np.sin(doy / 58))),
          "relative_humidity_2m": list(map(float, 60 + 20 * np.cos(doy / 58))),
          "wind_speed_10m": [5.0] * len(t), "wind_direction_10m": [350.0] * len(t),
          "precipitation": [0.1] * len(t), "surface_pressure": [1010.0] * len(t)}
    # duplicate one timestamp to test de-duplication
    aq_dup = {k: v + [v[5]] for k, v in aq.items()}
    (tmp_path / "openmeteo_air_quality_2022-09-01_2026-11-30.json").write_text(
        json.dumps({"hourly": aq_dup}))
    (tmp_path / "openmeteo_weather_2022-09-01_2026-11-30.json").write_text(
        json.dumps({"hourly": wx}))
    return tmp_path


def test_cleaning_report(fake_raw):
    hourly, daily, rep = clean.build_daily()
    assert rep["duplicate_timestamps_removed"] == 1
    assert rep["pm25_out_of_range"] == 1
    assert rep["pm25_spikes_removed"] >= 1
    assert rep["pm25_short_gaps_filled"] >= 2
    assert hourly["pm25"].iloc[100:102].notna().all()     # short gap filled
    assert hourly["pm25"].iloc[500:530].isna().all()      # long gap kept
    assert hourly["pm25"].max() < 900                     # spike gone
    assert len(daily) == len(pd.date_range("2022-09-01", "2026-11-30"))


def test_wind_vector_mean(fake_raw):
    _, daily, _ = clean.build_daily()
    # wind from 350 deg (north-ish): v should be negative (blowing southward), u small
    assert daily["wind_v"].mean() < -4.5
    assert abs(daily["wind_u"].mean()) < 1.0


def test_features_no_leakage(fake_raw):
    _, daily, _ = clean.build_daily()
    f = features.make_features(daily)
    d = pd.Timestamp("2024-03-10")
    assert f.loc[d, "target"] == pytest.approx(daily.loc[d + pd.Timedelta(days=1), "pm25"])
    assert f.loc[d, "pm25_lag0"] == pytest.approx(daily.loc[d, "pm25"])
    assert f.loc[d, "pm25_lag6"] == pytest.approx(daily.loc[d - pd.Timedelta(days=6), "pm25"])
    assert f.loc[pd.Timestamp("2024-02-29"), "burning_season"] == 1   # target day 1 Mar
    assert f.loc[pd.Timestamp("2024-04-30"), "burning_season"] == 0   # target day 1 May


def test_split_is_chronological_and_disjoint(fake_raw):
    _, daily, _ = clean.build_daily()
    parts = features.split(features.make_features(daily))
    assert parts["train"].index.max() < parts["val"].index.min()
    assert parts["val"].index.max() < parts["test"].index.min()
    assert all(len(p) > 300 for p in parts.values())


def test_lstm_windows_no_leakage(fake_raw):
    """Each window ends on 'today'; the target is tomorrow; scalers use train only."""
    pytest.importorskip("tensorflow")
    from src.lstm import SeqData
    _, daily, _ = clean.build_daily()
    feat = features.make_features(daily)
    parts = features.split(feat)
    for target in ("level", "delta"):
        d = SeqData(feat, 7, target=target)
        te = d.sets["test"]
        assert te["dates"].equals(parts["test"].index)          # same dates as baselines
        i = 10
        day = te["dates"][i]
        # last step of the window = today's scaled PM2.5, first step = 6 days earlier
        assert te["X"][i, -1, 0] == pytest.approx(d.x_scaled.loc[day, "pm25_lag0"])
        assert te["X"][i, 0, 0] == pytest.approx(
            d.x_scaled.loc[day - pd.Timedelta(days=6), "pm25_lag0"])
        assert te["actual"][i] == pytest.approx(daily.loc[day + pd.Timedelta(days=1), "pm25"])
        # inverse transform of the true scaled target gives back tomorrow's PM2.5
        assert d.to_pm25("test", te["y"])[i] == pytest.approx(te["actual"][i], rel=1e-4)
        # scaler fitted on train only: train inputs lie in [0, 1]
        assert d.sets["train"]["X"].min() >= 0 and d.sets["train"]["X"].max() <= 1 + 1e-6
