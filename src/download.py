"""Step 1: download RAW data from the internet and save it unchanged.

Sources (all public, no API key):
  1. Open-Meteo Air Quality API (CAMS)  -> hourly PM2.5, PM10
  2. Open-Meteo Historical Weather API  -> hourly temperature, humidity, wind, rain, pressure
  3. Air4Thai (Pollution Control Dept.) -> hourly PM2.5 measured at real stations
     (the API only keeps recent months, so this is used to validate source 1)

Raw responses are saved as JSON in data/raw/ so the processing steps can be
shown and repeated. Run from the repo root:  python -m src.download
"""
import json
import time
from datetime import date, timedelta

import pandas as pd
import requests

from src import config

try:
    # Air4Thai's HTTPS chain misses an intermediate certificate, so plain certifi fails
    # on some machines. truststore uses the OS certificate store (verification stays on).
    import truststore
    truststore.inject_into_ssl()
except ImportError:
    pass

AQ_URL = "https://air-quality-api.open-meteo.com/v1/air-quality"
WX_URL = "https://archive-api.open-meteo.com/v1/archive"
A4T_URL = "http://air4thai.com/forweb/getHistoryData.php"

AQ_VARS = ["pm2_5", "pm10"]
WX_VARS = ["temperature_2m", "relative_humidity_2m", "wind_speed_10m",
           "wind_direction_10m", "precipitation", "surface_pressure"]


def _get(url, params, retries=4):
    for attempt in range(retries):
        try:
            r = requests.get(url, params=params, timeout=60)
            r.raise_for_status()
            return r.json()
        except Exception as e:  # network hiccups, rate limits
            wait = 2 ** attempt * 5
            print(f"  request failed ({e}); retrying in {wait}s")
            time.sleep(wait)
    raise RuntimeError(f"Giving up on {url} {params}")


def _year_chunks(start, end):
    """Split [start, end] into calendar-year pieces to keep requests small."""
    s, e = pd.Timestamp(start), pd.Timestamp(end)
    while s <= e:
        chunk_end = min(pd.Timestamp(year=s.year, month=12, day=31), e)
        yield s.date().isoformat(), chunk_end.date().isoformat()
        s = chunk_end + pd.Timedelta(days=1)


def download_open_meteo(start=config.START_DATE, end=config.END_DATE, force=False):
    loc = config.LOCATION
    for name, url, variables in (("air_quality", AQ_URL, AQ_VARS),
                                 ("weather", WX_URL, WX_VARS)):
        for s, e in _year_chunks(start, end):
            out = config.RAW_DIR / f"openmeteo_{name}_{s}_{e}.json"
            if out.exists() and not force:
                print(f"skip (exists) {out.name}")
                continue
            print(f"download {name} {s} -> {e}")
            data = _get(url, {
                "latitude": loc["latitude"], "longitude": loc["longitude"],
                "hourly": ",".join(variables), "start_date": s, "end_date": e,
                "timezone": config.TIMEZONE,
            })
            out.write_text(json.dumps(data))
            time.sleep(1)  # be polite to the free API


def download_air4thai(stations=config.AIR4THAI_STATIONS, days_back=75, force=False):
    """Recent measured PM2.5 from Air4Thai, one request per station per week."""
    end = date.today() - timedelta(days=1)
    start = end - timedelta(days=days_back)
    for st in stations:
        out = config.RAW_DIR / f"air4thai_{st}_{start}_{end}.json"
        if out.exists() and not force:
            print(f"skip (exists) {out.name}")
            continue
        rows = []
        s = start
        while s <= end:
            e = min(s + timedelta(days=6), end)
            j = _get(A4T_URL, {"stationID": st, "param": "PM25", "type": "hr",
                               "sdate": s.isoformat(), "edate": e.isoformat(),
                               "stime": "00", "etime": "23"})
            rows += j["stations"][0]["data"]
            s = e + timedelta(days=1)
            time.sleep(0.5)
        out.write_text(json.dumps({"stationID": st, "data": rows}))
        print(f"air4thai {st}: {len(rows)} hourly rows")


if __name__ == "__main__":
    download_open_meteo()
    try:
        download_air4thai()
    except Exception as e:  # validation data is optional
        print(f"Air4Thai download failed, continuing without it: {e}")
