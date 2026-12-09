"""Project-wide settings. Change values here, not inside the scripts."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
RESULTS_DIR = ROOT / "results"
FIG_DIR = RESULTS_DIR / "figures"

TIMEZONE = "Asia/Bangkok"

# Chiang Mai city centre (near Air4Thai station 36t, Yupparaj Wittayalai School)
LOCATION = {"name": "Chiang Mai", "latitude": 18.79, "longitude": 98.98}

# Open-Meteo CAMS PM2.5 for this point is empty on 2022-08-01 and complete on
# 2022-09-01 (checked 2026-12-09), so we start on 1 Sep 2022.
START_DATE = "2022-09-01"
END_DATE = "2026-11-30"

# Chronological split (never shuffle a time series).
# Each split contains whole years, so each one has exactly one burning season.
SPLITS = {
    "train": ("2022-09-01", "2024-08-31"),  # burning seasons 2023, 2024
    "val":   ("2024-09-01", "2025-08-31"),  # burning season 2025
    "test":  ("2025-09-01", "2026-08-31"),  # burning season 2026 (held out)
}

# Burning (haze) season in northern Thailand
BURNING_MONTHS = [1, 2, 3, 4]

# Air4Thai stations used to check the Open-Meteo values against real sensors
AIR4THAI_STATIONS = ["35t", "36t"]

# Cleaning rules
MAX_INTERP_GAP_HOURS = 3        # fill gaps up to 3 h by linear interpolation
MIN_HOURS_PER_DAY = 18          # a day needs >= 18 valid hours, else it is NaN
PM25_VALID_RANGE = (0.0, 1000.0)

# Feature settings
LAGS = list(range(0, 7))        # PM2.5 of today (lag 0) and the 6 days before
ROLL_WINDOWS = [3, 7]
SEED = 42

for d in (RAW_DIR, PROCESSED_DIR, FIG_DIR):
    d.mkdir(parents=True, exist_ok=True)
