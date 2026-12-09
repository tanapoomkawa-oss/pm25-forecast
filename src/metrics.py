"""Metrics and the shared experiment log (results/experiments.csv)."""
from datetime import datetime

import numpy as np
import pandas as pd

from src import config

LOG = config.RESULTS_DIR / "experiments.csv"


def scores(y_true, y_pred):
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    err = y_pred - y_true
    ss_res = (err ** 2).sum()
    ss_tot = ((y_true - y_true.mean()) ** 2).sum()
    return {"rmse": float(np.sqrt((err ** 2).mean())),
            "mae": float(np.abs(err).mean()),
            "r2": float(1 - ss_res / ss_tot) if ss_tot > 0 else float("nan")}


def season_scores(dates, y_true, y_pred):
    """Scores separately for the burning season and the rest of the year."""
    burning = pd.DatetimeIndex(dates + pd.Timedelta(days=1)).month.isin(config.BURNING_MONTHS)
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    out = {}
    for name, mask in (("burning", burning), ("other", ~burning)):
        if mask.sum():
            out.update({f"{k}_{name}": v for k, v in scores(y_true[mask], y_pred[mask]).items()})
    return out


def log_experiment(model, split_name, y_true, y_pred, dates, params=None, notes=""):
    row = {"time": datetime.now().strftime("%Y-%m-%d %H:%M"), "model": model,
           "split": split_name, **scores(y_true, y_pred),
           **season_scores(dates, y_true, y_pred),
           "params": str(params or {}), "notes": notes}
    df = pd.DataFrame([row])
    df.to_csv(LOG, mode="a", header=not LOG.exists(), index=False)
    return row
