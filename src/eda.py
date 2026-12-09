"""Exploratory plots for the report and video. Every function saves a PNG."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import config

plt.rcParams.update({"figure.dpi": 120, "font.size": 11, "axes.grid": True,
                     "grid.alpha": 0.3})
THAI_STANDARD = 37.5  # Thai 24-h PM2.5 standard (ug/m3), revised 2023


def _shade_splits(ax):
    colors = {"train": "#e8f1fb", "val": "#fdf3e1", "test": "#fbe9e9"}
    for name, (s, e) in config.SPLITS.items():
        ax.axvspan(pd.Timestamp(s), pd.Timestamp(e), color=colors[name], zorder=0)
        ax.text(pd.Timestamp(s), ax.get_ylim()[1] * 0.95, f" {name}", va="top")


def plot_timeseries(daily, path=None):
    path = path or config.FIG_DIR / "01_timeseries.png"
    fig, ax = plt.subplots(figsize=(13, 4))
    ax.plot(daily.index, daily["pm25"], lw=0.9, color="#3b6ea5", label="Daily mean PM2.5")
    ax.axhline(THAI_STANDARD, ls="--", color="#c0392b", lw=1,
               label=f"Thai standard {THAI_STANDARD} µg/m³")
    _shade_splits(ax)
    ax.set_ylabel("PM2.5 (µg/m³)")
    ax.set_title(f"{config.LOCATION['name']}: daily PM2.5 with train / val / test periods")
    ax.legend(loc="upper right")
    fig.tight_layout(); fig.savefig(path); plt.close(fig)
    return path


def plot_monthly_box(daily, path=None):
    path = path or config.FIG_DIR / "02_monthly_box.png"
    d = daily.dropna(subset=["pm25"])
    data = [d.loc[d.index.month == m, "pm25"] for m in range(1, 13)]
    fig, ax = plt.subplots(figsize=(10, 4))
    bp = ax.boxplot(data, tick_labels=["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul",
                                       "Aug", "Sep", "Oct", "Nov", "Dec"],
                    patch_artist=True, showfliers=True)
    for m, box in enumerate(bp["boxes"], start=1):
        box.set_facecolor("#f4a582" if m in config.BURNING_MONTHS else "#92c5de")
    ax.axhline(THAI_STANDARD, ls="--", color="#c0392b", lw=1)
    ax.set_ylabel("Daily PM2.5 (µg/m³)")
    ax.set_title("PM2.5 by month (orange = burning season)")
    fig.tight_layout(); fig.savefig(path); plt.close(fig)
    return path


def plot_correlation(feat, path=None):
    path = path or config.FIG_DIR / "03_correlation.png"
    corr = feat.dropna().corr()
    fig, ax = plt.subplots(figsize=(11, 9))
    im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr))); ax.set_xticklabels(corr.columns, rotation=90)
    ax.set_yticks(range(len(corr))); ax.set_yticklabels(corr.columns)
    ax.grid(False)
    fig.colorbar(im, ax=ax, shrink=0.8)
    ax.set_title("Feature correlation (last row/column = target, tomorrow's PM2.5)")
    fig.tight_layout(); fig.savefig(path); plt.close(fig)
    return path


def plot_missing(hourly_raw_grid, path=None):
    path = path or config.FIG_DIR / "04_missing.png"
    """Share of missing PM2.5 hours per month, before cleaning."""
    miss = hourly_raw_grid["pm25"].isna().resample("MS").mean() * 100
    fig, ax = plt.subplots(figsize=(12, 3))
    ax.bar(miss.index, miss.values, width=20, color="#7f8c8d")
    ax.set_ylabel("% hours missing")
    ax.set_title("Missing PM2.5 hours per month (raw data)")
    fig.tight_layout(); fig.savefig(path); plt.close(fig)
    return path


def plot_validation(compare, station, path=None):
    """Open-Meteo (CAMS model) vs Air4Thai (real sensor), daily means."""
    path = path or config.FIG_DIR / f"05_validation_{station}.png"
    fig, axes = plt.subplots(1, 2, figsize=(13, 4), gridspec_kw={"width_ratios": [2, 1]})
    axes[0].plot(compare.index, compare["station"], label=f"Air4Thai {station} (sensor)")
    axes[0].plot(compare.index, compare["model"], label="Open-Meteo CAMS (model)")
    axes[0].set_ylabel("Daily PM2.5 (µg/m³)"); axes[0].legend()
    axes[0].set_title("Model data vs real station")
    m = max(compare.max().max(), 1)
    axes[1].scatter(compare["station"], compare["model"], s=14)
    axes[1].plot([0, m], [0, m], "k--", lw=1)
    axes[1].set_xlabel("Station"); axes[1].set_ylabel("Model")
    r = compare.corr().iloc[0, 1]
    axes[1].set_title(f"r = {r:.2f}")
    fig.tight_layout(); fig.savefig(path); plt.close(fig)
    return path


def plot_predictions(preds, models, start=None, end=None, path=None, title=None):
    """Actual vs predicted on the test set (optionally zoomed to a date range)."""
    path = path or config.FIG_DIR / "06_test_predictions.png"
    p = preds.loc[start:end]
    fig, ax = plt.subplots(figsize=(13, 4))
    ax.plot(p.index, p["actual"], color="black", lw=1.6, label="actual")
    for m in models:
        ax.plot(p.index, p[m], lw=1, label=m)
    ax.axhline(THAI_STANDARD, ls="--", color="#c0392b", lw=1)
    ax.set_ylabel("PM2.5 tomorrow (µg/m³)")
    ax.set_title(title or "Test set: actual vs predicted")
    ax.legend(ncol=len(models) + 1, fontsize=9)
    fig.tight_layout(); fig.savefig(path); plt.close(fig)
    return path
