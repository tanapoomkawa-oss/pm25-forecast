"""Final comparison of every model on the same test year (Sep 2025 -> Aug 2026).

Reads the saved test predictions (no model is retrained here) and reports:
  - RMSE / MAE / R² overall, burning season (Jan-Apr target days) and other months
  - RMSE on the top 5 % of days (actual PM2.5 >= the test 95th percentile)
  - highest prediction (can the model reach the 2026 peak of 99.4?)
  - lag on sudden jumps: on the 10 % of days with the biggest rise from today to tomorrow,
    how much of the rise the model predicted (persistence = 0 %, perfect = 100 %)

    python -m src.compare         # after baselines, lstm, cnn_lstm, ablation
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import config
from src.eda import THAI_STANDARD
from src.metrics import scores, season_scores


def load_predictions():
    r = config.RESULTS_DIR
    p = pd.read_csv(r / "predictions_test_baselines.csv", index_col=0, parse_dates=True)
    for f in ("predictions_test_lstm.csv", "predictions_test_cnn_lstm.csv",
              "predictions_test_ablation.csv"):
        if (r / f).exists():
            q = pd.read_csv(r / f, index_col=0, parse_dates=True)
            assert q.index.equals(p.index), f"{f}: dates differ from the baselines"
            p = p.join(q)
    feat = pd.read_csv(config.PROCESSED_DIR / "features.csv", index_col="date",
                       parse_dates=True)
    p["today"] = feat.loc[p.index, "pm25_lag0"]
    return p


def table(p):
    y, today = p["actual"].values, p["today"].values
    top = y >= np.quantile(y, 0.95)
    rise = y - today
    big_rise = rise >= np.quantile(rise, 0.90)
    rows = {}
    for m in [c for c in p.columns if c not in ("actual", "today")]:
        yh = p[m].values
        s = scores(y, yh) | season_scores(p.index, y, yh)
        rows[m] = {
            "rmse": s["rmse"], "mae": s["mae"], "r2": s["r2"],
            "rmse_burning": s["rmse_burning"], "rmse_other": s["rmse_other"],
            "rmse_top5pct": scores(y[top], yh[top])["rmse"],
            "max_pred": yh.max(),
            "rise_captured_pct": 100 * np.mean((yh[big_rise] - today[big_rise]) / rise[big_rise]),
            "rmse_big_rises": scores(y[big_rise], yh[big_rise])["rmse"],
        }
    t = pd.DataFrame(rows).T.sort_values("rmse")
    info = {"n_days": len(y), "top5_threshold": float(np.quantile(y, 0.95)),
            "n_top5": int(top.sum()), "big_rise_threshold": float(np.quantile(rise, 0.90)),
            "n_big_rises": int(big_rise.sum()), "test_max": float(y.max())}
    return t, info


def plot_zoom(p, models, path, start="2026-01-01", end="2026-05-15"):
    q = p.loc[start:end]
    fig, ax = plt.subplots(figsize=(13, 4.5))
    ax.plot(q.index, q["actual"], color="black", lw=2, label="actual")
    styles = ["--", "-", "-", "-"]
    for m, ls in zip(models, styles):
        ax.plot(q.index, q[m], lw=1.2, ls=ls, label=m)
    ax.axhline(THAI_STANDARD, ls=":", color="#c0392b", lw=1)
    ax.axhline(68.5, ls=":", color="grey", lw=1)
    ax.text(q.index[2], 69.5, "training max 68.5", color="grey", fontsize=9)
    ax.set_ylabel("PM2.5 tomorrow (µg/m³)")
    ax.set_title("Burning season 2026 (test): baselines vs deep models")
    ax.legend(ncol=len(models) + 1, fontsize=9, loc="upper left")
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


def plot_bars(t, models, path):
    cols = [("rmse", "overall"), ("rmse_burning", "burning season"),
            ("rmse_other", "other months"), ("rmse_top5pct", "top 5 % days")]
    fig, ax = plt.subplots(figsize=(11, 4))
    w = 0.8 / len(models)
    for i, m in enumerate(models):
        ax.bar(np.arange(len(cols)) + i * w, [t.loc[m, c] for c, _ in cols], w, label=m)
    ax.set_xticks(np.arange(len(cols)) + w * (len(models) - 1) / 2)
    ax.set_xticklabels([n for _, n in cols])
    ax.set_ylabel("test RMSE (µg/m³)"); ax.set_title("Test RMSE by part of the year")
    ax.legend(fontsize=9)
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


def main():
    p = load_predictions()
    t, info = table(p)
    t.round(3).to_csv(config.RESULTS_DIR / "final_comparison.csv", index_label="model")
    print(info)
    with pd.option_context("display.width", 200):
        print(t.round(2))
    deep = [m for m in ("lstm", "lstm_delta", "cnn_lstm", "cnn_lstm_delta") if m in t.index]
    best_deep = sorted(deep, key=lambda m: t.loc[m, "rmse"])[:2] if deep else []
    show = ["persistence", "random_forest_delta"] + best_deep
    plot_zoom(p, show, config.FIG_DIR / "08_test_burning_zoom_deep.png")
    plot_bars(t, show, config.FIG_DIR / "09_rmse_by_season.png")
    return t, info


if __name__ == "__main__":
    main()
