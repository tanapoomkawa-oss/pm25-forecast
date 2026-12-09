"""Phase 3: LSTM forecaster, tuned on the validation set.

Input  = a window of the last W days. Each time step (day) has:
           today's PM2.5, the 7 weather columns, and the target-day calendar
           (day-of-year sin/cos, burning-season flag).
         The window replaces the hand-made lag / rolling features of the tree models.
Output = tomorrow's daily mean PM2.5, in one of two versions:
           "level": predict PM2.5(t+1) directly
           "delta": predict the change PM2.5(t+1) - PM2.5(t), then add today back
                    (same idea as random_forest_delta: removes the level cap)

Rules (same as Phase 2):
  - chronological split from config.SPLITS; a window may start in the previous split
    (inputs are past days only), but the TARGET day of every sample is inside its split
  - MinMax scalers are fitted on the train split only
  - early stopping on the validation loss, fixed seed, deterministic ops
  - val and test are scored on exactly the same dates as the baselines

    python -m src.lstm            # grid search (both targets), test score, plots
"""
import itertools
import json
import os
import time

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import config
from src.features import WEATHER_COLS, split
from src.metrics import log_experiment, scores

CALENDAR_COLS = ["doy_sin", "doy_cos", "burning_season"]
SEQ_COLS_ALL = ["pm25_lag0"] + WEATHER_COLS + CALENDAR_COLS
SEQ_COLS_PM25 = ["pm25_lag0"] + CALENDAR_COLS          # ablation: no weather

GRID = {"window": [3, 7, 14], "units": [16, 32, 64],
        "lr": [1e-2, 1e-3, 1e-4], "dropout": [0.0, 0.2]}
MAX_EPOCHS = 300
PATIENCE = 20
BATCH = 32


# ------------------------------------------------------------------ data
def load_features():
    return pd.read_csv(config.PROCESSED_DIR / "features.csv", index_col="date",
                       parse_dates=True)


class SeqData:
    """Scaled windows for train / val / test. Fitted on train only."""

    def __init__(self, feat, window, cols=SEQ_COLS_ALL, target="level"):
        self.window, self.cols, self.target = window, cols, target
        parts = split(feat)                       # same row dates as the baselines
        tr_rows = parts["train"]

        x = feat[cols]
        lo, hi = tr_rows[cols].min(), tr_rows[cols].max()
        span = (hi - lo).replace(0, 1.0)
        self.x_scaled = ((x - lo) / span).astype("float32")

        y = feat["target"] - (feat["pm25_lag0"] if target == "delta" else 0)
        ytr = y.loc[tr_rows.index]
        self.y_lo, self.y_span = float(ytr.min()), float(ytr.max() - ytr.min())
        self.y = y
        self.today = feat["pm25_lag0"]

        pos = {d: i for i, d in enumerate(feat.index)}
        xv = self.x_scaled.values
        self.sets = {}
        for name, p in parts.items():
            idx = [pos[d] for d in p.index if pos[d] - window + 1 >= 0]
            X = np.stack([xv[i - window + 1:i + 1] for i in idx])
            keep = ~np.isnan(X).any(axis=(1, 2))          # skip windows with missing days
            idx = np.array(idx)[keep]
            dates = feat.index[idx]
            self.sets[name] = {
                "X": X[keep],
                "y": ((y.iloc[idx].values - self.y_lo) / self.y_span).astype("float32"),
                "dates": dates,
                "actual": feat["target"].iloc[idx].values,
                "today": self.today.iloc[idx].values,
            }
        # the scored sets must match the baselines exactly
        for name in ("val", "test"):
            assert len(self.sets[name]["dates"]) == len(parts[name]), name

    def to_pm25(self, name, y_scaled):
        """Model output (scaled) -> PM2.5 tomorrow (µg/m³)."""
        y = np.asarray(y_scaled).ravel() * self.y_span + self.y_lo
        return y + self.sets[name]["today"] if self.target == "delta" else y


# ------------------------------------------------------------------ models
def _tf():
    import tensorflow as tf
    tf.get_logger().setLevel("ERROR")
    return tf


def build_lstm(window, n_features, units, lr, dropout, **_):
    tf = _tf()
    L = tf.keras.layers
    m = tf.keras.Sequential([
        L.Input((window, n_features)),
        L.LSTM(units),
        L.Dropout(dropout),
        L.Dense(1),
    ])
    m.compile(optimizer=tf.keras.optimizers.Adam(lr), loss="mse")
    return m


def build_cnn_lstm(window, n_features, units, lr, dropout, filters=32, kernel=3, **_):
    """Conv1D finds short local patterns (e.g. a 2-3 day rise); the LSTM reads them in order."""
    tf = _tf()
    L = tf.keras.layers
    m = tf.keras.Sequential([
        L.Input((window, n_features)),
        L.Conv1D(filters, min(kernel, window), padding="same", activation="relu"),
        L.LSTM(units),
        L.Dropout(dropout),
        L.Dense(1),
    ])
    m.compile(optimizer=tf.keras.optimizers.Adam(lr), loss="mse")
    return m


def fit(build, data, params, seed=config.SEED, verbose=0):
    tf = _tf()
    tf.keras.utils.set_random_seed(seed)
    tf.config.experimental.enable_op_determinism()
    tr, va = data.sets["train"], data.sets["val"]
    model = build(window=data.window, n_features=len(data.cols), **params)
    stop = tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=PATIENCE,
                                            restore_best_weights=True)
    # shuffle=True only reorders training windows between epochs, inside the train
    # period. The split itself stays chronological and val/test are never seen.
    hist = model.fit(tr["X"], tr["y"], validation_data=(va["X"], va["y"]),
                     epochs=MAX_EPOCHS, batch_size=BATCH, shuffle=True,
                     callbacks=[stop], verbose=verbose)
    return model, hist.history


def predict(model, data, name):
    return data.to_pm25(name, model.predict(data.sets[name]["X"], verbose=0))


# ------------------------------------------------------------------ tuning
def grid_search(feat, build, label, targets=("level", "delta"), cols=SEQ_COLS_ALL):
    rows = []
    combos = list(itertools.product(*GRID.values()))
    for target in targets:
        cache = {}
        for i, values in enumerate(combos, 1):
            p = dict(zip(GRID.keys(), values))
            w = p.pop("window")
            if w not in cache:
                cache[w] = SeqData(feat, w, cols, target)
            data = cache[w]
            t0 = time.time()
            model, hist = fit(build, data, p)
            va = data.sets["val"]
            s = scores(va["actual"], predict(model, data, "val"))
            rows.append({"target": target, "window": w, **p,
                         **{f"val_{k}": v for k, v in s.items()},
                         "epochs": len(hist["loss"]),
                         "best_epoch": int(np.argmin(hist["val_loss"]) + 1),
                         "seconds": round(time.time() - t0, 1)})
            print(f"[{label} {target} {i}/{len(combos)}] w={w} {p} "
                  f"val_rmse={s['rmse']:.3f} ep={len(hist['loss'])}", flush=True)
    table = pd.DataFrame(rows).sort_values(["target", "val_rmse"])
    table.to_csv(config.RESULTS_DIR / f"tuning_{label}.csv", index=False)
    return table


def best_params(table, target):
    r = table[table["target"] == target].sort_values("val_rmse").iloc[0]
    return {"window": int(r["window"]), "units": int(r["units"]),
            "lr": float(r["lr"]), "dropout": float(r["dropout"])}


def seed_check(feat, build, params, target, cols=SEQ_COLS_ALL, seeds=(1, 2, 3, 4, 5)):
    """Val RMSE of the chosen setting with other seeds (test not touched).
    Shows how much of a difference between models is just training noise."""
    p = dict(params); w = p.pop("window")
    data = SeqData(feat, w, cols, target)
    out = []
    for sd in seeds:
        model, _ = fit(build, data, p, seed=sd)
        out.append(scores(data.sets["val"]["actual"], predict(model, data, "val"))["rmse"])
    return {"seeds": list(seeds), "val_rmse": [round(v, 3) for v in out],
            "mean": round(float(np.mean(out)), 3), "std": round(float(np.std(out)), 3)}


def final_model(feat, build, name, params, target, cols=SEQ_COLS_ALL, notes=""):
    """Train the chosen setting once (seed 42), score val and test once, log both."""
    p = dict(params); w = p.pop("window")
    data = SeqData(feat, w, cols, target)
    model, hist = fit(build, data, p)
    va, te = data.sets["val"], data.sets["test"]
    pv, pt = predict(model, data, "val"), predict(model, data, "test")
    logged = {**params, "target": target, "epochs": len(hist["loss"]),
              "best_epoch": int(np.argmin(hist["val_loss"]) + 1)}
    log_experiment(name, "val", va["actual"], pv, va["dates"], logged, notes)
    row = log_experiment(name, "test", te["actual"], pt, te["dates"], logged, notes)
    return pd.Series(pt, index=te["dates"], name=name), hist, row


# ------------------------------------------------------------------ plots
def plot_tuning(table, label, path):
    params = list(GRID.keys())
    fig, axes = plt.subplots(1, len(params), figsize=(15, 3.8), sharey=True)
    for ax, prm in zip(axes, params):
        for target, color in (("level", "#3b6ea5"), ("delta", "#d1702f")):
            t = table[table["target"] == target]
            g = t.groupby(prm)["val_rmse"]
            xs = [str(v) for v in g.min().index]
            ax.plot(xs, g.min().values, "o-", color=color, label=f"{target}: best")
            ax.plot(xs, g.median().values, "s--", color=color, alpha=0.5,
                    label=f"{target}: median")
        ax.set_xlabel(prm)
        ax.set_title(f"val RMSE by {prm}")
    axes[0].set_ylabel("validation RMSE (µg/m³)")
    axes[0].legend(fontsize=8)
    fig.suptitle(f"{label}: grid search on the validation year (each point = best / median "
                 f"over the other parameters)", fontsize=11)
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


def plot_loss(hist, title, path):
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(hist["loss"], label="train")
    ax.plot(hist["val_loss"], label="validation")
    best = int(np.argmin(hist["val_loss"]))
    ax.axvline(best, ls=":", color="grey", label=f"best epoch {best + 1} (weights kept)")
    ax.set_yscale("log"); ax.set_xlabel("epoch"); ax.set_ylabel("MSE (scaled target)")
    ax.set_title(title); ax.legend()
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


# ------------------------------------------------------------------ main
def run(build, label, title, grid=True):
    """Grid search for both target versions, then one test score per version.
    grid=False reuses the saved results/tuning_<label>.csv (skips the ~1 h search)."""
    feat = load_features()
    if grid:
        table = grid_search(feat, build, label)
    else:
        table = pd.read_csv(config.RESULTS_DIR / f"tuning_{label}.csv")
    summary, preds = {}, {}
    for target in ("level", "delta"):
        params = best_params(table, target)
        name = label if target == "level" else f"{label}_delta"
        pred, hist, row = final_model(
            feat, build, name, params, target,
            notes=f"{title}, target={target}, all features, tuned on val")
        preds[name] = pred
        summary[name] = {"params": params, "seed_check_val": seed_check(feat, build, params, target),
                         **{k: round(v, 3) for k, v in row.items() if isinstance(v, float)}}
        plot_loss(hist, f"{title} ({target}): best setting {params}",
                  config.FIG_DIR / f"{label}_{target}_loss.png")
    plot_tuning(table, title, config.FIG_DIR / f"{label}_tuning.png")
    pd.DataFrame(preds).to_csv(config.RESULTS_DIR / f"predictions_test_{label}.csv",
                               index_label="date")
    (config.RESULTS_DIR / f"{label}_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    return table, summary


def main(grid=True):
    return run(build_lstm, "lstm", "LSTM", grid)


if __name__ == "__main__":
    main()
