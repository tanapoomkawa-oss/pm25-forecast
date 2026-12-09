"""Phase 2: baseline models, all on the same chronological split.

  1. Persistence        tomorrow = today (the bar every model must beat)
  2. Curve fitting      seasonal curve: sum of sine/cosine harmonics of day-of-year,
                        fitted with scipy.optimize.curve_fit
  3. Decision Tree      tuned on the validation set (max_depth, min_samples_leaf)
  4. Random Forest      tuned on the validation set (n_estimators, max_depth)
  + ablation: best tree models with PM2.5-only features (no weather)

Rules: fit on train, choose settings on val, test is scored once with the chosen settings.
    python -m src.baselines
"""
import itertools
import json

import numpy as np
import pandas as pd
from scipy.optimize import curve_fit
from sklearn.ensemble import RandomForestRegressor
from sklearn.tree import DecisionTreeRegressor

from src import config
from src.features import feature_columns, pm25_only_columns, split
from src.metrics import log_experiment, scores


def load_parts():
    feat = pd.read_csv(config.PROCESSED_DIR / "features.csv", index_col="date",
                       parse_dates=True)
    return feat, split(feat)


# ------------------------------------------------------------ curve fitting
def _harmonics(doy, a0, a1, b1, a2, b2, a3, b3):
    w = 2 * np.pi * doy / 365.25
    return (a0 + a1 * np.cos(w) + b1 * np.sin(w) + a2 * np.cos(2 * w) + b2 * np.sin(2 * w)
            + a3 * np.cos(3 * w) + b3 * np.sin(3 * w))


def fit_curve(train):
    doy = (train.index + pd.Timedelta(days=1)).dayofyear.values
    params, _ = curve_fit(_harmonics, doy, train["target"].values, p0=np.zeros(7))
    return params


def predict_curve(params, part):
    doy = (part.index + pd.Timedelta(days=1)).dayofyear.values
    return _harmonics(doy, *params)


# ------------------------------------------------------------ tuning helper
def tune(make_model, grid, parts, cols, name):
    """Try every setting in `grid`; keep the one with the lowest validation RMSE."""
    tr, va = parts["train"], parts["val"]
    rows = []
    for values in itertools.product(*grid.values()):
        p = dict(zip(grid.keys(), values))
        m = make_model(**p).fit(tr[cols], tr["target"])
        rows.append({**p, **{f"val_{k}": v for k, v in
                             scores(va["target"], m.predict(va[cols])).items()}})
    table = pd.DataFrame(rows).sort_values("val_rmse")
    table.to_csv(config.RESULTS_DIR / f"tuning_{name}.csv", index=False)
    best = {k: (int(v) if isinstance(v, (np.integer, float)) and float(v).is_integer() else v)
            for k, v in table.iloc[0][list(grid.keys())].items()}
    best = {k: (None if pd.isna(v) else v) for k, v in best.items()}
    return best, table


def _make_tree(**p):
    return DecisionTreeRegressor(random_state=config.SEED, **p)


def _make_forest(**p):
    return RandomForestRegressor(random_state=config.SEED, n_jobs=-1, **p)


TREE_GRID = {"max_depth": [2, 3, 4, 5, 6, 8, 10, None], "min_samples_leaf": [1, 5, 10, 20]}
FOREST_GRID = {"n_estimators": [100, 300], "max_depth": [4, 6, 8, None],
               "min_samples_leaf": [1, 5, 10]}


def main():
    feat, parts = load_parts()
    tr, va, te = parts["train"], parts["val"], parts["test"]
    cols_all, cols_pm = feature_columns(feat), pm25_only_columns(feat)
    preds = pd.DataFrame({"actual": te["target"]})
    summary = {}

    def record(name, model_pred_val, model_pred_test, params=None, notes=""):
        log_experiment(name, "val", va["target"], model_pred_val, va.index, params, notes)
        row = log_experiment(name, "test", te["target"], model_pred_test, te.index, params, notes)
        preds[name] = model_pred_test
        summary[name] = {k: round(v, 3) for k, v in row.items()
                         if isinstance(v, float)} | {"params": params or {}}

    # 1. persistence
    record("persistence", va["pm25_lag0"].values, te["pm25_lag0"].values,
           notes="tomorrow = today")

    # 2. seasonal curve fit
    cp = fit_curve(tr)
    record("curve_fit_seasonal", predict_curve(cp, va), predict_curve(cp, te),
           {"harmonics": 3}, "PM2.5 vs day-of-year only")

    # 3-4. trees, tuned on val, with all features and with PM2.5 only (ablation)
    importances = {}
    for label, make, grid in (("decision_tree", _make_tree, TREE_GRID),
                              ("random_forest", _make_forest, FOREST_GRID)):
        for suffix, cols in (("", cols_all), ("_pm25_only", cols_pm)):
            name = label + suffix
            best, _ = tune(make, grid, parts, cols, name)
            m = make(**best).fit(tr[cols], tr["target"])
            record(name, m.predict(va[cols]), m.predict(te[cols]), best,
                   "all features" if not suffix else "ablation: no weather")
            if not suffix:
                importances[name] = pd.Series(m.feature_importances_, index=cols) \
                    .sort_values(ascending=False).round(4).to_dict()

        # Improvement: predict the CHANGE (tomorrow - today), then add today back.
        # A tree can only output values it saw in training (train max ~68 ug/m3),
        # so it can't reach the 2026 peaks (~99). Predicting the change removes that cap.
        name = label + "_delta"
        dparts = {k: v.assign(target=v["target"] - v["pm25_lag0"]) for k, v in parts.items()}
        best, _ = tune(make, grid, dparts, cols_all, name)
        m = make(**best).fit(tr[cols_all], dparts["train"]["target"])
        record(name, va["pm25_lag0"].values + m.predict(va[cols_all]),
               te["pm25_lag0"].values + m.predict(te[cols_all]), best,
               "target = change from today; prediction = today + change")
        importances[name] = pd.Series(m.feature_importances_, index=cols_all) \
            .sort_values(ascending=False).round(4).to_dict()

    preds.to_csv(config.RESULTS_DIR / "predictions_test_baselines.csv")
    (config.RESULTS_DIR / "feature_importance.json").write_text(json.dumps(importances, indent=2))
    (config.RESULTS_DIR / "baselines_summary.json").write_text(json.dumps(summary, indent=2))
    table = pd.DataFrame(summary).T[["rmse", "mae", "r2", "rmse_burning", "rmse_other"]]
    print(table.sort_values("rmse"))
    return table



def plots():
    from src import eda
    p = pd.read_csv(config.RESULTS_DIR / "predictions_test_baselines.csv",
                    index_col=0, parse_dates=True)
    models = ["persistence", "random_forest", "random_forest_delta"]
    eda.plot_predictions(p, models)
    eda.plot_predictions(p, models, "2026-01-01", "2026-05-15",
                         config.FIG_DIR / "07_test_burning_zoom.png",
                         "Burning season 2026 (test): the plain forest can't go above ~56")


if __name__ == "__main__":
    main()
    plots()
