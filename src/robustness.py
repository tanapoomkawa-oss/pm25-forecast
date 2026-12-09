"""Seed robustness of the final deep models (a check, NOT a selection step).

Every final deep model was chosen on val and scored on test once with seed 42. Neural nets
also depend on the random start, so here each chosen setting is retrained with seeds 1-5
and scored on val and test. Nothing is chosen from these numbers; they only show how much
of a test-RMSE difference between models could be training noise. The reported final
models stay the seed-42 ones in results/experiments.csv. Results go to
results/seed_robustness.csv (not to experiments.csv, which holds final models only).

    python -m src.robustness      # after lstm, cnn_lstm, ablation
"""
import json

import numpy as np
import pandas as pd

from src import config
from src.lstm import (SEQ_COLS_ALL, SEQ_COLS_PM25, SeqData, build_cnn_lstm, build_lstm,
                      fit, load_features, predict)
from src.metrics import scores

SEEDS = (1, 2, 3, 4, 5)


def models():
    out = []
    for label, build in (("lstm", build_lstm), ("cnn_lstm", build_cnn_lstm)):
        s = json.loads((config.RESULTS_DIR / f"{label}_summary.json").read_text())
        for name, v in s.items():
            target = "delta" if name.endswith("_delta") else "level"
            out.append((name, build, v["params"], target, SEQ_COLS_ALL))
    a = config.RESULTS_DIR / "ablation_summary.json"
    if a.exists():
        for v in json.loads(a.read_text()).values():
            build = build_cnn_lstm if v["base_model"].startswith("cnn") else build_lstm
            target = "delta" if v["base_model"].endswith("_delta") else "level"
            out.append((v["ablation_model"], build, v["params"], target, SEQ_COLS_PM25))
    return out


def main(only=None):
    feat = load_features()
    rows = []
    for name, build, params, target, cols in models():
        if only and name not in only:
            continue
        p = dict(params); w = p.pop("window")
        data = SeqData(feat, w, cols, target)
        for sd in SEEDS:
            model, _ = fit(build, data, p, seed=sd)
            r = {"model": name, "seed": sd}
            for split in ("val", "test"):
                yh = predict(model, data, split)
                r[f"{split}_rmse"] = scores(data.sets[split]["actual"], yh)["rmse"]
            r["test_max_pred"] = float(yh.max())
            rows.append(r)
            print(r, flush=True)
    t = pd.DataFrame(rows)
    f = config.RESULTS_DIR / "seed_robustness.csv"
    if only and f.exists():        # add to the saved table instead of replacing it
        old = pd.read_csv(f)
        t = pd.concat([old[~old["model"].isin(t["model"])], t], ignore_index=True)
    t.to_csv(f, index=False)
    agg = t.groupby("model").agg(val_mean=("val_rmse", "mean"), val_std=("val_rmse", "std"),
                                 test_mean=("test_rmse", "mean"), test_std=("test_rmse", "std"),
                                 test_min=("test_rmse", "min"), test_max=("test_rmse", "max"),
                                 max_pred_mean=("test_max_pred", "mean"))
    print(agg.round(3))
    return agg


if __name__ == "__main__":
    main()
