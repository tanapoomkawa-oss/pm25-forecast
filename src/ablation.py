"""Phase 4: weather ablation for the best deep model.

Picks the best deep model by VALIDATION RMSE (LSTM or CNN-LSTM, level or delta), then
trains it again with the same settings but PM2.5-only inputs (PM2.5 + calendar, no
weather). The difference shows what the weather adds. Test is scored once.

The same ablation is also run for the plain LSTM (level), the model we present as the
final deep model, so the weather question is answered for it too.

    python -m src.ablation        # after src.lstm and src.cnn_lstm
"""
import json

import pandas as pd

from src import config
from src.lstm import (SEQ_COLS_PM25, build_cnn_lstm, build_lstm, final_model,
                      load_features, seed_check)

BUILDERS = {"lstm": build_lstm, "cnn_lstm": build_cnn_lstm}


def pick_best():
    """Best (architecture, target) by the val RMSE of the final seed-42 model."""
    log = pd.read_csv(config.RESULTS_DIR / "experiments.csv")
    best = None
    for label in BUILDERS:
        summary = json.loads((config.RESULTS_DIR / f"{label}_summary.json").read_text())
        for name, s in summary.items():
            v = log[(log["model"] == name) & (log["split"] == "val")]["rmse"].iloc[-1]
            if best is None or v < best[3]:
                target = "delta" if name.endswith("_delta") else "level"
                best = (label, name, target, v, s["params"])
    return best


def ablate(feat, label, name, target, params, val_rmse=None):
    abl = f"{name}_pm25_only"
    pred, _, row = final_model(feat, BUILDERS[label], abl, params, target, SEQ_COLS_PM25,
                               notes=f"ablation of {name}: no weather, same settings")
    seeds = seed_check(feat, BUILDERS[label], params, target, SEQ_COLS_PM25)
    out = {"base_model": name, "base_val_rmse": val_rmse, "params": params,
           "ablation_model": abl, "seed_check_val": seeds,
           **{k: round(v, 3) for k, v in row.items() if isinstance(v, float)}}
    return pred, out


def main():
    feat = load_features()
    label, name, target, val_rmse, params = pick_best()
    print(f"best deep model on val: {name} (val RMSE {val_rmse:.3f}) {params}")
    pred, out = ablate(feat, label, name, target, params, round(val_rmse, 3))
    preds = [pred]
    summary = {"best_on_val": out}
    if name != "lstm":
        lstm_params = json.loads((config.RESULTS_DIR / "lstm_summary.json").read_text())["lstm"]["params"]
        pred2, out2 = ablate(feat, "lstm", "lstm", "level", lstm_params)
        preds.append(pred2)
        summary["lstm_level"] = out2
    pd.concat(preds, axis=1).to_csv(config.RESULTS_DIR / "predictions_test_ablation.csv",
                                    index_label="date")
    (config.RESULTS_DIR / "ablation_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    main()
