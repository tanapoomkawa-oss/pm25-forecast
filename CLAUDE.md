# CLAUDE.md: handoff notes for Claude Code

ML & DL class group project: **forecast tomorrow's daily mean PM2.5 in Chiang Mai.**
Graded by a rubric that is summarised in `docs/RUBRIC.md`. Aim for the top band (25) on every row.
Read `docs/PROJECT_LOG.md` first. It records every decision, result and open item.
Then read `docs/DATA.md`.

## Current state (2026-12-09, after Phase 5)
- Phases 0–5 done on real data. Final best model: **LSTM (level)**, window 14, 64 units, lr 1e-2,
  dropout 0.2. Test RMSE 5.84 (seeds 1–5: 5.81 ± 0.05) vs random_forest_delta 6.03 and
  persistence 6.49. Full table: `results/final_comparison.csv`. Analysis: Phase 5 entry in
  `docs/PROJECT_LOG.md`.
- Air4Thai validation done: CAMS bias ±2 µg/m³, but daily r only 0.13–0.29 (Oct–Nov 2026).
- Next: **Phase 6, video** (Colab notebooks 01 and 02 rerun everything).

## Commands
```bash
pip install -r requirements.txt        # + tensorflow for Phase 3-4
python -m src.download                 # raw data (already committed in data/raw/)
python -m src.build_dataset            # Phase 1: clean -> daily -> features -> figures
python -m src.baselines                # Phase 2: baselines, tuning, plots
python -m src.lstm                     # Phase 3: LSTM grid (~1 h CPU), test score, plots
python -m src.cnn_lstm                 # Phase 4: CNN-LSTM grid (~1 h CPU)
python -m src.ablation                 # Phase 4: weather ablation
python -m src.robustness               # seed check (seeds 1-5), check only
python -m src.compare                  # final table + figures 08-09
python -m pytest -q                    # tests (synthetic data, offline)
python notebooks/make_notebooks.py     # regenerate Colab notebooks
```

## Rules for this repo
- Split is **chronological** (`src/config.py: SPLITS`). Fit on train, tune on val, score test
  once. Never shuffle; fit scalers on train only.
- Log every model run with `src.metrics.log_experiment` → `results/experiments.csv`.
  Keep tuning tables in `results/tuning_*.csv` and figures in `results/figures/`.
- Compare every new model against **persistence** and **random_forest_delta**, overall and
  in the burning season (Jan–Apr).
- Known traps: trees can't predict above the training max (train peak 68.5, test peak 99.4).
  Models lag sudden jumps by one day. The LSTM should be judged on both.
- After each step, add a dated entry to `docs/PROJECT_LOG.md` (what was done, numbers,
  decisions, next) and update the status table in `README.md`. Then commit and push.
- Commit messages: short summary line, then bullets.

## Suggested Phase 3 plan
1. `src/lstm.py`: build sequences (window W days of daily features → tomorrow), MinMax scaler
   fitted on train, Keras LSTM, early stopping on val, seed fixed.
2. Predict the change (like `random_forest_delta`) as well as the level, and compare.
3. Grid: window {3, 7, 14}, units {16, 32, 64}, learning rate {1e-2, 1e-3, 1e-4},
   dropout {0, 0.2}. Save the table and a plot of val RMSE for each parameter.
4. Phase 4: Conv1D → LSTM (CNN-LSTM) and a PM2.5-only vs all-features ablation.
