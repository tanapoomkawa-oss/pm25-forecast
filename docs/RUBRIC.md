# Rubric plan

The scale is assumed to be 100 (4 rows × 25), scaled to 20 course points.
**Target: 25 on every row.** We need at least 75/100 (15/20).

| Rubric row | Top band (25) | How this project hits it | Evidence |
|---|---|---|---|
| Technique | 2+ techniques, compared or combined | Persistence baseline, curve fitting, Decision Tree / Random Forest, LSTM, CNN-LSTM, all on the same test set | `results/experiments.csv`, comparison table |
| Data | Raw internet data with processing / PM2.5 | Raw Open-Meteo + Air4Thai JSON, 6 cleaning steps with counts, our own features | `docs/DATA.md`, `results/cleaning_report.json` |
| Analysis | Shows understanding of results | Error by season, predicted vs actual, feature importance, model vs sensor bias, why LSTM wins or loses | Phase 5 notebook |
| Tuning | Tuning **and** another technique to improve | LSTM grid (window, units, learning rate, dropout), then CNN-LSTM + weather ablation | Phase 3–4 tables and plots |
| Video | required | ~8–10 min, each member presents their part | — |

## Team roles (fill in names)

| Role | Person | Owns |
|---|---|---|
| P1 Data | | Phase 1, data slides |
| P2 Models | | Phases 2–4 |
| P3 Analysis + video | | Phases 5–6 |
