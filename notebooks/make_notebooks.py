"""Generates the Colab notebooks from code, so they stay in sync with src/.
    python notebooks/make_notebooks.py
"""
from pathlib import Path

import nbformat as nbf

HERE = Path(__file__).parent
REPO = "https://github.com/tanapoomkawa-oss/pm25-forecast.git"

SETUP = f'''# --- Setup (Colab) ---------------------------------------------------------
# If the repo is private, use a URL with your own GitHub token, or upload the
# repo folder to Colab instead of cloning.
import os, sys
REPO_URL = "{REPO}"
if not os.path.exists("pm25-forecast") and not os.path.exists("src"):
    !git clone -q $REPO_URL
if os.path.exists("pm25-forecast"):
    %cd pm25-forecast
!pip install -q -r requirements.txt
sys.path.insert(0, ".")'''


def nb01():
    md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
    cells = [
        md("# 01 · Data pipeline: raw data → clean daily table → features\n"
           "**Project:** Forecasting tomorrow's PM2.5 in Chiang Mai\n\n"
           "This notebook covers the **Data** part of the rubric (raw internet data + our own processing).\n"
           "Every step prints what it changed, so the numbers can go straight into the slides."),
        code(SETUP),
        md("## 1. Download raw data\n"
           "- Open-Meteo Air Quality API (CAMS): hourly PM2.5, PM10\n"
           "- Open-Meteo Historical Weather API: hourly temperature, humidity, wind, rain, pressure\n"
           "- Air4Thai (PCD): hourly PM2.5 from real stations 35t and 36t, recent months only, used for validation\n\n"
           "Raw JSON is saved unchanged in `data/raw/`."),
        code("from src import download\n"
             "download.download_open_meteo()\n"
             "try:\n    download.download_air4thai()\n"
             "except Exception as e:\n    print('Air4Thai failed (optional):', e)\n"
             "!ls -la data/raw | head -30"),
        md("## 2. Look at the raw data first\nBefore cleaning: how big is it, what is missing?"),
        code("from src.clean import load_open_meteo\n"
             "raw = load_open_meteo()\n"
             "print(raw.shape)\n"
             "display(raw.head())\n"
             "display(raw.describe().T)\n"
             "print('missing values per column:')\n"
             "print(raw.isna().sum())"),
        md("## 3. Clean → daily → features → split\n"
           "Cleaning rules (see `src/clean.py`):\n"
           "1. Remove duplicate timestamps\n"
           "2. Put every hour on a regular grid so gaps become visible\n"
           "3. Remove impossible values (PM2.5 < 0 or > 1000)\n"
           "4. Remove single-hour spikes (Hampel filter, k = 6, so real haze episodes are kept)\n"
           "5. Interpolate only short gaps (≤ 3 h); longer gaps stay missing\n"
           "6. Hourly → daily: mean, rain = sum, wind = vector mean; a day needs ≥ 18 valid hours\n\n"
           "Target = **tomorrow's daily mean PM2.5**. Split is chronological: "
           "train Sep 2022–Aug 2024, val Sep 2024–Aug 2025, test Sep 2025–Aug 2026."),
        code("from src import build_dataset\n"
             "hourly, daily, feat, parts, report, validation = build_dataset.main()"),
        code("import pandas as pd\n"
             "pd.Series(report).to_frame('value')"),
        md("## 4. Plots"),
        code("from IPython.display import Image, display\n"
             "import glob\n"
             "for f in sorted(glob.glob('results/figures/0*.png')):\n"
             "    print(f); display(Image(f))"),
        md("## 5. Is the model data realistic? Compare with real Air4Thai sensors\n"
           "Open-Meteo PM2.5 comes from the CAMS atmospheric model, not a sensor. "
           "Here we measure how far it is from real station readings over the days both exist."),
        code("pd.DataFrame(validation).T"),
        md("## 6. Notes for the log\nCopy the cleaning report and validation numbers into `docs/PROJECT_LOG.md`."),
    ]
    nb = nbf.v4.new_notebook(cells=cells)
    nb.metadata["colab"] = {"provenance": []}
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3"}
    nbf.write(nb, HERE / "01_data_pipeline.ipynb")


def nb02():
    md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
    cells = [
        md("# 02 · Models: baselines → LSTM → CNN-LSTM → comparison\n"
           "**Project:** Forecasting tomorrow's PM2.5 in Chiang Mai\n\n"
           "Covers the **Technique**, **Tuning** and **Analysis** rows of the rubric.\n"
           "Same chronological split for every model: train Sep 2022–Aug 2024, "
           "val Sep 2024–Aug 2025, test Sep 2025–Aug 2026. Tune on val, score test once."),
        code(SETUP + "\n!pip install -q tensorflow"),
        md("## 0. Build the dataset (Phase 1)\nUses the raw JSON already in `data/raw/`."),
        code("from src import build_dataset\n_ = build_dataset.main()"),
        md("## 1. Baselines (Phase 2)\nPersistence, seasonal curve fit, Decision Tree, Random Forest, "
           "and the tree models trained on the day-to-day change (`_delta`)."),
        code("from src import baselines\nbaselines.main(); baselines.plots()"),
        md("## 2. LSTM + grid search (Phase 3)\n"
           "Grid: window {3, 7, 14} × units {16, 32, 64} × learning rate {1e-2, 1e-3, 1e-4} × "
           "dropout {0, 0.2}, for two targets (level and change) = 108 trainings.\n\n"
           "**`RUN_GRID = False`** reuses the saved tuning table (`results/tuning_lstm.csv`) and only "
           "retrains the two best settings (a few minutes). Set it to `True` to redo the full "
           "search (about 1 h on CPU)."),
        code("RUN_GRID = False\nfrom src import lstm\ntable, summary = lstm.main(grid=RUN_GRID)\n"
             "table.groupby('target').head(5)"),
        code("from IPython.display import Image, display\n"
             "for f in ['lstm_tuning', 'lstm_level_loss', 'lstm_delta_loss']:\n"
             "    display(Image(f'results/figures/{f}.png'))"),
        md("## 3. CNN-LSTM (Phase 4)\nConv1D (32 filters, kernel 3) in front of the LSTM, same grid."),
        code("from src import cnn_lstm\ntable_c, summary_c = cnn_lstm.main(grid=RUN_GRID)\n"
             "table_c.groupby('target').head(5)"),
        code("for f in ['cnn_lstm_tuning', 'cnn_lstm_level_loss', 'cnn_lstm_delta_loss']:\n"
             "    display(Image(f'results/figures/{f}.png'))"),
        md("## 4. Ablation: does weather help?\nBest deep model (chosen on val), retrained with PM2.5 + calendar only."),
        code("from src import ablation\nabl = ablation.main()"),
        md("## 4b. Seed check (optional, ~15 min)\n"
           "Retrains every final deep setting with seeds 1-5. A check only: nothing is chosen "
           "from it. It shows the LSTM win is not seed luck."),
        code("RUN_SEEDS = False\nimport pandas as pd\nif RUN_SEEDS:\n    from src import robustness\n"
             "    robustness.main()\n"
             "pd.read_csv('results/seed_robustness.csv').groupby('model')[['val_rmse', 'test_rmse']]"
             ".agg(['mean', 'std', 'min', 'max']).round(2)"),
        md("## 5. Final comparison on the test year\n"
           "- `rmse_top5pct`: the 5 % highest-PM2.5 days\n"
           "- `max_pred`: can the model reach the 2026 peak (99.4)? Training max was 68.5\n"
           "- `rise_captured_pct`: on the 10 % biggest day-to-day rises, how much of the rise "
           "was predicted (persistence = 0 %)"),
        code("from src import compare\nt, info = compare.main()\nprint(info)\nt.round(2)"),
        code("for f in ['08_test_burning_zoom_deep', '09_rmse_by_season', '05_validation_35t']:\n"
             "    display(Image(f'results/figures/{f}.png'))"),
        md("## 6. Notes\nThe numbers and their explanation are in `docs/PROJECT_LOG.md` (Phase 3–5 entries). "
           "Retraining on Colab can differ slightly from the logged run (different CPU/GPU and "
           "library versions), but the ranking should hold."),
    ]
    nb = nbf.v4.new_notebook(cells=cells)
    nb.metadata["colab"] = {"provenance": []}
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3"}
    nbf.write(nb, HERE / "02_models.ipynb")


if __name__ == "__main__":
    nb01()
    nb02()
    print("written")
