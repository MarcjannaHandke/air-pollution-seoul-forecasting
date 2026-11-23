# Seoul Air Stream

Forecasting fine dust (PM2.5) 1, 3 and 6 hours ahead for Seoul's 25 districts on a live data stream, and detecting
broken air-quality sensors. **New to the project? Read [PROJECT_GUIDE.md](PROJECT_GUIDE.md) first.**

## Setup (once)

Python 3.10–3.12 is needed (torch, river and lightgbm have no wheels for 3.13+ yet).

```bash
python -m venv .venv
.venv\Scripts\activate                 # Windows   (macOS/Linux: source .venv/bin/activate)
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

## Run (from this folder, in order)

| Step | Command | Time | Output |
|---|---|---|---|
| 1 | `python 1_prepare.py` | ~15 s | downloads the data, cleans it, builds features → `data/` |
| 2 | `python 2_train.py` | ~8 min | LightGBM, GRU, Isolation Forest, alert thresholds → `models/` |
| 3 | `python 3_stream.py` | ~15–25 min | replays all of 2019 hour by hour → `data/stream.sqlite` |
| 4 | `python 4_evaluate.py` | ~1 min | all result tables → `results/summary.md` + CSVs |
| 5 | `python 5_figures.py` | ~30 s | charts → `results/figures/` |
| – | `python -m pytest` | ~5 s | tests (leakage, cleaning, online learning order) |

## Live demo (two terminals)

```bash
python 3_stream.py --start "2019-02-25" --end "2019-03-10" --speed 2 --db data/demo.sqlite
streamlit run dashboard.py -- --db data/demo.sqlite
```

The stream replays the big March 2019 fine-dust episode at 2 simulated hours per second. The dashboard updates every
2 seconds. Use a separate `--db` for demos so the full-year results in `data/stream.sqlite` are not overwritten.

## Data

Kaggle [Air Pollution in Seoul](https://www.kaggle.com/datasets/bappekim/air-pollution-in-seoul) (Seoul Open Data
Plaza): hourly SO2, NO2, O3, CO, PM10 and PM2.5 at 25 stations, 2017–2019, with instrument status codes.
`1_prepare.py` downloads the 20 MB zip automatically; no Kaggle account is needed.
