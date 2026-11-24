# Seoul Air Stream

A data analysis of fine dust (PM2.5) in Seoul's 25 districts, with an AI forecast inside it: PM2.5 and the chance of
"Bad" air 1, 6, 12, 24 and 48 hours ahead, replayed as a live stream with a forecast map, and an analysis of which
patterns drive the forecast.
**New to the project? Read [PROJECT_GUIDE.md](PROJECT_GUIDE.md) first.**

## Setup (once)

Python 3.10–3.12 is needed (tested with 3.11).

```bash
python -m venv .venv
.venv\Scripts\activate                 # Windows   (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
```

## Run (from this folder, in order)

| Step | Command | Time | Output |
|---|---|---|---|
| 1 | `python 1_prepare.py` | ~15 s | downloads the data, cleans it, builds features → `data/` |
| 2 | `python 2_train.py` | ~4 min | per horizon: LightGBM forecast + alert model, alert cut-offs → `models/` |
| 3 | `python 3_stream.py` | ~1 min | replays all of 2019 hour by hour → `data/stream.sqlite` |
| 4 | `python 4_evaluate.py` | ~1 min | forecast and alert results → `results/summary.md` + CSVs |
| 5 | `python 5_figures.py` | ~30 s | figures 1, 5, 6 (timeline, alerts, worst episode) → `results/figures/` |
| 6 | `python 6_patterns.py` | ~1 min | pattern analysis → `results/patterns.md` + figures 2–4 |
| – | `python -m pytest` | ~5 s | tests (leakage, cleaning, targets, west/east neighbours, alert targets) |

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
