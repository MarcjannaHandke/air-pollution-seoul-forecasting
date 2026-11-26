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
| 2 | `python 2_train.py` | | tune on 2021, refit through 2021, create a unique run folder under `runs/` |
| 3 | `python 3_stream.py` | ~1 min | replays the configured 2022 test year → that run's `results/stream.sqlite` |
| 4 | `python 4_evaluate.py` | ~1 min | forecast and alert results → that run's `results/summary.md` + CSVs |
| 5 | `python 5_figures.py` | ~30 s | figures 1, 5, 6 (timeline, alerts, worst episode) → that run's `results/figures/` |
| 6 | `python 6_patterns.py` | ~1 min | pattern analysis → that run's `results/patterns.md` + figures 2–4 and 7 |
| – | `python -m pytest` | ~5 s | tests (leakage, cleaning, targets, west/east neighbours, alert targets) |

Each `2_train.py` run creates a timestamped folder at `runs/<run-id>/` containing its models and results.
The following pipeline steps use the most recently trained run, so earlier output files are preserved.

## Live demo (two terminals)

```bash
python 3_stream.py --start "2019-02-25" --end "2019-03-10" --speed 2 --db data/demo.sqlite
streamlit run dashboard.py -- --db data/demo.sqlite
```

The stream replays the big March 2019 fine-dust episode at 2 simulated hours per second. The dashboard updates every
2 seconds. Use a separate `--db` for demos; the normal stream database is stored in the active run's results folder.

## Data

Kaggle [Air Pollution in Seoul](https://www.kaggle.com/datasets/bappekim/air-pollution-in-seoul) (Seoul Open Data
Plaza): hourly SO2, NO2, O3, CO, PM10 and PM2.5 at 25 stations, 2017–2019, with instrument status codes.
`1_prepare.py` downloads the 20 MB zip automatically; no Kaggle account is needed.
Any `data/raw/AIR_HOUR_YYYY.csv` files are normalized from long format and used instead of the legacy source for
their matching years when `1_prepare.py` runs. The model uses 2010–2017 for early stopping, 2018 for validation and
alert-threshold tuning, refits through 2018, and tests on 2019. Edit `split` in `config.yaml` to change these years.
LightGBM uses `device_type: auto` by default: it probes the OpenCL GPU backend once and falls back to CPU when no
compatible GPU is available. Set it to `cpu` or `gpu` to select a device explicitly.

Weather: hourly temperature, humidity, rain, pressure, wind and mixing height for central Seoul from the
[Open-Meteo historical weather API](https://open-meteo.com/en/docs/historical-weather-api) (ERA5 reanalysis),
also downloaded automatically by `1_prepare.py` (no account). Weather data by Open-Meteo.com, CC BY 4.0.
For an idealized upper-bound experiment, set `features.future_weather: true` in `config.yaml`, then rerun preparation
and training. This gives each horizon the actual ERA5 weather at its target hour; it is not a forecast and is not
available operationally. The default is `false`.
