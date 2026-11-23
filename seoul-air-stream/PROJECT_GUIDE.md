# Project guide: Seoul Air Stream

This guide is for the team. It explains what the project does, how the pieces fit together, and what every file
contains, so that each of us can present any part of it.

---

## 1. The project in one minute

**Problem.** Seoul issues fine-dust (미세먼지) warnings when PM2.5 gets high. A warning a few hours earlier gives
people time to wear a mask or change plans, and gives the city time to act.

**What we built.** We take three years (2017–2019) of hourly readings from Seoul's 25 district stations and replay
2019 **as if it were happening live**, one hour at a time. For every hour and every district:

1. several models **forecast PM2.5 1, 3 and 6 hours ahead**;
2. an **alert** is raised if the forecast says the air will be "Bad" (above 35 µg/m³).

Everything appears on a **live dashboard** with a chart, a map and the alerts.

**Where AI is used (the course theme).**

| Stage of the data analysis | AI technique |
|---|---|
| Analysis | LightGBM (gradient boosting) and River (online learning that adapts as data arrives) |
| Presentation | Live dashboard driven by the model forecasts and alerts |

Data preparation is rule-based: the dataset's own instrument status codes tell us which readings to discard.

---

## 2. Research questions and how we answer them

| Question | How we answer it | Where the answer is |
|---|---|---|
| **RQ1** How accurately can PM2.5 be forecast 1–6 h ahead, and how much does machine learning (LightGBM) improve on "no change" (persistence)? | Compare each model's error at each horizon against persistence | `results/forecast_*.csv`, figure 4 |
| **RQ2** Does a model that keeps learning (online) beat a model trained once, across the seasons? | Compare month by month through 2019: LightGBM (trained once) vs River (learns every hour) | `results/mae_by_month.csv`, `drift_by_month.csv`, figure 5 |
| Practical value: do we warn in time? | Precision/recall of "Bad" alerts; the 10 worst days of 2019 | `alerts_test_2019H2.csv`, `worst_days_h6.csv` |

---

## 3. The data

Kaggle dataset *Air Pollution in Seoul*, originally from the Seoul Open Data Plaza.

| File | Content |
|---|---|
| `Measurement_summary.csv` | 647,511 rows: one per station and hour, with SO2, NO2, O3, CO (ppm), PM10 and PM2.5 (µg/m³) |
| `Measurement_info.csv` | 3.9 M rows: one per station, hour and pollutant, with the **instrument status code** |
| `Measurement_item_info.csv` | Thresholds of the air-quality bands (PM2.5: Good ≤ 15, Normal ≤ 35, Bad ≤ 75, Very bad above) |
| `Measurement_station_info.csv` | Name and coordinates of the 25 stations |

**Status codes:** 0 normal, 1 needs calibration, 2 abnormal, 4 power cut, 8 under repair, 9 abnormal data.
Any code other than 0 means the sensor had a problem (42,460 station-hours), so we discard those readings.

**Data problems we fix:** 1.4 % of station-hours are missing, about 0.6 % of values are −1 (invalid), and 3 % of
PM2.5 values come from faulty sensors. Faulty readings can be absurd (up to 6,256 µg/m³); once they are removed the
maximum is 204.

**Why the data size is justified:** fine dust is seasonal (bad in winter and spring). Training needs two full years
to see two seasonal cycles, and testing needs a whole further year to see every season. That gives
657,000 station-hours, 118,275 "Bad" hours and 15,381 "Very bad" hours.

---

## 4. How it works: the pipeline

```
                        ┌───────────────────────── config.yaml (all settings) ─────────────────────────┐
                        ▼                                                                               ▼
 Kaggle zip ─► 1_prepare.py ─► data/hourly.parquet     (clean readings)
                    │          data/features.parquet   (inputs for forecasting + targets)
                    ▼
               2_train.py  ─► models/  LightGBM ×3 horizons, alert thresholds
                    ▼
               3_stream.py ─► data/stream.sqlite  (readings, forecasts, alerts, drift)
                    │   ▲  replays 2019 hour by hour; River learns online inside this loop
                    │   └─────────────── dashboard.py reads it live (Streamlit)
                    ▼
               4_evaluate.py ─► results/summary.md + *.csv
                    ▼
               5_figures.py  ─► results/figures/*.png
```

All reusable logic lives in the package `seoulair/`. The numbered scripts only call it in order.

### The three ideas that make it correct

1. **Never use the future.** A feature at hour *t* only uses readings up to *t*. We do not interpolate gaps, because
   interpolation uses the *next* reading. Gaps of up to 6 h are filled with the last known value instead. A test
   (`test_features_never_use_the_future`) overwrites all future values with 999 and checks that no past feature changes.
2. **Split by time, never randomly.** Train on 2017–2018, validate on Jan–Jun 2019 (to choose settings), and test on
   Jul–Dec 2019. A random split would leak future information into training and make results look too good.
3. **Predict first, then learn (prequential evaluation).** In the stream, every model forecasts before the truth is
   known. The online model learns from a 6-hour forecast only 6 hours later, when that hour's reading arrives.

Because of idea 1, the stream does not need to recompute features every hour: they are computed once, and the
stream replays them. The test above proves the result is identical, and the stream runs about 2.5× faster (~13 simulated hours per second).

---

## 5. The models, in plain words

All forecasts are made for log(1 + PM2.5) and converted back. The log stops the rare huge spikes from dominating
training.

| Model | Idea | Why it is in the project |
|---|---|---|
| **Persistence** | "In 6 hours it will be the same as now." | The bar every model must beat. It is surprisingly hard to beat. |
| **LightGBM** | Many small decision trees, each fixing the errors of the previous ones. Inputs: the last 24 h of PM2.5, 2 days and 1 week ago, rolling averages, other pollutants, the 4 neighbouring districts, the city average, hour, weekday and month. | The main model for RQ1: strong, fast, standard for tabular data, and it shows which inputs matter. |
| **River ARF** | An adaptive random forest that updates itself with every new reading. ADWIN watches its error and reports **drift** when the error level changes, for example when a dust season starts. | The online-learning model for RQ2. |

**Alert threshold:** forecasts of log values tend to stay near typical levels, so "forecast > 35" misses many Bad
hours. `2_train.py` picks the cut-off with the best F1 score on the validation period (it ends up below 35). The
evaluation reports both the plain and the tuned cut-off.

---

## 6. Every file and how they connect

### Settings and documentation

| File | What it contains | Used by |
|---|---|---|
| `config.yaml` | Every setting: forecast horizons, train/validation/test dates, lags, model sizes, alert level | all scripts via `load_config()` |
| `README.md` | Installation and the run commands | people |
| `PROJECT_GUIDE.md` | This document | people |
| `requirements.txt` | Python packages | `pip install -r` |

### Package `seoulair/` (the logic)

| File | Functions / classes | What they do |
|---|---|---|
| `data.py` | `ROOT, DATA, MODELS, RESULTS, DB`, `POLLUTANTS` | All folder paths and the pollutant list in one place |
| | `load_config()` | Reads `config.yaml` |
| | `download()` | Downloads and unzips the Kaggle data if it is not there yet |
| | `load_raw()` | Reads the 4 CSVs; turns the long status file into one status column per pollutant and joins it on |
| | `clean()` | Builds the full hourly grid (25 stations × 26,280 hours); sets negative values and readings with status ≠ 0 to missing; keeps the original value as `raw_*`; adds `fault_code` (largest status code of the hour) and `fault` |
| `features.py` | `neighbours()` | The 4 nearest stations of each station (from coordinates) |
| | `build_features()` | The forecasting table: lags, rolling statistics, other pollutants, neighbour and city averages, calendar, plus the targets `y_h1, y_h3, y_h6` (the true values 1/3/6 h later) |
| | `feature_columns()` | Which columns are model inputs |
| | `split()` | Chronological train / validation / test split |
| `models.py` | `persistence()` | The "no change" baseline |
| | `train_lightgbm()` | Trains one LightGBM for one horizon with early stopping on validation |
| | `OnlineForecaster` | River model per horizon: `predict()` stores what it predicted, `learn()` trains on it once the truth arrives; ADWIN drift log |
| `style.py` | colours | Same colour per model in the dashboard and all figures |

### Scripts (run in order)

| File | Reads | Writes | What happens |
|---|---|---|---|
| `1_prepare.py` | `data/raw/*.csv` | `data/hourly, features, stations, items .parquet` | download → `load_raw` → `clean` → `build_features` |
| `2_train.py` | `features.parquet` | `models/*`, `results/feature_importance.csv` | trains one LightGBM per horizon, tunes the alert thresholds, saves feature importance |
| `3_stream.py` | `data/*.parquet`, `models/*` | `data/stream.sqlite` | computes the batch-model forecasts, warms up River on Oct–Dec 2018, then loops over every hour of 2019: River learns and predicts, and all readings, forecasts, alerts and drift events are written to SQLite |
| `4_evaluate.py` | `stream.sqlite`, `features.parquet`, `models/` | `results/*.csv`, `results/summary.md` | all result tables (see section 7) |
| `5_figures.py` | `results/*.csv`, `data/`, `stream.sqlite` | `results/figures/*.png` | 7 figures for slides and paper |
| `dashboard.py` | `stream.sqlite` (live) | — | Streamlit app: KPI tiles, measured vs forecast chart, district map, alert list |
| `tests/test_pipeline.py` | synthetic data | — | 4 tests: cleaning, **no future leakage**, targets exactly h hours ahead, online model learns only when the truth arrives |

### The SQLite database (`data/stream.sqlite`)

| Table | One row per | Columns |
|---|---|---|
| `readings` | station-hour | measured (clean) PM2.5 |
| `predictions` | station-hour × horizon × model | time made, target time, forecast |
| `alerts` | forecast above the alert threshold | station, horizon, forecast |
| `drift` | ADWIN detection | time, horizon |
| `meta` | — | last streamed hour (the dashboard uses it as "now") |

---

## 7. Results tables (`results/summary.md`)

| Table | Answers |
|---|---|
| `forecast_test_2019H2` / `forecast_all_2019` | MAE, RMSE and skill (= % better than persistence) for every model and horizon (RQ1) |
| `mae_by_month` | Error month by month: batch vs online (RQ2) |
| `drift_by_month` | When ADWIN detected changes (RQ2) |
| `alerts_test_2019H2` | Precision / recall / F1 of "Bad" alerts, plain and tuned threshold |
| `worst_days_h6` | The 10 worst fine-dust days: error and share of Bad hours caught 6 h ahead |
| `districts` | Which districts have the most Bad hours, and whether the model is worse there |

**What we already know (first LightGBM run, test Jul–Dec 2019):** LightGBM beats persistence, but only by about
2 % at 1 h and 6 % at 6 h. With the plain "> 35" rule it caught only ~40 % of Bad hours 6 h ahead, which is why the
alert threshold is now tuned. The full results for all models come from the full stream run (steps 3–4).

---

## 8. Known limitations (say these before someone else does)

* **No weather data.** Wind and rain drive how dust builds up and clears, so without them the gain over persistence
  stays small. Adding KMA weather data is the obvious next step.
* **The test half-year (Jul–Dec) is the calm season.** We therefore also report all of 2019, which includes the record
  March 2019 episode. Note that Jan–Jun was used for validation (early stopping, thresholds).
* **Online vs batch is not perfectly fair:** River is warmed up on 3 months of 2018, while LightGBM sees 2 years.
  A full warm-up would take much longer to run.
* **Cleaning trusts the status codes:** readings flagged by the instrument are discarded even when they look
  plausible (code 9 readings often do), and unflagged faulty readings would stay in the data.
* **No significance tests yet:** small differences between models (a few %) may be noise.

---

## 9. Suggested split for the presentation

| Person | Part | Files to know |
|---|---|---|
| A | Problem, data, cleaning, features, streaming architecture, live demo | `data.py`, `features.py`, `1_prepare.py`, `3_stream.py`, `dashboard.py` |
| B | RQ1: persistence vs LightGBM, feature importance, alerts | `models.py` (`persistence`, `train_lightgbm`), `2_train.py`, `4_evaluate.py` |
| C | Online learning and RQ2 (River, drift), worst episodes, limitations, conclusion | `models.py` (`OnlineForecaster`), `5_figures.py` |

## 10. Glossary

* **PM2.5:** particles smaller than 2.5 µm; the main "fine dust" measure.
* **Horizon:** how many hours ahead we forecast (1, 3, 6).
* **MAE:** mean absolute error, in µg/m³. Lower is better.
* **Skill:** 1 − MAE(model) / MAE(persistence). 0.05 means 5 % better than "no change".
* **Precision / recall:** of the alerts we raised, the share that were right / of the Bad hours, the share we warned about.
* **Prequential:** evaluate by predicting first, then revealing the truth, then learning, hour after hour.
* **Concept drift:** the relationship between inputs and PM2.5 changes over time (e.g. the start of the dust season).
