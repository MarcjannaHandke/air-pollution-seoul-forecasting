# Project guide: Seoul Air Stream

This guide is for the team. It explains what the project does, how the pieces fit together, what every file
contains and what we found, so that each of us can present any part of it.

---

## 1. The project in one minute

**Problem.** Seoul issues fine-dust (미세먼지) warnings when PM2.5 gets high. A warning a few hours earlier gives
people time to wear a mask or change plans, and gives the city time to act.

**What we did.** A data analysis of three years (2017–2019) of hourly readings from Seoul's 25 district stations,
with AI as one step inside it:

1. **Understand the data:** when, where and why the air is bad (cycles, districts, pollutants, how pollution moves).
2. **Forecast (the AI step):** for every district, LightGBM forecasts PM2.5 **1, 6, 12, 24 and 48 hours ahead** and
   the **probability of "Bad" air** (above 35 µg/m³), which raises alerts.
3. **Explain the forecast:** which patterns did the model use at each horizon, and do they match step 1?

2019 is replayed hour by hour as if it were happening live; a dashboard shows the **pollution forecast map** and
the alerts as the stream runs.

**Where AI is used (the course theme).**

| Stage of the data analysis | AI technique |
|---|---|
| Analysis | LightGBM (gradient boosting): PM2.5 forecast and alert probability per district and horizon |
| Explanation | Feature importance and SHAP values: what the model learned, compared with the data analysis |
| Presentation | Live dashboard: forecast map, alert probabilities |

Data preparation is rule-based: the dataset's own instrument status codes tell us which readings to discard.

---

## 2. Research questions and how we answer them

| Question | How we answer it | Where the answer is |
|---|---|---|
| **RQ1** How far ahead can PM2.5 be forecast, and how much does LightGBM improve on "no change" (persistence) depending on the horizon? | Compare errors at 1–48 h; compare with how fast PM2.5 "forgets" its past | `forecast_*.csv`, `patterns_predictability.csv`, fig 2 |
| **RQ2** Can we warn of "Bad" air in time? | Alert model vs simple rules: precision, recall, calibration; the 10 worst days | `alerts_test_2019H2.csv`, `alert_calibration.csv`, `worst_days.csv`, fig 5, 6 |
| **RQ3** Which patterns drive fine dust in Seoul, and does the model find them? | Data analysis (cycles, districts, west→east movement, pollutants) vs model importance and SHAP | `patterns.md`, fig 3, 4 |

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
               2_train.py  ─► models/  per horizon: forecast model + alert model, alert cut-offs
                    ▼
               3_stream.py ─► data/stream.sqlite  (readings, forecasts, alert probabilities)  ~1 min
                    │   ▲  replays 2019 hour by hour
                    │   └─────────────── dashboard.py reads it live (Streamlit): forecast map + alerts
                    ▼
               4_evaluate.py ─► results/summary.md + *.csv        (how good are forecasts and alerts?)
                    ▼
               5_figures.py  ─► results/figures/fig1, fig5, fig6  (timeline, alerts, worst episode)
                    ▼
               6_patterns.py ─► results/patterns.md + fig2-fig4   (patterns in the data and in the model)
```

All reusable logic lives in the package `seoulair/`. The numbered scripts only call it in order.

### The two ideas that make it correct

1. **Never use the future.** A feature at hour *t* only uses readings up to *t*. We do not interpolate gaps, because
   interpolation uses the *next* reading. Gaps of up to 6 h are filled with the last known value instead. A test
   (`test_features_never_use_the_future`) overwrites all future values with 999 and checks that no past feature
   changes. Because of this, features can be computed once and the stream simply replays them.
2. **Split by time, never randomly.** Train on 2017–2018, validate on Jan–Jun 2019 (to choose settings), and test on
   Jul–Dec 2019. A random split would leak future information into training and make results look too good.

---

## 5. The models, in plain words

| Model | Idea | Why it is in the project |
|---|---|---|
| **Persistence** | "In h hours it will be the same as now." Alert if PM2.5 is above 35 *now*. | The bar every model must beat. Surprisingly hard to beat at short horizons. |
| **LightGBM forecast** | Many small decision trees, each fixing the errors of the previous ones. Predicts log(1 + PM2.5) at t+h; one model per horizon. | The main forecast; shows which inputs matter. |
| **LightGBM alert** | Same inputs, but answers the yes/no question "will PM2.5 be above 35 at t+h?" with a probability. An alert is raised above a cut-off chosen on the validation period (best F1): 0.45 / 0.30 / 0.30 / 0.25 / 0.20 for 1 / 6 / 12 / 24 / 48 h. | Communicates risk ("62 % chance of Bad air tomorrow"); can be checked for honesty (calibration). |

**Inputs (the same for both LightGBM models):** PM2.5 at the station now and in the last 24 h, 2 days and 1 week ago;
rolling mean/std/max; other pollutants (now and 24 h mean); the 4 nearest districts; the city average; **the districts
to the west and to the east** (mean and 3 h change); hour, weekday, month; district identity.

---

## 6. Every file and how they connect

### Settings and documentation

| File | What it contains | Used by |
|---|---|---|
| `config.yaml` | Every setting: horizons, train/validation/test dates, lags, model settings, alert level | all scripts via `load_config()` |
| `README.md` | Installation and the run commands | people |
| `PROJECT_GUIDE.md` | This document | people |
| `requirements.txt` | Python packages | `pip install -r` |

### Package `seoulair/` (the logic)

| File | Functions | What they do |
|---|---|---|
| `data.py` | `ROOT, DATA, MODELS, RESULTS, DB`, `POLLUTANTS` | All folder paths and the pollutant list in one place |
| | `load_config()` | Reads `config.yaml` |
| | `download()` | Downloads and unzips the Kaggle data if it is not there yet |
| | `load_raw()` | Reads the 4 CSVs; turns the long status file into one status column per pollutant and joins it on |
| | `clean()` | Full hourly grid (25 stations × 26,280 hours); negative values and readings with status ≠ 0 become missing; keeps the original as `raw_*`; adds `fault_code` and `fault` |
| `features.py` | `neighbours()` | The 4 nearest stations of each station |
| | `side_neighbours()` | The 4 nearest stations to the west (or east) of each station |
| | `build_features()` | The forecasting table: inputs (see section 5) plus the targets `y_h1 … y_h48` (true values 1–48 h later) |
| | `feature_columns()` | Which columns are model inputs |
| | `split()` | Chronological train / validation / test split |
| `models.py` | `persistence()` | The "no change" baseline |
| | `train_lightgbm()` | Trains one LightGBM (forecast: `objective="l2"`, alert: `objective="binary"`) with early stopping |
| | `add_alert_targets()` | Adds `bad_h1 … bad_h48` (1 if PM2.5 at t+h > 35) for the alert models |
| `style.py` | colours | Same colours in the dashboard and all figures |

### Scripts (run in order)

| File | Reads | Writes | What happens |
|---|---|---|---|
| `1_prepare.py` | `data/raw/*.csv` | `data/*.parquet` | download → `load_raw` → `clean` → `build_features` |
| `2_train.py` | `features.parquet` | `models/*`, `results/*feature_importance.csv` | per horizon: forecast model, alert model, alert cut-off |
| `3_stream.py` | `data/*.parquet`, `models/*` | `data/stream.sqlite` | computes all forecasts and alert probabilities, then writes them hour by hour (with `--speed` for a live demo) |
| `4_evaluate.py` | `stream.sqlite` | `results/*.csv`, `results/summary.md` | forecast accuracy, alerts, calibration, worst days, districts |
| `5_figures.py` | `results/*.csv`, `data/`, `stream.sqlite` | `results/figures/fig1, fig5, fig6` | timeline, alerts, worst episode |
| `6_patterns.py` | `data/`, `models/`, `results/feature_importance.csv` | `results/patterns.md`, `patterns_*.csv`, `figures/fig2-fig4` | pattern analysis (section 7) |
| `dashboard.py` | `stream.sqlite` (live) | — | forecast map with "look ahead" slider, alert probabilities, district chart, forecast table |
| `tests/test_pipeline.py` | synthetic data | — | 5 tests: cleaning, **no future leakage**, targets exactly h hours ahead, west/east neighbours on the right side, alert targets |

### The SQLite database (`data/stream.sqlite`)

| Table | One row per | Columns |
|---|---|---|
| `readings` | station-hour | measured (clean) PM2.5 |
| `predictions` | station-hour × horizon × model | time made, target time, forecast |
| `alerts` | station-hour × horizon | probability of Bad air, alert yes/no |
| `meta` | — | last streamed hour (the dashboard uses it as "now") |

---

## 7. Findings (from the full run; numbers in `results/summary.md` and `results/patterns.md`)

### RQ1: How far ahead, and how much better than "no change"?

| Horizon | Correlation PM2.5 now vs then | Persistence MAE | LightGBM MAE | LightGBM better by |
|---|---|---|---|---|
| 1 h | 0.96 | 2.48 µg/m³ | 2.44 | 2 % |
| 6 h | 0.80 | 5.76 | 5.43 | 6 % |
| 12 h | 0.68 | 7.44 | 6.79 | 9 % |
| 24 h | 0.53 | 9.26 | 7.92 | 14 % |
| 48 h | 0.32 | 11.33 | 8.90 | 21 % |

(test period Jul–Dec 2019; all of 2019 gives 2 % → 21 % as well). The less PM2.5 "remembers" its past, the more the
model adds. At 48 h it also beats the better simple guess "average of the last 24 h" by 17 %.
**But:** on the most extreme days (March 2019) LightGBM is *worse* than persistence (48 h ahead on 5 March: MAE 94
vs 62). It forecasts typical levels and under-predicts rare spikes.

### RQ2: Can we warn in time?

* Up to 24 h the alert probabilities are **honest**: when the model says 35 %, Bad air followed 35 % of the time
  (6 h ahead; `alert_calibration.csv`, fig 5), and it ranks hours well (ROC-AUC 0.99 at 1 h, 0.94 at 6 h, 0.80 at
  24 h). **At 48 h they are far too high** in the calm test half-year: "45 %" was followed by Bad air only ~7 % of the
  time. The model learned how often Bad air happens from years that include the dust season.
* As a yes/no warning, it **beats the simple rules only up to 6 h** (F1 0.87 vs 0.86 at 1 h, 0.65 vs 0.64 at 6 h).
  At 12–48 h "it is Bad now" is the better warning (F1 0.41 vs 0.35 at 24 h). One reason: the cut-off was tuned on
  Jan–Jun (dust season, many Bad hours) and the test half-year is calm.
* "Forecast > 35" is useless far ahead (it almost never fires at 24–48 h): that is why a separate alert model is needed.
* On the 10 worst days, all Bad hours were warned 48 h ahead, but these days lie in the validation period and the
  alert model warns very often in winter, so this number is optimistic.

### RQ3: Patterns in the data vs patterns in the model

| What the data shows | What the model does |
|---|---|
| **Fine dust is city-wide:** two districts correlate 0.90 (still 0.88 when > 20 km apart). | District identity carries ~1 % of importance; the **city-wide mean** is the top input at 6–12 h (59–71 %). |
| **Pollution moves west → east:** western districts (e.g. Mapo-gu, Gangseo-gu) change before the rest of the city, eastern ones (e.g. Gangdong-gu) after it; the lead follows longitude closely (correlation −0.92) but hardly latitude (−0.32), see fig 4. | The west/east inputs get almost no importance: the information arrives through the city-wide mean instead. |
| **PM2.5 "forgets" quickly:** correlation 0.96 after 1 h, 0.32 after 48 h. | At 1 h the model relies on the station's current value (86 %); at 48 h on the calendar (46 %: month, weekday). |
| **Strong seasons, weak daily/weekly cycles** (daily swing only 8 % of the mean). | Month is the main calendar input; it moves the 24 h forecast between −19 % (August) and +8 % (December). |
| **PM2.5 goes with PM10 (0.85) and CO (0.73)**, less with NO2 (0.56), not with O3. | Other pollutants matter more the further ahead (1 % at 1 h → 13 % at 48 h). |

**Storyline for the presentation:** each timescale has its own driver: *inertia* (1 h) → *the whole city* (6–12 h)
→ *the daily repetition* (24 h) → *the season* (48 h). The model rediscovers these patterns, which our data analysis
shows independently.

---

### The six figures (one message each, in storyline order)

| Figure | Message |
|---|---|
| `fig1_timeline` | Fine dust comes in seasons (winter/spring) and short extreme episodes |
| `fig2_forecast_vs_horizon` | The less PM2.5 remembers its past, the more the model helps (2 % → 21 %) |
| `fig3_what_the_model_uses` | Each horizon has its own driver: inertia → whole city → season |
| `fig4_west_to_east` | Pollution sweeps across Seoul from west to east |
| `fig5_alerts` | Alert probabilities are honest up to 24 h, but beat "Bad now" only up to 6 h |
| `fig6_worst_episode` | The model misses extreme spikes: the case for weather data |

Everything else (daily/weekly cycles, data quality, pollutant correlations, month effects) is a number in
`results/summary.md` or `results/patterns.md`, not a figure.

---

## 8. Known limitations (say these before someone else does)

* **No weather data.** Wind, rain and humidity decide whether dust builds up or clears, and the west→east movement
  suggests wind-driven transport. Without them the model falls back on "typical for the season" at long horizons and
  misses extreme episodes. KMA weather data is the obvious next step.
* **The test half-year (Jul–Dec) is the calm season.** We also report all of 2019 (which includes the record March
  episode), but Jan–Jun was used for validation (early stopping and alert cut-offs).
* **Alert cut-offs depend on the season** they were tuned in (see RQ2).
* **Importance is not causation.** Inputs that move together (station value, city mean) share the credit.
* **Cleaning trusts the status codes:** flagged readings are discarded even when they look plausible.
* **No significance tests yet:** differences of 1–2 % (e.g. at 1 h) may be noise.

---

## 9. Suggested split for the presentation

| Person | Part | Files to know |
|---|---|---|
| A | Problem, data, cleaning, features, stream architecture, live demo (map) | `data.py`, `features.py`, `1_prepare.py`, `3_stream.py`, `dashboard.py` |
| B | Forecast and alerts (RQ1, RQ2): persistence vs LightGBM, alert model, calibration, worst days | `models.py`, `2_train.py`, `4_evaluate.py`, `5_figures.py` |
| C | Patterns (RQ3): data analysis vs what the model learned, limitations, conclusion | `6_patterns.py`, `results/patterns.md` |

## 10. Glossary

* **PM2.5:** particles smaller than 2.5 µm; the main "fine dust" measure.
* **Horizon:** how many hours ahead we forecast (1, 6, 12, 24, 48).
* **MAE:** mean absolute error, in µg/m³. Lower is better.
* **Skill:** 1 − MAE(model) / MAE(persistence). 0.05 means 5 % better than "no change".
* **Precision / recall / F1:** of the alerts we raised, the share that were right / of the Bad hours, the share we
  warned about / one number combining both.
* **Calibration:** whether predicted probabilities match how often the event really happens.
* **ROC-AUC:** how well a score ranks Bad hours above normal ones (1 = perfect, 0.5 = random).
* **Autocorrelation:** correlation of a series with itself h hours later.
* **Lead–lag:** whether one series tends to change before another.
* **SHAP value:** how much one input pushed one particular forecast up or down.
