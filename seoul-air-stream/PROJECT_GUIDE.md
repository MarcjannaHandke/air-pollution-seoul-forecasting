# Project guide: Seoul Air Stream

This guide is for the team. It explains what the project does, how the pieces fit together, what every file
contains and what we found, so that each of us can present any part of it.

---

## 1. The project in one minute

**Problem.** Seoul issues fine-dust (미세먼지) warnings when PM2.5 gets high. A warning a few hours earlier gives
people time to wear a mask or change plans, and gives the city time to act.

**What we did.** A data analysis of six years (2017–2022) of hourly readings from Seoul's 25 district stations,
with AI as one step inside it:

1. **Understand the data:** when, where and why the air is bad (seasons, districts, pollutants, weather, how
   pollution moves across the city).
2. **Forecast (the AI step):** for every district, LightGBM forecasts PM2.5 **1, 6, 12, 24 and 48 hours ahead** and
   the **probability of "Bad" air** (above 35 µg/m³), which raises alerts.
3. **Explain the forecast:** which patterns did the model use at each horizon, and do they match step 1?

The configured 2022 test year is replayed hour by hour as if it were happening live; a dashboard shows the
**pollution forecast map** and the alerts as the stream runs.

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
| **RQ3** Which patterns drive fine dust in Seoul, and does the model find them? | Data analysis (districts, west→east movement, weather, pollutants) vs model importance and SHAP | `patterns.md`, fig 3, 4, 7 |

---

## 3. The data

Kaggle dataset *Air Pollution in Seoul*, originally from the Seoul Open Data Plaza.

| File | Content |
|---|---|
| `Measurement_summary.csv` | 647,511 rows: one per station and hour, with SO2, NO2, O3, CO (ppm), PM10 and PM2.5 (µg/m³) |
| `Measurement_info.csv` | 3.9 M rows: one per station, hour and pollutant, with the **instrument status code** |
| `Measurement_item_info.csv` | Thresholds of the air-quality bands (PM2.5: Good ≤ 15, Normal ≤ 35, Bad ≤ 75, Very bad above) |
| `Measurement_station_info.csv` | Name and coordinates of the 25 stations |
| `AIR_HOUR_YYYY.csv` (optional) | Annual long-format readings; when present, `1_prepare.py` pivots the six pollutant and status fields into station-hour rows and uses them instead of the legacy data for that year |

**Status codes:** 0 normal, 1 needs calibration, 2 abnormal, 4 power cut, 8 under repair, 9 abnormal data.
Any code other than 0 means the sensor had a problem (42,460 station-hours), so we discard those readings.

**Data problems we fix:** 1.4 % of station-hours are missing, about 0.6 % of values are −1 (invalid), and 3 % of
PM2.5 values come from faulty sensors. Faulty readings can be absurd (up to 6,256 µg/m³); once they are removed the
maximum is 204.

**Weather** (added later): hourly weather for central Seoul from the free **Open-Meteo** historical API (ERA5
reanalysis, ~25 km grid, no account needed; "Weather data by Open-Meteo.com", CC BY 4.0). `1_prepare.py` downloads
it once (1.4 MB, 26,280 hours, no gaps): temperature, humidity, rain, air pressure, wind speed and direction, and
*mixing height* (how high the air near the ground mixes, i.e. how much room dust has to spread out).

**Why the data size is justified:** fine dust is seasonal (bad in winter and spring). Training needs two full years
to see two seasonal cycles, and testing needs a whole further year to see every season. That gives
657,000 station-hours, 118,275 "Bad" hours and 15,381 "Very bad" hours.

---

## 4. How it works: the pipeline

```
                        ┌───────────────────────── config.yaml (all settings) ─────────────────────────┐
                        ▼                                                                               ▼
 Kaggle zip ─┐
 Open-Meteo ─┴► 1_prepare.py ─► data/hourly.parquet     (clean readings)
                    │          data/weather.parquet    (hourly weather)
                    │          data/features.parquet   (inputs for forecasting + targets)
                    ▼
               2_train.py  ─► runs/<run-id>/models/  (unique timestamped folder)
                    ▼
               3_stream.py ─► runs/<run-id>/results/stream.sqlite  (readings, forecasts, alert probabilities)  ~1 min
                    │   ▲  replays 2019 hour by hour
                    │   └─────────────── dashboard.py reads it live (Streamlit): forecast map + alerts
                    ▼
               4_evaluate.py ─► runs/<run-id>/results/summary.md + *.csv (how good are forecasts and alerts?)
                    ▼
               5_figures.py  ─► runs/<run-id>/results/figures/ (timeline, alerts, worst episode)
                    ▼
               6_patterns.py ─► runs/<run-id>/results/patterns.md + figures (patterns in data and model)
```

All reusable logic lives in the package `seoulair/`. The numbered scripts only call it in order.

### The two ideas that make it correct

1. **Operational features never use the future.** A feature at hour *t* only uses readings up to *t*. We do not interpolate gaps, because
   interpolation uses the *next* reading. Gaps of up to 6 h are filled with the last known value instead. A test
   (`test_features_never_use_the_future`) overwrites all future pollution *and weather* values with 999 and checks
   that no past feature changes. By default, the model only sees weather up to the forecast hour. For an explicitly
   idealized oracle experiment, `features.future_weather: true` adds actual ERA5 weather at each target hour. This
   uses information unavailable at prediction time and must not be presented as an operational forecast.
2. **Split by time, never randomly.** With the current `config.yaml`, use 2013–2017 to choose the boosting iteration
   count, validate and tune alert thresholds on 2018, then refit through 2018. Keep 2019 untouched for the final test.
   Rows at each training/validation boundary are limited so their targets do not cross into the next period. Edit
   `split` in `config.yaml` to choose different dates. A random split would leak future information into training and
   make results look too good.

---

## 5. The models, in plain words

| Model | Idea | Why it is in the project |
|---|---|---|
| **Persistence** | "In h hours it will be the same as now." Alert if PM2.5 is above 35 *now*. | The bar every model must beat. Surprisingly hard to beat at short horizons. |
| **LightGBM forecast** | Many small decision trees, each fixing the errors of the previous ones. Predicts log(1 + PM2.5) at t+h; one model per horizon. | The main forecast; shows which inputs matter. |
| **LightGBM alert** | Same inputs, but answers the yes/no question "will PM2.5 be above 35 at t+h?" with a probability. An alert is raised above a cut-off chosen on the validation period (best F1): 0.45 / 0.35 / 0.30 / 0.30 / 0.20 for 1 / 6 / 12 / 24 / 48 h. | Communicates risk ("62 % chance of Bad air tomorrow"); can be checked for honesty (calibration). |

**Inputs (the same for both LightGBM models):** PM2.5 at the station now and in the last 24 h, 2 days and 1 week ago;
rolling mean/std/max; other pollutants (now and 24 h mean); the 4 nearest districts; the city average; **the districts
to the west and to the east** (mean and 3 h change); **weather up to now** (wind from the west / from the south,
wind speed and its 24 h mean, rain in the last 6 h / 24 h, humidity, temperature, 24 h pressure change, mixing height
and its 24 h mean); hour, weekday, month; district identity. `features.weather: false` in `config.yaml` switches the
weather inputs off, to compare.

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
| | `download_weather()` | Downloads hourly Seoul weather from Open-Meteo once (cached in `data/raw/weather_seoul.csv`) |
| | `load_raw()` | Reads the 4 CSVs; turns the long status file into one status column per pollutant and joins it on |
| | `clean()` | Full hourly grid (25 stations × 26,280 hours); negative values and readings with status ≠ 0 become missing; keeps the original as `raw_*`; adds `fault_code` and `fault` |
| `features.py` | `neighbours()` | The 4 nearest stations of each station |
| | `side_neighbours()` | The 4 nearest stations to the west (or east) of each station |
| | `weather_features()` | Weather inputs up to hour t: wind split into "from the west" / "from the south", rain sums, mixing height, ... |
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
| `1_prepare.py` | `data/raw/*.csv`, Open-Meteo | `data/*.parquet` | download → `load_raw` → `clean` → `download_weather` → `build_features` |
| `2_train.py` | `features.parquet` | `runs/<run-id>/models/*`, `runs/<run-id>/results/*` | creates a unique run, then trains per-horizon forecast and alert models |
| `3_stream.py` | `data/*.parquet`, active run's models | `runs/<run-id>/results/stream.sqlite` | computes forecasts and alert probabilities, then writes them hour by hour |
| `4_evaluate.py` | active run's `stream.sqlite` | active run's `results/*.csv`, `summary.md` | forecast accuracy, alerts, calibration, worst days, districts |
| `5_figures.py` | active run's results, `data/`, stream database | active run's `results/figures/` | timeline, alerts, worst episode |
| `6_patterns.py` | `data/`, active run's models and results | active run's results and figures | pattern analysis (section 7) |
| `dashboard.py` | active run's `stream.sqlite` (or `--db`) | — | forecast map with "look ahead" slider, alert probabilities, district chart, forecast table |
| `tests/test_pipeline.py` | synthetic data | — | 6 tests: cleaning, **no future leakage (pollution and weather)**, targets exactly h hours ahead, west/east neighbours on the right side, alert targets, wind direction signs |

### The SQLite database (`runs/<run-id>/results/stream.sqlite`)

| Table | One row per | Columns |
|---|---|---|
| `readings` | station-hour | measured (clean) PM2.5 |
| `predictions` | station-hour × horizon × model | time made, target time, forecast |
| `alerts` | station-hour × horizon | probability of Bad air, alert yes/no |
| `meta` | — | last streamed hour (the dashboard uses it as "now") |

---

## 7. Findings (from the full run; numbers in the active run's summary and patterns reports)

### RQ1: How far ahead, and how much better than "no change"?

| Horizon | Correlation PM2.5 now vs then | Persistence MAE | LightGBM, no weather | LightGBM + weather | Better than persistence |
|---|---|---|---|---|---|
| 1 h | 0.96 | 2.48 µg/m³ | 2.44 | 2.42 | 2 % |
| 6 h | 0.80 | 5.76 | 5.43 | 5.22 | 9 % (6 % without weather) |
| 12 h | 0.68 | 7.44 | 6.79 | 6.63 | 11 % (9 %) |
| 24 h | 0.53 | 9.25 | 7.92 | 7.77 | 16 % (14 %) |
| 48 h | 0.32 | 11.33 | 8.90 | 8.97 | 21 % (21 %) |

(test period Jul–Dec 2019; all of 2019: 2 / 9 / 11 / 13 / 20 %). The less PM2.5 "remembers" its past, the more the
model adds; at 48 h it also beats the better simple guess "average of the last 24 h" by 17 %.
**Weather helps from 6 to 24 h, not at 48 h:** the model only knows the weather *now*. That tells it what happens in
the next hours, but the air in two days depends on the weather in two days. A real forecast service would use
weather *forecasts* as inputs.
**Extreme days are still missed:** on 5 March 2019 (worst day), 48 h ahead, LightGBM is off by 105 µg/m³ vs 62 for
persistence. It forecasts typical levels and under-predicts rare spikes; current weather does not change that.

### RQ2: Can we warn in time?

* Up to 24 h the alert probabilities are **honest**: when the model says 35 %, Bad air followed 33 % of the time
  (6 h ahead; `alert_calibration.csv`, fig 5), and it ranks hours well (ROC-AUC 0.99 at 1 h, 0.95 at 6 h, 0.81 at
  24 h). **At 48 h they are too high** in the calm test half-year: "45 %" was followed by Bad air only ~23 % of the
  time (7 % without weather). The model learned how often Bad air happens from years that include the dust season.
* As a yes/no warning, it **beats the simple rules only up to 6 h** (F1 0.87 vs 0.86 at 1 h, 0.66 vs 0.64 at 6 h).
  At 12–48 h "it is Bad now" is the better warning (F1 0.41 vs 0.35 at 24 h). One reason: the cut-off was tuned on
  Jan–Jun (dust season, many Bad hours) and the test half-year is calm.
* "Forecast > 35" is useless far ahead (it almost never fires at 24–48 h): that is why a separate alert model is needed.
* On the 10 worst days, 91–100 % of the Bad hours were warned 48 h ahead, but these days lie in the validation
  period and the alert model warns very often in winter, so this number is optimistic.

### RQ3: Patterns in the data vs patterns in the model

| What the data shows | What the model does |
|---|---|
| **Fine dust is city-wide:** two districts correlate 0.90 (still 0.88 when > 20 km apart). | District identity carries ~1 % of importance; the **city-wide mean** is the top input at 6 h (51 %). One shared model beats 25 separate district models in 24 of 25 districts (tested at 24 h). |
| **Pollution moves west → east:** western districts (e.g. Mapo-gu) change before the rest of the city, eastern ones (e.g. Gangdong-gu) after it; the lead follows longitude (correlation −0.92), hardly latitude (−0.32), fig 4. **It only happens with wind from the west** (lead +0.44) and disappears with wind from the east (0.00). | The west/east inputs get at most 1.7 %: the model gets this information from the city mean and the wind. |
| **Weather traps or clears dust** (relative to the month's average, fig 7): weakest wind +21 % vs strongest −26 %; lowest mixing height +26 % vs highest −13 %; wind from SW +13 %, from NW −14 %; after rain PM2.5 drops 1.3 µg/m³ over 6 h. | Weather becomes the main input at 24 h (39 %) and 48 h (52 %). At 12–24 h it uses real weather dynamics (wind from the west/south, pressure change); at 48 h mainly temperature (20 %), which largely stands for the season. |
| **PM2.5 "forgets" quickly:** correlation 0.96 after 1 h, 0.32 after 48 h. | At 1 h the model relies on the station's current value (84 %). |
| **Strong seasons, weak daily/weekly cycles** (daily swing only 8 % of the mean). | Calendar 20 % at 48 h; with weather available, part of the season signal moves to temperature. |
| **PM2.5 goes with PM10 (0.85) and CO (0.73)**, less with NO2 (0.56), not with O3. | Other pollutants: 1–5 %. |

**Storyline for the presentation:** each timescale has its own driver: *inertia* (1 h) → *the whole city* (6–12 h)
→ *weather* (12–24 h) → *weather and season* (48 h). Dust is a city-wide, wind-driven phenomenon: the west wind
carries it across Seoul, calm and shallow air traps it, strong north-west wind clears it. The model rediscovers
these patterns, which our data analysis shows independently.

---

### The seven figures (one message each, in storyline order)

| Figure | Message |
|---|---|
| `fig1_timeline` | Fine dust comes in seasons (winter/spring) and short extreme episodes |
| `fig4_west_to_east` | Pollution sweeps across Seoul from west to east (only when the wind blows from the west) |
| `fig7_weather_and_dust` | Calm, shallow air traps dust; strong (north-west) wind clears it |
| `fig2_forecast_vs_horizon` | The less PM2.5 remembers its past, the more the model helps (2 % → 21 %) |
| `fig3_what_the_model_uses` | Each horizon has its own driver: inertia → whole city → weather & season |
| `fig5_alerts` | Alert probabilities are honest up to 24 h, but beat "Bad now" only up to 6 h |
| `fig6_worst_episode` | The model misses extreme spikes, even with current weather |

(File numbers follow the order in which the scripts create them; the table shows the presentation order.)
Everything else (daily/weekly cycles, data quality, pollutant correlations, month effects) is a number in the active
run's summary or patterns report, not a figure.

---

## 8. Known limitations (say these before someone else does)

* **Weather is reanalysis, not a live forecast.** `features.future_weather: true` can test an idealized upper bound
  using the actual weather at the target hour, but those results are not operationally achievable.
* **Weather is reanalysis (ERA5), not a station measurement,** and one value for the whole city (~25 km grid). It
  is also only published with a few days' delay, so a live system would use station observations instead.
* **The test half-year (Jul–Dec) is the calm season.** We also report all of 2019 (which includes the record March
  episode), but Jan–Jun was used for validation (early stopping and alert cut-offs).
* **Alert cut-offs depend on the season** they were tuned in (see RQ2).
* **Importance is not causation.** Inputs that move together (station value, city mean; temperature and month)
  share the credit.
* **Cleaning trusts the status codes:** flagged readings are discarded even when they look plausible.
* **No significance tests yet:** differences of 1–2 % (e.g. at 1 h) may be noise.

---

## 9. Suggested split for the presentation

| Person | Part | Files to know |
|---|---|---|
| A | Problem, data, cleaning, features, stream architecture, live demo (map) | `data.py`, `features.py`, `1_prepare.py`, `3_stream.py`, `dashboard.py` |
| B | Forecast and alerts (RQ1, RQ2): persistence vs LightGBM, alert model, calibration, worst days | `models.py`, `2_train.py`, `4_evaluate.py`, `5_figures.py` |
| C | Patterns (RQ3): data analysis vs what the model learned, limitations, conclusion | `6_patterns.py`, active run's `patterns.md` |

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
