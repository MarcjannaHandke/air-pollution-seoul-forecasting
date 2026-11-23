Seoul Air Pollution: Streaming ML Project Plan
20 Nov 2026 · @Lucia Welther
Project summary
We replay 3 years of hourly Seoul air-quality readings as a live stream and forecast PM2.5 1, 3 and 6 hours ahead for all 25 districts. The same stream feeds a detector that separates sensor faults from real pollution events.
Research questions
1.  How accurately can PM2.5 be forecast 1–6 hours ahead, and does a deep model (LSTM/TFT) beat gradient boosting on lag features?
2.  Does an online model that updates on every reading beat a model trained once, especially across seasons (winter and spring fine-dust peaks)?
3.  Can an unsupervised detector find faulty sensor readings, checked against the dataset's own instrument status codes?
Why it matters: Seoul's fine-dust (미세먼지) alerts and emergency reduction measures are triggered by PM2.5 levels. An earlier warning, even a few hours ahead, gives people time to change plans and wear masks, and gives the city time to act. Sensitive groups such as children, the elderly and outdoor workers benefit most.
AI in each stage of the analysis (course theme)
•  Data preparation: Isolation Forest and an LSTM autoencoder flag faulty sensor readings, so cleaning is AI-assisted rather than rule-only. Results are checked against the instrument status codes.
•  Analysis: LightGBM, a GRU deep sequence model and an online River model (adaptive random forest + ADWIN drift detection) forecast PM2.5.
•  Presentation: a live Streamlit dashboard shows model forecasts, fine-dust alerts and sensor-fault flags as the stream runs.
Why the data is large enough (verified after loading)
•  657,000 station-hours on the full hourly grid (25 stations × 26,280 hours), 3,885,066 status-code rows.
•  Two full seasonal cycles (2017–2018) for training plus a whole held-out year (2019) for the stream. Fine dust is strongly seasonal, so less than a full year per split could not show the winter and spring peaks.
•  Enough rare events: 118,275 station-hours above "Bad" (PM2.5 > 35) and 15,381 above "Very bad" (> 75).
•  42,460 station-hours with a non-zero status code (about 14,400 in 2019), enough real labels to evaluate fault detection.
Our contribution (what was not done before on this data)
•  Public Kaggle work on this dataset is mostly static EDA and offline regression with random splits. We evaluate prequentially on a replayed stream with a strict time split and a leakage test.
•  We compare batch and online learning under seasonal drift with ADWIN, month by month through a full year.
•  We use the instrument status codes as ground truth to separate sensor faults from real pollution events using neighbouring stations. No existing analysis of this dataset does this.
Dataset
The main source is the Kaggle dataset Air Pollution in Seoul (bappekim/air-pollution-in-seoul): six pollutants recorded every hour at 25 stations, 2017–2019, about 600k station-hours (NYC Data Science summary). The data originally comes from the Seoul Open Data Plaza.
File
Format
Columns
Use in project
Measurement_summary.csv
Wide: one row per station-hour (~647k rows, approximate)
Measurement date, Station code, Address, Latitude, Longitude, SO2, NO2, O3, CO, PM10, PM2.5
Main stream for forecasting
Measurement_info.csv
Long: one row per station-hour-pollutant (~3.9M rows, approximate)
Measurement date, Station code, Item code, Average value, Instrument status
Status labels for anomaly detection
Measurement_item_info.csv
Lookup, 6 rows
Item code, Item name, Unit, Good / Normal / Bad / Very bad thresholds
Alert levels
Measurement_station_info.csv
Lookup, 25 rows
Station code, Station name (district), Address, Latitude, Longitude
Map and spatial features
Units: SO2, NO2, O3 and CO in ppm; PM10 and PM2.5 in µg/m³.
Instrument status codes (in Measurement_info.csv): 0 normal, 1 needs calibration, 2 abnormal, 4 power cut off, 8 under repair, 9 abnormal data (source; the same codes appear on Seoul Open Data Plaza). Any code other than 0 is a ready-made label for the sensor-fault detector.
Known data issues to handle on day 1
• Negative values (such as -1) mark missing or invalid readings; remove them or set them to NaN, then interpolate short gaps (example cleaning).
• Some station-hours are missing entirely; reindex to a full hourly grid per station.
• The summary file has no status column, so join status from the long file before deciding what counts as "clean".
PM2.5 alert levels: read the Good / Normal / Bad / Very bad cut-offs from Measurement_item_info.csv rather than hard-coding them. Korea's current PM2.5 bands are about 15 / 35 / 75 µg/m³ (from memory; check them against the file).
Optional extra data (only if time allows)
• Hourly weather for Seoul (temperature, wind, humidity, rain) from the KMA open data portal (ASOS station 108). Wind and rain strongly affect how dust builds up and clears.
• Newer hourly data (2020 to 2026) from Seoul Open Data Plaza, to test whether the model still works on recent years.
System architecture
The system has two paths. Offline, the 2017–2018 data trains the batch models once. Live, the simulator replays 2019 one hour at a time, and every model predicts before it sees the true value.
Loading, cleaning and batch training run once, offline; everything from the stream simulator onward runs once per simulated hour. The same feature code serves training and the live stream, which keeps the two consistent.
Models and methods
We build five models, from simplest to most complex, so every gain is measured against a baseline. Each one predicts PM2.5 at t+1, t+3 and t+6 hours for each station.
#
Model
Type
Inputs
Why it's here
1
Persistence and seasonal naive
Baseline
Last value; same hour yesterday
The bar every model must beat
2
LightGBM
Batch ML
Lags (1–24 h, 48 h, 168 h), rolling mean/std/max, hour, weekday, month, other pollutants, neighbour-station mean
Strong, fast tabular model; gives feature importance
3
LSTM / GRU (PyTorch)
Deep learning
48 h window × 6 pollutants + time encodings, one global model over all stations with a station embedding
Main deep-learning model; learns sequences directly
4
River online regressor (e.g. adaptive random forest or SNARIMAX)
Online ML
Same features as LightGBM, computed from the stream
Learns from every new reading; tests adaptation to drift
5
LSTM autoencoder + Isolation Forest
Anomaly detection
24 h windows per station
Flags unusual readings; checked against status codes
Stretch model: a Temporal Fusion Transformer (pytorch-forecasting) or a graph model over the 25 stations. Try it only if models 1–5 are finished by day 5.
Key method choices
• Split by time, never at random: train on 2017–2018, validate on the first half of 2019, test on the second half. Random splits leak the future into training.
• Prediction targets: use log(1 + PM2.5) as the target, because values are skewed with rare large spikes.
• Drift handling: River's ADWIN drift detector on the online model's error. Log every detected drift and compare it with the season.
• Fault vs. real event: a real pollution event raises PM2.5 at many stations at once. A sensor fault affects one station. The detector compares each station with its neighbours to separate the two.
Evaluation plan
Every model is scored the same streaming way: predict first, then reveal the true value and update ("prequential" or test-then-train evaluation). This matches how the system would run live.
Task
Metrics
Reported by
Forecasting
MAE, RMSE (µg/m³); skill score vs. persistence
Horizon (1/3/6 h), season, station
Alert prediction ("Bad" or worse in the next 6 h)
Precision, recall, F1; hours of warning before the event
Season
Anomaly detection
Precision, recall, PR-AUC against status codes ≠ 0
Fault type (status code)
Streaming cost
Latency per reading (ms), memory
Model
Experiments to run
1.  Batch vs. online: LightGBM trained once on 2017–2018 vs. the River model updating hourly, compared month by month through 2019.
2.  LightGBM vs. LSTM at each horizon. Expect LightGBM to win at 1 h and the LSTM to gain at 6 h; report whatever actually happens.
3.  Ablation: remove neighbour-station features and see how much accuracy drops (shows the value of spatial information).
4.  Error analysis on the 10 worst fine-dust episodes: did the model see them coming, and how early?
Repository structure
The repo is a small Python package (src/seoulair) plus scripts and notebooks. Notebooks only explore and plot; all reusable logic lives in src so the stream, the models and the dashboard share one code path.
seoul-air-stream/
├── README.md                  # setup, how to run, results summary
├── pyproject.toml             # dependencies (or requirements.txt)
├── Makefile                   # make data / train / stream / dashboard
├── configs/
│   └── default.yaml           # paths, horizons, lags, model hyperparameters
├── data/
│   ├── raw/                   # the 4 Kaggle CSVs (git-ignored)
│   └── processed/             # cleaned hourly grid as Parquet (git-ignored)
├── notebooks/
│   ├── 01_eda.ipynb           # distributions, seasonality, station map
│   ├── 02_results.ipynb       # tables and figures for the report
│   └── 03_error_analysis.ipynb# worst episodes, anomaly examples
├── src/seoulair/
│   ├── data/
│   │   ├── load.py            # read CSVs, join status codes
│   │   └── clean.py           # negatives to NaN, hourly reindex, interpolation
│   ├── stream/
│   │   ├── simulator.py       # replays rows in time order at a chosen speed
│   │   └── buffer.py          # rolling window per station for live features
│   ├── features/
│   │   └── build.py           # lags, rolling stats, calendar, neighbour mean
│   ├── models/
│   │   ├── baselines.py       # persistence, seasonal naive
│   │   ├── gbm.py             # LightGBM train / predict
│   │   ├── lstm.py            # PyTorch dataset, model, training loop
│   │   ├── online.py          # River model + ADWIN drift detector
│   │   └── anomaly.py         # LSTM autoencoder, Isolation Forest
│   ├── evaluate/
│   │   ├── metrics.py         # MAE, RMSE, skill, F1, PR-AUC
│   │   └── prequential.py     # test-then-train loop over the stream
│   └── utils.py               # config loading, logging, seeds
├── scripts/
│   ├── prepare_data.py        # raw CSV -> processed Parquet
│   ├── train_batch.py         # trains LightGBM + LSTM, saves to models/
│   └── run_stream.py          # runs the live loop, writes predictions to SQLite
├── app/
│   └── dashboard.py           # Streamlit: live chart, station map, alerts
├── models/                    # saved model files (git-ignored)
├── reports/
│   ├── figures/
│   └── report.md              # final write-up
└── tests/
    ├── test_features.py       # no future leakage in lag features
    └── test_stream.py         # simulator emits rows in time order
The most important test checks that no feature at time t uses data from after t. Leakage is the most common way streaming projects report results that look too good.
Codebase size
Expect about 2,000 lines of Python across ~20 files, plus 3 notebooks. That's a realistic one-week size for 1–2 people with ML experience. The estimates below are for clean, commented code, not minimal scripts.
Module
Files
Est. lines
Hardest part
models/ (baselines, gbm, lstm, online, anomaly)
5
~750
LSTM training loop and windowed dataset
evaluate/ (metrics, prequential loop)
2
~200
Keeping the test-then-train order correct
scripts/ (prepare, train, stream)
3
~200
Wiring config to modules
app/dashboard.py
1
~200
Auto-refreshing charts from SQLite
data/ (load, clean)
2
~150
Joining status codes; hourly reindex
stream/ (simulator, buffer)
2
~150
Per-station rolling windows
features/build.py
1
~150
Same features offline and live
tests/
2
~100
Leakage test
utils.py + configs/default.yaml
2
~100
—
Total
~20
~2,000

The notebooks add roughly 300–500 lines of exploration and plotting. If you're short on time, cut the anomaly autoencoder (keep Isolation Forest) and simplify the dashboard. That brings it down to about 1,500 lines.
Tech stack and environment
Everything runs on a laptop. The LSTM trains in minutes on a free Colab or Kaggle GPU, and CPU also works with a smaller window.
Layer
Tool
Notes
Language
Python 3.11

Data
pandas, NumPy, PyArrow (Parquet)
Polars is optional, for speed
Batch ML
LightGBM, scikit-learn
Isolation Forest is in scikit-learn
Deep learning
PyTorch (+ pytorch-forecasting for the TFT stretch goal)

Online ML
River
Online regressors, ADWIN drift detector
Streaming
Python generator (default) or Kafka in Docker (optional)
The generator is enough to show streaming; Kafka adds realism but costs a day
Storage
SQLite
Predictions and alerts written by the stream, read by the dashboard
Dashboard
Streamlit + Plotly / pydeck
Live line chart, district map, alert list
Tracking
MLflow or a CSV results log

Quality
pytest, ruff

Get the data with kaggle datasets download -d bappekim/air-pollution-in-seoul after setting up a Kaggle API token.
Schedule (team of 3, 21 Nov – 2 Dec 2026)
The code pipeline (data → features → models → stream → evaluation → dashboard) is implemented in seoul-air-stream/. The remaining time goes to checking results, the write-up and the demo. Roles: A = data, stream and dashboard; B = models and evaluation; C = anomaly detection and writing.
Nov 22–24 (all)
[x] Repo, environment, data download, load/clean, features + leakage test
[x] Baselines, LightGBM, GRU, River + ADWIN, Isolation Forest + LSTM autoencoder, prequential loop, SQLite, dashboard
[ ] Everyone runs the pipeline from the README on their own laptop (checkpoint, Nov 25)
Nov 25–27
[ ] A: polish the dashboard for the demo; pick the demo episode (March 2019)
[ ] B: check the results tables; tune if time allows (GRU window and size, ARF trees)
[ ] C: paper skeleton in the course template (intro, related work, data, method)
Nov 28–29
[ ] B + C: experiments write-up (batch vs. online, LightGBM vs. GRU, ablation, 10 worst episodes, anomaly)
[ ] C: report (implementation detail) from reports/report.md; paper results section
[ ] A: clean run from scratch following the README only
Nov 30
[ ] A: record the demo video (dashboard + short code walkthrough, about 5 min)
[ ] B + C: 10-minute slides
Dec 1
[ ] Timed rehearsal; package the submission
Dec 2
[ ] Present and submit
Deliverables (as required by the course), risks and stretch goals
Deliverables:
• Code with documentation for running (README, run_pipeline.py / Makefile) and the dataset. The Kaggle zip is 20 MB, under the 50 MB portal limit, and scripts/download_data.py also fetches it.
• Presentation slides: 10 minutes, with a live or video demo.
• Report: detailed implementation (reports/report.md → PDF).
• Video: demo + verification of the submitted work.
• Paper: at least 3 pages, conference style, using sample_paper_template.docx (problem definition and solution).
Risk
Likelihood
Fallback
LSTM doesn't beat LightGBM
High
Still a valid result; report it and explain why (short horizons favour lag features)
Few non-zero status codes, so too few fault labels
Medium
Inject synthetic faults (spikes, flat lines, drift) into clean data and measure detection on those
Kafka setup eats time
Medium
Use the Python generator; describe Kafka as future work
Feature leakage inflates scores
Medium
Leakage test in tests/; time-based split only
GPU unavailable
Low
Smaller window and hidden size on CPU, or train on Kaggle Notebooks
Stretch goals (only if everything above is done by Nov 28; otherwise future work)
• Temporal Fusion Transformer, with attention plots showing which past hours matter
• Graph neural network over the 25 stations (PyTorch Geometric)
• Add KMA weather data and measure the accuracy gain
• Test the trained model on 2020–2026 data from Seoul Open Data Plaza, including the 2020 COVID drop in pollution
• Fairness view: which districts get the most hours above the "Bad" level, and is the model less accurate there? (done: reports/results/by_station.csv)