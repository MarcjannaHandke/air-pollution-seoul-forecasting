Seoul Air Stream: project report

## Team and responsibilities
The team is Lucia Maria Welther, Hnin Wutt Yee Aung and Marcjanna Maria Handke. We planned the project, set its structure and ran the first tests on the data and models together. Once the method was settled, we split the work:
• Lucia - Data pipeline and forecasting: preparation, features, model training, evaluation, figures and pattern analysis 
• Marcjanna - Streamlit app, presentation and live demo 
• Hnin - Paper
• Lucia & Marcjanna - Report, with each of us writing up the parts of the code we built

## Why we chose air pollution
Living in Seoul, checking the weather app in the moring has become a routine. From the experience of an exchange student the weather in Seoul could be super cold on one day and 15 degrees warmer on the next. But next to the temerature we also noticed the fine dust prediction. This was rather new, as these levels were never an issue in my home country. Fine dust is not an abstract topic here. It decides whether you wear a mask and whether a nice spring day actually feels nice.
That is why we wanted to work on air pollution. It is something that affects us every day, and we wanted to understand the number on the app a bit better.
What bothered us was that most apps show one value for the whole city or the whole day. But we noticed that a bad morning in one district can be fine in another, and a pollution spike can come and go within a few hours. A daily average simply hides that. So we asked ourselves: what does PM2.5 look like if we look hour by hour and district by district? And can we predict it one or two days ahead with the data we have?
We used hourly PM2.5 readings from Seoul's 25 district stations. We spilt the project in three phases:
1.  Explore the data. How does pollution change with the seasons? What do the worst episodes look like? Do neighbouring districts move together? How are other pollutants and the weather related to PM2.5?
2.  Try to forecast it. Can we predict the PM2.5 value, or the chance of "Bad" air, 1, 6, 12, 24 and 48 hours ahead? How much does the weater affect the quality of prediction?
3.  Compare results.


## How the project is set up
The project is a pipeline of six numbered scripts. Each script performs one step, saving its output, and the next script reads it from there. The logic all these files need to access is stored in the folder seoulair, so the scripts stay short and no code is duplicated.
All experiment settings are in config.yaml: date ranges for training, validation and test, forecast horizons, the maximum gap-filling length, the number of neighbouring stations, the weather switches, the LightGBM parameters and the alert threshold of 35 µg/m³. Every script reads this file, so an experiment is changed in one place. Fot the different runs of the model, we changed the configuration of the weather feature (to include or not, and to add the "oracle experiment" or not)

The seoulair package
• data.py: file paths, reading and cleaning the annual pollution files, downloading weather, managing run folders
• features.py: builds the model table. Per station and hour it adds lagged PM2.5, rolling statistics, other pollutants, neighbouring districts, the city mean, calendar features and optionally weather. It also adds the targets, i.e. the observed PM2.5 1–48 hours later
• models.py: the persistence baseline and the LightGBM training functions
• style.py: shared colours for all figures

Pipeline steps
1.  1_prepare.py loads data/raw/AIR_HOUR_YYYY.csv and the station list from the Kaggle download. It builds a complete station × hour grid, removes negative readings and readings flagged as faulty, downloads hourly weather for Seoul and builds the feature table. Outputs are Parquet files in data/.
2.  2_train.py trains two models per horizon: a forecast model (PM2.5 value) and an alert model (probability of PM2.5 > 35 µg/m³). Both are trained on the training years with early stopping on the validation year. The validation year also sets the alert probability cut-off. Each model is then refit on training + validation with the tree count found before. The test year is not used.
3.  3_stream.py replays the test year hour by hour. Since the models are fixed, all forecasts are computed up front and written to a SQLite database one hour at a time. --speed slows the replay for demos. dashboard.py reads the same database and shows a map, a forecast chart and the alerts.
4.  4_evaluate.py compares forecasts and alerts with the observations and writes detailed CSV tables.
5.  5_figures.py plots the timeline, the alert results and the worst episode.
6.  6_patterns.py analyses the data: district similarity, west-to-east timing, pollutant and weather relationships, and model feature importance. Detailed tables are saved as CSV, and selected patterns are shown in figures.

Each training run creates its own folder within runs/. They include models/ and results/. The runs are saved, so we can compare the results of each setting.

The app
app.py is a Streamlit page for residents, built on top of the pipeline. It does not train anything. It reads the stream.sqlite database of a run (written by 3_stream.py) and shows the forecasts the way a user would see them. palette.py holds all colours of the page, and assets/seoul_districts.geojson holds the district outlines for the map.
• Replay of 2019: the page takes today's date and the current hour in Seoul and shows the same moment in 2019, with the measured values and what the forecast said at that moment. It is not live data.
• Model selector: in the header, users switch between three runs: no weather, past weather (default) and perfect weather. Perfect weather is the oracle run and is marked as a best case for comparison only. Each choice reads its own run folder.
• Forecast for: Now, +1, +6, +12, +24 and +48 h, each with the day and hour it points to.
• Alert cards: the number of districts with bad air (above 35 µg/m³, so Bad or Very bad), the number with safe air, and the worst district.
• Map: the 25 districts coloured by the Korean PM2.5 bands Good (0–15), Normal (16–35), Bad (36–75) and Very bad (76 and above). Districts without a measurement are shown in grey as no data.
• Your district: the measured PM2.5 of the last 48 hours together with the forecast, the band and advice on what to do.
• Accuracy: per horizon, the typical error, the skill vs. persistence and how many Bad hours the forecast caught, taken from the run's 2019 results.

For the app we use only the forecast values, not the alert model. The alert model catches more Bad hours, but its alerts often did not match the colour on the map: a district could be green and still have an alert. For a page people read in a few seconds, we chose one consistent number per district. The downside is that 24 and 48 hours ahead the forecast flattens peaks and rarely shows Bad air, which the accuracy section on the page states.

## Method choices
One row per station and hour enable us to study both short-term dynamics and spatial propagation.
Time-based split is neccessary, as a random split would disrupt the time-analysis and dynamics evolving over time and we would put correlated hours in training and test, which would tell too much through autocorrelation. The cycles within a year are essential for training, therefore we train, validate and test on full years. Train: 2010–2017, validate and tune the alert threshold: 2018, and test: 2019. The decision to cut at 2019 was the drastic change in pollution data due to COVID in 2020. We wanted to have enough datat before, so we moved the analysis forward and stop at 2019. 
Rows at the end of the training and validation periods are trimmed so that a 48-hour target does not fall into the next period.

Persistence baseline. Persistence predicts that PM2.5 will be the same at its current value. Because PM2.5 is strongly autocorrelated, this is a strong baseline at short horizons. 

Separate models per task and horizon. Value forecasting (regression) and exceedance probability (classification) are different objectives and are evaluated separately. Each horizon (hour prediction) gets its own model, since the useful inputs differ between 1 h and 48 h.

LightGBM. The data is tabular. Gradient-boosted trees handle this well, train quickly and have the ability to show feature importance. We compare the importance it with the patterns found in the measurements.

Features. Recent PM2.5, rolling means and changes, neighbouring districts, city-wide readings, other pollutants and calendar features. Wind direction is encoded as west and south components, because 359° and 1° are almost the same direction. Missing inputs are forward-filled for at most six hours. Interpolation is not used, since it would fill a gap with a later reading. Targets use the original cleaned readings, not the filled ones.

Weather switch. The current default is features.weather: false, so models use no weather inputs. This results in the worst model. Weather is still downloaded for the pattern analysis. The switch can enable to include weather for trianing up to the current hour to increase prediction. The optional future_weather experiment adds the observed weather of the target hour. This is an upper bound (oracle), not a realistic forecast. We decided to include it to check what he mdoel is capable of, and how much influence weatehr has on accurate prediction.

## Data and experiment setup
The hourly readings come from the yearly files data/raw/AIR_HOUR_YYYY.csv from Seoul Open Data Plaza. In our workspace they cover 2010–2022. These files are local only and ignored by Git as they are too large to push. If you set the project up fresh, you need to get these files. Here: https://data.seoul.go.kr/dataList/OA-15526/S/1/datasetView.do.

The public Kaggle Seoul air-quality dataset is downloaded automatically, but we only use its station list (names and coordinates). As tehy repeat the same inpts as The Open Data Plaza data. 

1_prepare.py builds the full hourly overview for every station. Negative readings and readings with a non-zero instrument status are marked as missing. The highest instrument status code of each hour is kept as fault_code. The cleaned readings, station details, weather and feature table are all saved as Parquet files in data/.

A few things to keep in mind:
• If you change one of the weather switches in config.yaml, the feature table changes, so you need to run 1_prepare.py everytime before training.
• With device_type: auto, the code tries the LightGBM GPU backend and falls back to CPU if it does not work. This setting does not guarantee that the GPU is actually used. We had some problems here, but the CPU run should also not be too long.

Running the project on Windows
We use Python 3.10–3.12. These PowerShell commands create a virtual environment and install everything without needing to activate it:

py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe 1_prepare.py
.\.venv\Scripts\python.exe 2_train.py
.\.venv\Scripts\python.exe 3_stream.py
.\.venv\Scripts\python.exe 4_evaluate.py
.\.venv\Scripts\python.exe 5_figures.py
.\.venv\Scripts\python.exe 6_patterns.py

Steps 1 and 2 prepare the data and train a new run. Step 3 creates the predictions database that 4_evaluate.py reads, so you need it before a fresh evaluation. Other than that, the replay and dashboard are not part of the analysis. Steps 4–6 write the results and figures.

The app is started with:

.\.venv\Scripts\python.exe -m streamlit run app.py

It needs the stream.sqlite of the three runs listed in app.py. This file is too large for Git, so steps 1–3 have to be run once for each weather setting first. Without it, the page shows made-up demo data in the same layout.

## Models and results
Forecast models predict log(1 + PM2.5) for each station (district). The predictions are transformed back to µg/m³ for reporting. The alert models output the probability of exceeding 35 µg/m³, with the decision cut-off chosen on the validation year, not on test results.
Metrics:
• MAE, RMSE: forecast error, lower is better.
• Skill vs. persistence: relative MAE reduction compared with the "same as now" baseline.
• Precision, recall, F1: alert performance.
• Calibration: agreement between predicted probabilities and the observed frequency of Bad air.

## Implementation results by team member

Lucia: forecasting pipeline
• Built the seoulair package (data.py, features.py, models.py, style.py) and the scripts 1_prepare.py to 6_patterns.py.
• Prepared hourly PM2.5 data for 25 district stations (2010–2019): cleaned, gap-filled for at most six hours and stored as Parquet.
• Trained LightGBM forecast and alert models for 5 horizons (1, 6, 12, 24, 48 h) in 3 weather settings: no weather, past weather and perfect weather (oracle).
• Result: on the 2019 test year LightGBM beats persistence at every horizon. MAE in µg/m³ and skill vs. persistence:

| Horizon | Persistence | No weather | Past weather | Perfect weather |
|---|---|---|---|---|
| 1 h | 3.13 | 3.00 (+4%) | 2.99 (+4%) | 2.99 (+4%) |
| 6 h | 7.80 | 7.17 (+8%) | 6.88 (+12%) | 6.43 (+18%) |
| 12 h | 10.26 | 9.27 (+10%) | 8.86 (+14%) | 7.90 (+23%) |
| 24 h | 12.64 | 11.02 (+13%) | 10.73 (+15%) | 8.71 (+31%) |
| 48 h | 15.77 | 12.07 (+23%) | 12.12 (+23%) | 9.56 (+39%) |

  Past weather helps most at 6–24 h. The perfect-weather run shows how much more would be possible with an accurate weather forecast, especially at 24 and 48 h.
• Alerts (past weather): the alert model reaches F1 0.90 at 1 h, 0.72 at 6 h and 0.54 at 24 h. At 24 h it catches 65% of Bad hours, while the forecast value alone catches only 23%.

Marcjanna: app and demo
• Built app.py and palette.py, and the district map from assets/seoul_districts.geojson.
• Features: replay of the current moment in 2019, model selector across the 3 runs, forecast horizon selector, alert cards, a map coloured by the Korean PM2.5 bands, a district view with the last 48 hours, forecast and advice, and an accuracy section per horizon.
• Result: a working Streamlit page that reads each run's stream.sqlite and falls back to demo data when it is missing. Presentation and live demo of the project.

Hnin: paper
• Wrote a short conference-style paper that gives a high-level overview of the project's main ideas, design and implementation. The report covers the technical details instead.
• Structure: abstract, introduction, data (pollution data, weather data, time split), method(features, missing values, models, metrics), experimental setup, results, discussion, conclusion (summary, contributions and future work), references.
• Result: a short paper that sums up the project for readers who don't need the code-level detail in this report.

