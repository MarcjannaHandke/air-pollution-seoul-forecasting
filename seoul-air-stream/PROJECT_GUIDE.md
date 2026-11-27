# Seoul Air Stream: project report

## Context and purpose

Air pollution is often summarized as one city-wide or daily average. That is
useful, but it can hide short pollution episodes and differences between
districts. In this project, we use hourly PM2.5 readings from Seoul's 25
district stations to look more closely at how pollution changes over time and
across the city.

We wanted to do more than train a model and report one accuracy score. First,
we explore the measurements: seasonal changes, severe episodes, similarities
between districts, other pollutants and weather. Then we test whether the
available history can forecast PM2.5, or the chance of "Bad" air, 1, 6, 12,
24 and 48 hours ahead. Finally, we compare what the model uses with the
patterns we found in the data.

This is a student data-analysis project, not an official warning service.
The prepared data in this workspace covers 2010–2022, while the current model
configuration uses 2019 as its held-out test year. The optional stream is a
replay of historical predictions, not a live pollution feed.

## How the code is organized

The workflow starts with raw pollution and weather files. `1_prepare.py`
cleans them and builds a feature table. `2_train.py` fits the forecast and
alert models. `3_stream.py` can replay predictions into a SQLite database;
`dashboard.py` can display that replay. `4_evaluate.py` scores the forecasts,
and `5_figures.py` and `6_patterns.py` create the charts and analysis reports.

The numbered scripts show the order of the work. Reusable logic lives in
`seoulair/data.py`, `seoulair/features.py` and `seoulair/models.py`. This
keeps data loading, feature creation and model training in one place instead
of repeating those steps across scripts. Each training run gets a timestamped
folder under `runs/`, so its models and results stay together.

The stream is optional. It makes the results easier to demonstrate, but the
data analysis and model evaluation do not depend on showing a simulated live
dashboard.

## Why we made these choices

We kept the data hourly and district-based because daily averages would hide
rapid changes, and a single city average would hide local differences. With
one row per station and hour, we can study both short-term pollution and
whether changes tend to move across Seoul.

We split the data by time rather than randomly. Randomly mixing hours could
put neighboring readings in training and testing, making the test less like
a real forecast of the future. The current setup trains on 2010–2017, uses
2018 for validation and alert-threshold tuning, and holds 2019 back for the
final evaluation. We trim training and validation rows at their end so a
target 48 hours ahead does not cross into the next period.

We compare LightGBM with persistence, a simple prediction that says the
current PM2.5 reading will stay the same. Persistence is a useful baseline
because pollution often changes gradually, especially over a short horizon.
It lets us ask whether the more complex model adds value beyond the latest
reading.

We train separate models for each horizon and for each task. The forecast
models predict a PM2.5 value; the alert models estimate the probability that
the future value will exceed 35 µg/m³. These are different goals, so a
regression forecast and a probability classifier are evaluated separately.
One-hour and 48-hour forecasts also rely on different kinds of information,
which is why each horizon gets its own model.

LightGBM is a practical choice for this project because the prepared data is
tabular: each row contains readings, rolling summaries, location and time
features. It trains on this kind of data without needing a large neural
network, and its feature importance gives us one way to inspect what it
learned. That importance is not proof of cause, so we compare it with the
patterns in the measurements rather than treating it as an explanation by
itself.

The feature code uses recent pollution, rolling averages and changes, nearby
districts, city-wide readings, other pollutants and calendar values. Wind
direction is represented with directional components because 359° and 1°
are nearly the same direction, even though the numbers look far apart. Missing
readings are carried forward for at most six hours when building input
history; we do not interpolate, because that would use a later reading to
fill an earlier time. Forecast targets still use the original cleaned
readings, not the filled values.

Weather is controlled separately from the other features. The current
configuration sets `features.weather: false`, so the models do not use
weather inputs by default. Preparation still downloads weather because the
exploratory analysis uses it. The optional `future_weather` experiment adds
actual weather from the target hour. That can show an idealized upper bound,
but a real forecast would not know that weather in advance, so those results
must be labelled separately.

## Data and experiment setup

The original pollution source is the public Kaggle Seoul air-quality dataset.
The loader can also use local files named `data/raw/AIR_HOUR_YYYY.csv`,
replacing the Kaggle readings for years covered by those files. In this
workspace, those annual files cover 2010–2022. They are local and ignored by
Git, and the standard download does not fetch them. A fresh setup therefore
needs the annual files or a date split that fits the years it has.

`1_prepare.py` creates a complete hourly grid for every station. Negative
readings and measurements with a non-zero instrument status are marked
missing, while original values and fault flags are retained for reference.
It saves cleaned readings, station details, weather and the model feature
table as Parquet files in `data/`.

The current settings are in `config.yaml`. Besides the dates and forecast
horizons, they set the gap-filling limit, the number of nearby stations, the
weather switches, LightGBM parameters and the 35 µg/m³ alert threshold.
Changing either weather switch changes the feature table, so run
`1_prepare.py` again before training. With `device_type: auto`, the code tries
the LightGBM GPU backend and falls back to CPU if the installed package cannot
use it; GPU use is not guaranteed by the setting alone.

## Running the project on Windows

Python 3.10–3.12 is supported. These PowerShell commands create a virtual
environment and install the dependencies without requiring activation:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe 1_prepare.py
.\.venv\Scripts\python.exe 2_train.py
.\.venv\Scripts\python.exe 3_stream.py
.\.venv\Scripts\python.exe 4_evaluate.py
.\.venv\Scripts\python.exe 5_figures.py
.\.venv\Scripts\python.exe 6_patterns.py
```

Steps 1 and 2 prepare the data and train a new run. Step 3 creates the
predictions database that `4_evaluate.py` reads, so it is needed before a
fresh evaluation; the replay and dashboard are not otherwise part of the
descriptive analysis. Steps 4–6 write the evaluation reports and figures. To
run the tests, use
`.\.venv\Scripts\python.exe -m pytest`.

## Models and results

Forecast models predict `log(1 + PM2.5)` and convert the result back to
µg/m³ for reporting. Alert models estimate the chance of crossing the
35 µg/m³ threshold. Their alert cut-offs are chosen using validation data,
not the held-out test results.

Forecast performance is reported with MAE and RMSE; lower values mean smaller
errors. Skill versus persistence reports how much the model reduces MAE
compared with the "same as now" baseline. Alert performance uses precision,
recall and F1, while calibration checks whether predicted probabilities match
how often Bad air actually occurs.

The saved runs illustrate why feature settings matter. Run
`20261127_123748_400703` uses no weather features. Run
`20261127_124426_731151` uses weather up to the forecast time, without future
weather. Run `20261127_125819_380035` includes actual target-hour weather and
is an oracle experiment. Their 48-hour skill scores are about 23%, 23% and
39%, respectively. The oracle's higher score is not a realistic operational
result; the historical-weather run is the more useful weather-enabled
comparison.

Each run has its own `results/` folder. `4_evaluate.py` writes a summary and
CSV tables for forecast errors, monthly performance, alerts, calibration,
difficult days and districts. `5_figures.py` creates the timeline and
forecast/alert examples. `6_patterns.py` looks at district correlations,
west-to-east timing, pollutant and weather relationships, and model feature
importance. Figures about observed pollution are mostly shared across runs;
forecast scores, alert results and feature importance depend on the selected
run.

The saved model folders are present in this workspace, but
`runs/active_run.txt` is currently missing. The later scripts use that file
to find the active run, so train a new run with `2_train.py` before running
steps 3–6. Generated `summary.md` and `patterns.md` files are also ignored by
the broad `*.md` rule in `.gitignore`; keep that in mind when sharing results
through Git.

## What the results can and cannot tell us

The analysis can show that PM2.5 levels vary by season, that districts often
move together, and that weather conditions are associated with different
pollution levels. The forecast results show how model accuracy changes with
the prediction horizon and whether the model improves on persistence. The
worst-episode chart is important because it shows that good average scores do
not prevent the model from missing a sudden extreme.

These are associations, not proof that weather or location caused a change
in pollution. Feature importance and SHAP values describe how a particular
model made predictions; they do not establish cause and effect. The final
test covers one year, and the project does not calculate confidence intervals
or statistical significance. Small score differences should therefore be
treated cautiously. ERA5 is also delayed and represents central Seoul rather
than live weather at every district.

`tests/test_pipeline.py` checks cleaning, data loading, split boundaries,
future leakage, target alignment, wind direction, alert labels and selected
LightGBM behavior using small synthetic data. It does not run the full
training experiment or prove that GPU training works. With the current
`weather: false` setting, two weather-focused tests assume weather features
are enabled; the latest full test run had 16 passes and 2 failures for this
configuration mismatch.
