# Seoul Air Stream: Hourly PM2.5 Forecasting for Seoul's 25 Districts

Most air-quality apps show one fine-dust value for the whole city or the whole day, but a bad morning in one district can be fine in another, and a spike can come and go within hours. This project forecasts **PM2.5 hour by hour and district by district**, 1 to 48 hours ahead, using LightGBM trained on 10 years of Seoul station data. A **Streamlit app** shows the forecasts the way a resident would use them.

> University team project (3 students), Seoul, 2026.

![Seoul Fine Dust Forecast app](images/app_overview.png)

## Research questions

1. **Explore:** how does PM2.5 change with the seasons, what do the worst episodes look like, do neighbouring districts move together, and how do other pollutants and the weather relate to PM2.5?
2. **Forecast:** can we predict the PM2.5 value, or the chance of "Bad" air (> 35 µg/m³), 1, 6, 12, 24 and 48 hours ahead? How much does weather information improve the forecast?
3. **Compare:** how do the models do against a simple "same as now" baseline, with and without weather?

## Key results

On the 2019 test year, **LightGBM beats the persistence baseline at every horizon**. Mean absolute error in µg/m³, with the improvement over persistence in brackets:

| Horizon | Persistence | No weather | Past weather | Perfect weather (oracle) |
|---|---:|---:|---:|---:|
| 1 h | 3.13 | 3.00 (+4%) | 2.99 (+4%) | 2.99 (+4%) |
| 6 h | 7.80 | 7.17 (+8%) | 6.88 (+12%) | 6.43 (+18%) |
| 12 h | 10.26 | 9.27 (+10%) | 8.86 (+14%) | 7.90 (+23%) |
| 24 h | 12.64 | 11.02 (+13%) | 10.73 (+15%) | 8.71 (+31%) |
| 48 h | 15.77 | 12.07 (+23%) | 12.12 (+23%) | 9.56 (+39%) |

- **The further ahead, the more the model helps.** At 1 h, "same as now" is already very good. By 48 h, LightGBM cuts the error by almost a quarter.
- **Past weather helps most 6–24 hours ahead.** The "perfect weather" run, which uses the actual weather of the target hour, shows how much an accurate weather forecast could add: up to 39% better than persistence at 48 h.
- **A separate alert model catches far more Bad-air hours.** With past weather it reaches F1 0.90 at 1 h, 0.72 at 6 h and 0.54 at 24 h. At 24 h it catches 65% of Bad hours, while the forecast value alone catches 23%. Its probabilities are well calibrated.
- **Pollution sweeps across Seoul from west to east.** Western districts (Gangseo, Yangcheon, Guro) change before the eastern ones (Gangdong, Songpa, Jungnang).
- **Calm, shallow air traps fine dust and strong wind clears it.** Low wind speed and a low mixing height go with higher PM2.5. So do winds from the south and south-west.

![Forecast skill by horizon](seoul-air-stream/runs/20261130_184125_623780/results/figures/fig2_forecast_vs_horizon.png)

![Pollution moves from west to east](seoul-air-stream/runs/20261130_184125_623780/results/figures/fig4_west_to_east.png)

## The app

A Streamlit page for Seoul residents, built on top of the forecasting pipeline:

- **2019 replay:** the page takes today's date and the current hour in Seoul and shows the same moment in 2019, with the measured values and what the forecast said at that time.
- **Model selector:** switch between three models: no weather, past weather (default) and perfect weather (marked as a best-case comparison only).
- **Forecast horizon:** now, +1, +6, +12, +24 and +48 h.
- **Alert cards:** the number of districts with bad air, the number with safe air, and the worst district.
- **District map:** all 25 districts coloured by the Korean PM2.5 bands: Good (0–15), Normal (16–35), Bad (36–75) and Very bad (76+).
- **Your district:** the last 48 hours of measurements plus the forecast, the air-quality band and advice on what to do.
- **Accuracy section:** the typical error, the gain over persistence and the share of Bad hours caught, for each horizon.

![District map](images/app_map.png)

![District forecast view](images/app_district_forecast.png)

## Data

- **Hourly PM2.5 and other pollutants** for Seoul's 25 district stations, 2010–2019, from [Seoul Open Data Plaza](https://data.seoul.go.kr/dataList/OA-15526/S/1/datasetView.do)
- **Station names and coordinates** from the [Air Pollution in Seoul](https://www.kaggle.com/datasets/bappekim/air-pollution-in-seoul) dataset on Kaggle (downloaded automatically)
- **Hourly weather** for central Seoul (wind, rain, temperature, mixing height and more) from [Open-Meteo](https://open-meteo.com/) (ERA5, CC BY 4.0, downloaded automatically)

**Time split:** train 2010–2017, validate (and tune the alert cut-off) 2018, test 2019. The data stops before 2020 because COVID changed pollution levels sharply.

![PM2.5 timeline 2010–2019](seoul-air-stream/runs/20261130_184125_623780/results/figures/fig1_timeline.png)

## Methodology

- **One row per station per hour**, so the model can learn both short-term changes and how pollution spreads between districts.
- **Features:** recent PM2.5 (lags up to a week), rolling means and changes, the 4 nearest districts, the city-wide average, other pollutants, calendar features and, optionally, weather. Wind direction is encoded as west and south components, so 359° and 1° count as nearly the same direction.
- **Missing data:** gaps are forward-filled for at most 6 hours. There's no interpolation, because it would fill a gap using a later reading.
- **Models:** for each horizon, a LightGBM regression model (PM2.5 value, trained on log(1 + PM2.5)) and a LightGBM classification model (probability of Bad air). Both use early stopping on the validation year and are then refit on train + validation.
- **Baseline:** persistence, meaning "PM2.5 will stay the same as now".
- **Three weather settings:** no weather, past weather (up to the current hour), and perfect weather (an oracle that uses the actual weather of the target hour, as an upper bound).
- **Metrics:** MAE, RMSE and skill vs persistence for forecasts. Precision, recall, F1 and calibration for alerts.

![What the model relies on at each horizon](seoul-air-stream/runs/20261130_184125_623780/results/figures/fig3_what_the_model_uses.png)

## Repository structure

```
├── 1_prepare.py        # load and clean data, download weather, build the feature table
├── 2_train.py          # train forecast + alert models for each horizon
├── 3_stream.py         # replay the test year hour by hour into a SQLite database
├── 4_evaluate.py       # compare forecasts and alerts with the observations
├── 5_figures.py        # timeline, alert and worst-episode figures
├── 6_patterns.py       # district similarity, west-to-east timing, weather and pollutant patterns
├── app.py              # Streamlit app for residents
├── dashboard.py        # simple monitoring dashboard for the replay
├── palette.py          # app colours
├── config.yaml         # all experiment settings (dates, horizons, features, LightGBM, alert level)
├── seoulair/           # shared code: data loading, features, models, plot style
├── assets/             # Seoul district boundaries (GeoJSON)
├── runs/               # one folder per training run: models/ and results/ (tables + figures)
└── REPORT.md           # detailed project report
```

## How to run

Python 3.10–3.12. Download the yearly `AIR_HOUR_YYYY.csv` files from [Seoul Open Data Plaza](https://data.seoul.go.kr/dataList/OA-15526/S/1/datasetView.do) into `data/raw/` first. They're too large for GitHub.

```bash
cd seoul-air-stream
python -m venv .venv
# Windows: .venv\Scripts\activate   macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

python 1_prepare.py
python 2_train.py
python 3_stream.py
python 4_evaluate.py
python 5_figures.py
python 6_patterns.py

streamlit run app.py
```

- Experiments are set in `config.yaml`. The `weather` and `future_weather` switches create the three model versions. Run `1_prepare.py` again after changing them.
- The app reads `runs/<run>/results/stream.sqlite`, which is created by `3_stream.py` and too large for Git. If it's missing, the app shows made-up demo data in the same layout.

## Tech stack

Python · pandas · NumPy · LightGBM · scikit-learn · Streamlit · Plotly · matplotlib · SQLite · Parquet (PyArrow)

## Team

This was a team project by three students. We planned the project, its structure and the first experiments together, then split the work between the forecasting pipeline, the Streamlit app and live demo, and the written paper. See [REPORT.md](seoul-air-stream/REPORT.md) for details.

---
*Data: Seoul Open Data Plaza (Seoul Metropolitan Government), Air Pollution in Seoul (Kaggle), Open-Meteo (ERA5, CC BY 4.0).*
