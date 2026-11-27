"""Shared paths, configuration, download, and data-cleaning helpers."""

import json
import re
import urllib.parse
import urllib.request
import zipfile
from datetime import datetime
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
DATA = ROOT / "data"
MODELS = ROOT / "models"
RESULTS = ROOT / "results"
DB = DATA / "stream.sqlite"
RUNS = ROOT / "runs"
ACTIVE_RUN_FILE = RUNS / "active_run.txt"

POLLUTANTS = ["SO2", "NO2", "O3", "CO", "PM10", "PM25"]
ITEM_CODES = {1: "SO2", 3: "NO2", 5: "CO", 6: "O3", 8: "PM10", 9: "PM25"}
KAGGLE_URL = "https://www.kaggle.com/api/v1/datasets/download/bappekim/air-pollution-in-seoul"
WEATHER_URL = "https://archive-api.open-meteo.com/v1/archive"
WEATHER_VARS = {  # Open-Meteo name -> our name
    "temperature_2m": "temperature",
    "relative_humidity_2m": "humidity",
    "precipitation": "rain",
    "surface_pressure": "pressure",
    "wind_speed_10m": "wind_speed",
    "wind_direction_10m": "wind_dir",
    "boundary_layer_height": "mixing_height",
}


def load_config():
    return yaml.safe_load((ROOT / "config.yaml").read_text())


def create_run():
    """Create unique artifact directories and mark the run used by later pipeline steps."""
    RUNS.mkdir(exist_ok=True)
    while True:
        run_id = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        run_dir = RUNS / run_id
        try:
            run_dir.mkdir()
            break
        except FileExistsError:
            continue

    model_dir = run_dir / "models"
    results_dir = run_dir / "results"
    model_dir.mkdir()
    results_dir.mkdir()
    ACTIVE_RUN_FILE.write_text(run_id, encoding="utf-8")
    return run_id, model_dir, results_dir


def load_run_paths():
    """Return the artifact paths for the most recently trained run."""
    if not ACTIVE_RUN_FILE.is_file():
        raise FileNotFoundError("No trained run found; run 2_train.py first.")
    run_id = ACTIVE_RUN_FILE.read_text(encoding="utf-8").strip()
    if not re.fullmatch(r"\d{8}_\d{6}_\d{6}", run_id):
        raise ValueError(f"Invalid active run ID: {run_id!r}")
    run_dir = RUNS / run_id
    return run_id, run_dir / "models", run_dir / "results"


def download():
    """Download the public Kaggle archive if the raw CSV files are missing."""
    if (RAW / "Measurement_summary.csv").exists():
        return
    RAW.mkdir(parents=True, exist_ok=True)
    zip_path = RAW / "seoul.zip"
    if not zip_path.exists():
        urllib.request.urlretrieve(KAGGLE_URL, zip_path)
    with zipfile.ZipFile(zip_path) as z:
        for name in z.namelist():
            if name.endswith(".csv"):
                (RAW / Path(name).name).write_bytes(z.read(name))


def load_air_hour(path):
    """Normalize a long-format annual air-quality file to station-hour rows."""
    path = Path(path)
    raw = pd.read_csv(path, encoding="utf-8-sig")
    raw = raw.rename(columns={
        "측정일시": "time",
        "측정소 코드": "station",
        "측정항목": "item",
        "평균값": "value",
        "측정기 상태": "status",
    })
    required = {"time", "station", "item", "value", "status"}
    missing = required - set(raw.columns)
    if missing:
        raise ValueError(f"{path} is missing required columns: {sorted(missing)}")

    raw["time"] = pd.to_datetime(raw["time"].astype(str), format="%Y%m%d%H", errors="raise")
    raw["station"] = pd.to_numeric(raw["station"], errors="raise").astype(int)
    item_codes = pd.to_numeric(raw["item"], errors="raise").astype(int)
    unknown_items = set(item_codes.unique()) - set(ITEM_CODES)
    if unknown_items:
        raise ValueError(f"{path} contains unknown measurement item codes: {sorted(unknown_items)}")
    raw["item"] = item_codes.map(ITEM_CODES)
    raw["value"] = pd.to_numeric(raw["value"], errors="raise")
    raw["status"] = pd.to_numeric(raw["status"], errors="raise")
    if raw["status"].isna().any():
        raise ValueError(f"{path} contains missing instrument status values")

    key = ["time", "station", "item"]
    if raw.duplicated(key).any():
        raise ValueError(f"{path} contains duplicate time/station/item rows")

    values = raw.pivot(index=["time", "station"], columns="item", values="value")
    statuses = raw.pivot(index=["time", "station"], columns="item", values="status").add_prefix("status_")
    missing_pollutants = set(POLLUTANTS) - set(values.columns)
    if missing_pollutants:
        raise ValueError(f"{path} is missing pollutant items: {sorted(missing_pollutants)}")

    normalized = values.join(statuses).reset_index()
    columns = ["time", "station", *POLLUTANTS, *(f"status_{p}" for p in POLLUTANTS)]
    return normalized[columns]


def download_weather(start, end):
    """Hourly weather for central Seoul, cached with coverage for the requested period.

    Source: Open-Meteo historical weather API (ERA5 reanalysis, ~25 km grid), free and without an API key.
    Weather data by Open-Meteo.com, licensed CC BY 4.0. Times are Seoul local time, like the pollution data.
    wind_dir is where the wind comes FROM (270 = from the west); wind_speed in km/h; rain in mm per hour;
    mixing_height (boundary layer height) in m = how high the air near the ground mixes.
    """
    path = RAW / "weather_seoul.csv"
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    if end < start:
        raise ValueError("weather end must be on or after weather start")
    requested_hours = pd.date_range(start.floor("h"), end.floor("h"), freq="h")
    required = {"time", *WEATHER_VARS.values()}
    if path.exists():
        cached = pd.read_csv(path).rename(columns=WEATHER_VARS)
        if required.issubset(cached.columns):
            cached["time"] = pd.to_datetime(cached["time"])
            if requested_hours.isin(cached["time"]).all():
                return cached

    RAW.mkdir(parents=True, exist_ok=True)
    query = urllib.parse.urlencode({
        "latitude": 37.5665,
        "longitude": 126.978,
        "timezone": "Asia/Seoul",
        "start_date": start.strftime("%Y-%m-%d"),
        "end_date": end.strftime("%Y-%m-%d"),
        "hourly": ",".join(WEATHER_VARS),
    })
    with urllib.request.urlopen(f"{WEATHER_URL}?{query}", timeout=120) as response:
        weather = pd.DataFrame(json.load(response)["hourly"])
    weather.to_csv(path, index=False)
    weather = weather.rename(columns=WEATHER_VARS)
    weather["time"] = pd.to_datetime(weather["time"])
    return weather


def load_raw():
    """Load hourly readings, preferring annual-format files for any year they cover."""
    air_quality = pd.read_csv(RAW / "Measurement_summary.csv")
    air_quality = air_quality.rename(
        columns={
            "Measurement date": "time",
            "Station code": "station",
            "PM2.5": "PM25",
        }
    )
    air_quality["time"] = pd.to_datetime(air_quality["time"])
    air_quality = air_quality[["time", "station", *POLLUTANTS]]

    measurement_info = pd.read_csv(
        RAW / "Measurement_info.csv", usecols=[0, 1, 2, 4]
    )
    measurement_info.columns = ["time", "station", "item", "status"]
    measurement_info["time"] = pd.to_datetime(measurement_info["time"])
    measurement_info["item"] = (
        "status_" + measurement_info["item"].map(ITEM_CODES)
    )
    status_by_item = measurement_info.pivot_table(
        index=["time", "station"],
        columns="item",
        values="status",
        aggfunc="max",
    )

    stations = pd.read_csv(RAW / "Measurement_station_info.csv")
    stations.columns = ["station", "name", "address", "lat", "lon"]
    items = pd.read_csv(RAW / "Measurement_item_info.csv")
    items.columns = ["code", "item", "unit", "good", "normal", "bad", "very_bad"]
    items["item"] = items["item"].replace({"PM2.5": "PM25"})
    air_quality = air_quality.merge(
        status_by_item.reset_index(),
        on=["time", "station"],
        how="left",
    )

    annual_measurements = []
    annual_years = set()
    for air_hour_file in sorted(RAW.glob("AIR_HOUR_*.csv")):
        year_text = air_hour_file.stem.rsplit("_", 1)[-1]
        if len(year_text) != 4 or not year_text.isdigit():
            raise ValueError(f"{air_hour_file} must have a four-digit year in its filename")
        file_year = int(year_text)
        if file_year in annual_years:
            raise ValueError(f"Multiple AIR_HOUR files found for {file_year}")
        annual_data = load_air_hour(air_hour_file)
        data_years = set(annual_data["time"].dt.year.unique())
        if data_years != {file_year}:
            raise ValueError(f"{air_hour_file} contains years {sorted(data_years)}, expected only {file_year}")
        unknown_stations = set(annual_data["station"]) - set(stations["station"])
        if unknown_stations:
            raise ValueError(f"{air_hour_file} contains stations without metadata: {sorted(unknown_stations)}")
        annual_years.add(file_year)
        annual_measurements.append(annual_data)
    if annual_measurements:
        # Annual-format files are the authoritative source for their years.
        air_quality = air_quality.loc[
            ~air_quality["time"].dt.year.isin(annual_years)
        ]
        air_quality = pd.concat(
            [air_quality, *annual_measurements],
            ignore_index=True,
            sort=False,
        )
    return air_quality, stations, items


def clean(df):
    """Fill the full hourly grid and mark negative or instrument-flagged readings as missing.

    For each pollutant p, raw_p keeps the published value and p contains a
    missing value when the reading is negative or its status is not zero.
    fault_code is the highest status code reported during the hour.
    """
    hours = pd.date_range(df["time"].min(), df["time"].max(), freq="h")
    grid = pd.MultiIndex.from_product(
        [hours, sorted(df["station"].unique())],
        names=["time", "station"],
    )
    hourly = (
        df.drop_duplicates(["time", "station"])
        .set_index(["time", "station"])
        .reindex(grid)
        .reset_index()
    )

    status_values = hourly[
        [f"status_{pollutant}" for pollutant in POLLUTANTS]
    ].fillna(0)
    for pollutant in POLLUTANTS:
        hourly[f"raw_{pollutant}"] = hourly[pollutant]
        hourly[pollutant] = hourly[pollutant].where(
            (hourly[pollutant] >= 0)
            & (status_values[f"status_{pollutant}"] == 0)
        )
    hourly["fault_code"] = status_values.max(axis=1).astype(int)
    hourly["fault"] = hourly["fault_code"] > 0
    return hourly.drop(columns=status_values.columns)
