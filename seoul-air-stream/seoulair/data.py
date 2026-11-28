"""Paths, settings, run folders, and loading and cleaning the raw data."""

import json
import re
import urllib.parse
import urllib.request
import zipfile
from datetime import datetime
from pathlib import Path

import pandas as pd
import yaml

# Project folders
ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
DATA = ROOT / "data"
RUNS = ROOT / "runs"
ACTIVE_RUN_FILE = RUNS / "active_run.txt"

# Pollutants and the item codes used in the annual Seoul files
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
    """Read config.yaml."""
    return yaml.safe_load((ROOT / "config.yaml").read_text())


def create_run():
    """Create a new run folder with models/ and results/ and make it the active run."""
    RUNS.mkdir(exist_ok=True)
    while True:  # retry in the rare case that the timestamp already exists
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
    """Return the folders of the active run (the last one created by 2_train.py)."""
    if not ACTIVE_RUN_FILE.is_file():
        raise FileNotFoundError("No trained run found; run 2_train.py first.")
    run_id = ACTIVE_RUN_FILE.read_text(encoding="utf-8").strip()
    if not re.fullmatch(r"\d{8}_\d{6}_\d{6}", run_id):
        raise ValueError(f"Invalid active run ID: {run_id!r}")
    run_dir = RUNS / run_id
    return run_id, run_dir / "models", run_dir / "results"


def download():
    """Download the Kaggle Seoul dataset. We only use its station list."""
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
    """Read one AIR_HOUR_YYYY.csv file and turn it into one row per station and hour."""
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

    # Times look like YYYYMMDDHH and pollutants are item codes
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

    # One column per pollutant, plus a status column for each
    values = raw.pivot(index=["time", "station"], columns="item", values="value")
    statuses = raw.pivot(index=["time", "station"], columns="item", values="status").add_prefix("status_")
    missing_pollutants = set(POLLUTANTS) - set(values.columns)
    if missing_pollutants:
        raise ValueError(f"{path} is missing pollutant items: {sorted(missing_pollutants)}")

    normalized = values.join(statuses).reset_index()
    columns = ["time", "station", *POLLUTANTS, *(f"status_{p}" for p in POLLUTANTS)]
    return normalized[columns]


def download_weather(start, end):
    """Hourly weather for central Seoul from Open-Meteo (ERA5, free, CC BY 4.0).

    The download is saved in data/raw/weather_seoul.csv and reused when it covers all hours.
    wind_dir is where the wind comes from (270 = west). mixing_height is how high the
    air near the ground mixes, in metres.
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
        "latitude": 37.5665,  # Seoul City Hall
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
    """Load all AIR_HOUR files and the station list."""
    stations = pd.read_csv(RAW / "Measurement_station_info.csv")
    stations.columns = ["station", "name", "address", "lat", "lon"]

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
    if not annual_measurements:
        raise FileNotFoundError(f"No AIR_HOUR_YYYY.csv files found in {RAW}")
    return pd.concat(annual_measurements, ignore_index=True), stations


def clean(df):
    """Give every station a row for every hour and blank out readings we cannot trust.

    A value is removed when it is negative or the instrument reported a problem (status not 0).
    fault_code keeps the highest status code of the hour.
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
        hourly[pollutant] = hourly[pollutant].where(
            (hourly[pollutant] >= 0)
            & (status_values[f"status_{pollutant}"] == 0)
        )
    hourly["fault_code"] = status_values.max(axis=1).astype(int)
    return hourly.drop(columns=status_values.columns)
