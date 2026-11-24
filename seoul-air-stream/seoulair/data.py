"""Shared paths, configuration, download, and data-cleaning helpers."""

import urllib.request
import zipfile
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
DATA = ROOT / "data"
MODELS = ROOT / "models"
RESULTS = ROOT / "results"
DB = DATA / "stream.sqlite"

POLLUTANTS = ["SO2", "NO2", "O3", "CO", "PM10", "PM25"]
ITEM_CODES = {1: "SO2", 3: "NO2", 5: "CO", 6: "O3", 8: "PM10", 9: "PM25"}
KAGGLE_URL = "https://www.kaggle.com/api/v1/datasets/download/bappekim/air-pollution-in-seoul"


def load_config():
    return yaml.safe_load((ROOT / "config.yaml").read_text())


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


def load_raw():
    """Load hourly pollutant readings and join the status code for each pollutant."""
    df = pd.read_csv(RAW / "Measurement_summary.csv")
    df = df.rename(columns={"Measurement date": "time", "Station code": "station", "PM2.5": "PM25"})
    df["time"] = pd.to_datetime(df["time"])
    df = df[["time", "station", *POLLUTANTS]]

    info = pd.read_csv(RAW / "Measurement_info.csv", usecols=[0, 1, 2, 4])
    info.columns = ["time", "station", "item", "status"]
    info["time"] = pd.to_datetime(info["time"])
    info["item"] = "status_" + info["item"].map(ITEM_CODES)
    status = info.pivot_table(index=["time", "station"], columns="item", values="status", aggfunc="max")

    stations = pd.read_csv(RAW / "Measurement_station_info.csv")
    stations.columns = ["station", "name", "address", "lat", "lon"]
    items = pd.read_csv(RAW / "Measurement_item_info.csv")
    items.columns = ["code", "item", "unit", "good", "normal", "bad", "very_bad"]
    items["item"] = items["item"].replace({"PM2.5": "PM25"})
    return df.merge(status.reset_index(), on=["time", "station"], how="left"), stations, items


def clean(df):
    """Fill the full hourly grid and mark negative or instrument-flagged readings as missing.

    For each pollutant p, raw_p keeps the published value and p contains a
    missing value when the reading is negative or its status is not zero.
    fault_code is the highest status code reported during the hour.
    """
    hours = pd.date_range(df["time"].min(), df["time"].max(), freq="h")
    grid = pd.MultiIndex.from_product([hours, sorted(df["station"].unique())], names=["time", "station"])
    df = df.drop_duplicates(["time", "station"]).set_index(["time", "station"]).reindex(grid).reset_index()

    status = df[[f"status_{p}" for p in POLLUTANTS]].fillna(0)
    for p in POLLUTANTS:
        df[f"raw_{p}"] = df[p]
        df[p] = df[p].where((df[p] >= 0) & (status[f"status_{p}"] == 0))
    df["fault_code"] = status.max(axis=1).astype(int)
    df["fault"] = df["fault_code"] > 0
    return df.drop(columns=status.columns)
