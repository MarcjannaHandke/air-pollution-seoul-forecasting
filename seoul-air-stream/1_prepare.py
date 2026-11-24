"""Step 1: download the data, remove invalid readings, and build the features.
We save the cleaned hourly observations and final feature table as Parquet files
because they load much faster than CSVs.
"""

from seoulair.data import DATA, POLLUTANTS, clean, download, load_config, load_raw
from seoulair.features import build_features

cfg = load_config()
download()
raw, stations, items = load_raw()
hourly = clean(raw)

print(f"{len(raw):,} rows in the CSV -> {len(hourly):,} station-hours on the full grid")
print("share of station-hours that are unusable (missing, negative or faulty):")
print(hourly[POLLUTANTS].isna().mean().round(3).to_string())
print("station-hours per status code:", hourly["fault_code"].value_counts().sort_index().to_dict())

hourly.to_parquet(DATA / "hourly.parquet", index=False)
stations.to_parquet(DATA / "stations.parquet", index=False)
items.to_parquet(DATA / "items.parquet", index=False)
build_features(hourly, stations, cfg).to_parquet(DATA / "features.parquet", index=False)
print("saved to", DATA)
