"""Step 1: download the data, clean it, and build both feature tables (~30 s).

Writes data/hourly.parquet, data/features.parquet, data/anomaly.parquet, data/stations.parquet, data/items.parquet
"""

from seoulair.data import DATA, POLLUTANTS, clean, download, load_config, load_raw
from seoulair.features import anomaly_features, build_features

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
anomaly_features(hourly, stations, cfg).to_parquet(DATA / "anomaly.parquet", index=False)
print("saved to", DATA)
