"""Download, clean, and prepare the air-quality and weather data."""

from seoulair.data import DATA, POLLUTANTS, clean, download, download_weather, load_config, load_raw
from seoulair.features import build_features


def main():
    config = load_config()
    download()
    raw_measurements, stations, items = load_raw()
    hourly = clean(raw_measurements)

    print(f"{len(raw_measurements):,} rows in the CSV -> {len(hourly):,} station-hours on the full grid")
    print("Share of station-hours that are unusable (missing, negative, or faulty):")
    print(hourly[POLLUTANTS].isna().mean().round(3).to_string())
    print("Station-hours per status code:", hourly["fault_code"].value_counts().sort_index().to_dict())

    hourly.to_parquet(DATA / "hourly.parquet", index=False)
    stations.to_parquet(DATA / "stations.parquet", index=False)
    items.to_parquet(DATA / "items.parquet", index=False)

    weather = download_weather(hourly["time"].min(), hourly["time"].max())
    missing_weather = int(weather.isna().sum().sum())
    print(f"Weather: {len(weather):,} hours, {missing_weather} missing values (Open-Meteo / ERA5)")
    weather.to_parquet(DATA / "weather.parquet", index=False)

    features = build_features(hourly, stations, config, weather)
    features.to_parquet(DATA / "features.parquet", index=False)
    print("Saved to", DATA)


if __name__ == "__main__":
    main()
