"""Build the feature table: past pollution, nearby districts, weather and the forecast targets.

Every feature at hour t only uses data up to t. Only the y_h* targets look ahead.
"""

import numpy as np
import pandas as pd

from seoulair.data import POLLUTANTS


def _station_distances(stations):
    """Station codes and the distance between every pair of stations in km."""
    coordinates = stations[["lat", "lon"]].to_numpy() * [111.0, 88.0]  # degrees to km in Seoul
    distances = np.linalg.norm(coordinates[:, None] - coordinates[None, :], axis=-1)
    np.fill_diagonal(distances, np.inf)
    return stations["station"].to_numpy(), distances


def neighbours(stations, k):
    """Find the k nearest stations to each station."""
    codes, distances = _station_distances(stations)
    return {
        codes[index]: list(codes[np.argsort(distances[index])[:k]])
        for index in range(len(codes))
    }


def side_neighbours(stations, k, side):
    """Find the k nearest stations west or east of each station."""
    codes, distances = _station_distances(stations)
    longitude = stations["lon"].to_numpy()
    result = {}

    for index, code in enumerate(codes):
        on_side = longitude < longitude[index] if side == "west" else longitude > longitude[index]
        candidates = np.flatnonzero(on_side)
        nearest = candidates[np.argsort(distances[index, candidates])[:k]]
        result[code] = list(codes[nearest])

    return result


def to_long(frames, times, codes):
    """Turn hour x station tables into one long table with a row per station and hour."""
    columns = {
        "time": np.repeat(times, len(codes)),
        "station": np.tile(codes, len(times)),
    }
    for name, frame in frames.items():
        columns[name] = frame.to_numpy(dtype="float32").reshape(-1)
    return pd.DataFrame(columns)


def weather_features(weather, times):
    """City-wide weather features, using only weather up to each hour."""
    weather_by_time = weather.set_index("time").reindex(times)
    wind_direction = np.deg2rad(weather_by_time["wind_dir"])
    wind_speed = weather_by_time["wind_speed"]
    mixing_height = weather_by_time["mixing_height"]
    rain = weather_by_time["rain"]

    # Wind as west and south parts, because 359° and 1° are almost the same direction
    return {
        "wx_wind_from_west": -wind_speed * np.sin(wind_direction),
        "wx_wind_from_south": -wind_speed * np.cos(wind_direction),
        "wx_wind_speed": wind_speed,
        "wx_wind_speed_mean_24": wind_speed.rolling(24, min_periods=12).mean(),
        "wx_rain_6h": rain.rolling(6, min_periods=1).sum(),
        "wx_rain_24h": rain.rolling(24, min_periods=1).sum(),
        "wx_humidity": weather_by_time["humidity"],
        "wx_temperature": weather_by_time["temperature"],
        "wx_pressure_change_24": weather_by_time["pressure"].diff(24),
        "wx_mixing_height": mixing_height,
        "wx_mixing_height_mean_24": mixing_height.rolling(24, min_periods=12).mean(),
    }


def _pollution_features(df, codes, feature_config):
    """Past PM2.5 and other pollutants. Also returns raw and gap-filled PM2.5."""
    readings = {
        pollutant: df.pivot(index="time", columns="station", values=pollutant)[codes]
        for pollutant in POLLUTANTS
    }
    # Fill short gaps with the last reading. Interpolation would use the future.
    pm25 = readings["PM25"].ffill(limit=feature_config["ffill_limit"])
    frames = {
        f"pm_lag_{lag}": pm25.shift(lag)
        for lag in feature_config["lags"]
    }

    for window in (6, 24):
        history = pm25.rolling(window, min_periods=window // 2)
        frames[f"pm_mean_{window}"] = history.mean()
        frames[f"pm_std_{window}"] = history.std()
        frames[f"pm_max_{window}"] = history.max()

    frames["pm_diff_1"] = pm25.diff(1)
    frames["pm_diff_3"] = pm25.diff(3)

    for pollutant in POLLUTANTS[:-1]:
        values = readings[pollutant].ffill(limit=feature_config["ffill_limit"])
        frames[f"{pollutant}_now"] = values
        frames[f"{pollutant}_mean_24"] = values.rolling(24, min_periods=12).mean()

    return readings["PM25"], pm25, frames


def _spatial_features(pm25, stations, codes, neighbour_count):
    """PM2.5 of the nearest districts, the whole city, and the districts to the west and east."""
    nearby = neighbours(stations, neighbour_count)
    nearby_mean = pd.DataFrame({
        code: pm25[nearby[code]].mean(axis=1)
        for code in codes
    })
    city_mean = pm25.mean(axis=1)
    frames = {
        "nb_pm_mean": nearby_mean,
        "nb_pm_diff": pm25 - nearby_mean,
        "nb_pm_change_3": nearby_mean.diff(3),
        "city_pm_mean": pd.DataFrame({code: city_mean for code in codes}),
        "city_pm_change_3": pd.DataFrame({
            code: city_mean.diff(3) for code in codes
        }),
    }

    for side in ("west", "east"):
        side_stations = side_neighbours(stations, neighbour_count, side)
        side_mean = pd.DataFrame(
            {
                code: pm25[side_stations[code]].mean(axis=1)
                if side_stations[code]
                else np.nan
                for code in codes
            },
            index=pm25.index,
        )
        frames[f"{side}_pm_mean"] = side_mean
        frames[f"{side}_pm_change_3"] = side_mean.diff(3)

    return frames


def _station_weather_features(weather, times, codes, horizons, include_future):
    """Copy the city weather to every station.

    With future_weather we also add the real weather at the target hour. That is an oracle test only.
    """
    city_features = weather_features(weather, times)
    frames = {
        name: pd.DataFrame({code: values for code in codes}, index=times)
        for name, values in city_features.items()
    }

    if include_future:
        for horizon in horizons:
            for name, values in city_features.items():
                future_name = f"wx_future_h{horizon}_{name[3:]}"
                future_values = values.shift(-horizon)
                frames[future_name] = pd.DataFrame(
                    {code: future_values for code in codes},
                    index=times,
                )

    return frames


def _target_features(pm25, horizons):
    """Targets: log PM2.5 h hours later, from the real readings, not the gap-filled ones."""
    log_pm25 = np.log1p(pm25)
    return {
        f"y_h{horizon}": log_pm25.shift(-horizon)
        for horizon in horizons
    }


def build_features(df, stations, cfg, weather=None):
    """Build the full feature table with one row per station and hour."""
    feature_config = cfg["features"]
    use_weather = feature_config.get("weather", True)
    use_future_weather = feature_config.get("future_weather", False)

    if use_future_weather and not use_weather:
        raise ValueError("features.future_weather requires features.weather to be enabled")
    if use_future_weather and weather is None:
        raise ValueError("features.future_weather requires weather data")

    codes = np.sort(stations["station"].to_numpy())
    raw_pm25, pm25, frames = _pollution_features(df, codes, feature_config)
    frames.update(
        _spatial_features(pm25, stations, codes, feature_config["n_neighbours"])
    )

    if weather is not None and use_weather:
        frames.update(
            _station_weather_features(
                weather,
                pm25.index,
                codes,
                cfg["horizons"],
                use_future_weather,
            )
        )

    frames.update(_target_features(raw_pm25, cfg["horizons"]))
    result = to_long(frames, pm25.index, codes)
    result["hour"] = result["time"].dt.hour
    result["weekday"] = result["time"].dt.day_of_week
    result["month"] = result["time"].dt.month
    return result


def feature_columns(feats, horizon=None):
    """Model inputs: every column except ids and targets. Oracle weather only for the given horizon."""
    columns = [
        column
        for column in feats.columns
        if column not in ("time", "station")
        and not column.startswith(("y_h", "bad_h"))
    ]
    future_prefix = "wx_future_h"

    if horizon is None:
        return [column for column in columns if not column.startswith(future_prefix)]

    selected_prefix = f"{future_prefix}{horizon}_"
    return [
        column
        for column in columns
        if not column.startswith(future_prefix) or column.startswith(selected_prefix)
    ]


def split(df, cfg):
    """Split by time into train, validation and test.

    The last hours of train and validation are dropped, so no target reaches into the next period.
    """
    train_start = pd.Timestamp(cfg["split"]["train_start"])
    train_end = pd.Timestamp(cfg["split"]["train_end"])
    validation_end = pd.Timestamp(cfg["split"]["val_end"])
    test_start = pd.Timestamp(cfg["split"]["test_start"])
    test_end = pd.Timestamp(cfg["split"]["test_end"])
    target_lookahead = pd.Timedelta(hours=max(cfg["horizons"]))

    if train_start > train_end - target_lookahead:
        raise ValueError("training start must leave room for the maximum forecast horizon before train_end")
    if test_start <= validation_end or test_end < test_start:
        raise ValueError("test period must follow validation and have a nonnegative duration")

    train = df[df["time"].between(train_start, train_end - target_lookahead)]
    validation = df[
        (df["time"] > train_end)
        & (df["time"] <= validation_end - target_lookahead)
    ]
    test = df[df["time"].between(test_start, test_end)]
    return train, validation, test
