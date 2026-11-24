"""Feature engineering for the forecasting models.

At time t, every feature uses readings from t or earlier. I use lagged values,
trailing rolling windows, and forward-filling. Only the y_h* target columns
look ahead. The pipeline test checks this so the features can be computed once
and then replayed safely through the simulated stream.
"""

import numpy as np
import pandas as pd

from seoulair.data import POLLUTANTS


def neighbours(stations, k):
    """The k nearest stations of every station (straight-line distance on the map)."""
    xy = stations[["lat", "lon"]].to_numpy() * [111.0, 88.0]  # Convert coordinates to approximate kilometres.
    dist = np.linalg.norm(xy[:, None] - xy[None, :], axis=-1)
    np.fill_diagonal(dist, np.inf)
    codes = stations["station"].to_numpy()
    return {codes[i]: list(codes[np.argsort(dist[i])[:k]]) for i in range(len(codes))}


def side_neighbours(stations, k, side):
    """The k nearest stations that lie west (or east) of each station; empty for the outermost ones."""
    lon = stations["lon"].to_numpy()
    xy = stations[["lat", "lon"]].to_numpy() * [111.0, 88.0]
    dist = np.linalg.norm(xy[:, None] - xy[None, :], axis=-1)
    codes = stations["station"].to_numpy()
    out = {}
    for i in range(len(codes)):
        on_side = lon < lon[i] if side == "west" else lon > lon[i]
        idx = np.where(on_side)[0]
        out[codes[i]] = list(codes[idx[np.argsort(dist[i, idx])][:k]])
    return out


def to_long(frames, times, codes):
    """Convert wide station frames into a long, ordered table."""
    out = pd.DataFrame({"time": np.repeat(times, len(codes)), "station": np.tile(codes, len(times))})
    for name, w in frames.items():
        out[name] = w.to_numpy(dtype="float32").reshape(-1)
    return out


def build_features(df, stations, cfg):
    """Create one row per station-hour with pollutant history, spatial features, calendar fields, and targets."""
    codes = np.sort(stations["station"].to_numpy())
    wide = {p: df.pivot(index="time", columns="station", values=p)[codes] for p in POLLUTANTS}
    pm = wide["PM25"].ffill(limit=cfg["features"]["ffill_limit"])
    nbrs = neighbours(stations, cfg["features"]["n_neighbours"])

    f = {f"pm_lag_{k}": pm.shift(k) for k in cfg["features"]["lags"]}
    for w in (6, 24):
        f[f"pm_mean_{w}"] = pm.rolling(w, min_periods=w // 2).mean()
        f[f"pm_std_{w}"] = pm.rolling(w, min_periods=w // 2).std()
        f[f"pm_max_{w}"] = pm.rolling(w, min_periods=w // 2).max()
    f["pm_diff_1"] = pm.diff(1)
    f["pm_diff_3"] = pm.diff(3)
    for p in POLLUTANTS[:-1]:
        filled = wide[p].ffill(limit=cfg["features"]["ffill_limit"])
        f[f"{p}_now"] = filled
        f[f"{p}_mean_24"] = filled.rolling(24, min_periods=12).mean()

    nb = pd.DataFrame({s: pm[nbrs[s]].mean(axis=1) for s in codes})
    city = pd.DataFrame({s: pm.mean(axis=1) for s in codes})
    f["nb_pm_mean"] = nb
    f["nb_pm_diff"] = pm - nb
    f["nb_pm_change_3"] = nb.diff(3)
    f["city_pm_mean"] = city
    f["city_pm_change_3"] = city.diff(3)
    # Add western and eastern neighbour features so the model can learn directional effects.
    for side in ("west", "east"):
        sn = side_neighbours(stations, cfg["features"]["n_neighbours"], side)
        m = pd.DataFrame({s: pm[sn[s]].mean(axis=1) if sn[s] else np.nan for s in codes}, index=pm.index)
        f[f"{side}_pm_mean"] = m
        f[f"{side}_pm_change_3"] = m.diff(3)

    y = np.log1p(wide["PM25"])  # Targets use the original clean reading, not a forward-filled value.
    for h in cfg["horizons"]:
        f[f"y_h{h}"] = y.shift(-h)

    out = to_long(f, pm.index, codes)
    out["hour"] = out["time"].dt.hour
    out["weekday"] = out["time"].dt.day_of_week
    out["month"] = out["time"].dt.month
    return out


def feature_columns(feats):
    """Return the input columns, excluding time, station, and target fields."""
    return [c for c in feats.columns if c not in ("time", "station") and not c.startswith(("y_h", "bad_h"))]


def split(df, cfg):
    """Split the data chronologically into training, validation, and test periods."""
    t1, t2 = pd.Timestamp(cfg["split"]["train_end"]), pd.Timestamp(cfg["split"]["val_end"])
    return df[df["time"] <= t1], df[(df["time"] > t1) & (df["time"] <= t2)], df[df["time"] > t2]
