"""Features for forecasting.

Rule: a feature at hour t uses only readings at hours <= t (shift by k >= 0, trailing
rolling windows, forward-fill). Only the targets y_h* look ahead.
tests/test_pipeline.py proves this, which is why features can be computed once for all
years and then replayed as a stream.
"""

import numpy as np
import pandas as pd

from seoulair.data import POLLUTANTS


def neighbours(stations, k):
    """The k nearest stations of every station (straight-line distance on the map)."""
    xy = stations[["lat", "lon"]].to_numpy() * [111.0, 88.0]  # degrees -> km at Seoul's latitude
    dist = np.linalg.norm(xy[:, None] - xy[None, :], axis=-1)
    np.fill_diagonal(dist, np.inf)
    codes = stations["station"].to_numpy()
    return {codes[i]: list(codes[np.argsort(dist[i])[:k]]) for i in range(len(codes))}


def to_long(frames, times, codes):
    """{name: wide (time x station) frame} -> long table ordered by (time, station)."""
    out = pd.DataFrame({"time": np.repeat(times, len(codes)), "station": np.tile(codes, len(times))})
    for name, w in frames.items():
        out[name] = w.to_numpy(dtype="float32").reshape(-1)
    return out


def build_features(df, stations, cfg):
    """One row per station-hour: PM2.5 history, other pollutants, neighbours, calendar, targets."""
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

    y = np.log1p(wide["PM25"])  # targets use the unfilled clean value
    for h in cfg["horizons"]:
        f[f"y_h{h}"] = y.shift(-h)

    out = to_long(f, pm.index, codes)
    out["hour"] = out["time"].dt.hour
    out["weekday"] = out["time"].dt.day_of_week
    out["month"] = out["time"].dt.month
    return out


def feature_columns(feats, neighbours=True):
    """Model inputs: everything except ids and targets (optionally without spatial features)."""
    cols = [c for c in feats.columns if c not in ("time", "station") and not c.startswith("y_h")]
    return [c for c in cols if neighbours or not c.startswith(("nb_", "city_"))]


def split(df, cfg):
    """Chronological train / validation / test."""
    t1, t2 = pd.Timestamp(cfg["split"]["train_end"]), pd.Timestamp(cfg["split"]["val_end"])
    return df[df["time"] <= t1], df[(df["time"] > t1) & (df["time"] <= t2)], df[df["time"] > t2]
