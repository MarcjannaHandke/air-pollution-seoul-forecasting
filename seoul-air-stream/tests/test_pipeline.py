"""Small, offline tests for the data and feature pipeline.

Run with: python -m pytest

The future-leakage test is especially important because it verifies that
3_stream.py can safely precompute features once for the whole year.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from seoulair.data import POLLUTANTS, clean, load_config  # noqa: E402
from seoulair.features import build_features, feature_columns, side_neighbours  # noqa: E402
from seoulair.models import add_alert_targets  # noqa: E402

CFG = load_config()


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(0)
    stations = pd.DataFrame({"station": [101, 102, 103, 104, 105], "lat": [37.57, 37.56, 37.54, 37.55, 37.60],
                             "lon": [127.00, 126.97, 127.00, 127.05, 127.03]})
    hours = pd.date_range("2019-01-01", periods=24 * 20, freq="h")
    df = pd.DataFrame([(t, s) for t in hours for s in stations["station"]], columns=["time", "station"])
    for p in POLLUTANTS:
        df[p] = 20 + 10 * np.sin(df["time"].dt.hour / 24 * 2 * np.pi) + rng.normal(0, 3, len(df))
        df[f"status_{p}"] = 0
    df.loc[50, "PM25"] = -1           # invalid value
    df.loc[120, "status_PM25"] = 4    # power cut
    df = df.drop(index=300)           # missing station-hour
    return clean(df), stations


def test_cleaning(data):
    hourly, _ = data
    assert len(hourly) == 5 * 24 * 20                        # missing hour restored on the grid
    assert hourly.loc[50, "PM25"] != hourly.loc[50, "PM25"]  # negative -> NaN
    assert hourly["fault"].sum() == 1 and np.isnan(hourly.loc[hourly["fault"], "PM25"]).all()


def test_features_never_use_the_future(data):
    hourly, stations = data
    cut = pd.Timestamp("2019-01-10 12:00")
    future_changed = hourly.copy()
    future_changed.loc[future_changed["time"] > cut, POLLUTANTS] = 999.0
    a, b = build_features(hourly, stations, CFG), build_features(future_changed, stations, CFG)
    past, cols = a["time"] <= cut, feature_columns(a)
    np.testing.assert_array_equal(a.loc[past, cols].to_numpy(), b.loc[past, cols].to_numpy())


def test_targets_are_exactly_h_hours_ahead(data):
    hourly, stations = data
    f = build_features(hourly, stations, CFG)
    pm = hourly.loc[hourly["station"] == 102, "PM25"].to_numpy()
    for h in CFG["horizons"]:
        y = f.loc[f["station"] == 102, f"y_h{h}"].to_numpy()
        np.testing.assert_allclose(y[:-h], np.log1p(pm[h:]), rtol=1e-6)


def test_directional_neighbours_are_on_the_right_side(data):
    _, stations = data
    lon = stations.set_index("station")["lon"]
    for side in ("west", "east"):
        for s, nbrs in side_neighbours(stations, 4, side).items():
            assert all((lon[n] < lon[s]) if side == "west" else (lon[n] > lon[s]) for n in nbrs)


def test_alert_target_matches_threshold(data):
    hourly, stations = data
    f = add_alert_targets(build_features(hourly, stations, CFG), CFG)
    for h in CFG["horizons"]:
        known = f[f"y_h{h}"].notna()
        assert ((np.expm1(f.loc[known, f"y_h{h}"]) > CFG["alert_level"]) == (f.loc[known, f"bad_h{h}"] == 1)).all()
        assert f.loc[~known, f"bad_h{h}"].isna().all()
