"""Tests on a small synthetic dataset (no download needed):  python -m pytest

The key test is test_features_never_use_the_future: it is what allows 3_stream.py to compute
features once instead of hour by hour.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from seoulair.data import POLLUTANTS, clean, load_config  # noqa: E402
from seoulair.features import build_features, feature_columns  # noqa: E402
from seoulair.models import OnlineForecaster  # noqa: E402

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


def test_online_model_learns_only_when_truth_arrives(data):
    """A forecast for t+h may only be learned from once hour t+h has been streamed."""
    hourly, stations = data
    f = build_features(hourly, stations, CFG)
    model = OnlineForecaster(CFG)
    learned = dict.fromkeys(CFG["horizons"], 0)
    for h, m in model.models.items():  # count learning calls instead of really learning
        m.learn_one = lambda x, y, h=h: learned.__setitem__(h, learned[h] + 1)
    for i, (t, rows) in enumerate(list(f.groupby("time"))[200:210]):
        model.learn(t, hourly[hourly["time"] == t].set_index("station")["PM25"])
        for h in learned:  # 5 stations x number of forecasts issued at least h hours ago
            assert learned[h] == 5 * max(0, i - h + 1)
        model.predict(t, rows)
