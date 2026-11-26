"""Small, offline tests for the data and feature pipeline.

Run with: python -m pytest

The future-leakage test is especially important because it verifies that
3_stream.py can safely precompute features once for the whole year.
"""

import io
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import seoulair.data as data_module  # noqa: E402
from seoulair.data import POLLUTANTS, clean, load_air_hour, load_config  # noqa: E402
from seoulair.features import build_features, feature_columns, side_neighbours, split, weather_features  # noqa: E402
from seoulair.models import _lightgbm_params, add_alert_targets, refit_lightgbm  # noqa: E402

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


@pytest.fixture(scope="module")
def weather():
    rng = np.random.default_rng(1)
    hours = pd.date_range("2019-01-01", periods=24 * 20, freq="h")
    n = len(hours)
    return pd.DataFrame({"time": hours, "temperature": rng.normal(5, 3, n), "humidity": rng.uniform(30, 90, n),
                         "rain": rng.exponential(0.1, n), "pressure": rng.normal(1015, 5, n),
                         "wind_speed": rng.uniform(0, 20, n), "wind_dir": rng.uniform(0, 360, n),
                         "mixing_height": rng.uniform(100, 1500, n)})


def test_cleaning(data):
    hourly, _ = data
    assert len(hourly) == 5 * 24 * 20                        # missing hour restored on the grid
    assert hourly.loc[50, "PM25"] != hourly.loc[50, "PM25"]  # negative -> NaN
    assert hourly["fault"].sum() == 1 and np.isnan(hourly.loc[hourly["fault"], "PM25"]).all()


def test_load_air_hour_normalizes_to_station_hour_rows(tmp_path):
    item_codes = {1: "SO2", 3: "NO2", 5: "CO", 6: "O3", 8: "PM10", 9: "PM25"}
    rows = [
        ("2020010100", 101, code, -9999 if code == 8 else 20 + code, 4 if code == 9 else 0, 0, 0)
        for code in item_codes
    ]
    path = tmp_path / "AIR_HOUR_2020.csv"
    pd.DataFrame(rows, columns=[
        "측정일시", "측정소 코드", "측정항목", "평균값", "측정기 상태",
        "국가 기준초과 구분", "지자체 기준초과 구분",
    ]).to_csv(path, index=False, encoding="utf-8-sig")

    normalized = load_air_hour(path)
    assert normalized.loc[0, "time"] == pd.Timestamp("2020-01-01 00:00")
    assert normalized.loc[0, "station"] == 101
    assert normalized.loc[0, "PM25"] == 29
    assert normalized.loc[0, "status_PM25"] == 4

    cleaned = clean(normalized)
    assert np.isnan(cleaned.loc[0, "PM10"])
    assert np.isnan(cleaned.loc[0, "PM25"])
    assert cleaned.loc[0, "fault_code"] == 4


def test_load_air_hour_rejects_duplicate_measurements(tmp_path):
    rows = [
        ("2020010100", 101, code, 20, 0, 0, 0)
        for code in (1, 3, 5, 6, 8, 9)
    ]
    rows.append(rows[0])
    path = tmp_path / "AIR_HOUR_2020.csv"
    pd.DataFrame(rows, columns=[
        "측정일시", "측정소 코드", "측정항목", "평균값", "측정기 상태",
        "국가 기준초과 구분", "지자체 기준초과 구분",
    ]).to_csv(path, index=False, encoding="utf-8-sig")

    with pytest.raises(ValueError, match="duplicate time/station/item"):
        load_air_hour(path)


def test_load_raw_prefers_annual_files_for_years_they_cover(tmp_path, monkeypatch):
    monkeypatch.setattr(data_module, "RAW", tmp_path)
    codes = (1, 3, 5, 6, 8, 9)

    pd.DataFrame(
        [["2019-12-31 23:00:00", 101, 0.01, 0.02, 0.03, 0.4, 10, 8]],
        columns=["Measurement date", "Station code", "SO2", "NO2", "O3", "CO", "PM10", "PM2.5"],
    ).to_csv(tmp_path / "Measurement_summary.csv", index=False)
    pd.DataFrame(
        [("2019-12-31 23:00:00", 101, code, "", 0) for code in codes],
        columns=["Measurement date", "Station code", "Item code", "Unused", "Status"],
    ).to_csv(tmp_path / "Measurement_info.csv", index=False)
    pd.DataFrame([[101, "Station 101", "address", 37.5, 127.0]]).to_csv(
        tmp_path / "Measurement_station_info.csv", index=False
    )
    pd.DataFrame(
        [[code, f"item_{code}", "unit", 1, 2, 3, 4] for code in codes],
        columns=["code", "item", "unit", "good", "normal", "bad", "very_bad"],
    ).to_csv(tmp_path / "Measurement_item_info.csv", index=False)
    for year in (2019, 2020, 2021, 2022):
        time = "2019123123" if year == 2019 else f"{year}010100"
        pd.DataFrame(
            [(time, 101, code, 20, 0, 0, 0) for code in codes],
            columns=[
                "측정일시", "측정소 코드", "측정항목", "평균값", "측정기 상태",
                "국가 기준초과 구분", "지자체 기준초과 구분",
            ],
        ).to_csv(tmp_path / f"AIR_HOUR_{year}.csv", index=False, encoding="utf-8-sig")

    hourly, stations, _ = data_module.load_raw()
    assert set(hourly["time"].dt.year) == {2019, 2020, 2021, 2022}
    assert set(hourly["station"]) == {101}
    assert {"PM25", "status_PM25"}.issubset(hourly.columns)
    assert set(stations["station"]) == {101}
    replaced = hourly.loc[hourly["time"] == pd.Timestamp("2019-12-31 23:00"), "PM25"]
    assert replaced.tolist() == [20]


def test_each_training_run_gets_separate_artifact_directories(tmp_path, monkeypatch):
    runs = tmp_path / "runs"
    monkeypatch.setattr(data_module, "RUNS", runs)
    monkeypatch.setattr(data_module, "ACTIVE_RUN_FILE", runs / "active_run.txt")

    first_id, first_models, first_results = data_module.create_run()
    second_id, second_models, second_results = data_module.create_run()

    assert first_id != second_id
    assert first_models.is_dir() and first_results.is_dir()
    assert second_models.is_dir() and second_results.is_dir()
    assert data_module.load_run_paths() == (second_id, second_models, second_results)


def test_download_weather_refreshes_cache_without_requested_years(tmp_path, monkeypatch):
    monkeypatch.setattr(data_module, "RAW", tmp_path)
    pd.DataFrame({
        "time": ["2019-12-31T23:00"],
        **{name: [1.0] for name in data_module.WEATHER_VARS},
    }).to_csv(tmp_path / "weather_seoul.csv", index=False)
    requested = []
    hourly = {
        "time": ["2020-01-01T00:00", "2020-01-01T01:00"],
        **{name: [2.0, 3.0] for name in data_module.WEATHER_VARS},
    }

    def fake_urlopen(url, timeout):
        requested.append((url, timeout))
        return io.BytesIO(json.dumps({"hourly": hourly}).encode())

    monkeypatch.setattr(data_module.urllib.request, "urlopen", fake_urlopen)
    weather = data_module.download_weather("2020-01-01 00:00", "2020-01-01 01:00")

    assert len(requested) == 1 and requested[0][1] == 120
    assert weather["time"].tolist() == list(pd.date_range("2020-01-01", periods=2, freq="h"))
    assert weather["temperature"].tolist() == [2.0, 3.0]


def test_split_keeps_targets_inside_train_validation_and_test_windows():
    cfg = {
        "horizons": [1, 6],
        "split": {
            "train_start": "2020-01-01 00:00",
            "train_end": "2020-01-02 23:00",
            "val_end": "2020-01-04 23:00",
            "test_start": "2020-01-05 00:00",
            "test_end": "2020-01-06 23:00",
        },
    }
    data = pd.DataFrame({"time": pd.date_range("2020-01-01", "2020-01-07 23:00", freq="h")})

    train, val, test = split(data, cfg)

    assert train["time"].min() == pd.Timestamp("2020-01-01 00:00")
    assert train["time"].max() == pd.Timestamp("2020-01-02 17:00")
    assert val["time"].min() == pd.Timestamp("2020-01-03 00:00")
    assert val["time"].max() == pd.Timestamp("2020-01-04 17:00")
    assert test["time"].min() == pd.Timestamp("2020-01-05 00:00")
    assert test["time"].max() == pd.Timestamp("2020-01-06 23:00")


def test_split_rejects_training_start_without_horizon_room():
    cfg = {
        "horizons": [1, 6],
        "split": {
            "train_start": "2020-01-02 18:00",
            "train_end": "2020-01-02 23:00",
            "val_end": "2020-01-04 23:00",
            "test_start": "2020-01-05 00:00",
            "test_end": "2020-01-06 23:00",
        },
    }
    data = pd.DataFrame({"time": pd.date_range("2020-01-01", "2020-01-07 23:00", freq="h")})

    with pytest.raises(ValueError, match="training start"):
        split(data, cfg)


def test_refit_lightgbm_uses_selected_round_count():
    data = pd.DataFrame({
        "station": np.tile([101, 102, 103], 100),
        "x": np.linspace(0, 1, 300),
        "target": np.sin(np.linspace(0, 8, 300)),
    })
    cfg = {
        "seed": 42,
        "lightgbm": {"learning_rate": 0.1, "num_leaves": 7, "min_data_in_leaf": 10, "verbose": -1},
    }

    model = refit_lightgbm(data, ["station", "x"], "target", cfg, num_boost_round=3)

    assert model.current_iteration() == 3


def test_lightgbm_auto_device_uses_gpu_when_available(monkeypatch):
    monkeypatch.setattr("seoulair.models._gpu_available", lambda: True)
    cfg = {"seed": 42, "lightgbm": {"device_type": "auto", "learning_rate": 0.1}}

    params = _lightgbm_params(cfg, "binary")

    assert params["device_type"] == "gpu"
    assert params["objective"] == "binary"


def test_lightgbm_auto_device_falls_back_to_cpu(monkeypatch):
    monkeypatch.setattr("seoulair.models._gpu_available", lambda: False)
    cfg = {"seed": 42, "lightgbm": {"device_type": "auto", "learning_rate": 0.1}}

    params = _lightgbm_params(cfg, "l2")

    assert params["device_type"] == "cpu"
    assert params["objective"] == "l2"
    assert cfg["lightgbm"]["device_type"] == "auto"


def test_features_never_use_the_future(data, weather):
    """Overwrite all pollution AND weather after the cut-off with 999: no feature up to the cut-off may change."""
    hourly, stations = data
    cut = pd.Timestamp("2019-01-10 12:00")
    future_changed, weather_changed = hourly.copy(), weather.copy()
    future_changed.loc[future_changed["time"] > cut, POLLUTANTS] = 999.0
    weather_changed.loc[weather_changed["time"] > cut, weather.columns[1:]] = 999.0
    a = build_features(hourly, stations, CFG, weather)
    b = build_features(future_changed, stations, CFG, weather_changed)
    past, cols = a["time"] <= cut, feature_columns(a)
    assert not any(c.startswith("wx_future_h") for c in a.columns)
    assert any(c.startswith("wx_") for c in cols)  # the weather inputs are really part of the check
    np.testing.assert_array_equal(a.loc[past, cols].to_numpy(), b.loc[past, cols].to_numpy())


def test_future_weather_oracle_features_match_each_horizon(data, weather):
    hourly, stations = data
    cfg = {
        **CFG,
        "features": {**CFG["features"], "future_weather": True},
    }
    feats = build_features(hourly, stations, cfg, weather)
    time = pd.Timestamp("2019-01-02 00:00")
    row = feats[(feats["time"] == time) & (feats["station"] == 102)].iloc[0]
    weather_by_time = weather.set_index("time")

    np.testing.assert_allclose(
        row["wx_future_h6_wind_speed"],
        weather_by_time.loc[time + pd.Timedelta(hours=6), "wind_speed"],
    )
    np.testing.assert_allclose(
        row["wx_future_h12_temperature"],
        weather_by_time.loc[time + pd.Timedelta(hours=12), "temperature"],
    )
    cols_h6 = feature_columns(feats, horizon=6)
    assert "wx_future_h6_wind_speed" in cols_h6
    assert "wx_future_h12_temperature" not in cols_h6
    assert "wx_future_h12_temperature" in feature_columns(feats, horizon=12)


def test_future_weather_requires_weather_enabled_and_available(data):
    hourly, stations = data
    cfg = {
        **CFG,
        "features": {**CFG["features"], "weather": False, "future_weather": True},
    }

    with pytest.raises(ValueError, match="requires features.weather"):
        build_features(hourly, stations, cfg)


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


def test_wind_components_point_the_right_way():
    """wind_dir is where the wind comes FROM: 270 = from the west, 180 = from the south."""
    hours = pd.date_range("2019-01-01", periods=2, freq="h")
    w = pd.DataFrame({"time": hours, "wind_dir": [270.0, 180.0], "wind_speed": [10.0, 10.0], "rain": 0.0,
                      "humidity": 50.0, "temperature": 0.0, "pressure": 1000.0, "mixing_height": 500.0})
    f = weather_features(w, hours)
    np.testing.assert_allclose(f["wx_wind_from_west"], [10, 0], atol=1e-9)
    np.testing.assert_allclose(f["wx_wind_from_south"], [0, 10], atol=1e-9)
