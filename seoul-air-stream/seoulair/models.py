"""The models: persistence as baseline, and LightGBM for the forecast and the alert.

Forecasts are made for log(1 + PM2.5), so rare extreme values do not dominate training.
np.expm1 turns them back into µg/m³.
"""

from functools import lru_cache

import lightgbm as lgb
import numpy as np


@lru_cache(maxsize=1)
def _gpu_available():
    """Try a tiny training run on the GPU once. Fall back to CPU if it fails."""
    sample_features = np.arange(32, dtype=np.float32).reshape(-1, 1)
    sample_targets = np.arange(32, dtype=np.float32)
    try:
        lgb.train(
            {
                "objective": "regression",
                "device_type": "gpu",
                "verbosity": -1,
                "min_data_in_leaf": 1,
                "max_bin": 15,
            },
            lgb.Dataset(sample_features, label=sample_targets),
            num_boost_round=1,
        )
    except lgb.basic.LightGBMError as exc:
        print(f"LightGBM GPU unavailable ({exc}); using CPU.")
        return False
    print("LightGBM GPU available; using GPU.")
    return True


def _lightgbm_params(cfg, objective):
    """LightGBM settings from config.yaml, with the device resolved (auto picks GPU if possible)."""
    configured_device = cfg["lightgbm"].get("device_type", "auto")
    if configured_device not in {"auto", "cpu", "gpu"}:
        raise ValueError("lightgbm.device_type must be 'auto', 'cpu', or 'gpu'")
    device = configured_device
    if device == "auto":
        device = "gpu" if _gpu_available() else "cpu"
    params = {k: v for k, v in cfg["lightgbm"].items() if k != "device_type"}
    return {**params, "objective": objective, "seed": cfg["seed"], "device_type": device}


# Baseline
def persistence(feats):
    """Forecast "no change": PM2.5 later = PM2.5 now."""
    return np.log1p(feats["pm_lag_0"].to_numpy())


# LightGBM models
def train_lightgbm(train, val, cols, target, cfg, objective="l2"):
    """Train one model and stop when the validation score stops improving.

    objective="l2" for the PM2.5 forecast, "binary" for the chance of Bad air.
    """
    training_rows = train[train[target].notna()]
    validation_rows = val[val[target].notna()]
    params = _lightgbm_params(cfg, objective)
    return lgb.train(
        params,
        lgb.Dataset(
            training_rows[cols],
            training_rows[target],
            categorical_feature=["station"],
        ),
        num_boost_round=2000,
        valid_sets=[lgb.Dataset(validation_rows[cols], validation_rows[target])],
        callbacks=[lgb.early_stopping(100, verbose=False)],
    )


def refit_lightgbm(data, cols, target, cfg, num_boost_round, objective="l2"):
    """Train again on train + validation, with the number of trees found by train_lightgbm."""
    fit = data[data[target].notna()]
    if fit.empty:
        raise ValueError(f"No training rows with a known {target} target")
    params = _lightgbm_params(cfg, objective)
    return lgb.train(
        params,
        lgb.Dataset(fit[cols], fit[target], categorical_feature=["station"]),
        num_boost_round=num_boost_round,
    )


def add_alert_targets(feats, cfg):
    """Add bad_h{h}: 1 if PM2.5 h hours later is above the alert level, 0 if not, empty if unknown."""
    for horizon in cfg["horizons"]:
        target = feats[f"y_h{horizon}"]
        feats[f"bad_h{horizon}"] = (
            (np.expm1(target) > cfg["alert_level"])
            .astype(float)
            .where(target.notna())
        )
    return feats
