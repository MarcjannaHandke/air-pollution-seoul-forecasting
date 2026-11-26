"""Model definitions and shared training helpers.

I make forecasts in log(1 + PM2.5) space to reduce the influence of extreme
readings, then convert the predictions back to µg/m³ with np.expm1.

The project uses persistence as a baseline and LightGBM for both value
prediction and alert classification. LightGBM is a good fit because the inputs
are mixed tabular features and missing values are common.
"""

from functools import lru_cache

import lightgbm as lgb
import numpy as np


@lru_cache(maxsize=1)
def _gpu_available():
    """Check once whether this LightGBM build can train on an OpenCL GPU."""
    x = np.arange(32, dtype=np.float32).reshape(-1, 1)
    y = np.arange(32, dtype=np.float32)
    try:
        lgb.train(
            {
                "objective": "regression",
                "device_type": "gpu",
                "verbosity": -1,
                "min_data_in_leaf": 1,
                "max_bin": 15,
            },
            lgb.Dataset(x, label=y),
            num_boost_round=1,
        )
    except lgb.basic.LightGBMError as exc:
        print(f"LightGBM GPU unavailable ({exc}); using CPU.")
        return False
    print("LightGBM GPU available; using GPU.")
    return True


def _lightgbm_params(cfg, objective):
    """Resolve the configured device and return parameters for one LightGBM model."""
    configured_device = cfg["lightgbm"].get("device_type", "auto")
    if configured_device not in {"auto", "cpu", "gpu"}:
        raise ValueError("lightgbm.device_type must be 'auto', 'cpu', or 'gpu'")
    device = configured_device
    if device == "auto":
        device = "gpu" if _gpu_available() else "cpu"
    params = {k: v for k, v in cfg["lightgbm"].items() if k != "device_type"}
    return {**params, "objective": objective, "seed": cfg["seed"], "device_type": device}


# Baseline model
def persistence(feats):
    """Predict that PM2.5 h hours ahead equals the current reading."""
    return np.log1p(feats["pm_lag_0"].to_numpy())


# LightGBM models
def train_lightgbm(train, val, cols, target, cfg, objective="l2"):
    """Train one booster on a target column and stop early using validation data.

    I use objective="l2" for PM2.5 values and objective="binary" for Bad-air probability.
    """
    tr, va = train[train[target].notna()], val[val[target].notna()]
    params = _lightgbm_params(cfg, objective)
    return lgb.train(
        params, lgb.Dataset(tr[cols], tr[target], categorical_feature=["station"]),
        num_boost_round=2000, valid_sets=[lgb.Dataset(va[cols], va[target])],
        callbacks=[lgb.early_stopping(100, verbose=False)],
    )


def refit_lightgbm(data, cols, target, cfg, num_boost_round, objective="l2"):
    """Refit on all available historical rows using the iteration count selected on validation."""
    fit = data[data[target].notna()]
    if fit.empty:
        raise ValueError(f"No training rows with a known {target} target")
    params = _lightgbm_params(cfg, objective)
    return lgb.train(
        params, lgb.Dataset(fit[cols], fit[target], categorical_feature=["station"]),
        num_boost_round=num_boost_round,
    )


def add_alert_targets(feats, cfg):
    """Add bad_h{h}: 1 for an above-threshold reading, 0 otherwise, or NaN if unknown."""
    for h in cfg["horizons"]:
        y = feats[f"y_h{h}"]
        feats[f"bad_h{h}"] = (np.expm1(y) > cfg["alert_level"]).astype(float).where(y.notna())
    return feats
