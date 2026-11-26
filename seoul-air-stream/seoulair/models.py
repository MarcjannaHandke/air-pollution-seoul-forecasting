"""Model definitions and shared training helpers.

I make forecasts in log(1 + PM2.5) space to reduce the influence of extreme
readings, then convert the predictions back to µg/m³ with np.expm1.

The project uses persistence as a baseline and LightGBM for both value
prediction and alert classification. LightGBM is a good fit because the inputs
are mixed tabular features and missing values are common.
"""

import lightgbm as lgb
import numpy as np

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
    params = {**cfg["lightgbm"], "objective": objective, "seed": cfg["seed"]}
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
    params = {**cfg["lightgbm"], "objective": objective, "seed": cfg["seed"]}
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
