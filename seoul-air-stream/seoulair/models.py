"""All models. Forecasts are made in log(1 + PM2.5) space; np.expm1 turns them back into µg/m³.


We train a LightGBM is a gradient boosting ensemble of decision trees (supposed to be very strong)
--> for this problem tabular feature engeneering is needed, therefore a model that can handle mixed features,
missing values and can provide feature-importance is especially good. That is why teh LightGBM fits.


  persistence baseline: PM2.5 stays the same as now
  LightGBM    gradient boosting on the feature table, one model per horizon
  Online      River adaptive random forest that learns from every new reading (+ ADWIN drift detector)
"""

import math

import lightgbm as lgb
import numpy as np
import pandas as pd
from river import drift, forest

# ----------------------------------------------------------------------------- baseline
def persistence(feats):
    """Baseline: PM2.5 in h hours = PM2.5 now (the same for every horizon)."""
    return np.log1p(feats["pm_lag_0"].to_numpy())


# ----------------------------------------------------------------------------- LightGBM
def train_lightgbm(train, val, cols, h, cfg):
    """One booster for horizon h, early-stopped on the validation period."""
    tr, va = train[train[f"y_h{h}"].notna()], val[val[f"y_h{h}"].notna()]
    params = {**cfg["lightgbm"], "objective": "l2", "seed": cfg["seed"]}
    return lgb.train(
        params, lgb.Dataset(tr[cols], tr[f"y_h{h}"], categorical_feature=["station"]),
        num_boost_round=2000, valid_sets=[lgb.Dataset(va[cols], va[f"y_h{h}"])],
        callbacks=[lgb.early_stopping(100, verbose=False)],
    )


# ----------------------------------------------------------------------------- online (River)
ONLINE_INPUTS = ["pm_lag_0", "pm_lag_1", "pm_lag_2", "pm_lag_3", "pm_lag_6", "pm_lag_23", "pm_mean_24",
                 "pm_max_24", "pm_diff_3", "PM10_now", "NO2_now", "CO_now", "nb_pm_mean", "nb_pm_diff",
                 "city_pm_mean", "city_pm_change_3", "hour", "month"]


LOG_INPUTS = {"pm_lag_0", "pm_lag_1", "pm_lag_2", "pm_lag_3", "pm_lag_6", "pm_lag_23", "pm_mean_24", "pm_max_24",
              "PM10_now", "nb_pm_mean", "city_pm_mean"}


def online_x(row):
    """River needs plain dicts without NaN; PM values go on a log scale like the target."""
    return {k: -1.0 if math.isnan(v) else math.log1p(max(v, 0)) if k in LOG_INPUTS else float(v)
            for k, v in row.items()}


class OnlineForecaster:
    """Predict first, learn later: the truth for a forecast made at t arrives at t + h."""

    def __init__(self, cfg):
        self.horizons = cfg["horizons"]
        self.models = {h: forest.ARFRegressor(n_models=cfg["online"]["n_models"], seed=cfg["seed"])
                       for h in self.horizons}
        self.adwin = {h: drift.ADWIN() for h in self.horizons}
        self.pending = {}  # forecast time -> (stations, inputs, predictions)
        self.drifts = []   # (time, horizon) whenever ADWIN sees the error level change

    def predict(self, t, rows):
        xs = [online_x(r) for r in rows[ONLINE_INPUTS].to_dict("records")]
        last = np.log1p(rows["pm_lag_0"].fillna(0).to_numpy())
        preds = {}
        for h, m in self.models.items():
            p = np.array([m.predict_one(x) for x in xs])
            preds[h] = np.where(p == 0, last, p)  # an untrained model returns 0 -> use persistence
        self.pending[t] = (rows["station"].to_numpy(), xs, preds)
        return preds

    def learn(self, t, truth):
        """truth: clean PM2.5 at hour t, indexed by station."""
        for h in self.horizons:
            made = t - pd.Timedelta(hours=h)
            if made not in self.pending:
                continue
            stations, xs, preds = self.pending[made]
            for x, y, p in zip(xs, truth.reindex(stations).to_numpy(), preds[h]):
                if not np.isnan(y):
                    self.models[h].learn_one(x, math.log1p(y))
                    self.adwin[h].update(abs(math.expm1(p) - y))
                    if self.adwin[h].drift_detected:
                        self.drifts.append((t, h))
        self.pending.pop(t - pd.Timedelta(hours=max(self.horizons)), None)
