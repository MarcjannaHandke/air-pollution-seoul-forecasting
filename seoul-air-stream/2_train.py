"""Step 2: train the batch models and tune the alert settings.

We trained the batch models on 2017-2018 and used January-June 2019 to tune the
alert thresholds. The feature table was built in the previous step, while the
model definitions live in seoulair/models.py.

For each forecast horizon we train two LightGBM models using the same inputs:
  - one estimates the PM2.5 value at t+h;
  - one estimates the probability that PM2.5 at t+h is "Bad" or worse.

The script saves both models, the tuned thresholds, and feature importance
scores for comparison and evaluation.
"""

import json

import numpy as np
import pandas as pd

from seoulair.data import DATA, MODELS, RESULTS, load_config
from seoulair.features import feature_columns, split
from seoulair.models import add_alert_targets, train_lightgbm

cfg = load_config()
MODELS.mkdir(exist_ok=True)
RESULTS.mkdir(exist_ok=True)
feats = add_alert_targets(pd.read_parquet(DATA / "features.parquet"), cfg)
train, val, _ = split(feats, cfg)
train = train[train["time"] <= train["time"].max() - pd.Timedelta(hours=max(cfg["horizons"]))]  # keep target dates in 2018
cols = ["station", *feature_columns(feats)]

importance = {"forecast": {}, "alert": {}}
thresholds = {}
for h in cfg["horizons"]:
    # Fit the PM2.5 regression model.
    reg = train_lightgbm(train, val, cols, f"y_h{h}", cfg)
    reg.save_model(str(MODELS / f"lightgbm_h{h}.txt"))
    importance["forecast"][f"h{h}"] = pd.Series(reg.feature_importance("gain"), index=cols)

    # Fit the model that estimates the chance of Bad air.
    clf = train_lightgbm(train, val, cols, f"bad_h{h}", cfg, objective="binary")
    clf.save_model(str(MODELS / f"alert_h{h}.txt"))
    importance["alert"][f"h{h}"] = pd.Series(clf.feature_importance("gain"), index=cols)

    # Choose the probability cut-off with the best F1 score on validation data.
    v = val[val[f"bad_h{h}"].notna()]
    prob, bad = clf.predict(v[cols], num_iteration=clf.best_iteration), v[f"bad_h{h}"].to_numpy() == 1
    f1 = {round(c, 2): 2 * ((prob > c) & bad).sum() / ((prob > c).sum() + bad.sum()) for c in np.arange(0.05, 0.95, 0.05)}
    thresholds[h] = max(f1, key=f1.get)
    print(f"h={h:>2}: forecast {reg.best_iteration} trees, alert {clf.best_iteration} trees, "
          f"alert if probability > {thresholds[h]:.2f} (validation F1 {f1[thresholds[h]]:.3f})")

(MODELS / "alert_thresholds.json").write_text(json.dumps(thresholds))
for kind, name in (("forecast", "feature_importance.csv"), ("alert", "alert_feature_importance.csv")):
    pd.DataFrame(importance[kind]).sort_values("h1", ascending=False).to_csv(RESULTS / name)
