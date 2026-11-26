"""Step 2: tune on 2021, then refit the final batch models through 2021.

Initial models use all available years through 2020 for early stopping and
2021 for validation and alert-threshold tuning. Final models are refit through
2021 using the selected iteration counts. The 2022 holdout is not used in training.

For each forecast horizon we train two LightGBM models using the same inputs:
  - one estimates the PM2.5 value at t+h;
  - one estimates the probability that PM2.5 at t+h is "Bad" or worse.

The script saves both models, the tuned thresholds, and feature importance
scores for comparison and evaluation.
"""

import json

import numpy as np
import pandas as pd

from seoulair.data import DATA, create_run, load_config
from seoulair.features import feature_columns, split
from seoulair.models import add_alert_targets, refit_lightgbm, train_lightgbm

cfg = load_config()
feats = add_alert_targets(pd.read_parquet(DATA / "features.parquet"), cfg)
train, val, _ = split(feats, cfg)
refit_end = pd.Timestamp(cfg["split"]["val_end"]) - pd.Timedelta(hours=max(cfg["horizons"]))
refit_start = pd.Timestamp(cfg["split"]["train_start"])
refit_data = feats[feats["time"].between(refit_start, refit_end)]
run_id, model_dir, results_dir = create_run()
print(f"Run ID: {run_id}")

importance = {"forecast": {}, "alert": {}}
thresholds = {}
for h in cfg["horizons"]:
    cols = ["station", *feature_columns(feats, h)]
    # Tune the PM2.5 regression model, then refit through 2021.
    tuned_reg = train_lightgbm(train, val, cols, f"y_h{h}", cfg)
    reg = refit_lightgbm(refit_data, cols, f"y_h{h}", cfg, tuned_reg.best_iteration)
    reg.save_model(str(model_dir / f"lightgbm_h{h}.txt"))
    importance["forecast"][f"h{h}"] = pd.Series(reg.feature_importance("gain"), index=cols)

    # Tune the Bad-air classifier and its threshold, then refit the classifier.
    tuned_clf = train_lightgbm(train, val, cols, f"bad_h{h}", cfg, objective="binary")
    clf = refit_lightgbm(
        refit_data, cols, f"bad_h{h}", cfg, tuned_clf.best_iteration, objective="binary"
    )
    clf.save_model(str(model_dir / f"alert_h{h}.txt"))
    importance["alert"][f"h{h}"] = pd.Series(clf.feature_importance("gain"), index=cols)

    # Choose the probability cut-off with the best F1 score on validation data.
    v = val[val[f"bad_h{h}"].notna()]
    prob = tuned_clf.predict(v[cols], num_iteration=tuned_clf.best_iteration)
    bad = v[f"bad_h{h}"].to_numpy() == 1
    f1 = {round(c, 2): 2 * ((prob > c) & bad).sum() / ((prob > c).sum() + bad.sum()) for c in np.arange(0.05, 0.95, 0.05)}
    thresholds[h] = max(f1, key=f1.get)
    print(f"h={h:>2}: forecast {tuned_reg.best_iteration} trees, alert {tuned_clf.best_iteration} trees, "
          f"alert if probability > {thresholds[h]:.2f} (validation F1 {f1[thresholds[h]]:.3f})")

(model_dir / "alert_thresholds.json").write_text(json.dumps(thresholds))
for kind, name in (("forecast", "feature_importance.csv"), ("alert", "alert_feature_importance.csv")):
    pd.DataFrame(importance[kind]).sort_values("h1", ascending=False).to_csv(results_dir / name)
