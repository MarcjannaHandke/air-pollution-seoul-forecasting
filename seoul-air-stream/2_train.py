"""Step 2: train the batch models on 2017-2018, tune on 2019 H1 (~8 min on a laptop CPU).

Writes models/lightgbm_h*.txt, models/lightgbm_noneigh_h*.txt, models/gru.pt, models/iforest.pkl,
models/alert_thresholds.json, results/feature_importance.csv
"""

import json
import pickle

import numpy as np
import pandas as pd
import torch

from seoulair.data import DATA, MODELS, RESULTS, load_config
from seoulair.features import feature_columns, split
from seoulair.models import GRUForecaster, train_iforest, train_lightgbm

cfg = load_config()
MODELS.mkdir(exist_ok=True)
RESULTS.mkdir(exist_ok=True)
feats = pd.read_parquet(DATA / "features.parquet")
train, val, _ = split(feats, cfg)
train = train[train["time"] <= train["time"].max() - pd.Timedelta(hours=max(cfg["horizons"]))]  # targets stay in 2018

# LightGBM with all features, and without neighbour features (ablation experiment)
importance, boosters = {}, {}
for tag, use_neighbours in (("lightgbm", True), ("lightgbm_noneigh", False)):
    cols = ["station", *feature_columns(feats, neighbours=use_neighbours)]
    for h in cfg["horizons"]:
        booster = train_lightgbm(train, val, cols, h, cfg)
        booster.save_model(str(MODELS / f"{tag}_h{h}.txt"))
        print(f"{tag} h={h}: {booster.best_iteration} trees")
        if use_neighbours:
            boosters[h] = booster
            importance[f"h{h}"] = pd.Series(booster.feature_importance("gain"), index=cols)
pd.DataFrame(importance).sort_values("h1", ascending=False).to_csv(RESULTS / "feature_importance.csv")

# Alert threshold: the forecast level that best separates "Bad" hours (F1) on the validation period.
# Forecasts of log values are pulled towards typical levels, so the best cut-off is below 35 µg/m³.
thresholds = {}
for h in cfg["horizons"]:
    v = val[val[f"y_h{h}"].notna()]
    pred = np.expm1(boosters[h].predict(v[boosters[h].feature_name()], num_iteration=boosters[h].best_iteration))
    bad = np.expm1(v[f"y_h{h}"]) > cfg["alert_level"]
    f1 = {c: 2 * ((pred > c) & bad).sum() / ((pred > c).sum() + bad.sum()) for c in range(20, 41)}
    thresholds[h] = max(f1, key=f1.get)
    print(f"alert threshold h={h}: forecast > {thresholds[h]} µg/m³ (validation F1 {f1[thresholds[h]]:.3f})")
(MODELS / "alert_thresholds.json").write_text(json.dumps(thresholds))

# GRU
gru = GRUForecaster(cfg, feats["station"].nunique()).fit(feats, cfg["split"]["train_end"], cfg["split"]["val_end"])
torch.save(gru, MODELS / "gru.pt")

# Isolation Forest fault detector
af = pd.read_parquet(DATA / "anomaly.parquet")
af_train, af_val, _ = split(af, cfg)
bundle = train_iforest(af_train, af_val, cfg)
pickle.dump(bundle, open(MODELS / "iforest.pkl", "wb"))
print(f"Isolation Forest threshold {bundle['threshold']:.3f}")
