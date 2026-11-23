"""Step 3: replay 2019 hour by hour as a live stream and store everything in SQLite.

Each simulated hour:
  1. the readings of all 25 stations arrive
  2. the online model learns from forecasts whose target hour has now arrived (test-then-train)
  3. every model forecasts PM2.5 for t+1, t+3, t+6; the fault detector scores the hour
  4. forecasts, alerts and anomaly scores go to SQLite (read by dashboard.py and 4_evaluate.py)

Batch models (baselines, LightGBM, GRU) never change during the stream, so their forecasts are
computed up front from the causal feature table - identical to computing them hour by hour.

    python 3_stream.py                                    # all of 2019, as fast as possible (~15-25 min)
    python 3_stream.py --start 2019-02-25 --end 2019-03-10 --speed 2 --db data/demo.sqlite   # live demo
"""

import argparse
import json
import pickle
import sqlite3
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch

from seoulair.data import DATA, DB, MODELS, load_config
from seoulair.models import BASELINES, OnlineForecaster, iforest_score

ap = argparse.ArgumentParser()
ap.add_argument("--start", default="2019-01-01 00:00")
ap.add_argument("--end", default="2019-12-31 23:00")
ap.add_argument("--speed", type=float, default=0, help="simulated hours per second (0 = as fast as possible)")
ap.add_argument("--db", default=str(DB))
args = ap.parse_args()
cfg = load_config()
H = cfg["horizons"]
start, end = pd.Timestamp(args.start), pd.Timestamp(args.end)

# --- precompute everything that does not learn during the stream ------------------------------
feats = pd.read_parquet(DATA / "features.parquet")
hourly = pd.read_parquet(DATA / "hourly.parquet", columns=["raw_PM25", "PM25", "fault_code"])
anom = pd.read_parquet(DATA / "anomaly.parquet", columns=["zscore", "rule_flag"])
gru_pred = torch.load(MODELS / "gru.pt", weights_only=False).predict(feats)  # needs the 48 h before start
bundle = pickle.load(open(MODELS / "iforest.pkl", "rb"))
iforest = iforest_score(bundle, pd.read_parquet(DATA / "anomaly.parquet"))
alert_cut = {int(h): v for h, v in json.loads((MODELS / "alert_thresholds.json").read_text()).items()}

forecasts = {}  # model -> horizon -> log forecasts for every row of `feats`
forecasts.update({name: {h: f(feats, h) for h in H} for name, f in BASELINES.items()})
boosters = {h: lgb.Booster(model_file=str(MODELS / f"lightgbm_h{h}.txt")) for h in H}
forecasts["lightgbm"] = {h: boosters[h].predict(feats[boosters[h].feature_name()]) for h in H}
forecasts["gru"] = {h: gru_pred[:, i] for i, h in enumerate(H)}

# all tables share the (time, station) row order, so they can be stacked column-wise
table = feats[["time", "station"]].copy()
for model, by_h in forecasts.items():
    for h, p in by_h.items():
        table[f"{model}_h{h}"] = np.expm1(p)
table["pm25_raw"], table["pm25"] = hourly["raw_PM25"].to_numpy(), hourly["PM25"].to_numpy()
table["fault_code"] = hourly["fault_code"].to_numpy()
table["iforest"], table["zscore"], table["rule_flag"] = iforest, anom["zscore"].to_numpy(), anom["rule_flag"].to_numpy()

# --- online model: warm up on late 2018 without recording -------------------------------------
online = OnlineForecaster(cfg)
warm = feats[(feats["time"] >= pd.Timestamp(cfg["online"]["warmup_start"])) & (feats["time"] < start)]
print(f"warming up the online model on {warm['time'].nunique()} hours ...")
for t, rows in warm.groupby("time"):
    online.learn(t, table.loc[rows.index].set_index("station")["pm25"])
    online.predict(t, rows)
online.drifts.clear()

# --- the stream -------------------------------------------------------------------------------
con = sqlite3.connect(args.db)
for name in ("readings", "predictions", "anomalies", "alerts", "drift", "meta"):
    con.execute(f"DROP TABLE IF EXISTS {name}")
con.executescript("""
    CREATE TABLE readings (time TEXT, station INT, pm25_raw REAL, pm25 REAL, fault_code INT);
    CREATE TABLE predictions (time TEXT, target_time TEXT, station INT, horizon INT, model TEXT, yhat REAL);
    CREATE TABLE anomalies (time TEXT, station INT, iforest REAL, zscore REAL, rule_flag INT, flag INT);
    CREATE TABLE alerts (time TEXT, target_time TEXT, station INT, horizon INT, yhat REAL);
    CREATE TABLE drift (time TEXT, horizon INT);
    CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT);
""")
models = [*forecasts, "river"]
period = feats[(feats["time"] >= start) & (feats["time"] <= end)]
print(f"streaming {period['time'].nunique()} hours ...")
t0 = time.time()
for i, (t, rows) in enumerate(period.groupby("time")):
    tick = time.time()
    now = table.loc[rows.index].copy()
    online.learn(t, now.set_index("station")["pm25"])          # truth for forecasts made at t-h arrives
    for h, p in online.predict(t, rows).items():               # then forecast
        now[f"river_h{h}"] = np.expm1(p)

    ts = t.strftime("%Y-%m-%d %H:%M")
    S = now["station"].tolist()
    con.executemany("INSERT INTO readings VALUES (?,?,?,?,?)",
                    zip([ts] * 25, S, now["pm25_raw"], now["pm25"], now["fault_code"]))
    con.executemany("INSERT INTO anomalies VALUES (?,?,?,?,?,?)",
                    zip([ts] * 25, S, now["iforest"], now["zscore"], now["rule_flag"].astype(int),
                        ((now["iforest"] > bundle["threshold"]) | now["rule_flag"]).astype(int)))
    for h in H:
        tt = (t + pd.Timedelta(hours=h)).strftime("%Y-%m-%d %H:%M")
        for m in models:
            con.executemany("INSERT INTO predictions VALUES (?,?,?,?,?,?)",
                            zip([ts] * 25, [tt] * 25, S, [h] * 25, [m] * 25, now[f"{m}_h{h}"]))
        hot = now[now[f"lightgbm_h{h}"] > alert_cut[h]]
        con.executemany("INSERT INTO alerts VALUES (?,?,?,?,?)",
                        zip([ts] * len(hot), [tt] * len(hot), hot["station"], [h] * len(hot), hot[f"lightgbm_h{h}"]))
    con.executemany("INSERT INTO drift VALUES (?,?)", [(ts, h) for d, h in online.drifts if d == t])
    con.execute("INSERT OR REPLACE INTO meta VALUES ('last_time', ?)", (ts,))

    if args.speed or i % 24 == 0:
        con.commit()
    if i % 720 == 0:
        print(f"  {ts}  ({time.time() - t0:.0f} s)")
    if args.speed:
        time.sleep(max(0, 1 / args.speed - (time.time() - tick)))
con.commit()
con.execute("CREATE INDEX IF NOT EXISTS ix_pred ON predictions(station, horizon, target_time)")
con.commit()
print(f"done in {time.time() - t0:.0f} s -> {args.db}")
