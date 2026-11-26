"""Step 3: replay the configured test period as an hourly stream.
The observations and precomputed features from the test period simulate a live stream.
A Model that predicts for a future state the current state (Persistence) provides the baseline, 
while LightGBM returns both the PM2.5 forecast and the probability of Bad air for every district 
and horizon.
The batch models stay fixed during the stream, so we calculate their forecasts
before replaying the year.

For each simulated hour:
  1. the readings for all 25 stations come in
  2. forecasts and alert probabilities for every horizon
  3. the readings, forecasts, and alerts are saved in SQLite
"""

import argparse
import json
import sqlite3
import time

import lightgbm as lgb
import numpy as np
import pandas as pd

from seoulair.data import DATA, load_config, load_run_paths
from seoulair.models import persistence

ap = argparse.ArgumentParser()
ap.add_argument("--start", help="override the configured test start")
ap.add_argument("--end", help="override the configured test end")
ap.add_argument("--speed", type=float, default=0, help="simulated hours per second (0 runs as fast as possible)")
ap.add_argument("--db", help="override the run-specific SQLite database path")
args = ap.parse_args()
cfg = load_config()
run_id, model_dir, results_dir = load_run_paths()
args.db = args.db or str(results_dir / "stream.sqlite")
H = cfg["horizons"]
start = pd.Timestamp(args.start or cfg["split"]["test_start"])
end = pd.Timestamp(args.end or cfg["split"]["test_end"])
if end < start:
    raise ValueError("stream end must be on or after stream start")

# Precompute the fixed batch-model forecasts.
feats = pd.read_parquet(DATA / "features.parquet")
period = feats[(feats["time"] >= start) & (feats["time"] <= end)]
if period.empty:
    raise ValueError(f"No feature rows found between {start} and {end}")
hourly = pd.read_parquet(DATA / "hourly.parquet", columns=["PM25"]).loc[period.index]
alert_cut = {int(h): v for h, v in json.loads((model_dir / "alert_thresholds.json").read_text()).items()}

table = period[["time", "station"]].copy()
table["pm25"] = hourly["PM25"].to_numpy()
for h in H:
    reg = lgb.Booster(model_file=str(model_dir / f"lightgbm_h{h}.txt"))
    clf = lgb.Booster(model_file=str(model_dir / f"alert_h{h}.txt"))
    table[f"persistence_h{h}"] = np.expm1(persistence(period))
    table[f"lightgbm_h{h}"] = np.expm1(reg.predict(period[reg.feature_name()]))
    table[f"prob_h{h}"] = clf.predict(period[clf.feature_name()])

# Replay the test period one hour at a time.
con = sqlite3.connect(args.db)
for name in ("readings", "predictions", "alerts", "drift", "meta"):  # "drift": left over from older runs
    con.execute(f"DROP TABLE IF EXISTS {name}")
con.executescript("""
    CREATE TABLE readings (time TEXT, station INT, pm25 REAL);
    CREATE TABLE predictions (time TEXT, target_time TEXT, station INT, horizon INT, model TEXT, yhat REAL);
    CREATE TABLE alerts (time TEXT, target_time TEXT, station INT, horizon INT, prob REAL, alert INT);
    CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT);
""")
print(f"streaming {period['time'].nunique()} hours ...")
t0 = time.time()
for i, (t, now) in enumerate(table.groupby("time")):
    tick = time.time()
    ts = t.strftime("%Y-%m-%d %H:%M")
    S, n = now["station"].tolist(), len(now)
    con.executemany("INSERT INTO readings VALUES (?,?,?)", zip([ts] * n, S, now["pm25"]))
    for h in H:
        tt = (t + pd.Timedelta(hours=h)).strftime("%Y-%m-%d %H:%M")
        for m in ("persistence", "lightgbm"):
            con.executemany("INSERT INTO predictions VALUES (?,?,?,?,?,?)",
                            zip([ts] * n, [tt] * n, S, [h] * n, [m] * n, now[f"{m}_h{h}"]))
        prob = now[f"prob_h{h}"]
        con.executemany("INSERT INTO alerts VALUES (?,?,?,?,?,?)",
                        zip([ts] * n, [tt] * n, S, [h] * n, prob, (prob > alert_cut[h]).astype(int)))
    con.execute("INSERT OR REPLACE INTO meta VALUES ('last_time', ?)", (ts,))

    if args.speed or i % 24 == 0:
        con.commit()
    if i % 720 == 0:
        print(f"  {ts}  ({time.time() - t0:.0f} s)")
    if args.speed:
        time.sleep(max(0, 1 / args.speed - (time.time() - tick)))
con.commit()
con.execute("CREATE INDEX IF NOT EXISTS ix_pred ON predictions(station, horizon, target_time)")
con.execute("CREATE INDEX IF NOT EXISTS ix_alert ON alerts(time, horizon)")
con.commit()
print(f"done in {time.time() - t0:.0f} s -> run {run_id}: {args.db}")
