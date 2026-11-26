"""Step 4: compare the model forecasts and alert predictions.
Each forecast is matched with the reading at its target time, then accuracy
and alert metrics are calculated for the test period. Here we write the CSV
tables and summary report in the active run's results folder.
"""

import sqlite3

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from seoulair.data import DATA, load_config, load_run_paths

cfg = load_config()
run_id, _, results_dir = load_run_paths()
H, BAD = cfg["horizons"], cfg["alert_level"]
LONG = max(H)  # Use the longest horizon for the daily and district summaries.
TEST_START = pd.Timestamp(cfg["split"]["test_start"])
TEST_END = pd.Timestamp(cfg["split"]["test_end"])
TEST_YEAR = TEST_START.year
ORDER = ["persistence", "lightgbm"]
db_path = results_dir / "stream.sqlite"
con = sqlite3.connect(db_path)
names = pd.read_parquet(DATA / "stations.parquet").set_index("station")["name"]
tables = {}

# Match forecasts and alerts with the readings observed at the target time.
read = pd.read_sql("SELECT time, station, pm25 FROM readings", con, parse_dates=["time"])
truth = read.rename(columns={"time": "target_time", "pm25": "y"})
pred = pd.read_sql("SELECT * FROM predictions", con, parse_dates=["time", "target_time"])
pred = pred.merge(truth, on=["target_time", "station"]).dropna(subset=["y", "yhat"])
pred["err"] = (pred["yhat"] - pred["y"]).abs()
pred["model"] = pd.Categorical(pred["model"], ORDER, ordered=True)
alerts = pd.read_sql("SELECT * FROM alerts", con, parse_dates=["time", "target_time"])
alerts = alerts.merge(truth, on=["target_time", "station"]).dropna(subset=["y", "prob"])
alerts["bad"] = alerts["y"] > BAD


def scores(d):
    return pd.Series({"MAE": d["err"].mean(), "RMSE": np.sqrt((d["err"] ** 2).mean()), "n": len(d)})


def alert_scores(flag, bad):
    tp = (flag & bad).sum()
    return {"precision": tp / max(flag.sum(), 1), "recall": tp / bad.sum(), "F1": 2 * tp / (flag.sum() + bad.sum())}


# 1. Forecast accuracy by model and horizon.
test_pred = pred[pred["target_time"].between(TEST_START, TEST_END)]
for label, d in ((f"test_{TEST_YEAR}", test_pred), (f"all_{TEST_YEAR}", pred)):
    t = d.groupby(["horizon", "model"], observed=True).apply(scores, include_groups=False).reset_index()
    t["skill_vs_persistence"] = 1 - t["MAE"] / t.groupby("horizon")["MAE"].transform("first")
    tables[f"forecast_{label}"] = t

# 2. Monthly accuracy to see whether certain seasons are harder to forecast.
tables["mae_by_month"] = (pred.assign(month=pred["target_time"].dt.month)
                          .pivot_table(index=["horizon", "model"], columns="month", values="err", observed=True)
                          .round(2).reset_index())

# 3. Alert performance on the test period.
test_p = test_pred
test_a = alerts[alerts["target_time"].between(TEST_START, TEST_END)]
rows = []
for h in H:
    p = test_p[test_p["horizon"] == h]
    for m, rule in (("persistence", "PM2.5 now > 35"), ("lightgbm", "forecast > 35")):
        d = p[p["model"] == m]
        rows.append({"horizon": h, "method": rule, **alert_scores(d["yhat"] > BAD, d["y"] > BAD)})
    a = test_a[test_a["horizon"] == h]
    rows.append({"horizon": h, "method": "alert model: probability > tuned cut-off",
                 **alert_scores(a["alert"] == 1, a["bad"]),
                 "PR_AUC": average_precision_score(a["bad"], a["prob"]), "ROC_AUC": roc_auc_score(a["bad"], a["prob"])})
tables[f"alerts_test_{TEST_YEAR}"] = pd.DataFrame(rows)

# 4. Check calibration: does a 30% alert probability mean Bad air about 30% of the time?
bins = np.linspace(0, 1, 11)
tables["alert_calibration"] = (
    test_a.assign(bin=pd.cut(test_a["prob"], bins, include_lowest=True))
    .groupby(["horizon", "bin"], observed=True)
    .agg(mean_probability=("prob", "mean"), observed_share_bad=("bad", "mean"), n=("bad", "size"))
    .reset_index().assign(bin=lambda d: d["bin"].astype(str))
)

# 5. Examine the worst fine-dust days and the longest-horizon alert performance.
city_daily = read.groupby(read["time"].dt.floor("D"))["pm25"].mean().nlargest(10)
rows = []
for day, level in city_daily.items():
    d = pred[(pred["target_time"].dt.floor("D") == day) & (pred["horizon"] == LONG)]
    a = alerts[(alerts["target_time"].dt.floor("D") == day) & (alerts["horizon"] == LONG) & alerts["bad"]]
    r = {"day": day.date(), "city_mean_pm25": round(level, 1)}
    for m in ORDER:
        r[f"MAE_{m}"] = round(d.loc[d["model"] == m, "err"].mean(), 1)
    r[f"bad_hours_warned_{LONG}h_ahead"] = round(a["alert"].mean(), 2) if len(a) else np.nan
    rows.append(r)
tables["worst_days"] = pd.DataFrame(rows)

# 6. Compare air quality and forecast error across districts.
rs = read.groupby("station").agg(mean_pm25=("pm25", "mean"), hours_bad=("pm25", lambda s: (s > BAD).sum()))
rs[f"MAE_lightgbm_h{LONG}"] = pred[(pred["model"] == "lightgbm") & (pred["horizon"] == LONG)].groupby("station")["err"].mean()
tables["districts"] = rs.assign(name=names).sort_values("hours_bad", ascending=False).reset_index()

# Save all tables and create the text summary.
md = ["# Results (generated by 4_evaluate.py)\n"]
for name, t in tables.items():
    t.to_csv(results_dir / f"{name}.csv", index=False)
    t = t.copy()
    for c in t.select_dtypes("float").columns:
        t[c] = t[c].map(lambda v: f"{v:.3f}")
    md += [f"\n## {name}\n", "| " + " | ".join(map(str, t.columns)) + " |", "|---" * len(t.columns) + "|"]
    md += ["| " + " | ".join(map(str, r)) + " |" for r in t.itertuples(index=False)]
(results_dir / "summary.md").write_text("\n".join(md), encoding="utf-8")
print(f"Run ID: {run_id}")
print((results_dir / "summary.md").read_text(encoding="utf-8"))
