"""Step 4: score every model from the stream database (~1 min).

Writes results/*.csv and results/summary.md (all tables in one readable file).
"""

import json
import sqlite3

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from seoulair.data import DATA, DB, MODELS, RESULTS, load_config
from seoulair.features import split

cfg = load_config()
H, BAD = cfg["horizons"], cfg["alert_level"]
VAL_END = pd.Timestamp(cfg["split"]["val_end"])
ORDER = ["persistence", "seasonal_naive", "lightgbm", "gru", "river"]
con = sqlite3.connect(DB)
names = pd.read_parquet(DATA / "stations.parquet").set_index("station")["name"]
tables = {}

# forecasts joined with the value that was actually measured at the target hour
read = pd.read_sql("SELECT time, station, pm25, fault_code FROM readings", con, parse_dates=["time"])
pred = pd.read_sql("SELECT * FROM predictions", con, parse_dates=["time", "target_time"])
pred = pred.merge(read.rename(columns={"time": "target_time", "pm25": "y"})[["target_time", "station", "y"]],
                  on=["target_time", "station"]).dropna(subset=["y", "yhat"])
pred["err"] = (pred["yhat"] - pred["y"]).abs()
pred["model"] = pd.Categorical(pred["model"], ORDER, ordered=True)


def scores(d):
    return pd.Series({"MAE": d["err"].mean(), "RMSE": np.sqrt((d["err"] ** 2).mean()), "n": len(d)})


# 1. accuracy per model and horizon, with skill = improvement over persistence
for label, d in (("test_2019H2", pred[pred["target_time"] > VAL_END]), ("all_2019", pred)):
    t = d.groupby(["horizon", "model"], observed=True).apply(scores, include_groups=False).reset_index()
    t["skill_vs_persistence"] = 1 - t["MAE"] / t.groupby("horizon")["MAE"].transform("first")
    tables[f"forecast_{label}"] = t

# 2. month by month through 2019 (batch models vs the online model)
tables["mae_by_month"] = (pred.assign(month=pred["target_time"].dt.month)
                          .pivot_table(index=["horizon", "model"], columns="month", values="err", observed=True)
                          .round(2).reset_index())

# 3. alerts: is PM2.5 going to be above 35 (Bad or worse)? Test period only.
tuned = {int(h): v for h, v in json.loads((MODELS / "alert_thresholds.json").read_text()).items()}
rows = []
test = pred[pred["target_time"] > VAL_END]
for (h, m), d in test.groupby(["horizon", "model"], observed=True):
    for rule, cut in (("> 35", BAD), ("tuned", tuned[h])):
        if rule == "tuned" and (m not in ("lightgbm", "gru", "river") or cut == BAD):
            continue
        hit, bad = d["yhat"] > cut, d["y"] > BAD
        tp = (hit & bad).sum()
        rows.append({"horizon": h, "model": m, "alert if forecast": f"> {cut}", "precision": tp / hit.sum(),
                     "recall": tp / bad.sum(), "F1": 2 * tp / (hit.sum() + bad.sum())})
tables["alerts_test_2019H2"] = pd.DataFrame(rows)

# 4. ablation: LightGBM with vs without neighbour-station features (test period)
_, _, ftest = split(pd.read_parquet(DATA / "features.parquet"), cfg)
rows = []
for h in H:
    d = ftest[ftest[f"y_h{h}"].notna()]
    for tag in ("lightgbm", "lightgbm_noneigh"):
        b = lgb.Booster(model_file=str(MODELS / f"{tag}_h{h}.txt"))
        mae = np.abs(np.expm1(b.predict(d[b.feature_name()])) - np.expm1(d[f"y_h{h}"])).mean()
        rows.append({"horizon": h, "model": tag, "MAE": mae})
tables["ablation_neighbours"] = pd.DataFrame(rows).pivot(index="horizon", columns="model", values="MAE").reset_index()

# 5. the 10 worst fine-dust days of 2019: error and share of "Bad" hours caught 6 h ahead
city_daily = read.groupby(read["time"].dt.floor("D"))["pm25"].mean().nlargest(10)
rows = []
for day, level in city_daily.items():
    d = pred[(pred["target_time"].dt.floor("D") == day) & (pred["horizon"] == 6)]
    r = {"day": day.date(), "city_mean_pm25": round(level, 1)}
    for m in ("persistence", "lightgbm", "gru", "river"):
        dm = d[d["model"] == m]
        r[f"MAE_{m}"] = round(dm["err"].mean(), 1)
        r[f"caught_{m}"] = round((dm.loc[dm["y"] > BAD, "yhat"] > tuned[6]).mean(), 2)
    rows.append(r)
tables["worst_days_h6"] = pd.DataFrame(rows)

# 6. fault detection against the instrument status codes
a = pd.read_sql("SELECT a.*, r.fault_code, r.pm25 FROM anomalies a JOIN readings r USING (time, station) "
                "WHERE r.pm25_raw IS NOT NULL", con, parse_dates=["time"])  # missing hours are not readings
fault, rule = a["fault_code"] > 0, a["rule_flag"] == 1
z_cut = a.loc[a["time"] <= VAL_END, "zscore"].quantile(1 - cfg["anomaly"]["contamination"])
i_cut = a.loc[a["time"] <= VAL_END, "iforest"].quantile(1 - cfg["anomaly"]["contamination"])
city = a.groupby("time")["pm25"].transform("mean")
healthy = ~fault & ~rule
rows = []
for name, score, cut in (("Isolation Forest", a["iforest"], i_cut), ("z-score (own history only)", a["zscore"], z_cut)):
    flag = score.fillna(-1) > cut
    for subset, m in (("all hours", slice(None)), ("not caught by rule", ~rule)):
        f, s, fl = fault[m], score[m].fillna(-1), flag[m]
        rows.append({"detector": name, "hours": subset, "PR_AUC": average_precision_score(f, s),
                     "precision": (fl & f).sum() / fl.sum(), "recall": (fl & f).sum() / f.sum()})
    rows[-1]["false alarms in pollution events"] = flag[healthy & (city > BAD)].mean()
    rows[-1]["false alarms otherwise"] = flag[healthy & (city <= BAD)].mean()
rows.append({"detector": "rule: negative value", "hours": "all hours",
             "precision": (rule & fault).sum() / rule.sum(), "recall": (rule & fault).sum() / fault.sum()})
tables["fault_detection_2019"] = pd.DataFrame(rows)
caught = (a["iforest"] > i_cut) | rule
tables["fault_recall_by_status_code"] = (a[fault].assign(caught=caught[fault])
                                         .groupby("fault_code")["caught"].agg(["size", "mean"])
                                         .rename(columns={"size": "hours", "mean": "recall (forest or rule)"})
                                         .reset_index())

# 7. concept drift detected by ADWIN on the online model's error
d = pd.read_sql("SELECT * FROM drift", con, parse_dates=["time"])
if len(d):
    tables["drift_by_month"] = (d.groupby([d["time"].dt.month.rename("month"), "horizon"]).size()
                                .unstack(fill_value=0).reset_index())

# 8. districts: where is the air worst, and is the model worse there?
rs = read.groupby("station").agg(mean_pm25=("pm25", "mean"), hours_bad=("pm25", lambda s: (s > BAD).sum()))
rs["MAE_lightgbm_h6"] = pred[(pred["model"] == "lightgbm") & (pred["horizon"] == 6)].groupby("station")["err"].mean()
tables["districts"] = rs.assign(name=names).sort_values("hours_bad", ascending=False).reset_index()

# write everything
RESULTS.mkdir(exist_ok=True)
md = ["# Results (generated by 4_evaluate.py)\n"]
for name, t in tables.items():
    t.to_csv(RESULTS / f"{name}.csv", index=False)
    t = t.copy()
    for c in t.select_dtypes("float").columns:
        t[c] = t[c].map(lambda v: f"{v:.3f}")
    md += [f"\n## {name}\n", "| " + " | ".join(map(str, t.columns)) + " |", "|---" * len(t.columns) + "|"]
    md += ["| " + " | ".join(map(str, r)) + " |" for r in t.itertuples(index=False)]
(RESULTS / "summary.md").write_text("\n".join(md), encoding="utf-8")
print((RESULTS / "summary.md").read_text(encoding="utf-8"))
