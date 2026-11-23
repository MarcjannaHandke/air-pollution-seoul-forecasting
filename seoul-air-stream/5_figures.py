"""Step 5: figures for the slides, report and paper -> results/figures/*.png (~30 s)."""

import sqlite3

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from seoulair.data import DATA, DB, RESULTS, load_config
from seoulair.style import ALERT, BAND_COLORS, MODEL_COLORS, MODEL_NAMES, MUTED, matplotlib_style

cfg = load_config()
matplotlib_style()
OUT = RESULTS / "figures"
OUT.mkdir(parents=True, exist_ok=True)
hourly = pd.read_parquet(DATA / "hourly.parquet", columns=["time", "station", "PM25", "fault"])


def save(fig, name):
    fig.savefig(OUT / f"{name}.png")
    plt.close(fig)
    print("  ", name)


# --- data exploration ---------------------------------------------------------------------------
daily = hourly.groupby(hourly["time"].dt.floor("D"))["PM25"].mean()
fig, ax = plt.subplots(figsize=(10, 3.5))
ax.plot(daily.index, daily, color=BAND_COLORS["Normal"], lw=0.8, label="daily mean")
ax.plot(daily.index, daily.rolling(30, center=True).mean(), color=MODEL_COLORS["measured"], label="30-day mean")
ax.axhline(cfg["alert_level"], color=ALERT, ls=":", lw=1)
ax.annotate("'Bad' above 35 µg/m³", (1.0, cfg["alert_level"]), xycoords=("axes fraction", "data"),
            xytext=(4, 0), textcoords="offset points", va="center", color="#52514e", fontsize=9)
ax.set(ylabel="PM2.5 (µg/m³), city mean", title="Seoul PM2.5 2017–2019: a fine-dust season every winter and spring")
ax.legend(loc="upper right")
save(fig, "1_timeline")

fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.2), sharey=True)
by_hour = hourly.groupby(hourly["time"].dt.hour)["PM25"].mean()
by_month = hourly.groupby(hourly["time"].dt.month)["PM25"].mean()
a1.plot(by_hour.index, by_hour, color=MODEL_COLORS["measured"], marker="o", ms=4)
a1.set(xlabel="hour of day", ylabel="mean PM2.5 (µg/m³)", title="Daily cycle")
a2.bar(by_month.index, by_month, color=BAND_COLORS["Normal"], width=0.7)
a2.set(xlabel="month", title="Seasonal cycle", xticks=range(1, 13))
save(fig, "2_cycles")

faults = hourly.groupby(["station", hourly["time"].dt.to_period("M")])["fault"].mean().unstack()
fig, ax = plt.subplots(figsize=(10, 4.5))
im = ax.imshow(faults, aspect="auto", cmap="Blues", vmin=0, vmax=0.2)
ax.set_yticks(range(len(faults)), faults.index, fontsize=7)
ax.set_xticks(range(0, faults.shape[1], 3), [str(c) for c in faults.columns[::3]], rotation=45, fontsize=8)
ax.grid(False)
fig.colorbar(im, label="share of hours with a fault code")
ax.set_title("Instrument faults by station and month")
save(fig, "3_faults")

# --- results ------------------------------------------------------------------------------------
if (RESULTS / "forecast_test_2019H2.csv").exists():
    t = pd.read_csv(RESULTS / "forecast_test_2019H2.csv")
    fig, ax = plt.subplots(figsize=(6.5, 4))
    for m, d in t.groupby("model", sort=False):
        ax.plot(d["horizon"], d["MAE"], marker="o", ms=8, color=MODEL_COLORS[m], label=MODEL_NAMES[m])
    ax.set(xticks=cfg["horizons"], xlabel="hours ahead", ylabel="MAE (µg/m³)", ylim=(0, None),
           title="Forecast error by horizon (test: Jul–Dec 2019)")
    ax.legend()
    save(fig, "4_error_by_horizon")

    m = pd.read_csv(RESULTS / "mae_by_month.csv")
    fig, ax = plt.subplots(figsize=(8, 3.8))
    months = [c for c in m.columns if c.isdigit()]
    for _, r in m[(m["horizon"] == 6) & m["model"].isin(["persistence", "lightgbm", "gru", "river"])].iterrows():
        ax.plot([int(c) for c in months], r[months].astype(float), marker="o", ms=6,
                color=MODEL_COLORS[r["model"]], label=MODEL_NAMES[r["model"]])
    ax.set(xticks=range(1, 13), xlabel="month of 2019", ylabel="MAE (µg/m³)",
           title="Trained once (LightGBM, GRU) vs learning online (River), 6 h ahead")
    ax.legend()
    save(fig, "5_batch_vs_online")

    imp = pd.read_csv(RESULTS / "feature_importance.csv", index_col=0)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    for ax, h in zip(axes, ["h1", "h6"]):
        top = (imp[h] / imp[h].sum()).nlargest(12)[::-1]
        ax.barh(top.index, top, color=MODEL_COLORS["lightgbm"], height=0.7)
        ax.set(title=f"LightGBM: most useful inputs, {h[1:]} h ahead", xlabel="share of total gain")
    save(fig, "6_feature_importance")

    worst = pd.read_csv(RESULTS / "worst_days_h6.csv")["day"].iloc[0]
    lo, hi = pd.Timestamp(worst) - pd.Timedelta(days=3), pd.Timestamp(worst) + pd.Timedelta(days=2)
    con = sqlite3.connect(DB)
    p = pd.read_sql("SELECT target_time, model, yhat FROM predictions WHERE station = 101 AND horizon = 6 "
                    "AND target_time BETWEEN ? AND ?", con, params=(str(lo), str(hi)), parse_dates=["target_time"])
    o = hourly[(hourly["station"] == 101) & hourly["time"].between(lo, hi)]
    fig, ax = plt.subplots(figsize=(10, 3.8))
    ax.plot(o["time"], o["PM25"], color=MODEL_COLORS["measured"], label="Measured")
    for model in ["persistence", "lightgbm", "gru", "river"]:
        d = p[p["model"] == model]
        ax.plot(d["target_time"], d["yhat"], color=MODEL_COLORS[model], lw=1.5, label=f"{MODEL_NAMES[model]}, 6 h ahead")
    ax.set(ylabel="PM2.5 (µg/m³)", title=f"Worst fine-dust day of 2019 ({worst}), Jongno-gu")
    ax.legend(ncol=3, fontsize=9)
    save(fig, "7_worst_episode")

    f = pd.read_csv(RESULTS / "fault_detection_2019.csv")
    f = f[f["hours"] == "not caught by rule"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.6))
    labels, colors = ["Isolation Forest\n(neighbours)", "z-score\n(own history)"], [MODEL_COLORS["lightgbm"], MUTED]
    a1.bar(labels, f["PR_AUC"], color=colors, width=0.5)
    a1.set(title="Finding real faults (PR-AUC, higher is better)")
    a2.bar(labels, 100 * f["false alarms in pollution events"], color=colors, width=0.5)
    a2.set(title="False alarms on healthy sensors\nduring pollution events (%)")
    save(fig, "8_fault_detection")
