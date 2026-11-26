"""Step 5: create the charts used in the report and presentation.

Only figures that carry a message (the pattern figures 2-4 are made by 6_patterns.py):
  fig1_timeline        dust comes in seasons and episodes
  fig5_alerts          honest alert probabilities, but they beat "Bad now" only up to 6 h
  fig6_worst_episode   the model misses extreme spikes
"""

import sqlite3

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from seoulair.data import DATA, load_config, load_run_paths
from seoulair.style import ALERT, BAND_COLORS, MODEL_COLORS, MODEL_NAMES, MUTED, matplotlib_style

cfg = load_config()
_, _, results_dir = load_run_paths()
H = cfg["horizons"]
LONG = max(H)
matplotlib_style()
OUT = results_dir / "figures"
OUT.mkdir(parents=True, exist_ok=True)
hourly = pd.read_parquet(DATA / "hourly.parquet", columns=["time", "station", "PM25"])
TEST_YEAR = pd.Timestamp(cfg["split"]["test_start"]).year


def save(fig, name):
    fig.savefig(OUT / f"{name}.png")
    plt.close(fig)
    print("  ", name)


# Explore the overall level and seasonal patterns in the data.
daily = hourly.groupby(hourly["time"].dt.floor("D"))["PM25"].mean()
fig, ax = plt.subplots(figsize=(10, 3.5))
ax.plot(daily.index, daily, color=BAND_COLORS["Normal"], lw=0.8, label="daily mean")
ax.plot(daily.index, daily.rolling(30, center=True).mean(), color=MODEL_COLORS["measured"], label="30-day mean")
ax.axhline(cfg["alert_level"], color=ALERT, ls=":", lw=1)
ax.annotate("'Bad' above 35 µg/m³", (1.0, cfg["alert_level"]), xycoords=("axes fraction", "data"),
            xytext=(4, 0), textcoords="offset points", va="center", color="#52514e", fontsize=9)
ax.set(ylabel="PM2.5 (µg/m³), city mean",
       title=f"Seoul PM2.5 {hourly['time'].dt.year.min()}–{hourly['time'].dt.year.max()}: a fine-dust season every winter and spring")
ax.legend(loc="upper right")
save(fig, "fig1_timeline")

# Plot the forecast and alert results produced by the stream and evaluation steps.
if (results_dir / "worst_days.csv").exists():
    worst = pd.read_csv(results_dir / "worst_days.csv")["day"].iloc[0]
    lo, hi = pd.Timestamp(worst) - pd.Timedelta(days=3), pd.Timestamp(worst) + pd.Timedelta(days=2)
    con = sqlite3.connect(results_dir / "stream.sqlite")
    p = pd.read_sql("SELECT target_time, model, yhat FROM predictions WHERE station = 101 AND horizon = 24 "
                    "AND target_time BETWEEN ? AND ?", con, params=(str(lo), str(hi)), parse_dates=["target_time"])
    o = hourly[(hourly["station"] == 101) & hourly["time"].between(lo, hi)]
    fig, ax = plt.subplots(figsize=(10, 3.8))
    ax.plot(o["time"], o["PM25"], color=MODEL_COLORS["measured"], label="Measured")
    for model in ["persistence", "lightgbm"]:
        d = p[p["model"] == model]
        ax.plot(d["target_time"], d["yhat"], color=MODEL_COLORS[model], lw=1.5, label=f"{MODEL_NAMES[model]}, 24 h ahead")
    ax.axhline(cfg["alert_level"], color=ALERT, ls=":", lw=1)
    ax.set(ylabel="PM2.5 (µg/m³)", title=f"Worst fine-dust day of {pd.Timestamp(worst).year} ({worst}), Jongno-gu: forecasts made 24 h earlier")
    ax.legend(ncol=3, fontsize=9)
    save(fig, "fig6_worst_episode")

    a = pd.read_csv(results_dir / f"alerts_test_{TEST_YEAR}.csv")
    c = pd.read_csv(results_dir / "alert_calibration.csv")
    methods = {"PM2.5 now > 35": MODEL_COLORS["persistence"], "forecast > 35": BAND_COLORS["Good"],
               "alert model: probability > tuned cut-off": MODEL_COLORS["lightgbm"]}
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4))
    for meth, color in methods.items():
        d = a[a["method"] == meth]
        a1.plot(d["horizon"], d["F1"], marker="o", ms=7, color=color, label=meth)
    a1.set(xticks=H, xlabel="hours ahead", ylabel="F1 score (higher is better)", ylim=(0, 1),
           title="Warning of 'Bad' air: three ways to decide")
    a1.legend(fontsize=8)
    a2.plot([0, 1], [0, 1], color=MUTED, ls=":", lw=1, label="perfectly calibrated")
    for h, color in zip([1, 24, LONG], [BAND_COLORS["Good"], BAND_COLORS["Normal"], BAND_COLORS["Very bad"]]):
        d = c[c["horizon"] == h]
        a2.plot(d["mean_probability"], d["observed_share_bad"], marker="o", ms=6, color=color, label=f"{h} h ahead")
    a2.set(xlabel="predicted probability of Bad air", ylabel="observed share of Bad hours", xlim=(0, 1), ylim=(0, 1),
           title="Are the alert probabilities honest? (calibration)")
    a2.legend(fontsize=8)
    save(fig, "fig5_alerts")
