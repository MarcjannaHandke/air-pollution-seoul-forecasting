"""Step 6: analyze data and model patterns, saving tables and selected figures."""

import lightgbm as lgb
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from seoulair.data import DATA, POLLUTANTS, load_config, load_run_paths
from seoulair.features import split
from seoulair.style import BAND_COLORS, matplotlib_style

cfg = load_config()
_, model_dir, results_dir = load_run_paths()
H = cfg["horizons"]
matplotlib_style()
OUT = results_dir / "figures"
OUT.mkdir(parents=True, exist_ok=True)
hourly = pd.read_parquet(DATA / "hourly.parquet", columns=["time", "station", *POLLUTANTS])
stations = pd.read_parquet(DATA / "stations.parquet").sort_values("station").set_index("station")
pm = hourly.pivot(index="time", columns="station", values="PM25")  # Hourly readings by district


def save(fig, name):
    fig.savefig(OUT / f"{name}.png")
    plt.close(fig)
    print("  ", name)


# A1: do districts move together, and does distance matter?
xy = stations[["lat", "lon"]].to_numpy() * [111.0, 88.0]  # km
dist = np.linalg.norm(xy[:, None] - xy[None, :], axis=-1)
corr = pm.corr().to_numpy()
iu = np.triu_indices(len(stations), 1)
pairs = pd.DataFrame({"distance_km": dist[iu], "correlation": corr[iu]})
pairs.to_csv(results_dir / "patterns_district_correlation.csv", index=False)

# A2: does pollution travel? For each district, does its change come before (+) or after (-)
# the change in the rest of the city?
d = pm.diff()
lead = pd.Series({s: d[s].shift(1).corr(d.drop(columns=s).mean(axis=1))
                  - d.drop(columns=s).mean(axis=1).shift(1).corr(d[s]) for s in pm.columns}, name="lead")
lead_tab = stations[["name", "lat", "lon"]].join(lead).sort_values("lon")
lead_tab.to_csv(results_dir / "patterns_west_to_east.csv")
fig, ax = plt.subplots(figsize=(8, 5.5))
lim = lead_tab["lead"].abs().max()
sc = ax.scatter(lead_tab["lon"], lead_tab["lat"], c=lead_tab["lead"], cmap="RdBu_r", vmin=-lim, vmax=lim, s=260,
                edgecolor="#fcfcfb", linewidth=1.5)
for _, r in lead_tab.iterrows():
    ax.annotate(r["name"].replace("-gu", ""), (r["lon"], r["lat"]), xytext=(0, -15), textcoords="offset points",
                ha="center", fontsize=7, color="#52514e")
ax.grid(False)
ax.set(xlabel="longitude (west → east)", ylabel="latitude",
       title="Pollution sweeps across Seoul from west to east")
fig.colorbar(sc, label="changes before (+) or after (−) the rest of the city")
save(fig, "fig4_west_to_east")

# A3: how the pollutants relate
city = hourly.groupby("time")[POLLUTANTS].mean()
same_hour = city.corr()
same_hour.to_csv(results_dir / "patterns_pollutant_correlation.csv")

# A4: weather and dust. Winter has more north-west wind and more dust, so we compare PM2.5
# with its monthly average to take the season out.
wx = pd.read_parquet(DATA / "weather.parquet").set_index("time").reindex(pm.index)
city_pm = pm.mean(axis=1)
vs_month = 100 * (city_pm / city_pm.groupby(city_pm.index.to_period("M")).transform("mean") - 1)
SECTORS = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"]
sector = pd.Series(np.array(SECTORS)[((wx["wind_dir"] + 22.5) // 45 % 8).astype(int)], index=pm.index)
by_dir = vs_month.groupby(sector).mean().reindex(SECTORS)
by_speed = vs_month.groupby(pd.qcut(wx["wind_speed"], 5), observed=True).mean()
by_mix = vs_month.groupby(pd.qcut(wx["mixing_height"], 5), observed=True).mean()
pd.concat({"wind_direction": by_dir, "wind_speed_kmh": by_speed.rename(index=str),
           "mixing_height_m": by_mix.rename(index=str)}).rename("pm25_vs_month_average_percent").to_csv(
    results_dir / "patterns_weather.csv")

# Does the west-to-east sweep depend on the wind? Compare west and east Seoul, once for west wind
# and once for east wind.
lon_mid = stations["lon"].median()
a = pm[stations.index[stations["lon"] < lon_mid]].mean(axis=1).diff()
b = pm[stations.index[stations["lon"] > lon_mid]].mean(axis=1).diff()
sweep = {}
for label, dirs in (("wind from the west", ("SW", "W", "NW")), ("wind from the east", ("NE", "E", "SE"))):
    m = sector.isin(dirs)
    sweep[label] = a.shift(1)[m].corr(b[m]) - b.shift(1)[m].corr(a[m])
pd.Series(sweep, name="west_first_minus_east_first").to_csv(results_dir / "patterns_sweep_by_wind.csv")

fig, axes = plt.subplots(1, 3, figsize=(13, 3.8), sharey=True)
panels = ((by_dir, SECTORS, "Wind direction (from)"),
          (by_speed, [f"{max(i.left, 0):.0f}–{i.right:.0f}" for i in by_speed.index], "Wind speed (km/h)"),
          (by_mix, [f"{max(i.left, 0):.0f}–{i.right:.0f}" for i in by_mix.index], "Mixing height (m)"))
for ax, (vals, labels, title) in zip(axes, panels):
    ax.bar(labels, vals, color=[BAND_COLORS["Very bad"] if v > 0 else BAND_COLORS["Good"] for v in vals], width=0.65)
    ax.axhline(0, color="#898781", lw=1)
    ax.set_title(title)
    ax.tick_params(axis="x", labelsize=8)
axes[0].set_ylabel("PM2.5 vs. the month's average (%)")
fig.suptitle("Weather and dust: calm, shallow air traps it; strong wind clears it (season removed)",
             fontweight="bold", y=1.04)
save(fig, "fig7_weather_and_dust")

# A5: how much does PM2.5 now say about PM2.5 later, and how much does the model add?
acf = pd.Series({h: np.nanmean([pm[s].autocorr(h) for s in pm.columns]) for h in H}, name="autocorrelation")
test_start = pd.Timestamp(cfg["split"]["test_start"])
skill = pd.read_csv(results_dir / f"forecast_test_{test_start.year}.csv").query("model == 'lightgbm'").set_index("horizon")
skill = 100 * skill["skill_vs_persistence"]
pd.DataFrame({"autocorrelation": acf, "lightgbm_better_than_persistence_percent": skill}).to_csv(
    results_dir / "patterns_predictability.csv")
fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 3.8))
labels = [f"{h} h" for h in H]
a1.bar(labels, acf, color=BAND_COLORS["Normal"], width=0.6)
a1.set(ylim=(0, 1), ylabel="correlation", title="How much PM2.5 now tells about PM2.5 later")
a2.bar(labels, skill.reindex(H), color=BAND_COLORS["Very bad"], width=0.6)
a2.set(ylabel="% lower error than 'no change'", title="How much better LightGBM is than 'no change'")
for ax, vals, fmt in ((a1, acf, "{:.2f}"), (a2, skill.reindex(H), "{:.0f} %")):
    for i, v in enumerate(vals):
        ax.annotate(fmt.format(v), (i, v), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=9)
    ax.set_xlabel("hours ahead")
fig.suptitle(f"The less PM2.5 remembers its past, the more the model helps (test: {test_start:%Y})",
             fontweight="bold", y=1.04)
save(fig, "fig2_forecast_vs_horizon")

# B1: what the model relies on, per input group and horizon
GROUPS = {
    "PM2.5 at the station now (lag 0-2)": lambda c: c in ("pm_lag_0", "pm_lag_1", "pm_lag_2"),
    "PM2.5 history (lags, rolling stats)": lambda c: c.startswith(("pm_lag", "pm_diff", "pm_mean", "pm_std", "pm_max")),
    "City-wide PM2.5": lambda c: c.startswith("city_"),
    "Nearby / west / east districts": lambda c: c.startswith(("nb_", "west_", "east_")),
    "Weather (wind, rain, mixing height, ...)": lambda c: c.startswith("wx_"),
    "Other pollutants": lambda c: c.split("_")[0] in ("PM10", "NO2", "O3", "CO", "SO2"),
    "Calendar (hour, weekday, month)": lambda c: c in ("hour", "weekday", "month"),
    "District identity": lambda c: c == "station",
}


def group_of(col):
    return next(g for g, test in GROUPS.items() if test(col))  # first match wins (lag 0-2 before history)


imp = pd.read_csv(results_dir / "feature_importance.csv", index_col=0)
grouped = (imp / imp.sum()).groupby(group_of).sum().mul(100).reindex(GROUPS).round(1)
grouped.to_csv(results_dir / "patterns_importance_by_group.csv")
fig, ax = plt.subplots(figsize=(10, 4.5))
colors = ["#0d366b", "#1c5cab", "#2a78d6", "#86b6ef", "#1baf7a", "#eda100", "#eb6834", "#c3c2b7"]
bottom = np.zeros(len(grouped.columns))
for (g, row), color in zip(grouped.iterrows(), colors):
    ax.bar([c[1:] + " h" for c in grouped.columns], row, bottom=bottom, color=color, label=g, width=0.6,
           edgecolor="#fcfcfb", linewidth=2)
    bottom += row.to_numpy()
ax.set(ylabel="share of the model's importance (%)", ylim=(0, 100), xlabel="hours ahead",
       title="Each horizon has its own driver: inertia → whole city → weather & season")
ax.legend(loc="center left", bbox_to_anchor=(1.0, 0.5), fontsize=8)
save(fig, "fig3_what_the_model_uses")

# B2: SHAP values show how the month pushes the 24 h forecast up or down.
# Forecasts are in log space, so a contribution c multiplies the forecast by exp(c).
_, _, test = split(pd.read_parquet(DATA / "features.parquet"), cfg)
sample = test.sample(20000, random_state=cfg["seed"])
b = lgb.Booster(model_file=str(model_dir / "lightgbm_h24.txt"))
contrib = pd.DataFrame(b.predict(sample[b.feature_name()], pred_contrib=True)[:, :-1], columns=b.feature_name())
month_effect = (100 * (np.exp(contrib["month"]) - 1)).groupby(sample["month"].to_numpy()).mean()
month_effect.rename("effect_on_24h_forecast_percent").to_csv(results_dir / "patterns_month_effect.csv")
