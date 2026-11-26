"""Streamlit dashboard for the simulated live forecast.

This app reads the SQLite stream produced by 3_stream.py and refreshes every
two seconds. It uses the active run's database by default or a custom database
through the --db option.
"""

import argparse
import sqlite3

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from seoulair.data import ACTIVE_RUN_FILE, DATA, DB, load_config, load_run_paths
from seoulair.style import ALERT, BAND_COLORS, MODEL_COLORS, MODEL_NAMES, MUTED

ap = argparse.ArgumentParser()
ap.add_argument("--db", help="override the SQLite database path")
args = ap.parse_args()
if args.db:
    db = args.db
elif ACTIVE_RUN_FILE.is_file():
    _, _, results_dir = load_run_paths()
    db = str(results_dir / "stream.sqlite")
else:
    db = str(DB)
H = load_config()["horizons"]
st.set_page_config(page_title="Seoul PM2.5 forecast", layout="wide")
stations = pd.read_parquet(DATA / "stations.parquet")
names = dict(zip(stations["station"], stations["name"]))
LAYOUT = dict(plot_bgcolor="#fcfcfb", paper_bgcolor="#fcfcfb", margin=dict(l=10, r=10, t=40, b=10),
              legend=dict(orientation="h", y=1.02, yanchor="bottom"), height=440)


def query(sql, *params):
    with sqlite3.connect(f"file:{db}?mode=ro", uri=True) as con:
        return pd.read_sql(sql, con, params=params)


def band(v):
    return "Good" if v <= 15 else "Normal" if v <= 35 else "Bad" if v <= 75 else "Very bad"


def numeric_pm25(frame):
    """Convert SQLite readings to numeric and preserve missing readings as NaN."""
    return pd.to_numeric(frame["pm25"], errors="coerce")


st.title("Seoul fine dust (PM2.5): pollution forecast by district")
c1, c2, c3 = st.columns([3, 2, 2])
ahead = c1.select_slider("Look ahead", options=[0, *H], value=24 if 24 in H else H[-1],
                         format_func=lambda h: "now" if h == 0 else f"+{h} h")
station = c2.selectbox("District for the chart", stations["station"], format_func=lambda s: names[s])
models = c3.multiselect("Models in the chart", ["lightgbm", "persistence"], ["lightgbm", "persistence"],
                        format_func=MODEL_NAMES.get)


@st.fragment(run_every=2)
def live():
    last = query("SELECT value FROM meta WHERE key = 'last_time'")
    if last.empty:
        st.info("Waiting for the stream: run `python 3_stream.py --speed 2` in another terminal.")
        return
    now = last["value"].iloc[0]
    current = query("SELECT station, pm25 FROM readings WHERE time = ?", now)
    current["pm25"] = numeric_pm25(current)
    fc = query("SELECT station, horizon, yhat FROM predictions WHERE time = ? AND model = 'lightgbm'", now)
    al = query("SELECT station, horizon, prob, alert FROM alerts WHERE time = ?", now)
    if fc.empty or al.empty or "prob" not in al:
        st.warning("This database comes from an older version of the stream. Run 3_stream.py again.")
        return
    grid = fc.merge(al, on=["station", "horizon"])

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Stream time", pd.Timestamp(now).strftime("%a %d %b %Y, %H:00"))
    city_mean = current["pm25"].mean()
    k2.metric("City mean PM2.5 now",
              "no reading" if pd.isna(city_mean) else f"{city_mean:.0f} µg/m³ ({band(city_mean)})")
    k3.metric(f"Districts with an alert (next {max(H)} h)", f"{grid.loc[grid['alert'] == 1, 'station'].nunique()} / 25")
    top = grid.loc[grid["prob"].idxmax()]
    k4.metric("Highest chance of Bad air", f"{names[top['station']]}: {100 * top['prob']:.0f} % in {int(top['horizon'])} h")

    left, right = st.columns([2, 3])
    with right:  # map: measured now, or forecast + alert probability for the chosen horizon
        if ahead == 0:
            m = stations.merge(current, on="station").rename(columns={"pm25": "value"})
            m["prob"], title = float("nan"), "PM2.5 by district now (measured)"
        else:
            m = stations.merge(grid[grid["horizon"] == ahead], on="station").rename(columns={"yhat": "value"})
            title = f"Forecast for +{ahead} h (colour) and districts with an alert (orange ring)"
        m["band"] = m["value"].map(lambda v: band(v) if pd.notna(v) else "Good")
        fig = go.Figure()
        if ahead:
            hot = m[m["alert"] == 1]
            fig.add_trace(go.Scattermap(lat=hot["lat"], lon=hot["lon"], mode="markers", name="Alert",
                                        marker=dict(size=34, color=ALERT, opacity=0.55), hoverinfo="skip"))
        for b, color in BAND_COLORS.items():
            d = m[m["band"] == b]
            text = [f"{n}: {v:.0f} µg/m³" + ("" if pd.isna(p) else f", {100 * p:.0f} % chance of Bad air")
                    for n, v, p in zip(d["name"], d["value"], d["prob"])]
            fig.add_trace(go.Scattermap(lat=d["lat"], lon=d["lon"], mode="markers", name=b,
                                        marker=dict(size=20, color=color), hoverinfo="text", text=text))
        fig.update_layout(title=title, map=dict(style="carto-positron", zoom=9.6, center=dict(lat=37.55, lon=126.99)),
                          **LAYOUT)
        st.plotly_chart(fig, width="stretch")

    with left:  # measured vs forecast for one district
        h = ahead or H[0]
        since = str(pd.Timestamp(now) - pd.Timedelta(days=4))
        obs = query("SELECT time, pm25 FROM readings WHERE station = ? AND time >= ?", station, since)
        obs["pm25"] = pd.to_numeric(obs["pm25"], errors="coerce")
        past = query("SELECT target_time, model, yhat FROM predictions WHERE station = ? AND horizon = ? "
                     "AND target_time >= ?", station, h, since)
        fig = go.Figure()
        fig.add_hline(y=35, line=dict(color=ALERT, dash="dot", width=1), annotation_text="Bad above 35",
                      annotation_font_color=MUTED)
        fig.add_trace(go.Scatter(x=obs["time"], y=obs["pm25"], name="Measured", line=dict(color="#0b0b0b", width=2)))
        for mod in models:
            d = past[past["model"] == mod]
            fig.add_trace(go.Scatter(x=d["target_time"], y=d["yhat"], name=f"{MODEL_NAMES[mod]} ({h} h ahead)",
                                     line=dict(color=MODEL_COLORS[mod], width=2)))
        fig.add_vline(x=now, line=dict(color=MUTED, width=1))
        fig.update_layout(title=f"{names[station]}: measured vs forecast (µg/m³)", hovermode="x unified", **LAYOUT)
        st.plotly_chart(fig, width="stretch")

    st.subheader("Pollution forecast: PM2.5 (µg/m³) and chance of Bad air per district")
    grid["cell"] = [f"{v:.0f}  ·  {100 * p:.0f} %" + (" ⚠️" if a else "")
                    for v, p, a in zip(grid["yhat"], grid["prob"], grid["alert"])]
    table = grid.pivot(index="station", columns="horizon", values="cell")
    table.columns = [f"+{c} h" for c in table.columns]
    table.insert(0, "now", current.set_index("station")["pm25"].round(0))
    table.index = table.index.map(names)
    order = grid.groupby("station")["prob"].max().sort_values(ascending=False).index.map(names)
    st.dataframe(table.loc[order], width="stretch", height=420)
    st.caption("Each cell: forecast PM2.5 · probability of 'Bad' air (above 35 µg/m³). ⚠️ = alert "
               "(probability above the cut-off tuned on the validation period).")


live()
