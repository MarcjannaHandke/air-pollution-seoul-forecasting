"""Live dashboard. Reads the SQLite file that 3_stream.py writes, refreshing every 2 seconds.

    streamlit run dashboard.py                              # reads data/stream.sqlite
    streamlit run dashboard.py -- --db data/demo.sqlite     # reads a demo stream
"""

import argparse
import sqlite3

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from seoulair.data import DATA, DB
from seoulair.style import ALERT, BAND_COLORS, CRITICAL, MODEL_COLORS, MODEL_NAMES, MUTED

ap = argparse.ArgumentParser()
ap.add_argument("--db", default=str(DB))
db = ap.parse_args().db
st.set_page_config(page_title="Seoul PM2.5 live", layout="wide")
stations = pd.read_parquet(DATA / "stations.parquet")
names = dict(zip(stations["station"], stations["name"]))
LAYOUT = dict(plot_bgcolor="#fcfcfb", paper_bgcolor="#fcfcfb", margin=dict(l=10, r=10, t=40, b=10),
              legend=dict(orientation="h", y=1.02, yanchor="bottom"), height=420)


def query(sql, *params):
    with sqlite3.connect(f"file:{db}?mode=ro", uri=True) as con:
        return pd.read_sql(sql, con, params=params)


def band(v):
    return "Good" if v <= 15 else "Normal" if v <= 35 else "Bad" if v <= 75 else "Very bad"


st.title("Seoul fine dust (PM2.5): live forecasts and sensor health")
c1, c2, c3 = st.columns([2, 1, 3])
station = c1.selectbox("District", stations["station"], format_func=lambda s: names[s])
horizon = c2.selectbox("Forecast", [1, 3, 6], index=2, format_func=lambda h: f"{h} h ahead")
models = c3.multiselect("Models", ["lightgbm", "gru", "river", "persistence"], ["lightgbm", "gru", "river"],
                        format_func=MODEL_NAMES.get)


@st.fragment(run_every=2)
def live():
    last = query("SELECT value FROM meta WHERE key = 'last_time'")
    if last.empty:
        st.info("Waiting for the stream: run `python 3_stream.py --speed 2` in another terminal.")
        return
    now = last["value"].iloc[0]
    since = str(pd.Timestamp(now) - pd.Timedelta(days=4))
    current = query("SELECT station, pm25 FROM readings WHERE time = ?", now)
    alerts = query("SELECT station, horizon, target_time, yhat FROM alerts WHERE time = ?", now)
    flagged = query("SELECT station, iforest, rule_flag FROM anomalies WHERE time = ? AND flag = 1", now)

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Stream time", pd.Timestamp(now).strftime("%a %d %b %Y, %H:00"))
    k2.metric("City mean PM2.5", f"{current['pm25'].mean():.0f} µg/m³ ({band(current['pm25'].mean())})")
    k3.metric("Districts with an alert (next 6 h)", f"{alerts['station'].nunique()} / 25")
    k4.metric("Sensors flagged now", len(flagged))

    left, right = st.columns([3, 2])
    with left:  # measured vs forecast for one district
        obs = query("SELECT time, pm25 FROM readings WHERE station = ? AND time >= ?", station, since)
        fc = query("SELECT target_time, model, yhat FROM predictions WHERE station = ? AND horizon = ? "
                   "AND target_time >= ?", station, horizon, since)
        fig = go.Figure()
        fig.add_hline(y=35, line=dict(color=ALERT, dash="dot", width=1), annotation_text="Bad above 35",
                      annotation_font_color=MUTED)
        fig.add_trace(go.Scatter(x=obs["time"], y=obs["pm25"], name="Measured", line=dict(color="#0b0b0b", width=2)))
        for m in models:
            d = fc[fc["model"] == m]
            fig.add_trace(go.Scatter(x=d["target_time"], y=d["yhat"], name=MODEL_NAMES[m],
                                     line=dict(color=MODEL_COLORS[m], width=2)))
        fig.add_vline(x=now, line=dict(color=MUTED, width=1))
        fig.update_layout(title=f"{names[station]}: measured vs {horizon} h forecast (µg/m³)", hovermode="x unified",
                          **LAYOUT)
        st.plotly_chart(fig, width="stretch")

    with right:  # map of the 25 districts
        m = stations.merge(current, on="station")
        m["band"] = m["pm25"].map(lambda v: band(v) if pd.notna(v) else "Good")
        fig = go.Figure()
        for b, color in BAND_COLORS.items():
            d = m[m["band"] == b]
            fig.add_trace(go.Scattermap(lat=d["lat"], lon=d["lon"], mode="markers", name=b,
                                        marker=dict(size=18, color=color), hoverinfo="text",
                                        text=[f"{n}: {v:.0f} µg/m³" for n, v in zip(d["name"], d["pm25"])]))
        f = stations[stations["station"].isin(flagged["station"])]
        fig.add_trace(go.Scattermap(lat=f["lat"], lon=f["lon"], mode="markers", name="Sensor flagged",
                                    marker=dict(size=32, color=CRITICAL, opacity=0.4)))
        fig.update_layout(title="PM2.5 by district now", map=dict(style="carto-positron", zoom=9.6,
                          center=dict(lat=37.55, lon=126.99)), **LAYOUT)
        st.plotly_chart(fig, width="stretch")

    a, b = st.columns(2)
    with a:
        st.subheader("⚠️ Fine-dust alerts (LightGBM)")
        alerts["district"] = alerts["station"].map(names)
        st.dataframe(alerts[["district", "horizon", "target_time", "yhat"]].round(0), hide_index=True,
                     column_config={"horizon": "in (h)", "target_time": "for", "yhat": "forecast µg/m³"})
    with b:
        st.subheader("🔧 Sensors flagged in the last 24 h")
        recent = query("SELECT a.time, a.station, r.pm25_raw, a.rule_flag, r.fault_code FROM anomalies a "
                       "JOIN readings r USING (time, station) WHERE a.flag = 1 AND a.time >= ? ORDER BY a.time DESC",
                       str(pd.Timestamp(now) - pd.Timedelta(hours=24)))
        recent["district"] = recent["station"].map(names)
        recent["reason"] = recent["rule_flag"].map({1: "missing / negative value", 0: "disagrees with neighbours"})
        st.dataframe(recent[["time", "district", "pm25_raw", "reason", "fault_code"]], hide_index=True,
                     column_config={"pm25_raw": "reported PM2.5", "fault_code": "status code (truth)"})


live()
