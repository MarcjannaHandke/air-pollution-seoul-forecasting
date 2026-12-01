"""Seoul Fine Dust Forecast: a page for residents, built on the project's 2019 forecasts.

Run with:  .\\.venv\\Scripts\\python.exe -m streamlit run app.py

Users pick one of three training runs (MODELS) at the top. The page reads that run's
runs/<run>/results/stream.sqlite (written by 3_stream.py). If that file is missing,
the page makes up demo forecasts in the same format, so the layout can be tried out.
Note: the page itself does not say when it shows demo data, so check that stream.sqlite exists before presenting.
The accuracy section always uses the real result files of the chosen run.

Everything on the page comes from one value per district: the measured PM2.5 for "Now", the forecast value
for +1 h ... +48 h. "Bad" in the cards means above 35 µg/m³ (Bad or Very bad). The project's separate alert
model (alerts table) is not used here, so map, cards and charts always agree.
"""

import json
import sqlite3

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from palette import DATA as COLORS, TINT, UI, rgba
from seoulair.data import DATA, ROOT, RUNS, load_config

# The training runs users can switch between (label shown on the page -> run ID in runs/).
# "Perfect weather" is the oracle run: it uses the weather that actually happened at the target hour,
# which is not known in advance, so it is a best case for comparison only.
MODELS = {
    "No weather": "20261130_190255_240884",
    "Past weather": "20261130_184125_623780",
    "Perfect weather": "20261130_193033_615409",
}
DEFAULT_MODEL = "Past weather"   # the realistic forecast
MODEL_TEXT = {
    "No weather": "LightGBM using air-quality readings only",
    "Past weather": "LightGBM with past weather",
    "Perfect weather": "LightGBM with the weather that actually happened (best case, not a real forecast)",
}


def db_path(run):
    return RUNS / run / "results" / "stream.sqlite"


def is_demo(run):
    return not db_path(run).exists()


GEOJSON = ROOT / "assets" / "seoul_districts.geojson"
HORIZONS = load_config()["horizons"]
BAD = load_config()["alert_level"]
YEAR_START, YEAR_END = pd.Timestamp("2019-01-01 00:00"), pd.Timestamp("2019-12-31 23:00")

# All colours come from palette.py ("Butter and walnut").
# PM2.5 bands (µg/m³), Korean standard: Good 0-15, Normal 16-35, Bad 36-75, Very bad 76 and above.
# BAD (35, the project's alert level) is the line between "safe" and "bad" in the cards.
VERY_BAD = 75
BANDS = [("Good", 15, COLORS["good"]), ("Normal", BAD, COLORS["normal"]), ("Bad", VERY_BAD, COLORS["bad"]),
         ("Very bad", np.inf, COLORS["very_bad"])]
BAND_COLOR = {name: color for name, _, color in BANDS} | {"No data": COLORS["nodata"]}
ADVICE = {
    "Good": "Air is clean. Enjoy outdoor activities.",
    "Normal": "Fine for most people. Very sensitive people may want to limit long, hard exercise outdoors.",
    "Bad": "Wear a KF80/KF94 mask outside, keep windows closed and avoid hard outdoor exercise. "
           "Children, older people and people with asthma or heart conditions should stay indoors where "
           "possible and use an air purifier. The higher the value, the shorter your time outside should be.",
    "Very bad": "Avoid going outside. If you must, wear a KF94 mask and keep it short. Keep windows closed and "
                "run an air purifier. Children, older people and people with asthma or heart conditions "
                "should stay indoors.",
}


def band(value):
    """Band of a value, rounded to a whole number first so that the shown number and its band agree."""
    if pd.isna(value):
        return "No data"
    return next(name for name, upper, _ in BANDS if round(value) <= upper)


st.set_page_config(page_title="Seoul Fine Dust Forecast", page_icon="🌫️", layout="wide")


# ---------- data ----------

@st.cache_data
def load_stations():
    return pd.read_parquet(DATA / "stations.parquet")[["station", "name", "lat", "lon"]]


@st.cache_data
def load_geojson():
    return json.loads(GEOJSON.read_text(encoding="utf-8"))


@st.cache_data
def district_centres():
    """Centre (lon, lat) of each district's outline, so the warning icon sits in the middle of it."""
    centres = {}
    for f in load_geojson()["features"]:
        ring = np.array(f["geometry"]["coordinates"][0])
        x, y = ring[:, 0], ring[:, 1]
        cross = x[:-1] * y[1:] - x[1:] * y[:-1]          # shoelace formula: area-weighted centre
        area = cross.sum() / 2
        centres[f["properties"]["name_eng"]] = (((x[:-1] + x[1:]) * cross).sum() / (6 * area),
                                                ((y[:-1] + y[1:]) * cross).sum() / (6 * area))
    return centres


# Warning icon: a dark brown triangle with a light exclamation mark, drawn in palette colours.
WARNING_SVG = (f"<svg class='icon' viewBox='0 0 24 24' aria-label='Warning'>"
               f"<path d='M12 2.5 L23 21.5 H1 Z' fill='{UI['text']}' stroke='{UI['text']}' stroke-width='1.5' "
               f"stroke-linejoin='round'/>"
               f"<rect x='10.9' y='8.5' width='2.2' height='7' rx='1.1' fill='{UI['accent_text']}'/>"
               f"<circle cx='12' cy='18.2' r='1.25' fill='{UI['accent_text']}'/></svg>")


@st.cache_data
def demo_readings():
    """Made-up hourly PM2.5 for 2019: winter/spring peaks, daily cycle, dust episodes, west-east offsets."""
    rng = np.random.default_rng(7)
    stations = load_stations()
    hours = pd.date_range(YEAR_START, YEAR_END, freq="h")
    t = np.arange(len(hours))
    season = 24 + 12 * np.cos(2 * np.pi * (hours.day_of_year - 60) / 365)
    daily = 3 * np.sin(2 * np.pi * (hours.hour - 8) / 24)
    city = np.zeros(len(hours))
    for i in range(1, len(hours)):  # slowly wandering city-wide level
        city[i] = 0.97 * city[i - 1] + rng.normal(0, 2.2)
    for start in rng.choice(len(hours) - 72, 14, replace=False):  # a few multi-day dust episodes
        city[start:start + 60] += 35 * np.sin(np.linspace(0, np.pi, 60))
    rows = []
    for _, s in stations.iterrows():
        west = (127.0 - s["lon"]) * 25  # western districts a little higher
        local = np.convolve(rng.normal(0, 3, len(hours)), np.ones(6) / 6, mode="same")
        rows.append(pd.DataFrame({"time": hours, "station": s["station"],
                                  "pm25": np.clip(season + daily + city + west + local, 2, None)}))
    return pd.concat(rows, ignore_index=True)


def demo_forecast(run, now):
    """Demo forecasts: the made-up truth plus an error that grows with the horizon."""
    r = demo_readings().set_index(["time", "station"])["pm25"]
    rng = np.random.default_rng(int(now.timestamp()) // 3600)
    out = []
    for h in HORIZONS:
        target = min(now + pd.Timedelta(hours=h), YEAR_END)
        truth = r.xs(target, level="time")
        yhat = 0.8 * truth + 0.2 * 25 + rng.normal(0, 1 + 0.25 * h, len(truth))
        out.append(pd.DataFrame({"station": truth.index, "horizon": h, "yhat": yhat.clip(1).to_numpy()}))
    return pd.concat(out, ignore_index=True)


def query(run, sql, *params):
    with sqlite3.connect(f"file:{db_path(run)}?mode=ro", uri=True) as con:
        return pd.read_sql(sql, con, params=params)


@st.cache_data
def get_now(run, now):
    """Measured PM2.5 per district at `now`, and every forecast `run` made at `now`."""
    if is_demo(run):
        r = demo_readings()
        return r[r["time"] == now][["station", "pm25"]], demo_forecast(run, now)
    key = now.strftime("%Y-%m-%d %H:%M")
    readings = query(run, "SELECT station, pm25 FROM readings WHERE time = ?", key)
    readings["pm25"] = pd.to_numeric(readings["pm25"], errors="coerce")
    fc = query(run, "SELECT station, horizon, yhat FROM predictions WHERE time = ? AND model = 'lightgbm'", key)
    return readings, fc


@st.cache_data
def get_history(run, station, now, hours=48):
    """Measured PM2.5 of one district over the last `hours` hours."""
    since = now - pd.Timedelta(hours=hours)
    if is_demo(run):
        r = demo_readings()
        return r[(r["station"] == station) & r["time"].between(since, now)][["time", "pm25"]]
    h = query(run, "SELECT time, pm25 FROM readings WHERE station = ? AND time BETWEEN ? AND ?",
              int(station), since.strftime("%Y-%m-%d %H:%M"), now.strftime("%Y-%m-%d %H:%M"))
    h["time"], h["pm25"] = pd.to_datetime(h["time"]), pd.to_numeric(h["pm25"], errors="coerce")
    return h


@st.cache_data
def accuracy_table(run):
    """Plain-language accuracy per horizon from the run's real test results (2019)."""
    results = RUNS / run / "results"
    fc = pd.read_csv(results / "forecast_test_2019.csv")
    al = pd.read_csv(results / "alerts_test_2019.csv")
    lgb = fc[fc["model"] == "lightgbm"].set_index("horizon")
    # The page warns when the forecast value is above 35, so show that method's results (not the alert model's).
    bad_fc = al[al["method"].str.startswith("forecast >")].set_index("horizon")
    return pd.DataFrame({
        "Forecast for": [f"+{h} h" for h in lgb.index],
        "Typical error (µg/m³)": lgb["MAE"].round(1).map(lambda v: f"± {v}").to_numpy(),
        "Better than 'same as now'": (100 * lgb["skill_vs_persistence"]).round(0).astype(int).map("{}%".format).to_numpy(),
        "Bad hours the forecast caught": (100 * bad_fc["recall"]).round(0).astype(int).map("{}%".format).to_numpy(),
        "Bad forecasts that were right": (100 * bad_fc["precision"]).round(0).astype(int).map("{}%".format).to_numpy(),
    })


stations = load_stations()
names = dict(zip(stations["station"], stations["name"]))

# ---------- header ----------

# Page style. Every colour is a palette token. The theme is set here (not in .streamlit/config.toml)
# so that only this page is affected, and it looks the same whether the computer uses light or dark mode.
c = UI
st.markdown(f"""<style>
.stApp, [data-testid="stHeader"] {{ background-color: {c['bg']}; }}
.stApp, .stApp p, .stApp span, .stApp li, .stApp label, .stApp h1, .stApp h2, .stApp h3, .stApp h4,
.stApp summary, .stApp td, .stApp th {{ color: {c['text']}; }}
.stApp [data-testid="stCaptionContainer"], .stApp [data-testid="stCaptionContainer"] * {{ color: {c['text_muted']}; }}
.stApp hr {{ border-color: {c['border']}; }}
.stApp a {{ color: {c['accent']}; }}

/* District dropdown and its list */
[data-testid="stSelectbox"] [role="group"] {{ background-color: {c['surface']} !important;
    border: 1px solid {c['border']} !important; }}
[data-testid="stSelectbox"] input, [data-testid="stSelectbox"] button, [data-testid="stSelectbox"] svg {{
    color: {c['text']} !important; fill: {c['text_muted']}; background-color: transparent !important; }}
[role="listbox"], [role="listbox"] [role="option"] {{ background-color: {c['surface']} !important;
    color: {c['text']} !important; }}
[role="listbox"] {{ border: 1px solid {c['border']} !important; }}
[role="listbox"] [role="option"][data-hovered], [role="listbox"] [role="option"][data-focused],
[role="listbox"] [role="option"][aria-selected="true"], [role="listbox"] [role="option"][data-selected] {{
    background-color: {c['accent']} !important; color: {c['accent_text']} !important; }}
[role="listbox"] [role="option"][data-hovered] *, [role="listbox"] [role="option"][data-focused] *,
[role="listbox"] [role="option"][aria-selected="true"] *, [role="listbox"] [role="option"][data-selected] * {{
    color: {c['accent_text']} !important; }}

/* Accuracy section */
.stApp [data-testid="stExpander"] details {{ background-color: {c['surface']}; border: 1px solid {c['border']}; }}
.stApp table {{ background-color: {c['surface']}; }}
.stApp td, .stApp th {{ border-color: {c['border']} !important; }}

/* Time selector: full width, surface container with a border line, darkest brown for the chosen option.
   Each option has a second, smaller line with its day and time (added below, once "now" is known). */
.horizon-label {{ font-size: 1.35rem; font-weight: 700; margin: 0.4rem 0 0.2rem; color: {c['text']}; }}
/* Forecast time selector: surface container, darkest brown for the chosen option */
[data-testid="stButtonGroup"] {{ background-color: {c['surface']}; border: 1px solid {c['border']};
    border-radius: 10px; padding: 4px; width: 100%; }}
[data-testid="stButtonGroup"] button {{ flex: 1 1 0;
    background-color: {c['surface']} !important; border-color: {c['surface']} !important; }}
[data-testid="stButtonGroup"] button, [data-testid="stButtonGroup"] button * {{ color: {c['text_muted']} !important; }}
[data-testid="stButtonGroup"] button[aria-checked="true"] {{
    background-color: {c['text']} !important; border-color: {c['text']} !important; border-radius: 8px; }}
[data-testid="stButtonGroup"] button[aria-checked="true"] * {{
    color: {c['accent_text']} !important; font-weight: 700; }}
/* Forecast time selector only: big buttons */
.st-key-horizon [data-testid="stButtonGroup"] button {{ font-size: 1.1rem; padding: 0.45rem 0.5rem; min-height: 3.6rem; }}
.st-key-horizon [data-testid="stButtonGroup"] button p {{ font-size: 1.1rem !important; line-height: 1.25; }}

/* Alert cards and the district value card: light tint with a data-coloured left edge */
.card {{ background-color: {c['surface']}; border: 1px solid {c['border']}; border-left: 4px solid;
    border-radius: 10px; padding: 16px 18px; margin-bottom: 1rem; overflow: hidden; }}
.alert-box {{ height: 150px; position: relative; }}
.alert-box .icon {{ position: absolute; top: 14px; right: 14px; width: 30px; height: 30px; }}
.alert-box.has-icon .title {{ padding-right: 36px; }}
.card .title {{ font-size: 1.35rem; font-weight: 700; line-height: 1.3; color: {c['text']}; }}
.card .big {{ font-size: 1.75rem; font-weight: 700; color: {c['text']}; }}
.card .sub {{ font-size: 0.85rem; color: {c['text_muted']}; margin-top: 4px; }}
.card .list {{ font-size: 0.85rem; line-height: 1.4; color: {c['text_muted']}; margin-top: 6px;
    white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }}
.card .more {{ font-size: 0.85rem; line-height: 1.4; color: {c['text_muted']}; }}
.swatch {{ display: inline-block; width: 14px; height: 14px; border-radius: 3px; margin-right: 6px; }}

/* Map title line (shows the time and the chosen model) */
.map-title {{ font-size: 0.95rem; font-weight: 600; color: {c['text_muted']}; margin: 0.2rem 0 0.4rem; }}

/* Sticky header row: title | Model dropdown | "Now: ...". It sits over Streamlit's own top bar but stops
   11rem from the right, so Streamlit's "Deploy" button and menu (top right) stay free and clickable. */
[data-testid="stHeader"] {{ height: 4rem; border-bottom: 1px solid {c['border']}; }}
.st-key-topbar {{ position: fixed; top: 0; left: 0; right: 11rem; height: 4rem; z-index: 1000000;
    width: auto !important; max-width: none !important;   /* left/right set the width, not Streamlit's 100% */
    padding: 0 1.5rem 0 2rem; justify-content: center; gap: 0; }}
.st-key-topbar [data-testid="stElementContainer"] {{ margin: 0; }}
.st-key-topbar p {{ margin: 0; }}
/* The row is exactly as tall as the bar, and every part sits in its vertical middle. */
.st-key-topbar [data-testid="stHorizontalBlock"] {{ height: 4rem; align-items: center !important; gap: 1rem;
    flex-wrap: wrap; }}
.st-key-topbar [data-testid="stColumn"] {{ flex: 0 0 auto !important; width: auto !important; min-width: 0;
    display: flex; flex-direction: column; justify-content: center; align-self: center !important;
    padding: 0 !important; margin: 0 !important; }}
.st-key-topbar [data-testid="stColumn"]:first-child {{ flex: 1 1 auto !important; }}
.st-key-topbar [data-testid="stColumn"] [data-testid="stVerticalBlock"] {{ gap: 0 !important;
    justify-content: center; }}
.st-key-topbar [data-testid="stElementContainer"], .st-key-topbar [data-testid="stMarkdown"],
.st-key-topbar [data-testid="stMarkdownContainer"], .st-key-model [data-testid="stSelectbox"] {{
    margin-top: 0 !important; margin-bottom: 0 !important; }}
.topbar-name {{ font-size: 1.6rem; font-weight: 800; color: {c['text']}; white-space: nowrap; }}
.topbar-time {{ font-size: 1.05rem; font-weight: 600; color: {c['text_muted']}; white-space: nowrap;
    line-height: 1; display: inline-block; }}
.block-container {{ padding-top: 4.5rem; }}

/* Compact Model dropdown (only this one; the district dropdown keeps its normal size).
   One box: small muted "Model" label (with the help icon), then the chosen model, then the chevron. */
.st-key-model {{ width: 17rem !important; }}
.st-key-model [data-testid="stSelectbox"] {{ display: flex; flex-direction: row; align-items: center; gap: 6px;
    background-color: {c['surface']}; border: 1px solid {c['border']}; border-radius: 7px; padding: 4px 8px; }}
.st-key-model [data-testid="stWidgetLabel"] {{ margin: 0 !important; min-height: 0 !important; flex: 0 0 auto; }}
.st-key-model [data-testid="stWidgetLabel"] p, .st-key-model [data-testid="stWidgetLabel"] label {{
    font-size: 12px !important; color: {c['text_muted']} !important; margin: 0; }}
.st-key-model [data-testid="stSelectbox"] > div:last-child {{ flex: 1 1 auto; min-width: 0; }}
.st-key-model [data-testid="stSelectbox"] [role="group"] {{ border: none !important; min-height: 0 !important;
    height: auto !important; padding: 0 !important; background-color: transparent !important; }}
.st-key-model [data-testid="stSelectbox"] [role="group"] input,
.st-key-model [data-testid="stSelectbox"] [role="group"] span {{ font-size: 13px !important; font-weight: 500;
    color: {c['text']} !important; padding-top: 0 !important; padding-bottom: 0 !important; }}
.st-key-model [data-testid="stSelectbox"] svg {{ fill: {c['text_muted']}; color: {c['text_muted']} !important; }}

/* Narrow screens: the header is no longer pinned and its parts wrap under the title instead of squeezing it. */
@media (max-width: 640px) {{
    .st-key-topbar {{ position: static; height: auto; padding: 0.5rem 0; }}
    .st-key-topbar [data-testid="stHorizontalBlock"] {{ height: auto; }}
    .st-key-topbar [data-testid="stColumn"] {{ flex: 1 1 100% !important; }}
    .block-container {{ padding-top: 4.5rem; }}
}}
</style>""", unsafe_allow_html=True)

# Shared look for both Plotly figures.
PLOT_STYLE = dict(paper_bgcolor=UI["map_bg"], plot_bgcolor=UI["map_bg"], font=dict(color=UI["text"]),
                  hoverlabel=dict(bgcolor=UI["surface"], bordercolor=UI["border"], font_color=UI["text"]),
                  modebar=dict(bgcolor=UI["map_bg"], color=UI["text_muted"], activecolor=UI["accent"]))


def seoul_now_in_2019():
    """Today's date and hour in Seoul (UTC+9, no daylight saving), moved to 2019. 29 Feb becomes 28 Feb."""
    t = (pd.Timestamp.now(tz="UTC") + pd.Timedelta(hours=9)).tz_localize(None).floor("h")
    day = min(t.day, 28) if t.month == 2 else t.day
    return pd.Timestamp(year=2019, month=t.month, day=day, hour=t.hour)


now = seoul_now_in_2019()
# Header row (pinned to the top by the .st-key-topbar CSS): title | Model dropdown | "Now: ...".
MODEL_HELP = ("No weather: air-quality data only.  \n"
              "Past weather: plus observed weather.  \n"
              "Perfect weather: plus actual future weather (best case, not a real forecast).")
with st.container(key="topbar"):
    title_col, model_col, now_col = st.columns(3, vertical_alignment="center")
    title_col.markdown("<span class='topbar-name'>Seoul Fine Dust Forecast</span>", unsafe_allow_html=True)
    model = model_col.selectbox("Model", list(MODELS), index=list(MODELS).index(DEFAULT_MODEL), key="model",
                                help=MODEL_HELP)
    now_col.markdown(f"<span class='topbar-time'>Now: {now:%a %d %b %Y, %H:00} (Seoul time)</span>",
                     unsafe_allow_html=True)
run = MODELS[model]

st.caption("PM2.5 forecasts for Seoul's 25 districts. This page replays 2019: it shows today's date and the "
           "current Seoul hour, but in 2019, and what the forecast said at that moment. It is not live data. "
           "Refresh the page to update the hour.")
if model == "Perfect weather":
    st.caption("Perfect weather model: uses the weather that actually happened, which isn't known in advance. "
               "Best case, for comparison only.")

readings, forecasts = get_now(run, now)
if readings.empty or forecasts.empty:
    st.error(f"No data for {now:%d %b %Y, %H:00}.")
    st.stop()

st.markdown("<div class='horizon-label'>Forecast for</div>", unsafe_allow_html=True)
# Second line under each option: the day and time it points to, e.g. "+ 6 h" -> "Sat 20:00".
OPTIONS = [0, *HORIZONS]
st.markdown("<style>" + "".join(
    f".st-key-horizon [data-testid='stButtonGroup'] button:nth-of-type({i}) p::after {{ content: "
    f"'{now + pd.Timedelta(hours=h):%a %H:00}'; display: block; font-size: 0.8rem; font-weight: 400; "
    f"opacity: 0.85; margin-top: 2px; }}"
    for i, h in enumerate(OPTIONS, start=1)) + "</style>", unsafe_allow_html=True)
ahead = st.segmented_control("Forecast for", options=OPTIONS, default=0, label_visibility="collapsed", key="horizon",
                             format_func=lambda h: "Now" if h == 0 else f"+ {h} h", width="stretch")
if ahead is None:  # clicking the selected button again un-selects it
    ahead = 0

# Values for the chosen horizon: measured now, or the forecast value.
if ahead == 0:
    view = readings.rename(columns={"pm25": "value"})
else:
    view = forecasts[forecasts["horizon"] == ahead].rename(columns={"yhat": "value"})
view = stations.merge(view, on="station", how="left")
view["band"] = view["value"].map(band)
target = now + pd.Timedelta(hours=ahead)
when = "now" if ahead == 0 else f"in {ahead} h ({target:%a %d %b, %H:00})"
lead = "Now" if ahead == 0 else f"In {ahead} h"     # start of each alert-box title
target_txt = f"{target:%a %d %b %Y, %H:00} · {model}"   # date line on the cards, with the chosen model

# ---------- alert boxes ----------

# Bad = band Bad or Very bad (above 35). Safe = Good or Normal. Districts without a value
# (missing measurement) are neither, and are only mentioned as "no data".
is_bad = view["band"].isin(["Bad", "Very bad"])
bad = view[is_bad].sort_values("value", ascending=False)
safe = view[view["band"].isin(["Good", "Normal"])]
missing = int((view["band"] == "No data").sum())


LINE_CHARS = 55  # about what fits on one line of an alert card on a normal laptop screen


def alert_box(column, edge, tint, title, sub, extra="", names=None, icon=False):
    """One alert card: light `tint` background, left edge in `edge`. All three have the same height.

    `names`: districts to list. Line one gets as many as fit in about LINE_CHARS characters, line two
    says "and N more". Hovering over the list shows all of them. Hyphens become non-breaking hyphens
    so a name like "Seongdong-gu" never splits. `icon` puts the warning triangle in the top-right corner.
    """
    body = f"<div class='list'>{extra}</div>" if extra else ""
    if names:
        shown = []
        for name in names:
            if shown and len(", ".join([*shown, name])) > LINE_CHARS:
                break
            shown.append(name)
        rest = len(names) - len(shown)
        nb = lambda text: text.replace("-", chr(0x2011))
        body = (f"<div title='{', '.join(names)}'><div class='list'>{nb(', '.join(shown))}</div>"
                + (f"<div class='more'>and {rest} more</div>" if rest else "") + "</div>")
    column.markdown(f"<div class='card alert-box{' has-icon' if icon else ''}' "
                    f"style='border-left-color:{edge};background-color:{tint}'>{WARNING_SVG if icon else ''}"
                    f"<div class='title'>{title}</div><div class='sub'>{sub}</div>{body}</div>",
                    unsafe_allow_html=True)


a1, a2, a3 = st.columns(3)
if len(bad):
    alert_box(a1, COLORS["bad"], TINT["bad"], f"{lead}: bad air in {len(bad)} district{'s' * (len(bad) != 1)}",
              target_txt, names=list(bad["name"]))
else:
    alert_box(a1, COLORS["normal"], TINT["normal"], f"{lead}: no bad air in any district", target_txt)
safe_sub = target_txt + (f" · no data for {missing} district{'s' * (missing != 1)}" if missing else "")
alert_box(a2, COLORS["normal"], TINT["normal"], f"{lead}: safe air quality in {len(safe)} district{'s' * (len(safe) != 1)}",
          safe_sub, names=list(safe.sort_values("value")["name"]))
worst = view.loc[view["value"].idxmax()]
detail = "measured" if ahead == 0 else "forecast"
alert_box(a3, UI["text_muted"], TINT["muted"], f"{lead}: worst district is {worst['name']}", target_txt,
          f"{worst['value']:.0f} µg/m³ ({worst['band']}) · {detail}", icon=True)

# ---------- map ----------

left, right = st.columns([3, 1])
with left:
    map_when = f"now ({target:%a %d %b, %H:00})" if ahead == 0 else f"in {ahead} h ({target:%a %d %b, %H:00})"
    st.markdown(f"<div class='map-title'>PM2.5 by district {map_when} · {model} model</div>",
                unsafe_allow_html=True)
    view["hover"] = ["No data" if pd.isna(v) else f"{v:.0f} µg/m³ · {b}" for v, b in zip(view["value"], view["band"])]
    fig = px.choropleth_map(
        view, geojson=load_geojson(), locations="name", featureidkey="properties.name_eng", color="band",
        color_discrete_map=BAND_COLOR, category_orders={"band": [b for b, _, _ in BANDS] + ["No data"]},
        hover_name="name", hover_data={"hover": True, "name": False, "band": False},
        labels={"hover": "PM2.5", "band": "Air quality"},
        map_style="carto-positron", center={"lat": 37.565, "lon": 126.986}, zoom=9.8, opacity=0.85)
    fig.update_layout(margin=dict(l=0, r=0, t=0, b=0), height=560, showlegend=False, **PLOT_STYLE)
    fig.update_traces(marker_line_color=UI["surface"], marker_line_width=1)

    # Warning icon in the middle of the most polluted district: a dark triangle with a light "!",
    # all drawn as map shapes (map text can be hidden behind the basemap's own place names).
    lon, lat = district_centres()[worst["name"]]
    w, h = 0.022, 0.021                                    # about 1.9 km wide, 2.3 km tall at Seoul's latitude

    def shape(name, points):
        """A map polygon from points given relative to the icon: x in widths, y in heights."""
        ring = [[lon + x * w, lat + y * h] for x, y in points]
        return {"type": "Feature", "id": name, "properties": {}, "geometry": {"type": "Polygon", "coordinates": [ring + ring[:1]]}}

    icon = {"type": "FeatureCollection", "features": [
        shape("triangle", [(0, 0.62), (0.5, -0.38), (-0.5, -0.38)]),
        shape("bar", [(-0.045, 0.30), (0.045, 0.30), (0.03, -0.08), (-0.03, -0.08)]),
        shape("dot", [(-0.045, -0.15), (0.045, -0.15), (0.045, -0.26), (-0.045, -0.26)])]}
    tip = f"Worst district: {worst['name']}, {worst['value']:.0f} µg/m³<extra></extra>"
    fig.add_trace(go.Choroplethmap(geojson=icon, locations=["triangle", "bar", "dot"], z=[0, 1, 1], zmin=0, zmax=1,
                                   colorscale=[[0, UI["text"]], [1, UI["accent_text"]]], showscale=False,
                                   marker_opacity=1, marker_line_width=0, hovertemplate=tip))
    st.plotly_chart(fig, width="stretch", theme=None)
with right:
    st.markdown("**Air-quality bands (PM2.5, µg/m³)**")
    for name, upper, color in BANDS:
        lower = 0 if name == "Good" else next(u for n, u, _ in BANDS[::-1] if u < upper) + 1
        rng_txt = f"{lower:.0f}–{upper:.0f}" if np.isfinite(upper) else f"{lower:.0f} and above"
        st.markdown(f"<span class='swatch' style='background:{color}'></span>**{name}** {rng_txt}",
                    unsafe_allow_html=True)
    st.markdown(f"<span class='swatch' style='background:{COLORS['nodata']}'></span>**No data**",
                unsafe_allow_html=True)
    st.caption("Colour = measured value (Now) or forecast value. Korean PM2.5 standard. "
               "Hover over a district to see its value.")

# ---------- district detail ----------

st.divider()
st.subheader("Your district")
d1, d2 = st.columns([2, 1])
default = int(bad["station"].iloc[0]) if len(bad) else int(stations["station"].iloc[0])
station = d1.selectbox("District", stations["station"], index=int(stations.index[stations["station"] == default][0]),
                       format_func=names.get, label_visibility="collapsed")

with d1:
    hist = get_history(run, station, now)
    fut = forecasts[forecasts["station"] == station].sort_values("horizon")
    now_value = readings.loc[readings["station"] == station, "pm25"]
    fut_x = [now, *(now + pd.to_timedelta(fut["horizon"], unit="h"))]
    fut_y = [now_value.iloc[0] if len(now_value) else np.nan, *fut["yhat"]]
    fig = go.Figure()
    fig.add_hrect(y0=BAD, y1=max(80, np.nanmax([*fut_y, *hist["pm25"].fillna(0)]) + 5),
                  fillcolor=rgba(COLORS["bad"], 0.12), line_width=0)
    fig.add_hline(y=BAD, line=dict(color=COLORS["bad"], dash="dot"), annotation_text=f"Bad above {BAD}",
                  annotation_font_color=UI["text_muted"])
    fig.add_hline(y=VERY_BAD, line=dict(color=COLORS["very_bad"], dash="dot"),
                  annotation_text=f"Very bad above {VERY_BAD}", annotation_font_color=UI["text_muted"])
    fig.add_trace(go.Scatter(x=hist["time"], y=hist["pm25"], name="Measured (last 48 h)",
                             line=dict(color=UI["text"], width=2)))
    fig.add_trace(go.Scatter(x=fut_x, y=fut_y, name="Forecast", mode="lines+markers",
                             line=dict(color=UI["accent"], width=2, dash="dash"),
                             hovertemplate="%{x|%a %d %b %H:00}: %{y:.0f} µg/m³<extra></extra>"))
    fig.add_vline(x=now, line=dict(color=UI["text_muted"], width=1))
    fig.update_layout(title=dict(text=f"{names[station]}: measured and forecast PM2.5 (µg/m³)", x=0, y=0.97),
                      height=400, margin=dict(l=50, r=20, t=80, b=40), hovermode="x unified",
                      legend=dict(orientation="h", x=0, y=1.0, yanchor="bottom"),
                      **PLOT_STYLE)
    fig.update_xaxes(gridcolor=UI["border"], zerolinecolor=UI["border"])
    fig.update_yaxes(gridcolor=UI["border"], zerolinecolor=UI["border"])
    st.plotly_chart(fig, width="stretch", theme=None)

with d2:
    row = view[view["station"] == station].iloc[0]
    b = row["band"]
    st.markdown(f"**{names[station]}, {when}**")
    tint = TINT.get(b.lower(), UI["surface"])
    st.markdown(f"<div class='card' style='border-left-color:{BAND_COLOR.get(b, UI['border'])};"
                f"background-color:{tint}'>"
                + ("<div class='big'>No data</div>" if pd.isna(row["value"]) else
                   f"<div class='big'>{row['value']:.0f} µg/m³</div><div class='title'>{b}</div>")
                + "</div>", unsafe_allow_html=True)
    st.markdown("#### What to do")
    st.write(ADVICE.get(b, "No reading for this hour."))

# ---------- accuracy ----------

with st.expander("How accurate is this forecast?"):
    st.write("Tested on all of 2019, a year the model never saw during training. "
             "'Same as now' means simply assuming the air stays as it is.")
    st.table(accuracy_table(run).set_index("Forecast for"))
    st.caption("Up to about 6 hours ahead the forecast is reliable. Further ahead it tends to underestimate peaks "
               "and misses most Bad hours, so treat +24 h and +48 h as a rough guide. "
               f"Model: {MODEL_TEXT[model]} (run {run}).")
