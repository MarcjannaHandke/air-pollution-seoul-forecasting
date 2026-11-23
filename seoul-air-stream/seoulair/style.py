"""Shared colours: every model keeps the same colour in every chart."""

MODEL_COLORS = {
    "measured": "#0b0b0b",
    "lightgbm": "#2a78d6",
    "gru": "#eb6834",
    "river": "#1baf7a",
    "persistence": "#eda100",
    "seasonal_naive": "#e87ba4",
}
MODEL_NAMES = {
    "measured": "Measured", "lightgbm": "LightGBM", "gru": "GRU (deep learning)", "river": "River (online)",
    "persistence": "Persistence", "seasonal_naive": "Seasonal naive",
}
BAND_COLORS = {"Good": "#86b6ef", "Normal": "#3987e5", "Bad": "#1c5cab", "Very bad": "#0d366b"}  # one blue ramp
ALERT = "#ec835a"
CRITICAL = "#d03b3b"
MUTED = "#898781"
GRID = "#e1e0d9"
SURFACE = "#fcfcfb"


def matplotlib_style():
    import matplotlib as mpl

    mpl.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "axes.edgecolor": "#c3c2b7",
        "axes.grid": True, "axes.grid.axis": "y", "axes.axisbelow": True, "grid.color": GRID, "axes.spines.top": False, "axes.spines.right": False,
        "xtick.color": MUTED, "ytick.color": MUTED, "axes.labelcolor": "#52514e", "lines.linewidth": 2,
        "legend.frameon": False, "savefig.bbox": "tight", "figure.dpi": 120, "axes.titleweight": "bold",
    })
