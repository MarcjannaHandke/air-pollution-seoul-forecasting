"""'Butter and walnut': the only place where colours for app.py are defined.

UI colours are warm and neutral and never red, green or blue. The data colours are reserved for
air-quality information: map fills, legend swatches, the edge of cards and their light tinted
background (TINT), and the Bad zone in the district chart. "nodata" is the grey for districts without a
value. Add any new colour here, never as a hex code in app.py.
"""

UI = {
    "bg": "#F7F2E6",           # page background (pale butter)
    "surface": "#FDFAF3",      # cards, panels, segmented control background
    "map_bg": "#F0EADC",       # map and chart background area
    "border": "#E9E1CF",       # hairlines, dividers, card borders
    "text": "#4F4336",         # main text and headings (dark warm brown)
    "text_muted": "#8D7F6E",   # captions, dates, secondary text
    "accent": "#7E6A58",       # selected option, primary buttons, links (walnut)
    "accent_text": "#FBF6EC",  # text on top of the accent colour
}

# PM2.5 bands (µg/m³), air-quality data only.
DATA = {
    "good": "#7BA7D9",     # Good, 0-15 (blue)
    "normal": "#6FBF8E",   # Normal, 16-35 (green)
    "bad": "#E3965F",      # Bad, 36-75 (orange-red)
    "very_bad": "#B5533C", # Very bad, 76 and above (deep terracotta)
    "nodata": "#C9C0AF",   # No measurement for that hour (light warm grey, not a band)
}


def rgba(hex_color, alpha):
    """A palette colour with transparency, e.g. rgba(DATA["bad"], 0.12) for a faint fill."""
    h = hex_color.lstrip("#")
    r, g, b = (int(h[i:i + 2], 16) for i in (0, 2, 4))
    return f"rgba({r}, {g}, {b}, {alpha})"


# Light backgrounds for cards, made from the colour of their left edge (no new colours).
TINT = {
    "bad": rgba(DATA["bad"], 0.18),            # light peach
    "very bad": rgba(DATA["very_bad"], 0.18),  # light terracotta
    "normal": rgba(DATA["normal"], 0.18),      # light mint
    "good": rgba(DATA["good"], 0.18),          # light sky
    "muted": rgba(UI["text_muted"], 0.18),     # light brown-beige
}
