"""Style constants shared across plotly figure modules."""
from __future__ import annotations

# Colours — matched to the matplotlib palette in plots/.
MQOR_BLUE      = "#4f80c8"
MQOR_BAND_FILL = "rgba(221, 230, 245, 0.55)"   # very light blue
MQOR_BAND_EDGE = "#4f80c8"
DISC_FILL      = "rgba(236, 236, 236, 0.85)"
DISC_EDGE      = "black"
PASS_GREEN     = "#188a3c"
FAIL_RED       = "#c62828"
DOT_RED        = "#e74c3c"

# Per-station-type colours.
TYPE_COLOURS = {
    "background": "#1f77b4",
    "traffic":    "#d62728",
    "industrial": "#ff7f0e",
}

# Layout defaults applied to every figure for visual consistency.
LAYOUT_DEFAULTS = dict(
    template="plotly_white",
    font=dict(family="Arial, Helvetica, sans-serif", size=12),
    margin=dict(l=60, r=240, t=70, b=60),
    showlegend=False,
)
