"""
Scatter Dynamic-Evaluation (Tech Spec §9.6; DTL Manual §SDE PLOT).

Per-station scatter of model Δ vs. observed Δ for three temporal contrasts:

  - Winter − Summer
  - WeekDays − WeekEnd
  - Day − Night (only when the short-term aggregation is hourly)

Each panel shows one dot per station, a dashed 1:1 line through the
origin, and the Pearson R across stations annotated in the corner.
The right-hand legend column holds the cross-station R values, run
metadata, and the station-type legend — matching the side-panel
layout of target.py / scatter.py / radar.py.

The old 2×2 layout left a whole panel empty for the summary text,
which combined with ``set_aspect("equal")`` produced extensive white
space. The new layout uses a 1×3 (or 1×2) row of equal-aspect panels,
so every part of the canvas carries content.
"""
from __future__ import annotations

from typing import List

import matplotlib.pyplot as plt
import numpy as np


# Plotly is imported lazily at module level so that the matplotlib function
# above remains usable in environments where plotly is not installed. The
# `plot_<name>_plotly` function below raises a clear error in that case.
try:
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
except ImportError:  # pragma: no cover
    go = None
    make_subplots = None

from fmm_assess.indicators import PerStationResult


_TYPE_COLOURS = {
    "background": "#1f77b4",
    "traffic":    "#d62728",
    "industrial": "#ff7f0e",
}


def _scatter_panel(ax, label: str, obs_vals, mod_vals, types) -> float:
    """Draw one Δ_obs vs Δ_mod panel; return Pearson R (NaN if undefined)."""
    obs = np.asarray(obs_vals, dtype=float)
    mod = np.asarray(mod_vals, dtype=float)
    finite = ~(np.isnan(obs) | np.isnan(mod))
    if finite.sum() < 1:
        ax.text(0.5, 0.5, f"no data\n({label})", transform=ax.transAxes,
                ha="center", va="center", fontsize=9, color="#888888")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(label, fontsize=10)
        return float("nan")
    obs_f = obs[finite]
    mod_f = mod[finite]
    types_f = [t for t, ok in zip(types, finite) if ok]

    # Symmetric square plot region with a small pad.
    lo = float(min(obs_f.min(), mod_f.min()))
    hi = float(max(obs_f.max(), mod_f.max()))
    pad = 0.10 * max(abs(lo), abs(hi), 1.0)
    lo -= pad
    hi += pad

    # Background style consistent with target/scatter/radar.
    ax.set_facecolor("white")
    ax.grid(True, color="#e6e6e6", linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)

    # Origin cross + 1:1 line.
    ax.axhline(0, color="black", linewidth=0.6, zorder=1)
    ax.axvline(0, color="black", linewidth=0.6, zorder=1)
    ax.plot([lo, hi], [lo, hi], color="grey", linewidth=0.8,
            linestyle="--", zorder=2)

    # Per-station dots, colour-coded by station type.
    for o, m, t in zip(obs_f, mod_f, types_f):
        colour = _TYPE_COLOURS.get(t, "#4f80c8")
        ax.plot(o, m, marker="o", linestyle="", markersize=6,
                markeredgecolor="black", markerfacecolor=colour,
                markeredgewidth=0.6, alpha=0.9, zorder=3)

    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_aspect("equal", adjustable="box")
    ax.set_title(label, fontsize=10)
    ax.tick_params(axis="both", labelsize=8)
    for spine in ax.spines.values():
        spine.set_visible(False)

    if finite.sum() >= 2 and obs_f.std() > 0 and mod_f.std() > 0:
        R = float(np.corrcoef(mod_f, obs_f)[0, 1])
        ax.text(0.03, 0.97, f"R = {R:.3f}", transform=ax.transAxes,
                fontsize=8, va="top", family="monospace",
                bbox=dict(facecolor="white", alpha=0.85, edgecolor="none",
                          boxstyle="round,pad=0.2"))
        return R
    return float("nan")


def plot_scatter_dyneval(
    per_station: List[PerStationResult],
    pollutant: str,
    year: int,
    is_short_hourly: bool,
):
    """Render the dynamic-evaluation scatter panels."""
    types = [s.station_type for s in per_station]

    # Choose the panel set based on aggregation. When the short-term aggregation
    # is daily, Day–Night isn't meaningful — drop the third panel entirely
    # rather than render an empty axis.
    panels: list[tuple[str, list[float], list[float]]] = [
        ("Winter − Summer",
         [s.dWS_obs for s in per_station],
         [s.dWS_mod for s in per_station]),
        ("WeekDays − WeekEnd",
         [s.dWkWe_obs for s in per_station],
         [s.dWkWe_mod for s in per_station]),
    ]
    if is_short_hourly:
        panels.append((
            "Day − Night",
            [s.dDN_obs for s in per_station],
            [s.dDN_mod for s in per_station],
        ))

    n_panels = len(panels)
    # Width sized to keep each square panel readable; height matches the
    # side panel comfortably. Reserve the right ~25 % for the legend column.
    fig_w = 4.4 * n_panels + 3.2
    fig_h = 5.0
    fig = plt.figure(figsize=(fig_w, fig_h))

    # Use GridSpec so the right-hand legend column has a fixed width
    # independent of the number of scatter panels.
    panel_frac = (fig_w - 3.2) / fig_w
    gs = fig.add_gridspec(
        1, n_panels + 1,
        width_ratios=[panel_frac / n_panels] * n_panels + [3.2 / fig_w],
        left=0.06, right=0.99, top=0.88, bottom=0.13,
        wspace=0.30,
    )

    R_values: dict[str, float] = {}
    for i, (label, obs_vals, mod_vals) in enumerate(panels):
        ax = fig.add_subplot(gs[0, i])
        R = _scatter_panel(ax, label, obs_vals, mod_vals, types)
        R_values[label] = R
        ax.set_xlabel("Δ obs", fontsize=10)
        if i == 0:
            ax.set_ylabel("Δ model", fontsize=10)

    # Right-hand legend column.
    side = fig.add_subplot(gs[0, -1])
    side.axis("off")
    _draw_side_panel(side, R_values, pollutant, year, per_station,
                     is_short_hourly)

    fig.suptitle(f"Scatter Dynamic Evaluation — {pollutant} {year}",
                 fontsize=12, y=0.97)
    return fig


def _draw_side_panel(ax, R_values, pollutant, year, per_station,
                     is_short_hourly):
    """Render R values, metadata, and the station-type legend in the side col."""
    # All text in axes coordinates so it stays anchored to the side panel.
    head_kw = dict(transform=ax.transAxes, fontsize=10, va="top", ha="left",
                   fontweight="bold")
    text_kw = dict(transform=ax.transAxes, fontsize=9, va="top", ha="left")
    mono_kw = dict(transform=ax.transAxes, fontsize=9, va="top", ha="left",
                   family="monospace")

    y = 0.98
    line = 0.045

    ax.text(0.0, y, "Pearson R", **head_kw);  y -= line
    ax.text(0.0, y, "across stations:", **head_kw); y -= line * 1.1
    # Compact R block — always renders in a fixed order (W-S, Wk-We, D-N).
    for label in ("Winter − Summer", "WeekDays − WeekEnd", "Day − Night"):
        if label in R_values:
            val = R_values[label]
            txt = f"{val:.3f}" if np.isfinite(val) else "  NaN"
            ax.text(0.0, y, f"  {label[:12]:<13}{txt}", **mono_kw)
            y -= line
    if not is_short_hourly:
        ax.text(0.0, y, "  Day–Night     n/a", **mono_kw); y -= line
    y -= line * 0.4

    ax.text(0.0, y, "Run", **head_kw); y -= line * 1.1
    ax.text(0.0, y, f"Pollutant = {pollutant}", **text_kw); y -= line
    ax.text(0.0, y, f"Year = {year}",            **text_kw); y -= line
    ax.text(0.0, y, f"N stations = {len(per_station)}", **text_kw); y -= line * 1.4

    # Station-type legend (only types actually present).
    classes = []
    for cls in _TYPE_COLOURS.keys():
        if any(s.station_type == cls for s in per_station):
            classes.append(cls)
    if classes:
        ax.text(0.0, y, "Station types", **head_kw); y -= line * 1.1
        for cls in classes:
            colour = _TYPE_COLOURS[cls]
            # Draw a small dot inline with the label.
            ax.plot([0.04], [y - line * 0.32], marker="o", linestyle="",
                    markersize=8, markeredgecolor="black",
                    markerfacecolor=colour, markeredgewidth=0.6,
                    transform=ax.transAxes, clip_on=False)
            ax.text(0.13, y, cls, **text_kw)
            y -= line

# ===========================================================================
# Plotly counterpart of the matplotlib functions above.
# ===========================================================================

# Style constants (formerly fmm_assess.plots.plotly._style).
_PL_MQOR_BLUE      = "#4f80c8"
_PL_MQOR_BAND_FILL = "rgba(221, 230, 245, 0.55)"
_PL_MQOR_BAND_EDGE = "#4f80c8"
_PL_DISC_FILL      = "rgba(236, 236, 236, 0.85)"
_PL_DISC_EDGE      = "black"
_PL_PASS_GREEN     = "#188a3c"
_PL_FAIL_RED       = "#c62828"
_PL_DOT_RED        = "#e74c3c"
_PL_TYPE_COLOURS   = {
    "background": "#1f77b4",
    "traffic":    "#d62728",
    "industrial": "#ff7f0e",
}
_PL_LAYOUT_DEFAULTS = dict(
    template="plotly_white",
    font=dict(family="Arial, Helvetica, sans-serif", size=12),
    margin=dict(l=60, r=240, t=70, b=60),
    showlegend=False,
)


def _pl_panel_data(per_station, attr_obs, attr_mod):
    obs = np.array([getattr(s, attr_obs) for s in per_station], dtype=float)
    mod = np.array([getattr(s, attr_mod) for s in per_station], dtype=float)
    types = [s.station_type for s in per_station]
    codes = [s.station for s in per_station]
    finite = ~(np.isnan(obs) | np.isnan(mod))
    return obs[finite], mod[finite], np.array(types)[finite], np.array(codes)[finite]


def _pl_pearson(o, m):
    if o.size >= 2 and np.std(o) > 0 and np.std(m) > 0:
        return float(np.corrcoef(m, o)[0, 1])
    return float("nan")


def plot_scatter_dyneval_plotly(
    per_station: List[PerStationResult],
    pollutant: str,
    year: int,
    is_short_hourly: bool,
):
    """Up to three panels (W-S, Wk-We, D-N) with one dot per station."""
    if go is None:
        raise RuntimeError("plotly is not installed")
    panels = [
        ("Winter − Summer",     "dWS_obs",   "dWS_mod"),
        ("WeekDays − WeekEnd",  "dWkWe_obs", "dWkWe_mod"),
    ]
    if is_short_hourly:
        panels.append(("Day − Night", "dDN_obs", "dDN_mod"))
    n = len(panels)

    fig = make_subplots(rows=1, cols=n,
                        subplot_titles=[p[0] for p in panels],
                        horizontal_spacing=0.10)

    R_by_label: dict[str, float] = {}

    for col, (label, attr_o, attr_m) in enumerate(panels, start=1):
        o, m, types, codes = _pl_panel_data(per_station, attr_o, attr_m)
        if o.size == 0:
            # Compute paper-fraction position for the panel centre.
            panel_centre = 0.06 + (col - 0.5) * (0.78 / n)
            fig.add_annotation(text=f"no data ({label})",
                               xref="paper", yref="paper",
                               x=panel_centre, y=0.5,
                               showarrow=False, xanchor="center",
                               font=dict(color="#888888", size=10))
            continue
        lo = min(float(o.min()), float(m.min()))
        hi = max(float(o.max()), float(m.max()))
        pad = 0.10 * max(abs(lo), abs(hi), 1.0)
        lo -= pad; hi += pad

        # 1:1 line.
        fig.add_trace(go.Scatter(
            x=[lo, hi], y=[lo, hi], mode="lines",
            line=dict(color="grey", width=0.8, dash="dash"),
            hoverinfo="skip", showlegend=False,
        ), row=1, col=col)
        # Origin cross.
        fig.add_shape(type="line", x0=lo, x1=hi, y0=0, y1=0,
                      line=dict(color="black", width=0.6),
                      row=1, col=col)
        fig.add_shape(type="line", x0=0, x1=0, y0=lo, y1=hi,
                      line=dict(color="black", width=0.6),
                      row=1, col=col)
        # Per-type dots.
        for t, colour in _PL_TYPE_COLOURS.items():
            mask = types == t
            if not mask.any():
                continue
            fig.add_trace(go.Scatter(
                x=o[mask], y=m[mask], mode="markers",
                marker=dict(color=colour, size=8,
                            line=dict(color="black", width=0.6)),
                name=t, showlegend=(col == 1),
                legendgroup=t,
                customdata=codes[mask],
                hovertemplate=(
                    f"<b>%{{customdata}}</b><br>"
                    f"{label}<br>"
                    "Δ obs: %{x:.3f}<br>Δ model: %{y:.3f}<extra></extra>"
                ),
            ), row=1, col=col)

        R = _pl_pearson(o, m)
        R_by_label[label] = R
        if np.isfinite(R):
            # Compute approximate paper-fraction position for the panel's
            # top-left corner. Plotly's subplot domain references vary by
            # version; use paper coordinates and the known column layout.
            #
            # We have n columns occupying the area left=0, right=~0.78 of the
            # paper width (the rest is reserved for the side panel).
            panel_left = 0.06 + (col - 1) * (0.78 / n)
            fig.add_annotation(
                text=f"<b>R = {R:.3f}</b>",
                xref="paper", yref="paper",
                x=panel_left + 0.01, y=0.93,
                showarrow=False,
                xanchor="left", yanchor="top",
                font=dict(family="monospace", size=10),
                bgcolor="white", bordercolor="rgba(0,0,0,0)",
            )
        fig.update_xaxes(range=[lo, hi], title="Δ obs",
                         row=1, col=col, scaleanchor=f"y{col}", scaleratio=1,
                         showgrid=True, gridcolor="#eee")
        fig.update_yaxes(range=[lo, hi], title="Δ model" if col == 1 else "",
                         row=1, col=col, showgrid=True, gridcolor="#eee")

    fig.update_layout(
        title=f"Scatter Dynamic Evaluation — {pollutant} {year}",
        width=380 * n + 260, height=560,
        margin=dict(l=80, r=260, t=80, b=70),
        template="plotly_white",
        legend=dict(x=1.02, y=0.10, xanchor="left", yanchor="bottom"),
        font=dict(family="Arial, Helvetica, sans-serif", size=11),
    )

    # Side-panel: per-contrast R values + run metadata.
    # Header split across two list elements (rather than one with <br>) so the
    # vertical-stacker advances the y-offset by `dy` for the second line.
    lines = ["<b>Pearson R</b>", "<b>across stations:</b>"]
    for label in ("Winter − Summer", "WeekDays − WeekEnd", "Day − Night"):
        if label in R_by_label:
            v = R_by_label[label]
            txt = f"{v:.3f}" if np.isfinite(v) else "  NaN"
            short = label[:13]
            lines.append(f"<span style='font-family:monospace'>"
                         f"{short:<14}{txt}</span>")
    if not is_short_hourly:
        lines.append("<span style='font-family:monospace'>"
                     "Day–Night     n/a</span>")
    lines += ["", "<b>Run</b>", f"Pollutant = {pollutant}",
              f"Year = {year}", f"N stations = {len(per_station)}"]

    y_top, dy = 0.96, 0.045
    for i, txt in enumerate(lines):
        if not txt:
            continue
        fig.add_annotation(
            x=1.02, y=y_top - i * dy,
            xref="paper", yref="paper",
            xanchor="left", yanchor="top",
            text=txt, showarrow=False, align="left",
            font=dict(size=11),
        )

    return fig
