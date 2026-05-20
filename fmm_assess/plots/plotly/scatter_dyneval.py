"""Scatter Dynamic-Evaluation — plotly version of plots/scatter_dyneval.py."""
from __future__ import annotations

from typing import List

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from fmm_assess.indicators import PerStationResult
from ._style import TYPE_COLOURS


def _panel_data(per_station, attr_obs, attr_mod):
    obs = np.array([getattr(s, attr_obs) for s in per_station], dtype=float)
    mod = np.array([getattr(s, attr_mod) for s in per_station], dtype=float)
    types = [s.station_type for s in per_station]
    codes = [s.station for s in per_station]
    finite = ~(np.isnan(obs) | np.isnan(mod))
    return obs[finite], mod[finite], np.array(types)[finite], np.array(codes)[finite]


def _pearson(o, m):
    if o.size >= 2 and np.std(o) > 0 and np.std(m) > 0:
        return float(np.corrcoef(m, o)[0, 1])
    return float("nan")


def plot_scatter_dyneval(
    per_station: List[PerStationResult],
    pollutant: str,
    year: int,
    is_short_hourly: bool,
):
    """Up to three panels (W-S, Wk-We, D-N) with one dot per station."""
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
        o, m, types, codes = _panel_data(per_station, attr_o, attr_m)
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
        for t, colour in TYPE_COLOURS.items():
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

        R = _pearson(o, m)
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
    lines = ["<b>Pearson R<br>across stations:</b>"]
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
