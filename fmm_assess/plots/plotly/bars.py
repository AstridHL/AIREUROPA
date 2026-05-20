"""Bar plot — plotly version of plots/bars.py.

Mirrors plots/bars.py exactly: same DTL class order
(UT, UI, UB, RT, RI, RB, ST, SI, SB), same labels, same grey-bars +
red-dot markers, same n=N annotations under each bar, and the same
⟨Obs⟩ / ⟨Mod⟩ aggregate-means block in the right-hand margin.
"""
from __future__ import annotations

from typing import List

import numpy as np
import plotly.graph_objects as go

from fmm_assess.indicators import PerStationResult


_AREA = {"urban": "U", "rural": "R", "suburban": "S"}
_TYPE = {"traffic": "T", "industrial": "I", "background": "B"}
# DTL ordering — must match plots/bars.py.
_CLASSES = ["UT", "UI", "UB", "RT", "RI", "RB", "ST", "SI", "SB"]


def _classify(s: PerStationResult) -> str:
    a = _AREA.get(s.area_type, "?")
    t = _TYPE.get(s.station_type, "?")
    return f"{a}{t}"


def plot_bars(
    per_station: List[PerStationResult],
    pollutant: str,
    year: int,
):
    """Vertical grey bars = obs means; red circles = model means.

    All 9 station classes are always present on the x-axis (DTL order);
    classes with no qualifying stations show as blank gaps. n=N counts
    sit underneath each populated bar.
    """
    obs_means: list[float] = []
    mod_means: list[float] = []
    n_stats:   list[int]   = []
    for cls in _CLASSES:
        members = [s for s in per_station if _classify(s) == cls
                   and np.isfinite(s.O_bar) and np.isfinite(s.M_bar)]
        if not members:
            obs_means.append(float("nan"))
            mod_means.append(float("nan"))
            n_stats.append(0)
        else:
            obs_means.append(float(np.mean([m.O_bar for m in members])))
            mod_means.append(float(np.mean([m.M_bar for m in members])))
            n_stats.append(len(members))

    # Y-axis extent matches the matplotlib version: 0 to 1.15 × max(obs, mod).
    finite_vals = [v for v in obs_means + mod_means if np.isfinite(v)]
    ymax = (max(finite_vals) if finite_vals else 1.0) * 1.15

    fig = go.Figure()

    # ---- Bars (obs means) -------------------------------------------------
    # `customdata` carries n_stations so the hover tooltip shows it.
    fig.add_trace(go.Bar(
        x=_CLASSES, y=obs_means,
        marker=dict(color="#bbbbbb",
                    line=dict(color="black", width=0.5)),
        width=0.7,
        name="Obs",
        customdata=n_stats,
        hovertemplate=(
            "<b>%{x}</b><br>"
            "obs mean: %{y:.2f} µg/m³<br>"
            "n stations: %{customdata}<extra></extra>"
        ),
    ))

    # ---- Model means: red circles with black edge ------------------------
    # Matches the matplotlib markersize=9, markeredgecolor='black',
    # markerfacecolor='#d62728'.
    fig.add_trace(go.Scatter(
        x=_CLASSES, y=mod_means, mode="markers",
        marker=dict(symbol="circle", color="#d62728", size=12,
                    line=dict(color="black", width=1.2)),
        name="Model",
        hovertemplate=(
            "<b>%{x}</b><br>"
            "model mean: %{y:.2f} µg/m³<extra></extra>"
        ),
    ))

    # ---- n=N annotations beneath each populated bar ----------------------
    # `yshift` is negative so it appears below the x-axis line, matching
    # the matplotlib version which draws at y = -ymax*0.04.
    for cls, n in zip(_CLASSES, n_stats):
        if n > 0:
            fig.add_annotation(
                x=cls, y=0, xref="x", yref="y",
                yshift=-22,
                text=f"n={n}",
                showarrow=False,
                font=dict(size=9),
                xanchor="center",
            )

    # ---- Aggregate ⟨Obs⟩ / ⟨Mod⟩ in the right margin ---------------------
    finite_obs = [v for v in obs_means if np.isfinite(v)]
    finite_mod = [v for v in mod_means if np.isfinite(v)]
    if finite_obs:
        fig.add_annotation(
            x=1.01, y=0.85, xref="paper", yref="paper",
            xanchor="left", yanchor="top",
            text=f"<span style='font-family:monospace'>"
                 f"⟨Obs⟩ = {np.mean(finite_obs):.2f}</span>",
            showarrow=False,
            font=dict(size=11, color="black"),
        )
    if finite_mod:
        fig.add_annotation(
            x=1.01, y=0.78, xref="paper", yref="paper",
            xanchor="left", yanchor="top",
            text=f"<span style='font-family:monospace'>"
                 f"⟨Mod⟩ = {np.mean(finite_mod):.2f}</span>",
            showarrow=False,
            font=dict(size=11, color="#b00020"),
        )

    # ---- Layout ----------------------------------------------------------
    fig.update_xaxes(
        title="Station class (Area × Type)",
        categoryorder="array", categoryarray=_CLASSES,
        showgrid=False, zeroline=False,
    )
    fig.update_yaxes(
        title=f"⟨{pollutant}⟩ (µg/m³)",
        range=[0, ymax],
        showgrid=True, gridcolor="#dddddd", griddash="dot",
        zeroline=True, zerolinecolor="black", zerolinewidth=1,
    )

    fig.update_layout(
        title=f"Class means — {pollutant} {year}",
        width=1000, height=620,
        margin=dict(l=80, r=180, t=70, b=90),
        template="plotly_white",
        showlegend=True,
        legend=dict(
            x=0.985, y=0.985, xanchor="right", yanchor="top",
            bgcolor="white", bordercolor="#cccccc", borderwidth=0.5,
            font=dict(size=10),
        ),
        font=dict(family="Arial, Helvetica, sans-serif", size=12),
        bargap=0.3,
    )
    return fig
