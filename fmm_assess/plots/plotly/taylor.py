"""Assessment Taylor Plot — plotly version of plots/taylor.py."""
from __future__ import annotations

from typing import List

import numpy as np
import plotly.graph_objects as go

from fmm_assess.indicators import AggregateResult, PerStationResult
from ._style import DOT_RED, LAYOUT_DEFAULTS


_CORR_TICKS = [0.0, 0.2, 0.4, 0.6, 0.8, 0.9, 0.95, 0.99, 1.0]
_RADIAL_TICKS = [0.5, 1.0, 1.5, 2.0, 2.5]
_ISO_CRMSE = [0.25, 0.5, 0.75, 1.0, 1.25, 1.5]


def _station_norm_stats(s: PerStationResult):
    if not (np.isfinite(s.sigma_O) and s.sigma_O > 0
            and np.isfinite(s.sigma_M) and np.isfinite(s.R)
            and np.isfinite(s.CRMSE)):
        return None
    R = max(0.0, min(1.0, float(s.R)))
    return R, float(s.sigma_M) / float(s.sigma_O), float(s.CRMSE) / float(s.sigma_O)


def _median_finite(vals):
    arr = np.asarray([v for v in vals if v is not None and np.isfinite(v)],
                     dtype=float)
    return float(np.median(arr)) if arr.size else float("nan")


def _count_table(per_station):
    area = {"urban": "U", "suburban": "S", "rural": "R"}
    type_ = {"traffic": "T", "background": "B", "industrial": "I"}
    counts = {f"{a}{t}": 0 for a in area.values() for t in type_.values()}
    for s in per_station:
        a, t = area.get(s.area_type), type_.get(s.station_type)
        if a and t:
            counts[f"{a}{t}"] += 1
    return counts


def plot_taylor(
    per_station: List[PerStationResult],
    agg: AggregateResult,
    pollutant: str,
    year: int,
):
    fig = go.Figure()

    finite = [t for t in (_station_norm_stats(s) for s in per_station) if t is not None]
    if finite:
        max_sigma = max(t[1] for t in finite)
        r_max = max(2.5, np.ceil(max_sigma * 2) / 2 + 0.1)
    else:
        r_max = 2.5

    theta = np.linspace(0, np.pi / 2, 180)

    # Outer arc.
    fig.add_trace(go.Scatter(
        x=r_max * np.cos(theta), y=r_max * np.sin(theta),
        mode="lines", line=dict(color="black", width=1.0),
        hoverinfo="skip", showlegend=False,
    ))
    # Concentric arcs (σ_M/σ_O).
    for r in _RADIAL_TICKS:
        if r >= r_max - 0.05:
            continue
        fig.add_trace(go.Scatter(
            x=r * np.cos(theta), y=r * np.sin(theta),
            mode="lines", line=dict(color="#cfcfcf", width=0.7),
            hoverinfo="skip", showlegend=False,
        ))
    # Correlation spokes.
    for c in _CORR_TICKS:
        ang = np.arccos(c)
        fig.add_trace(go.Scatter(
            x=[0, r_max * np.cos(ang)], y=[0, r_max * np.sin(ang)],
            mode="lines", line=dict(color="#cfcfcf", width=0.7),
            hoverinfo="skip", showlegend=False,
        ))
        fig.add_annotation(
            x=(r_max + 0.06) * np.cos(ang),
            y=(r_max + 0.06) * np.sin(ang),
            text=f"{c:g}", showarrow=False, font=dict(size=10),
            xanchor="left" if np.cos(ang) > 0.1 else "center",
        )
    # iso-CRMSE arcs centred on (1, 0).
    for crmse in _ISO_CRMSE:
        phi = np.linspace(0, 2 * np.pi, 200)
        cx = 1.0 + crmse * np.cos(phi)
        cy = crmse * np.sin(phi)
        mask = (cx >= 0) & (cy >= 0) & (np.hypot(cx, cy) <= r_max)
        if mask.any():
            fig.add_trace(go.Scatter(
                x=cx[mask], y=cy[mask], mode="lines",
                line=dict(color="#7f7f7f", width=0.6, dash="dot"),
                hoverinfo="skip", showlegend=False,
            ))

    # Reference '×' at (1, 0).
    fig.add_trace(go.Scatter(
        x=[1.0], y=[0.0], mode="markers",
        marker=dict(symbol="x-thin", size=14, color="black",
                    line=dict(color="black", width=2)),
        hovertemplate="Reference (σ<sub>M</sub>/σ<sub>O</sub>=1, R=1)<extra></extra>",
        showlegend=False,
    ))

    # Station dots.
    if finite:
        xs, ys, codes, Rs, sigmas, crmses = [], [], [], [], [], []
        i = 0
        for s in per_station:
            t = _station_norm_stats(s)
            if t is None:
                continue
            R, sig, crm = t
            xs.append(sig * R)
            ys.append(sig * np.sqrt(max(1.0 - R * R, 0.0)))
            codes.append(s.station)
            Rs.append(R)
            sigmas.append(sig)
            crmses.append(crm)
            i += 1
        fig.add_trace(go.Scatter(
            x=xs, y=ys, mode="markers",
            marker=dict(color=DOT_RED, size=8),
            customdata=np.column_stack([codes, Rs, sigmas, crmses]),
            hovertemplate=(
                "<b>%{customdata[0]}</b><br>"
                "R: %{customdata[1]:.3f}<br>"
                "σ<sub>M</sub>/σ<sub>O</sub>: %{customdata[2]:.3f}<br>"
                "CRMSE/σ<sub>O</sub>: %{customdata[3]:.3f}<extra></extra>"
            ),
            showlegend=False,
        ))

    fig.update_xaxes(range=[-0.05 * r_max, r_max * 1.1],
                     title="StdevM / StdevO",
                     showgrid=False, zeroline=False,
                     scaleanchor="y", scaleratio=1)
    fig.update_yaxes(range=[-0.05 * r_max, r_max * 1.1],
                     title="StdevM / StdevO",
                     showgrid=False, zeroline=False)

    # Left metadata + stats footer + bottom count row, as annotations.
    med_sigma   = _median_finite([t[1] for t in finite]) if finite else float("nan")
    med_R       = _median_finite([t[0] for t in finite]) if finite else float("nan")
    med_crmse_n = _median_finite([t[2] for t in finite]) if finite else float("nan")
    counts = _count_table(per_station)
    n_total = len(per_station)

    fig.add_annotation(x=-0.16, y=0.96, xref="paper", yref="paper",
                       text=f"<b>Species:</b> {pollutant}",
                       showarrow=False, xanchor="left", font=dict(size=11))
    fig.add_annotation(x=-0.16, y=0.90, xref="paper", yref="paper",
                       text=f"<b>Period:</b> {year}",
                       showarrow=False, xanchor="left", font=dict(size=11))
    fig.add_annotation(
        x=-0.16, y=0.55, xref="paper", yref="paper",
        text=(f"<b>Stdev</b>   <b>CC</b>   <b>CRMSE</b><br>"
              f"<span style='font-family:monospace'>"
              f"{med_sigma:.3f}  {med_R:.3f}  {med_crmse_n:.3f}</span>"),
        showarrow=False, xanchor="left", font=dict(size=11),
        align="left",
        bgcolor="#f4f8fc", bordercolor="#bcd0e2",
    )

    # Count row (placed below the plot).
    codes_order = ["UT", "UB", "UI", "RT", "RI", "RB", "ST", "SI", "SB"]
    parts = [f"<b>{c}</b><br>{counts.get(c, 0)}" for c in codes_order]
    parts.append(f"<b>NbStats</b><br>{n_total}")
    x_pos = np.linspace(0.05, 0.95, len(parts))
    for xp, txt in zip(x_pos, parts):
        fig.add_annotation(x=xp, y=-0.15, xref="paper", yref="paper",
                           text=txt, showarrow=False, xanchor="center",
                           font=dict(size=10))

    fig.update_layout(
        title=dict(text="ASSESSMENT TAYLOR PLOT", x=0.5, xanchor="center",
                   font=dict(size=14)),
        width=1100, height=750,
        margin=dict(l=220, r=60, t=60, b=100),
        template="plotly_white", showlegend=False,
        font=dict(family="Arial, Helvetica, sans-serif", size=12),
    )
    return fig
