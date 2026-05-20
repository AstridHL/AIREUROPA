"""Temporal–Spatial Report — plotly version of plots/ts_report.py."""
from __future__ import annotations

from typing import List

import numpy as np
import plotly.graph_objects as go

from fmm_assess.indicators import AggregateResult, PerStationResult
from ._style import MQOR_BLUE, PASS_GREEN, FAIL_RED, LAYOUT_DEFAULTS


def plot_ts_report(
    per_station: List[PerStationResult],
    agg: AggregateResult,
    pollutant: str,
    year: int,
    uncertainty_def: str,
):
    """Horizontal-bar diagram, one row per indicator, interactive hover."""
    rows: list[tuple[str, list[float], float, bool]] = []
    rows.append(("TI<sub>B</sub>",  [s.TI_B     for s in per_station], agg.TI_B_p90,     agg.TI_B_pass))
    rows.append(("TI<sub>R</sub>",  [s.TI_R     for s in per_station], agg.TI_R_p90,     agg.TI_R_pass))
    rows.append(("TI<sub>σ</sub>",  [s.TI_sigma for s in per_station], agg.TI_sigma_p90, agg.TI_sigma_pass))
    rows.append(("SI<sub>RMSE</sub>", [agg.SI_RMSE], agg.SI_RMSE, agg.SI_RMSE_pass))
    rows.append(("SI<sub>B</sub>",    [agg.SI_B],    agg.SI_B,    agg.SI_B_pass))
    rows.append(("SI<sub>R</sub>",    [agg.SI_R],    agg.SI_R,    agg.SI_R_pass))
    rows.append(("SI<sub>σ</sub>",    [agg.SI_sigma], agg.SI_sigma, agg.SI_sigma_pass))

    ut_ub_dist = [d for _c, d in (agg.MPI_UT_UB_distribution or [])] or [agg.MPI_UT_UB]
    ub_rb_dist = [d for _c, d in (agg.MPI_UB_RB_distribution or [])] or [agg.MPI_UB_RB]
    rows.append(("MPI<sub>UT-UB</sub>", ut_ub_dist, agg.MPI_UT_UB, agg.MPI_UT_UB_pass))
    rows.append(("MPI<sub>UB-RB</sub>", ub_rb_dist, agg.MPI_UB_RB, agg.MPI_UB_RB_pass))

    grid_vals = agg.MPI_coherence
    grid_dists = agg.MPI_coherence_distributions or {}
    for contrast in ("seasonal", "week", "day"):
        for cls in ("industry", "traffic", "background"):
            v = grid_vals.loc[contrast, cls]
            v = float(v) if v is not None and np.isfinite(v) else float("nan")
            station_vals = [d for _c, d in grid_dists.get((contrast, cls), [])]
            if not station_vals:
                station_vals = [v]
            label = f"{contrast[:4]} ({cls[:3]})"
            passes = bool(v <= 1.0) if np.isfinite(v) else False
            rows.append((label, station_vals, v, passes))

    # Compute x extent.
    all_finite = []
    for _label, vals, p90, _ in rows:
        all_finite.extend([v for v in vals if np.isfinite(v)])
        if np.isfinite(p90):
            all_finite.append(p90)
    x_max = max(1.5, max((abs(v) for v in all_finite), default=1.5) * 1.10)

    fig = go.Figure()

    # MPC-fulfilment band.
    fig.add_shape(type="rect",
                  x0=-1.0, x1=1.0,
                  y0=0.4, y1=len(rows) + 0.6,
                  fillcolor="rgba(205, 235, 199, 0.45)",
                  line=dict(color="rgba(0,0,0,0)"),
                  layer="below")

    y_positions = list(range(len(rows), 0, -1))
    for y, (label, vals, p90, passes) in zip(y_positions, rows):
        finite = [v for v in vals if np.isfinite(v)]
        if finite:
            fig.add_trace(go.Scatter(
                x=finite, y=[y] * len(finite),
                mode="markers",
                marker=dict(color=MQOR_BLUE, size=8),
                hovertemplate=f"<b>{label}</b><br>value: %{{x:.3f}}<extra></extra>",
                showlegend=False,
            ))
        # p90 marker — black vertical tick.
        if np.isfinite(p90):
            fig.add_shape(type="line",
                          x0=p90, x1=p90,
                          y0=y - 0.18, y1=y + 0.18,
                          line=dict(color="black", width=2.5))
        # Right-hand p90 numeric annotation.
        colour = PASS_GREEN if passes else FAIL_RED
        if np.isfinite(p90):
            fig.add_annotation(
                x=x_max * 1.02, y=y,
                xref="x", yref="y",
                text=f"<b>{p90:.3f}</b>",
                showarrow=False, xanchor="left",
                font=dict(family="monospace", color=colour, size=11),
            )

    # Vertical reference lines.
    fig.add_shape(type="line", x0=0, x1=0,
                  y0=0.4, y1=len(rows) + 0.6,
                  line=dict(color="black", width=0.5))
    for x in (-1.0, 1.0):
        fig.add_shape(type="line", x0=x, x1=x,
                      y0=0.4, y1=len(rows) + 0.6,
                      line=dict(color="#2a7a1f", width=1.0, dash="dash"))

    fig.update_xaxes(range=[-x_max, x_max * 1.20],
                     title="Indicator value",
                     showgrid=False, zeroline=False)
    fig.update_yaxes(
        tickmode="array",
        tickvals=y_positions,
        ticktext=[r[0] for r in rows],
        showgrid=False, zeroline=False, range=[0.4, len(rows) + 0.6],
    )

    fig.update_layout(
        title=f"Temporal–Spatial Report — {pollutant} {year} | uncertainty: {uncertainty_def.upper()}",
        width=1100, height=max(500, 32 * len(rows) + 120),
        margin=dict(l=120, r=80, t=70, b=60),
        template="plotly_white", showlegend=False,
        font=dict(family="Arial, Helvetica, sans-serif", size=11),
    )
    return fig
