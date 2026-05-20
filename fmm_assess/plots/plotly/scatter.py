"""Long-term observed-vs-modelled scatter — plotly version of plots/scatter.py."""
from __future__ import annotations

from typing import List

import numpy as np
import plotly.graph_objects as go

from fmm_assess.indicators import AggregateResult, PerStationResult, _stringency
from fmm_assess.uncertainty import UncertaintyParams, U_of_O
from ._style import (
    MQOR_BLUE, MQOR_BAND_FILL, MQOR_BAND_EDGE,
    PASS_GREEN, FAIL_RED, LAYOUT_DEFAULTS,
)


def _fmt(v, dp: int = 2) -> str:
    try:
        fv = float(v)
    except (TypeError, ValueError):
        return str(v)
    if not np.isfinite(fv):
        return "NaN"
    if dp == 0:
        return f"{int(fv)}" if fv == int(fv) else f"{fv:g}"
    return f"{fv:.{dp}f}"


def plot_scatter(
    per_station: List[PerStationResult],
    agg: AggregateResult,
    params_long: UncertaintyParams,
    pollutant: str,
    year: int,
    uncertainty_def: str,
):
    """Long-term scatter: annual observed vs modelled means, with corridor."""
    fig = go.Figure()

    obs = np.array([s.O_bar for s in per_station], dtype=float)
    mod = np.array([s.M_bar for s in per_station], dtype=float)
    codes = [s.station for s in per_station]
    finite = ~(np.isnan(obs) | np.isnan(mod))
    if finite.sum() == 0:
        fig.add_annotation(text="No paired data", x=0.5, y=0.5,
                           xref="paper", yref="paper", showarrow=False)
        fig.update_layout(width=1000, height=720, **LAYOUT_DEFAULTS)
        return fig

    plot_max = max(float(np.nanmax(obs[finite])),
                   float(np.nanmax(mod[finite]))) * 1.15
    if plot_max <= 0 or not np.isfinite(plot_max):
        plot_max = 1.0

    # Acceptance corridor — symmetric around the 1:1 line.
    o_grid = np.linspace(0, plot_max, 200)
    u = U_of_O(o_grid, params_long)
    half = _stringency(params_long.beta) * u
    upper = o_grid + half
    lower = np.clip(o_grid - half, 0, None)
    fig.add_trace(go.Scatter(
        x=np.concatenate([o_grid, o_grid[::-1]]),
        y=np.concatenate([upper, lower[::-1]]),
        fill="toself", fillcolor=MQOR_BAND_FILL,
        line=dict(color=MQOR_BAND_EDGE, width=1.3),
        hoverinfo="skip", showlegend=False,
    ))

    # 1:1 line.
    fig.add_trace(go.Scatter(
        x=[0, plot_max], y=[0, plot_max],
        mode="lines", line=dict(color="black", width=1.1),
        hoverinfo="skip", showlegend=False,
    ))

    # Station dots.
    fig.add_trace(go.Scatter(
        x=obs[finite], y=mod[finite], mode="markers",
        marker=dict(color=MQOR_BLUE, size=9),
        customdata=[codes[i] for i, ok in enumerate(finite) if ok],
        hovertemplate=(
            "<b>%{customdata}</b><br>"
            "O̅ = %{x:.2f} µg/m³<br>"
            "M̄ = %{y:.2f} µg/m³<extra></extra>"
        ),
        showlegend=False,
    ))

    fig.update_xaxes(range=[0, plot_max], title="observed concentrations",
                     showgrid=True, gridcolor="#eee",
                     scaleanchor="y", scaleratio=1)
    fig.update_yaxes(range=[0, plot_max], title="modelled concentrations",
                     showgrid=True, gridcolor="#eee")

    _add_side_panel(fig, agg, pollutant, year, uncertainty_def, params_long)

    fig.update_layout(
        title=f"Scatter — {pollutant} {year}",
        width=1000, height=720,
        **LAYOUT_DEFAULTS,
    )
    return fig


def _add_side_panel(fig, agg, pollutant, year, uncertainty_def, params_long):
    long_pass = bool(agg.MQO_long_pass)
    long_colour = PASS_GREEN if long_pass else FAIL_RED

    lines = [
        f"<span style='color:{long_colour}'>"
        f"MQI<sub>long,90th</sub> = {_fmt(agg.MQI_long_p90)} "
        f"({'Pass' if long_pass else 'Fail'})</span>",
        f"Year = {year}",
        f"Pollutant = {pollutant}",
        "",
        "<b>Uncertainty Parameters</b>",
    ]
    udef = uncertainty_def.lower()
    if udef == "cen":
        rv  = float(params_long.RV)
        upc = float(params_long.Urv) * 100.0
        lines += [
            f"α<sub>long</sub> = {_fmt(params_long.alpha)}",
            f"β<sub>long</sub> = {_fmt(params_long.beta)}",
            f"RV<sub>long</sub> = {_fmt(rv, 0)}",
            f"U<sub>Or</sub>(RV<sub>long</sub>) = {_fmt(upc, 0)}%",
        ]
    else:
        lv  = float(params_long.LV)
        upc = float(params_long.U_Ofix_LV_rel) * 100.0
        lines += [
            f"β<sub>long</sub> = {_fmt(params_long.beta)}",
            f"LV<sub>long</sub> = {_fmt(lv, 0)}",
            f"U<sub>φ</sub> = {_fmt(params_long.U_phi)}",
            f"U<sub>Of</sub>(LV)/LV = {_fmt(upc, 0)}%",
        ]
    lines += [
        "",
        "<b>Complementary Indicators</b>",
        f"SI<sub>RMSE</sub> = {_fmt(agg.SI_RMSE)}",
        f"SI<sub>B</sub> = {_fmt(agg.SI_B)}",
        f"SI<sub>R</sub> = {_fmt(agg.SI_R)}",
        f"SI<sub>SD</sub> = {_fmt(agg.SI_sigma)}",
        "",
        "<b>Uncertainty definition</b>",
        uncertainty_def.upper(),
    ]

    y_top, dy = 0.96, 0.045
    for i, text in enumerate(lines):
        if not text:
            continue
        fig.add_annotation(
            x=1.02, y=y_top - i * dy,
            xref="paper", yref="paper",
            xanchor="left", yanchor="top",
            text=text, showarrow=False,
            align="left", font=dict(size=11),
        )
