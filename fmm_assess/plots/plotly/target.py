"""Target plot — interactive plotly version of plots/target.py."""
from __future__ import annotations

from typing import List

import numpy as np
import plotly.graph_objects as go

from fmm_assess.indicators import AggregateResult, PerStationResult
from fmm_assess.uncertainty import UncertaintyParams
from ._style import (
    DISC_FILL, DISC_EDGE, MQOR_BLUE, PASS_GREEN, FAIL_RED, LAYOUT_DEFAULTS,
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


def plot_target(
    per_station: List[PerStationResult],
    agg: AggregateResult,
    pollutant: str,
    year: int,
    uncertainty_def: str,
    params_short: UncertaintyParams,
):
    """Short-term Target diagram: TI_CRMSE on x, TI_BIAS on y, |MQI|=1 disc."""
    fig = go.Figure()

    # Unit MQO-fulfilment disc.
    theta = np.linspace(0, 2 * np.pi, 200)
    fig.add_trace(go.Scatter(
        x=np.cos(theta), y=np.sin(theta),
        mode="lines", line=dict(color=DISC_EDGE, width=1.5),
        fill="toself", fillcolor=DISC_FILL,
        hoverinfo="skip", showlegend=False,
    ))

    # Per-station target points: TI_CRMSE_x (signed) on x, TI_B on y.
    xs, ys, codes, mqis = [], [], [], []
    for s in per_station:
        if not (np.isfinite(s.MQI_short) and np.isfinite(s.TI_B)
                and np.isfinite(s.D_short) and s.D_short > 0):
            continue
        ti_crmse = float(s.CRMSE) / float(s.D_short)
        # Sign by σ vs R dominance: σ-dominated (|σ_M − σ_O| > σ_O·√(2·(1−R))) → +x
        sigma_diff = abs(float(s.sigma_M) - float(s.sigma_O))
        r_term = float(s.sigma_O) * np.sqrt(max(2.0 * (1.0 - float(s.R)), 0.0))
        sign = +1 if sigma_diff >= r_term else -1
        xs.append(sign * ti_crmse)
        ys.append(float(s.TI_B))
        codes.append(s.station)
        mqis.append(float(s.MQI_short))

    fig.add_trace(go.Scatter(
        x=xs, y=ys, mode="markers",
        marker=dict(color=MQOR_BLUE, size=9, line=dict(color=MQOR_BLUE, width=0)),
        customdata=np.array([codes, mqis], dtype=object).T,
        hovertemplate=(
            "<b>%{customdata[0]}</b><br>"
            "TI_CRMSE: %{x:.3f}<br>"
            "TI_B: %{y:.3f}<br>"
            "MQI_short: %{customdata[1]:.3f}<extra></extra>"
        ),
        showlegend=False,
    ))

    # Quadrant labels at the edges.
    pad = 1.9
    for x, y, txt, align in [
        ( 0,  pad, "TI<sub>B</sub> ≥ 0", "center"),
        ( 0, -pad, "TI<sub>B</sub> ≤ 0", "center"),
        ( pad,  0, "TI<sub>SD</sub> ≥ TI<sub>R</sub>", "left"),
        (-pad,  0, "TI<sub>R</sub> ≥ TI<sub>SD</sub>", "right"),
    ]:
        fig.add_annotation(x=x, y=y, text=txt, showarrow=False,
                           font=dict(size=11), xanchor=align)

    # Axes.
    fig.update_xaxes(range=[-2, 2], zeroline=True, zerolinecolor="#888",
                     showgrid=True, gridcolor="#eee",
                     title="TI<sub>CRMSE</sub>", title_standoff=10,
                     scaleanchor="y", scaleratio=1)
    fig.update_yaxes(range=[-2, 2], zeroline=True, zerolinecolor="#888",
                     showgrid=True, gridcolor="#eee",
                     title="TI<sub>BIAS</sub>", title_standoff=10)

    # Right-hand side-panel content as figure annotations.
    _add_side_panel(fig, agg, pollutant, year, uncertainty_def, params_short)

    fig.update_layout(
        title=f"Target — {pollutant} {year}",
        width=1000, height=720,
        **LAYOUT_DEFAULTS,
    )
    return fig


def _add_side_panel(fig, agg, pollutant, year, uncertainty_def, params_short):
    """Right-hand legend annotations, mirroring the matplotlib side panel."""
    short_pass = bool(agg.MQO_short_pass)
    long_pass  = bool(agg.MQO_long_pass)
    short_colour = PASS_GREEN if short_pass else FAIL_RED
    long_colour  = PASS_GREEN if long_pass  else FAIL_RED

    lines: list[tuple[str, str]] = [
        (f"<span style='color:{short_colour}'>"
         f"MQI<sub>short,90th</sub> = {_fmt(agg.MQI_short_p90)} "
         f"({'Pass' if short_pass else 'Fail'})</span>", "#000"),
        (f"<span style='color:{long_colour}'>"
         f"MQI<sub>long,90th</sub> = {_fmt(agg.MQI_long_p90)} "
         f"({'Pass' if long_pass else 'Fail'})</span>", "#000"),
        (f"Year = {year}", "#000"),
        (f"Pollutant = {pollutant}", "#000"),
        ("", "#000"),
        ("<b>Uncertainty Parameters</b>", "#000"),
    ]
    udef = uncertainty_def.lower()
    if udef == "cen":
        rv  = float(params_short.RV)
        upc = float(params_short.Urv) * 100.0
        lines += [
            (f"α<sub>short</sub> = {_fmt(params_short.alpha)}", "#000"),
            (f"β<sub>short</sub> = {_fmt(params_short.beta)}",  "#000"),
            (f"RV<sub>short</sub> = {_fmt(rv, 0)}",             "#000"),
            (f"U<sub>Or</sub>(RV<sub>short</sub>) = {_fmt(upc, 0)}%", "#000"),
        ]
    else:
        lv  = float(params_short.LV)
        upc = float(params_short.U_Ofix_LV_rel) * 100.0
        lines += [
            (f"β<sub>short</sub> = {_fmt(params_short.beta)}",  "#000"),
            (f"LV<sub>short</sub> = {_fmt(lv, 0)}",             "#000"),
            (f"U<sub>φ</sub> = {_fmt(params_short.U_phi)}",     "#000"),
            (f"U<sub>Of</sub>(LV)/LV = {_fmt(upc, 0)}%",        "#000"),
        ]
    lines += [
        ("", "#000"),
        ("<b>Complementary Indicators</b>", "#000"),
        (f"TI<sub>B</sub> = {_fmt(agg.TI_B_p90)}",     "#000"),
        (f"TI<sub>R</sub> = {_fmt(agg.TI_R_p90)}",     "#000"),
        (f"TI<sub>SD</sub> = {_fmt(agg.TI_sigma_p90)}", "#000"),
        ("", "#000"),
        ("<b>Uncertainty definition</b>", "#000"),
        (uncertainty_def.upper(), "#000"),
    ]

    # Paint as right-anchored annotations stacked vertically.
    y_top = 0.96
    dy = 0.045
    for i, (text, _c) in enumerate(lines):
        if not text:
            continue
        fig.add_annotation(
            x=1.02, y=y_top - i * dy,
            xref="paper", yref="paper",
            xanchor="left", yanchor="top",
            text=text, showarrow=False,
            align="left", font=dict(size=11),
        )
