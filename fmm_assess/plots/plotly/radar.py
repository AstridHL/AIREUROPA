"""Radar plot — plotly version of plots/radar.py.

Mirrors plots/radar.py exactly:

  - Same 19-axis order (de Meij et al. GMD 2025 + Guidance Document
    nomenclature): MQI_HD, MQI_YR, TI_B, TI_R, TI_σ, W-S {T,I,B},
    Wk-We {T,I,B}, D-N {T,I,B}, SI_B, SI_R, SI_σ, UT-UB, UB-RB.
  - Pale-grey MPC-fulfilment unit disc + outer ring at r_max.
  - Sky-blue indicator polygon + dots, with hover tooltips.
  - Right-hand side panel with MQI pass/fail (green/red), N stations,
    year, pollutant, uncertainty parameters (short and long blocks),
    uncertainty-definition footer.
"""
from __future__ import annotations

from typing import List

import numpy as np
import plotly.graph_objects as go

from fmm_assess.indicators import AggregateResult, PerStationResult
from fmm_assess.uncertainty import UncertaintyParams
from ._style import MQOR_BLUE, PASS_GREEN, FAIL_RED


_LABELS = [
    "MQI<sub>HD</sub>",
    "MQI<sub>YR</sub>",
    "TI<sub>B</sub>",
    "TI<sub>R</sub>",
    "TI<sub>σ</sub>",
    "W-S (T)", "W-S (I)", "W-S (B)",
    "Wk-We (T)", "Wk-We (I)", "Wk-We (B)",
    "D-N (T)", "D-N (I)", "D-N (B)",
    "SI<sub>B</sub>",
    "SI<sub>R</sub>",
    "SI<sub>σ</sub>",
    "UT-UB",
    "UB-RB",
]


def _coh(grid, contrast, cls):
    try:
        if cls not in grid.columns or contrast not in grid.index:
            return float("nan")
        return float(grid.loc[contrast, cls])
    except Exception:
        return float("nan")


def _build_radii(agg: AggregateResult) -> list[float]:
    """Same ordering and quantities as the matplotlib _build_radii."""
    def safe(v):
        return float(v) if (v is not None and np.isfinite(v)) else 0.0
    grid = agg.MPI_coherence
    radii = [
        safe(agg.MQI_short_p90),
        safe(agg.MQI_long_p90),
        safe(agg.TI_B_p90),
        safe(agg.TI_R_p90),
        safe(agg.TI_sigma_p90),
    ]
    for contrast in ("seasonal", "week", "day"):
        for cls in ("traffic", "industry", "background"):
            radii.append(safe(_coh(grid, contrast, cls)))
    radii.extend([
        safe(abs(agg.SI_B)),
        safe(agg.SI_R),
        safe(abs(agg.SI_sigma)),
        safe(agg.MPI_UT_UB),
        safe(agg.MPI_UB_RB),
    ])
    return radii


def _fmt(v, decimals: int = 2) -> str:
    """Match matplotlib _fmt exactly."""
    try:
        fv = float(v)
    except (TypeError, ValueError):
        return str(v)
    if not np.isfinite(fv):
        return "NaN"
    if decimals == 0:
        return f"{int(fv)}" if fv == int(fv) else f"{fv:g}"
    return f"{fv:.{decimals}f}"


def plot_radar(
    per_station: List[PerStationResult],
    agg: AggregateResult,
    pollutant: str,
    year: int,
    uncertainty_def: str,
    params_short: UncertaintyParams,
    params_long: UncertaintyParams,
):
    """19-axis radar matching the matplotlib version one-to-one."""
    radii = _build_radii(agg)
    labels = list(_LABELS)
    n = len(labels)

    # Build numeric angles (degrees). We use clockwise convention starting at
    # the top, matching matplotlib's ``angles = (π/2 − k·2π/n) % 2π`` so:
    #   axis 0 (MQI_HD) → 90°  (top)
    #   axis 1 (MQI_YR) → 90° − 360°/19 ≈ 71.05°  (just right of top)
    #   ...
    # In plotly the angular axis is clockwise + rotated to put 0° at top
    # by passing direction="clockwise" and rotation=90. Then the tick
    # positions are just k·(360°/n) for k = 0..n-1, i.e. equally spaced.
    angles_deg = np.linspace(0, 360, n, endpoint=False)

    # Close the polygon for the filled trace.
    radii_closed = list(radii) + [radii[0]]
    angles_closed = list(angles_deg) + [angles_deg[0]]
    labels_closed = labels + [labels[0]]

    finite = [r for r in radii if np.isfinite(r) and r > 0]
    r_max = max(1.3, 1.10 * (max(finite) if finite else 0.0))

    fig = go.Figure()

    # ---- MPC-fulfilment unit disc (filled, plus thin black edge at r=1) -
    # We draw it as a filled scatterpolar with constant r=1 around the circle.
    theta_disc = np.linspace(0, 360, 181)
    fig.add_trace(go.Scatterpolar(
        r=[1.0] * len(theta_disc), theta=theta_disc,
        mode="lines",
        line=dict(color="black", width=1.2),
        fill="toself",
        fillcolor="rgba(236, 236, 236, 0.85)",
        hoverinfo="skip", showlegend=False,
    ))

    # ---- Indicator polygon (blue line + fill + dots) ---------------------
    # Match matplotlib (radar.py lines 284-290):
    #   ax.plot(..., linewidth=1.6)                  → width=1.6
    #   ax.scatter(..., s=24)                        → plotly size ≈ 5
    # The two traces (line+fill + markers-only) give us per-point hover
    # tooltips without distorting the closed-polygon shape.
    fig.add_trace(go.Scatterpolar(
        r=radii_closed, theta=angles_closed,
        mode="lines",
        line=dict(color=MQOR_BLUE, width=1.6),
        fill="toself",
        fillcolor="rgba(79, 128, 200, 0.22)",
        hoverinfo="skip", showlegend=False,
    ))
    fig.add_trace(go.Scatterpolar(
        r=radii, theta=angles_deg,
        mode="markers",
        marker=dict(color=MQOR_BLUE, size=5),
        text=labels,
        customdata=labels,
        hovertemplate="<b>%{customdata}</b><br>value: %{r:.3f}<extra></extra>",
        showlegend=False,
    ))

    # ---- Polar axes config ----------------------------------------------
    # Match matplotlib: clockwise, MQI_HD at top, indicator labels at each
    # spoke (matplotlib calls ax.set_xticklabels(_LABELS)). We configure
    # the angular axis with explicit tickvals (degrees) + ticktext (labels).
    # Radial tick labels at 0.5 and 1.0 only (matplotlib uses
    # ax.set_yticks([0.5, 1.0])).
    fig.update_polars(
        bgcolor="white",
        radialaxis=dict(
            range=[0, r_max],
            tickmode="array",
            tickvals=[0.5, 1.0],
            ticktext=["0.5", "1.0"],
            tickfont=dict(size=10, color="#555555"),
            showline=False,
            gridcolor="#dddddd",
            gridwidth=0.8,
            angle=90,
            tickangle=90,
        ),
        angularaxis=dict(
            direction="clockwise",
            rotation=90,
            tickmode="array",
            tickvals=list(angles_deg),
            ticktext=labels,
            tickfont=dict(size=10),
            gridcolor="#dddddd",
            gridwidth=0.8,
            # Outer ring (spine): thin black, matching the matplotlib
            # polar-axes spine that has the default thin width.
            linecolor="black",
            linewidth=1.0,
        ),
    )

    _add_side_panel(fig, agg, pollutant, year, uncertainty_def,
                    params_short, params_long)

    # ---- Layout ---------------------------------------------------------
    # No top title — labels at the top of the radar serve that role,
    # mirroring the matplotlib version which calls fig.add_axes() without
    # a suptitle.
    fig.update_layout(
        width=1200, height=820,
        margin=dict(l=80, r=280, t=40, b=40),
        template="plotly_white",
        showlegend=False,
        font=dict(family="Arial, Helvetica, sans-serif", size=11),
        # Push the polar axes into the left ~65 % of the canvas; the
        # remaining ~30 % carries the side panel — matching the
        # ax = fig.add_axes([0.04, 0.06, 0.62, 0.88]) of the mpl version.
        polar=dict(domain=dict(x=[0.0, 0.66], y=[0.05, 0.97])),
    )
    return fig


def _add_side_panel(fig, agg, pollutant, year, uncertainty_def,
                    params_short, params_long):
    """Right-hand annotations — mirrors matplotlib _draw_side_panel."""
    short_pass = bool(agg.MQO_short_pass)
    long_pass  = bool(agg.MQO_long_pass)
    short_colour = PASS_GREEN if short_pass else FAIL_RED
    long_colour  = PASS_GREEN if long_pass  else FAIL_RED

    # Each entry is (text, font_size_hint, is_header).
    # Empty-string entries become vertical gaps in the layout.
    entries: list[tuple[str, int, bool]] = []
    entries.append((
        f"<span style='color:{short_colour}'>"
        f"MQI<sub>HD</sub> = {_fmt(agg.MQI_short_p90)} "
        f"({'Pass' if short_pass else 'Fail'})</span>", 11, False,
    ))
    entries.append((
        f"<span style='color:{long_colour}'>"
        f"MQI<sub>YR</sub> = {_fmt(agg.MQI_long_p90)} "
        f"({'Pass' if long_pass else 'Fail'})</span>", 11, False,
    ))
    entries.append((f"N stations = {agg.n_stations}", 11, False))
    entries.append((f"Year = {year}",                  11, False))
    entries.append((f"Pollutant = {pollutant}",        11, False))
    entries.append(("", 1, False))    # gap

    entries.append(("<b>Uncertainty</b>",    12, True))
    entries.append(("<b>Parameters</b>",     12, True))
    udef = uncertainty_def.lower()
    if udef == "cen":
        rv_s, upc_s = float(params_short.RV), float(params_short.Urv) * 100.0
        rv_l, upc_l = float(params_long.RV),  float(params_long.Urv)  * 100.0
        entries += [
            (f"α<sub>short</sub> = {_fmt(params_short.alpha)}", 11, False),
            (f"β<sub>short</sub> = {_fmt(params_short.beta)}",  11, False),
            (f"RV<sub>short</sub> = {_fmt(rv_s, 0)}",           11, False),
            (f"U<sub>Or</sub>(RV<sub>short</sub>) = {_fmt(upc_s, 0)}%", 11, False),
            (f"α<sub>long</sub> = {_fmt(params_long.alpha)}",   11, False),
            (f"β<sub>long</sub> = {_fmt(params_long.beta)}",    11, False),
            (f"RV<sub>long</sub> = {_fmt(rv_l, 0)}",            11, False),
            (f"U<sub>Or</sub>(RV<sub>long</sub>) = {_fmt(upc_l, 0)}%",  11, False),
        ]
    else:
        lv_s, upc_s = float(params_short.LV), float(params_short.U_Ofix_LV_rel) * 100.0
        lv_l, upc_l = float(params_long.LV),  float(params_long.U_Ofix_LV_rel)  * 100.0
        entries += [
            (f"β<sub>short</sub> = {_fmt(params_short.beta)}",  11, False),
            (f"LV<sub>short</sub> = {_fmt(lv_s, 0)}",           11, False),
            (f"U<sub>φ</sub> = {_fmt(params_short.U_phi)}",     11, False),
            (f"U<sub>Of</sub>(LV)/LV = {_fmt(upc_s, 0)}%",      11, False),
            (f"β<sub>long</sub> = {_fmt(params_long.beta)}",    11, False),
            (f"LV<sub>long</sub> = {_fmt(lv_l, 0)}",            11, False),
            (f"U<sub>φ</sub> = {_fmt(params_long.U_phi)}",      11, False),
            (f"U<sub>Of</sub>(LV)/LV = {_fmt(upc_l, 0)}%",      11, False),
        ]
    entries.append(("", 1, False))    # gap

    entries.append(("<b>Uncertainty definition</b>", 12, True))
    entries.append((uncertainty_def.upper(),         11, False))

    # Vertical layout: start at y=0.96, step down by per-row spacing.
    # Headers use a slightly tighter step (consistent with matplotlib's
    # line * 1.05 inside the header block).
    y = 0.96
    gap = 0.034
    for text, size, is_header in entries:
        if text == "":
            y -= gap * 0.5    # smaller gap for blank separator
            continue
        fig.add_annotation(
            x=1.04, y=y,
            xref="paper", yref="paper",
            xanchor="left", yanchor="top",
            text=text, showarrow=False,
            align="left",
            font=dict(size=size),
        )
        y -= gap if not is_header else gap * 1.0
