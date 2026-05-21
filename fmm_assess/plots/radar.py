"""
Radar plot (Tech Spec §9.1; layout adapted from GMD 18 4231 2025).

Polar plot with one axis per indicator. The axis grouping follows
de Meij et al. 2025 (GMD): MQI summary first, then temporal MPIs,
then the nine winter–summer / week–weekend / day–night gradients
grouped by time contrast with {T, I, B} inside, then spatial MPIs
and spatial gradients at the end. Labels use the standard TI/SI
nomenclature from the Guidance Document and the mqor R package:

   1. MQI_HD       — hourly  MQI            (short-term MQI_p90)
   2. MQI_YR       — yearly  MQI            (long-term  MQI_p90)
   3. TI_B         — temporal bias MPI      (TI_B_p90)
   4. TI_R         — temporal correlation MPI (TI_R_p90)
   5. TI_σ         — temporal sigma MPI     (TI_σ_p90)
   6. W-S (T)      — winter–summer gradient, traffic
   7. W-S (I)      — winter–summer gradient, industry
   8. W-S (B)      — winter–summer gradient, background
   9. Wk-We (T)    — week–weekend gradient, traffic
  10. Wk-We (I)    — week–weekend gradient, industry
  11. Wk-We (B)    — week–weekend gradient, background
  12. D-N (T)      — day–night gradient, traffic
  13. D-N (I)      — day–night gradient, industry
  14. D-N (B)      — day–night gradient, background
  15. SI_B         — yearly spatial bias    (|SI_B|)
  16. SI_R         — spatial correlation MPI (SI_R)
  17. SI_σ         — spatial sigma MPI      (|SI_σ|)
  18. UT-UB        — urban-traffic vs urban-background gradient
  19. UB-RB        — urban-background vs rural-background gradient

The pale-grey unit disc marks the MPC-fulfilment region (|indicator| ≤ 1).
The right-hand legend column lists N stations, the long- and short-term
uncertainty parameters, the MQI pass/fail summary, and the uncertainty
definition — matching the layout of target.py / scatter.py.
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

from fmm_assess.indicators import AggregateResult, PerStationResult
from fmm_assess.uncertainty import UncertaintyParams


# Style constants — consistent with target.py / scatter.py.
_MQOR_BLUE   = "#4f80c8"
_DISC_FILL   = "#ececec"
_DISC_EDGE   = "black"
_PASS, _FAIL = "#188a3c", "#c62828"


# ---------------------------------------------------------------------------
# Indicator ordering (matches GMD paper Figs. 1, 6, 10, 12 captions).
# Tuples are (display label, source key); source-key resolution lives in
# _build_radii to keep this list pure metadata.
# ---------------------------------------------------------------------------

_LABELS: list[str] = [
    "MQI$_{\\rm HD}$",
    "MQI$_{\\rm YR}$",
    "TI$_{\\rm B}$",
    "TI$_{\\rm R}$",
    "TI$_σ$",
    "W-S (T)",  "W-S (I)",  "W-S (B)",
    "Wk-We (T)", "Wk-We (I)", "Wk-We (B)",
    "D-N (T)",  "D-N (I)",  "D-N (B)",
    "SI$_{\\rm B}$",
    "SI$_{\\rm R}$",
    "SI$_σ$",
    "UT-UB",
    "UB-RB",
]


def _coh(grid, contrast: str, cls: str) -> float:
    """Look up a coherence MPI cell defensively (returns NaN if missing)."""
    try:
        if cls not in grid.columns or contrast not in grid.index:
            return float("nan")
        return float(grid.loc[contrast, cls])
    except Exception:
        return float("nan")


def _build_radii(agg: AggregateResult) -> list[float]:
    """Pack the 19 indicator magnitudes in the order defined by _LABELS.

    Order: MQI_HD, MQI_YR, TI_B, TI_R, TI_σ,
           W-S {T,I,B}, Wk-We {T,I,B}, D-N {T,I,B},
           SI_B, SI_R, SI_σ, UT-UB, UB-RB.

    All values returned non-negative (the radar uses magnitudes), with
    NaN replaced by 0.0 so the polygon still closes cleanly.
    """
    def safe(v) -> float:
        return float(v) if (v is not None and np.isfinite(v)) else 0.0

    grid = agg.MPI_coherence

    radii = [
        safe(agg.MQI_short_p90),     # 1. MQI_HD
        safe(agg.MQI_long_p90),      # 2. MQI_YR
        safe(agg.TI_B_p90),          # 3. TI_B (temporal bias MPI, p90)
        safe(agg.TI_R_p90),          # 4. TI_R
        safe(agg.TI_sigma_p90),      # 5. TI_σ
    ]
    # 6–14: gradients, grouped by contrast (W-S, Wk-We, D-N), each with
    # {traffic, industry, background} inside — matching GMD paper order.
    for contrast in ("seasonal", "week", "day"):
        for cls in ("traffic", "industry", "background"):
            radii.append(safe(_coh(grid, contrast, cls)))
    # 15–17: spatial MPIs (SI_B grouped with SI_R, SI_σ).
    # 18–19: spatial gradients (UT-UB, UB-RB).
    radii.extend([
        safe(abs(agg.SI_B)),         # 15. SI_B   (|SI_B|, signed → magnitude)
        safe(agg.SI_R),              # 16. SI_R
        safe(abs(agg.SI_sigma)),     # 17. SI_σ   (|SI_σ|)
        safe(agg.MPI_UT_UB),         # 18. UT-UB
        safe(agg.MPI_UB_RB),         # 19. UB-RB
    ])
    return radii


# ---------------------------------------------------------------------------
# Side panel (right-hand legend column) — shares style with target/scatter
# ---------------------------------------------------------------------------


def _u_of_rv_pct(p: UncertaintyParams) -> float:
    """Relative measurement uncertainty at RV (or LV), as a percentage."""
    if p.definition == "cen":
        return float(p.Urv) * 100.0
    return float(p.U_Ofix_LV_rel) * 100.0


def _reference_value(p: UncertaintyParams) -> float:
    """RV for CEN, LV for AAQD — the numerical reference concentration."""
    return float(p.RV) if p.definition == "cen" else float(p.LV)


def _fmt(v, decimals: int = 2) -> str:
    """Numeric scalar → string; 'NaN' if not finite; clean integer rendering."""
    try:
        fv = float(v)
    except (TypeError, ValueError):
        return str(v)
    if not np.isfinite(fv):
        return "NaN"
    if decimals == 0:
        return f"{int(fv)}" if fv == int(fv) else f"{fv:g}"
    return f"{fv:.{decimals}f}"


def _draw_side_panel(
    fig,
    agg: AggregateResult,
    pollutant: str,
    year: int,
    uncertainty_def: str,
    params_short: UncertaintyParams,
    params_long: UncertaintyParams,
):
    """Right-hand legend column: MQI summary, N stations, parameters, footer.

    The radar covers both short- and long-term indicators on the same
    polygon, so the panel shows BOTH parameter sets — short and long.
    """
    x = 0.72
    text_kw = dict(transform=fig.transFigure, fontsize=10, va="top", ha="left")
    head_kw = dict(transform=fig.transFigure, fontsize=11, va="top", ha="left",
                   fontweight="bold")
    y = 0.96
    line = 0.030

    # ---- MQI block (both terms, coloured by pass/fail) ----------------
    short_kw = {**text_kw, "color": _PASS if agg.MQO_short_pass else _FAIL}
    long_kw  = {**text_kw, "color": _PASS if agg.MQO_long_pass  else _FAIL}
    s_flag   = "Pass" if agg.MQO_short_pass else "Fail"
    l_flag   = "Pass" if agg.MQO_long_pass  else "Fail"
    fig.text(x, y, fr"MQI$_{{\rm HD}}$ = {_fmt(agg.MQI_short_p90)} ({s_flag})", **short_kw); y -= line
    fig.text(x, y, fr"MQI$_{{\rm YR}}$ = {_fmt(agg.MQI_long_p90)} ({l_flag})",  **long_kw);  y -= line
    fig.text(x, y, f"N stations = {agg.n_stations}", **text_kw); y -= line
    fig.text(x, y, f"Year = {year}",                  **text_kw); y -= line
    fig.text(x, y, f"Pollutant = {pollutant}",         **text_kw); y -= line * 1.4

    # ---- Uncertainty parameters block ---------------------------------
    fig.text(x, y, "Uncertainty",  **head_kw); y -= line
    fig.text(x, y, "Parameters",   **head_kw); y -= line * 1.05
    udef = uncertainty_def.lower()
    if udef == "cen":
        rv_s, upc_s = _reference_value(params_short), _u_of_rv_pct(params_short)
        rv_l, upc_l = _reference_value(params_long),  _u_of_rv_pct(params_long)
        # short subscripts
        fig.text(x, y, fr"α$_{{\rm short}}$ = {_fmt(params_short.alpha, 2)}",      **text_kw); y -= line
        fig.text(x, y, fr"β$_{{\rm short}}$ = {_fmt(params_short.beta, 2)}",       **text_kw); y -= line
        fig.text(x, y, fr"RV$_{{\rm short}}$ = {_fmt(rv_s, 0)}",                   **text_kw); y -= line
        fig.text(x, y, fr"U$_{{\rm Or}}$(RV$_{{\rm short}}$) = {_fmt(upc_s, 0)}%", **text_kw); y -= line * 1.1
        # long subscripts
        fig.text(x, y, fr"α$_{{\rm long}}$ = {_fmt(params_long.alpha, 2)}",        **text_kw); y -= line
        fig.text(x, y, fr"β$_{{\rm long}}$ = {_fmt(params_long.beta, 2)}",         **text_kw); y -= line
        fig.text(x, y, fr"RV$_{{\rm long}}$ = {_fmt(rv_l, 0)}",                    **text_kw); y -= line
        fig.text(x, y, fr"U$_{{\rm Or}}$(RV$_{{\rm long}}$) = {_fmt(upc_l, 0)}%",  **text_kw); y -= line
    else:
        # AAQD: show β, LV, U_φ, U_Of(LV)/LV for both short and long.
        lv_s, upc_s = _reference_value(params_short), _u_of_rv_pct(params_short)
        lv_l, upc_l = _reference_value(params_long),  _u_of_rv_pct(params_long)
        fig.text(x, y, fr"β$_{{\rm short}}$ = {_fmt(params_short.beta, 2)}",       **text_kw); y -= line
        fig.text(x, y, fr"LV$_{{\rm short}}$ = {_fmt(lv_s, 0)}",                   **text_kw); y -= line
        fig.text(x, y, fr"U$_φ$ = {_fmt(params_short.U_phi, 2)}",                  **text_kw); y -= line
        fig.text(x, y, fr"U$_{{\rm Of}}$(LV)/LV = {_fmt(upc_s, 0)}%",              **text_kw); y -= line * 1.1
        fig.text(x, y, fr"β$_{{\rm long}}$ = {_fmt(params_long.beta, 2)}",         **text_kw); y -= line
        fig.text(x, y, fr"LV$_{{\rm long}}$ = {_fmt(lv_l, 0)}",                    **text_kw); y -= line
        fig.text(x, y, fr"U$_φ$ = {_fmt(params_long.U_phi, 2)}",                   **text_kw); y -= line
        fig.text(x, y, fr"U$_{{\rm Of}}$(LV)/LV = {_fmt(upc_l, 0)}%",              **text_kw); y -= line
    y -= line * 0.4

    # ---- Footer --------------------------------------------------------
    fig.text(x, y, "Uncertainty definition", **head_kw); y -= line * 1.05
    fig.text(x, y, uncertainty_def.upper(), **text_kw)


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------


def plot_radar(
    per_station: List[PerStationResult],
    agg: AggregateResult,
    pollutant: str,
    year: int,
    uncertainty_def: str,
    params_short: UncertaintyParams,
    params_long: UncertaintyParams,
):
    """Render the 18-axis radar diagram (GMD 18 4231 2025 layout).

    Parameters
    ----------
    per_station : list of PerStationResult
        Currently unused at the radar level (everything is aggregated in
        ``agg``); the argument is kept for signature symmetry with the
        other plot functions.
    agg : AggregateResult
        All p90s, SI_*, MPI_UT_UB / MPI_UB_RB and the 3×3 coherence grid.
    params_short, params_long : UncertaintyParams
        Full short- and long-term uncertainty parameter rows. Both are
        rendered in the side panel.
    """
    # Defensive guard: legacy callers used to pass two scalar β values.
    if not (isinstance(params_short, UncertaintyParams)
            and isinstance(params_long, UncertaintyParams)):
        raise TypeError(
            "plot_radar now expects two UncertaintyParams objects as its "
            f"6th and 7th arguments (got {type(params_short).__name__} and "
            f"{type(params_long).__name__}). Update the call site to pass "
            "params_short and params_long instead of their .beta values."
        )

    radii = _build_radii(agg)
    n = len(_LABELS)
    angles = np.linspace(0, 2 * np.pi, n, endpoint=False)
    # Rotate so that MQI_HD sits at the top (12 o'clock), going clockwise
    # (matches the GMD figures).
    angles = (np.pi / 2 - angles) % (2 * np.pi)

    angles_closed = np.concatenate([angles, [angles[0]]])
    radii_closed = np.array(radii + [radii[0]], dtype=float)

    fig = plt.figure(figsize=(11.0, 8.0))
    # Polar axes occupy the left ~65 % of the canvas; the side panel uses
    # the remaining ~30 % (mirroring target.py / scatter.py).
    ax = fig.add_axes([0.04, 0.06, 0.62, 0.88], polar=True)

    # ---- MPC-fulfilment disc (|indicator| ≤ 1) -------------------------
    theta = np.linspace(0, 2 * np.pi, 360)
    ax.fill_between(theta, 0, 1, color=_DISC_FILL, alpha=0.8, zorder=0)
    ax.plot(theta, np.ones_like(theta),
            color=_DISC_EDGE, linewidth=1.2, zorder=1)

    # ---- Indicator polygon --------------------------------------------
    ax.plot(angles_closed, radii_closed,
            color=_MQOR_BLUE, linewidth=1.6, zorder=3)
    ax.fill(angles_closed, radii_closed,
            color=_MQOR_BLUE, alpha=0.22, zorder=2)
    # Dots at each indicator
    ax.scatter(angles, radii, s=24, color=_MQOR_BLUE,
               edgecolor=_MQOR_BLUE, zorder=4)

    # ---- Axis cosmetics ------------------------------------------------
    ax.set_xticks(angles)
    ax.set_xticklabels(_LABELS, fontsize=9)
    ax.tick_params(axis="x", pad=10)

    # Outer limit: comfortably above the largest indicator, minimum 1.3.
    finite = [r for r in radii if np.isfinite(r) and r > 0]
    rmax = max(1.3, 1.10 * (max(finite) if finite else 0.0))
    ax.set_ylim(0, rmax)
    ax.set_yticks([0.5, 1.0])
    ax.set_yticklabels(["0.5", "1.0"], fontsize=8, color="#555555")
    ax.set_rlabel_position(90)  # radial-axis labels along the vertical
    ax.grid(color="#dddddd", linewidth=0.8)

    # ---- Side panel ---------------------------------------------------
    _draw_side_panel(fig, agg, pollutant, year, uncertainty_def,
                     params_short, params_long)

    return fig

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


_PL_LABELS = [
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


def _pl_coh(grid, contrast, cls):
    try:
        if cls not in grid.columns or contrast not in grid.index:
            return float("nan")
        return float(grid.loc[contrast, cls])
    except Exception:
        return float("nan")


def _pl_build_radii(agg: AggregateResult) -> list[float]:
    """Same ordering and quantities as the matplotlib _pl_build_radii."""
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
            radii.append(safe(_pl_coh(grid, contrast, cls)))
    radii.extend([
        safe(abs(agg.SI_B)),
        safe(agg.SI_R),
        safe(abs(agg.SI_sigma)),
        safe(agg.MPI_UT_UB),
        safe(agg.MPI_UB_RB),
    ])
    return radii


def _pl_fmt(v, decimals: int = 2) -> str:
    """Match matplotlib _pl_fmt exactly."""
    try:
        fv = float(v)
    except (TypeError, ValueError):
        return str(v)
    if not np.isfinite(fv):
        return "NaN"
    if decimals == 0:
        return f"{int(fv)}" if fv == int(fv) else f"{fv:g}"
    return f"{fv:.{decimals}f}"


def plot_radar_plotly(
    per_station: List[PerStationResult],
    agg: AggregateResult,
    pollutant: str,
    year: int,
    uncertainty_def: str,
    params_short: UncertaintyParams,
    params_long: UncertaintyParams,
):
    """19-axis radar matching the matplotlib version one-to-one."""
    if go is None:
        raise RuntimeError("plotly is not installed")
    radii = _pl_build_radii(agg)
    labels = list(_PL_LABELS)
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
        line=dict(color=_PL_MQOR_BLUE, width=1.6),
        fill="toself",
        fillcolor="rgba(79, 128, 200, 0.22)",
        hoverinfo="skip", showlegend=False,
    ))
    fig.add_trace(go.Scatterpolar(
        r=radii, theta=angles_deg,
        mode="markers",
        marker=dict(color=_PL_MQOR_BLUE, size=5),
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

    _pl_add_side_panel(fig, agg, pollutant, year, uncertainty_def,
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


def _pl_add_side_panel(fig, agg, pollutant, year, uncertainty_def,
                    params_short, params_long):
    """Right-hand annotations — mirrors matplotlib _draw_side_panel."""
    short_pass = bool(agg.MQO_short_pass)
    long_pass  = bool(agg.MQO_long_pass)
    short_colour = _PL_PASS_GREEN if short_pass else _PL_FAIL_RED
    long_colour  = _PL_PASS_GREEN if long_pass  else _PL_FAIL_RED

    # Each entry is (text, font_size_hint, is_header).
    # Empty-string entries become vertical gaps in the layout.
    entries: list[tuple[str, int, bool]] = []
    entries.append((
        f"<span style='color:{short_colour}'>"
        f"MQI<sub>HD</sub> = {_pl_fmt(agg.MQI_short_p90)} "
        f"({'Pass' if short_pass else 'Fail'})</span>", 11, False,
    ))
    entries.append((
        f"<span style='color:{long_colour}'>"
        f"MQI<sub>YR</sub> = {_pl_fmt(agg.MQI_long_p90)} "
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
            (f"α<sub>short</sub> = {_pl_fmt(params_short.alpha)}", 11, False),
            (f"β<sub>short</sub> = {_pl_fmt(params_short.beta)}",  11, False),
            (f"RV<sub>short</sub> = {_pl_fmt(rv_s, 0)}",           11, False),
            (f"U<sub>Or</sub>(RV<sub>short</sub>) = {_pl_fmt(upc_s, 0)}%", 11, False),
            (f"α<sub>long</sub> = {_pl_fmt(params_long.alpha)}",   11, False),
            (f"β<sub>long</sub> = {_pl_fmt(params_long.beta)}",    11, False),
            (f"RV<sub>long</sub> = {_pl_fmt(rv_l, 0)}",            11, False),
            (f"U<sub>Or</sub>(RV<sub>long</sub>) = {_pl_fmt(upc_l, 0)}%",  11, False),
        ]
    else:
        lv_s, upc_s = float(params_short.LV), float(params_short.U_Ofix_LV_rel) * 100.0
        lv_l, upc_l = float(params_long.LV),  float(params_long.U_Ofix_LV_rel)  * 100.0
        entries += [
            (f"β<sub>short</sub> = {_pl_fmt(params_short.beta)}",  11, False),
            (f"LV<sub>short</sub> = {_pl_fmt(lv_s, 0)}",           11, False),
            (f"U<sub>φ</sub> = {_pl_fmt(params_short.U_phi)}",     11, False),
            (f"U<sub>Of</sub>(LV)/LV = {_pl_fmt(upc_s, 0)}%",      11, False),
            (f"β<sub>long</sub> = {_pl_fmt(params_long.beta)}",    11, False),
            (f"LV<sub>long</sub> = {_pl_fmt(lv_l, 0)}",            11, False),
            (f"U<sub>φ</sub> = {_pl_fmt(params_long.U_phi)}",      11, False),
            (f"U<sub>Of</sub>(LV)/LV = {_pl_fmt(upc_l, 0)}%",      11, False),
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
