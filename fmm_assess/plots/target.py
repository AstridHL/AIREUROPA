"""
Target plot (Tech Spec §9.2; Guidance Document §3.6.2, Fig. 3).

Layout matches the mqor R reference (``plot_mqi_scatter()`` short-term
variant). One dot per station inside a fixed [-2, 2] × [-2, 2] square:

  y = BIAS / D_short                (signed; TI_B)
  x = ±CRMSE / D_short, sign per Eq. 9:
        TI_R ≥ TI_SD →  negative x  ("R-dominates", left)
        TI_SD ≥ TI_R →  positive x  ("σ-dominates", right)

The grey unit disc marks the MQO-fulfilment zone (|TI| ≤ 1).
Quadrant labels at the four cardinal endpoints, right-hand legend
column with MQI numbers, uncertainty parameters, and aggregate
complementary indicators.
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


# Match the FAIRMODE house-style: a single sky blue, no per-type colouring.
# (Per-station type is more diagnostic in fmm_assess runs than in the mqor
# demo, but the reference layout this plot mirrors uses a single colour.
# Switch to per-type colouring by setting _COLOUR_BY_TYPE = True below.)
_COLOUR_BY_TYPE = False

_TYPE_COLOURS = {
    "background": "#1f77b4",
    "traffic":    "#d62728",
    "industrial": "#ff7f0e",
}

_MQOR_BLUE = "#4f80c8"


def _signed_x(s: PerStationResult) -> float:
    """Return TI_CRMSE with the mqor sign convention.

    Sign is positive when σ-dominates the correlation contribution
    (i.e. |σ_M − σ_O| ≥ √(2·σ_O·σ_M·(1−R))), negative otherwise.
    """
    crmse_n = s.CRMSE / s.D_short
    if (np.isfinite(s.sigma_O) and np.isfinite(s.sigma_M)
            and np.isfinite(s.R) and s.sigma_O > 0 and s.sigma_M > 0
            and s.R < 1.0):
        ratio_num = abs(s.sigma_M - s.sigma_O)
        ratio_den = np.sqrt(2.0 * s.sigma_O * s.sigma_M * (1.0 - s.R))
        if ratio_den > 0:
            return crmse_n if (ratio_num / ratio_den) >= 1.0 else -crmse_n
    return crmse_n


def _u_of_rv_pct(p: UncertaintyParams) -> float:
    """Relative measurement uncertainty at RV (or LV), as a percentage.

    For CEN this is the ``Urv`` column (already a fraction).
    For AAQD this is ``U_Ofix_LV_rel`` (the relative uncertainty at LV).
    """
    if p.definition == "cen":
        return float(p.Urv) * 100.0
    return float(p.U_Ofix_LV_rel) * 100.0


def _reference_value(p: UncertaintyParams) -> float:
    """RV for CEN, LV for AAQD — the numerical reference concentration."""
    return float(p.RV) if p.definition == "cen" else float(p.LV)


def plot_target(
    per_station: List[PerStationResult],
    agg: AggregateResult,
    pollutant: str,
    year: int,
    uncertainty_def: str,
    params_short: UncertaintyParams,
):
    """Render the target diagram.

    Parameters
    ----------
    per_station : list of PerStationResult
        One entry per station with all paired-stats fields populated.
    agg : AggregateResult
        Run-level p90s and pass flags.
    pollutant, year, uncertainty_def : str / int / str
        Run metadata; rendered in the side panel.
    params_short : UncertaintyParams
        The full short-term uncertainty parameter row. The side panel
        renders α, β, RV, U_Or(RV) (CEN) or β, LV, U_φ, U_Of(LV)/LV (AAQD).
    """
    # Defensive guard: if a caller is still on the old signature (which
    # passed ``params_short.beta`` — a float — instead of the full object),
    # raise a clear error rather than fall through to a cryptic
    # AttributeError or TypeError deep inside the side-panel code.
    if not isinstance(params_short, UncertaintyParams):
        raise TypeError(
            "plot_target now expects the full UncertaintyParams object as "
            f"its 6th argument (got {type(params_short).__name__}). "
            "Update the call site to pass params_short instead of "
            "params_short.beta."
        )
    # Wider canvas to make room for the right-hand legend column.
    fig, ax = plt.subplots(figsize=(10.5, 7.5))
    fig.subplots_adjust(left=0.07, right=0.70, top=0.94, bottom=0.10)

    # ---- Plot region: fixed [-2, 2] square, equal aspect ---------------
    LIM = 2.0
    ax.set_xlim(-LIM, LIM)
    ax.set_ylim(-LIM, LIM)
    ax.set_aspect("equal", adjustable="box")

    # Subtle white-on-light-grey grid behind the disc.
    ax.set_facecolor("white")
    ax.grid(True, color="#e6e6e6", linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)

    # ---- Unit disc (MQO-fulfilment zone) -------------------------------
    theta = np.linspace(0, 2 * np.pi, 360)
    ax.fill(np.cos(theta), np.sin(theta),
            color="#ececec", edgecolor="black", linewidth=1.2, zorder=1)

    # ---- Axes (thick black cross at x=0, y=0) --------------------------
    ax.axhline(0, color="black", linewidth=1.1, zorder=2)
    ax.axvline(0, color="black", linewidth=1.1, zorder=2)

    # ---- Quadrant labels at the four cardinal endpoints ---------------
    # Top:    TI_B ≥ 0   Bottom: TI_B ≤ 0
    # Left:   TI_R ≥ TI_SD   Right: TI_SD ≥ TI_R
    label_kwargs = dict(fontsize=10, color="black", zorder=5)
    ax.text(0.05, LIM - 0.10, r"TI$_{\rm B} \geq 0$",
            ha="left",  va="top",    **label_kwargs)
    ax.text(0.05, -LIM + 0.10, r"TI$_{\rm B} \leq 0$",
            ha="left",  va="bottom", **label_kwargs)
    ax.text(-LIM + 0.05, 0.10, r"TI$_{\rm R} \geq$ TI$_{\rm SD}$",
            ha="left",  va="bottom", **label_kwargs)
    ax.text(LIM - 0.05, 0.10, r"TI$_{\rm SD} \geq$ TI$_{\rm R}$",
            ha="right", va="bottom", **label_kwargs)

    # ---- Per-station dots ----------------------------------------------
    plotted_handles: dict = {}
    for s in per_station:
        if not np.isfinite(s.D_short) or s.D_short <= 0:
            continue
        bias_n = s.BIAS / s.D_short
        x = _signed_x(s)
        if not (np.isfinite(bias_n) and np.isfinite(x)):
            continue
        # Clip dots to the [-2, 2] square so they remain visible;
        # off-scale stations are rare but happen with very bad runs.
        x_p = float(np.clip(x, -LIM, LIM))
        y_p = float(np.clip(bias_n, -LIM, LIM))

        if _COLOUR_BY_TYPE:
            colour = _TYPE_COLOURS.get(s.station_type, _MQOR_BLUE)
            label = s.station_type
        else:
            colour = _MQOR_BLUE
            label = None

        h = ax.plot(x_p, y_p, marker="o", linestyle="", markersize=7,
                    markeredgecolor=colour, markerfacecolor=colour,
                    alpha=0.85, zorder=4,
                    label=(label if (label and label not in plotted_handles) else None))[0]
        if label and label not in plotted_handles:
            plotted_handles[label] = h

    # ---- Axis labels (no top title; metadata lives in the side panel) --
    ax.set_xlabel(r"TI$_{\rm CRMSE}$", fontsize=12)
    ax.set_ylabel(r"TI$_{\rm BIAS}$",  fontsize=12)
    ax.set_xticks([-2, -1, 0, 1, 2])
    ax.set_yticks([-2, -1, 0, 1, 2])
    for spine in ax.spines.values():
        spine.set_visible(False)

    if _COLOUR_BY_TYPE and plotted_handles:
        ax.legend(handles=list(plotted_handles.values()),
                  labels=list(plotted_handles.keys()),
                  loc="lower left", fontsize=9, frameon=False)

    # ---- Right-hand legend column --------------------------------------
    _draw_side_panel(fig, agg, pollutant, year, uncertainty_def, params_short)

    return fig


def _draw_side_panel(
    fig,
    agg: AggregateResult,
    pollutant: str,
    year: int,
    uncertainty_def: str,
    params_short: UncertaintyParams,
):
    """Render the right-hand legend column matching the mqor layout."""
    # All text is placed in figure coordinates so it survives any axes resize.
    # The plot area occupies left=0.07..right=0.70; the panel sits in 0.72..0.99.
    x = 0.72
    text_kw = dict(transform=fig.transFigure, fontsize=10, va="top", ha="left")
    head_kw = dict(transform=fig.transFigure, fontsize=11, va="top", ha="left",
                   fontweight="bold")

    y = 0.92
    line = 0.034

    # ---- MQI block --------------------------------------------------
    # Colour MQI lines green if MQO is met (MQI <= 1) and red otherwise —
    # the pass flag is computed once in indicators.aggregate() and lives
    # on AggregateResult.
    _PASS, _FAIL = "#188a3c", "#c62828"
    short_kw = {**text_kw, "color": _PASS if agg.MQO_short_pass else _FAIL}
    long_kw  = {**text_kw, "color": _PASS if agg.MQO_long_pass  else _FAIL}
    fig.text(x, y, _mqi_line("short", agg.MQI_short_p90, agg.MQO_short_pass), **short_kw); y -= line
    fig.text(x, y, _mqi_line("long",  agg.MQI_long_p90,  agg.MQO_long_pass),  **long_kw);  y -= line
    fig.text(x, y, f"Year = {year}",          **text_kw); y -= line
    fig.text(x, y, f"Pollutant = {pollutant}", **text_kw); y -= line * 1.4

    # ---- Uncertainty parameters block -------------------------------
    fig.text(x, y, "Uncertainty",  **head_kw); y -= line
    fig.text(x, y, "Parameters",   **head_kw); y -= line * 1.05
    udef = uncertainty_def.lower()
    if udef == "cen":
        # α, β, RV, U_Or(RV)
        rv  = _reference_value(params_short)
        upc = _u_of_rv_pct(params_short)
        fig.text(x, y, fr"α$_{{\rm short}}$ = {_fmt(params_short.alpha, 2)}",  **text_kw); y -= line
        fig.text(x, y, fr"β$_{{\rm short}}$ = {_fmt(params_short.beta, 2)}",   **text_kw); y -= line
        fig.text(x, y, fr"RV$_{{\rm short}}$ = {_fmt(rv, 0)}",                 **text_kw); y -= line
        fig.text(x, y, fr"U$_{{\rm Or}}$(RV$_{{\rm short}}$) = {_fmt(upc, 0)}%", **text_kw); y -= line
    else:
        # AAQD: β, LV, U_φ, U_Of(LV)/LV
        lv  = _reference_value(params_short)
        upc = _u_of_rv_pct(params_short)
        fig.text(x, y, fr"β$_{{\rm short}}$ = {_fmt(params_short.beta, 2)}",   **text_kw); y -= line
        fig.text(x, y, fr"LV$_{{\rm short}}$ = {_fmt(lv, 0)}",                 **text_kw); y -= line
        fig.text(x, y, fr"U$_φ$ = {_fmt(params_short.U_phi, 2)}",              **text_kw); y -= line
        fig.text(x, y, fr"U$_{{\rm Of}}$(LV)/LV = {_fmt(upc, 0)}%",            **text_kw); y -= line
    y -= line * 0.4

    # ---- Complementary indicators block ----------------------------
    fig.text(x, y, "Complementary",   **head_kw); y -= line
    fig.text(x, y, "Indicators",      **head_kw); y -= line * 1.05
    fig.text(x, y, fr"TI$_{{\rm B}}$ = {_fmt(agg.TI_B_p90)}",     **text_kw); y -= line
    fig.text(x, y, fr"TI$_{{\rm R}}$ = {_fmt(agg.TI_R_p90)}",     **text_kw); y -= line
    fig.text(x, y, fr"TI$_{{\rm SD}}$ = {_fmt(agg.TI_sigma_p90)}", **text_kw); y -= line * 1.4

    # ---- Footer ----------------------------------------------------
    fig.text(x, y, "Uncertainty definition", **head_kw); y -= line * 1.05
    fig.text(x, y, uncertainty_def.upper(), **text_kw)


def _mqi_line(label: str, value: float, passed: bool) -> str:
    flag = "Pass" if passed else "Fail"
    return fr"MQI$_{{\rm {label},90th}}$ = {_fmt(value)} ({flag})"


def _fmt(v, decimals: int = 2) -> str:
    """Pretty-format a numeric scalar; return 'NaN' if not finite.

    Coerces via ``float()`` first, which means:
      * a real float / int → formatted to the requested decimals;
      * NaN / inf → the literal string 'NaN';
      * anything non-numeric → a clear ``TypeError`` from ``float()``
        (rather than the cryptic "unsupported format string passed
        to <class>.__format__" that bare ``f"{x:g}"`` would raise).
    """
    try:
        fv = float(v)
    except (TypeError, ValueError):
        return str(v)
    if not np.isfinite(fv):
        return "NaN"
    if decimals == 0:
        # Drop the trailing '.0' for clean integer-looking values like 'LV = 45'.
        return f"{fv:g}" if fv != int(fv) else f"{int(fv)}"
    return f"{fv:.{decimals}f}"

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


def _pl_fmt(v, dp: int = 2) -> str:
    try:
        fv = float(v)
    except (TypeError, ValueError):
        return str(v)
    if not np.isfinite(fv):
        return "NaN"
    if dp == 0:
        return f"{int(fv)}" if fv == int(fv) else f"{fv:g}"
    return f"{fv:.{dp}f}"


def plot_target_plotly(
    per_station: List[PerStationResult],
    agg: AggregateResult,
    pollutant: str,
    year: int,
    uncertainty_def: str,
    params_short: UncertaintyParams,
):
    """Short-term Target diagram: TI_CRMSE on x, TI_BIAS on y, |MQI|=1 disc."""
    if go is None:
        raise RuntimeError("plotly is not installed")
    fig = go.Figure()

    # Unit MQO-fulfilment disc.
    theta = np.linspace(0, 2 * np.pi, 200)
    fig.add_trace(go.Scatter(
        x=np.cos(theta), y=np.sin(theta),
        mode="lines", line=dict(color=_PL_DISC_EDGE, width=1.5),
        fill="toself", fillcolor=_PL_DISC_FILL,
        hoverinfo="skip", showlegend=False,
    ))

    # Per-station target points: TI_CRMSE_x (signed) on x, TI_B on y.
    # NB: use the same `_signed_x` helper as the matplotlib version above,
    # so the sign convention (|σ_M − σ_O| vs √(2·σ_O·σ_M·(1−R))) is
    # identical and the two backends produce points at identical positions.
    xs, ys, codes, mqis = [], [], [], []
    for s in per_station:
        if not (np.isfinite(s.MQI_short) and np.isfinite(s.TI_B)
                and np.isfinite(s.D_short) and s.D_short > 0):
            continue
        xs.append(_signed_x(s))
        ys.append(float(s.TI_B))
        codes.append(s.station)
        mqis.append(float(s.MQI_short))

    fig.add_trace(go.Scatter(
        x=xs, y=ys, mode="markers",
        marker=dict(color=_PL_MQOR_BLUE, size=9, line=dict(color=_PL_MQOR_BLUE, width=0)),
        customdata=np.array([codes, mqis], dtype=object).T,
        hovertemplate=(
            "<b>%{customdata[0]}</b><br>"
            "TI_CRMSE: %{x:.3f}<br>"
            "TI_B: %{y:.3f}<br>"
            "MQI_short: %{customdata[1]:.3f}<extra></extra>"
        ),
        showlegend=False,
    ))

    # Quadrant labels — placed on the axes near the outer frame, matching
    # the matplotlib reference. Top/bottom labels sit centred on the y-axis
    # near y=±1.85. The two side labels ("TI_R ≥ TI_SD" and "TI_SD ≥ TI_R")
    # are nudged slightly upwards (y=+0.15) so they read as being inside
    # the upper half-plane — as in the PNG — and pulled in from x=±1.80
    # (rather than ±1.85) so there's a small breathing-space margin from
    # the outer frame.
    for x, y, txt, align in [
        ( 0.00,  1.85, "TI<sub>B</sub> ≥ 0",                  "center"),
        ( 0.00, -1.85, "TI<sub>B</sub> ≤ 0",                  "center"),
        ( 1.80,  0.15, "TI<sub>SD</sub> ≥ TI<sub>R</sub>",    "right"),
        (-1.80,  0.15, "TI<sub>R</sub> ≥ TI<sub>SD</sub>",    "left"),
    ]:
        fig.add_annotation(x=x, y=y, text=txt, showarrow=False,
                           font=dict(size=11), xanchor=align)

    # Axes — match the matplotlib reference: ticks at integer steps, black
    # rectangular frame around the plot area, axis-cross lines at x=0/y=0,
    # no inner gridlines.
    fig.update_xaxes(range=[-2, 2], zeroline=True, zerolinecolor="black",
                     zerolinewidth=1.0,
                     showgrid=False,
                     tick0=-2, dtick=1,
                     showline=True, linecolor="black", linewidth=1.0,
                     mirror=True,
                     title="TI<sub>CRMSE</sub>", title_standoff=10,
                     scaleanchor="y", scaleratio=1)
    fig.update_yaxes(range=[-2, 2], zeroline=True, zerolinecolor="black",
                     zerolinewidth=1.0,
                     showgrid=False,
                     tick0=-2, dtick=1,
                     showline=True, linecolor="black", linewidth=1.0,
                     mirror=True,
                     title="TI<sub>BIAS</sub>", title_standoff=10)

    # Right-hand side-panel content as figure annotations.
    _pl_add_side_panel(fig, agg, pollutant, year, uncertainty_def, params_short)

    fig.update_layout(
        width=1000, height=720,
        **_PL_LAYOUT_DEFAULTS,
    )
    return fig


def _pl_add_side_panel(fig, agg, pollutant, year, uncertainty_def, params_short):
    """Right-hand legend annotations, mirroring the matplotlib side panel."""
    short_pass = bool(agg.MQO_short_pass)
    long_pass  = bool(agg.MQO_long_pass)
    short_colour = _PL_PASS_GREEN if short_pass else _PL_FAIL_RED
    long_colour  = _PL_PASS_GREEN if long_pass  else _PL_FAIL_RED

    lines: list[tuple[str, str]] = [
        (f"<span style='color:{short_colour}'>"
         f"MQI<sub>short, 90th</sub> = {_pl_fmt(agg.MQI_short_p90)} "
         f"({'Pass' if short_pass else 'Fail'})</span>", "#000"),
        (f"<span style='color:{long_colour}'>"
         f"MQI<sub>long, 90th</sub> = {_pl_fmt(agg.MQI_long_p90)} "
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
            (f"α<sub>short</sub> = {_pl_fmt(params_short.alpha)}", "#000"),
            (f"β<sub>short</sub> = {_pl_fmt(params_short.beta)}",  "#000"),
            (f"RV<sub>short</sub> = {_pl_fmt(rv, 0)}",             "#000"),
            (f"U<sub>Or</sub>(RV<sub>short</sub>) = {_pl_fmt(upc, 0)}%", "#000"),
        ]
    else:
        lv  = float(params_short.LV)
        upc = float(params_short.U_Ofix_LV_rel) * 100.0
        lines += [
            (f"β<sub>short</sub> = {_pl_fmt(params_short.beta)}",  "#000"),
            (f"LV<sub>short</sub> = {_pl_fmt(lv, 0)}",             "#000"),
            (f"U<sub>φ</sub> = {_pl_fmt(params_short.U_phi)}",     "#000"),
            (f"U<sub>Of</sub>(LV)/LV = {_pl_fmt(upc, 0)}%",        "#000"),
        ]
    lines += [
        ("", "#000"),
        ("<b>Complementary Indicators</b>", "#000"),
        (f"TI<sub>B</sub> = {_pl_fmt(agg.TI_B_p90)}",     "#000"),
        (f"TI<sub>R</sub> = {_pl_fmt(agg.TI_R_p90)}",     "#000"),
        (f"TI<sub>SD</sub> = {_pl_fmt(agg.TI_sigma_p90)}", "#000"),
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
