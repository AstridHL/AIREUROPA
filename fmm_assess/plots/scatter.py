"""
Scatter plot (Tech Spec §9.4; Guidance Document §3.6.1, Fig. 2).

Layout matches the mqor R reference (``plot_mqi_scatter()`` long-term
variant). One dot per station:

  x = annual observed mean (Ō)
  y = annual modelled mean (M̄)

A black 1:1 line through the origin marks perfect agreement. A light-
blue acceptance corridor — bounded by curved blue edges — shows the
MQO-fulfilment zone:

  O − sqrt(1+β²)·U(O)  ≤  M  ≤  O + sqrt(1+β²)·U(O)

Stations inside the corridor satisfy MQI_long ≤ 1. The right-hand
legend column lists MQI_long, the long-term uncertainty parameters
(α, β, RV, U_Or(RV) for CEN; β, LV, U_φ, U_Of(LV)/LV for AAQD),
and the four spatial indicators SI_RMSE, SI_B, SI_R, SI_SD.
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

from fmm_assess.indicators import AggregateResult, PerStationResult, _stringency
from fmm_assess.uncertainty import UncertaintyParams, U_of_O


# Style constants — kept consistent with target.py.
_MQOR_BLUE        = "#4f80c8"
_MQOR_BAND_FILL   = "#dde6f5"   # very light blue corridor fill
_MQOR_BAND_EDGE   = "#4f80c8"   # blue edges
_PASS, _FAIL      = "#188a3c", "#c62828"

# Per-station-type colouring is off by default — mqor reference uses one colour.
_COLOUR_BY_TYPE = False

_TYPE_COLOURS = {
    "background": "#1f77b4",
    "traffic":    "#d62728",
    "industrial": "#ff7f0e",
}


def _u_of_rv_pct(p: UncertaintyParams) -> float:
    """Relative measurement uncertainty at RV (or LV), as a percentage."""
    if p.definition == "cen":
        return float(p.Urv) * 100.0
    return float(p.U_Ofix_LV_rel) * 100.0


def _reference_value(p: UncertaintyParams) -> float:
    """RV for CEN, LV for AAQD."""
    return float(p.RV) if p.definition == "cen" else float(p.LV)


def plot_scatter(
    per_station: List[PerStationResult],
    agg: AggregateResult,
    params_long: UncertaintyParams,
    pollutant: str,
    year: int,
    uncertainty_def: str,
):
    """Render the long-term observed-vs-modelled scatter diagram.

    Parameters
    ----------
    per_station : list of PerStationResult
        Annual obs and model means live on ``O_bar`` / ``M_bar``.
    agg : AggregateResult
        Used for MQI_long p90, pass flag, and the four SI_* indicators
        rendered in the right-hand panel.
    params_long : UncertaintyParams
        The long-term row that drives the acceptance band U(O) curve.
    """
    # Defensive guard: the previous signature accepted a float (β only).
    if not isinstance(params_long, UncertaintyParams):
        raise TypeError(
            "plot_scatter now expects the full UncertaintyParams object as "
            f"its 3rd argument (got {type(params_long).__name__}). "
            "Update the call site to pass params_long instead of "
            "params_long.beta."
        )

    fig, ax = plt.subplots(figsize=(10.5, 7.5))
    fig.subplots_adjust(left=0.08, right=0.70, top=0.94, bottom=0.10)

    obs_means = np.array([s.O_bar for s in per_station], dtype=float)
    mod_means = np.array([s.M_bar for s in per_station], dtype=float)
    finite = ~(np.isnan(obs_means) | np.isnan(mod_means))
    if finite.sum() == 0:
        ax.text(0.5, 0.5, "No paired data", transform=ax.transAxes,
                ha="center", va="center")
        return fig

    # ---- Plot range: start at 0, fit to data with ~10 % margin ----------
    omax = float(np.nanmax(obs_means[finite]))
    mmax = float(np.nanmax(mod_means[finite]))
    plot_max = max(omax, mmax) * 1.15
    if plot_max <= 0 or not np.isfinite(plot_max):
        plot_max = 1.0

    # Background style.
    ax.set_facecolor("white")
    ax.grid(True, color="#e6e6e6", linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)

    # ---- Acceptance corridor: light-blue fill + blue edge curves --------
    o_grid = np.linspace(0, plot_max, 300)
    u = U_of_O(o_grid, params_long)
    half_width = _stringency(params_long.beta) * u
    lower = o_grid - half_width
    upper = o_grid + half_width
    ax.fill_between(o_grid, lower, upper,
                    color=_MQOR_BAND_FILL, alpha=0.55, zorder=1,
                    edgecolor="none")
    ax.plot(o_grid, lower, color=_MQOR_BAND_EDGE, linewidth=1.3, zorder=2)
    ax.plot(o_grid, upper, color=_MQOR_BAND_EDGE, linewidth=1.3, zorder=2)

    # ---- 1:1 line through origin ---------------------------------------
    ax.plot([0, plot_max], [0, plot_max],
            color="black", linewidth=1.1, zorder=3)

    # ---- Per-station dots ----------------------------------------------
    plotted_handles: dict = {}
    for s in per_station:
        if not (np.isfinite(s.O_bar) and np.isfinite(s.M_bar)):
            continue
        if _COLOUR_BY_TYPE:
            colour = _TYPE_COLOURS.get(s.station_type, _MQOR_BLUE)
            label = s.station_type
        else:
            colour = _MQOR_BLUE
            label = None
        h = ax.plot(s.O_bar, s.M_bar, marker="o", linestyle="", markersize=8,
                    markeredgecolor=colour, markerfacecolor=colour,
                    alpha=0.85, zorder=4,
                    label=(label if (label and label not in plotted_handles) else None))[0]
        if label and label not in plotted_handles:
            plotted_handles[label] = h

    # ---- Axes ----------------------------------------------------------
    ax.set_xlim(0, plot_max)
    ax.set_ylim(0, plot_max)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("observed concentrations", fontsize=13)
    ax.set_ylabel("modelled concentrations", fontsize=13)
    for spine in ax.spines.values():
        spine.set_visible(False)

    if _COLOUR_BY_TYPE and plotted_handles:
        ax.legend(handles=list(plotted_handles.values()),
                  labels=list(plotted_handles.keys()),
                  loc="lower right", fontsize=9, frameon=False)

    # ---- Right-hand legend column --------------------------------------
    _draw_side_panel(fig, agg, pollutant, year, uncertainty_def, params_long)

    return fig


def _draw_side_panel(
    fig,
    agg: AggregateResult,
    pollutant: str,
    year: int,
    uncertainty_def: str,
    params_long: UncertaintyParams,
):
    """Right-hand legend column (mirrors target.py's panel for long-term)."""
    x = 0.72
    text_kw = dict(transform=fig.transFigure, fontsize=10, va="top", ha="left")
    head_kw = dict(transform=fig.transFigure, fontsize=11, va="top", ha="left",
                   fontweight="bold")
    y = 0.92
    line = 0.034

    # ---- MQI block (long only, coloured green/red by pass/fail) --------
    long_kw = {**text_kw, "color": _PASS if agg.MQO_long_pass else _FAIL}
    flag    = "Pass" if agg.MQO_long_pass else "Fail"
    fig.text(x, y, fr"MQI$_{{\rm long,90th}}$ = {_fmt(agg.MQI_long_p90)} ({flag})",
             **long_kw); y -= line
    fig.text(x, y, f"Year = {year}",          **text_kw); y -= line
    fig.text(x, y, f"Pollutant = {pollutant}", **text_kw); y -= line * 1.4

    # ---- Uncertainty parameters block (long) ---------------------------
    fig.text(x, y, "Uncertainty",  **head_kw); y -= line
    fig.text(x, y, "Parameters",   **head_kw); y -= line * 1.05
    udef = uncertainty_def.lower()
    if udef == "cen":
        rv  = _reference_value(params_long)
        upc = _u_of_rv_pct(params_long)
        fig.text(x, y, fr"α$_{{\rm long}}$ = {_fmt(params_long.alpha, 2)}",  **text_kw); y -= line
        fig.text(x, y, fr"β$_{{\rm long}}$ = {_fmt(params_long.beta, 2)}",   **text_kw); y -= line
        fig.text(x, y, fr"RV$_{{\rm long}}$ = {_fmt(rv, 0)}",                **text_kw); y -= line
        fig.text(x, y, fr"U$_{{\rm Or}}$(RV$_{{\rm long}}$) = {_fmt(upc, 0)}%", **text_kw); y -= line
    else:
        lv  = _reference_value(params_long)
        upc = _u_of_rv_pct(params_long)
        fig.text(x, y, fr"β$_{{\rm long}}$ = {_fmt(params_long.beta, 2)}",   **text_kw); y -= line
        fig.text(x, y, fr"LV$_{{\rm long}}$ = {_fmt(lv, 0)}",                **text_kw); y -= line
        fig.text(x, y, fr"U$_φ$ = {_fmt(params_long.U_phi, 2)}",             **text_kw); y -= line
        fig.text(x, y, fr"U$_{{\rm Of}}$(LV)/LV = {_fmt(upc, 0)}%",          **text_kw); y -= line
    y -= line * 0.4

    # ---- Complementary indicators block (long: spatial SI_*) -----------
    fig.text(x, y, "Complementary", **head_kw); y -= line
    fig.text(x, y, "Indicators",    **head_kw); y -= line * 1.05
    fig.text(x, y, fr"SI$_{{\rm RMSE}}$ = {_fmt(agg.SI_RMSE)}",   **text_kw); y -= line
    fig.text(x, y, fr"SI$_{{\rm B}}$ = {_fmt(agg.SI_B)}",         **text_kw); y -= line
    fig.text(x, y, fr"SI$_{{\rm R}}$ = {_fmt(agg.SI_R)}",         **text_kw); y -= line
    fig.text(x, y, fr"SI$_{{\rm SD}}$ = {_fmt(agg.SI_sigma)}",    **text_kw); y -= line * 1.4

    # ---- Footer --------------------------------------------------------
    fig.text(x, y, "Uncertainty definition", **head_kw); y -= line * 1.05
    fig.text(x, y, uncertainty_def.upper(), **text_kw)


def _fmt(v, decimals: int = 2) -> str:
    """Pretty-format a numeric scalar; 'NaN' if not finite.

    Coerces via ``float()`` first so an accidentally non-numeric value
    fails with a clear TypeError rather than the cryptic
    ``unsupported format string passed to <class>.__format__``.
    """
    try:
        fv = float(v)
    except (TypeError, ValueError):
        return str(v)
    if not np.isfinite(fv):
        return "NaN"
    if decimals == 0:
        return f"{int(fv)}" if fv == int(fv) else f"{fv:g}"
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


def plot_scatter_plotly(
    per_station: List[PerStationResult],
    agg: AggregateResult,
    params_long: UncertaintyParams,
    pollutant: str,
    year: int,
    uncertainty_def: str,
):
    """Long-term scatter: annual observed vs modelled means, with corridor."""
    if go is None:
        raise RuntimeError("plotly is not installed")
    fig = go.Figure()

    obs = np.array([s.O_bar for s in per_station], dtype=float)
    mod = np.array([s.M_bar for s in per_station], dtype=float)
    codes = [s.station for s in per_station]
    finite = ~(np.isnan(obs) | np.isnan(mod))
    if finite.sum() == 0:
        fig.add_annotation(text="No paired data", x=0.5, y=0.5,
                           xref="paper", yref="paper", showarrow=False)
        fig.update_layout(width=1000, height=720, **_PL_LAYOUT_DEFAULTS)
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
        fill="toself", fillcolor=_PL_MQOR_BAND_FILL,
        line=dict(color=_PL_MQOR_BAND_EDGE, width=1.3),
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
        marker=dict(color=_PL_MQOR_BLUE, size=9),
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

    _pl_add_side_panel(fig, agg, pollutant, year, uncertainty_def, params_long)

    fig.update_layout(
        title=f"Scatter — {pollutant} {year}",
        width=1000, height=720,
        **_PL_LAYOUT_DEFAULTS,
    )
    return fig


def _pl_add_side_panel(fig, agg, pollutant, year, uncertainty_def, params_long):
    long_pass = bool(agg.MQO_long_pass)
    long_colour = _PL_PASS_GREEN if long_pass else _PL_FAIL_RED

    lines = [
        f"<span style='color:{long_colour}'>"
        f"MQI<sub>long,90th</sub> = {_pl_fmt(agg.MQI_long_p90)} "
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
            f"α<sub>long</sub> = {_pl_fmt(params_long.alpha)}",
            f"β<sub>long</sub> = {_pl_fmt(params_long.beta)}",
            f"RV<sub>long</sub> = {_pl_fmt(rv, 0)}",
            f"U<sub>Or</sub>(RV<sub>long</sub>) = {_pl_fmt(upc, 0)}%",
        ]
    else:
        lv  = float(params_long.LV)
        upc = float(params_long.U_Ofix_LV_rel) * 100.0
        lines += [
            f"β<sub>long</sub> = {_pl_fmt(params_long.beta)}",
            f"LV<sub>long</sub> = {_pl_fmt(lv, 0)}",
            f"U<sub>φ</sub> = {_pl_fmt(params_long.U_phi)}",
            f"U<sub>Of</sub>(LV)/LV = {_pl_fmt(upc, 0)}%",
        ]
    lines += [
        "",
        "<b>Complementary Indicators</b>",
        f"SI<sub>RMSE</sub> = {_pl_fmt(agg.SI_RMSE)}",
        f"SI<sub>B</sub> = {_pl_fmt(agg.SI_B)}",
        f"SI<sub>R</sub> = {_pl_fmt(agg.SI_R)}",
        f"SI<sub>SD</sub> = {_pl_fmt(agg.SI_sigma)}",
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
