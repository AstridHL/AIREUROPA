"""
Temporal–Spatial Report (Tech Spec §9.3; DTL Manual §TS REPORT).

Horizontal-bar diagram, one row per indicator. Within each row:

  * For TI_B / TI_R / TI_σ: one dot per station; ≥ 15 stations → switch
    to a Tukey-style box-plus-whiskers (25/50/75 quartiles + min/max).
    A vertical mark shows the 90th-percentile; the rightmost column
    prints the number (green if MPC fulfilled, red otherwise).
  * For SI / MPI scalars: a single dot at the row's value.
  * For the §7.7 coherence grid: a 3 × 3 block of single dots at the
    bottom of the figure.

MQO/MPC-fulfilment zone (|x| ≤ 1) shaded green.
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


def _draw_bar(ax, y: float, vals, p90: float, pass_flag: bool, abs_pass: bool):
    """One horizontal bar."""
    finite = [v for v in vals if np.isfinite(v)]
    if not finite:
        ax.text(0, y, "  no data", fontsize=8, va="center")
        return

    if len(finite) >= 15:
        # Tukey-style box.
        q25, q50, q75 = np.percentile(finite, [25, 50, 75])
        ax.hlines(y, np.min(finite), np.max(finite), color="C0", linewidth=0.7)
        ax.add_patch(plt.Rectangle((q25, y - 0.12), q75 - q25, 0.24,
                                    facecolor="#9ec5ed", edgecolor="C0",
                                    linewidth=1.0, zorder=2))
        ax.vlines(q50, y - 0.12, y + 0.12, color="C0", linewidth=1.5)
    else:
        # Individual dots.
        ax.plot(finite, [y] * len(finite), marker="o", linestyle="",
                color="C0", markersize=5)

    # 90th-percentile marker.
    if np.isfinite(p90):
        ax.vlines(p90, y - 0.18, y + 0.18, color="black", linewidth=2.0, zorder=3)


def plot_ts_report(
    per_station: List[PerStationResult],
    agg: AggregateResult,
    pollutant: str,
    year: int,
    uncertainty_def: str,
):
    # Rows we want to display, in order.
    rows = []

    # Per-station distributions:
    rows.append(("TI_B",      [s.TI_B for s in per_station],     agg.TI_B_p90,     agg.TI_B_pass,     True))
    rows.append(("TI_R",      [s.TI_R for s in per_station],     agg.TI_R_p90,     agg.TI_R_pass,     False))
    rows.append(("TI_σ",      [s.TI_sigma for s in per_station], agg.TI_sigma_p90, agg.TI_sigma_pass, True))

    # Single scalars (one dot, p90 set equal to the scalar):
    rows.append(("SI_RMSE",  [agg.SI_RMSE],  agg.SI_RMSE,  agg.SI_RMSE_pass, False))
    rows.append(("SI_B",     [agg.SI_B],     agg.SI_B,     agg.SI_B_pass,    True))
    rows.append(("SI_R",     [agg.SI_R],     agg.SI_R,     agg.SI_R_pass,    False))
    rows.append(("SI_σ",     [agg.SI_sigma], agg.SI_sigma, agg.SI_sigma_pass, True))

    # Gradient MPIs are now per-station-then-p90 (§3.7.3 Eqs. 13–14, with
    # √(1+β²)·U(Ō_s) denominator). The distributions on the aggregate
    # give one MPI per near-source station, so the row shows the same
    # distribution + p90 marker style as TI rows and the coherence grid.
    ut_ub_dist = [d for _code, d in getattr(agg, "MPI_UT_UB_distribution", []) or []]
    ub_rb_dist = [d for _code, d in getattr(agg, "MPI_UB_RB_distribution", []) or []]
    if not ut_ub_dist:
        ut_ub_dist = [agg.MPI_UT_UB]
    if not ub_rb_dist:
        ub_rb_dist = [agg.MPI_UB_RB]
    rows.append(("MPI_UT-UB", ut_ub_dist, agg.MPI_UT_UB, agg.MPI_UT_UB_pass, False))
    rows.append(("MPI_UB-RB", ub_rb_dist, agg.MPI_UB_RB, agg.MPI_UB_RB_pass, False))

    # Coherence grid (9 cells appended as rows).
    # Per-station distributions are stored on agg.MPI_coherence_distributions
    # so the rows show the spread of |Δ_s| across stations, with the p90
    # marker at the cell scalar (matching DTL behaviour).
    grid_vals = agg.MPI_coherence
    grid_dists = getattr(agg, "MPI_coherence_distributions", {}) or {}
    for contrast in ("seasonal", "week", "day"):
        for cls in ("industry", "traffic", "background"):
            v = grid_vals.loc[contrast, cls]
            v = float(v) if v is not None else float("nan")
            label = f"{contrast[:4]} ({cls[:3]})"
            passes = bool(v <= 1.0) if np.isfinite(v) else False
            # Pull the per-station |Δ_s| values (one per station in the class)
            # so this row shows the same distribution + p90 marker style as
            # the TI rows above.
            station_vals = [d for _code, d in grid_dists.get((contrast, cls), [])]
            if not station_vals:
                station_vals = [v]  # graceful fallback if distribution missing
            rows.append((label, station_vals, v, passes, False))

    # Plot.
    n_rows = len(rows)
    fig, ax = plt.subplots(figsize=(10, 0.45 * n_rows + 1.5))
    # Find sensible x-limits.
    all_finite = []
    for label, vals, p90, _, _ in rows:
        all_finite.extend([v for v in vals if np.isfinite(v)])
        if np.isfinite(p90):
            all_finite.append(p90)
    if all_finite:
        x_max = max(1.5, np.max(np.abs(all_finite)) * 1.10)
    else:
        x_max = 1.5

    # MPC-fulfilment shading.
    ax.axvspan(-1.0, 1.0, color="#cdebc7", alpha=0.45, zorder=0)
    ax.axvline(0, color="black", linewidth=0.5)
    ax.axvline(1.0, color="#2a7a1f", linewidth=0.8, linestyle="--")
    ax.axvline(-1.0, color="#2a7a1f", linewidth=0.8, linestyle="--")

    y_positions = list(range(n_rows, 0, -1))
    for y, (label, vals, p90, pass_flag, abs_pass) in zip(y_positions, rows):
        _draw_bar(ax, y, vals, p90, pass_flag, abs_pass)
        # Numeric annotation on the right.
        if np.isfinite(p90):
            colour = "#117a13" if pass_flag else "#b00020"
            txt = f"{p90:.3f}"
        else:
            colour = "#888888"
            txt = "  N/A"
        ax.text(x_max * 1.02, y, txt, fontsize=8, va="center",
                ha="left", color=colour, family="monospace")

    ax.set_yticks(y_positions)
    ax.set_yticklabels([r[0] for r in rows], fontsize=9)
    ax.set_xlim(-x_max, x_max * 1.20)
    ax.set_ylim(0.4, n_rows + 0.6)
    ax.set_xlabel("Indicator value")
    ax.set_title(f"Temporal–Spatial Report — {pollutant} {year} | uncertainty: {uncertainty_def.upper()}",
                 fontsize=11)
    fig.tight_layout()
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


def plot_ts_report_plotly(
    per_station: List[PerStationResult],
    agg: AggregateResult,
    pollutant: str,
    year: int,
    uncertainty_def: str,
):
    """Horizontal-bar diagram, one row per indicator, interactive hover."""
    if go is None:
        raise RuntimeError("plotly is not installed")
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
    BOX_FILL = "#9ec5ed"   # light blue rect fill (matches matplotlib)
    GREY     = "#888888"
    for y, (label, vals, p90, passes) in zip(y_positions, rows):
        finite = [v for v in vals if np.isfinite(v)]
        if not finite:
            # "no data" centred on the row.
            fig.add_annotation(
                x=0.0, y=y, xref="x", yref="y",
                text="no data", showarrow=False,
                xanchor="left", font=dict(size=9),
            )
        elif len(finite) >= 15:
            # Tukey-style box: whiskers min..max, rect q25..q75, median line.
            q25, q50, q75 = np.percentile(finite, [25, 50, 75])
            vmin, vmax = float(np.min(finite)), float(np.max(finite))
            # Whiskers (horizontal segment).
            fig.add_shape(type="line",
                          x0=vmin, x1=vmax, y0=y, y1=y,
                          line=dict(color=_PL_MQOR_BLUE, width=0.8))
            # Box (filled rectangle q25..q75).
            fig.add_shape(type="rect",
                          x0=q25, x1=q75,
                          y0=y - 0.12, y1=y + 0.12,
                          fillcolor=BOX_FILL,
                          line=dict(color=_PL_MQOR_BLUE, width=1.0),
                          layer="above")
            # Median tick.
            fig.add_shape(type="line",
                          x0=q50, x1=q50,
                          y0=y - 0.12, y1=y + 0.12,
                          line=dict(color=_PL_MQOR_BLUE, width=1.5))
            # Invisible hover scatter so the user can still read individual values.
            fig.add_trace(go.Scatter(
                x=finite, y=[y] * len(finite),
                mode="markers",
                marker=dict(color="rgba(0,0,0,0)", size=10),
                hovertemplate=f"<b>{label}</b><br>value: %{{x:.3f}}<extra></extra>",
                showlegend=False,
            ))
        else:
            fig.add_trace(go.Scatter(
                x=finite, y=[y] * len(finite),
                mode="markers",
                marker=dict(color=_PL_MQOR_BLUE, size=8),
                hovertemplate=f"<b>{label}</b><br>value: %{{x:.3f}}<extra></extra>",
                showlegend=False,
            ))
        # p90 marker — black vertical tick.
        if np.isfinite(p90):
            fig.add_shape(type="line",
                          x0=p90, x1=p90,
                          y0=y - 0.18, y1=y + 0.18,
                          line=dict(color="black", width=2.5))
        # Right-hand p90 numeric annotation (or N/A in grey if missing).
        if np.isfinite(p90):
            colour = _PL_PASS_GREEN if passes else _PL_FAIL_RED
            fig.add_annotation(
                x=x_max * 1.02, y=y,
                xref="x", yref="y",
                text=f"<b>{p90:.3f}</b>",
                showarrow=False, xanchor="left",
                font=dict(family="monospace", color=colour, size=11),
            )
        else:
            fig.add_annotation(
                x=x_max * 1.02, y=y,
                xref="x", yref="y",
                text="N/A",
                showarrow=False, xanchor="left",
                font=dict(family="monospace", color=GREY, size=11),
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
