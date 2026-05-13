"""
Radar plot (Tech Spec §9.1; DTL Manual §RADAR PLOT).

Polar plot with one axis per indicator. Order matches the DTL
convention, extended with every Guidance Document MPI:

  MQI_short, MQI_long, TI_B, TI_R, TI_σ,
  T(W-S), T(Wk-We), T(D-N),
  B(W-S), B(Wk-We), B(D-N),
  I(W-S), I(Wk-We), I(D-N),
  SI_R, SI_σ, MPI_UT-UB, MPI_UB-RB

Radius 1 = MQO/MPC fulfilment boundary (green disc).
"""
from __future__ import annotations

from typing import List

import matplotlib.pyplot as plt
import numpy as np

from fmm_assess.indicators import AggregateResult, PerStationResult


_LABELS = [
    "MQI_short", "MQI_long",
    "TI_B", "TI_R", "TI_σ",
    "T(W-S)", "T(Wk-We)", "T(D-N)",
    "B(W-S)", "B(Wk-We)", "B(D-N)",
    "I(W-S)", "I(Wk-We)", "I(D-N)",
    "SI_R", "SI_σ", "MPI_UT-UB", "MPI_UB-RB",
]


def _build_radii(per_station, agg: AggregateResult) -> list[float]:
    """Pack the 18 values in the order defined by _LABELS."""
    # The TI_* p90 used in the radar uses the absolute value (consistent
    # with the MPC check).
    radii = [
        agg.MQI_short_p90 if np.isfinite(agg.MQI_short_p90) else 0.0,
        agg.MQI_long_p90 if np.isfinite(agg.MQI_long_p90) else 0.0,
        agg.TI_B_p90 if np.isfinite(agg.TI_B_p90) else 0.0,
        agg.TI_R_p90 if np.isfinite(agg.TI_R_p90) else 0.0,
        agg.TI_sigma_p90 if np.isfinite(agg.TI_sigma_p90) else 0.0,
    ]
    # T( ): traffic class; B( ): background class; I( ): industry class.
    grid = agg.MPI_coherence
    for cls in ("traffic", "background", "industry"):
        for contrast in ("seasonal", "week", "day"):
            v = grid.loc[contrast, cls] if cls in grid.columns else float("nan")
            radii.append(v if np.isfinite(v) else 0.0)
    radii.extend([
        agg.SI_R if np.isfinite(agg.SI_R) else 0.0,
        abs(agg.SI_sigma) if np.isfinite(agg.SI_sigma) else 0.0,
        agg.MPI_UT_UB if np.isfinite(agg.MPI_UT_UB) else 0.0,
        agg.MPI_UB_RB if np.isfinite(agg.MPI_UB_RB) else 0.0,
    ])
    return radii


def plot_radar(
    per_station: List[PerStationResult],
    agg: AggregateResult,
    pollutant: str,
    year: int,
    uncertainty_def: str,
    beta_short: float,
    beta_long: float,
):
    """Create the radar figure. Returns a matplotlib Figure."""
    radii = _build_radii(per_station, agg)
    n = len(_LABELS)
    angles = np.linspace(0, 2 * np.pi, n, endpoint=False)

    # Close the polygon.
    angles_closed = np.concatenate([angles, [angles[0]]])
    radii_closed = np.array(radii + [radii[0]], dtype=float)

    fig, ax = plt.subplots(figsize=(9, 9), subplot_kw=dict(polar=True))
    # MPC-fulfilment disc.
    theta = np.linspace(0, 2 * np.pi, 360)
    ax.fill_between(theta, 0, 1, color="#cdebc7", alpha=0.55, zorder=0)
    ax.plot(theta, np.ones_like(theta), color="#2a7a1f", linewidth=1.0, zorder=1)

    # Indicator polygon.
    ax.plot(angles_closed, radii_closed, color="C0", linewidth=1.5, zorder=3)
    ax.fill(angles_closed, radii_closed, color="C0", alpha=0.20, zorder=2)

    ax.set_xticks(angles)
    ax.set_xticklabels(_LABELS, fontsize=8)
    # Sensible outer limit: at least 1.3, expand to fit data if needed.
    rmax = max(1.3, 1.05 * max([r for r in radii if np.isfinite(r)] + [0.0]))
    ax.set_ylim(0, rmax)
    ax.set_yticks([0.5, 1.0])
    ax.set_yticklabels(["0.5", "1.0"], fontsize=7)
    ax.set_rlabel_position(0)

    title = f"Radar — {pollutant} {year}  |  uncertainty: {uncertainty_def.upper()}"
    ax.set_title(title, fontsize=11, pad=18)

    # Side annotations.
    info = (
        f"N stations = {agg.n_stations}\n"
        f"β_short = {beta_short:.2f}\n"
        f"β_long  = {beta_long:.2f}\n\n"
        f"MQI_s,90 = {agg.MQI_short_p90:.3f} "
        f"({'PASS' if agg.MQO_short_pass else 'FAIL'})\n"
        f"MQI_l,90 = {agg.MQI_long_p90:.3f} "
        f"({'PASS' if agg.MQO_long_pass else 'FAIL'})"
    )
    fig.text(0.02, 0.5, info, fontsize=9, family="monospace",
             verticalalignment="center")
    fig.tight_layout()
    return fig
