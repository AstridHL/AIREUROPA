"""
Taylor diagram (Tech Spec §9.5; DTL Manual §TAYLOR PLOT).

Quarter-circle polar plot:
  * radial axis: σ_M / σ_O (normalised model standard deviation)
  * azimuthal:    arccos(R)
  * iso-CRMSE arcs centred on (1, 0)

One dot per station; the reference point at (1, 0) marks "perfect model".
"""
from __future__ import annotations

from typing import List

import matplotlib.pyplot as plt
import numpy as np

from fmm_assess.indicators import AggregateResult, PerStationResult


_TYPE_COLOURS = {
    "background": "#1f77b4",
    "traffic":    "#d62728",
    "industrial": "#ff7f0e",
}


def plot_taylor(
    per_station: List[PerStationResult],
    agg: AggregateResult,
    pollutant: str,
    year: int,
):
    fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(polar=True))

    # We use the upper-right quadrant: angles 0 .. π/2 corresponding to
    # correlation R from 1 (top: no — actually R=1 corresponds to angle 0)
    # to 0 (angle π/2). So we use a half-disc with θ ∈ [0, π/2], R = cos(θ).
    ax.set_theta_zero_location("E")
    ax.set_theta_direction(1)
    ax.set_thetamin(0)
    ax.set_thetamax(90)

    # Find a sensible radial extent.
    norm_sds = []
    for s in per_station:
        if np.isfinite(s.sigma_O) and s.sigma_O > 0 and np.isfinite(s.sigma_M):
            norm_sds.append(s.sigma_M / s.sigma_O)
    r_max = max(1.5, np.max(norm_sds) * 1.10) if norm_sds else 1.5
    ax.set_rlim(0, r_max)

    # Correlation tick labels at standard values.
    corr_ticks = np.array([0.0, 0.2, 0.4, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99, 1.0])
    angles = np.arccos(corr_ticks)
    ax.set_xticks(angles)
    ax.set_xticklabels([f"{c:g}" for c in corr_ticks], fontsize=8)
    ax.set_rlabel_position(135)
    ax.set_ylabel("σ$_M$ / σ$_O$", labelpad=20, fontsize=9)

    # Reference point at (R=1, σ_M/σ_O=1) → polar (0, 1).
    ax.plot(0, 1, marker="*", markersize=14, color="black", zorder=5)

    # iso-CRMSE arcs.
    for crmse_norm in (0.25, 0.5, 0.75, 1.0, 1.25, 1.5):
        # Arc of points (σ_n, θ) such that
        # CRMSE_n² = σ_n² + 1 - 2 σ_n cos θ = crmse_norm².
        # Parameterise by θ; solve quadratic for σ_n.
        thetas = np.linspace(0, np.pi / 2, 200)
        cos_t = np.cos(thetas)
        disc = cos_t ** 2 - 1.0 + crmse_norm ** 2
        valid = disc >= 0
        if not valid.any():
            continue
        s = cos_t[valid] + np.sqrt(disc[valid])
        s = np.where(s >= 0, s, np.nan)
        # Mask outside the radial extent.
        s = np.where(s <= r_max, s, np.nan)
        ax.plot(thetas[valid], s, color="#888888", linewidth=0.5, linestyle=":")

    # Plot stations.
    plotted_handles = {}
    for s in per_station:
        if not (np.isfinite(s.sigma_O) and s.sigma_O > 0
                and np.isfinite(s.sigma_M) and np.isfinite(s.R)):
            continue
        # Clip R to (-1, 1) for arccos.
        R = max(-1.0, min(1.0, s.R))
        if R < 0:
            # Taylor diagrams traditionally only show R ≥ 0; we mark
            # bad-correlation stations with an open marker at θ=π/2.
            theta = np.pi / 2
        else:
            theta = np.arccos(R)
        radius = s.sigma_M / s.sigma_O
        colour = _TYPE_COLOURS.get(s.station_type, "#1f77b4")
        h = ax.plot(theta, radius, marker="o", linestyle="", markersize=5,
                    markeredgecolor="black", markerfacecolor=colour)[0]
        if s.station_type not in plotted_handles:
            plotted_handles[s.station_type] = h

    title = f"Taylor — {pollutant} {year}"
    ax.set_title(title, fontsize=11, pad=18)

    info = (
        f"MQI$_{{short,90}}$ = {agg.MQI_short_p90:.3f}\n"
        f"MQI$_{{long,90}}$  = {agg.MQI_long_p90:.3f}"
    )
    fig.text(0.02, 0.96, info, fontsize=9, family="monospace", va="top")

    if plotted_handles:
        ax.legend(handles=list(plotted_handles.values()),
                  labels=list(plotted_handles.keys()),
                  loc="lower left", bbox_to_anchor=(-0.1, -0.05), fontsize=8)
    fig.tight_layout()
    return fig
