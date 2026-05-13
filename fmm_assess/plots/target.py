"""
Target plot (Tech Spec §9.2; Guidance Document §3.6.2, Fig. 3).

One dot per station:
  y = BIAS / D_short
  x = ±CRMSE / D_short, sign per Eq. 9 (σ-dominates → right,
    R-dominates → left).

Grey/green disc of radius 1 = MQO-fulfilment zone. The 90th-percentile
MQI_short and MQI_long are annotated at the top.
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


def plot_target(
    per_station: List[PerStationResult],
    agg: AggregateResult,
    pollutant: str,
    year: int,
    uncertainty_def: str,
    beta_short: float,
):
    fig, ax = plt.subplots(figsize=(7.5, 7.5))

    # MPC-fulfilment disc.
    theta = np.linspace(0, 2 * np.pi, 360)
    ax.fill_betweenx(np.sin(theta), -np.cos(theta), np.cos(theta),
                     color="#cdebc7", alpha=0.50, zorder=0)
    for r, ls in [(0.5, ":"), (1.0, "-")]:
        ax.plot(r * np.cos(theta), r * np.sin(theta),
                color="#2a7a1f", linestyle=ls, linewidth=0.9)
    ax.axhline(0, color="black", linewidth=0.6)
    ax.axvline(0, color="black", linewidth=0.6)

    # Stations.
    max_extent = 1.6
    plotted_handles = {}
    for s in per_station:
        if not np.isfinite(s.D_short) or s.D_short <= 0:
            continue
        bias_n = s.BIAS / s.D_short
        crmse_n = s.CRMSE / s.D_short
        if not (np.isfinite(bias_n) and np.isfinite(crmse_n)):
            continue
        # Sign per Eq. 9: σ-dominates → right (positive x), R-dominates → left.
        if (np.isfinite(s.sigma_O) and np.isfinite(s.sigma_M)
                and np.isfinite(s.R) and s.sigma_O > 0 and s.sigma_M > 0
                and s.R < 1.0):
            ratio_num = abs(s.sigma_M - s.sigma_O)
            ratio_den = np.sqrt(2.0 * s.sigma_O * s.sigma_M * (1.0 - s.R))
            if ratio_den > 0:
                ratio = ratio_num / ratio_den
                x = crmse_n if ratio >= 1.0 else -crmse_n
            else:
                x = crmse_n
        else:
            x = crmse_n

        max_extent = max(max_extent, abs(x) + 0.1, abs(bias_n) + 0.1)
        colour = _TYPE_COLOURS.get(s.station_type, "#1f77b4")
        h = ax.plot(x, bias_n, marker="o", linestyle="", markersize=6,
                    markeredgecolor="black", markerfacecolor=colour,
                    label=s.station_type if s.station_type not in plotted_handles else "")[0]
        if s.station_type not in plotted_handles:
            plotted_handles[s.station_type] = h

    lim = float(np.ceil(max_extent * 10) / 10)
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("CRMSE / D$_{short}$   (sign per Eq. 9)")
    ax.set_ylabel("BIAS / D$_{short}$")
    ax.set_title(f"Target — {pollutant} {year} | uncertainty: {uncertainty_def.upper()}")

    short_str = (f"MQI$_{{short,90}}$ = {agg.MQI_short_p90:.3f}  "
                 f"({'PASS' if agg.MQO_short_pass else 'FAIL'})")
    long_str = (f"MQI$_{{long,90}}$  = {agg.MQI_long_p90:.3f}  "
                f"({'PASS' if agg.MQO_long_pass else 'FAIL'})")
    ax.text(-lim + 0.05, lim - 0.08, short_str, fontsize=10, va="top")
    ax.text(0.05, lim - 0.08, long_str, fontsize=10, va="top")
    ax.text(lim - 0.05, -lim + 0.08, f"β_short = {beta_short:.2f}",
            fontsize=8, ha="right")
    ax.text(0, -lim + 0.08, "R dominates  ←        →  σ dominates",
            fontsize=8, ha="center", color="#555555")

    if plotted_handles:
        ax.legend(handles=list(plotted_handles.values()),
                  labels=list(plotted_handles.keys()),
                  loc="lower left", fontsize=8)
    fig.tight_layout()
    return fig
