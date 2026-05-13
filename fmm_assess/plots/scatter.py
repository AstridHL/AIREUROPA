"""
Scatter plot (Tech Spec §9.4; Guidance Document §3.6.1, Fig. 2).

Annual obs means (Ō) on the x-axis, annual model means (M̄) on the y-axis,
one dot per station. 1:1 line solid. MQO-fulfilment wedge
|M̄ − Ō| ≤ D_long(per-station) shaded grey.
"""
from __future__ import annotations

from typing import List

import matplotlib.pyplot as plt
import numpy as np

from fmm_assess.indicators import AggregateResult, PerStationResult
from fmm_assess.uncertainty import UncertaintyParams, U_of_O
from fmm_assess.indicators import _stringency


_TYPE_COLOURS = {
    "background": "#1f77b4",
    "traffic":    "#d62728",
    "industrial": "#ff7f0e",
}


def plot_scatter(
    per_station: List[PerStationResult],
    agg: AggregateResult,
    params_long: UncertaintyParams,
    pollutant: str,
    year: int,
    uncertainty_def: str,
):
    fig, ax = plt.subplots(figsize=(7.5, 7.5))

    obs_means = np.array([s.O_bar for s in per_station], dtype=float)
    mod_means = np.array([s.M_bar for s in per_station], dtype=float)
    finite = ~(np.isnan(obs_means) | np.isnan(mod_means))
    if finite.sum() == 0:
        ax.text(0.5, 0.5, "No paired data", transform=ax.transAxes,
                ha="center", va="center")
        return fig

    omax = float(np.nanmax(obs_means[finite]))
    mmax = float(np.nanmax(mod_means[finite]))
    plot_max = max(omax, mmax) * 1.15
    if plot_max <= 0 or not np.isfinite(plot_max):
        plot_max = 1.0

    # MQO-fulfilment wedge: |M̄ − Ō| ≤ sqrt(1+β²) · U(O)
    # Evaluate U(Ō) on a dense grid.
    o_grid = np.linspace(0, plot_max, 200)
    u = U_of_O(o_grid, params_long)
    half_width = _stringency(params_long.beta) * u
    ax.fill_between(o_grid, o_grid - half_width, o_grid + half_width,
                    color="#cdebc7", alpha=0.5, zorder=0,
                    label=f"MQO band (β={params_long.beta:.2f})")

    # 1:1 line.
    ax.plot([0, plot_max], [0, plot_max], color="black", linewidth=0.8, zorder=1)

    # Dots, coloured by station type.
    plotted_handles = {}
    for s in per_station:
        if not (np.isfinite(s.O_bar) and np.isfinite(s.M_bar)):
            continue
        colour = _TYPE_COLOURS.get(s.station_type, "#1f77b4")
        h = ax.plot(s.O_bar, s.M_bar, marker="o", linestyle="", markersize=6,
                    markeredgecolor="black", markerfacecolor=colour)[0]
        if s.station_type not in plotted_handles:
            plotted_handles[s.station_type] = h

    ax.set_xlim(0, plot_max)
    ax.set_ylim(0, plot_max)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel(f"⟨Obs⟩ ({pollutant}, µg/m³)")
    ax.set_ylabel(f"⟨Model⟩ ({pollutant}, µg/m³)")
    ax.set_title(f"Scatter — {pollutant} {year} | uncertainty: {uncertainty_def.upper()}")

    info_lines = [f"MQI$_{{long,90}}$ = {agg.MQI_long_p90:.3f} "
                  f"({'PASS' if agg.MQO_long_pass else 'FAIL'})",
                  f"β_long = {params_long.beta:.2f}"]
    if uncertainty_def == "aaqd":
        info_lines.append(f"LV = {params_long.LV:g}  "
                          f"U_O,fix(LV) = {params_long.U_Ofix_LV_rel*100:.0f}%")
    else:
        info_lines.append(f"RV = {params_long.RV:g}  "
                          f"U_r(RV) = {params_long.Urv*100:.0f}%")
    ax.text(0.02, 0.97, "\n".join(info_lines), transform=ax.transAxes,
            fontsize=9, va="top", family="monospace",
            bbox=dict(facecolor="white", alpha=0.7, edgecolor="none"))

    if plotted_handles:
        ax.legend(handles=list(plotted_handles.values()),
                  labels=list(plotted_handles.keys()),
                  loc="lower right", fontsize=8)

    fig.tight_layout()
    return fig
