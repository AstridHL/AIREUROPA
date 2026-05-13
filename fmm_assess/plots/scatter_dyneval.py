"""
Scatter Dynamic-Evaluation (Tech Spec §9.6; DTL Manual §SDE PLOT).

2 × 2 panel of (Δ_mod vs Δ_obs):

  Top-left:    Winter − Summer
  Top-right:   WeekDays − WeekEnd
  Bottom-left: Day − Night       (hidden when aggregation is daily)
  Bottom-right: legend + Pearson R values
"""
from __future__ import annotations

from typing import List

import matplotlib.pyplot as plt
import numpy as np

from fmm_assess.indicators import PerStationResult


_TYPE_COLOURS = {
    "background": "#1f77b4",
    "traffic":    "#d62728",
    "industrial": "#ff7f0e",
}


def _scatter_panel(ax, label, obs_vals, mod_vals, types):
    """Single panel."""
    obs = np.asarray(obs_vals, dtype=float)
    mod = np.asarray(mod_vals, dtype=float)
    finite = ~(np.isnan(obs) | np.isnan(mod))
    if finite.sum() < 1:
        ax.text(0.5, 0.5, f"no data\n({label})", transform=ax.transAxes,
                ha="center", va="center", fontsize=9)
        ax.set_xticks([])
        ax.set_yticks([])
        return float("nan")
    obs_f = obs[finite]
    mod_f = mod[finite]
    types_f = [t for t, ok in zip(types, finite) if ok]

    # 1:1 line and symmetric axis.
    lo = float(min(obs_f.min(), mod_f.min()))
    hi = float(max(obs_f.max(), mod_f.max()))
    pad = 0.10 * max(abs(lo), abs(hi), 1.0)
    lo -= pad
    hi += pad
    ax.axhline(0, color="black", linewidth=0.5)
    ax.axvline(0, color="black", linewidth=0.5)
    ax.plot([lo, hi], [lo, hi], color="grey", linewidth=0.7, linestyle="--")

    for o, m, t in zip(obs_f, mod_f, types_f):
        colour = _TYPE_COLOURS.get(t, "#1f77b4")
        ax.plot(o, m, marker="o", linestyle="", markersize=5,
                markeredgecolor="black", markerfacecolor=colour)
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_aspect("equal", adjustable="box")
    ax.set_title(label, fontsize=9)

    # Pearson R if ≥ 2 points and both sides have variation.
    if finite.sum() >= 2 and obs_f.std() > 0 and mod_f.std() > 0:
        R = float(np.corrcoef(mod_f, obs_f)[0, 1])
        ax.text(0.03, 0.97, f"R = {R:.3f}", transform=ax.transAxes,
                fontsize=8, va="top", family="monospace",
                bbox=dict(facecolor="white", alpha=0.7, edgecolor="none"))
        return R
    return float("nan")


def plot_scatter_dyneval(
    per_station: List[PerStationResult],
    pollutant: str,
    year: int,
    is_short_hourly: bool,
):
    fig, axes = plt.subplots(2, 2, figsize=(10, 10))

    types = [s.station_type for s in per_station]

    R_ws = _scatter_panel(
        axes[0, 0], "Winter − Summer",
        [s.dWS_obs for s in per_station],
        [s.dWS_mod for s in per_station],
        types,
    )
    axes[0, 0].set_xlabel("Δ obs")
    axes[0, 0].set_ylabel("Δ model")

    R_wk = _scatter_panel(
        axes[0, 1], "WeekDays − WeekEnd",
        [s.dWkWe_obs for s in per_station],
        [s.dWkWe_mod for s in per_station],
        types,
    )
    axes[0, 1].set_xlabel("Δ obs")

    if is_short_hourly:
        R_dn = _scatter_panel(
            axes[1, 0], "Day − Night",
            [s.dDN_obs for s in per_station],
            [s.dDN_mod for s in per_station],
            types,
        )
    else:
        R_dn = float("nan")
        axes[1, 0].axis("off")
        axes[1, 0].text(0.5, 0.5,
                        "Day–Night requires\nhourly aggregation\n(NO2 only)",
                        ha="center", va="center", fontsize=10, color="#888888")
    axes[1, 0].set_xlabel("Δ obs")
    axes[1, 0].set_ylabel("Δ model")

    # Bottom-right: summary + legend.
    axes[1, 1].axis("off")
    summary = (
        f"Pearson R across stations:\n"
        f"  Winter−Summer:   {R_ws:.3f}\n"
        f"  Week−WeekEnd:    {R_wk:.3f}\n"
        f"  Day−Night:       {R_dn:.3f}\n\n"
        f"Pollutant: {pollutant} {year}\n"
        f"N stations: {len(per_station)}"
    )
    axes[1, 1].text(0.05, 0.95, summary, fontsize=10, va="top",
                    family="monospace")
    # Legend.
    handles = []
    labels = []
    for cls, col in _TYPE_COLOURS.items():
        if any(s.station_type == cls for s in per_station):
            h = axes[1, 1].plot([], [], marker="o", linestyle="",
                                markersize=7, markeredgecolor="black",
                                markerfacecolor=col, label=cls)[0]
            handles.append(h)
            labels.append(cls)
    if handles:
        axes[1, 1].legend(handles, labels, loc="lower right", fontsize=9)

    fig.suptitle(f"Scatter Dynamic Evaluation — {pollutant} {year}", fontsize=11)
    fig.tight_layout()
    return fig
