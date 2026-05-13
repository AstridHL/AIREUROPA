"""
Bar plot (Tech Spec §9.7; DTL Manual §BAR PLOT).

Vertical bars: observation means. Coloured dots overlaid: model means.
Grouped by (station-type × area-type) class — DTL order:
UT, UI, UB, RT, RI, RB, ST, SI, SB.

  U = urban, R = rural, S = suburban
  T = traffic, I = industrial, B = background

Weighted means printed on the right.
"""
from __future__ import annotations

from typing import List

import matplotlib.pyplot as plt
import numpy as np

from fmm_assess.indicators import PerStationResult


_AREA = {"urban": "U", "rural": "R", "suburban": "S"}
_TYPE = {"traffic": "T", "industrial": "I", "background": "B"}
# DTL ordering.
_CLASSES = ["UT", "UI", "UB", "RT", "RI", "RB", "ST", "SI", "SB"]


def _classify(s: PerStationResult) -> str:
    a = _AREA.get(s.area_type, "?")
    t = _TYPE.get(s.station_type, "?")
    return f"{a}{t}"


def plot_bars(
    per_station: List[PerStationResult],
    pollutant: str,
    year: int,
):
    fig, ax = plt.subplots(figsize=(10, 6))

    obs_means = []
    mod_means = []
    n_stats = []
    for cls in _CLASSES:
        members = [s for s in per_station if _classify(s) == cls
                   and np.isfinite(s.O_bar) and np.isfinite(s.M_bar)]
        if not members:
            obs_means.append(float("nan"))
            mod_means.append(float("nan"))
            n_stats.append(0)
        else:
            obs_means.append(float(np.mean([m.O_bar for m in members])))
            mod_means.append(float(np.mean([m.M_bar for m in members])))
            n_stats.append(len(members))

    x = np.arange(len(_CLASSES))
    ax.bar(x, obs_means, width=0.7, color="#bbbbbb", edgecolor="black",
           linewidth=0.5, label="Obs")
    ax.plot(x, mod_means, marker="o", linestyle="", markersize=9,
            markeredgecolor="black", markerfacecolor="#d62728", label="Model")

    # N-stations annotations under each bar.
    ymax = max(
        [v for v in obs_means + mod_means if np.isfinite(v)] + [1.0]
    ) * 1.15
    ax.set_ylim(0, ymax)
    for xi, n in zip(x, n_stats):
        if n > 0:
            ax.text(xi, -ymax * 0.04, f"n={n}", ha="center", va="top", fontsize=7)

    ax.set_xticks(x)
    ax.set_xticklabels(_CLASSES, fontsize=9)
    ax.set_xlabel("Station class (Area × Type)")
    ax.set_ylabel(f"⟨{pollutant}⟩ (µg/m³)")
    ax.set_title(f"Class means — {pollutant} {year}")
    ax.grid(axis="y", linestyle=":", alpha=0.3)
    ax.legend(loc="upper right", fontsize=9)

    # Aggregate means on the right.
    finite_obs = [v for v in obs_means if np.isfinite(v)]
    finite_mod = [v for v in mod_means if np.isfinite(v)]
    if finite_obs:
        ax.text(1.01, 0.85, f"⟨Obs⟩ = {np.mean(finite_obs):.2f}",
                transform=ax.transAxes, fontsize=9, family="monospace")
    if finite_mod:
        ax.text(1.01, 0.78, f"⟨Mod⟩ = {np.mean(finite_mod):.2f}",
                transform=ax.transAxes, fontsize=9, family="monospace",
                color="#b00020")
    fig.tight_layout()
    return fig
