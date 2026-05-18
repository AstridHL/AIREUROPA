"""
Scatter Dynamic-Evaluation (Tech Spec §9.6; DTL Manual §SDE PLOT).

Per-station scatter of model Δ vs. observed Δ for three temporal contrasts:

  - Winter − Summer
  - WeekDays − WeekEnd
  - Day − Night (only when the short-term aggregation is hourly)

Each panel shows one dot per station, a dashed 1:1 line through the
origin, and the Pearson R across stations annotated in the corner.
The right-hand legend column holds the cross-station R values, run
metadata, and the station-type legend — matching the side-panel
layout of target.py / scatter.py / radar.py.

The old 2×2 layout left a whole panel empty for the summary text,
which combined with ``set_aspect("equal")`` produced extensive white
space. The new layout uses a 1×3 (or 1×2) row of equal-aspect panels,
so every part of the canvas carries content.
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


def _scatter_panel(ax, label: str, obs_vals, mod_vals, types) -> float:
    """Draw one Δ_obs vs Δ_mod panel; return Pearson R (NaN if undefined)."""
    obs = np.asarray(obs_vals, dtype=float)
    mod = np.asarray(mod_vals, dtype=float)
    finite = ~(np.isnan(obs) | np.isnan(mod))
    if finite.sum() < 1:
        ax.text(0.5, 0.5, f"no data\n({label})", transform=ax.transAxes,
                ha="center", va="center", fontsize=9, color="#888888")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(label, fontsize=10)
        return float("nan")
    obs_f = obs[finite]
    mod_f = mod[finite]
    types_f = [t for t, ok in zip(types, finite) if ok]

    # Symmetric square plot region with a small pad.
    lo = float(min(obs_f.min(), mod_f.min()))
    hi = float(max(obs_f.max(), mod_f.max()))
    pad = 0.10 * max(abs(lo), abs(hi), 1.0)
    lo -= pad
    hi += pad

    # Background style consistent with target/scatter/radar.
    ax.set_facecolor("white")
    ax.grid(True, color="#e6e6e6", linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)

    # Origin cross + 1:1 line.
    ax.axhline(0, color="black", linewidth=0.6, zorder=1)
    ax.axvline(0, color="black", linewidth=0.6, zorder=1)
    ax.plot([lo, hi], [lo, hi], color="grey", linewidth=0.8,
            linestyle="--", zorder=2)

    # Per-station dots, colour-coded by station type.
    for o, m, t in zip(obs_f, mod_f, types_f):
        colour = _TYPE_COLOURS.get(t, "#4f80c8")
        ax.plot(o, m, marker="o", linestyle="", markersize=6,
                markeredgecolor="black", markerfacecolor=colour,
                markeredgewidth=0.6, alpha=0.9, zorder=3)

    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_aspect("equal", adjustable="box")
    ax.set_title(label, fontsize=10)
    ax.tick_params(axis="both", labelsize=8)
    for spine in ax.spines.values():
        spine.set_visible(False)

    if finite.sum() >= 2 and obs_f.std() > 0 and mod_f.std() > 0:
        R = float(np.corrcoef(mod_f, obs_f)[0, 1])
        ax.text(0.03, 0.97, f"R = {R:.3f}", transform=ax.transAxes,
                fontsize=8, va="top", family="monospace",
                bbox=dict(facecolor="white", alpha=0.85, edgecolor="none",
                          boxstyle="round,pad=0.2"))
        return R
    return float("nan")


def plot_scatter_dyneval(
    per_station: List[PerStationResult],
    pollutant: str,
    year: int,
    is_short_hourly: bool,
):
    """Render the dynamic-evaluation scatter panels."""
    types = [s.station_type for s in per_station]

    # Choose the panel set based on aggregation. When the short-term aggregation
    # is daily, Day–Night isn't meaningful — drop the third panel entirely
    # rather than render an empty axis.
    panels: list[tuple[str, list[float], list[float]]] = [
        ("Winter − Summer",
         [s.dWS_obs for s in per_station],
         [s.dWS_mod for s in per_station]),
        ("WeekDays − WeekEnd",
         [s.dWkWe_obs for s in per_station],
         [s.dWkWe_mod for s in per_station]),
    ]
    if is_short_hourly:
        panels.append((
            "Day − Night",
            [s.dDN_obs for s in per_station],
            [s.dDN_mod for s in per_station],
        ))

    n_panels = len(panels)
    # Width sized to keep each square panel readable; height matches the
    # side panel comfortably. Reserve the right ~25 % for the legend column.
    fig_w = 4.4 * n_panels + 3.2
    fig_h = 5.0
    fig = plt.figure(figsize=(fig_w, fig_h))

    # Use GridSpec so the right-hand legend column has a fixed width
    # independent of the number of scatter panels.
    panel_frac = (fig_w - 3.2) / fig_w
    gs = fig.add_gridspec(
        1, n_panels + 1,
        width_ratios=[panel_frac / n_panels] * n_panels + [3.2 / fig_w],
        left=0.06, right=0.99, top=0.88, bottom=0.13,
        wspace=0.30,
    )

    R_values: dict[str, float] = {}
    for i, (label, obs_vals, mod_vals) in enumerate(panels):
        ax = fig.add_subplot(gs[0, i])
        R = _scatter_panel(ax, label, obs_vals, mod_vals, types)
        R_values[label] = R
        ax.set_xlabel("Δ obs", fontsize=10)
        if i == 0:
            ax.set_ylabel("Δ model", fontsize=10)

    # Right-hand legend column.
    side = fig.add_subplot(gs[0, -1])
    side.axis("off")
    _draw_side_panel(side, R_values, pollutant, year, per_station,
                     is_short_hourly)

    fig.suptitle(f"Scatter Dynamic Evaluation — {pollutant} {year}",
                 fontsize=12, y=0.97)
    return fig


def _draw_side_panel(ax, R_values, pollutant, year, per_station,
                     is_short_hourly):
    """Render R values, metadata, and the station-type legend in the side col."""
    # All text in axes coordinates so it stays anchored to the side panel.
    head_kw = dict(transform=ax.transAxes, fontsize=10, va="top", ha="left",
                   fontweight="bold")
    text_kw = dict(transform=ax.transAxes, fontsize=9, va="top", ha="left")
    mono_kw = dict(transform=ax.transAxes, fontsize=9, va="top", ha="left",
                   family="monospace")

    y = 0.98
    line = 0.045

    ax.text(0.0, y, "Pearson R", **head_kw);  y -= line
    ax.text(0.0, y, "across stations:", **head_kw); y -= line * 1.1
    # Compact R block — always renders in a fixed order (W-S, Wk-We, D-N).
    for label in ("Winter − Summer", "WeekDays − WeekEnd", "Day − Night"):
        if label in R_values:
            val = R_values[label]
            txt = f"{val:.3f}" if np.isfinite(val) else "  NaN"
            ax.text(0.0, y, f"  {label[:12]:<13}{txt}", **mono_kw)
            y -= line
    if not is_short_hourly:
        ax.text(0.0, y, "  Day–Night     n/a", **mono_kw); y -= line
    y -= line * 0.4

    ax.text(0.0, y, "Run", **head_kw); y -= line * 1.1
    ax.text(0.0, y, f"Pollutant = {pollutant}", **text_kw); y -= line
    ax.text(0.0, y, f"Year = {year}",            **text_kw); y -= line
    ax.text(0.0, y, f"N stations = {len(per_station)}", **text_kw); y -= line * 1.4

    # Station-type legend (only types actually present).
    classes = []
    for cls in _TYPE_COLOURS.keys():
        if any(s.station_type == cls for s in per_station):
            classes.append(cls)
    if classes:
        ax.text(0.0, y, "Station types", **head_kw); y -= line * 1.1
        for cls in classes:
            colour = _TYPE_COLOURS[cls]
            # Draw a small dot inline with the label.
            ax.plot([0.04], [y - line * 0.32], marker="o", linestyle="",
                    markersize=8, markeredgecolor="black",
                    markerfacecolor=colour, markeredgewidth=0.6,
                    transform=ax.transAxes, clip_on=False)
            ax.text(0.13, y, cls, **text_kw)
            y -= line
