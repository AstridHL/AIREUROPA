"""
Taylor diagram (Tech Spec §9.5; DTL Manual §TAYLOR PLOT).

Layout follows the FAIRMODE / DTL "Assessment Taylor Plot" reference:

  * Left column: run metadata (Species, Domain, Model, Period).
  * Main quadrant: normalised Taylor plot (σ_M/σ_O vs correlation),
                   one red dot per station, black '×' at the
                   reference point (σ_M/σ_O = 1, R = 1).
  * Below the quadrant: aggregate stats (Stdev, CC, CRMSE) and a
                   station-type × area-type count table.
"""
from __future__ import annotations

from typing import List

import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import numpy as np

from fmm_assess.indicators import AggregateResult, PerStationResult


# -- Style ------------------------------------------------------------------
_DOT_COLOUR    = "#e74c3c"   # red, matching the reference
_GRID_GREY     = "#cfcfcf"
_ISO_CRMSE_GREY = "#7f7f7f"
_REF_BLACK     = "#000000"


# Tick values used along the correlation arc.
_CORR_TICKS = np.array([0.0, 0.2, 0.4, 0.6, 0.8, 0.9, 0.95, 0.99, 1.0])

# Radial grid (normalised σ_M/σ_O) — sensible defaults; the upper limit is
# computed from the data.
_RADIAL_TICKS_DEFAULT = np.array([0.5, 1.0, 1.5, 2.0, 2.5])
_ISO_CRMSE_TICKS      = np.array([0.25, 0.5, 0.75, 1.0, 1.25, 1.5])


# -- Helper computations ----------------------------------------------------


def _station_norm_stats(s: PerStationResult):
    """Return (R, σ_M/σ_O, CRMSE/σ_O) for one station, or None if invalid."""
    if not (np.isfinite(s.sigma_O) and s.sigma_O > 0
            and np.isfinite(s.sigma_M) and np.isfinite(s.R)
            and np.isfinite(s.CRMSE)):
        return None
    return (
        max(0.0, min(1.0, float(s.R))),
        float(s.sigma_M) / float(s.sigma_O),
        float(s.CRMSE) / float(s.sigma_O),
    )


def _median_finite(values):
    arr = np.asarray([v for v in values if v is not None and np.isfinite(v)],
                     dtype=float)
    if arr.size == 0:
        return float("nan")
    return float(np.median(arr))


def _count_table(per_station: List[PerStationResult]):
    """Return a dict of two-letter codes → count.

    Codes (matching the DTL reference):
      UT, UB, UI   — Urban (Traffic / Background / Industrial)
      ST, SB, SI   — Suburban
      RT, RB, RI   — Rural
    """
    area_code = {"urban": "U", "suburban": "S", "rural": "R"}
    type_code = {"traffic": "T", "background": "B", "industrial": "I"}
    counts = {f"{a}{t}": 0
              for a in area_code.values()
              for t in type_code.values()}
    for s in per_station:
        a = area_code.get(s.area_type)
        t = type_code.get(s.station_type)
        if a is not None and t is not None:
            counts[f"{a}{t}"] += 1
    return counts


# -- Main entry point -------------------------------------------------------


def plot_taylor(
    per_station: List[PerStationResult],
    agg: AggregateResult,
    pollutant: str,
    year: int,
):
    """Render the FAIRMODE/DTL-style Assessment Taylor Plot."""
    fig = plt.figure(figsize=(10.5, 7.2))

    # GridSpec: a left metadata column, a main square Taylor quadrant,
    # and a bottom row spanning the quadrant for the count table.
    gs = GridSpec(
        2, 2,
        width_ratios=[0.22, 0.78],
        height_ratios=[0.82, 0.18],
        left=0.04, right=0.98, top=0.94, bottom=0.06,
        wspace=0.04, hspace=0.10,
    )
    meta_ax  = fig.add_subplot(gs[:, 0])      # left, full height
    plot_ax  = fig.add_subplot(gs[0, 1])      # main, top-right
    table_ax = fig.add_subplot(gs[1, 1])      # bottom, right

    # ---- Compute per-station normalised stats -----------------------------
    norm_stats = [_station_norm_stats(s) for s in per_station]
    finite = [t for t in norm_stats if t is not None]

    # Aggregate values used in the metadata footer.
    med_R       = _median_finite([t[0] for t in finite]) if finite else float("nan")
    med_sigma   = _median_finite([t[1] for t in finite]) if finite else float("nan")
    med_crmse_n = _median_finite([t[2] for t in finite]) if finite else float("nan")

    # Choose a sensible radial extent: at least 2.5, room for the largest dot.
    if finite:
        max_sigma = max(t[1] for t in finite)
        r_max = max(2.5, np.ceil(max_sigma * 2) / 2 + 0.1)
    else:
        r_max = 2.5

    # ---- Draw the Taylor quadrant -----------------------------------------
    _draw_taylor_quadrant(plot_ax, finite, r_max)

    # ---- Left metadata column ---------------------------------------------
    _draw_meta_column(
        meta_ax, pollutant, year,
        stdev=med_sigma, cc=med_R, crmse=med_crmse_n,
    )

    # ---- Bottom count table -----------------------------------------------
    _draw_count_table(table_ax, _count_table(per_station), n_total=len(per_station))

    # ---- Figure title -----------------------------------------------------
    fig.suptitle("ASSESSMENT TAYLOR PLOT", fontsize=13, fontweight="bold",
                 y=0.985)

    return fig


# -- Quadrant ---------------------------------------------------------------


def _draw_taylor_quadrant(ax, finite_stats, r_max: float):
    """Draw the normalised Taylor quadrant on a Cartesian axis.

    We use Cartesian (not polar) so we have full control over the axis
    labels and tick positions — important for matching the reference,
    where StdevM/StdevO appears on both the vertical and horizontal axes.
    """
    ax.set_xlim(-0.02 * r_max, r_max)
    ax.set_ylim(-0.02 * r_max, r_max)
    ax.set_aspect("equal", adjustable="box")
    ax.set_facecolor("white")

    # Hide default frame; we draw our own clean structure.
    for spine in ax.spines.values():
        spine.set_visible(False)

    # ---- Outer quarter circle (radius = r_max) ----------------------------
    theta = np.linspace(0.0, np.pi / 2, 360)
    ax.plot(r_max * np.cos(theta), r_max * np.sin(theta),
            color="black", linewidth=1.0, zorder=4)

    # ---- Concentric arcs at the standard normalised σ_M/σ_O values --------
    radial_ticks = [v for v in _RADIAL_TICKS_DEFAULT if v < r_max - 0.05]
    for r in radial_ticks:
        ax.plot(r * np.cos(theta), r * np.sin(theta),
                color=_GRID_GREY, linewidth=0.7, zorder=1)

    # ---- Radial spokes at correlation ticks -------------------------------
    for c in _CORR_TICKS:
        ang = np.arccos(c)
        ax.plot([0, r_max * np.cos(ang)], [0, r_max * np.sin(ang)],
                color=_GRID_GREY, linewidth=0.7, zorder=1)
        # Label on the outer arc.
        ax.text(
            (r_max + 0.05) * np.cos(ang), (r_max + 0.05) * np.sin(ang),
            f"{c:g}",
            ha="left" if np.cos(ang) >= 0.05 else "center",
            va="center" if np.sin(ang) < 0.9 else "bottom",
            fontsize=8.5, zorder=5,
        )

    # ---- "Cor-Coef" label on the upper-right outer arc -------------------
    ang_label = np.arccos(0.55)
    ax.text(
        (r_max + 0.30) * np.cos(ang_label),
        (r_max + 0.30) * np.sin(ang_label),
        "Cor-Coef",
        ha="center", va="center", fontsize=10, fontstyle="italic",
        rotation=np.degrees(ang_label) - 90,
        zorder=5,
    )

    # ---- iso-CRMSE arcs centred on (1, 0) ---------------------------------
    for crmse in _ISO_CRMSE_TICKS:
        phi = np.linspace(0, 2 * np.pi, 360)
        cx = 1.0 + crmse * np.cos(phi)
        cy = crmse * np.sin(phi)
        # Keep only the visible part (within the quadrant and inside r_max).
        in_q = (cx >= 0) & (cy >= 0) & (np.hypot(cx, cy) <= r_max)
        if in_q.any():
            # Split into contiguous valid segments.
            segs = np.where(np.diff(in_q.astype(int)) != 0)[0] + 1
            segments = np.split(np.where(in_q)[0], np.searchsorted(np.where(in_q)[0], segs))
            for seg in segments:
                if seg.size > 1:
                    ax.plot(cx[seg], cy[seg],
                            color=_ISO_CRMSE_GREY, linewidth=0.6,
                            linestyle=":", zorder=1)

    # ---- Reference point at (1, 0) ----------------------------------------
    ax.plot(1, 0, marker="x", markersize=10, color=_REF_BLACK,
            markeredgewidth=2.0, zorder=5)

    # ---- Station dots -----------------------------------------------------
    for R, sigma, _crmse in finite_stats:
        x = sigma * R
        y = sigma * np.sqrt(max(1.0 - R * R, 0.0))
        ax.plot(x, y, marker="o", markersize=5, color=_DOT_COLOUR,
                markeredgecolor=_DOT_COLOUR, alpha=0.85, zorder=3)

    # ---- Axis tick labels (StdevM/StdevO on both axes) --------------------
    tick_vals = [v for v in (0.0, 0.5, 1.0, 1.5, 2.0, 2.5) if v <= r_max + 1e-6]
    ax.set_xticks(tick_vals)
    ax.set_yticks(tick_vals)
    ax.tick_params(axis="both", labelsize=8.5,
                   length=3, color="#666666", direction="out")
    ax.set_xlabel("StdevM / StdevO", fontsize=10)
    ax.set_ylabel("StdevM / StdevO", fontsize=10)


# -- Left metadata column ---------------------------------------------------


def _draw_meta_column(ax, pollutant: str, year: int,
                      stdev: float, cc: float, crmse: float):
    """Render the Species/Domain/Model/Period header and the Stats footer."""
    ax.axis("off")

    head_kw = dict(transform=ax.transAxes, fontsize=10, va="top", ha="left")
    text_kw = dict(transform=ax.transAxes, fontsize=10, va="top", ha="left")

    y = 0.96
    line = 0.06

    ax.text(0.00, y, "Species:", **head_kw)
    ax.text(0.45, y, pollutant,        **text_kw); y -= line
    ax.text(0.00, y, "Period:",  **head_kw)
    ax.text(0.45, y, f"{year}",        **text_kw); y -= line * 1.8

    # ---- Stats footer (boxed) --------------------------------------------
    # Drawn as text on the otherwise-empty axes; framed by a light rectangle.
    box_y_top    = 0.34
    box_y_bottom = 0.06
    from matplotlib.patches import Rectangle
    ax.add_patch(Rectangle(
        (0.0, box_y_bottom), 1.0, box_y_top - box_y_bottom,
        facecolor="#f4f8fc", edgecolor="#bcd0e2", linewidth=0.8,
        transform=ax.transAxes, zorder=0,
    ))
    yb = box_y_top - 0.05
    ax.text(0.04, yb, "Stdev", fontsize=9.5, fontweight="bold",
            transform=ax.transAxes, va="top", ha="left")
    ax.text(0.40, yb, "CC",    fontsize=9.5, fontweight="bold",
            transform=ax.transAxes, va="top", ha="left")
    ax.text(0.65, yb, "CRMSE", fontsize=9.5, fontweight="bold",
            transform=ax.transAxes, va="top", ha="left")
    yb -= 0.08
    ax.text(0.04, yb, _fmt(stdev), fontsize=10, family="monospace",
            transform=ax.transAxes, va="top", ha="left")
    ax.text(0.40, yb, _fmt(cc),    fontsize=10, family="monospace",
            transform=ax.transAxes, va="top", ha="left")
    ax.text(0.65, yb, _fmt(crmse), fontsize=10, family="monospace",
            transform=ax.transAxes, va="top", ha="left")
    yb -= 0.08
    ax.plot([0.04, 0.10], [yb, yb], color=_DOT_COLOUR,
            transform=ax.transAxes, linewidth=2.5, zorder=5)
    ax.plot([0.07], [yb], marker="o", markersize=6, color=_DOT_COLOUR,
            transform=ax.transAxes, zorder=6, clip_on=False)
    ax.text(0.14, yb + 0.012, "stations", fontsize=9,
            transform=ax.transAxes, va="center", ha="left")


# -- Bottom count table -----------------------------------------------------


def _draw_count_table(ax, counts: dict, n_total: int):
    """Render the per-(area × type) count row with NbStats total.

    Column codes (left to right) match the DTL Taylor reference:
      UT, UB, UI, RT, RI, RB, ST, SI, SB, NbStats
    """
    ax.axis("off")

    column_codes = ["UT", "UB", "UI", "RT", "RI", "RB", "ST", "SI", "SB"]
    # Header row labels
    header = column_codes + ["NbStats"]
    values = [counts.get(c, 0) for c in column_codes] + [n_total]

    n_cols = len(header)
    # Distribute columns evenly across the axis.
    x_positions = np.linspace(0.02, 0.98, n_cols)

    label_kw = dict(transform=ax.transAxes, fontsize=10, fontweight="bold",
                    va="center", ha="center")
    val_kw   = dict(transform=ax.transAxes, fontsize=10, family="monospace",
                    va="center", ha="center")

    for x, h, v in zip(x_positions, header, values):
        ax.text(x, 0.75, h, **label_kw)
        ax.text(x, 0.25, str(v), **val_kw)

    # Faint underline between header and values.
    ax.plot([0.0, 1.0], [0.55, 0.55], color="#cccccc", linewidth=0.5,
            transform=ax.transAxes)


# -- Utilities --------------------------------------------------------------


def _fmt(v) -> str:
    """Numeric scalar → 3-decimal string; 'NaN' if not finite."""
    try:
        fv = float(v)
    except (TypeError, ValueError):
        return str(v)
    if not np.isfinite(fv):
        return "NaN"
    return f"{fv:.3f}"
