"""
Bar plot (Tech Spec §9.7; DTL Manual §BAR PLOT).

Vertical bars: observation means. Coloured dots overlaid: model means.
Grouped by (station-type × area-type) class — DTL order:
UT, UI, UB, RT, RI, RB, ST, SI, SB.

  U = urban, R = rural, S = suburban
  T = traffic, I = industrial, B = background

Weighted means printed on the right.

This module provides both backends in the same file:

* :func:`plot_bars`           — matplotlib (PNG output)
* :func:`plot_bars_plotly`    — plotly     (HTML output)
"""
from __future__ import annotations

from typing import List

import matplotlib.pyplot as plt
import numpy as np

# Plotly is imported lazily at module level so that the matplotlib function
# above remains usable in environments where plotly is not installed. The
# `plot_bars_plotly` function below raises a clear error in that case.
try:
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
except ImportError:  # pragma: no cover
    go = None
    make_subplots = None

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


# ---------------------------------------------------------------------------
# Plotly counterpart
# ---------------------------------------------------------------------------

def plot_bars_plotly(
    per_station: List[PerStationResult],
    pollutant: str,
    year: int,
):
    """Interactive plotly counterpart of :func:`plot_bars`.

    Same DTL class order, same grey-bars + red-dot markers, same n=N
    annotations under each bar, and the same ⟨Obs⟩ / ⟨Mod⟩ aggregate-means
    block in the right-hand margin.
    """
    if go is None:
        raise RuntimeError("plotly is not installed")

    obs_means: list[float] = []
    mod_means: list[float] = []
    n_stats:   list[int]   = []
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

    finite_vals = [v for v in obs_means + mod_means if np.isfinite(v)]
    ymax = (max(finite_vals) if finite_vals else 1.0) * 1.15

    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=_CLASSES, y=obs_means,
        marker=dict(color="#bbbbbb",
                    line=dict(color="black", width=0.5)),
        width=0.7,
        name="Obs",
        customdata=n_stats,
        hovertemplate=(
            "<b>%{x}</b><br>"
            "obs mean: %{y:.2f} µg/m³<br>"
            "n stations: %{customdata}<extra></extra>"
        ),
    ))
    fig.add_trace(go.Scatter(
        x=_CLASSES, y=mod_means, mode="markers",
        marker=dict(symbol="circle", color="#d62728", size=12,
                    line=dict(color="black", width=1.2)),
        name="Model",
        hovertemplate=(
            "<b>%{x}</b><br>"
            "model mean: %{y:.2f} µg/m³<extra></extra>"
        ),
    ))

    for cls, n in zip(_CLASSES, n_stats):
        if n > 0:
            fig.add_annotation(
                x=cls, y=0, xref="x", yref="y",
                yshift=-22,
                text=f"n={n}",
                showarrow=False,
                font=dict(size=9),
                xanchor="center",
            )

    finite_obs = [v for v in obs_means if np.isfinite(v)]
    finite_mod = [v for v in mod_means if np.isfinite(v)]
    if finite_obs:
        fig.add_annotation(
            x=1.01, y=0.85, xref="paper", yref="paper",
            xanchor="left", yanchor="top",
            text=f"<span style='font-family:monospace'>"
                 f"⟨Obs⟩ = {np.mean(finite_obs):.2f}</span>",
            showarrow=False,
            font=dict(size=11, color="black"),
        )
    if finite_mod:
        fig.add_annotation(
            x=1.01, y=0.78, xref="paper", yref="paper",
            xanchor="left", yanchor="top",
            text=f"<span style='font-family:monospace'>"
                 f"⟨Mod⟩ = {np.mean(finite_mod):.2f}</span>",
            showarrow=False,
            font=dict(size=11, color="#b00020"),
        )

    fig.update_xaxes(
        title="Station class (Area × Type)",
        categoryorder="array", categoryarray=_CLASSES,
        showgrid=False, zeroline=False,
    )
    fig.update_yaxes(
        title=f"⟨{pollutant}⟩ (µg/m³)",
        range=[0, ymax],
        showgrid=True, gridcolor="#dddddd", griddash="dot",
        zeroline=True, zerolinecolor="black", zerolinewidth=1,
    )

    fig.update_layout(
        title=f"Class means — {pollutant} {year}",
        width=1000, height=620,
        margin=dict(l=80, r=180, t=70, b=90),
        template="plotly_white",
        showlegend=True,
        legend=dict(
            x=0.985, y=0.985, xanchor="right", yanchor="top",
            bgcolor="white", bordercolor="#cccccc", borderwidth=0.5,
            font=dict(size=10),
        ),
        font=dict(family="Arial, Helvetica, sans-serif", size=12),
        bargap=0.3,
    )
    return fig
