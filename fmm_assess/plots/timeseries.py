"""
Time series plot (Tech Spec §9.8; DTL Manual §TIME SERIES).

One figure per requested station. Hourly obs in black, model in colour.
Means annotated on the right.

NUTS-level aggregation is supported only if the startup file carries a
NUTS column (currently it does not — see Tech Spec §13 open issue 4).
"""
from __future__ import annotations

from typing import Iterable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def plot_timeseries(
    station_code: str,
    obs_hourly: pd.Series,
    mod_hourly: pd.Series,
    pollutant: str,
    year: int,
    show_obs: bool = True,
):
    """Render a single station's hourly obs/model overlay."""
    fig, ax = plt.subplots(figsize=(12, 4))

    if show_obs:
        ax.plot(obs_hourly.index, obs_hourly.values, color="black",
                linewidth=0.5, label="Obs")
    ax.plot(mod_hourly.index, mod_hourly.values, color="#d62728",
            linewidth=0.6, label="Model", alpha=0.85)

    obs_mean = float(np.nanmean(obs_hourly.values))
    mod_mean = float(np.nanmean(mod_hourly.values))

    ax.set_xlabel("UTC time")
    ax.set_ylabel(f"{pollutant} (µg/m³)")
    ax.set_title(f"Time series — {pollutant} {year}  |  station {station_code}")
    ax.legend(loc="upper right", fontsize=9)
    ax.grid(linestyle=":", alpha=0.3)

    info = f"⟨Obs⟩  = {obs_mean:.2f}\n⟨Model⟩ = {mod_mean:.2f}"
    ax.text(1.01, 0.5, info, transform=ax.transAxes, fontsize=9,
            family="monospace", va="center")

    fig.tight_layout()
    return fig
