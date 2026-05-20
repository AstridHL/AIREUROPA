"""Time series — plotly version of plots/timeseries.py."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go


def plot_timeseries(
    station_code: str,
    obs_hourly: pd.Series,
    mod_hourly: pd.Series,
    pollutant: str,
    year: int,
    show_obs: bool = True,
):
    """Single-station hourly obs/model overlay with interactive zoom + range slider."""
    fig = go.Figure()

    if show_obs:
        fig.add_trace(go.Scatter(
            x=obs_hourly.index, y=obs_hourly.values,
            mode="lines", line=dict(color="black", width=0.6),
            name="Obs",
            hovertemplate="<b>Obs</b><br>%{x|%Y-%m-%d %H:%M}<br>%{y:.2f} µg/m³<extra></extra>",
        ))
    fig.add_trace(go.Scatter(
        x=mod_hourly.index, y=mod_hourly.values,
        mode="lines", line=dict(color="#d62728", width=0.6),
        name="Model", opacity=0.85,
        hovertemplate="<b>Model</b><br>%{x|%Y-%m-%d %H:%M}<br>%{y:.2f} µg/m³<extra></extra>",
    ))

    obs_mean = float(np.nanmean(obs_hourly.values))
    mod_mean = float(np.nanmean(mod_hourly.values))

    fig.add_annotation(
        x=1.0, y=1.0, xref="paper", yref="paper",
        xanchor="right", yanchor="top",
        text=(f"<span style='font-family:monospace'>"
              f"⟨Obs⟩   = {obs_mean:.2f}<br>"
              f"⟨Model⟩ = {mod_mean:.2f}</span>"),
        showarrow=False,
        bgcolor="white", bordercolor="#888888", borderwidth=0.5,
        align="left",
    )

    fig.update_xaxes(
        title="UTC time",
        rangeslider=dict(visible=True, thickness=0.05),
    )
    fig.update_yaxes(title=f"{pollutant} (µg/m³)")

    fig.update_layout(
        title=f"Time series — {pollutant} {year}  |  station {station_code}",
        width=1200, height=480,
        margin=dict(l=70, r=40, t=70, b=80),
        template="plotly_white",
        legend=dict(x=0.99, y=0.85, xanchor="right"),
        font=dict(family="Arial, Helvetica, sans-serif", size=11),
    )
    return fig
