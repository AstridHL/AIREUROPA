"""
Aggregations (Tech Spec §6).

Hourly UTC-indexed input → required temporal resolution per pollutant:

| pollutant | short-term            | long-term               |
|-----------|-----------------------|-------------------------|
| NO2       | hourly (no change)    | annual mean             |
| O3        | daily 8h-max          | seasonal mean (Apr–Sep) |
| PM10      | daily mean            | annual mean             |
| PM25      | daily mean            | annual mean             |

The 8h-max for O3 follows Annex IV §6 of Directive 2024/2881:
- An 8-hour running mean is valid if ≥ 6 of its 8 hourly values are valid.
- The daily 8h-max takes the maximum over the 24 running means starting
  at hours 17(d-1) through 16(d).
- A daily 8h-max is valid if ≥ 18 of its 24 running means are valid.

All inputs and outputs are wide DataFrames indexed by DatetimeIndex
(UTC for hourly, naive date for daily), columns = station codes.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def _daily_mean_capture(hourly: pd.DataFrame, min_capture: float = 0.75) -> pd.DataFrame:
    """Daily mean with a 75 % hourly-validity rule."""
    grp = hourly.groupby(hourly.index.floor("D"))
    counts = grp.count()
    means = grp.mean()
    # Mask days where fewer than min_capture × 24 hourly values are present.
    mask = counts >= int(np.ceil(min_capture * 24))
    out = means.where(mask, np.nan)
    out.index.name = "date"
    return out


def _running_8h_means(hourly: pd.DataFrame, min_capture: float = 6 / 8) -> pd.DataFrame:
    """Rolling 8-hour means, label = start hour. Min 6/8 valid hours."""
    # window=8, label at the right edge by default; we want the start hour.
    # Use min_periods=6 to require at least 6 of 8 valid values.
    roll = hourly.rolling(window=8, min_periods=int(np.ceil(min_capture * 8)))
    means = roll.mean()
    # Re-label to the start-hour of the window (shift back 7 positions).
    means = means.shift(-7)
    return means


def aggregate_short(hourly: pd.DataFrame, pollutant: str) -> pd.DataFrame:
    """Compute the short-term aggregation appropriate for the pollutant."""
    poll = pollutant.upper()
    if poll == "NO2":
        # Already hourly. Return a copy so callers can mutate safely.
        return hourly.copy()
    if poll in ("PM10", "PM25"):
        return _daily_mean_capture(hourly)
    if poll == "O3":
        # Per AAQD Annex IV §6: 8h running mean valid if 6/8 hrs valid;
        # the day's 8h-max takes the max over the 24 running means starting
        # at hours 17(d-1) through 16(d). Daily 8h-max valid if ≥ 18/24 of
        # its running means are valid.
        rmeans = _running_8h_means(hourly)
        # Each "day d" collects rmeans with start-hour in {17(d-1)..16(d)}
        # i.e. start_hour shifted by +7h → labelled "day d". We get this by
        # adding 7 hours to the running-mean index then flooring to D.
        labels = (rmeans.index + pd.Timedelta(hours=7)).floor("D")
        labels.name = "date"
        grp = rmeans.groupby(labels)
        max_vals = grp.max()
        counts = grp.count()
        mask = counts >= 18
        out = max_vals.where(mask, np.nan)
        out.index.name = "date"
        return out
    raise ValueError(f"Unsupported pollutant for short-term aggregation: {pollutant}")


def aggregate_long(hourly: pd.DataFrame, pollutant: str) -> pd.Series:
    """Long-term scalar per station (annual or seasonal mean)."""
    poll = pollutant.upper()
    if poll == "O3":
        # Seasonal mean, Apr 1 – Sep 30 inclusive.
        mask = (hourly.index.month >= 4) & (hourly.index.month <= 9)
        sub = hourly.loc[mask]
        return sub.mean(axis=0, skipna=True)
    # NO2, PM10, PM25 → annual mean.
    return hourly.mean(axis=0, skipna=True)
