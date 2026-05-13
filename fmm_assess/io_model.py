"""
Model-results reader (Tech Spec §4.3).

Two input formats auto-detected by extension:

* NetCDF (.cdf / .nc): DeltaTool layout. One variable per station,
  dimensions (T, V) where T is the number of hours in the year and V is
  often 1 (vertical level). Variable names match either Station Name or
  Station Code.
* Directory of per-station CSVs: same layout as observations
  (year;month;day;hour;<pollutant>;...;), one file per station.

Either way, the model series is local-time (per the station's GMT lag)
unless the NetCDF carries a UTC convention attribute; we conservatively
treat both as local-time and shift to UTC using the station's gmt_lag.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Mapping

import numpy as np
import pandas as pd

from fmm_assess.io_startup import Station
from fmm_assess.io_obs import _utc_hourly_index, _read_station_csv


logger = logging.getLogger(__name__)


def _is_netcdf(path: Path) -> bool:
    return path.suffix.lower() in (".cdf", ".nc", ".nc4")


def _load_netcdf(
    path: Path,
    stations: Mapping[str, Station],
    pollutant: str,
    year: int,
) -> pd.DataFrame:
    """Read DeltaTool-style NetCDF: one variable per station, dims (T, V)."""
    try:
        import netCDF4  # type: ignore
    except ImportError as exc:
        raise ImportError(
            "netCDF4 is required to read NetCDF model files. "
            "Install with: pip install netCDF4"
        ) from exc

    idx = _utc_hourly_index(year)
    out = pd.DataFrame(index=idx, columns=list(stations.keys()), dtype=float)

    with netCDF4.Dataset(path, "r") as nc:
        var_names = list(nc.variables.keys())
        var_upper = {v.upper(): v for v in var_names}
        for code, st in stations.items():
            # Try Station Name first, then Code.
            picked = None
            for key in (st.name, code, st.abbreviation):
                if key is None:
                    continue
                if key.upper() in var_upper:
                    picked = var_upper[key.upper()]
                    break
            if picked is None:
                continue
            arr = nc.variables[picked][:]
            arr = np.asarray(arr, dtype=float)
            # Squeeze the V dimension if present.
            if arr.ndim == 2:
                arr = arr[:, 0]
            # Replace -999 fills.
            arr = np.where(arr == -999, np.nan, arr)
            n_expected = len(idx)
            if arr.size < n_expected:
                # Pad with NaN; if more, truncate (sloppy files).
                padded = np.full(n_expected, np.nan, dtype=float)
                padded[: arr.size] = arr
                arr = padded
            elif arr.size > n_expected:
                arr = arr[:n_expected]

            # Build the local-time index, shift to UTC.
            local_idx = pd.date_range(
                start=pd.Timestamp(year=year, month=1, day=1, hour=0),
                periods=n_expected,
                freq="h",
            )
            utc_idx = (local_idx - pd.Timedelta(hours=st.gmt_lag)).tz_localize("UTC")
            s = pd.Series(arr, index=utc_idx)
            s = s[~s.index.duplicated(keep="first")]
            out[code] = s.reindex(idx)
    return out


def _load_csv_dir(
    model_dir: Path,
    stations: Mapping[str, Station],
    pollutant: str,
    year: int,
) -> pd.DataFrame:
    """Read a directory of per-station model CSVs (obs-like layout)."""
    idx = _utc_hourly_index(year)
    out = pd.DataFrame(index=idx, columns=list(stations.keys()), dtype=float)
    missing: list[str] = []
    for code, st in stations.items():
        candidates = [model_dir / f"{st.name}.csv", model_dir / f"{code}.csv"]
        path = next((p for p in candidates if p.exists()), None)
        if path is None:
            missing.append(st.name)
            continue
        try:
            s = _read_station_csv(path, pollutant, st.gmt_lag)
        except Exception as exc:
            logger.warning("model station %s (%s): %s", code, st.name, exc)
            continue
        out[code] = s.reindex(idx)
    if missing:
        logger.warning("model CSV missing for %d stations: %s", len(missing),
                       ", ".join(missing[:5]) + (" ..." if len(missing) > 5 else ""))
    return out


def load_model(
    path: Path,
    stations: Mapping[str, Station],
    pollutant: str,
    year: int,
) -> pd.DataFrame:
    """Auto-dispatch on path type (file vs directory, NetCDF vs CSV dir)."""
    p = Path(path)
    if p.is_dir():
        return _load_csv_dir(p, stations, pollutant, year)
    if _is_netcdf(p):
        return _load_netcdf(p, stations, pollutant, year)
    raise ValueError(f"Cannot infer model layout for {p}: not a directory and not NetCDF.")
