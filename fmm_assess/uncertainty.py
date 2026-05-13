"""
Measurement-uncertainty function U(O) - Tech Spec §5.

Two functional forms for U(O), selected via ``UncertaintyParams.definition``:

* ``"aaqd"`` - Directive 2024/2881 piecewise function (Guidance Document
  §3.3, Table 1):

      U(O) = U_phi + O · (U_LV - U_phi) / LV    if O <= LV
      U(O) =          O ·  U_LV          / LV   if O >  LV
      with U_LV = U_Ofix_LV_rel · LV.

* ``"cen"``  - CEN/TC 264/WG 43 smooth function (Guidance Document
  Annex 1; ``mqor`` ``scalar_uncer()``):

      U(O) = U_rv · sqrt( (1 - alpha²) · O² + alpha² · RV² )

Both branches return the absolute measurement uncertainty in µg/m³ at
the observation concentration O. The stringency factor β is **not**
applied here; β appears in the indicator denominator via
``sqrt(1 + β²)``.

The RMSU helper aggregates U(O) over a time series the same way for
both definitions — the mqor ``vec_rmsu()`` form:

    RMSU_O = sqrt( mean( U_of_O(O_t)² ) )

For the CEN curve this expands algebraically to
``U_rv · sqrt((1-α²)·(Ō²+σ²) + α²·RV²)`` (Guidance Document Annex 1
Eq. 22). The two forms are mathematically identical, so we simply call
``U_of_O`` and take the mean of squares — no separate branch needed.
"""
from __future__ import annotations

from dataclasses import dataclass
from importlib.resources import files
from math import nan
from pathlib import Path
from typing import Literal, Optional

import numpy as np
import pandas as pd


Definition = Literal["aaqd", "cen"]
Aggregation = Literal["short", "long"]
MeasurementType = Literal["fixed", "indicative"]


@dataclass(frozen=True)
class UncertaintyParams:
    """Parameters needed to compute U(O) for one pollutant + aggregation.

    Fields not relevant to the active definition are left as NaN.
    """
    pollutant: str
    aggregation: Aggregation
    definition: Definition
    measurement_type: MeasurementType = "fixed"
    beta: float = nan
    # AAQD branch
    U_Ofix_LV_rel: float = nan
    LV: float = nan
    U_phi: float = nan
    # CEN branch
    Urv: float = nan
    RV: float = nan
    alpha: float = nan


def _load_bundled_csv(definition: Definition) -> pd.DataFrame:
    fname = "uncertainty_aaqd.csv" if definition == "aaqd" else "uncertainty_cen.csv"
    res = files("fmm_assess.data").joinpath(fname)
    with res.open("r") as f:
        return pd.read_csv(f)


def _row_to_params(row, definition: Definition) -> UncertaintyParams:
    """Convert one CSV row into an UncertaintyParams object."""
    pollutant = str(row["pollutant"]).upper()
    aggregation = str(row["aggregation"]).lower()
    mtype = str(row["measurement_type"]).lower()
    beta = float(row["beta"])
    if definition == "aaqd":
        return UncertaintyParams(
            pollutant=pollutant,
            aggregation=aggregation,
            definition="aaqd",
            measurement_type=mtype,
            beta=beta,
            U_Ofix_LV_rel=float(row["U_Ofix_LV_rel"]),
            LV=float(row["LV"]),
            U_phi=float(row["U_phi"]),
        )
    return UncertaintyParams(
        pollutant=pollutant,
        aggregation=aggregation,
        definition="cen",
        measurement_type=mtype,
        beta=beta,
        Urv=float(row["Urv"]),
        RV=float(row["RV"]),
        alpha=float(row["alpha"]),
    )


def load_uncertainty(
    pollutant: str,
    aggregation: Aggregation,
    definition: Definition = "aaqd",
    measurement_type: MeasurementType = "fixed",
    override_csv: Optional[Path] = None,
) -> UncertaintyParams:
    """Return parameters for the requested pollutant/aggregation/type."""
    if override_csv is not None:
        df = pd.read_csv(override_csv)
    else:
        df = _load_bundled_csv(definition)
    poll = pollutant.upper()
    mask = (
        (df["pollutant"].str.upper() == poll)
        & (df["aggregation"].str.lower() == aggregation)
        & (df["measurement_type"].str.lower() == measurement_type)
    )
    sub = df.loc[mask]
    if sub.empty:
        raise KeyError(
            f"No {definition} uncertainty row for "
            f"pollutant={poll}, aggregation={aggregation}, "
            f"measurement_type={measurement_type}"
        )
    if len(sub) > 1:
        raise ValueError(
            f"Multiple {definition} uncertainty rows match "
            f"pollutant={poll}, aggregation={aggregation}, "
            f"measurement_type={measurement_type}"
        )
    return _row_to_params(sub.iloc[0], definition)


def U_of_O(O, params: UncertaintyParams) -> np.ndarray:
    """Absolute measurement uncertainty U(O) at concentration O, in µg/m³.

    Dispatches on ``params.definition``. NaN inputs propagate to NaN
    outputs. Negative concentrations are clamped to 0 for the piecewise
    AAQD branch (they should not occur in valid air-quality data, but a
    noisy zero line should not crash).
    """
    O_arr = np.asarray(O, dtype=float)

    if params.definition == "aaqd":
        LV = params.LV
        U_LV = params.U_Ofix_LV_rel * LV
        U_phi = params.U_phi
        with np.errstate(invalid="ignore"):
            O_pos = np.where(O_arr < 0, 0.0, O_arr)
            below = U_phi + O_pos * (U_LV - U_phi) / LV
            above = O_pos * U_LV / LV
            out = np.where(O_pos <= LV, below, above)
        return np.where(np.isnan(O_arr), np.nan, out)

    # CEN smooth form (mqor::scalar_uncer).
    inner = (1.0 - params.alpha ** 2) * (O_arr ** 2) + (params.alpha ** 2) * (params.RV ** 2)
    inner = np.where(inner < 0, 0.0, inner)
    return params.Urv * np.sqrt(inner)


def rmsu(O, params: UncertaintyParams) -> float:
    """Root-mean-square measurement uncertainty over a time series.

    The mqor ``vec_rmsu()`` form, applied uniformly for both AAQD and
    CEN curves:

        RMSU_O = sqrt( mean( U_of_O(O_t)² ) )

    over the finite values of ``O``. For a single-value input (e.g.
    long-term annual mean), this collapses to ``U_of_O(O)``.
    """
    O_arr = np.asarray(O, dtype=float)
    finite = O_arr[~np.isnan(O_arr)]
    if finite.size == 0:
        return float("nan")
    u = U_of_O(finite, params)
    return float(np.sqrt(np.mean(u ** 2)))
