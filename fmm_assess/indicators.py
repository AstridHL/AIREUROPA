"""
Indicators (Tech Spec §7) — every quantity defined in the Guidance
Document §3.3, §3.4, §3.7.1, §3.7.2 and §3.7.3.

Master rule (mqor convention): every MQI / MPI denominator is

    D = sqrt(1 + β²) · RMSU_O

The factor sqrt(1 + β²) is *the* stringency adjustment. It is applied
identically for ``uncertainty_def: aaqd`` and ``uncertainty_def: cen``.
The only thing differing between the two is what RMSU_O evaluates to
(because U(O) is shaped differently — see ``uncertainty.py``).
"""
from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from typing import Dict, List, Literal, Optional, Sequence

import numpy as np
import pandas as pd

from fmm_assess import stats_core
from fmm_assess.uncertainty import UncertaintyParams, U_of_O, rmsu


logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Containers
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PerStationResult:
    """All per-station quantities for one run."""
    station: str
    station_type: str
    area_type: str
    n_valid_short: int
    n_valid_long: int

    # raw paired stats (short-term)
    mean_O: float
    mean_M: float
    sigma_O: float
    sigma_M: float
    R: float
    BIAS: float
    RMSE: float
    CRMSE: float

    # annual single-value (long-term)
    O_bar: float
    M_bar: float

    # denominators
    D_short: float
    D_long: float

    # MQI
    MQI_short: float
    MQI_long: float

    # Temporal MPIs (§7.4)
    TI_B: float
    TI_R: float
    TI_sigma: float

    # Dynamic-evaluation deltas — feed the SDE plot and the §7.7 MPIs
    dWS_obs: float
    dWS_mod: float
    dWkWe_obs: float
    dWkWe_mod: float
    dDN_obs: float
    dDN_mod: float


@dataclass(frozen=True)
class AggregateResult:
    """Run-level scalars + the 3×3 temporal-coherence grid."""
    n_stations: int

    MQI_short_p90: float
    MQO_short_pass: bool
    MQI_long_p90: float
    MQO_long_pass: bool

    TI_B_p90: float
    TI_B_pass: bool
    TI_R_p90: float
    TI_R_pass: bool
    TI_sigma_p90: float
    TI_sigma_pass: bool

    SI_RMSE: float
    SI_RMSE_pass: bool
    SI_B: float
    SI_B_pass: bool
    SI_R: float
    SI_R_pass: bool
    SI_sigma: float
    SI_sigma_pass: bool

    MPI_UB_RB: float
    MPI_UB_RB_pass: bool
    MPI_UT_UB: float
    MPI_UT_UB_pass: bool

    # 3 × 3 grid: rows ('seasonal','week','day'), cols ('industry','traffic','background')
    MPI_coherence: pd.DataFrame
    MPI_coherence_pass: pd.DataFrame


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _stringency(beta: float) -> float:
    """sqrt(1 + β²) — the mqor stringency factor."""
    if not np.isfinite(beta):
        return float("nan")
    return float(math.sqrt(1.0 + beta * beta))


def percentile_90(values: Sequence[float]) -> float:
    """
    90th-percentile by linear interpolation (Guidance Eq. 5 / mqor::mqo_percentile).

    Following the Guidance Document and the mqor R reference (which uses
    1-based indexing):

        n = floor(0.9 · N_s)                  (1-based rank)
        d = 0.9 · N_s - n
        p90 = x[n] + d · (x[n+1] - x[n])       (1-based x[1..N_s])

    Translated to 0-based Python (``arr_sorted[0..N_s-1]``):

        i0 = n - 1
        i1 = n
        p90 = arr_sorted[i0] + d · (arr_sorted[i1] - arr_sorted[i0])

    For values "smaller is better" (MQI, TI), the result is the worst-
    fulfilment number among the best 90 % of stations. Applied on the
    finite values only.
    """
    arr = np.asarray([v for v in values if np.isfinite(v)], dtype=float)
    if arr.size == 0:
        return float("nan")
    arr_sorted = np.sort(arr)
    n_s = arr_sorted.size
    if n_s == 1:
        return float(arr_sorted[0])
    target = 0.9 * n_s
    n_rank = int(math.floor(target))   # 1-based rank, per mqor::mqo_percentile
    d_interp = target - n_rank
    # 0-based Python indices: x[n] (1-based) == arr_sorted[n-1].
    i0 = max(min(n_rank - 1, n_s - 1), 0)
    i1 = max(min(n_rank,     n_s - 1), 0)
    return float(arr_sorted[i0] + d_interp * (arr_sorted[i1] - arr_sorted[i0]))


# ---------------------------------------------------------------------------
# Per-station: MQI, TI, dynamic-evaluation deltas
# ---------------------------------------------------------------------------


def _local_index(idx_utc: pd.DatetimeIndex, gmt_lag: int) -> pd.DatetimeIndex:
    """Convert a UTC index to local time by adding the station's gmt_lag."""
    return idx_utc.tz_convert(None) + pd.Timedelta(hours=gmt_lag) \
        if idx_utc.tz is not None else idx_utc + pd.Timedelta(hours=gmt_lag)


def _delta_winter_summer(values: pd.Series, gmt_lag: int) -> float:
    """mean(DJF) - mean(JJA) in local time."""
    if values.empty:
        return float("nan")
    local = _local_index(values.index, gmt_lag)
    djf = values.values[np.isin(local.month, [12, 1, 2])]
    jja = values.values[np.isin(local.month, [6, 7, 8])]
    djf = djf[~np.isnan(djf)]
    jja = jja[~np.isnan(jja)]
    if djf.size == 0 or jja.size == 0:
        return float("nan")
    return float(np.mean(djf) - np.mean(jja))


def _delta_week_weekend(values: pd.Series, gmt_lag: int) -> float:
    """mean(Mon-Fri) - mean(Sat-Sun) in local time."""
    if values.empty:
        return float("nan")
    local = _local_index(values.index, gmt_lag)
    week = values.values[local.dayofweek < 5]
    weekend = values.values[local.dayofweek >= 5]
    week = week[~np.isnan(week)]
    weekend = weekend[~np.isnan(weekend)]
    if week.size == 0 or weekend.size == 0:
        return float("nan")
    return float(np.mean(week) - np.mean(weekend))


def _delta_day_night(values: pd.Series, gmt_lag: int, is_hourly: bool) -> float:
    """mean(10:00–18:00) - mean(22:00–06:00) in local time. Hourly-only."""
    if not is_hourly or values.empty:
        return float("nan")
    local = _local_index(values.index, gmt_lag)
    h = local.hour
    day_mask = (h >= 10) & (h < 18)
    night_mask = (h >= 22) | (h < 6)
    day = values.values[day_mask]
    night = values.values[night_mask]
    day = day[~np.isnan(day)]
    night = night[~np.isnan(night)]
    if day.size == 0 or night.size == 0:
        return float("nan")
    return float(np.mean(day) - np.mean(night))


def compute_per_station(
    obs_short_hourly: pd.DataFrame,   # the *hourly* obs, used for the Δ
    mod_short_hourly: pd.DataFrame,   # the *hourly* mod, used for the Δ
    obs_short: pd.DataFrame,          # short-term aggregated obs (could be hourly itself)
    mod_short: pd.DataFrame,          # short-term aggregated mod
    obs_long: pd.Series,              # annual means
    mod_long: pd.Series,
    stations,                          # dict[code -> Station]
    params_short: UncertaintyParams,
    params_long: UncertaintyParams,
    is_short_hourly: bool,
) -> List[PerStationResult]:
    """Compute every per-station quantity. Returns one row per station."""
    rows: List[PerStationResult] = []
    common = sorted(
        set(obs_short.columns) & set(mod_short.columns)
        & set(obs_long.index) & set(mod_long.index)
        & set(stations.keys())
    )
    for code in common:
        st = stations[code]

        # Short-term paired arrays.
        O_s = obs_short[code].to_numpy(dtype=float)
        M_s = mod_short[code].to_numpy(dtype=float)
        finite_short = (~np.isnan(O_s)) & (~np.isnan(M_s))
        n_short = int(finite_short.sum())

        # Long-term single values.
        O_y = float(obs_long[code]) if code in obs_long.index else float("nan")
        M_y = float(mod_long[code]) if code in mod_long.index else float("nan")
        n_long = 1 if (np.isfinite(O_y) and np.isfinite(M_y)) else 0

        # Paired stats on short-term series.
        mean_O = stats_core.mean(O_s[finite_short]) if n_short else float("nan")
        mean_M = stats_core.mean(M_s[finite_short]) if n_short else float("nan")
        sigma_O = stats_core.sd(O_s[finite_short]) if n_short else float("nan")
        sigma_M = stats_core.sd(M_s[finite_short]) if n_short else float("nan")
        R = stats_core.pearson(M_s, O_s)
        b = stats_core.bias(M_s, O_s)
        r = stats_core.rmse(M_s, O_s)
        cr = stats_core.crmse(M_s, O_s)

        # Denominators (mqor: sqrt(1+β²) · RMSU_O).
        if n_short > 0:
            rmsu_short = rmsu(O_s[finite_short], params_short)
            D_short = _stringency(params_short.beta) * rmsu_short
        else:
            D_short = float("nan")

        if n_long > 0:
            rmsu_long = rmsu(np.array([O_y]), params_long)
            D_long = _stringency(params_long.beta) * rmsu_long
        else:
            D_long = float("nan")

        # MQI (Eqs. 1, 3).
        MQI_short = r / D_short if (D_short and np.isfinite(D_short) and D_short > 0) else float("nan")
        MQI_long = abs(M_y - O_y) / D_long if (D_long and np.isfinite(D_long) and D_long > 0) else float("nan")

        # Temporal MPIs (§7.4, mqor form).
        TI_B = (b / D_short) if (np.isfinite(b) and D_short and np.isfinite(D_short) and D_short > 0) else float("nan")
        if (np.isfinite(sigma_O) and np.isfinite(sigma_M) and np.isfinite(R)
                and D_short and np.isfinite(D_short) and D_short > 0):
            TI_R = math.sqrt(max(2.0 * sigma_O * sigma_M * (1.0 - R), 0.0)) / D_short
        else:
            TI_R = float("nan")
        TI_sigma = ((sigma_M - sigma_O) / D_short) if (np.isfinite(sigma_M) and np.isfinite(sigma_O)
                                                       and D_short and np.isfinite(D_short) and D_short > 0) else float("nan")

        # Dynamic-evaluation deltas, computed on the *hourly* series so the
        # Day/Night contrast is meaningful for NO2 (hourly short-term).
        if code in obs_short_hourly.columns and code in mod_short_hourly.columns:
            o_h = obs_short_hourly[code]
            m_h = mod_short_hourly[code]
            dWS_obs = _delta_winter_summer(o_h, st.gmt_lag)
            dWS_mod = _delta_winter_summer(m_h, st.gmt_lag)
            dWkWe_obs = _delta_week_weekend(o_h, st.gmt_lag)
            dWkWe_mod = _delta_week_weekend(m_h, st.gmt_lag)
            dDN_obs = _delta_day_night(o_h, st.gmt_lag, is_short_hourly)
            dDN_mod = _delta_day_night(m_h, st.gmt_lag, is_short_hourly)
        else:
            dWS_obs = dWS_mod = dWkWe_obs = dWkWe_mod = dDN_obs = dDN_mod = float("nan")

        rows.append(PerStationResult(
            station=code,
            station_type=st.station_type,
            area_type=st.area_type,
            n_valid_short=n_short,
            n_valid_long=n_long,
            mean_O=mean_O, mean_M=mean_M,
            sigma_O=sigma_O, sigma_M=sigma_M,
            R=R, BIAS=b, RMSE=r, CRMSE=cr,
            O_bar=O_y, M_bar=M_y,
            D_short=D_short, D_long=D_long,
            MQI_short=MQI_short, MQI_long=MQI_long,
            TI_B=TI_B, TI_R=TI_R, TI_sigma=TI_sigma,
            dWS_obs=dWS_obs, dWS_mod=dWS_mod,
            dWkWe_obs=dWkWe_obs, dWkWe_mod=dWkWe_mod,
            dDN_obs=dDN_obs, dDN_mod=dDN_mod,
        ))

    return rows


# ---------------------------------------------------------------------------
# Aggregations: SI, MPI gradients, temporal coherence
# ---------------------------------------------------------------------------


def _spatial_indicators(
    per_station: List[PerStationResult],
    params_long: UncertaintyParams,
) -> Dict[str, float]:
    """Compute SI_RMSE, SI_B, SI_R, SI_σ (§7.5).

    First reduce each station to its annual mean (already in O_bar / M_bar),
    then apply paired statistics across the station population.
    """
    O = np.array([s.O_bar for s in per_station], dtype=float)
    M = np.array([s.M_bar for s in per_station], dtype=float)
    finite = ~(np.isnan(O) | np.isnan(M))
    O = O[finite]
    M = M[finite]
    if O.size < 2:
        return {"SI_RMSE": float("nan"), "SI_B": float("nan"),
                "SI_R": float("nan"), "SI_sigma": float("nan")}

    rmse_sp = float(np.sqrt(np.mean((M - O) ** 2)))
    bias_sp = float(np.mean(M) - np.mean(O))
    # Spatial σ uses 1/(N_s − 1): the mqor::vec_sd `term="long"` form,
    # matching the Statistical-Indicators vignette (line 119) which writes
    # σ_{Ō}^{sp} with denominator √(N_s − 1).
    sigma_O_sp = float(np.std(O, ddof=1))
    sigma_M_sp = float(np.std(M, ddof=1))
    if sigma_O_sp > 0 and sigma_M_sp > 0:
        R_sp = float(np.corrcoef(M, O)[0, 1])
    else:
        R_sp = float("nan")

    # Denominator: sqrt(1+β²) · RMSU_Ō,sp
    rmsu_sp = rmsu(O, params_long)
    D_sp = _stringency(params_long.beta) * rmsu_sp
    if not (np.isfinite(D_sp) and D_sp > 0):
        return {"SI_RMSE": float("nan"), "SI_B": float("nan"),
                "SI_R": float("nan"), "SI_sigma": float("nan")}

    SI_RMSE = rmse_sp / D_sp
    SI_B = bias_sp / D_sp
    if np.isfinite(R_sp):
        SI_R = math.sqrt(max(2.0 * sigma_O_sp * sigma_M_sp * (1.0 - R_sp), 0.0)) / D_sp
    else:
        SI_R = float("nan")
    SI_sigma = (sigma_M_sp - sigma_O_sp) / D_sp

    return {"SI_RMSE": SI_RMSE, "SI_B": SI_B, "SI_R": SI_R, "SI_sigma": SI_sigma}


def _gradient_mpi(
    per_station: List[PerStationResult],
    params_long: UncertaintyParams,
    class_A_filter,
    class_B_filter,
    name: str,
) -> float:
    """MPI for a spatial gradient between two station classes (§7.6, Eqs. 13–14)."""
    A = [s for s in per_station if class_A_filter(s)]
    B = [s for s in per_station if class_B_filter(s)]
    if len(A) < 2 or len(B) < 2:
        logger.warning("MPI %s: insufficient stations (A=%d, B=%d); returning NaN",
                       name, len(A), len(B))
        return float("nan")

    OA = np.array([s.O_bar for s in A], dtype=float)
    MA = np.array([s.M_bar for s in A], dtype=float)
    OB = np.array([s.O_bar for s in B], dtype=float)
    MB = np.array([s.M_bar for s in B], dtype=float)

    OA = OA[~np.isnan(OA)]
    MA = MA[~np.isnan(MA)]
    OB = OB[~np.isnan(OB)]
    MB = MB[~np.isnan(MB)]
    if OA.size < 2 or OB.size < 2 or MA.size < 2 or MB.size < 2:
        logger.warning("MPI %s: NaN stations dropped, too few left", name)
        return float("nan")

    inc_mod = float(np.mean(MA) - np.mean(MB))
    inc_obs = float(np.mean(OA) - np.mean(OB))
    rmsu_A = rmsu(OA, params_long)
    rmsu_B = rmsu(OB, params_long)
    D_grad = _stringency(params_long.beta) * 0.5 * (rmsu_A + rmsu_B)
    if not (np.isfinite(D_grad) and D_grad > 0):
        return float("nan")
    return abs(inc_mod - inc_obs) / D_grad


def _coherence_mpi_for_cell(
    per_station_subset: List[PerStationResult],
    contrast: Literal["seasonal", "week", "day"],
    params_long: UncertaintyParams,
    cell_name: str,
) -> float:
    """One cell of the §7.7 3×3 grid (one contrast × one station-type class)."""
    if len(per_station_subset) < 2:
        logger.warning("MPI coherence cell %s: fewer than 2 stations, NaN", cell_name)
        return float("nan")

    if contrast == "seasonal":
        obs_vals = np.array([s.dWS_obs for s in per_station_subset], dtype=float)
        mod_vals = np.array([s.dWS_mod for s in per_station_subset], dtype=float)
    elif contrast == "week":
        obs_vals = np.array([s.dWkWe_obs for s in per_station_subset], dtype=float)
        mod_vals = np.array([s.dWkWe_mod for s in per_station_subset], dtype=float)
    elif contrast == "day":
        obs_vals = np.array([s.dDN_obs for s in per_station_subset], dtype=float)
        mod_vals = np.array([s.dDN_mod for s in per_station_subset], dtype=float)
    else:
        raise ValueError(contrast)

    finite = ~(np.isnan(obs_vals) | np.isnan(mod_vals))
    if finite.sum() < 2:
        logger.warning("MPI coherence cell %s: fewer than 2 paired finite values, NaN", cell_name)
        return float("nan")

    delta_obs = float(np.mean(obs_vals[finite]))
    delta_mod = float(np.mean(mod_vals[finite]))

    # RMSU_O over the class stations' annual means.
    O_bars = np.array([s.O_bar for s in per_station_subset], dtype=float)
    O_bars = O_bars[~np.isnan(O_bars)]
    if O_bars.size == 0:
        return float("nan")
    rmsu_class = rmsu(O_bars, params_long)
    D_class = _stringency(params_long.beta) * rmsu_class
    if not (np.isfinite(D_class) and D_class > 0):
        return float("nan")
    return abs(delta_mod - delta_obs) / D_class


def _coherence_grid(
    per_station: List[PerStationResult],
    params_long: UncertaintyParams,
    is_short_hourly: bool,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build the 3×3 grid of §7.7 MPIs and pass-fail flags."""
    contrasts = ["seasonal", "week", "day"]
    classes = ["industry", "traffic", "background"]
    class_to_st = {"industry": "industrial", "traffic": "traffic", "background": "background"}

    values = pd.DataFrame(index=contrasts, columns=classes, dtype=float)
    passes = pd.DataFrame(index=contrasts, columns=classes, dtype=object)

    for cls_lbl in classes:
        st_value = class_to_st[cls_lbl]
        subset = [s for s in per_station if s.station_type == st_value]
        for contrast in contrasts:
            cell_name = f"{contrast}-{cls_lbl}"
            if contrast == "day" and not is_short_hourly:
                # NaN by definition for non-hourly aggregations.
                values.loc[contrast, cls_lbl] = float("nan")
                passes.loc[contrast, cls_lbl] = pd.NA
                continue
            v = _coherence_mpi_for_cell(subset, contrast, params_long, cell_name)
            values.loc[contrast, cls_lbl] = v
            passes.loc[contrast, cls_lbl] = (v <= 1.0) if np.isfinite(v) else pd.NA

    return values, passes


def aggregate(
    per_station: List[PerStationResult],
    params_long: UncertaintyParams,
    is_short_hourly: bool,
) -> AggregateResult:
    """Build the run-level AggregateResult."""
    n = len(per_station)

    # MQI 90-th percentiles + pass flags.
    mqi_s_p90 = percentile_90([s.MQI_short for s in per_station])
    mqi_l_p90 = percentile_90([s.MQI_long for s in per_station])

    # TI 90-th percentiles use absolute values for the MPC check.
    ti_b_p90 = percentile_90([abs(s.TI_B) for s in per_station])
    ti_r_p90 = percentile_90([s.TI_R for s in per_station])  # already ≥ 0 by construction
    ti_s_p90 = percentile_90([abs(s.TI_sigma) for s in per_station])

    # Spatial MPIs.
    si = _spatial_indicators(per_station, params_long)

    # Gradient MPIs (§7.6).
    def _is_ub(s):
        return s.station_type == "background" and s.area_type == "urban"

    def _is_rb(s):
        return s.station_type == "background" and s.area_type == "rural"

    def _is_ut(s):
        return s.station_type == "traffic" and s.area_type == "urban"

    mpi_ub_rb = _gradient_mpi(per_station, params_long, _is_ub, _is_rb, "UB-RB")
    mpi_ut_ub = _gradient_mpi(per_station, params_long, _is_ut, _is_ub, "UT-UB")

    # Temporal-coherence grid (§7.7).
    coh_vals, coh_pass = _coherence_grid(per_station, params_long, is_short_hourly)

    def _ok(x, abs_check=False):
        if not np.isfinite(x):
            return False
        return (abs(x) <= 1.0) if abs_check else (x <= 1.0)

    return AggregateResult(
        n_stations=n,
        MQI_short_p90=mqi_s_p90, MQO_short_pass=_ok(mqi_s_p90),
        MQI_long_p90=mqi_l_p90, MQO_long_pass=_ok(mqi_l_p90),
        TI_B_p90=ti_b_p90, TI_B_pass=_ok(ti_b_p90),
        TI_R_p90=ti_r_p90, TI_R_pass=_ok(ti_r_p90),
        TI_sigma_p90=ti_s_p90, TI_sigma_pass=_ok(ti_s_p90),
        SI_RMSE=si["SI_RMSE"], SI_RMSE_pass=_ok(si["SI_RMSE"]),
        SI_B=si["SI_B"], SI_B_pass=_ok(si["SI_B"], abs_check=True),
        SI_R=si["SI_R"], SI_R_pass=_ok(si["SI_R"]),
        SI_sigma=si["SI_sigma"], SI_sigma_pass=_ok(si["SI_sigma"], abs_check=True),
        MPI_UB_RB=mpi_ub_rb, MPI_UB_RB_pass=_ok(mpi_ub_rb),
        MPI_UT_UB=mpi_ut_ub, MPI_UT_UB_pass=_ok(mpi_ut_ub),
        MPI_coherence=coh_vals, MPI_coherence_pass=coh_pass,
    )
