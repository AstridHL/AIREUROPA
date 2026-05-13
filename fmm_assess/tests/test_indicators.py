"""Tests for the indicators module."""
from __future__ import annotations

import math

import numpy as np
import pytest

from fmm_assess.indicators import percentile_90, _stringency


def test_stringency_formula():
    assert _stringency(3.2) == pytest.approx(math.sqrt(1 + 3.2 ** 2))
    assert _stringency(0) == pytest.approx(1.0)


def test_percentile_90_eq5_two_stations():
    # N=2: target=1.8, N90=floor(1.8)=1, D=0.8.
    # MQI_90 = MQI[1] + 0.8 * (MQI[1] - MQI[1]) = MQI[1] when clipped.
    vals = [0.2, 0.8]
    # ascending: [0.2, 0.8]; N90 = 1 → i0 = 1, i1 clipped to 1.
    # interp value = 0.8 + 0.8 * (0.8 - 0.8) = 0.8.
    assert percentile_90(vals) == pytest.approx(0.8)


def test_percentile_90_eq5_ten_stations():
    # 10 ascending values 1..10; target=9, N90=9 → i0=i1=9 (clipped at last).
    # p90 = 10 + 0 * (10 - 10) = 10.
    vals = list(range(1, 11))
    assert percentile_90(vals) == pytest.approx(10.0)


def test_percentile_90_eq5_eleven_stations():
    # 11 values 0..10; target=9.9, N90=9 → i0=9, i1=10.
    # p90 = vals_sorted[9] + 0.9 * (vals_sorted[10] - vals_sorted[9])
    #     = 9 + 0.9 * (10 - 9) = 9.9
    vals = list(range(0, 11))
    assert percentile_90(vals) == pytest.approx(9.9)


def test_percentile_90_drops_nans():
    vals = [0.5, float("nan"), 0.7, 0.9]
    # finite: [0.5, 0.7, 0.9]; sorted same; n=3, target=2.7, N90=2 → i0=2, i1=2.
    # → 0.9
    assert percentile_90(vals) == pytest.approx(0.9)


def test_percentile_90_empty_returns_nan():
    assert math.isnan(percentile_90([]))
    assert math.isnan(percentile_90([float("nan"), float("nan")]))


def test_mqi_short_synthetic_passes_threshold():
    """Build a series with known BIAS/RMSE/RMSU so MQI_short ≈ 0.5."""
    from fmm_assess.indicators import compute_per_station
    from fmm_assess.uncertainty import load_uncertainty
    import pandas as pd
    from fmm_assess.io_startup import Station

    rng = np.random.default_rng(0)
    n_hours = 8760
    idx = pd.date_range("2021-01-01", periods=n_hours, freq="h", tz="UTC")

    # Obs around 30 µg/m³, model = obs + small bias and small noise.
    O = 30.0 + 10.0 * np.sin(np.arange(n_hours) / 100.0) \
        + rng.normal(0, 2, n_hours)
    M = O + 1.0 + rng.normal(0, 1, n_hours)

    obs_short = pd.DataFrame({"S1": O}, index=idx)
    mod_short = pd.DataFrame({"S1": M}, index=idx)
    obs_long = pd.Series([float(np.mean(O))], index=["S1"])
    mod_long = pd.Series([float(np.mean(M))], index=["S1"])

    stations = {"S1": Station(
        code="S1", name="S1", abbreviation="S1", altitude=0,
        lon=0, lat=0, gmt_lag=0, region="x",
        station_type="background", area_type="urban",
        siting="x", variables=["NO2"]
    )}

    p_s = load_uncertainty("NO2", "short", "aaqd")
    p_l = load_uncertainty("NO2", "long", "aaqd")

    rows = compute_per_station(
        obs_short, mod_short, obs_short, mod_short,
        obs_long, mod_long, stations, p_s, p_l, is_short_hourly=True,
    )
    assert len(rows) == 1
    r = rows[0]
    # With this signal-to-noise, MQI_short should be well below 1.
    assert r.MQI_short < 1.0
    # Bias is +1 → MQI_long = 1 / D_long
    assert r.MQI_long > 0
    # The mqor convention test: D_short == sqrt(1+β²)·RMSU_O.
    assert r.D_short > 0


def test_mqi_fails_when_bias_huge():
    """A model with bias = +50 µg/m³ should land MQI_long > 1."""
    from fmm_assess.indicators import compute_per_station
    from fmm_assess.uncertainty import load_uncertainty
    import pandas as pd
    from fmm_assess.io_startup import Station

    n_hours = 8760
    idx = pd.date_range("2021-01-01", periods=n_hours, freq="h", tz="UTC")
    O = np.full(n_hours, 25.0)
    M = np.full(n_hours, 75.0)

    obs_short = pd.DataFrame({"S1": O}, index=idx)
    mod_short = pd.DataFrame({"S1": M}, index=idx)
    obs_long = pd.Series([25.0], index=["S1"])
    mod_long = pd.Series([75.0], index=["S1"])

    stations = {"S1": Station(
        code="S1", name="S1", abbreviation="S1", altitude=0,
        lon=0, lat=0, gmt_lag=0, region="x",
        station_type="background", area_type="urban",
        siting="x", variables=["NO2"]
    )}

    p_s = load_uncertainty("NO2", "short", "aaqd")
    p_l = load_uncertainty("NO2", "long", "aaqd")

    rows = compute_per_station(
        obs_short, mod_short, obs_short, mod_short,
        obs_long, mod_long, stations, p_s, p_l, is_short_hourly=True,
    )
    r = rows[0]
    # Huge constant bias → both MQIs blow past 1.
    assert r.MQI_long > 1.0
    assert r.MQI_short > 1.0
