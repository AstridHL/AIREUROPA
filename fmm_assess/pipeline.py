"""
End-to-end orchestration (Tech Spec §8).

Single public entry point: ``run_assessment(config_path)``.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd

from fmm_assess import (
    aggregations, filters, indicators, io_model, io_obs, io_startup, uncertainty,
)
from fmm_assess.config import RunConfig, load_run_yaml
from fmm_assess.indicators import (
    AggregateResult, PerStationResult,
    aggregate as aggregate_indicators,
    compute_per_station,
)
from fmm_assess.plots.radar           import plot_radar
from fmm_assess.plots.target          import plot_target
from fmm_assess.plots.ts_report       import plot_ts_report
from fmm_assess.plots.scatter         import plot_scatter
from fmm_assess.plots.taylor          import plot_taylor
from fmm_assess.plots.scatter_dyneval import plot_scatter_dyneval
from fmm_assess.plots.bars            import plot_bars
from fmm_assess.plots.timeseries      import plot_timeseries

# Plotly counterparts live in the SAME module as the matplotlib functions
# above (one file per figure, two functions: `plot_<name>` and
# `plot_<name>_plotly`). The plotly imports are wrapped in a try/except so
# the pipeline still works if plotly isn't installed — it just skips the
# pltly/ output.
try:
    from fmm_assess.plots.radar           import plot_radar_plotly
    from fmm_assess.plots.target          import plot_target_plotly
    from fmm_assess.plots.ts_report       import plot_ts_report_plotly
    from fmm_assess.plots.scatter         import plot_scatter_plotly
    from fmm_assess.plots.taylor          import plot_taylor_plotly
    from fmm_assess.plots.scatter_dyneval import plot_scatter_dyneval_plotly
    from fmm_assess.plots.bars            import plot_bars_plotly
    from fmm_assess.plots.timeseries      import plot_timeseries_plotly
    _PLOTLY_AVAILABLE = True
except ImportError:
    _PLOTLY_AVAILABLE = False


logger = logging.getLogger(__name__)


@dataclass
class Results:
    config: RunConfig
    per_station: List[PerStationResult]
    aggregate: AggregateResult
    params_short: uncertainty.UncertaintyParams
    params_long: uncertainty.UncertaintyParams


# Sub-directory names for figure backends inside the run's outputs.dir.
# Mirrors the FORECAST tool conversion convention. CSVs and run.log
# stay at the top level of outputs.dir; only figures are routed below.
_MPLOTL_SUBDIR = "mplotl"   # matplotlib figures
_PLTLY_SUBDIR  = "pltly"    # plotly figures


def _save_fig(fig, out_dir: Path, base: str, formats, dpi: int):
    """Save a matplotlib figure under ``<out_dir>/mplotl/<base>.<fmt>``.

    Creates the subdirectory on demand. Pass the run's top-level
    outputs directory (``cfg.outputs.dir``) as ``out_dir`` — the
    ``mplotl/`` segment is appended internally so every call site
    can stay backend-agnostic.
    """
    mplotl_dir = out_dir / _MPLOTL_SUBDIR
    mplotl_dir.mkdir(parents=True, exist_ok=True)
    for fmt in formats:
        fig.savefig(mplotl_dir / f"{base}.{fmt}", dpi=dpi, bbox_inches="tight")


def _save_fig_plotly(fig, out_dir: Path, base: str, formats, dpi: int):
    """Save a plotly figure under ``<out_dir>/pltly/<base>.html`` (always)
    and ``<out_dir>/pltly/<base>.<fmt>`` for each requested static format
    (if the optional ``kaleido`` dependency is installed).

    HTML is the primary plotly output — self-contained, interactive,
    opens in any browser. PNG/PDF/SVG export needs ``kaleido``; if it's
    not installed we silently skip static export so the pipeline still
    produces the HTML.
    """
    pltly_dir = out_dir / _PLTLY_SUBDIR
    pltly_dir.mkdir(parents=True, exist_ok=True)
    # Always write a self-contained HTML.
    try:
        fig.write_html(str(pltly_dir / f"{base}.html"),
                       include_plotlyjs="cdn",
                       full_html=True)
    except Exception as e:
        logger.warning("Failed to write plotly HTML %s: %s", base, e)
        return
    # Optional static export via kaleido.
    for fmt in formats:
        try:
            fig.write_image(str(pltly_dir / f"{base}.{fmt}"),
                            width=fig.layout.width, height=fig.layout.height,
                            scale=max(1, int(dpi / 96)))
        except Exception as e:
            # kaleido not installed (or fmt unsupported) — HTML is fine on its own.
            logger.debug("Skipping plotly static %s export: %s", fmt, e)
            break  # don't keep trying other formats if kaleido is missing


def _write_per_station_csv(per_station, path: Path):
    rows = []
    for s in per_station:
        rows.append({
            "station": s.station,
            "station_type": s.station_type,
            "area_type": s.area_type,
            "n_valid_short": s.n_valid_short,
            "n_valid_long": s.n_valid_long,
            "mean_O": s.mean_O, "mean_M": s.mean_M,
            "sigma_O": s.sigma_O, "sigma_M": s.sigma_M,
            "R": s.R,
            "BIAS": s.BIAS, "RMSE": s.RMSE, "CRMSE": s.CRMSE,
            "O_bar": s.O_bar, "M_bar": s.M_bar,
            "D_short": s.D_short, "D_long": s.D_long,
            "MQI_short": s.MQI_short, "MQI_long": s.MQI_long,
            "TI_B": s.TI_B, "TI_R": s.TI_R, "TI_sigma": s.TI_sigma,
            "dWS_obs": s.dWS_obs, "dWS_mod": s.dWS_mod,
            "dWkWe_obs": s.dWkWe_obs, "dWkWe_mod": s.dWkWe_mod,
            "dDN_obs": s.dDN_obs, "dDN_mod": s.dDN_mod,
        })
    pd.DataFrame(rows).to_csv(path, index=False, float_format="%.6g")


def _write_summary_csv(agg: AggregateResult, run_id: str, path: Path):
    pd.DataFrame([{
        "run_id": run_id, "n_stations": agg.n_stations,
        "MQI_short_p90": agg.MQI_short_p90, "MQO_short_pass": agg.MQO_short_pass,
        "MQI_long_p90":  agg.MQI_long_p90,  "MQO_long_pass":  agg.MQO_long_pass,
        "TI_B_p90":      agg.TI_B_p90,      "TI_B_pass":      agg.TI_B_pass,
        "TI_R_p90":      agg.TI_R_p90,      "TI_R_pass":      agg.TI_R_pass,
        "TI_sigma_p90":  agg.TI_sigma_p90,  "TI_sigma_pass":  agg.TI_sigma_pass,
        "SI_RMSE":       agg.SI_RMSE,       "SI_RMSE_pass":   agg.SI_RMSE_pass,
        "SI_B":          agg.SI_B,          "SI_B_pass":      agg.SI_B_pass,
        "SI_R":          agg.SI_R,          "SI_R_pass":      agg.SI_R_pass,
        "SI_sigma":      agg.SI_sigma,      "SI_sigma_pass":  agg.SI_sigma_pass,
        "MPI_UB_RB":     agg.MPI_UB_RB,     "MPI_UB_RB_pass": agg.MPI_UB_RB_pass,
        "MPI_UT_UB":     agg.MPI_UT_UB,     "MPI_UT_UB_pass": agg.MPI_UT_UB_pass,
    }]).to_csv(path, index=False, float_format="%.6g")


def _write_coherence_csv(agg: AggregateResult, path: Path):
    # Long format: contrast, class, value, pass.
    rows = []
    for contrast in agg.MPI_coherence.index:
        for cls in agg.MPI_coherence.columns:
            v = agg.MPI_coherence.loc[contrast, cls]
            v = float(v) if pd.notna(v) else float("nan")
            p = agg.MPI_coherence_pass.loc[contrast, cls]
            p = bool(p) if pd.notna(p) else None
            rows.append({
                "contrast": contrast, "class": cls,
                "MPI": v, "pass": p,
            })
    pd.DataFrame(rows).to_csv(path, index=False, float_format="%.6g")


def run_assessment(config_path: str | Path) -> Results:
    """Top-level entry point."""
    cfg = load_run_yaml(config_path)
    out_dir = Path(cfg.outputs.dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Per-run file log.
    log_path = out_dir / "run.log"
    pkg_logger = logging.getLogger("fmm_assess")
    pkg_logger.setLevel(logging.INFO)
    fh = logging.FileHandler(log_path, mode="w", encoding="utf-8")
    fh.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s"))
    pkg_logger.addHandler(fh)

    logger.info("Starting run %s, pollutant=%s, year=%d, uncertainty=%s",
                cfg.run_id, cfg.pollutant, cfg.year, cfg.uncertainty_def)

    # --- IO --------------------------------------------------------------
    startup = io_startup.load_startup(cfg.inputs.startup_ini)
    if startup.year != cfg.year:
        logger.warning("startup.ini year (%d) differs from run.yaml year (%d); "
                       "using run.yaml year.", startup.year, cfg.year)
    stations = io_startup.filter_stations(
        startup, cfg.pollutant,
        list(cfg.include_station_types), list(cfg.include_area_types),
    )
    logger.info("Eligible stations after filter: %d", len(stations))

    obs_hourly = io_obs.load_dir(cfg.inputs.obs_dir, stations,
                                 cfg.pollutant, cfg.year)
    mod_hourly = io_model.load_model(cfg.inputs.model_file, stations,
                                     cfg.pollutant, cfg.year)
    logger.info("Loaded hourly: obs %s, mod %s",
                obs_hourly.shape, mod_hourly.shape)

    # --- Aggregations ----------------------------------------------------
    # The user-chosen 'time' (mqor column) drives the aggregation. When
    # unset, aggregate_* falls back to the FAIRMODE normative choice for
    # the pollutant (e.g. NO2 short → hourly, PM10 short → daily).
    obs_short = aggregations.aggregate_short(obs_hourly, cfg.pollutant, time=cfg.resolution_short)
    mod_short = aggregations.aggregate_short(mod_hourly, cfg.pollutant, time=cfg.resolution_short)
    obs_long = aggregations.aggregate_long(obs_hourly, cfg.pollutant, time=cfg.resolution_long)
    mod_long = aggregations.aggregate_long(mod_hourly, cfg.pollutant, time=cfg.resolution_long)

    # The Day/Night MPI (§3.7.3) needs hourly inputs, so it is only
    # meaningful when the short-term resolution is hourly. Compute that
    # from the chosen 'time' (with the normative fallback if unset).
    _effective_short_time = (
        cfg.resolution_short
        if cfg.resolution_short is not None
        else aggregations._DEFAULT_TIME_SHORT.get(cfg.pollutant.upper())
    )
    is_short_hourly = (
        _effective_short_time is not None
        and _effective_short_time.strip().lower() == "hourly"
    )

    # 75% rule per station, computed on short-term aggregation (the more
    # stringent in number-of-paired-values).
    kept_codes = filters.stations_meeting_capture(
        obs_short, mod_short, cfg.min_data_capture
    )
    logger.info("Stations passing %.0f%% rule: %d / %d",
                100 * cfg.min_data_capture, len(kept_codes), len(stations))
    if len(kept_codes) < cfg.min_stations:
        logger.warning(
            "Only %d stations after filtering — Guidance Document §5.2 "
            "recommends min %d. Reported 90th-percentile may be unreliable.",
            len(kept_codes), cfg.min_stations,
        )

    # Restrict.
    stations_kept = {c: stations[c] for c in kept_codes if c in stations}
    obs_short = obs_short.reindex(columns=kept_codes)
    mod_short = mod_short.reindex(columns=kept_codes)
    obs_long = obs_long.reindex(index=kept_codes)
    mod_long = mod_long.reindex(index=kept_codes)
    obs_hourly_kept = obs_hourly.reindex(columns=kept_codes)
    mod_hourly_kept = mod_hourly.reindex(columns=kept_codes)

    # --- Uncertainty params ----------------------------------------------
    params_short = uncertainty.load_uncertainty(
        pollutant=cfg.pollutant, aggregation="short",
        definition=cfg.uncertainty_def,
        measurement_type=cfg.measurement_type,
        override_csv=cfg.inputs.uncertainty,
        resolution=cfg.resolution_short,
    )
    params_long = uncertainty.load_uncertainty(
        pollutant=cfg.pollutant, aggregation="long",
        definition=cfg.uncertainty_def,
        measurement_type=cfg.measurement_type,
        override_csv=cfg.inputs.uncertainty,
        resolution=cfg.resolution_long,
    )
    logger.info("Uncertainty: %s, type=%s, β_short=%.3f, β_long=%.3f",
                cfg.uncertainty_def, cfg.measurement_type,
                params_short.beta, params_long.beta)

    # --- Per-station indicators ------------------------------------------
    per_station = compute_per_station(
        obs_short_hourly=obs_hourly_kept,
        mod_short_hourly=mod_hourly_kept,
        obs_short=obs_short, mod_short=mod_short,
        obs_long=obs_long, mod_long=mod_long,
        stations=stations_kept,
        params_short=params_short, params_long=params_long,
        is_short_hourly=is_short_hourly,
    )
    logger.info("Computed per-station indicators for %d stations", len(per_station))

    # --- Aggregate -------------------------------------------------------
    agg = aggregate_indicators(per_station, params_long, is_short_hourly)
    logger.info(
        "MQI_short_p90=%.3f (%s), MQI_long_p90=%.3f (%s)",
        agg.MQI_short_p90, "PASS" if agg.MQO_short_pass else "FAIL",
        agg.MQI_long_p90, "PASS" if agg.MQO_long_pass else "FAIL",
    )

    # --- CSV outputs -----------------------------------------------------
    _write_per_station_csv(per_station,
                           out_dir / f"per_station_{cfg.run_id}.csv")
    _write_summary_csv(agg, cfg.run_id,
                       out_dir / f"summary_{cfg.run_id}.csv")
    _write_coherence_csv(agg, out_dir / f"coherence_{cfg.run_id}.csv")

    # --- Figures ---------------------------------------------------------
    formats = cfg.outputs.formats
    dpi = cfg.outputs.dpi

    fig = plot_radar(per_station, agg, cfg.pollutant, cfg.year,
                     cfg.uncertainty_def, params_short, params_long)
    _save_fig(fig, out_dir, "radar", formats, dpi)
    if _PLOTLY_AVAILABLE:
        fig_plotly = plot_radar_plotly(per_station, agg, cfg.pollutant, cfg.year,
                                       cfg.uncertainty_def, params_short, params_long)
        _save_fig_plotly(fig_plotly, out_dir, "radar", formats, dpi)

    fig = plot_target(per_station, agg, cfg.pollutant, cfg.year,
                      cfg.uncertainty_def, params_short)
    _save_fig(fig, out_dir, "target", formats, dpi)
    if _PLOTLY_AVAILABLE:
        fig_plotly = plot_target_plotly(per_station, agg, cfg.pollutant, cfg.year,
                                        cfg.uncertainty_def, params_short)
        _save_fig_plotly(fig_plotly, out_dir, "target", formats, dpi)

    fig = plot_ts_report(per_station, agg, cfg.pollutant, cfg.year,
                         cfg.uncertainty_def)
    _save_fig(fig, out_dir, "ts_report", formats, dpi)
    if _PLOTLY_AVAILABLE:
        fig_plotly = plot_ts_report_plotly(per_station, agg, cfg.pollutant,
                                           cfg.year, cfg.uncertainty_def)
        _save_fig_plotly(fig_plotly, out_dir, "ts_report", formats, dpi)

    fig = plot_scatter(per_station, agg, params_long, cfg.pollutant,
                       cfg.year, cfg.uncertainty_def)
    _save_fig(fig, out_dir, "scatter", formats, dpi)
    if _PLOTLY_AVAILABLE:
        fig_plotly = plot_scatter_plotly(per_station, agg, params_long, cfg.pollutant,
                                         cfg.year, cfg.uncertainty_def)
        _save_fig_plotly(fig_plotly, out_dir, "scatter", formats, dpi)

    fig = plot_taylor(per_station, agg, cfg.pollutant, cfg.year)
    _save_fig(fig, out_dir, "taylor", formats, dpi)
    if _PLOTLY_AVAILABLE:
        fig_plotly = plot_taylor_plotly(per_station, agg, cfg.pollutant, cfg.year)
        _save_fig_plotly(fig_plotly, out_dir, "taylor", formats, dpi)

    fig = plot_scatter_dyneval(per_station, cfg.pollutant, cfg.year,
                               is_short_hourly)
    _save_fig(fig, out_dir, "scatter_dyneval", formats, dpi)
    if _PLOTLY_AVAILABLE:
        fig_plotly = plot_scatter_dyneval_plotly(per_station, cfg.pollutant,
                                                 cfg.year, is_short_hourly)
        _save_fig_plotly(fig_plotly, out_dir, "scatter_dyneval", formats, dpi)

    fig = plot_bars(per_station, cfg.pollutant, cfg.year)
    _save_fig(fig, out_dir, "bars", formats, dpi)
    if _PLOTLY_AVAILABLE:
        fig_plotly = plot_bars_plotly(per_station, cfg.pollutant, cfg.year)
        _save_fig_plotly(fig_plotly, out_dir, "bars", formats, dpi)

    # Time series: one per requested station code.
    for code in cfg.timeseries.stations:
        if code not in obs_hourly.columns or code not in mod_hourly.columns:
            logger.warning("Timeseries: station '%s' not in dataset, skipped", code)
            continue
        fig = plot_timeseries(
            code, obs_hourly[code], mod_hourly[code],
            cfg.pollutant, cfg.year, cfg.timeseries.show_obs,
        )
        _save_fig(fig, out_dir, f"timeseries_{code}", formats, dpi)
        if _PLOTLY_AVAILABLE:
            fig_plotly = plot_timeseries_plotly(
                code, obs_hourly[code], mod_hourly[code],
                cfg.pollutant, cfg.year, cfg.timeseries.show_obs,
            )
            _save_fig_plotly(fig_plotly, out_dir, f"timeseries_{code}",
                             formats, dpi)

    # Close all figures so Spyder's Plots pane doesn't accumulate.
    import matplotlib.pyplot as plt
    plt.close("all")

    pkg_logger.removeHandler(fh)
    fh.close()

    return Results(
        config=cfg,
        per_station=per_station,
        aggregate=agg,
        params_short=params_short,
        params_long=params_long,
    )
