# fmm_assess — FAIRMODE Modelling-Assessment Evaluation Tool (Python)

Python port of the FAIRMODE **DeltaToolLight** assessment workflow, faithful
to:

- **JRC146736** — *FAIRMODE Guidance Document on Modelling Quality Objectives
  and Benchmarking* (Thunis et al., 2026), v4.0 / 2026-05-06.
- The **`mqor` R package** (numerical reference).
- **Directive (EU) 2024/2881** (AAQD).

Computes every indicator from §3.3, §3.4, §3.7.1, §3.7.2 and §3.7.3 of the
Guidance Document and renders eight diagnostic diagrams.

## Indicators

| Group              | Indicators                                            |
|--------------------|-------------------------------------------------------|
| Modelling Quality  | `MQI_short`, `MQI_long`                               |
| Temporal MPIs      | `TI_B`, `TI_R`, `TI_σ`                                |
| Spatial MPIs       | `SI_RMSE`, `SI_B`, `SI_R`, `SI_σ`                     |
| Spatial gradients  | `MPI_UB-RB`, `MPI_UT-UB`                              |
| Temporal coherence | `MPI_seasonal/week/day × {industry, traffic, background}` |

**Master formula (mqor convention).** Every indicator denominator is

```
D = sqrt(1 + β²) · RMSU_O
```

applied identically for AAQD and CEN. The *only* thing that differs between
`uncertainty_def: aaqd` and `uncertainty_def: cen` is the shape of `U(O)` —
piecewise (AAQD, Guidance §3.3) vs smooth (CEN, Guidance Annex 1).

## Install

```bash
pip install numpy pandas scipy matplotlib netCDF4 xarray PyYAML pydantic
# then drop the fmm_assess folder somewhere on PYTHONPATH, or:
pip install -e .
```

Python ≥ 3.10. Tested with `numpy 2.x`, `pandas 2.x`, `pydantic 2.x`.

## Run from Spyder

1. Edit `run.yaml` (see comments inline; spec §4.4).
2. Open `fmm_assess/cli.py`, set `CONFIG_PATH` to your run.yaml.
3. Press **F5**.

Figures appear in the Plots pane and on disk under `outputs.dir`.

## Run from IPython

```python
from fmm_assess.pipeline import run_assessment
res = run_assessment("./run.yaml")
print(res.aggregate.MQI_short_p90, res.aggregate.MQO_short_pass)
print(res.aggregate.MPI_coherence.round(3))
```

## Outputs

For run_id = `my_run`:

```
out/
├── per_station_my_run.csv         # one row per station: BIAS, RMSE, σ_O,
│                                  # σ_M, R, D_short, D_long, MQI_*, TI_*, Δs
├── summary_my_run.csv             # one-row aggregate: p90s, SI_*, MPIs, pass flags
├── coherence_my_run.csv           # 3×3 grid (seasonal/week/day × industry/traffic/background)
├── radar.png    target.png   ts_report.png   scatter.png
├── taylor.png   scatter_dyneval.png   bars.png   timeseries_*.png
└── run.log
```

## Tests

```bash
python -m pytest fmm_assess/tests -v
```

36 tests covering the uncertainty curves (AAQD continuity at LV, CEN
behaviour at O=0 and O=RV, RMSU collapse), paired statistics (Pythagoras
identity, NaN handling), Eq. 5 90th-percentile interpolation, all
aggregations (NO2 passthrough, PM10 75% rule, O3 8h-max, O3 seasonal),
and an end-to-end pipeline run on a 6-station synthetic NO2 fixture.

## Package layout

```
fmm_assess/
├── __init__.py
├── cli.py                       # F5 entry point for Spyder
├── config.py                    # YAML run config (pydantic v2)
├── uncertainty.py               # U(O): AAQD piecewise + CEN smooth
├── stats_core.py                # bias, rmse, crmse, corr, sd
├── indicators.py                # all §3 indicators, mqor convention
├── aggregations.py              # hourly → required aggregation
├── filters.py                   # 75 % rule
├── io_startup.py                # DeltaTool startup.ini reader
├── io_obs.py                    # per-station CSV reader
├── io_model.py                  # NetCDF + per-station CSV reader
├── pipeline.py                  # end-to-end orchestration
├── plots/                       # 8 figure modules
└── data/
    ├── uncertainty_aaqd.csv     # Guidance Document Table 1 + β values
    └── uncertainty_cen.csv      # mqor params.csv (normative)
```

See `TECH_SPEC_fmm_assess.md` for the full specification.

## Notes

- Where IDL DTL and `mqor` disagree, `mqor` wins (see Tech Spec §7).
- Forecast-mode evaluation is **out of scope**; it is covered by the
  separate `fmf_eval` package.
- AAQD does not specify a long-term O3 MQO; the pipeline falls back to
  the CEN long-term O3 row regardless of `uncertainty_def`, with a
  warning logged.
- The Day-Night temporal-coherence MPIs require hourly aggregation (NO2
  only); they are NaN for daily-aggregated pollutants (O3, PM10, PM25).
