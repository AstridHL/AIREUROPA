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

## Supported pollutants and time resolutions

fmm_assess covers every pollutant the AAQD lists with a data-quality
objective, and at every time resolution the AAQD specifies for it:

| pollutant | `term=short` time options | `term=long` time options |
|---|---|---|
| NO2 | `hourly`, `daily` | `annual` |
| O3 | `max daily 8hr mean` | `seasonal` |
| PM10 | `daily` | `annual` |
| PM25 | `daily` | `annual` |
| SO2 | `hourly`, `daily` | `annual` |
| CO | `daily`, `max daily 8hr mean` | — |
| benzene, lead, arsenic, cadmium, nickel, bap | — | `annual` |

Each cell maps one-to-one to a row in the bundled CSVs (see `data/` below),
and each row is selectable from the YAML via the `resolution_short` and
`resolution_long` fields. The mqor R package uses the same vocabulary
(`mqor::default_params$time`), so YAML names are interchangeable with mqor
parameter sets.

### How `resolution_*` works

Setting `resolution_short` and/or `resolution_long` in `run.yaml` pins the
**exact** CSV row used for the run — both the uncertainty parameters
(`U(O)`, β) and the temporal aggregation rule follow that choice, so
they cannot drift apart.

Worked example — same data, two different runs:

```yaml
# Run A: NO2 hourly MQI (FAIRMODE-normative)
pollutant: NO2
# resolution_short / resolution_long left unset

# Run B: NO2 daily MQI (AAQD daily LV = 50 µg/m³, informative)
pollutant: NO2
resolution_short: daily
resolution_long:  annual
```

In Run A, fmm_assess picks the *hourly* uncertainty row (LV=200 µg/m³,
β=3.2) and aggregates the model and obs hourly. In Run B, it picks the
*daily* row (LV=50 µg/m³, β=3.2) and aggregates by 24-h mean — both at
the loader and at the aggregator.

When `resolution_*` is unset:

- For NO2 / O3 / PM10 / PM2.5, fmm_assess uses the FAIRMODE-normative
  choice (NO2 short → hourly, PM10 short → daily, O3 short → d8h-max,
  O3 long → seasonal, everything else long → annual). Existing YAMLs
  written for the four classic FAIRMODE pollutants work unchanged.
- For SO2 and CO, where the AAQD lists multiple short-term DQOs without
  picking one as canonical, the pipeline raises a `ValueError` listing
  the choices. Set `resolution_short` explicitly.

Typos fail loudly: `resolution_short: weekly` produces a `KeyError`
naming the offending value — no silent fallback to a different row.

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
    ├── uncertainty_aaqd.csv     # AAQD Annex V Tables 1 & 2 in mqor schema
    │                            # (term;pollutant;time;type;rv_unit;rv;u_rv;u_phi;b)
    └── uncertainty_cen.csv      # mqor params.csv (verbatim)
                                 # (term;pollutant;time;type;rv_unit;rv;u_rv;a;b;status)
```

See `TECH_SPEC_fmm_assess.md` for the full specification.

## Notes

- Where IDL DTL and `mqor` disagree, `mqor` wins (see Tech Spec §7).
- Forecast-mode evaluation is **out of scope**; it is covered by the
  separate `fmf_eval` package.
- The Day-Night temporal-coherence MPIs require hourly aggregation; they
  fire whenever the effective short-term resolution is `hourly` (NO2 and
  SO2 by default, plus any future hourly pollutant) and are NaN
  otherwise.
