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
objective. For each `(pollutant, term)`, one **default time resolution**
follows the FAIRMODE-normative choice — other rows in the CSVs can be
selected explicitly via `resolution_*` in the YAML.

| pollutant | `short` default | other `short` options | `long` default | other `long` options |
|---|---|---|---|---|
| NO2 | `hourly` | `daily` | `annual` | — |
| O3 | `max daily 8hr mean` | — | `seasonal` | — |
| PM10 | `daily` | — | `annual` | — |
| PM25 | `daily` | — | `annual` | — |
| SO2 | `hourly` | `daily` | `annual` | — |
| CO | `daily` | `max daily 8hr mean` | — | — |
| benzene, lead, arsenic, cadmium, nickel, bap | — | — | `annual` | — |

Each cell maps one-to-one to a row in the bundled CSVs (see `data/`
below). The mqor R package uses the same vocabulary
(`mqor::default_params$time`), so YAML names are interchangeable with
mqor parameter sets.

### How `resolution_*` works

Setting `resolution_short` and/or `resolution_long` in `run.yaml` pins
the **exact** CSV row used for the run — both the uncertainty parameters
(`U(O)`, β) and the temporal aggregation rule follow that choice, so
they cannot drift apart.

Worked example — same data, two different runs:

```yaml
# Run A: NO2 hourly MQI (FAIRMODE-normative)
pollutant: NO2
# resolution_short / resolution_long left unset → 'hourly' default picked

# Run B: NO2 daily MQI (AAQD daily LV = 50 µg/m³)
pollutant: NO2
resolution_short: daily
resolution_long:  annual
```

In Run A, fmm_assess picks the *hourly* uncertainty row (LV=200 µg/m³,
β=3.2) and aggregates the model and obs hourly. In Run B, it picks the
*daily* row (LV=50 µg/m³, β=3.2) and aggregates by 24-h mean — both at
the loader and at the aggregator.

When `resolution_*` is unset, fmm_assess always picks the
FAIRMODE-normative default for the pollutant (the first non-em-dash
column in the table above). Existing YAMLs that don't set
`resolution_*` continue to behave exactly as before.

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

## Inputs

**Observations** and **model results** are read symmetrically — each
can be supplied in either of two formats, and any combination is valid
(obs as CSV + model as NetCDF, both NetCDF, both CSV). fmm_assess
auto-detects the format from the path.

| Format | Layout | Recognised by |
|---|---|---|
| Per-station CSVs | A directory of `<StationName>.csv` (or `<StationCode>.csv`) files, columns `year;month;day;hour;<pollutant>;...`, missing-value flag `-999`, local times per the station's `GMTLag` in `startup.ini`. | path is a directory |
| DeltaTool NetCDF | A single `.cdf` / `.nc` / `.nc4` file with one variable per station (variable name = Station Name or Station Code), dims `(T, V)`, `V=1`. Local times shifted to UTC via `GMTLag`. | path ends in `.cdf` / `.nc` / `.nc4` |

In `run.yaml`, point `inputs.obs_dir` and `inputs.model_file` at
whichever form you have:

```yaml
inputs:
  startup_ini: ./startup.ini
  obs_dir:     ./obs                  # directory of per-station CSVs …
  # obs_dir:   ./OBS_TIME.cdf         # … or a single DeltaTool NetCDF
  model_file:  ./MODEL_TIME.cdf       # NetCDF …
  # model_file: ./mod                 # … or a directory of per-station CSVs
  uncertainty: null
```

The field name `obs_dir` is kept for backward compatibility — despite
the name, it also accepts a NetCDF file. End-to-end results are bit-
identical across all four format combinations.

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

46 tests, organised in two groups:

**Core tests (36)** cover the uncertainty curves (AAQD continuity at LV,
CEN behaviour at O=0 and O=RV, RMSU collapse), paired statistics
(Pythagoras identity, NaN handling), Eq. 5 90th-percentile interpolation,
all aggregations (NO2 passthrough, PM10 75 % rule, O3 8h-max, O3
seasonal), and an end-to-end pipeline run on a multi-station synthetic
NO2 fixture.

**mqor cross-check (10)** runs `test_mqor_demo.py` on the bundled
`mqor::demo_longterm` and `mqor::demo_shortterm` datasets (15 stations,
PM10, year 2025; copied verbatim from
[mqor/data-raw](https://code.europa.eu/jrcairqualitymodelling/mqor/-/tree/main/data-raw))
and asserts numerical equivalence with the mqor R reference to 5+
decimal places for every quantity `summarise_mqo_stats()` produces:
`bias`, `rmse`, `r`, `sd_obs`, `sd_mod`, `rmsu`, `mqi_90`, `si_rmse`,
`si_bias`, `si_cor`, `si_sd` (long), and `mqi_90`, `ti_bias_90`,
`ti_cor_90`, `ti_sd_90`, plus a per-site spot-check on station S1
covering `bias`, `rmse`, `rmsu`, `r`, `sd_obs`, `sd_mod`, `crmse`, `mqi`,
`ti_bias`, `ti_cor`, `ti_sd`, `ti_crmse` (short).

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
├── io_obs.py                    # observations: NetCDF or per-station CSV
├── io_model.py                  # model: NetCDF or per-station CSV
├── pipeline.py                  # end-to-end orchestration
├── plots/                       # 8 figure modules
└── data/
    ├── uncertainty_aaqd.csv     # AAQD Annex V Tables 1 & 2 in mqor schema
    │                            # (term;pollutant;time;type;rv_unit;rv;u_rv;u_phi;b)
    ├── uncertainty_cen.csv      # mqor params.csv (verbatim)
    │                            # (term;pollutant;time;type;rv_unit;rv;u_rv;a;b;status)
    └── demo/                    # mqor cross-check dataset
        ├── demo_longterm.csv    # mqor::demo_longterm, verbatim
        ├── demo_shortterm.csv   # mqor::demo_shortterm, verbatim
        └── README.md            # provenance note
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
