# fmm_assess — FAIRMODE Modelling-Assessment Evaluation Tool (Python)

Python port of the FAIRMODE **DeltaToolLight** assessment workflow, faithful
to:

- **JRC146736** — *FAIRMODE Guidance Document on Modelling Quality
  Objectives and Benchmarking* (Thunis et al., 2026), v4.0 / 2026-05-06.
- The **`mqor` R package** (numerical reference).
- **Directive (EU) 2024/2881** (AAQD).

Computes every indicator from §3.3, §3.4, §3.7.1, §3.7.2 and §3.7.3 of the
Guidance Document and renders eight diagnostic diagrams.

---

# Part 1 — Using the tool

## Install

```bash
pip install numpy pandas scipy matplotlib netCDF4 xarray PyYAML pydantic plotly
# optional: enables static PNG/PDF export of plotly figures (Chrome required)
pip install kaleido
# then drop the fmm_assess folder somewhere on PYTHONPATH, or:
pip install -e .
```

Python ≥ 3.10. Tested with `numpy 2.x`, `pandas 2.x`, `pydantic 2.x`,
`plotly 6.x`. `plotly` is required (every run produces interactive HTML
in `pltly/` alongside the static PNGs in `mplotl/`). `kaleido` is
optional — it only enables static-image export of plotly figures
(`.png`, `.pdf`, `.svg`); the HTML output is independent of it.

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
├── run.log
├── mplotl/                        # matplotlib figures (static PNG)
│   ├── radar.png   target.png   ts_report.png   scatter.png
│   ├── taylor.png  scatter_dyneval.png  bars.png
│   └── timeseries_*.png
└── pltly/                         # plotly figures (interactive HTML)
    ├── radar.html  target.html  ts_report.html  scatter.html
    ├── taylor.html scatter_dyneval.html bars.html
    └── timeseries_*.html
```

Figures are routed into backend-specific subdirectories, mirroring the
convention used in the FORECAST tool conversion:

- **`mplotl/`** — matplotlib figures. Static PNGs by default; other
  formats configurable via `outputs.formats` in `run.yaml`.
- **`pltly/`** — plotly figures. Self-contained interactive HTML
  (open in any browser; hover for indicator values, zoom, pan). If
  `kaleido` is installed *and* Chrome is available, the pipeline
  additionally writes the formats requested in `outputs.formats` as
  static images. If either is missing, the HTML is still produced —
  static export is silently skipped.

CSVs and `run.log` stay at the top of `outputs.dir` so post-processing
scripts can keep their existing paths. Every figure is produced in
both backends with **bit-identical numerical content** — `mplotl/radar.png`
and `pltly/radar.html` show the same indicators, the same dot positions,
the same pass/fail colouring; the difference is interactivity, not data.
This is enforced at the source-code level: the two backend functions
(`plot_<name>` and `plot_<name>_plotly`) live in the same module
(`fmm_assess/plots/<name>.py`) and share the same numerical helpers
(e.g. `_signed_x` for `TI_CRMSE` sign assignment in `target`).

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
├── plots/                       # figure modules — one .py per figure type;
│   └── *.py                     #   each file exposes BOTH backends:
│                                #     plot_<name>        → matplotlib (→ mplotl/)
│                                #     plot_<name>_plotly → plotly     (→ pltly/)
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

## Recent changes

**Backend unification (May 2026).** Each figure type now lives in a
single module under `fmm_assess/plots/`, exposing **both** backends as
two sibling functions in the same `.py` file:

| File | matplotlib | plotly |
|---|---|---|
| `plots/bars.py`            | `plot_bars`            | `plot_bars_plotly`            |
| `plots/radar.py`           | `plot_radar`           | `plot_radar_plotly`           |
| `plots/scatter.py`         | `plot_scatter`         | `plot_scatter_plotly`         |
| `plots/scatter_dyneval.py` | `plot_scatter_dyneval` | `plot_scatter_dyneval_plotly` |
| `plots/target.py`          | `plot_target`          | `plot_target_plotly`          |
| `plots/taylor.py`          | `plot_taylor`          | `plot_taylor_plotly`          |
| `plots/timeseries.py`      | `plot_timeseries`      | `plot_timeseries_plotly`      |
| `plots/ts_report.py`       | `plot_ts_report`       | `plot_ts_report_plotly`       |

The former `fmm_assess.plots.plotly` subpackage (with its shared
`_style.py`) has been removed; style constants and helper functions are
now inlined at module scope, prefixed `_pl_` on the plotly side to avoid
collisions with the matplotlib helpers. The pipeline imports both
backends from the unified modules:

```python
from fmm_assess.plots.target import plot_target, plot_target_plotly
```

plotly is imported lazily at module level (try/except), so the
matplotlib path remains usable when plotly is missing — the
`plot_<name>_plotly` functions raise a clear `RuntimeError` if invoked
without plotly installed.

**Plotly figure parity with matplotlib reference.** A round of visual
alignment brought the HTML output line-by-line with the PNG reference:

- *target.html* — no top title; integer-step ticks (-2,-1,0,1,2); black
  rectangular plot frame; quadrant labels (`TI_B ≥ 0`, `TI_B ≤ 0`,
  `TI_R ≥ TI_SD`, `TI_SD ≥ TI_R`) repositioned on the axes near the
  outer frame, with the side labels nudged slightly into the upper
  half-plane to match the PNG.
- *target.html* (bug fix) — `plot_target_plotly` now calls the same
  `_signed_x` helper as `plot_target`, so the sign convention for
  `TI_CRMSE` (`|σ_M − σ_O|` vs `√(2·σ_O·σ_M·(1−R))`) is identical
  across the two backends. Previously the plotly side used
  `σ_O·√(2·(1−R))`, which differed whenever `σ_M ≠ σ_O` and could
  flip the sign of `TI_CRMSE` for some stations, causing points to
  appear in the opposite half-plane between PNG and HTML.
- *taylor.html* — "Cor-Coef" italic label on the upper-right outer
  arc; integer-step ticks; "1" label at the right end of the x-axis;
  "stations" legend row with red dot under the Stdev/CC/CRMSE box;
  faint grey underline between header and value rows of the bottom
  count table.
- *ts_report.html* — Tukey boxplots (whiskers min..max, rect q25..q75,
  median tick) replace bare dot strips when ≥ 15 stations are
  available, matching matplotlib's `_draw_bar` switch logic.
  "no data" annotation in empty rows; grey "N/A" on the right when
  `p90` is non-finite.
- *scatter_dyneval.html* — split the Pearson-R header into two
  annotation entries so the vertical stacker accounts for both lines
  and the next entry no longer overlaps "across stations:".

**Gradient MPI realignment to DTL (May 2026).** The two spatial-gradient
indicators `MPI_UT_UB` and `MPI_UB_RB` (§3.7.3 Eqs. 13–14) previously
paired each near-source station with the **class-mean** of the reference
class (e.g. UT vs ⟨UB⟩). They now pair each near-source station with
its **geographically nearest** reference-class station, matching the
IDL DeltaToolLight convention (`DTLprog.pro` lines 498–531,
equirectangular distance). To support this, `PerStationResult` now
carries the station's `lat` and `lon` (populated from the startup
metadata). The normalising denominator is unchanged: still
√(1+β²)·U(Ō_s) using each near-source station's own `D_long`. Six
targeted unit tests in `tests/test_gradient_mpi.py` cover the new
selection logic, including the cases of multiple candidates at
different distances, distinct nearest references for different
near-source stations, and reference stations with missing coordinates.

**Comment correction in `indicators.py`.** The docstring of
`_coherence_mpi_for_cell` previously claimed that DTL's temporal
coherence denominator was `β·U(Ō)` (without the √(1+β²) factor).
That was wrong: DTL stores `betaH` / `betaY` already pre-multiplied to
`√(1+β²_CEN)` in `GoalsCriteria.pro`, so `betaY·critY` in DTL equals
`√(1+β²)·RMSU_O̅` — the same master denominator used by mqor and
fmm_assess. The corrected docstring states this explicitly.

---

# Part 2 — Indicators and plots reference

This part documents every quantity fmm_assess computes and every figure
it produces, with formulas, conventions and a brief reading guide for
each one. The mathematical reference is the FAIRMODE Guidance Document
v4.0 (JRC146736). Cross-references like *§3.7.1* point to that document.

## 2.1 Foundations

### Notation

For station *s* and time-step *t* (hourly or daily, depending on the
short-term aggregation):

- `O_t` — observed concentration at time *t* (µg/m³)
- `M_t` — modelled concentration at time *t* (µg/m³)
- `Ō_s`, `M̄_s` — annual mean of obs / model at station *s*
- `σ_O`, `σ_M` — temporal standard deviation of obs / model at station *s*
- `R` — Pearson correlation between obs and model at station *s*
- `BIAS = mean(M − O)`, `RMSE`, `CRMSE` — paired statistics (formulas
  in §2.2)
- `β_short`, `β_long` — stringency factors (AAQD Table 1)
- `U_O(O)` — maximum measurement uncertainty function (§2.3)
- `RMSU_O` — root-mean-square of `U_O(O_t)` over the time series

The bar (e.g. `Ō`) means *temporal* mean at a station; the superscript
*sp* (e.g. `σ_Ō^sp`) means *spatial* statistic across the network's
station means.

### Two time scales

Every indicator is computed for one of two terms:

- **Short term** — at each station, from the time series of hourly or
  daily values. Captures whether the model gets the timing of
  variations right. Uses `β_short`.
- **Long term** — at each station, from a single annual-mean value.
  Captures whether the model gets the absolute level right. Uses
  `β_long`.

For some indicators only one term is meaningful (e.g. the spatial
indicators SI_* are only defined for the long term, since they look
across stations).

### Master formula (the same denominator for everything)

Every indicator in fmm_assess uses the same denominator from §3.3 of the
Guidance Document:

$$
D \;=\; \sqrt{1 + \beta^2} \;\cdot\; \mathrm{RMSU}_O
$$

with `β = β_short` for short-term indicators and `β = β_long` for
long-term indicators. This factor `√(1+β²)` is the *stringency*
adjustment: it scales the uncertainty so that a model just within the
acceptable observation-plus-model error budget has indicator value = 1.
The pass/fail threshold is therefore **`indicator ≤ 1`** for every
indicator. The §3.7.3 coherence MPIs and the §3.7.2 gradient MPIs use
each station's own `U_O(Ō_s)` per-station — same formula, evaluated at
that station's annual mean.

### 90th-percentile rule (Eq. 5)

Most indicators come back as one value per station. To produce a single
network-level summary, fmm_assess takes the **90th percentile across
stations**, using the linear-interpolation formula from §3.4 Eq. 5:

```
N90 = floor(0.9 · N)
D90 = 0.9 · N − N90
p90 = sorted_vals[N90 − 1]
      + D90 · (sorted_vals[N90] − sorted_vals[N90 − 1])
```

(The R-style 1-indexing in the Guidance Document is translated to
0-indexed Python by shifting by 1; verified to match `mqor::mqo_percentile`
exactly.)

## 2.2 Core paired statistics

These are the building blocks. Every indicator below is some
combination of these quantities and `D`.

| Quantity | Formula | Notes |
|---|---|---|
| `BIAS` | `mean(M − O)` | Signed; positive ⇒ model over-predicts on average. |
| `RMSE` | `√(mean((M − O)²))` | Total error magnitude. |
| `CRMSE` | `√(mean(((M − M̄) − (O − Ō))²))` | "Centred" RMSE — error after removing both means. |
| `σ_O`, `σ_M` (temporal) | `√(mean((x − x̄)²))`, ddof = 0 | Population estimator (mqor `term="short"`). |
| `σ_Ō^sp`, `σ_M̄^sp` (spatial) | `√(Σ(x − x̄)² / (N − 1))`, ddof = 1 | Sample estimator (mqor `term="long"`). |
| `R` | Pearson correlation, `np.corrcoef(M, O)[0,1]` | Linear correlation, range −1 to +1. |

The three are linked by the Pythagoras identity used throughout the
Guidance Document:

$$
\mathrm{RMSE}^2 \;=\; \mathrm{BIAS}^2 \;+\; \mathrm{CRMSE}^2
\;=\; \mathrm{BIAS}^2 \;+\; \sigma_O^2 + \sigma_M^2 - 2\sigma_O\sigma_M R
$$

This identity is what makes the MQI decomposable into three independent
temporal MPIs (TI_B, TI_R, TI_σ) — see §2.5.

## 2.3 Measurement uncertainty `U_O(O)`

The denominator `D` depends on a curve `U_O(O)` giving the expected
measurement uncertainty as a function of concentration. fmm_assess
implements both definitions in the Guidance Document:

### AAQD piecewise (Guidance §3.3)

Two-segment linear curve from `U_∅` at `O = 0` to a fixed relative
uncertainty above the limit value `LV`:

$$
U_O(O) \;=\; \begin{cases}
U_\emptyset + O \cdot \dfrac{U_{O,\text{fix}}(LV) - U_\emptyset}{LV} & O \le LV \\[4pt]
O \cdot \dfrac{U_{O,\text{fix}}(LV)}{LV} & O > LV
\end{cases}
$$

For short-term PM10, PM2.5, O3, NO2, SO2 and CO the AAQD prescribes
specific `U_∅` values (4, 3, 10, 3, 5 µg/m³ and 0.5 mg/m³ respectively);
for everything else `U_∅ = U_{O,fix}(LV)`. Parameters live in
`data/uncertainty_aaqd.csv`.

### CEN smooth (Guidance Annex 1, Eq. 21)

Smooth combination of a proportional and a non-proportional component,
controlled by `α`:

$$
U_O(O) \;=\; U_{O,r}(RV) \;\cdot\; \sqrt{(1 - \alpha^2)\,O^2 \;+\; \alpha^2\,RV^2}
$$

Reduces to `α·U_O,r(RV)·RV` at `O = 0` and to `U_O,r(RV)·O` for very
large `O`. Parameters live in `data/uncertainty_cen.csv` (verbatim
copy of `mqor::default_params`).

### RMSU

For a time series of length `N`:

$$
\mathrm{RMSU}_O \;=\; \sqrt{\tfrac{1}{N} \sum_{t=1}^{N} U_O(O_t)^2}
$$

For a single annual-mean value `Ō`, `RMSU_O` collapses to `U_O(Ō)`.

## 2.4 Modelling Quality Indicator (MQI) — §3.3

The MQI is the headline indicator: it quantifies the total discrepancy
between modelled and observed concentrations, normalised by the
acceptable uncertainty budget. It comes in two flavours.

### Short-term MQI (§3.3 Eq. 1)

For each station, from the hourly/daily time series:

$$
\mathrm{MQI}^{\text{short}}_s \;=\; \frac{\mathrm{RMSE}_s}{\sqrt{1 + \beta_{\text{short}}^2}\;\mathrm{RMSU}_{O,s}}
$$

### Long-term MQI (§3.3 Eq. 3)

For each station, from the single annual-mean pair `(M̄_s, Ō_s)`:

$$
\mathrm{MQI}^{\text{long}}_s \;=\; \frac{|\bar{M}_s - \bar{O}_s|}{\sqrt{1 + \beta_{\text{long}}^2}\;U_O(\bar{O}_s)}
$$

### Network-level summary and MQO (§3.4)

The Modelling Quality Objective is:

$$
\mathrm{MQI}^{\text{short}}_{90} \le 1 \quad\text{and}\quad \mathrm{MQI}^{\text{long}}_{90} \le 1
$$

where the *90* subscript means the 90th percentile across stations
using Eq. 5. For each term, the network passes if at least 90% of
stations have `MQI ≤ 1`.

**How to interpret.** An MQI of 0 means perfect agreement; an MQI of 1
means the model error is exactly at the acceptable uncertainty limit;
an MQI greater than 1 means the model exceeds the uncertainty budget at
that station. The 90th-percentile rule allows for a small fraction of
poorly-modelled stations (network design constraints, atypical sites)
without invalidating the whole assessment.

## 2.5 Complementary temporal MPIs (TI_*) — §3.7.1

The MQI condenses three independent skills (bias, correlation,
amplitude) into one number. The TI_* triplet *decomposes* the
short-term MQI into those three skills:

$$
(\mathrm{MQI}^{\text{short}}_s)^2 \;=\; \mathrm{TI}_B^2 + \mathrm{TI}_R^2 + \mathrm{TI}_\sigma^2
$$

with denominator `D_short = √(1+β²_short) · RMSU_O`:

| Indicator | Formula | Sign | What it captures |
|---|---|---|---|
| `TI_B` | `BIAS / D_short` | signed | systematic offset (over/under-prediction) |
| `TI_R` | `√(2·σ_O·σ_M·(1−R)) / D_short` | ≥ 0 | timing skill (low R inflates this) |
| `TI_σ` | `(σ_M − σ_O) / D_short` | signed | amplitude skill (model too smooth → negative; too noisy → positive) |

### MPC

`MPC: |TI_B|_90 ≤ 1, |TI_R|_90 ≤ 1, |TI_σ|_90 ≤ 1` (Eq. 5 with absolute
values).

**Reading guide.** When `MQI > 1`, the TI_* triplet tells you *why*. A
high `TI_B` and low `TI_R`, `TI_σ` means the model has a systematic
offset but otherwise tracks the variations correctly — typically an
emission-inventory issue. A high `TI_σ` means the model is too smooth
or too noisy in amplitude — typically a mixing-height or
chemistry-mechanism issue. A high `TI_R` means the model gets the
*timing* wrong — typically a meteorology issue, a clock-offset bug, or
a wrong diurnal-cycle parameterisation.

## 2.6 Complementary spatial MPIs (SI_*) — §3.7.2

To assess how well the model reproduces *spatial* variation across the
network, fmm_assess first reduces each station to its annual mean and
then computes the same statistics — but *across* stations rather than
*along* time. The denominator uses `β_long`:

$$
D^{\text{sp}} \;=\; \sqrt{1 + \beta_{\text{long}}^2}\;\mathrm{RMSU}_{\bar{O}^{\text{sp}}}
$$

| Indicator | Formula | Sign |
|---|---|---|
| `SI_RMSE` | `RMSE^sp / D^sp` | ≥ 0 |
| `SI_B` | `BIAS^sp / D^sp` | signed |
| `SI_R` | `√(2·σ_Ō^sp·σ_M̄^sp·(1−R^sp)) / D^sp` | ≥ 0 |
| `SI_σ` | `(σ_M̄^sp − σ_Ō^sp) / D^sp` | signed |

These are **single scalars per run**, not per-station — they describe
the network as a whole. There is no 90th-percentile step because there's
only one value to begin with.

**Reading guide.**

- `SI_B`: does the model systematically over- or under-predict across
  the network as a whole? Positive ⇒ all stations modelled too high.
- `SI_R`: does the spatial *pattern* match? A low correlation means
  the model puts the hotspots in the wrong places.
- `SI_σ`: does the network have the right *spatial spread*? A negative
  value means the model gives almost the same concentration at every
  station while the observations show clear gradients.
- `SI_RMSE`: the total spatial error budget — combines all three above.

## 2.7 Spatial gradient MPIs (UT-UB, UB-RB) — §3.7.2

These check whether the model reproduces *expected* gradients between
station types — e.g. urban-traffic vs urban-background (UT-UB) and
urban-background vs rural-background (UB-RB).

Per-station-then-p90 implementation (DTL convention,
`DTLprog.pro` lines 498–531): for each station *s* in the
"near-source" class (UT for UT-UB, UB for UB-RB), find the
**geographically nearest** station *r* of the reference class using
the equirectangular distance

$$
d_{s,r}^2 \;=\; (\phi_s - \phi_r)^2 \;+\; \bigl[(\lambda_s - \lambda_r)\cos\bar\phi_{s,r}\bigr]^2
$$

(with $\phi$ = latitude, $\lambda$ = longitude, $\bar\phi_{s,r}$ the
midpoint latitude), then form the normalised gradient

$$
\mathrm{MPI}^{\text{grad}}_s \;=\; \frac{\bigl|(\bar{M}_s - \bar{M}_{r^*(s)}) - (\bar{O}_s - \bar{O}_{r^*(s)})\bigr|}{\sqrt{1 + \beta_{\text{long}}^2}\;U_O(\bar{O}_s)}
$$

where $r^*(s) = \arg\min_r d_{s,r}$. The cell scalar is the
**90th percentile** across the near-source stations. Each near-source
station produces its own MPI; `ts_report.png` shows the per-station
distribution behind every cell scalar.

**Reading guide.** A high UT-UB MPI means the modelled traffic-vs-
background contrast does not match observations — usually a sign of
unresolved street-canyon effects or a misspecified emission inventory
for road transport. A high UB-RB MPI means the modelled urban-vs-rural
contrast is off — typically a regional-background or urban-emissions
issue.

## 2.8 Temporal-coherence MPIs (3×3 grid) — §3.7.3

These check whether the model reproduces three temporal *contrasts*
that matter for policy:

- **Seasonal** — winter (DJF) minus summer (JJA) means.
- **Week vs weekend** — weekday minus weekend means.
- **Day vs night** — 10:00–18:00 minus 22:00–06:00 means (local time;
  hourly aggregation only).

Each contrast is split by station type (industry, traffic, background),
giving a **3×3 grid**. For each station *s* in a given (contrast, class)
cell:

$$
\Delta_s \;=\; \frac{\left|(\bar{M}^{\text{high}}_s - \bar{O}^{\text{high}}_s) - (\bar{M}^{\text{low}}_s - \bar{O}^{\text{low}}_s)\right|}{\sqrt{1 + \beta_{\text{long}}^2}\;U_O(\bar{O}_s)}
$$

(where "high/low" are e.g. winter/summer or weekday/weekend). The cell
scalar is `percentile_90` across the class's stations.

**Reading guide.** A high seasonal-background MPI suggests the model
gets the seasonal cycle of regional-background concentrations wrong —
e.g. wintertime stagnation under-resolved, or summertime O3
chemistry off. A high week-traffic MPI suggests the model's weekday
emission profile for road transport is misspecified. A high day-night
background MPI flags issues with the model's mixing-height or
nocturnal-boundary-layer scheme.

## 2.9 Plots — what each one shows and how to read it

fmm_assess produces eight diagrams per run, each rendered in two
backends: **matplotlib** (static PNG under `mplotl/`) and **plotly**
(interactive HTML under `pltly/`). The numerical content is identical
between the two; the plotly version adds hover tooltips with per-station
indicator values, zoom/pan, and an interactive legend. The
subsections below show the matplotlib filenames for readability —
the plotly equivalent is the same name with `.html` extension.

### 2.9.1 `target.png` — short-term Target plot (§3.6.2)

**What it shows.** One dot per station on the dimensionless Target
diagram. The axes are `TI_CRMSE` (x, signed by σ/R dominance) and
`TI_BIAS` (y). The grey unit disc is the MQO-fulfilment zone — points
inside have `MQI_short ≤ 1`. Side panel lists:

- `MQI_short,90th` and `MQI_long,90th` with pass/fail (green if ≤ 1,
  red if > 1).
- Uncertainty parameters used (α, β, RV, U_Or(RV) for CEN; β, LV,
  U_φ, U_Of(LV)/LV for AAQD).
- The three temporal MPIs `TI_B`, `TI_R`, `TI_σ`.
- Uncertainty definition footer (AAQD / CEN).

**How to read.**

- **Dots inside the disc** → model passes the MQO at that station.
- **Dots outside the disc** → model fails the MQO at that station.
- **Quadrant location** tells you the *failure mode*:
  - Right half ⇒ amplitude error dominates (σ).
  - Left half ⇒ timing error dominates (R).
  - Upper half ⇒ positive bias (model > obs).
  - Lower half ⇒ negative bias.
- The MQO passes overall if at least 90% of dots are inside the disc.

### 2.9.2 `scatter.png` — long-term Scatter plot (§3.6.1)

**What it shows.** One dot per station: x = observed annual mean, y =
modelled annual mean. A black 1:1 line through the origin marks
perfect agreement; a light-blue acceptance corridor (bounded by curved
blue edges at `O ± √(1+β²)·U_O(O)`) marks the MQO-fulfilment region for
the long term. Side panel mirrors the target plot but for the long
term: MQI_long pass/fail (green/red), uncertainty parameters with
`_long` subscripts, and the four spatial indicators SI_RMSE, SI_B,
SI_R, SI_σ.

**How to read.**

- **Dot on the 1:1 line** → model gets the annual mean exactly right at
  that station.
- **Dot above the line** → model over-predicts the annual mean.
- **Dot below the line** → model under-predicts.
- **Dot inside the blue corridor** → model passes `MQI_long ≤ 1` at
  that station.
- **Dot outside the corridor** → model fails the long-term MQO at that
  station.
- The corridor widens with concentration: lower concentrations have
  larger relative uncertainty, so larger absolute deviations are
  tolerated at high `O`.

### 2.9.3 `radar.png` — Radar plot (GMD 18 4231 2025)

**What it shows.** A 19-axis polar plot, one axis per indicator,
ordered (clockwise from top) following de Meij et al. (2025, GMD):
MQI_HD, MQI_YR, TI_B, TI_R, TI_σ, then the nine coherence axes (W-S
× {T,I,B}, Wk-We × {T,I,B}, D-N × {T,I,B}), then the spatial MPIs
(SI_B, SI_R, SI_σ), then the spatial gradients (UT-UB, UB-RB). The
pale-grey unit disc marks the MPC-fulfilment region. Side panel: N
stations, year, pollutant, both short- and long-term uncertainty
parameters, MQI pass/fail (green/red), and uncertainty definition.

**How to read.**

- **Polygon entirely inside the unit disc** → every indicator passes
  its MPC. Good model performance across the board.
- **Polygon spikes that cross the unit boundary** → those specific
  indicators fail their MPC. Read the axis label to know which.
- The radar is a **diagnostic dashboard**: one glance tells you which
  family of errors dominates. If the polygon spikes only in the
  coherence axes (seas/week/day), the model has a *temporal-pattern*
  problem; if it spikes only in the spatial axes (SI_*, UT-UB, UB-RB),
  the model has a *spatial-pattern* problem.

### 2.9.4 `ts_report.png` — Temporal-Spatial Report (§9.3)

**What it shows.** Horizontal-bar diagram, one row per indicator. The
green band marks `|x| ≤ 1` (MPC-fulfilment). Within each row:

- **TI_B / TI_R / TI_σ rows** — one blue dot per station; ≥ 15
  stations switches to a Tukey box (quartiles + whiskers).
- **SI_* rows** — single dot at the run-level scalar.
- **MPI_UT-UB / MPI_UB-RB rows** — one dot per near-source station,
  showing the per-station distribution behind the cell scalar.
- **9 coherence-grid rows** — one dot per station in the class,
  showing the per-station `|Δ_s|` values.
- **Black vertical tick** in every row marks the 90th-percentile (the
  cell scalar). The rightmost column prints this value in green
  (MPC fulfilled) or red (failed).

**How to read.** The plot answers two questions at once:

1. *Is each indicator under control?* — look at where the black p90
   tick lands relative to the green/red boundary at `x = 1`.
2. *Why?* — look at the distribution of dots. A tight cluster around
   the p90 means consistent behaviour across the network. A wide
   spread means heterogeneous behaviour: some stations are fine, others
   are problematic. Use the spread to decide whether the cell-level
   pass/fail is robust or driven by a few outlier stations.

### 2.9.5 `taylor.png` — Assessment Taylor Plot (§9.5)

**What it shows.** Quarter-circle Taylor diagram with normalised
`σ_M/σ_O` on both axes and correlation as the angular coordinate. One
red dot per station. The black `×` at (1, 0) is the reference (perfect
agreement). Iso-CRMSE dotted arcs are centred on the `×`. Footer
shows the median across stations of `σ_M/σ_O`, correlation, and
`CRMSE/σ_O`. The bottom row tabulates station counts by
(area × station-type): UT, UB, UI, RT, RI, RB, ST, SI, SB, NbStats.

**How to read.**

- **Distance from origin** → does the model have the right *amplitude*?
  Dots on the 1.0 arc match the observed variability; dots inside are
  too smooth; dots outside are too noisy.
- **Angle from the horizontal axis** → does the model get the *timing*
  right? Dots close to the right axis have high correlation; dots
  toward the top of the quadrant have low correlation.
- **Distance from the `×`** → total residual error. Dots close to the
  `×` are well-modelled stations.
- The Taylor plot is **blind to bias** (it uses centred RMSE). Check
  the scatter or bars plot for bias information.

### 2.9.6 `scatter_dyneval.png` — Dynamic-Evaluation Scatter (§9.6)

**What it shows.** Up to three panels — one per temporal contrast
(Winter-Summer, Weekdays-Weekend, Day-Night). The third panel only
appears for hourly aggregation. Each panel:

- x-axis = observed Δ (e.g. winter mean minus summer mean) at each
  station.
- y-axis = modelled Δ at each station.
- Dashed grey 1:1 line through the origin.
- Dots coloured by station type.
- Pearson R across stations annotated in the corner.

Side panel: cross-station R for each contrast, run metadata, and
station-type legend.

**How to read.**

- **Dot on the 1:1 line** → model gets the rhythm size right at that
  station.
- **Dot above the line** → model exaggerates the rhythm.
- **Dot below the line** → model underestimates the rhythm.
- **High R, dots off the line** → model gets the *ranking* of stations
  right but the absolute rhythm size wrong (often an emissions issue).
- **Low R** → no relationship between modelled and observed rhythms (a
  serious diagnostic, usually a meteorology or chemistry issue).
- **Colour clusters** (all dots of one station type off in the same
  direction) → station-type-specific problem; check the corresponding
  emission profile.

### 2.9.7 `bars.png` — Bar plot (§9.7)

**What it shows.** Vertical bars per station: observation annual mean
(grey bars). Coloured dots overlaid: model annual mean. Stations are
grouped/coloured by station type or area type. Useful for visualising
the absolute value of bias at each individual site.

**How to read.**

- **Dot above the bar** → model over-predicts at that station.
- **Dot below the bar** → model under-predicts.
- Combine with `target.png` (which is normalised) to distinguish
  absolute from normalised performance.

### 2.9.8 `timeseries_<station>.png` — Time series (§9.8)

**What it shows.** One figure per requested station: hourly (or daily)
observations in black, model in colour, overlaid over the full year.
Useful for visualising specific pollution events, model spin-up
behaviour, or seasonal patterns at a single site.

**How to read.** This is the most diagnostic plot but the slowest to
read. Use it to investigate specific stations flagged by the radar/
target/ts_report — e.g. a station with very high `TI_R` shows
desynchronised peaks in this plot.

## 2.10 Reading the indicator outputs

The three CSV files in `out/` give the raw numbers behind every plot:

- **`per_station_<run>.csv`** — one row per station. Columns: station
  code, type, area, count of valid time-steps, `BIAS`, `RMSE`, `σ_O`,
  `σ_M`, `R`, `CRMSE`, `Ō`, `M̄`, `D_short`, `D_long`, `MQI_short`,
  `MQI_long`, `TI_B`, `TI_R`, `TI_σ`, `dWS_obs/mod`, `dWkWe_obs/mod`,
  `dDN_obs/mod`. This is the file to inspect when investigating an
  outlier flagged by a plot.
- **`summary_<run>.csv`** — one row with the network-level scalars:
  the four MQI_*_p90 with pass flags, the three TI_*_p90, the four
  SI_*, the two gradient MPIs (UT-UB, UB-RB), and the n_stations
  count.
- **`coherence_<run>.csv`** — the 3×3 coherence grid: rows
  `seasonal/week/day`, columns `industry/traffic/background`. Cells
  are the 90th-percentile MPI for each (contrast × class) combination.

## 2.11 Convention reference table

| Convention | Choice | Why |
|---|---|---|
| Master denominator | `√(1+β²) · RMSU_O` | Guidance Document §3.3 (every indicator) |
| β used for temporal indicators | `β_short` | MQI_short, TI_B, TI_R, TI_σ |
| β used for spatial/long-term indicators | `β_long` | MQI_long, SI_*, UT-UB, UB-RB, coherence MPIs |
| Pythagoras for CRMSE | direct form `√(mean(((M−M̄)−(O−Ō))²))` | Matches mqor exactly (not derived from RMSE−BIAS) |
| Temporal σ ddof | 0 (`/N`) | mqor `term="short"`; Guidance Eq. 2 |
| Spatial σ ddof | 1 (`/(N−1)`) | mqor `term="long"`; sample estimator for cross-station spread |
| 90th-percentile rule | linear interpolation, Eq. 5 | mqor `mqo_percentile`; not numpy default |
| MQO pass criterion | `MQI ≤ 1` at ≥ 90% of stations | Equivalent to `MQI_90 ≤ 1` (Eq. 4) |
| TI_B / SI_B / SI_σ sign | signed at per-station level | mqor convention; `abs()` only at p90 |
| Coherence grid aggregation | per-station-then-p90 | Matches DTL aggregation logic |
| Day-Night window | 10:00–18:00 vs 22:00–06:00 local | DTL default; transition hours deliberately excluded |
| Local time | UTC + `GMTLag` per station | From `startup.ini` |
