# Reproduction and evidence

Run from the `WZW-numerics` repository root with its existing `.venv/Scripts/python.exe`. All scripts use NumPy/SciPy on CPU. They do not import the original Wakimoto modules, query CUDA, or enable a discrete GPU.

The environment used Python 3.14.3, NumPy 2.4.3, SciPy 1.17.1, Matplotlib 3.10.8, pytest 9.1.1, Progress Relay 0.1.0 and tqdm 4.67.3. High-precision checks use mpmath; the complete version record is in `results/FINAL_VALIDATION.json`.

## Numerical commands

These are the recorded experiment commands. The scripts that create result directories refuse to overwrite them. For a fresh rerun, replace the output directory by a new name; preserve the committed evidence. The two pilots are independent of production. The first pilot preceded the specialized integer-Bessel optimization, so its timing is not a final-code cost benchmark; its statistical law and observable are unchanged.

```powershell
$study = 'level-rank-metric/same_theory/finite_annulus'

.venv/Scripts/python.exe "$study/ensembles.py" --protocol "$study/smoke_protocol.json" --output "$study/results/script_smoke"
.venv/Scripts/python.exe "$study/ensembles.py" --protocol "$study/pilot_protocol.json" --output "$study/results/pilot"
.venv/Scripts/python.exe "$study/ensembles.py" --protocol "$study/repair_pilot_protocol.json" --output "$study/results/repair_pilot"
.venv/Scripts/python.exe "$study/ensembles.py" --protocol "$study/production_protocol.json" --output "$study/results/production"
.venv/Scripts/python.exe "$study/manuscript_confirmation.py" --protocol "$study/manuscript_protocol.json" --output "$study/results/manuscript_confirmation"
.venv/Scripts/python.exe "$study/validation.py" --protocol "$study/validation_protocol_v2.json" --output "$study/results/validation_v2"
.venv/Scripts/python.exe "$study/independent_checks.py" --output "$study/results/independent_checks"
.venv/Scripts/python.exe "$study/precision_check.py" --output "$study/results/precision.json"
.venv/Scripts/python.exe "$study/make_report.py"
.venv/Scripts/python.exe "$study/validate_results.py"
```

The initial `validation_protocol.json`/`results/validation` comparison used the old calibration set. Its withheld-pattern interpretation was too strong because calibration included some of those patterns. `validation_v2` removes all their occurrences. The final source always uses this stricter exclusion; the original run is retained as exploratory history. `NUMERICAL_TABLES.md` and the report use v2 only.

The plotting command reads the committed final results, writes three PNG/PDF figures and regenerates `NUMERICAL_TABLES.md` and `results/summary.json`. The report's numerical tables are copied from that generated table file. No image model or external plotting service is involved.

## Checks

```powershell
.venv/Scripts/python.exe -m pytest test_direct_wzw_progress.py level-rank-metric/same_theory/finite_annulus/test_reconciliation.py -q --junitxml=level-rank-metric/same_theory/finite_annulus/results/tests.xml
```

The tests check the exact normalizer, rejection-sampler CDF, momentum/Bessel changes of variables, doubled harmonics, Wirtinger derivative orders, conditional angular integration at width two, retained finite diagonals, actual Cartan coefficients and the complete stress normal product. The standalone angular checks independently integrate frequencies to verify the ghost fourth moment, stress repeated terms and shared-pool mixed moment. The high-precision supplement compares the Abel expression with an independent finite polynomial at 70 digits and checks normalizers separately.

The saved `tests.xml` is the final test record. The earlier existing same-theory algebra suite was not relaunched: the current task is a distribution/observable continuation, not a new certification campaign.

## Progress Relay

The authoritative integration guide was read at `C:/Users/benja/Documents/Python/ProgressBarUpdate/docs/python-client-integration.md`. The guide-specified local wheel was already installed in the actual project environment, and imports were verified there. No global or public-index substitute was installed. The reusable `direct_wzw_progress.py` wrapper preserves local tqdm output and creates one Reporter per command.

`PROGRESS_RELAY_URL` and `PROGRESS_RELAY_PRODUCER_TOKEN` were available to the scripts. Their values were not printed or committed. Ordinary numerical commands tolerate transient connection failures. Live checks were run separately:

```powershell
.venv/Scripts/python.exe direct_wzw_progress_smoke.py --scenario complete --output level-rank-metric/same_theory/finite_annulus/results/relay_complete.json
.venv/Scripts/python.exe direct_wzw_progress_smoke.py --scenario worker_failure --output level-rank-metric/same_theory/finite_annulus/results/relay_failure.json
.venv/Scripts/python.exe direct_wzw_progress_smoke.py --scenario cancelled --output level-rank-metric/same_theory/finite_annulus/results/relay_cancelled.json
```

All three explicitly checked a connection with a ten-second timeout. Known and unknown totals, failure propagation, cancellation, local terminal states and bounded shutdown passed. Observed shutdown times were below 0.2 seconds. The actual small numerical script and all production scripts also connected and flushed. These checks do not establish that the viewer displayed the updates; only the user can confirm that.

## Files and scope

| File or directory | Purpose |
|---|---|
| `SOURCE_MANIFEST.json` | Read-only manuscript and source hashes, starting commit |
| `CONVENTION_LEDGER.md` | Full law, normalization/readout map, normal products, derivative and repeated-feature derivations |
| `kernels.py` | Exact finite normalizer and rejection sampler; finite kernels, endpoint bounds and wrapper around saved physical programs |
| `ensembles.py` | Streaming finite Cartan estimators, exact conditional scalar integration, independent ensemble summaries and cost checkpoints |
| `manuscript_confirmation.py` | Shared/independent pools and literal/canonical readouts at fresh manuscript settings |
| `validation.py` | Five-arm covariance calibration with fixed metric, fresh components and Ward probes |
| `independent_checks.py` | Angular integration, repeated moments, shared-pool distinction and existing wrong-current control |
| `precision_check.py` | Separate floating-point and truncation checks |
| `*_protocol*.json` | Frozen numerical settings and seeds; production records the pilot allocation rule |
| `results/*/arrays.npz` | Complete per-ensemble measurements or fresh probe vectors, not a subset selected after viewing results |
| `figures/` | Standalone PNG and PDF scientific figures |
| `REPORT.md`, `COLLABORATOR_SUMMARY.md` | Full interpretation and shorter collaborator handoff |

An “ensemble” in the sampling tables is an independent draw of the stated radial feature pools. Gaussian amplitudes and frequency angles are analytically integrated, so saved values are conditional expectations of finite-network observables. They are not raw neural-output draws. The conditional scalar repair samples every active ghost feature and integrates the independent scalar contribution exactly. It is invalid for shared pools, which are evaluated separately.

The source hashes in each frozen protocol describe the code available at that stage. Later files, the calibration exclusion repair and the integer-Bessel optimization are explicit additions. Production's estimator dependencies did not change during its run. Source files belonging to other ongoing projects and the external manuscript were preserved.


## Labeled LaTeX supplement

`WORKING_NOTE.tex` was compiled twice with MiKTeX to resolve cross-references. Both pages of `WORKING_NOTE.pdf` were rendered with Poppler and visually checked; no clipping or unresolved references remained.

```powershell
pdflatex -interaction=nonstopmode -halt-on-error -output-directory=level-rank-metric/same_theory/finite_annulus level-rank-metric/same_theory/finite_annulus/WORKING_NOTE.tex
pdflatex -interaction=nonstopmode -halt-on-error -output-directory=level-rank-metric/same_theory/finite_annulus level-rank-metric/same_theory/finite_annulus/WORKING_NOTE.tex
```
