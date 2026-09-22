# Reproducing the multirank campaign

All commands start in the WZW-numerics repository root and use its existing .venv interpreter. CPU is mandatory. Do not import the legacy GPU-initializing modules. Saved original results are evidence; reproduce into **new output directories**. The exact package versions are in [ENVIRONMENT.json](ENVIRONMENT.json).

The baseline is commit 293b780715a00465b19d1909d7e1b0c6908d928d, preserved unchanged. [BASELINE_MANIFEST.json](BASELINE_MANIFEST.json) hashes the original implementation, coefficient recipes and read-only external manuscript. The main report links the three detailed workstream reports; each contains its additional commands and schemas.

## Environment and progress

Use the guide-specified local Progress Relay wheel, already installed in this environment:

```powershell
.venv/Scripts/python.exe -m pip install "C:\Users\benja\Documents\Python\ProgressBarUpdate\dist\python\progressrelay-0.1.0-py3-none-any.whl[all]"
```

Other dependencies and exact versions are recorded in ENVIRONMENT.json. The existing environment variables PROGRESS_RELAY_URL and PROGRESS_RELAY_PRODUCER_TOKEN must be injected privately; commands do not load dotenv files or print values. No remote service is needed for the mathematical tests. Ordinary long computations continue through transient relay outages; their separate connection and terminal-flush flags must be checked.

## Focused checks

```powershell
.venv/Scripts/python.exe -m pytest level-rank-metric/same_theory/alpha_finite_width -q
.venv/Scripts/python.exe -m pytest level-rank-metric/same_theory/multirank/algebra/test_atlas.py level-rank-metric/same_theory/multirank/noise/test_noise.py level-rank-metric/same_theory/multirank/mechanisms/test_mechanisms.py level-rank-metric/same_theory/multirank/mechanisms/test_population_bounds.py level-rank-metric/same_theory/multirank/learning test_direct_wzw_progress.py -q
.venv/Scripts/python.exe level-rank-metric/same_theory/alpha_finite_width/final_checks.py --output level-rank-metric/same_theory/multirank/reproduced_baseline
```

The final combined test run passed 107 tests, including all population-bound checks; the earlier baseline run passed 33. Results are preserved in [complete_tests.xml](complete_tests.xml) and [baseline_tests.xml](baseline_tests.xml). These counts describe software and mathematical checks, not independent proofs of every scientific claim.

## Algebra, rank extension, finite lifts and allocation

```powershell
.venv/Scripts/python.exe level-rank-metric/same_theory/multirank/algebra/atlas.py --output level-rank-metric/same_theory/multirank/algebra/reproduced_atlas
.venv/Scripts/python.exe level-rank-metric/same_theory/multirank/algebra/finalize_algebra.py --input level-rank-metric/same_theory/multirank/algebra/reproduced_atlas
.venv/Scripts/python.exe level-rank-metric/same_theory/multirank/algebra/analyze_atlas.py --input level-rank-metric/same_theory/multirank/algebra/reproduced_atlas --output level-rank-metric/same_theory/multirank/algebra/reproduced_analysis
.venv/Scripts/python.exe level-rank-metric/same_theory/multirank/algebra/finite_lifts.py --output level-rank-metric/same_theory/multirank/algebra/reproduced_lifts
.venv/Scripts/python.exe level-rank-metric/same_theory/multirank/algebra/allocations.py --output level-rank-metric/same_theory/multirank/algebra/reproduced_allocations
```

Read [algebra/RUN_HISTORY.json](algebra/RUN_HISTORY.json) for the exact checkpoint/resumption and large-sector reduction history. The final registry is the authority for completed sectors; an interrupted expansion is not a completed full stress bank. Exact rational recipes and integrated coefficient arrays are supplied separately.

## Raw covariance, tails and cost

```powershell
.venv/Scripts/python.exe level-rank-metric/same_theory/multirank/noise/run_noise.py --output level-rank-metric/same_theory/multirank/noise/results/reproduced_covariance
.venv/Scripts/python.exe level-rank-metric/same_theory/multirank/noise/tail_importance.py --samples 262144 --output level-rank-metric/same_theory/multirank/noise/results/reproduced_tail
.venv/Scripts/python.exe level-rank-metric/same_theory/multirank/noise/raw_matrices.py --samples 4096 --output level-rank-metric/same_theory/multirank/noise/results/reproduced_raw
.venv/Scripts/python.exe level-rank-metric/same_theory/multirank/noise/larger_cartan.py --output level-rank-metric/same_theory/multirank/noise/results/reproduced_larger
.venv/Scripts/python.exe level-rank-metric/same_theory/multirank/noise/design_refined.py --output level-rank-metric/same_theory/multirank/noise/results/reproduced_design
```

The raw full-bank arrays are literal finite-network outputs. Conditional covariance and proposal integration are separately labelled. See [noise/SCHEMAS.md](noise/SCHEMAS.md). Proposal likelihood ratios are per independent feature block, not per repeated elementary field. The alpha-two Hoeffding intervals apply to a bounded amplitude-integrated moment, not the unbounded raw observable.

## Regulator and response-learning commands

```powershell
.venv/Scripts/python.exe level-rank-metric/same_theory/multirank/regulators.py --output level-rank-metric/same_theory/multirank/reproduced_regulators
.venv/Scripts/python.exe level-rank-metric/same_theory/multirank/check_regulators.py --output level-rank-metric/same_theory/multirank/reproduced_regulator_checks
.venv/Scripts/python.exe level-rank-metric/same_theory/multirank/analyze_regulators.py --input level-rank-metric/same_theory/multirank/regulator_production_v1 --output level-rank-metric/same_theory/multirank/reproduced_continuum
.venv/Scripts/python.exe level-rank-metric/same_theory/multirank/learning/run_learning.py --output level-rank-metric/same_theory/multirank/learning/reproduced_learning
.venv/Scripts/python.exe level-rank-metric/same_theory/multirank/learning/benchmark_cost.py --output level-rank-metric/same_theory/multirank/learning/reproduced_cost
.venv/Scripts/python.exe level-rank-metric/same_theory/multirank/learning/coordinate_control.py --output level-rank-metric/same_theory/multirank/learning/reproduced_coordinates
```

For exact historical training reproduction, production_v2 records the 138 retained production_v1 fits. Their arrays span both directories. Current source fixes the historical diagnostic factor and naming errors. The historical analyze/replay scripts target the preserved production_v2 schema, as explained in [learning/REPORT.md](learning/REPORT.md); do not divide a newly corrected run's gradient covariance by four again.

## Mechanisms and additional experiments

[mechanisms/REPORT.md](mechanisms/REPORT.md) gives the commands for positive-moment interval certification, width-drift checks, finite depth, nonlinear controls, species/width allocation, locality/positivity and population-response envelopes. The report links exact proof assumptions and the distinction between interval-certified, floating-integrated and sampled results.

[noise/REPORT.md](noise/REPORT.md) gives the final population-mean training command and optimizer-repair history. Both failed and repaired data remain, with fresh-seed status explicit. No failed optimization is used as a scientific null.

## Evidence hierarchy and machine limits

1. Exact finite algebra and partition recipes establish coefficient identities.
2. Finite quadrature, independent integration and high precision check numerical evaluations; only explicitly interval-bounded cases are interval certificates.
3. Actual independent neural draws test the literal finite law, with tail and estimator qualifications.
4. Analytically evaluated huge widths or billion-draw allocations are not executed ensembles.
5. Exact principal covariance can rule out a full-bank raw budget without resolving its entire matrix.
6. Same-regulator targets need not agree between representations; common-continuum error is separately controlled.

Each output contains its own protocol, timing and relay state where applicable. Files named smoke, invalid, failure, superseded or incomplete remain for provenance. Main reports identify authoritative replacements. Source/data manifests exclude bytecode and transient caches; they do not include credentials.


## Final evidence integrity

The release check is in [validation_complete](validation_complete/). It verifies unchanged baseline and manuscript hashes, finite numerical arrays (with explicitly labelled infinite-width metadata), local document links, individual file sizes and exclusion of the active producer credential. Earlier validation_draft flagged intentional infinite-width labels; validation_final flagged links to its own output files before writing them. Both are retained; the release index links to the output directory, which exists during validation. These were checking-order/metadata issues, not changed scientific results.

The successful validation_release check preceded removal of terminal blank lines in six new reports. validation_complete repeats the same checks and records the final file hashes.
