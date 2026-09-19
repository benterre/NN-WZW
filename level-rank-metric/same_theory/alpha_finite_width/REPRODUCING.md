# Reproducing the alpha and finite-width study

Run from the repository root. All computations use the project `.venv` and CPU. None of these entry points imports the accelerator-initializing legacy Wakimoto programs. Existing result directories are intentionally protected from overwrite; choose new output names when repeating runs.

## Environment and progress

The executed environment was Python 3.14.3, NumPy 2.4.3, SciPy 1.17.1, Matplotlib 3.10.8, mpmath 1.3.0 and pytest 9.1.1. Progress Relay 0.1.0 was installed from the guide-specified local wheel, with its adapters, in this same environment. No global installation or public-index substitute was used. Its integration contract is `C:/Users/benja/Documents/Python/ProgressBarUpdate/docs/python-client-integration.md`.

If preparing this environment again, install that trusted wheel with the project interpreter:

```powershell
./.venv/Scripts/python.exe -m pip install "C:/Users/benja/Documents/Python/ProgressBarUpdate/dist/python/progressrelay-0.1.0-py3-none-any.whl[all]"
```

The scripts use the existing `PROGRESS_RELAY_URL` and `PROGRESS_RELAY_PRODUCER_TOKEN` environment variables through `direct_wzw_progress.py`. They do not load a credentials file, print credential values, or require connectivity for ordinary numerical work. One reporter is created at each command entry. Local progress remains visible. Separate live smoke tests require connection and check bounded shutdown; offline tests do not connect to production.

```powershell
./.venv/Scripts/python.exe direct_wzw_progress_smoke.py --scenario complete --output level-rank-metric/same_theory/alpha_finite_width/results/relay_complete.json
./.venv/Scripts/python.exe direct_wzw_progress_smoke.py --scenario worker_failure --output level-rank-metric/same_theory/alpha_finite_width/results/relay_failure.json
./.venv/Scripts/python.exe direct_wzw_progress_smoke.py --scenario cancelled --output level-rank-metric/same_theory/alpha_finite_width/results/relay_cancelled.json
./.venv/Scripts/python.exe -m pytest -q level-rank-metric/same_theory/alpha_finite_width/test_alpha.py test_direct_wzw_progress.py
```

Known and unknown totals, exceptions, cancellation and local states were exercised. See the saved smoke records and numerical tables for connection/flush results. A successful connection or flush does not certify viewer display. Some long completed numerical runs did not confirm their terminal flush.

## Executed coefficient calculations

The following commands describe the calculation order and the accepted artifact paths. Repeating the full set can require substantial CPU time. Each saved result contains its protocol or source records. The standalone exact catalogue is JSON; pickle files are trusted local intermediate caches and should only be loaded from this repository's verified artifacts.

```powershell
./.venv/Scripts/python.exe level-rank-metric/same_theory/alpha_finite_width/run_maps.py --smoke --output level-rank-metric/same_theory/alpha_finite_width/results/smoke_v2
./.venv/Scripts/python.exe level-rank-metric/same_theory/alpha_finite_width/run_maps.py --output level-rank-metric/same_theory/alpha_finite_width/results/maps_v1
./.venv/Scripts/python.exe level-rank-metric/same_theory/alpha_finite_width/run_maps.py --order 28 --output level-rank-metric/same_theory/alpha_finite_width/results/maps_order28
./.venv/Scripts/python.exe level-rank-metric/same_theory/alpha_finite_width/symbolic_degrees.py --maps level-rank-metric/same_theory/alpha_finite_width/results/maps_v1 --output level-rank-metric/same_theory/alpha_finite_width/results/symbolic_v1
./.venv/Scripts/python.exe level-rank-metric/same_theory/alpha_finite_width/exact_readout.py --output level-rank-metric/same_theory/alpha_finite_width/results/exact_readout
./.venv/Scripts/python.exe level-rank-metric/same_theory/alpha_finite_width/run_maps.py --symbolic level-rank-metric/same_theory/alpha_finite_width/results/exact_readout/radial_recipes.pkl --output level-rank-metric/same_theory/alpha_finite_width/results/maps_symbolic
./.venv/Scripts/python.exe level-rank-metric/same_theory/alpha_finite_width/refine_grid.py --maps level-rank-metric/same_theory/alpha_finite_width/results/maps_v1 --output level-rank-metric/same_theory/alpha_finite_width/results/refined_grid
./.venv/Scripts/python.exe level-rank-metric/same_theory/alpha_finite_width/analytic_controls.py --output level-rank-metric/same_theory/alpha_finite_width/results/controls_v1
```

The `alpha_zero_objective_slope_at_8192` field in the historical analysis summary uses a coarse central step of 0.05. Use the differentiated-integral slopes in `final_checks/results.json` for the accurate reported derivative; the independent controls also record central steps of 0.0001 and 0.0002.

The main symbolic maps use exact rational readouts and perform cancellation before integration. The fine grid uses the independently compiled field expressions at quadrature order 28. `final_checks.py` compares the accepted minima directly against exact rational radial recipes, differentiates their integrals, and checks that original source hashes remain unchanged. Two independently generated radial-recipe dictionaries are exactly equal.

The coefficient arrays have axes `(alpha, observable pattern, position configuration, inverse-width power)`. The constant column is the same-regulator Gaussian composite expectation. The next columns multiply successive inverse powers of width. Complex engineering scales are already included. Arrays retain eight columns for a common storage shape, even when exact degrees are smaller. The original bank has thirteen patterns; two connected diagnostics are appended. Fresh banks first add three withheld patterns, then the two connected diagnostics. The exact degrees come from rational formulas, not a threshold on these floating arrays.

The main alpha grid includes zero exactly and both signs. The direct refinement grid is alpha zero plus 0.450 through 1.120 in increments of 0.002. Validation alphas include every selected width-dependent choice and are not retuned on validation positions or regulators. The unchanged original metric is the identity divided by 104 after realification.

## Sampling, precision and further studies

```powershell
./.venv/Scripts/python.exe level-rank-metric/same_theory/alpha_finite_width/run_sampling.py --smoke --output level-rank-metric/same_theory/alpha_finite_width/results/sampling_smoke
./.venv/Scripts/python.exe level-rank-metric/same_theory/alpha_finite_width/run_sampling.py --output level-rank-metric/same_theory/alpha_finite_width/results/sampling_v1
./.venv/Scripts/python.exe level-rank-metric/same_theory/alpha_finite_width/run_sampling.py --resume level-rank-metric/same_theory/alpha_finite_width/results/sampling_v1 --output level-rank-metric/same_theory/alpha_finite_width/results/sampling_v2
./.venv/Scripts/python.exe level-rank-metric/same_theory/alpha_finite_width/secondary.py --maps level-rank-metric/same_theory/alpha_finite_width/results/maps_v1 --output level-rank-metric/same_theory/alpha_finite_width/results/secondary_v1
./.venv/Scripts/python.exe level-rank-metric/same_theory/alpha_finite_width/cancellation.py --output level-rank-metric/same_theory/alpha_finite_width/results/cancellation_v2
./.venv/Scripts/python.exe level-rank-metric/same_theory/alpha_finite_width/learning.py --output level-rank-metric/same_theory/alpha_finite_width/results/learning_v1
./.venv/Scripts/python.exe level-rank-metric/same_theory/alpha_finite_width/matched_cost.py --output level-rank-metric/same_theory/alpha_finite_width/results/matched_cost_v2
```

The historical sampling-v1 command was interrupted after saved cells when the boundary-tail diagnosis motivated changing the remaining allocation. Sampling-v2 copied all completed arrays and drew remaining cells with fresh seeds recorded in its result. Running the current sampler once into a fresh directory reproduces the complete design but not those historical random sequences. No interrupted partial cell is accepted. Raw full-bank cells use 4096 independent networks; the conditional large-width cells use a separate variance pilot, an uncertainty target and a recorded cap or boundary guard. Independent-network count is always distinct from feature width.

The conditional estimator integrates amplitudes, angles and independent scalar pools. It retains every repeated-feature contribution, and hence preserves the finite-law mean. Its output is not a raw current-law sample. The exact Hermitian variance is used for matched-uncertainty selection and to diagnose unreliable empirical tail estimates. Timing includes production feature generation and conditional composite work. Tables additionally include all recorded width-selection pilot CPU costs; offline coefficient derivation and the alpha search are not included.

## Figures, tables and final consistency

```powershell
./.venv/Scripts/python.exe level-rank-metric/same_theory/alpha_finite_width/analyze.py --output level-rank-metric/same_theory/alpha_finite_width/results/analysis_final
./.venv/Scripts/python.exe level-rank-metric/same_theory/alpha_finite_width/final_checks.py --output level-rank-metric/same_theory/alpha_finite_width/results/final_checks
./.venv/Scripts/python.exe level-rank-metric/same_theory/alpha_finite_width/limit_and_tail.py --output level-rank-metric/same_theory/alpha_finite_width/results/limits_tails
./.venv/Scripts/python.exe level-rank-metric/same_theory/alpha_finite_width/controlled_path.py --output level-rank-metric/same_theory/alpha_finite_width/results/controlled_path
./.venv/Scripts/python.exe level-rank-metric/same_theory/alpha_finite_width/path_precision.py --output level-rank-metric/same_theory/alpha_finite_width/results/path_precision
./.venv/Scripts/python.exe level-rank-metric/same_theory/alpha_finite_width/plot_path.py
./.venv/Scripts/python.exe level-rank-metric/same_theory/alpha_finite_width/positive_sector.py
./.venv/Scripts/python.exe level-rank-metric/same_theory/alpha_finite_width/make_tables.py
./.venv/Scripts/python.exe level-rank-metric/same_theory/alpha_finite_width/finalize.py
```

Analysis reads the accepted directories named above. To repeat the entire pipeline under other output names, update those input paths explicitly rather than overwrite evidence. Tables require all 44 sampling cells and six cost cells to be complete; a missing completion flag fails the command. A false terminal-flush flag is preserved as a reporting limitation, separate from numerical completion.

`analysis_final` contains eight figures in PNG and PDF, the underlying numerical arrays, a summary, and a readable pool-moment catalogue. The exact rational catalogue is in `exact_readout/radial_recipes.json`. `NUMERICAL_TABLES.md` includes all sampling uncertainties, sector and worst errors, finite-cutoff decomposition, endpoint bounds, and progress status. `MANIFEST.json` records content hashes of code, reports and accepted/historical evidence, excluding itself, Python bytecode and auxiliary TeX logs. The original manuscript hash is checked independently without copying or modifying the manuscript.

## Historical attempts retained

| Directory or file | Status |
|---|---|
| `smoke` | Initial progress-wrapper API mismatch; corrected and rerun in `smoke_v2` |
| `refined_v1`, `refine.py`, `refine_proposals.py` | Coarse interpolation proposals; not accepted as refined minima |
| `sampling_v1` | Completed cells preserved; interrupted campaign resumed in v2 |
| `matched_cost_v1` | Interrupted after CPU timer resolution problem; excluded from accepted cost ratios |
| `analysis_v1` | Earlier floating-degree summary; superseded by exact symbolic degree evidence |
| `cancellation_v1` | Earlier cancellation check; v2 additionally records the next power and held-out behavior |
| `maps_v1`, `maps_order28` | Independently integrated floating compilations retained for comparison with exact recipes |

The executable tests and small actual-script runs verify software behavior. Exact polynomial identities, finite numerical integration, noisy neural sampling and learned predictions are reported as different kinds of evidence.
