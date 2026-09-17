# Reproduction and evidence map

Run from the repository root with its actual `.venv`. The study used Python 3.14.3, NumPy 2.4.3, SciPy 1.17.1, Matplotlib, pytest, tqdm, psutil and Progress Relay 0.1.0. The complete installed version record and source/result hashes are in `VALIDATION.json`. No GPU package is required by this study. Do not import the original Wakimoto modules to reproduce it; their source snapshots are text files.

Install Progress Relay only from the trusted local wheel specified by its guide, using the environment that runs the experiments:

```powershell
$py = '.\.venv\Scripts\python.exe'
& $py -m pip install 'C:\Users\benja\Documents\Python\ProgressBarUpdate\dist\python\progressrelay-0.1.0-py3-none-any.whl[all]'
```

The existing `PROGRESS_RELAY_URL` and `PROGRESS_RELAY_PRODUCER_TOKEN` environment variables supply the production connection. The scripts do not load a `.env` file, print credentials, or require a connection for ordinary computation. Live smoke checks explicitly require connectivity; offline tests do not.

## Final tests and monitored smoke tests

These are the executed test commands, with new output names to preserve the saved evidence:

```powershell
& $py -m pytest level-rank-metric/same_theory/validate_same_theory.py test_direct_wzw_progress.py -q --junitxml=level-rank-metric/same_theory/results/reproduced_tests.xml
& $py direct_wzw_progress_smoke.py --scenario complete --output level-rank-metric/same_theory/results/reproduced_relay_complete.json
& $py direct_wzw_progress_smoke.py --scenario worker_failure --output level-rank-metric/same_theory/results/reproduced_relay_worker_failure.json
& $py direct_wzw_progress_smoke.py --scenario cancelled --output level-rank-metric/same_theory/results/reproduced_relay_cancelled.json
```

The saved suite result is `results/final_tests.xml`: 25 passed in 25.16 seconds. The three saved live records are `relay_complete.json`, `relay_worker_failure.json` and `relay_cancelled.json`. The last two deliberately exercise failure/cancellation and verify that they are not recorded as successful work.

## Construction, distance and response

Every experiment creates a new output directory and refuses to overwrite an existing one. Commands below reproduce computations with a `reproduced_` prefix. The shipped `probes_main` objects are trusted project-generated pickle files; regeneration from the actual field polynomials is the first command. Load only trusted pickle files.

```powershell
$study = 'level-rank-metric/same_theory'
& $py "$study/check_construction.py" --output "$study/results/reproduced_construction"
& $py "$study/build_probes.py" --output "$study/results/reproduced_probes"
& $py "$study/check_distance.py" --output "$study/results/reproduced_distance"
& $py "$study/covariance_matched_control.py" --output "$study/results/reproduced_covariance_matched"
& $py "$study/check_car_reference.py" --output "$study/results/reproduced_car_reference"
& $py "$study/run_response.py" --programs "$study/results/reproduced_probes" --output "$study/results/reproduced_response" --steps 180 --seeds 4
& $py "$study/local_dynamics.py" --programs "$study/results/reproduced_probes" --output "$study/results/reproduced_local_dynamics"
```

The main stored counterparts are `construction_pilot`, `probes_main`, `distance_pilot`, `covariance_matched`, `car_reference`, `response_main` and `local_dynamics`. The construction/distance runs already cover their full declared parameter sets despite the historical `pilot` suffix. `probe_pilot` supplies an additional independent compilation check. The actual current bank is built from 13 patterns at four coordinates; it is not an analytic WZW answer table.

## Calibration methods and finer cutoff

```powershell
& $py "$study/refine_learning.py" --programs "$study/results/reproduced_probes" --output "$study/results/reproduced_trust" --method trust_geometry --steps 160
& $py "$study/refine_learning.py" --programs "$study/results/reproduced_probes" --output "$study/results/reproduced_bounded" --method bounded_quadratic --steps 160 --seed-offset 30000
& $py "$study/refine_learning.py" --programs "$study/results/reproduced_probes" --output "$study/results/reproduced_fine" --method bounded_quadratic --steps 160 --seed-offset 40000 --epsilons .002,.0005
```

These correspond to `trust_main`, `bounded_main` and `fine_calibration`. Each run includes discovery-only and discovery-plus-calibration fits, actual expectation derivatives, coordinate transport controls and all seeds declared in its protocol. `trust_smoke` and `bounded_smoke` retain smaller development runs. Their protocol files give the actual seeds/steps; they predate final CLI defaults.

## Finite neural sampling and its independent calculation

```powershell
& $py "$study/fourier_cost.py" --output "$study/results/reproduced_fourier" --draws 1024
& $py "$study/sampling_analysis.py" --input "$study/results/reproduced_fourier" --output "$study/results/reproduced_sampling_analysis"
```

The corresponding preserved directories are `fourier_main` and `sampling_analysis`; `fourier_smoke` is a smaller integration run. `--draws` is per seed/batch. Four seeds give 4,096 independent feature ensembles per width/model/estimator in the main run. `sampling_analysis.py` evaluates the finite-width bias independently and compares literal finite-width and Gaussian-limit estimator targets. It does not launch the older CAR higher-current Monte Carlo study.

## Final validation and figures from the preserved evidence

The following commands were executed in this order for the final comparison. They intentionally read the preserved main evidence directories under `same_theory/results`, as named in their source. This provides reproducible analysis of the released evidence and new deterministic fits, rather than claiming that changing only an output prefix redirects every dependency. In particular, `final_comparison.py` reads the main method grid, `final_validation.py` reads `fine_calibration`, and the final component check reads the frozen `refined_training` fits. `train_extrapolated.py` computes its new fits directly from `probes_main`; the cost workers construct and compile their own current models afresh.

```powershell
& $py "$study/final_comparison.py" --output "$study/results/reproduced_comparison"
& $py "$study/final_validation.py" --output "$study/results/reproduced_validation"
& $py "$study/matched_cost.py" --output "$study/results/reproduced_raw_cost"
& $py "$study/extrapolate_regulator.py" --output "$study/results/reproduced_extrapolation"
& $py "$study/train_extrapolated.py" --output "$study/results/reproduced_refined_training"
& $py "$study/matched_cost.py" --refined --output "$study/results/reproduced_refined_cost"
& $py "$study/validate_components.py" --output "$study/results/reproduced_components"
& $py "$study/summarize_results.py" --output "$study/results/reproduced_report_figures"
& $py "$study/confirm_frozen_protocol.py" --output "$study/results/reproduced_frozen_confirmation"
```

The final confirmation writes its protocol SHA256 and all Python source hashes before computing reference values or running its eight fits. It uses new random parameter directions and new positions; its small actual workload also verifies its progress integration.

To substitute newly generated upstream fits for archived ones, use the functions directly with the chosen arrays/programs or adjust the explicit result-root inputs in a separate experiment copy and record that change. Do not overwrite frozen directories. The shipped final figure is `results/report_figures/final_physical_comparison.png` (also PDF); the other three PNG/PDF figures are in `results/final_comparison`. Their plotting scripts are `summarize_results.py` and `final_comparison.py`. All four PNG figures were visually inspected. The final figure uses the measured fresh-process cost results, whereas the earlier cost figure intentionally retains the unsuccessful coarse grid.

## Reusable Python interface

With `level-rank-metric/same_theory` on the Python module path, the following calls use the actual field programs:

```python
from pathlib import Path
import numpy as np
from physical import PhysicalModel
from extrapolate_regulator import Extrapolated

directory = Path('level-rank-metric/same_theory/results/probes_main')
a = PhysicalModel.load(directory, 'A')
b = PhysicalModel.load(directory, 'B')
ma, da = a.evaluate(np.zeros(len(a.fields)), epsilon=0, jacobian=True)
mb, db = b.evaluate(np.zeros(len(b.fields)), epsilon=0, jacobian=True)
distance = a.distance(ma, mb)
new_three = b.correlator((0, 1, 2), [1.2 + .1j, .6 - .1j, .1 + .02j])
corrected = Extrapolated(b)
corrected_value, corrected_derivative = corrected.evaluate(epsilon=.000125, jacobian=True)
independent_indices = b.heldout_after_calibration
```

Changing a current polynomial requires compiling that new polynomial, as demonstrated by `covariance_matched_control.py` and `validate_components.py`. `correlator` rejects coincident points and uncompiled patterns. Exact descendant Grams use `DerivedModes` from `descendants.py`, which first checks actual affine closure and refuses an off-algebra readout.

## Preserved failures and metadata qualifications

`response_smoke` retains the unguarded preconditioning/start-matching failure. `response_repair` retains the first stall exception and partial results. `response_repair2` is the executed acceptance/bound repair. Their transient working source revisions were not all separately archived, so the final repaired scripts should not be described as byte-for-byte reruns of those early failures. The saved protocols, partial results and interpretation remain available. The committed milestone `6aab579` contains the first main implementation and its then-current results; the final publication adds the subsequent refinements and report.

The old generic method label in `matched_refined_cost/protocol.json` did not spell out the `--refined` branch's fixed prior penalty and calibration inclusion. The actual measured worker called `train_extrapolated.fit`, with penalty 1e-6 and discovery plus calibration; this is recorded in `report_figures/summary.json`, and future protocols state it explicitly. The archived protocol was not rewritten. The historical discovery holdout/calibration overlap is likewise disclosed in the report; independent final validation is unaffected.

`VALIDATION.json` records final source/result hashes, versions and verified progress status. Its hashes establish the state at final validation, not a retrospective claim that every exploratory repair was prospectively registered. Individual protocol files written before the corresponding experiments preserve the settings used. Earlier source snapshots and all six collaborator/report snapshots remain byte-preserved under the repository's scoped Git attributes.
