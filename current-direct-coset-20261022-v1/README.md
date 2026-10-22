# Current direct/coset rerun, version 1

This study evaluates current shared-frequency neural SU(2)_3 presentations W
and C. The scientific report is `../CURRENT_DIRECT_COSET_REANALYSIS.md`.
`protocol.json` freezes the ensembles, metrics, positions, gains, seeds,
splits, parameter bounds, alpha imports, and numerical source identifiers.
This directory does not modify existing campaigns or the active heatmap work.

## Local execution

Use the repository `.venv` (CPU). The executed environment is Python 3.14.3,
NumPy 2.4.3 and SciPy 1.17.1. Dependencies are NumPy, SciPy, Matplotlib,
psutil, pytest, tqdm, Rich, and the trusted local Progress Relay wheel.
The latter requires Python >=3.10 and was installed with `[all]` using
`C:/Users/benja/Documents/Python/ProgressBarUpdate/dist/python/progressrelay-0.1.0-py3-none-any.whl`.
Follow its current `docs/python-client-integration.md`; production uses the
existing environment URL and producer token. Never put credentials in files.
One reporter is created at command entry; local progress remains visible.
Ordinary relay outages do not stop the numerical task.

Run from the repository root, substituting the full path to the virtual
environment interpreter for `python` when needed:

```powershell
python current-direct-coset-20261022-v1/run_study.py freeze
python current-direct-coset-20261022-v1/run_study.py smoke --require-relay
python current-direct-coset-20261022-v1/run_study.py prepare
python current-direct-coset-20261022-v1/pair_gain_adapter.py
python current-direct-coset-20261022-v1/run_study.py integrate --bank historical
python current-direct-coset-20261022-v1/run_study.py integrate --bank fresh
python current-direct-coset-20261022-v1/tt_diagnostic.py
python current-direct-coset-20261022-v1/physics_controls.py
python current-direct-coset-20261022-v1/wrong_continuum.py
python current-direct-coset-20261022-v1/symmetry_study.py integrate
python current-direct-coset-20261022-v1/excluded_validation.py integrate
python current-direct-coset-20261022-v1/integrate_ablation.py
python current-direct-coset-20261022-v1/analyze_geometry.py
python current-direct-coset-20261022-v1/refine_alpha_response.py
python current-direct-coset-20261022-v1/analyze_bias.py
python current-direct-coset-20261022-v1/calibration_study.py
python current-direct-coset-20261022-v1/validate_fits.py
python current-direct-coset-20261022-v1/excluded_validation.py evaluate
python current-direct-coset-20261022-v1/symmetry_study.py evaluate
python current-direct-coset-20261022-v1/symmetry_alpha.py
python current-direct-coset-20261022-v1/extrapolation_study.py
python current-direct-coset-20261022-v1/conditional_noise.py
```

`prepare` supports the main bank and W excluded components. Three dense C
excluded quartics exhausted bounded compilation resources; skip those in
the final production preparation as documented in the report. The dedicated
excluded-component command implements the declared smaller validation bank.
Repeated runs reuse checkpointed compiled programs and population integrals.
Do not mix caches after changing the hashed current numerical modules.

Run the following **sequentially after all other numerical/heatmap workers
finish**, for comparable elapsed costs:

```powershell
python current-direct-coset-20261022-v1/sampling_study.py
python current-direct-coset-20261022-v1/extrapolation_sampling.py
python current-direct-coset-20261022-v1/benchmark_study.py
python current-direct-coset-20261022-v1/benchmark_sampling.py
python current-direct-coset-20261022-v1/analyze_sampling.py
python current-direct-coset-20261022-v1/finalize_science.py
python current-direct-coset-20261022-v1/render_results.py
python current-direct-coset-20261022-v1/write_report.py
python current-direct-coset-20261022-v1/publish_manifest.py
python -m pytest current-direct-coset-20261022-v1/test_adapter.py current-direct-coset-20261022-v1/test_conditional_noise.py current-direct-coset-20261022-v1/test_controls.py -q
```

`benchmark_study.py` refuses to start while another study/heatmap worker is
active. Three fresh sequential workers per presentation separately measure
construction, denominator affine preprocessing, finite-moment compilation,
radial setup, repeated population evaluation, Jacobians, calibration, fresh
positions and startup. No exact WZW target enters the production moment
evaluator; continuum contractions provide separate benchmark labels.

`benchmark_sampling.py` first runs three fresh canonical-only population
workers per presentation, separately from the gain-calibration workload.
It then checks a radius-conditioned estimator against
the current full current compiler at L=1,256,4096. It then evaluates the
complete shared-radius Hoeffding variance and independent sampled checks,
before fresh timing workers compare literal, amplitude-conditional,
radius-conditional and scalar-control-variate residual-radial estimates.
All retain the repeated-neuron diagonal and the unchanged finite-law mean.
Its scalar control uses a current numerical elementary expectation, not a
continuum target. The new validation seeds are disjoint from the first
sampling study. Deterministic population integration remains a separate
alternative for the narrow Cartan task.

## Data policy and provenance

On 22 October 2026, the user requested removal of all generated datasets,
network draws, radial/component arrays, compilation caches, archives, plots,
galleries, logs and build products throughout the working directory. These
were deleted, including this study's `results/` arrays and PDF/PNG exports.
Source, input protocols/configuration, text reports and provenance hashes
remain. Linked result paths identify regeneratable outputs, not currently
retained data. `RESULT_INVENTORY.json` records the original output hashes.

The exact 64+16 TT pairs and grids regenerate in RAM from the frozen campaign
protocol and its recorded seed. Missing TT readout pickles compile on demand
from the unchanged current fields/readouts. Both design arrays and shared W/C
compiled expressions were compared exactly with the saved originals before
deletion; a small numerical CPU check also passed. The configuration is
`width-alpha-analysis/reciprocal-coset-analysis/section4_full_exp_sweep_20261019_v1/protocol.json`.
Use `python cleanup-20261022-v1/verify_regeneration.py` to check regeneration.
No saved dataset or compiled pickle is a prerequisite for the TT driver.
The command sequence above regenerates the other experiment outputs before
their analysis/plotting commands run. It does not rerun automatically merely
because the output directories are absent.

No older numerical value is an acceptance criterion. The benchmark, sampling,
and alpha objectives are distinct. Failure of an accuracy gate is a result,
not a reason to retune the fixed regulator.
