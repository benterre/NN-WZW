# Reproduce the new held-out semantic-transfer experiments

Run **against the October 2026 `integration-pre-discovery-levelrank-verifiers` branch**. This branch contains the frozen model, features, alignment/gauge suites and saved algebraic certificates. The external `nnwzw_experiments` directory supplies the independent Verlinde/orbit-fusion backend.

```bash
export NNWZW_SOURCE_REPO=/absolute/path/to/unzipped/NN-WZW-integration-pre-discovery-levelrank-verifiers
export NNWZW_EXPERIMENTS=/absolute/path/to/nnwzw_experiments
export NNWZW_OUTPUT_DIR=/absolute/path/to/new_output_directory
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1

# Full frozen 36/20 gauge, genuine 60/20/20 semantic train/select/test experiment
python frozen_gauge_threeway_portable.py

# Optional single-nontrivial-gauge comparison, including the dualized symmetric target
python threeway_duality_transfer_portable.py
```

The original `frozen_gauge_threeway.py` and `threeway_duality_transfer.py` included in this directory were **the exact scripts executed in this session**. The `_portable.py` copies differ only in portable path configuration and output-directory creation; they have been syntax checked, not independently rerun.

Only five semantic split seeds and **one initialization per split** were used; fixed model hyperparameters and the archived 36/20 gauges were reused. The experiment is a new follow-up, separate from the previous paper's calibration-excluded results. Full raw outputs and provenance SHA-256 checks are included in `verification_manifest.json`.
