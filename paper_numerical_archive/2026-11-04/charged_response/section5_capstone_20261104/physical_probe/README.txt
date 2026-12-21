Physical capstone feasibility package — 4 November 2026

Start with PHYSICAL_CAPSTONE_FINDINGS.txt. No prior evidence was edited.

Dependencies used: Python 3.11, NumPy 1.25.2, CPU Torch 2.0.0.post101, and the
existing bundled NN-WZW affine/backend sources. SciPy is loaded transitively by
the existing code. No network, TeX, cloud allocation or external dataset is needed.

The mathematics/physical construction scripts presently import the original
source package at:
  /Users/brandonrobinson/Jupyter/NNWZW_Section5_Upgrade_20261104/src
Its own paths.py resolves its included backend. For another machine, update that
explicit import root or package those original sources. Do not claim this folder
alone is a standalone portable source release. The radial worker and scorer
use only included capability arrays once prepared.

Set before every numerical command:
  export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1

From this directory, replay mathematical/correctness probes:
  python quotient_first_probe.py
  python polarized_fock_probe.py
  python verify_polarized_map.py

Replay saved pilot scores (no new fitting):
  python score_radial_pilot.py

The capability arrays, frozen pilot protocol, selected radial states and all
training trajectories are included. prepare_radial_pilot.py refuses to overwrite
the protocol. Use a fresh copy if reconstructing capabilities. Training is
separate from replay, for example:
  python radial_worker.py su2_3_physical_capability.npz NEW_source_seed0 0 64
This is a new replay fit, not additional independent evidence. The original
source-selection seal must remain immutable.

Key outputs:
- QUOTIENT_FIRST_RESULTS.json: physical quotient and exact Ward-support baseline.
- POLARIZED_FOCK_RESULTS.json: finite physical Fock/null-descent correctness.
- POLARIZED_MAP_CERTIFICATE.json: independent CAR, phase, and block gauge checks.
- RADIAL_PILOT_PROTOCOL.json, SOURCE_SELECTION_SEAL.json: frozen pilot identities.
- RADIAL_PILOT_RESULTS.json: all neutral physical source/target results.
- RADIAL_CORRECTNESS.json: derivative/map fixture and its disclosed timing.

These are exploratory development results, not an externally registered study.
