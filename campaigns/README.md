# Campaign outputs

Directories are grouped by role. Start from `docs/LEVEL_RANK_REPRODUCIBILITY.md`.

## Final results (the paper path)

| directory | stage | produced by |
|---|---|---|
| `level_rank_capacity_v1/` | capacity audit | `scripts/run_level_rank_capacity_audit.py` |
| `level_rank_alignment_atlas_v1/` | four-pair exact alignment atlas | `scripts/run_level_rank_alignment_atlas.py` |
| `level_rank_gauge_transfer_v1/` | gauge certificate + exact and ridge transfer | `scripts/run_level_rank_gauge_transfer.py` |
| `level_rank_gauge_transfer_confirmation_v1/` | final MLP confirmation | `scripts/run_level_rank_gauge_confirmation.py` |

`scripts/run_level_rank_gauge_certificate.py` re-derives the gauge covariance
certificate on its own, cheaply, without the transfer stage.

## Provenance only (the research trajectory)

These record how the final result was arrived at, including two conclusions that
were later corrected. They are **not** part of the reproducibility path and
their drivers are deprecated entry points.

| directory | what it recorded | superseded by |
|---|---|---|
| `level_rank_learning_interface_v1/` | frozen leakage-free feature interface for `SU(3)₄ ↔ SU(4)₃` | still read by the learning stages |
| `level_rank_bridge_learning_v1/` | first pair-level learning campaign; null result | `level_rank_gauge_transfer_confirmation_v1` |
| `level_rank_triple_learning_v1/` | orbit-triple learnability gate; source of the frozen MLP | still read for the frozen architecture |
| `level_rank_alignment_complexity_v1/` | exact `m* = 3` for the `Q = 5` pair | `level_rank_alignment_atlas_v1` (all four pairs) |
| `level_rank_asymmetric_transfer_v1/` | asymmetric label-transport pilot | `level_rank_gauge_transfer_v1` |
| `level_rank_alignment_distortion_v1/` | distortion spectrum and MLP sensitivity for one pair | `level_rank_alignment_atlas_v1` |

Two corrections happened along this trajectory and are documented in the reports
that made them:

* The identity permutation was used as a "no alignment" control before the atlas
  showed it **is** `Θ` on three of the four certified pairs — a labelling
  convention, not a null alignment. The gauge randomization in
  `level_rank_gauge_transfer_v1` is what removes the convention.
* `m_ε` was first evaluated on a five-point grid that stopped just below the
  first transition. The atlas computes it as an exact piecewise-constant
  function instead.
