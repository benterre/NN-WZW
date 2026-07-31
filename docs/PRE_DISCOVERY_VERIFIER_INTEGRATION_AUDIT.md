# Pre-Discovery Level-Rank Verifier Integration Audit

Date: 2026-07-31
Branch: `integration/pre-discovery-levelrank-verifiers`
Starting commit (collaborator `main`): `9b528bf027200f4791e2bb4bac09d39ba61d6476`
Source working tree at inventory time: `nnwzw_experiments` is not a git
repository (plain directory tree; treated read-only, no changes made).
`NN-WZW` working tree was clean (`git status --short --branch` showed only
`## main...origin/main`, no local diffs) before branching.

This audit was produced by direct inspection of both trees (see
docs/PRE_DISCOVERY_VERIFIER_PROVENANCE.md for the file-by-file port record)
before any code was written into the new `nnwzw/verifiers` package.

## Capability inventory

| Capability | Existing location | Canonical source | Dependencies | Current tests | Integration destination |
|---|---|---|---|---|---|
| Kinematic gate (central charge, dim, rank, dual Coxeter number) | `Wakimoto_claude.py::SimpleLieAlgebra` | NN-WZW (collaborator) | numpy only | none dedicated (used throughout `examples.ipynb`, `run_level_rank`) | `nnwzw/verifiers/kinematic.py` (wraps, does not reimplement) |
| Kinematic MC validation layer (statistical, not exact) | `Wakimoto_claude.py::central_charges_mc`, `run_level_rank` | NN-WZW (collaborator) | numpy/scipy/matplotlib/cupy(optional) | none dedicated | **not ported** -- out of scope; a separate statistical-validation pipeline, not a symbolic verifier gate (see provenance doc discrepancy note) |
| C-type level-rank fusion verifier + vacuum-normalized complement correction | `architecture_duality_discovery_seed_v2/levelrank_fusion_bridge.py` | nnwzw_experiments (pre-discovery) | numpy, stdlib; lazy `Wakimoto_claude` for neural bridge only | `test_levelrank_fusion_bridge.py` (3 tests) | `nnwzw/verifiers/mappings/c_type.py` |
| Odd B/B level-rank fusion verifier + orthonormal (sqrt) orbit-sum normalization | `architecture_duality_discovery_seed_v2/b_odd_levelrank_experiment.py` | nnwzw_experiments (pre-discovery) | numpy, stdlib | `test_b_odd_levelrank_experiment.py` (2 tests) | `nnwzw/verifiers/mappings/b_odd.py` |
| Resolved B-even/D-odd level-rank fusion verifier + resolved D packets | `architecture_duality_discovery_seed_v2/bd_resolved_levelrank_experiment.py` | nnwzw_experiments (pre-discovery) | numpy, stdlib | `test_bd_resolved_levelrank_experiment.py` (3 tests) | `nnwzw/verifiers/mappings/bd_resolved.py` |
| Optional highest-weight neural primary bridge for resolved B/D | `architecture_duality_discovery_seed_v2/bd_neural_primary_bridge_experiment.py` | nnwzw_experiments (pre-discovery) | `Wakimoto_claude.SimpleLieAlgebra` + `bd_resolved_levelrank_experiment` (same directory) | `test_bd_neural_primary_bridge_experiment.py` (2 tests) | `nnwzw/verifiers/mappings/bd_neural_bridge.py` (optional `layer="bridge"`) |
| Common result/audit object | none (each experiment had its own ad hoc dataclass) | new | -- | new | `nnwzw/verifiers/result.py` (`VerifierResult`, `LevelRankVerification`) |
| Unified entry point | none | new | -- | new | `nnwzw/verifiers/levelrank.py::verify_level_rank_pair` |
| A/U-series level-rank infrastructure (SU(N), U(N) cominimal/extension chains) | `nnwzw_experiments/experiments/run_sun_*.py`, `run_un_*.py` (16 files) | nnwzw_experiments (pre-discovery, genealogical ancestor) | top-level `level_rank.py`, `diagnostics.py`, `jetfit.py` | scattered inline `main()` checks, no pytest suite | **not ported** -- out of scope per mission (only B/C/D requested); noted here for provenance since it is the template the `ModularAudit` gate pattern in the four ported files was generalized from |
| SU(2)/SU(3) neural TT/KZ/Sugawara/screening diagnostics stack | `nnwzw_experiments/*.py` top level (18 files) + `experiments/run_su*.py` (40 files) | nnwzw_experiments (parallel, unrelated sub-project) | internal only | scattered | **not ported** -- no B/C/D level-rank logic, not imported by any ported file |

## Exclusion boundary (later discovery-engine machinery)

All later discovery-engine code lives exclusively inside
`nnwzw_experiments/architecture_duality_discovery_seed_v2/` alongside the
pre-discovery verifier suite (that directory is a self-contained "mission
bundle", per its own `README_DISCOVERY_SEED.md`). Confirmed via import-graph
inspection (grep of every import line in the four ported files) that the
dependency arrow runs **discovery -> pre-discovery, never the reverse**:

Excluded (not ported, not depended upon by anything in `nnwzw/verifiers`):

- `architecture_duality_discovery_v2.py` -- fusion-ring collision scan
- `architecture_duality_discovery_v3.py` -- blind exact architecture-duality discovery campaign v3 (imports `nnwzw_experiments.experiments.run_sun_cominimal_level_rank_closure` via a vendored, byte-identical nested copy at `architecture_duality_discovery_seed_v2/nnwzw_experiments/`)
- `architecture_duality_fingerprint_scan.py` -- permutation-invariant fingerprint collision scanner
- `coherent_nality_groupoid.py` -- finite groupoid/coherence audits over certified maps
- `explicit_fusion_map_solver.py` -- blind, family-agnostic fusion-ring isomorphism ("commutant discovery") solver
- `nnft_architecture_parameter_scan.py` -- typed NNFT architecture-parameter scan (imports private helpers from `bd_neural_primary_bridge_experiment.py`, confirming the discovery->pre-discovery dependency direction)
- `run_real_discovery_campaign.py` -- orchestrates `architecture_duality_discovery_v3`
- `wzw_nality_calibration.py` -- three-node n-ality composition calibration
- Their outputs/tests: `architecture_duality_discovery_v2.json`, `discovery_results_v3/`, `results_no_su/`, `test_architecture_duality_discovery_v2.py`, `test_architecture_duality_discovery_v3.py`, `test_explicit_fusion_map_solver.py`, `test_nnft_architecture_parameter_scan.py`, `CODEX_ARCHITECTURE_DUALITY_DISCOVERY_PROMPT_V2.md`, `REAL_DISCOVERY_CAMPAIGN_REPORT.md`
- The vendored nested copy `architecture_duality_discovery_seed_v2/nnwzw_experiments/` (byte-identical snapshot of `level_rank.py`, `diagnostics.py`, `jetfit.py`, and two `experiments/run_sun_*.py` files; used only by `architecture_duality_discovery_v3.py`)

A benign false-positive checked and ruled out: `run_sun_level_rank_audit.py`
and `run_sun_cominimal_level_rank_closure.py` contain the string
"discovery" only in the sense of an in-file *simple-current discovery*
(detection) algorithm -- unrelated to the later architecture-collision
discovery campaign, and not excluded on that basis.

Ported (Layer 1 of the seed bundle -- zero import dependency on any excluded
file above):

1. `levelrank_fusion_bridge.py` + `test_levelrank_fusion_bridge.py`
2. `b_odd_levelrank_experiment.py` + `test_b_odd_levelrank_experiment.py`
3. `bd_resolved_levelrank_experiment.py` + `test_bd_resolved_levelrank_experiment.py`
4. `bd_neural_primary_bridge_experiment.py` + `test_bd_neural_primary_bridge_experiment.py` (ported as an explicitly optional `layer="bridge"` certificate, never merged into the algebraic/modular/categorical proof)
5. `Wakimoto_claude.py` is **not** re-ported -- it is byte-identical (confirmed via `diff`) to the collaborator's own `NN-WZW/Wakimoto_claude.py`, which remains the canonical single copy imported by both the kinematic gate and the neural-bridge module.

## Discrepancy notes between the collaborator's kinematic layer and the ported algebraic/modular/categorical stack

1. **Exact vs. statistical.** The collaborator's `Wakimoto_claude.py` central-charge
   machinery (`central_charges_mc`, `run_level_rank`) is a Monte-Carlo
   *statistical* estimator with tolerance bands (~0.1-0.5%) and per-batch
   error bars. The ported algebraic/modular/categorical gates are *exact*
   finite-arithmetic computations (integer fusion coefficients, S-matrix
   identities to machine precision). Only the exact, non-statistical part of
   the collaborator's code (`SimpleLieAlgebra`: dim, rank, `h_vee`,
   `c_sugawara`) is wrapped as the kinematic gate; the MC estimator is left
   untouched and unwrapped, since conflating a statistical measurement with
   an exact gate would violate the Architecture First evidence hierarchy.
2. **No certified central-charge sum rule for odd-B/B or resolved-B/D.**
   The collaborator's own `run_level_rank` duals table certifies a
   central-charge sum rule only for the A, same-family B/D, and C-type
   pairings (`Nk-1`, `Nk/2`, `2Nk` respectively) -- and the `2Nk` C-type rule
   matches the ported `C_n,k <-> C_k,n` correspondence exactly, so
   `kinematic_pair_gate` asserts it for C-type. But the odd-B/B
   `(B_n)_{2k+1} <-> (B_k)_{2n+1}` and resolved `(B_k)_{2n} <-> (D_n)_{2k+1}`
   correspondences ported from the seed bundle never reference the Sugawara
   central charge anywhere in their source -- they work entirely in
   representation-label/S-matrix space. Deriving a sum-rule constant for
   these from field-theory lore and asserting it as a certified kinematic
   PASS would violate the mission's explicit "do not use field-theory lore
   to fill a missing computational gate" rule. `kinematic_pair_gate` reports
   both central charges as diagnostics for these two families and passes
   only on basic arithmetic sanity, never on an assumed equality.
