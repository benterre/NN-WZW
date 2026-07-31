# Pre-Discovery Verifier Provenance

Every substantial port from `/Users/brandonrobinson/Jupyter/nnwzw_experiments`
into this branch, with what changed and whether numerical behavior changed.
`nnwzw_experiments` is not a git repository, so "source commit" is recorded
as file mtime instead (all four files + tests share mtime `2026-07-27 08:21`,
i.e. they were written together as one bundle).

## 1. C-type level-rank fusion verifier

- Source: `nnwzw_experiments/architecture_duality_discovery_seed_v2/levelrank_fusion_bridge.py` (558 lines, mtime 2026-07-27)
- Destination: `nnwzw/verifiers/mappings/c_type.py`
- What was refactored: import of `VerifierResult` added; a new
  `to_verifier_results(audit)` adapter function appended at the end,
  decomposing `LevelRankFusionAudit` into `modular` (x2, one per side) and
  `categorical` (x1, the vacuum-normalized-complement fusion comparison)
  `VerifierResult` entries. A one-line module-header provenance comment was
  added.
- What was NOT changed: every class, dataclass field, formula, and docstring
  in the body (`WZWSpec`, `CWeight`, `ModularAudit`, `LevelRankFusionAudit`,
  `NeuralLocalEvidence`, `IntegratedBridgeAudit`, `CTypeFusionBackend`,
  `CTypeLevelRankVerifier`, `integrate_evidence`, `run_c_target_audit`,
  `run_c_wakimoto_bridge`, `main`) is byte-for-byte identical to the source.
  The vacuum-normalized complement correction
  (`_raw_complement_map` composed with `_vacuum_normalized_map` via the
  order-two center simple current) is preserved exactly, including the
  built-in negative-control assertions (`raw[0] != 0`, `raw_mismatches > 0`,
  `shuffled_map_fusion_mismatches > 0`) inside `audit_pair`.
- Numerical behavior changed: **no**.

## 2. Odd B/B level-rank fusion verifier

- Source: `nnwzw_experiments/architecture_duality_discovery_seed_v2/b_odd_levelrank_experiment.py` (609 lines, mtime 2026-07-27)
- Destination: `nnwzw/verifiers/mappings/b_odd.py`
- What was refactored: same pattern -- `VerifierResult` import + trailing
  `to_verifier_results(audit)` adapter, decomposing `BOddLevelRankAudit`
  into `modular` (x2), `algebraic` (x1, the orbit-map bijectivity/vacuum/
  sector/fixed-exchange/qdim-scaling/S-relation checks), and `categorical`
  (x1, the certified `sqrt_orbit_basis` orbit-fusion comparison, reported
  alongside all five candidate normalizations and both negative controls).
- What was NOT changed: `BSpec`, `BWeight`, `BOrbit`, `ModularAudit`,
  `FusionNormalizationAudit`, `BOddLevelRankAudit`, `BTypeOddFusionBackend`
  (including `_build_s_matrix`, `_build_orbits`, `orbit_fusion_value` with
  its five normalization branches), and `BOddLevelRankExperiment`
  (`_orbit_map`, `_wrong_uniform_complement_map`,
  `_fusion_normalization_audit`, `audit_pair`) are byte-for-byte identical.
  The certified **orthonormal (sqrt) orbit-sum normalization** --
  `total / sqrt(|A|*|B|*|C|)` -- and the sector-dependent orbit map (tensor
  subsets reflected as `L+1-x`, spinor subsets left raw) are preserved
  exactly, including the requirement (enforced by `test_b2_7_b3_5_orbit_fusion`,
  ported unchanged) that the naive `input_average` normalization fails.
- Numerical behavior changed: **no**.

## 3. Resolved B-even/D-odd level-rank fusion verifier

- Source: `nnwzw_experiments/architecture_duality_discovery_seed_v2/bd_resolved_levelrank_experiment.py` (748 lines, mtime 2026-07-27)
- Destination: `nnwzw/verifiers/mappings/bd_resolved.py`
- What was refactored: same pattern -- `VerifierResult` import + trailing
  `to_verifier_results(audit)` adapter, decomposing `BDResolvedAudit` into
  `modular` (x2, B-even-tensor and D-odd backends), `algebraic` (x1, the
  resolved-packet map bijectivity/vacuum/fixed-pair-resolution, the
  family-specific S-matrix scaling relation, and the half-integer
  conformal-weight-sum quantization), and `categorical` (x1, the resolved
  fusion-value identity `M_B == M_D` with all four negative controls:
  unresolved single-orbit selection, same-input-average, orthonormal, raw,
  and shuffled-packet).
- What was NOT changed: `BDEvenOddSpec`, `BWeight`, `BOrbit`, `DWeight`,
  `DOrbit`, `DResolvedPacket`, `ModularAudit`, `BDResolvedAudit`,
  `BTypeEvenTensorBackend`, `DTypeOddBackend` (including
  `_build_resolved_packets`, which unions a non-spinor-symmetric D orbit
  with its spinor-conjugate orbit into a multiplicity-2 packet), and
  `BDResolvedLevelRankVerifier` (`_build_map`, `_s_relation_residual`,
  `_half_integer_residual`, `_packet_qdim_residual`,
  `_compare_with_packet_selection`, `audit`) are byte-for-byte identical.
  The asymmetric resolved-invariant normalization
  (B side: `1/(|A||B|)` input-orbit average; D side: `1/(4|P_C|)`
  output-packet average, `4 = |G_D|`) is preserved exactly and is explicitly
  documented as distinct from both the C-type vacuum correction and the
  odd-B/B orthonormal normalization.
- Numerical behavior changed: **no**.

## 4. Optional highest-weight neural primary bridge (B/D)

- Source: `nnwzw_experiments/architecture_duality_discovery_seed_v2/bd_neural_primary_bridge_experiment.py` (550 lines, mtime 2026-07-27)
- Destination: `nnwzw/verifiers/mappings/bd_neural_bridge.py`
- What was refactored: the single import
  `from bd_resolved_levelrank_experiment import (...)` was changed to
  `from .bd_resolved import (...)` to reach the sibling ported module
  instead of the original flat-file script; `from Wakimoto_claude import
  SimpleLieAlgebra` was left as a top-level import (unchanged) because
  `Wakimoto_claude.py` lives at the NN-WZW repo root, exactly as the
  collaborator's own `examples.ipynb` imports it. A trailing
  `to_verifier_results(audit)` adapter wraps the whole
  `BDNeuralPrimaryBridgeAudit` as a single `layer="bridge"` `VerifierResult`
  (never merged into the algebraic/modular/categorical gates -- see
  `docs/LEVELRANK_VERIFIERS.md`).
- What was NOT changed: every dataclass, the convention-lock solver
  (`solve_conventions`, `_branch_h`), the finite log-kernel Laurent-jet
  fitting (`_finite_log_kernel_derivatives`, `_fit_laurent_coefficient`,
  `kernel_jet_audit`), the per-sector primary certification
  (`_sector_summary`), the D spinor-node automorphism audit
  (`_d_spinor_automorphism_audit`), and `audit_pair`/`run_suite` are
  byte-for-byte identical to the source, including the documented sign
  convention `(current_phase_sign, improvement_phase_sign,
  vertex_phase_sign) = (1, -1, 1)` and the negative-control assertion that
  the naive collaborator-code sign pair `(sH,sQ)=(1,1)` has no passing
  vertex phase.
- Numerical behavior changed: **no**.
- Confirmed self-contained relative to the discovery campaign: its only
  non-stdlib/non-numpy imports are `Wakimoto_claude.SimpleLieAlgebra` and
  the sibling `bd_resolved` module (grep-verified against every discovery-
  engine filename listed in the audit doc's exclusion boundary).

## 5. `Wakimoto_claude.py`

- Not re-ported. `diff` between `NN-WZW/Wakimoto_claude.py` (the collaborator's
  canonical copy) and `nnwzw_experiments/architecture_duality_discovery_seed_v2/Wakimoto_claude.py`
  returned no differences (byte-identical, 1344 lines). The collaborator's
  existing copy at the NN-WZW repo root remains the single source of truth
  and is imported directly (by both `nnwzw/verifiers/kinematic.py` and
  `nnwzw/verifiers/mappings/bd_neural_bridge.py`) rather than duplicated.

## New (not ported from anywhere)

- `nnwzw/__init__.py`, `nnwzw/verifiers/__init__.py`,
  `nnwzw/verifiers/mappings/__init__.py` -- package scaffolding.
- `nnwzw/verifiers/result.py` -- `VerifierResult`, `GateSummary`,
  `LevelRankVerification`. New common result API requested by the mission;
  no equivalent existed in either source tree (each experiment had its own
  ad hoc audit dataclass, which is preserved unchanged as `raw_audit` inside
  every `LevelRankVerification`).
- `nnwzw/verifiers/kinematic.py` -- new thin wrapper around the
  collaborator's `SimpleLieAlgebra`. See discrepancy notes in
  `docs/PRE_DISCOVERY_VERIFIER_INTEGRATION_AUDIT.md` for why no sum rule is
  asserted for the odd-B/B and resolved-B/D families.
- `nnwzw/verifiers/levelrank.py` -- new unified `verify_level_rank_pair`
  entry point dispatching to the three family backends.
- `conftest.py` (repo root) -- adds the repo root to `sys.path` so
  `tests/` can import both `nnwzw` and the repo-root `Wakimoto_claude`.
- `tests/test_verifier_*.py` -- the four original test files were carried
  over with corrected imports (`from nnwzw.verifiers.mappings.X import ...`)
  plus additional negative-control tests requested by the mission (wrong
  level, omitted C-series normalization correction, naive B orbit sum,
  unresolved B/D map, shuffled correspondence) that recompute results
  directly against the ported backends rather than only re-running the
  original assertions.
- `docs/`, `notebooks/`, `scripts/`, `results/` -- new, this integration.
