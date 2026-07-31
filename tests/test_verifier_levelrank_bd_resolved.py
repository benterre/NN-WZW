import numpy as np

from nnwzw.verifiers.levelrank import verify_level_rank_pair
from nnwzw.verifiers.mappings.bd_resolved import BDResolvedLevelRankVerifier


def test_bd23_resolved_fusion_passes():
    verifier = BDResolvedLevelRankVerifier(2, 3)
    audit = verifier.audit()
    assert audit.passed
    assert audit.resolved_fusion_mismatches == 0
    assert audit.fixed_pair_resolution_passed
    assert audit.unresolved_single_orbit_mismatches > 0


def test_bd24_map_and_normalization_are_nontrivial():
    audit = BDResolvedLevelRankVerifier(2, 4).audit()
    assert audit.passed
    assert audit.map_bijective
    assert audit.vacuum_preserved
    assert all(v > 0 for v in audit.wrong_normalization_mismatches.values())
    assert audit.shuffled_packet_mismatches > 0


def test_reduced_tensor_is_integer_associative_ring():
    verifier = BDResolvedLevelRankVerifier(3, 3)
    B = verifier.B.reduced_fusion_tensor()
    N = np.rint(B).astype(np.int64)
    assert np.max(np.abs(B - N)) < 1e-9
    audit = verifier.audit()
    assert audit.resolved_fusion_minimum >= 0
    assert audit.resolved_fusion_vacuum_residual == 0
    assert audit.resolved_fusion_associativity_residual == 0


def test_verify_level_rank_pair_bd_resolved_all_gates_pass():
    verification = verify_level_rank_pair(correspondence="BD_resolved", b_rank=2, half_b_level=3)
    assert verification.passed
    table = verification.gate_table()
    assert table["kinematic"] is True
    assert table["algebraic"] is True
    assert table["modular"] is True
    assert table["categorical"] is True


def test_negative_control_unresolved_single_orbit_selection():
    # Comparing B tensor orbits against a single (unresolved) D orbit member
    # -- instead of the full resolved packet -- must fail to reproduce the
    # fusion ring for non-spinor-symmetric packets.
    audit = BDResolvedLevelRankVerifier(2, 3).audit()
    assert audit.unresolved_single_orbit_mismatches > 0


def test_negative_control_wrong_normalizations():
    # same_input_average, orthonormal, and raw are all documented as wrong
    # normalizations for the resolved B/D correspondence (distinct from both
    # the C-type vacuum correction and the odd-B/B orthonormal normalization).
    audit = BDResolvedLevelRankVerifier(2, 4).audit()
    assert set(audit.wrong_normalization_mismatches) == {"same_input_average", "orthonormal", "raw"}
    for name, mismatches in audit.wrong_normalization_mismatches.items():
        assert mismatches > 0, f"{name} unexpectedly reproduced the fusion ring"


def test_negative_control_shuffled_packet_map():
    audit = BDResolvedLevelRankVerifier(2, 4).audit()
    assert audit.shuffled_packet_mismatches > 0
