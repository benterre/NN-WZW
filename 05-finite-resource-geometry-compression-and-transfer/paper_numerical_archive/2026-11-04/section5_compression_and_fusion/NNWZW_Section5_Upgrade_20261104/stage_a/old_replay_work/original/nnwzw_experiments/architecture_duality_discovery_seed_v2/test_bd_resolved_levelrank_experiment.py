import numpy as np

from bd_resolved_levelrank_experiment import BDResolvedLevelRankVerifier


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
