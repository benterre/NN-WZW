import numpy as np

from nnwzw.verifiers.levelrank import verify_level_rank_pair
from nnwzw.verifiers.mappings.c_type import (
    CTypeFusionBackend,
    CTypeLevelRankVerifier,
    WZWSpec,
    integrate_evidence,
)


def test_c_backend_modular_small():
    for n, k in [(1, 3), (2, 2), (2, 3), (3, 2)]:
        backend = CTypeFusionBackend(n, k)
        audit = backend.modular_audit()
        assert audit.passed
        assert audit.vacuum_residual == 0
        assert audit.associativity_residual == 0
        assert np.min(backend.fusion_tensor) >= 0


def test_c23_level_rank_full_fusion():
    verifier = CTypeLevelRankVerifier()
    result = verifier.audit_pair(WZWSpec("C", 2, 3), WZWSpec("C", 3, 2))
    assert result.passed
    assert result.map_bijective
    assert result.vacuum_preserved
    assert result.fusion_mismatches == 0
    assert result.triples_checked == 1000
    assert result.raw_complement_vacuum_preserved is False
    assert result.raw_complement_fusion_mismatches > 0
    assert result.shuffled_map_fusion_mismatches > 0


def test_target_only_provenance_is_honest():
    result = CTypeLevelRankVerifier().audit_pair(WZWSpec("C", 2, 3), WZWSpec("C", 3, 2))
    integrated = integrate_evidence(result)
    assert integrated.passed
    assert integrated.grade == "TARGET_FUSION_ONLY_CERTIFIED"


def test_verify_level_rank_pair_c23_all_gates_pass():
    verification = verify_level_rank_pair(correspondence="C", n=2, k=3)
    assert verification.passed
    table = verification.gate_table()
    assert table["kinematic"] is True
    assert table["modular"] is True
    assert table["categorical"] is True
    # A pass at kinematic must never be reported as evidence for categorical:
    # they are distinct VerifierResult entries with distinct provenance.
    kinematic = verification.by_layer("kinematic")[0]
    categorical = verification.by_layer("categorical")[0]
    assert kinematic.provenance != categorical.provenance


def test_negative_control_wrong_level_is_rejected_by_construction():
    # C_n,k <-> C_k,n requires source.rank == dual.level and vice versa; a
    # mismatched (wrong-level) pairing is rejected before any audit runs.
    import pytest

    with pytest.raises(ValueError):
        CTypeLevelRankVerifier().audit_pair(WZWSpec("C", 2, 3), WZWSpec("C", 3, 3))


def test_negative_control_omitted_vacuum_normalization_correction():
    # The raw subset-complement map (without composing the order-two center
    # simple current on the dual side) must NOT reproduce the fusion ring.
    left = CTypeFusionBackend(2, 3)
    right = CTypeFusionBackend(3, 2)
    raw_map = CTypeLevelRankVerifier._raw_complement_map(left, right)
    mismatches, _ = CTypeLevelRankVerifier._fusion_mismatch_count(
        left.fusion_tensor, right.fusion_tensor, raw_map
    )
    assert raw_map[0] != 0  # fails to send vacuum to vacuum
    assert mismatches > 0  # fails to reproduce the fusion ring


def test_negative_control_shuffled_correspondence():
    left = CTypeFusionBackend(2, 3)
    right = CTypeFusionBackend(3, 2)
    raw = CTypeLevelRankVerifier._raw_complement_map(left, right)
    theta = CTypeLevelRankVerifier._vacuum_normalized_map(left, right, raw)
    shuffled = list(theta)
    shuffled[1], shuffled[2] = shuffled[2], shuffled[1]
    mismatches, _ = CTypeLevelRankVerifier._fusion_mismatch_count(
        left.fusion_tensor, right.fusion_tensor, shuffled
    )
    assert mismatches > 0
