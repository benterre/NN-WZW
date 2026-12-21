import numpy as np

from levelrank_fusion_bridge import (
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
    result = CTypeLevelRankVerifier().audit_pair(
        WZWSpec("C", 2, 3), WZWSpec("C", 3, 2)
    )
    integrated = integrate_evidence(result)
    assert integrated.passed
    assert integrated.grade == "TARGET_FUSION_ONLY_CERTIFIED"
