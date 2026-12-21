import numpy as np

from b_odd_levelrank_experiment import (
    BOddLevelRankExperiment,
    BTypeOddFusionBackend,
)


def test_b_odd_backends_modular():
    for rank, level in [(2, 5), (2, 7), (3, 5)]:
        backend = BTypeOddFusionBackend(rank, level)
        audit = backend.modular_audit()
        assert audit.passed
        assert audit.vacuum_residual == 0
        assert audit.associativity_residual == 0
        assert np.min(backend.fusion_tensor) >= 0


def _sqrt_audit(result):
    return next(x for x in result.fusion_normalizations if x.name == "sqrt_orbit_basis")


def test_b2_5_self_dual_orbit_fusion():
    result = BOddLevelRankExperiment().audit_pair(2, 2)
    assert result.passed_modular_orbit_layer
    assert result.map_bijective
    assert result.vacuum_preserved
    assert result.fixed_length_exchange_passed
    assert _sqrt_audit(result).all_mismatches == 0
    assert result.wrong_reflection_map_mismatches > 0


def test_b2_7_b3_5_orbit_fusion():
    result = BOddLevelRankExperiment(tolerance=1e-8).audit_pair(2, 3)
    assert result.passed_modular_orbit_layer
    assert result.source_orbits == result.dual_orbits == 20
    assert _sqrt_audit(result).all_mismatches == 0
    # The naive SU-style averaging is not the B fixed-point normalization.
    input_average = next(
        x for x in result.fusion_normalizations if x.name == "input_average"
    )
    assert input_average.all_mismatches > 0
