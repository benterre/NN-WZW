import numpy as np

from bd_neural_primary_bridge_experiment import audit_pair, kernel_jet_audit


def test_kernel_jet_converges():
    rows = kernel_jet_audit((512, 1024, 2048, 4096))
    assert rows[-1].max_universal_residual < 2e-5
    assert rows[-1].max_universal_residual < rows[0].max_universal_residual


def test_b2_6_d3_5_primary_bridge():
    audit = audit_pair(2, 3)
    assert audit.passed
    assert audit.selected_convention.current_phase_sign == 1
    assert audit.selected_convention.improvement_phase_sign == -1
    assert audit.selected_convention.vertex_phase_sign == 1
    assert audit.code_sign_pair_has_no_passing_vertex_phase
    assert audit.full_matrix_current_primary_certified is False


def test_b2_8_d4_5_spinor_resolution():
    audit = audit_pair(2, 4)
    assert audit.passed
    assert audit.d_spinor_automorphism_orthogonality_residual < 1e-10
    assert audit.d_spinor_charge_map_residual < 1e-10
    assert audit.fixed_pair_resolution_passed
    assert audit.unresolved_single_orbit_fusion_mismatches > 0
