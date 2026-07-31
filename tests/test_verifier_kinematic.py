from nnwzw.verifiers.kinematic import kinematic_gate, kinematic_pair_gate


def test_su2_dimension_and_central_charge():
    result = kinematic_gate("A", 1, 5)
    assert result.passed
    assert result.layer == "kinematic"
    assert result.observables["dim"] == 3
    assert result.observables["c_sugawara"] == 5 * 3 / (5 + 2)


def test_negative_level_fails():
    result = kinematic_gate("A", 1, 0)
    assert not result.passed
    assert result.diagnostics["checks"]["level_positive_integer"] is False


def test_c_type_certified_sum_rule_passes():
    result = kinematic_pair_gate(("C", 2, 3), ("C", 3, 2), certified_sum_rule=2 * 2 * 3)
    assert result.passed
    assert result.status == "KINEMATIC_SUM_RULE_CERTIFIED"
    assert abs(result.residuals["sum_rule_residual"]) < 1e-9


def test_c_type_wrong_sum_rule_fails():
    # Negative control: an incorrect sum-rule constant must be rejected.
    result = kinematic_pair_gate(("C", 2, 3), ("C", 3, 2), certified_sum_rule=999.0)
    assert not result.passed
    assert result.diagnostics["checks"]["certified_sum_rule"] is False


def test_b_odd_pair_has_no_asserted_sum_rule():
    # No certified central-charge sum rule exists in the ported source for
    # the odd-B/B correspondence; the kinematic gate must not invent one.
    result = kinematic_pair_gate(("B", 2, 5), ("B", 2, 5), certified_sum_rule=None)
    assert result.passed
    assert result.status == "KINEMATIC_CONSISTENT_NO_SUM_RULE"
    assert "c_source" in result.observables and "c_dual" in result.observables
    assert result.expected["certified_sum_rule"] is None
