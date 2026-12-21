from nnft_architecture_parameter_scan import (
    ArchitectureSpec,
    evaluate_architecture,
    primitive_kernel_hash,
    run_parameter_scan,
)


def _standard(**updates):
    values = dict(
        family="C",
        rank=2,
        level=3,
        statistics="bosonic_first_order",
        copy_multiplicity=1,
        root_multiplicity_long=1,
        root_multiplicity_short=1,
        direct_sum_sectors=(),
        background_charge_sign=1,
        background_charge_shift="0",
        diagram_automorphism="identity",
        root_mask="full",
        presentation="wakimoto",
        regulator="finite_log_kernel",
    )
    values.update(updates)
    return ArchitectureSpec(**values)


def test_regulator_presentation_and_global_sign_are_implementation_gauge():
    base = _standard()
    changed = _standard(
        presentation="current_bilinear",
        regulator="equivalent_mode_bank",
        background_charge_sign=-1,
    )
    assert primitive_kernel_hash(base) == primitive_kernel_hash(changed)
    result = run_parameter_scan(target_record_ids={"C2_3:full"})
    assert result["implementation_gauge_classes"]


def test_root_mask_is_subalgebra_or_defect_not_duality():
    record = evaluate_architecture(_standard(root_mask="long_roots_only"))
    assert record["relation_type"] == "SUBALGEBRA_OR_DEFECT_RELATION"
    assert record["grade"] == "LOCAL_SIGNATURE_COLLISION"
    assert record["fusion_map_certificate"] is None


def test_unrecognized_local_candidate_is_not_promoted_to_fusion_claim():
    record = evaluate_architecture(_standard(), target_record_ids=())
    assert record["recognized_target_backend"] is None
    assert record["grade"] == "LOCAL_SIGNATURE_COLLISION"
    assert record["fusion_map_certificate"] is None


def test_one_ingredient_perturbations_have_no_negative_control_failure():
    result = run_parameter_scan(target_record_ids={"B2_3:full", "C2_3:full"})
    assert result["one_ingredient_perturbation_controls"]
    assert result["negative_control_failures"] == []
