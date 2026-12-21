import pytest
from architecture_duality_discovery_v3 import (
    SU_BACKEND_AVAILABLE,
    _su_records,
    build_backend_registry,
    collision_cascade,
    negative_controls,
    run_blind_calibration,
)
from coherent_nality_groupoid import audit_coherent_groupoid, edges_from_certificates


def _registry():
    return build_backend_registry(
        include_su=False, label_cap=40, product_dimension_cap=8
    )


def test_blind_calibration_recovers_all_three_seed_relations():
    records, _ = _registry()
    result = run_blind_calibration(records)
    assert result["all_passed"]
    assert {x["calibration"] for x in result["calibrations"]} == {
        "C",
        "odd_B",
        "resolved_BD",
    }
    for row in result["calibrations"]:
        assert row["metadata_hidden_from_solver"]
        assert not row["known_map_used"]
        assert row["certificate"]["maximum_tensor_residual"] == 0


def test_every_admitted_derived_layer_is_an_integral_associative_ring():
    records, rejected = _registry()
    derived = [
        r for r in records if r.parents and r.layer_type in {"quotient", "tensor product"}
    ]
    assert derived
    for record in derived:
        audit = record.metadata["validation"]
        assert audit["passed"]
        assert audit["integrality_residual"] <= 1e-8
        assert audit["vacuum_residual"] == 0
        assert audit["associativity_residual"] == 0
    assert all("reason" in item for item in rejected)


def test_collision_survivors_require_explicit_complete_maps():
    records, _ = _registry()
    wanted = {
        "B2_3:full",
        "C2_3:full",
        "C3_2:full",
    }
    subset = [r for r in records if r.record_id in wanted]
    candidates, certified = collision_cascade(subset)
    assert certified
    for item in certified:
        cert = item["certificate"]
        assert cert["status"] == "FUSION_RING_EQUIVALENCE_CERTIFIED"
        assert cert["maximum_tensor_residual"] == 0
        assert cert["complete_triples_checked"] == 1000
    assert all(x["decision"] in {"rejected", "explicit_map_attempted"} for x in candidates)


def test_known_three_node_component_is_coherent_up_to_automorphism():
    records, _ = _registry()
    wanted = {"B2_3:full", "C2_3:full", "C3_2:full"}
    subset = [r for r in records if r.record_id in wanted]
    _, certified = collision_cascade(subset)
    result = audit_coherent_groupoid(
        {r.record_id: r.fusion_tensor for r in subset},
        edges_from_certificates(certified),
        vacuum_indices={r.record_id: r.vacuum_index for r in subset},
    )
    assert result["components"]
    assert result["components"][0]["automorphism_twisted_coherence"]


def test_negative_map_shuffles_distinguish_automorphisms_from_failures():
    records, _ = _registry()
    wanted = {"B2_3:full", "C2_3:full", "C3_2:full"}
    subset = [r for r in records if r.record_id in wanted]
    _, certified = collision_cascade(subset)
    controls = negative_controls(subset, certified)
    assert controls
    assert all(x["passed"] for x in controls)
    assert all(
        (x["complete_tensor_mismatches"] > 0) or not x["shuffle_available"]
        for x in controls
    )


@pytest.mark.skipif(
    not SU_BACKEND_AVAILABLE,
    reason="optional nnwzw_experiments SU backend is not bundled",
)
def test_repository_su_cominimal_backend_is_bundled_and_mapped():
    records, rejected = _su_records(deep=False, label_cap=40)
    assert rejected == []
    wanted = {"A1_3:cominimal_orbits", "A2_2:cominimal_orbits"}
    subset = [r for r in records if r.record_id in wanted]
    _, certified = collision_cascade(subset)
    assert len(certified) == 1
    assert certified[0]["known_equivalence_explanation"] == (
        "KNOWN_SU_COMINIMAL_LEVEL_RANK_CALIBRATION"
    )
