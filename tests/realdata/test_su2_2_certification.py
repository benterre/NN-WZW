"""Gate W0A: SU(2)_2 certification regressions."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
CERT = (ROOT / "campaigns" / "wzw_realdata_benchmark_v1" / "su2_2_certification"
        / "su2_2_certification.json")
pytestmark = pytest.mark.skipif(not CERT.exists(), reason="certification not run")


def load():
    return json.loads(CERT.read_text())


def test_su2_2_is_certified_on_every_gate():
    d = load()
    assert d["verdict"] == "SU2_2_CERTIFIED"
    for gate, ok in d["gates"].items():
        assert ok, gate


def test_no_one_off_implementation_was_introduced():
    m = load()["machinery"]
    assert m["one_off_implementation"] is False
    assert m["affine_module"] == "run_sun_neural_affine_current_certification"
    assert m["primary_module"] == "run_sun_neural_primary_certification"


def test_frozen_backend_outputs_were_not_regenerated():
    """The level-rank campaigns pin those CSV hashes; re-running would break them."""
    assert load()["machinery"]["frozen_backend_outputs_regenerated"] is False
    import hashlib
    import csv as _csv
    from nnwzw.levelrank.backend import experiments_root
    pinned = json.loads((ROOT / "campaigns" / "level_rank_gauge_transfer_confirmation_v1"
                         / "frozen_interface.json").read_text())
    root = experiments_root()
    for pair in pinned.values():
        for rel, h in pair["artifact_sha256"].items():
            base = (ROOT / "campaigns" / "level_rank_alignment_atlas_v1"
                    if rel.startswith("atlas/") else
                    ROOT / "campaigns" / "level_rank_gauge_transfer_v1")
            p = base / rel.split("/", 1)[1]
            assert hashlib.sha256(p.read_bytes()).hexdigest() == h, rel
    del _csv, root


def test_tolerances_match_the_frozen_suite():
    m = load()["machinery"]
    assert m["affine_pass_tol"] == 1.0e-8
    assert m["primary_pass_tol"] == 1.0e-8
    assert m["covariance_mode"] == "exact_neural_covariance"
    assert m["width"] == 4096 and m["seed"] == 1234


def test_all_three_integrable_primaries_are_covered():
    b = load()["results"]["SU(2)_2"]["backend"]
    assert b["n_primaries"] == 3
    assert b["primary_spins_j"] == ["0", "1/2", "1"]
    assert b["alcove_matches_integrable_set"]
    p = load()["results"]["SU(2)_2"]["primary"]
    assert int(p["n_weights_tested"]) == int(p["n_primary_readouts_implemented"]) == 3


def test_affine_residuals_are_at_machine_precision():
    a = load()["results"]["SU(2)_2"]["affine"]
    for key in ("cartan_cartan_max_error", "cartan_root_max_error",
                "opposite_root_max_error", "additive_root_closure_max_error",
                "jacobi_residual", "serre_residual", "level_normalization_residual"):
        assert a[key] < 1.0e-8, (key, a[key])


def test_primary_residuals_are_at_machine_precision():
    p = load()["results"]["SU(2)_2"]["primary"]
    for key in ("max_highest_weight_residual", "max_current_primary_residual",
                "max_representation_commutator_residual",
                "max_conformal_weight_residual"):
        assert float(p[key]) < 1.0e-8, (key, p[key])


def test_backend_modular_and_verlinde_properties():
    b = load()["results"]["SU(2)_2"]["backend"]
    assert b["backend_status"] == "PASS"
    assert b["unitarity_max_error"] < 1e-12
    assert b["integrality_max_error"] < 1e-12
    assert b["associativity_max_error"] < 1e-12
    assert b["fusion_is_integral"] and b["fusion_nonnegative"]
    # SU(2)_2 is the Ising fusion ring: quantum dimensions 1, sqrt(2), 1
    qd = sorted(b["quantum_dimensions"].values())
    assert qd[0] == pytest.approx(1.0, abs=1e-9)
    assert qd[2] == pytest.approx(2 ** 0.5, abs=1e-9)
    assert b["simple_current_order"] == 2


def test_negative_controls_follow_the_frozen_convention():
    """Controls are certified by FAILING their target, recorded as
    PASS_NEGATIVE_CONTROL -- not by a 'FAIL' status string."""
    d = load()
    a = d["results"]["SU(2)_2"]["affine"]
    p = d["results"]["SU(2)_2"]["primary"]
    assert a["wrong_level_control_status"] == "PASS_NEGATIVE_CONTROL"
    assert a["wrong_root_control_status"] == "PASS_NEGATIVE_CONTROL"
    assert p["negative_controls_status"] == "PASS_NEGATIVE_CONTROL"
    assert "failing their target" in d["negative_control_convention"]


def test_su2_2_matches_the_already_certified_su2_theories():
    d = load()["results"]
    if "SU(2)_3" not in d:
        pytest.skip("reference theories not re-certified in this run")
    for lab in ("SU(2)_3", "SU(2)_4", "SU(2)_5"):
        assert d[lab]["affine"]["overall_status"] == \
            d["SU(2)_2"]["affine"]["overall_status"]
        assert d[lab]["primary"]["final_label"] == \
            d["SU(2)_2"]["primary"]["final_label"]


def test_certification_makes_no_level_rank_family_claim():
    assert "NOT a level-rank family claim" in load()["purpose"]
