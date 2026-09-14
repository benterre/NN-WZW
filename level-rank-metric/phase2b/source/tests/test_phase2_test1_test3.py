"""Phase 2 Test One / Test Three: common block observable and resources."""
from __future__ import annotations

import hashlib, json
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

from nnwzw.blocks import kz, subspace as SS, transport as TR

ROOT = Path(__file__).resolve().parents[1]
T1 = ROOT / "campaigns" / "phase2_test1_common_observable_v1"
T3 = ROOT / "campaigns" / "phase2_test3_resources_v1"


@pytest.fixture(scope="module")
def systems():
    g2 = [kz.su2_generators(1)] * 2 + [kz.su2_generators(2)] * 2
    g3 = [kz.su3_generators(False)] * 2 + [kz.su3_generators(True)] * 2
    return kz.kz_system(g2, [2, 2, 3, 3], 5.0), kz.kz_system(g3, [3, 3, 3, 3], 5.0)


@pytest.fixture(scope="module")
def solved(systems):
    s2, s3 = systems
    xs, pa = kz.integrate(s2, 0.10, 0.90, steps=20000)
    _, pb = kz.integrate(s3, 0.10, 0.90, steps=20000)
    return s2, s3, xs, pa, pb, TR.solve_pairing(s2, s3)["P"]


# ---------------- O1 ----------------
def test_coset_central_charge_is_zero_and_argument_prerequisites():
    for n, k in ((2, 3), (3, 2), (3, 4), (6, 2)):
        assert Fraction(k * (n * n - 1), n + k) + Fraction(n * (k * k - 1), n + k) + 1 == n * k
    d = json.loads((T1 / "stress_tensor_embedding.json").read_text())
    assert d["central_charge_of_coset"] == 0
    assert d["verdict"] == "FULL_STRESS_TENSOR_EMBEDDING_CERTIFIED"
    assert "positive" in d["argument"]
    assert d["scope_limitation"]


# ---------------- O2/O3 ----------------
def test_both_block_spaces_have_dimension_two(systems):
    s2, s3 = systems
    assert s2["dimension"] == 2 and s3["dimension"] == 2


def test_kz_residues_reproduce_each_sides_own_exponents(systems):
    s2, s3 = systems
    got = sorted(float(v.real) for v in np.linalg.eigvals(s2["residue_0"]))
    want = sorted([float(Fraction(0) - 2 * Fraction(3, 20)),
                   float(Fraction(2, 5) - 2 * Fraction(3, 20))])
    assert np.allclose(got, want, atol=1e-10)
    got = sorted(float(v.real) for v in np.linalg.eigvals(s3["residue_0"]))
    want = sorted([float(-Fraction(4, 15)), float(Fraction(2, 3) - 2 * Fraction(4, 15))])
    assert np.allclose(got, want, atol=1e-10)


def test_kz_residual_small(solved):
    s2, s3, xs, pa, pb, _ = solved
    assert kz.kz_residual(s2, xs, pa) < 1e-5
    assert kz.kz_residual(s3, xs, pb) < 1e-5


def test_no_duality_input_in_either_kz_system():
    """Structural: the KZ module imports nothing from the transport/pairing side.

    Checked by AST over imports and call names rather than by grepping prose --
    the module docstring legitimately names the dual pair it is used for.
    """
    import ast
    tree = ast.parse((ROOT / "nnwzw" / "blocks" / "kz.py").read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module:
            assert "transport" not in node.module
            assert "subspace" not in node.module
        if isinstance(node, ast.Name):
            assert node.id not in ("solve_pairing", "u1_factor", "P")
    # each side is built from its own generators and dims only
    import inspect
    sig = inspect.signature(kz.kz_system)
    assert list(sig.parameters) == ["gens_per_site", "dims", "k_plus_h"]


# ---------------- O4 ----------------
def test_ambient_exponents_sum_to_zero_on_every_channel_pair():
    u0, u1 = Fraction(1, 6), Fraction(1, 3)
    assert Fraction(1, 10) - Fraction(4, 15) + u0 == 0          # j=1 <-> 3bar
    assert -Fraction(3, 10) + Fraction(2, 15) + u0 == 0         # j=0 <-> 6
    assert -Fraction(2, 5) + Fraction(1, 15) + u1 == 0          # j=1/2 <-> 8
    assert Fraction(1, 5) - Fraction(8, 15) + u1 == 0           # j=3/2 <-> 1


def test_pairing_is_unique_and_rank_two(systems):
    s2, s3 = systems
    r = TR.solve_pairing(s2, s3)
    assert r["solution_space_dimension"] == 1
    assert r["rank"] == 2
    assert r["residual_at_0"] < 1e-12 and r["residual_at_1"] < 1e-12
    assert r["derived_from_block_values"] is False


# ---------------- O5 ----------------
def test_kz_intertwining_holds(solved):
    s2, s3, xs, pa, pb, p = solved
    h = TR.horizontality_error(s2, s3, p, xs, pa, pb)
    assert h["constant"] and h["relative_drift"] < 1e-8


def test_transport_matches_in_amplitude_and_phase_not_only_projectively(solved):
    _, _, xs, pa, pb, p = solved
    rows = TR.transport_validation(p, xs, pa, pb, base_index=0)
    assert max(r["relative_block_error"] for r in rows) < 1e-8
    assert min(r["fidelity"] for r in rows) > 1 - 1e-10
    assert max(r["amplitude_error"] for r in rows) < 1e-8
    assert max(r["phase_error"] for r in rows) < 1e-8


def test_monodromy_intertwining(systems):
    s2, s3 = systems
    p = TR.solve_pairing(s2, s3)["P"]
    m2 = TR.monodromy(s2, 0.5, 0.5, n_steps=3000, around=0.0)
    m3 = TR.monodromy(s3, 0.5, 0.5, n_steps=3000, around=0.0)
    assert np.max(np.abs(m2.T @ p @ m3 * np.exp(2j * np.pi / 6) - p)) < 5e-3


# ---------------- O6 ----------------
def test_cross_ratio_protocol_frozen():
    d = json.loads((T1 / "cross_ratio_protocol.json").read_text())
    assert d["interval"] == [0.10, 0.90]
    assert d["selected_before_any_model_evaluation"] is True
    assert d["chosen_for_performance"] is False
    assert len(d["contiguous_blocks"]) >= 3


# ---------------- O8/O9 ----------------
@pytest.mark.parametrize("L,m", [(64, 8), (32, 8)])
def test_internal_rotation_is_gauge_only(L, m):
    a = SS.audit_internal_rotation(L, m)
    assert a["projector_is_invariant"]
    assert a["verdict"] == "EXISTING_NEURAL_LIFT_GAUGE_ONLY"
    assert a["max_unitarity_deviation"] < 1e-10


def test_trainable_projector_is_hermitian_idempotent_and_moves():
    net = SS.FeatureNetwork(24, 4, 12, seed=0)
    p = net.projector()
    assert np.max(np.abs(p - p.conj().T)) < 1e-10          # P^dag = P
    assert np.max(np.abs(p @ p - p)) < 1e-10               # P^2 = P
    assert abs(float(np.trace(p).real) - 4) < 1e-8         # rank preserved
    t = SS.projector_tangent(net)
    assert t["moves_subspace"] and t["max_dP_dtheta_frobenius"] > 1e-3
    assert t["accessible_tangent_rank"] == t["grassmannian_dimension"]


def test_network_generates_the_subspace_not_a_free_matrix():
    net = SS.FeatureNetwork(24, 4, 12, seed=0)
    b0 = net.b_matrix().copy()
    v = net.get_flat().copy()
    v[0] += 0.5
    net.set_flat(v)
    assert not np.allclose(net.b_matrix(), b0)   # B is a function of the weights
    assert net.n_parameters > 0


# ---------------- Test Three ----------------
def test_accuracy_thresholds_frozen_and_none_dropped():
    d = json.loads((T3 / "accuracy_protocol.json").read_text())
    assert d["thresholds"] == [1e-2, 3e-3, 1e-3]
    assert d["frozen_before_model_evaluation"] is True
    assert d["thresholds_dropped"] == []
    assert max(d["benchmark_error"].values()) < 1e-3 / 10


def test_resource_model_includes_transport_and_no_fock_enumeration():
    d = json.loads((T3 / "resource_model.json").read_text())
    assert d["transport_cost_included"] is True
    assert d["fock_basis_enumerated"] is False
    assert d["equal_2NK_CK_budget_used_as_primary"] is False
    for q in ("m", "L", "p_train", "ops", "M_peak"):
        assert q in d["quantities"]


def test_equal_cost_tolerance_and_meaningful_threshold_recorded():
    import csv
    rows = list(csv.DictReader((T3 / "equal_cost_results.csv").open()))
    assert rows
    for r in rows:
        assert abs(float(r["tolerance"]) - 0.05) < 1e-12
        if r["relative_reduction"]:
            assert (float(r["relative_reduction"]) >= 0.20) == (r["meaningful"] == "True")


def test_transport_overhead_is_accounted():
    import csv
    rows = list(csv.DictReader((T3 / "fixed_rank_results.csv").open()))
    tr = [r for r in rows if r["includes_transport"] == "True"]
    direct = [r for r in rows if r["includes_transport"] == "False"]
    assert tr and direct
    assert min(int(r["ops"]) for r in tr) > max(int(r["ops"]) for r in direct)


# ---------------- handoff / frozen ----------------
def test_handoff_is_complete_and_marks_test_two_as_collaborator_owned():
    d = json.loads((T1 / "TEST2_HANDOFF.json").read_text())
    assert d["test_two_owned_by_collaborator"] is True
    assert d["read_only_for_this_campaign"] is True
    for key in ("observable", "cross_ratio_grid", "pairing_matrix",
                "fixed_hardy_architecture", "trainable_car_architecture",
                "architecture_hashes", "contiguous_blocks"):
        assert key in d
    assert len(d["architecture_hashes"]) == 3


def test_test_two_artifact_not_written_by_this_campaign():
    s = json.loads((T3 / "SUMMARY.json").read_text())
    assert s["test_two_imported"] is False


def test_frozen_upstream_artifacts_untouched():
    p0 = json.loads((ROOT / "campaigns" / "positive_level_stochastic_v1"
                     / "SUMMARY.json").read_text())
    assert p0["P0C_status"] == "NO_POSITIVE_STOCHASTIC_COMPLETION_IN_TESTED_CLASS"
    w = json.loads((ROOT / "campaigns" / "wzw_operator_rebuild_v1" / "SUMMARY.json").read_text())
    assert w["R1"] == "FERMIONIC_AFFINE_SUN_K_CERTIFIED"
    assert w["R2"] == "LEVEL_RANK_CONFORMAL_EMBEDDING_CERTIFIED"
    ag6 = json.loads((ROOT / "campaigns" / "architecture_geometry_v1" / "ag6"
                      / "SUMMARY.json").read_text())
    assert ag6["AG6A"] == "THIRD_ORDER_LEVEL_SIGNAL_CERTIFIED"
    man = json.loads((ROOT / "campaigns" / "wzw_realdata_benchmark_v1"
                      / "RELEASE_MANIFEST.json").read_text())
    bad = [a["path"] for a in man["artifacts"]
           if not (ROOT / a["path"]).exists()
           or hashlib.sha256((ROOT / a["path"]).read_bytes()).hexdigest() != a["sha256"]]
    assert not bad, bad
