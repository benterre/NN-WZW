"""P0/P1/AUX: sign conventions, non-identifiability, star metric, consistency."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from nnwzw.geometry import higher_moments as HM
from nnwzw.positivity import completion as CO
from nnwzw.positivity import sign_theorem as ST

ROOT = Path(__file__).resolve().parents[1]
P0 = ROOT / "campaigns" / "positive_level_stochastic_v1"
P1 = ROOT / "campaigns" / "level_rank_common_observable_v1"
AG = ROOT / "campaigns" / "architecture_geometry_v1"
PTS = np.exp(2j * np.pi * np.arange(4) / 4)


# ---------------- exact affine sign conventions ----------------
def test_certified_convention_recorded_with_source_hash():
    d = json.loads((P0 / "CERTIFIED_OPE_CONVENTION.json").read_text())
    assert d["sigma_k"] == 1 and d["sigma_f"] == 1
    assert d["certificate_sign_mismatch"] is True
    assert d["mismatch_factor"] == -1.0
    assert len(d["source_sha256"]) == 64
    assert d["double_pole_code"], "the code line setting the double pole was not found"


@pytest.mark.parametrize("c", [1.0, -1.0, 2.0, 0.5, 1j, -1j, 1 + 1j])
def test_classical_sign_theorem_invariant_is_minus_one(c):
    r = ST.ope_from_cross_covariance(c)
    assert np.isclose(ST.classical_invariant(r["sigma_k"], r["sigma_f"]), -1.0)


def test_certified_invariant_is_plus_one():
    assert np.isclose(ST.classical_invariant(ST.CERTIFIED_SIGMA_K,
                                             ST.CERTIFIED_SIGMA_F), +1.0)


def test_wick_double_pole_has_the_opposite_sign_to_the_certificate():
    z, w = 0.19 * (1 - 0.13j), 0.0
    h = 1.0 / (z - w)
    t = ST.generators(3)
    wick = ST.two_current_double_pole(h, 1.0 / (w - z), t[0], t[0], 2)
    cert = ST.certification_double_pole(h, t[0], t[0], 2)
    assert np.isclose(wick / cert, -1.0)


def test_simple_pole_is_the_commutator_only_for_antisymmetric_H():
    t = ST.generators(3)
    m, n = t[0], t[1]
    comm = m @ n - n @ m
    anti = m @ n + n @ m
    assert not np.allclose(comm, anti)


@pytest.mark.parametrize("repair", ST.REPAIRS)
def test_no_trivial_convention_repair_fixes_the_full_algebra(repair):
    out = ST.apply_repair(repair, -1.0, 1.0)
    assert not np.isclose(out["invariant"], 1.0), repair["name"]


def test_j_to_ij_repairs_the_central_term_only():
    out = ST.apply_repair(
        next(r for r in ST.REPAIRS if r["name"] == "J -> iJ"), -1.0, 1.0)
    assert np.isclose(out["sigma_k"], 1.0)          # central term looks fixed
    assert not np.isclose(out["invariant"], 1.0)    # the algebra is not


@pytest.mark.parametrize("n", [3, 4, 5, 6])
def test_psi_psi_contraction_forbidden_for_N_ge_3(n):
    assert ST.fundamental_squared_invariants(n) == 0


def test_su2_has_exactly_one_fundamental_squared_invariant():
    assert ST.fundamental_squared_invariants(2) == 1


# ---------------- cubic tensor / no false d claim ----------------
@pytest.mark.parametrize("n,k", [(2, 3), (3, 2), (4, 3)])
def test_cubic_tensor_is_f_and_not_d(n, k):
    t3 = HM.third_tensor_exact(n, k, PTS, (0, 1, 2))["T3"]
    f = ST.structure_constants(n)
    a = HM.propagator_matrix(PTS)
    probe = a[0, 1] * a[1, 2] * a[2, 0]
    assert np.allclose(t3, 0.5j * k * f * probe, atol=1e-12)
    assert np.allclose(t3, -np.transpose(t3, (1, 0, 2)), atol=1e-12)


def test_fourth_order_does_not_claim_d_structure_for_su2():
    dec = HM.decompose_invariants(
        HM.fourth_cumulant_exact(2, 3, PTS, (0, 1, 2, 3))["Q4"], 2)
    assert dec["d_tensor_vanishes"]
    # structural: the three dd invariants must be absent by name, not by substring
    dd = {"d_abe_d_cde", "d_ace_d_bde", "d_ade_d_bce"}
    assert not (dd & set(dec["basis_names"]))
    assert len(dec["basis_names"]) == 6
    assert HM.structure_constants(2)["d_sq"] < 1e-20


# ---------------- similarity non-identifiability ----------------
def _test_mats():
    a = CO.propagator(np.exp(2j * np.pi * np.arange(3) / 3))
    t = ST.generators(3)
    return [np.kron(t[i], np.diag(np.eye(3)[0]) @ a) for i in range(3)]


def test_holomorphic_moments_invariant_under_nonunitary_similarity():
    mats = _test_mats()
    h0 = CO.holomorphic_moments(mats)
    for seed in range(3):
        s = CO.random_similarity(mats[0].shape[0], seed=seed + 1, unitary=False)
        assert np.max(np.abs(CO.holomorphic_moments(CO.similarity(mats, s))
                             - h0)) < 1e-9


def test_conjugated_moments_change_under_nonunitary_similarity():
    mats = _test_mats()
    c0 = CO.conjugated_moments(mats)
    changed = False
    for seed in range(3):
        s = CO.random_similarity(mats[0].shape[0], seed=seed + 1, unitary=False)
        if np.max(np.abs(CO.conjugated_moments(CO.similarity(mats, s)) - c0)) > 1e-3:
            changed = True
    assert changed


def test_unitary_similarity_preserves_both():
    mats = _test_mats()
    h0, c0 = CO.holomorphic_moments(mats), CO.conjugated_moments(mats)
    for seed in range(3):
        s = CO.random_similarity(mats[0].shape[0], seed=seed + 1, unitary=True)
        ms = CO.similarity(mats, s)
        assert np.max(np.abs(CO.holomorphic_moments(ms) - h0)) < 1e-9
        assert np.max(np.abs(CO.conjugated_moments(ms) - c0)) < 1e-9


# ---------------- star metric ----------------
@pytest.mark.parametrize("n,m", [(2, 3), (3, 3)])
def test_star_metric_equations_have_no_positive_solution(n, m):
    p = np.exp(2j * np.pi * np.arange(m) / m)
    a = CO.propagator(p)
    t = ST.generators(n)
    mats, weights = [], []
    for ai in range(len(t)):
        for mi in range(m):
            e = np.zeros((m, m))
            e[mi, mi] = 1.0
            mats.append(np.kron(t[ai], e @ a))
            weights.append(p[mi] ** 2)
    sol = CO.solve_star_metric(mats, weights)
    assert sol["max_residual"] < 1e-10, "null vectors must actually solve the system"
    assert sol["solution_space_dimension"] >= 1
    assert sol["any_positive_definite_solution"] is False


def test_star_metric_uses_column_major_vectorisation():
    """vec(A X B) = (B^T (x) A) vec(X) is column-major; a row-major reshape
    silently produces vectors that do not solve the system."""
    n, m = 2, 3
    p = np.exp(2j * np.pi * np.arange(m) / m)
    a = CO.propagator(p)
    t = ST.generators(n)
    mats = [np.kron(t[0], np.diag(np.eye(m)[0]) @ a)]
    weights = [p[0] ** 2]
    sol = CO.solve_star_metric(mats, weights)
    assert sol["max_residual"] < 1e-10


# ---------------- projective consistency ----------------
def test_nested_probe_holomorphic_consistent_conjugated_not():
    z_large = np.exp(2j * np.pi * np.arange(5) / 8)
    z_small = z_large[:3]
    r = CO.nested_consistency(z_small, z_large, k=2, n_colour=3)
    assert r["holomorphic_consistent"]
    assert r["holomorphic_max_deviation"] < 1e-12
    assert not r["conjugated_consistent"]
    assert r["conjugated_max_deviation"] > 1e-3


def test_support_restricted_whitening_reports_rank():
    cov = np.diag([2.0, 1.0, 0.0, 0.0])
    w = CO.support_restricted_whitening(cov)
    assert w["rank"] == 2 and w["is_singular"] and w["n_null_directions"] == 2
    assert w["whitener"].shape == (4, 2)


# ---------------- artifacts / frozen ----------------
def test_p0_status_and_artifacts():
    s = json.loads((P0 / "SUMMARY.json").read_text())
    assert s["A2"]["verdict"] == "CLASSICAL_SIGN_NO_GO_PROVED"
    assert s["A3_any_repair_works"] is False
    assert s["A4"] == "POSITIVE_GAUSSIAN_BILINEAR_NO_GO"
    assert s["B3"] == "STAR_STRUCTURE_INCOMPATIBLE_WITH_POSITIVE_METRIC"
    assert s["B4"] == "PROJECTIVE_CONSISTENCY_FAIL"
    assert s["P0C_status"] == "NO_POSITIVE_STOCHASTIC_COMPLETION_IN_TESTED_CLASS"
    assert s["ml_claim_made"] is False
    assert s["assumption_that_must_be_abandoned"].startswith("commutativity")
    for name in ("P0_SPEC.md", "CERTIFIED_OPE_CONVENTION.json",
                 "CLASSICAL_SIGN_THEOREM.md", "CONVENTION_REPAIR_TABLE.csv",
                 "GAUSSIAN_CLASS_SEARCH.json",
                 "HOLOMORPHIC_MOMENT_NONIDENTIFIABILITY.md",
                 "STAR_METRIC_SOLUTIONS.json", "PROJECTIVE_CONSISTENCY.csv",
                 "P0_STATUS.md"):
        assert (P0 / name).exists(), name


def test_p1_transport_is_not_inferred_from_dimension_matching():
    t = json.loads((P1 / "transport_map.json").read_text())
    assert t["transport_map_constructed"] is False
    assert t["not_inferred_from_dimension_matching"] is True
    s = json.loads((P1 / "SUMMARY.json").read_text())
    assert s["kz_status"] == "PASS"
    assert s["kz_max_residual"] < 1e-8
    assert s["ml_claim_made"] is False


def test_aux_benchmark_is_labelled_non_physical():
    s = json.loads((ROOT / "campaigns" / "aux_cubic_learning_v1"
                    / "SUMMARY.json").read_text())
    assert s["physical_status"] == "NOT_WZW_PHYSICAL"
    for forbidden in ("conformal-block learning", "level-rank learning",
                      "WZW compression", "physical current classification"):
        assert forbidden in s["forbidden_claims"]


def test_no_mutation_of_frozen_ag6_artifacts():
    s = json.loads((AG / "ag6" / "SUMMARY.json").read_text())
    assert s["AG6A"] == "THIRD_ORDER_LEVEL_SIGNAL_CERTIFIED"
    assert s["AG6B"] == "FOURTH_ORDER_ADDS_NO_INFORMATION"
    assert s["AG6C"] == "FULL_PRIOR_LAW_SIGNAL_WEAK"
    assert all(d["matches"] for d in s["dual_ratio_check"])
    assert json.loads((AG / "tangent_geometry.json").read_text())["outcome"] \
        == "PTK_COLLAPSES_TO_PRIOR"
    man = json.loads((ROOT / "campaigns" / "wzw_realdata_benchmark_v1"
                      / "RELEASE_MANIFEST.json").read_text())
    bad = [a["path"] for a in man["artifacts"]
           if not (ROOT / a["path"]).exists()
           or hashlib.sha256((ROOT / a["path"]).read_bytes()).hexdigest() != a["sha256"]]
    assert not bad, bad
