"""R1-R5: CAR signs, dual realization, neural lift, branching."""
from __future__ import annotations

import hashlib
import json
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

from nnwzw.operator import branching as BR
from nnwzw.operator import car
from nnwzw.operator import neural_lift as NL
from nnwzw.positivity import sign_theorem as ST

ROOT = Path(__file__).resolve().parents[1]
W = ROOT / "campaigns" / "wzw_operator_rebuild_v1"
ATLAS = ((2, 3), (3, 2), (2, 4), (4, 2), (3, 4), (4, 3), (2, 6), (6, 2))
CUT = 9


# ---------------- CAR signs and Fock positivity ----------------
def test_car_relations_exact():
    v = car.verify_car(car.car_operators(4))
    assert v["car_exact"]
    assert v["max_anticommutator_cc"] == 0.0
    assert v["max_deviation_cc_dagger"] == 0.0


def test_fock_positivity_is_hilbert_not_classical():
    p = car.fock_positivity(car.car_operators(4))
    assert p["number_operator_is_psd"] and p["vacuum_annihilated"]
    assert p["inner_product_positive_definite"]
    assert p["classical_probability_claim"] is False


# ---------------- colour current: central term and simple pole ----------------
@pytest.mark.parametrize("n,k", ATLAS)
@pytest.mark.parametrize("m", [1, 2, 3])
def test_colour_current_central_term_is_positive_level_K(n, k, m):
    sea = car.full_sea(n, k, CUT)
    a = car.colour_current_matrix(n, k, CUT, 0, m)
    b = car.colour_current_matrix(n, k, CUT, 0, -m)
    s = car.schwinger_term(a, b, sea)
    assert abs(s - k * 0.5 * m) < 1e-9
    assert s.real > 0, "the fermionic central term must be POSITIVE"


@pytest.mark.parametrize("n,k", [(2, 3), (3, 2), (4, 3)])
def test_colour_current_simple_pole_is_the_commutator(n, k):
    f = car.structure_constants(n)
    for a in range(min(3, n * n - 1)):
        for b in range(min(3, n * n - 1)):
            r = car.affine_relation_residual(n, k, CUT, a, b, 2, -2)
            assert r["structure_residual_interior"] < 1e-9
    assert np.max(np.abs(f + np.transpose(f, (1, 0, 2)))) < 1e-9


def test_truncation_residual_is_boundary_supported_only():
    n, k, m = 2, 3, 2
    r = car.affine_relation_residual(n, k, CUT, 0, 1, m, -m)
    assert r["structure_residual_interior"] < 1e-12
    assert r["structure_residual_full"] > 1e-3      # boundary artifact is real


# ---------------- flavour level, commutant, u(1) ----------------
@pytest.mark.parametrize("n,k", [(2, 3), (3, 2), (2, 4), (4, 3)])
def test_flavour_current_has_level_N(n, k):
    sea = car.full_sea(n, k, CUT)
    for m in (1, 2):
        a = car.flavour_current_matrix(n, k, CUT, 0, m)
        b = car.flavour_current_matrix(n, k, CUT, 0, -m)
        assert abs(car.schwinger_term(a, b, sea) - n * 0.5 * m) < 1e-9


@pytest.mark.parametrize("n,k", [(2, 3), (3, 2), (3, 4), (4, 3)])
def test_colour_and_flavour_currents_commute(n, k):
    sea = car.full_sea(n, k, CUT)
    for m in (1, 2):
        for p in (-1, 1):
            a = car.colour_current_matrix(n, k, CUT, 0, m)
            b = car.flavour_current_matrix(n, k, CUT, 0, p)
            mask = car.interior_mask(n, k, CUT, abs(m) + abs(p) + 1)
            assert np.abs(car.commutator(a, b))[np.ix_(mask, mask)].max() < 1e-12
            assert abs(car.schwinger_term(a, b, sea)) < 1e-9


@pytest.mark.parametrize("n,k", ATLAS)
def test_u1_current_has_level_NK(n, k):
    sea = car.full_sea(n, k, CUT)
    for m in (1, 2):
        a = car.u1_current_matrix(n, k, CUT, m)
        b = car.u1_current_matrix(n, k, CUT, -m)
        assert abs(car.schwinger_term(a, b, sea) - n * k * m) < 1e-9


@pytest.mark.parametrize("n,k", ATLAS)
def test_sugawara_central_charge_identity_exact(n, k):
    c1 = Fraction(k * (n * n - 1), n + k)
    c2 = Fraction(n * (k * k - 1), n + k)
    assert c1 + c2 + 1 == n * k


# ---------------- neural lift ----------------
def test_chiral_kernel_is_not_classically_positive_definite():
    p = NL.positivity_contrast(np.exp(2j * np.pi * np.arange(6) / 6))
    assert p["chiral_kernel_is_antisymmetric"]
    assert p["chiral_kernel_positive_definite"] is False
    assert p["szego_positive_definite"] is True


def test_existing_feature_kernel_converges_to_the_chiral_propagator():
    z = 1.6 * np.exp(2j * np.pi * np.arange(5) / 5)
    w = 0.7 * np.exp(2j * np.pi * (np.arange(5) + 0.5) / 5)
    rows = NL.convergence(z, w, [8, 16, 32, 64])
    assert rows[-1]["max_error"] < 1e-12
    for a, b in zip(rows, rows[1:]):
        assert b["max_error"] < a["max_error"]


def test_hardy_features_are_orthonormal_and_car_lift_is_exact():
    z = 1.6 * np.exp(2j * np.pi * np.arange(5) / 5)
    w = 0.7 * np.exp(2j * np.pi * (np.arange(5) + 0.5) / 5)
    r = NL.car_lift_contraction(32, z, w)
    assert r["features_orthonormal"]
    assert r["one_particle_gram_deviation_from_identity"] < 1e-8
    assert r["contraction_max_error"] < 1e-10


def test_random_features_do_not_reproduce_the_propagator_per_draw():
    z = 1.6 * np.exp(2j * np.pi * np.arange(4) / 4)
    w = 0.7 * np.exp(2j * np.pi * (np.arange(4) + 0.5) / 4)
    r = NL.random_feature_contraction(32, z, w, seed=0, n_draws=100)
    assert r["single_draw_reproduces_propagator"] is False
    assert r["mean_per_draw_error"] > 1e-2
    assert r["ensemble_mean_error"] < r["mean_per_draw_error"]


def test_learned_isometry_preserves_car_and_the_kernel():
    z = 1.6 * np.exp(2j * np.pi * np.arange(4) / 4)
    w = 0.7 * np.exp(2j * np.pi * (np.arange(4) + 0.5) / 4)
    r = NL.learned_isometry_contraction(32, z, w, seed=1)
    assert r["unitary_deviation"] < 1e-10
    assert r["contraction_max_error"] < 1e-10


# ---------------- branching ----------------
@pytest.mark.parametrize("n,k", ATLAS)
def test_branching_weight_identity_is_exact(n, k):
    t = BR.branching_table(n, k)
    for row in t["rows"]:
        assert Fraction(row["difference"]) == 0, row


@pytest.mark.parametrize("n,k", [(2, 3), (3, 4), (2, 6)])
def test_transpose_is_injective_but_not_surjective(n, k):
    parts = BR.young_in_box(n - 1, k)
    images = {BR.transpose(p) for p in parts}
    assert len(images) == len(parts)                     # injective
    assert images != set(BR.young_in_box(k - 1, n))      # not surjective


def test_branching_agrees_with_frozen_orbit_bridge():
    from nnwzw.levelrank import backend as BK
    for _label, left, right in BK.CERTIFIED_PAIRS:
        ol = len(BK.load_backend()._load_theory(*left).orbits)
        orr = len(BK.load_backend()._load_theory(*right).orbits)
        assert ol == orr


# ---------------- negative regression on the falsified construction ----------------
def test_commuting_stochastic_current_still_gives_the_wrong_sign():
    """Regression: the old commuting construction must keep failing.

    If this ever starts passing, the classical no-go has been silently broken.
    """
    for c in (1.0, -1.0, 2.0, 1j, -1j):
        r = ST.ope_from_cross_covariance(c)
        assert np.isclose(ST.classical_invariant(r["sigma_k"], r["sigma_f"]), -1.0)
    sea = car.full_sea(2, 3, CUT)
    a = car.colour_current_matrix(2, 3, CUT, 0, 1)
    b = car.colour_current_matrix(2, 3, CUT, 0, -1)
    fermionic = car.schwinger_term(a, b, sea).real
    assert fermionic > 0                       # CAR: positive level
    assert ST.ope_from_cross_covariance(1.0)["sigma_k"].real < 0   # commuting: negative


# ---------------- artifacts / frozen ----------------
def test_rebuild_artifacts_and_verdicts():
    s = json.loads((W / "SUMMARY.json").read_text())
    assert s["R1"] == "FERMIONIC_AFFINE_SUN_K_CERTIFIED"
    assert s["R2"] == "LEVEL_RANK_CONFORMAL_EMBEDDING_CERTIFIED"
    assert s["R3"] == "NEURAL_CAR_LIFT_CERTIFIED"
    assert s["R5"] == "FERMIONIC_LEVEL_RANK_BRANCHING_CERTIFIED"
    assert s["R6"] == "NOT_RUN"
    assert s["classical_stochastic_claim"] is False
    assert s["ml_claim"] is False
    assert s["neural_contribution_vacuous_with_fixed_basis"] is True
    for name in ("REBUILD_SPEC.md", "CLAIM_DEPENDENCY_AUDIT.md",
                 "fermion_current_certificate.json", "dual_current_certificate.json",
                 "sugawara_embedding.json", "neural_feature_audit.json",
                 "neural_car_lift.json", "branching_table.json",
                 "first_block_map.json", "REBUILD_STATUS.md"):
        assert (W / name).exists(), name


def test_no_mutation_of_frozen_p0_and_ag6_artifacts():
    p0 = json.loads((ROOT / "campaigns" / "positive_level_stochastic_v1"
                     / "SUMMARY.json").read_text())
    assert p0["P0C_status"] == "NO_POSITIVE_STOCHASTIC_COMPLETION_IN_TESTED_CLASS"
    assert p0["A2"]["verdict"] == "CLASSICAL_SIGN_NO_GO_PROVED"
    ag6 = json.loads((ROOT / "campaigns" / "architecture_geometry_v1" / "ag6"
                      / "SUMMARY.json").read_text())
    assert ag6["AG6A"] == "THIRD_ORDER_LEVEL_SIGNAL_CERTIFIED"
    assert ag6["AG6B"] == "FOURTH_ORDER_ADDS_NO_INFORMATION"
    man = json.loads((ROOT / "campaigns" / "wzw_realdata_benchmark_v1"
                      / "RELEASE_MANIFEST.json").read_text())
    bad = [a["path"] for a in man["artifacts"]
           if not (ROOT / a["path"]).exists()
           or hashlib.sha256((ROOT / a["path"]).read_bytes()).hexdigest() != a["sha256"]]
    assert not bad, bad
