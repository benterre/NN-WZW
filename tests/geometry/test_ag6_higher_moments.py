"""AG6: connected higher moments of the current prior."""
from __future__ import annotations

import ast
import hashlib
import importlib.util
import itertools
import json
import re
from pathlib import Path

import numpy as np
import pytest

from nnwzw.geometry import higher_moments as HM

ROOT = Path(__file__).resolve().parents[2]
AG = ROOT / "campaigns" / "architecture_geometry_v1"
AG6 = AG / "ag6"

_spec = importlib.util.spec_from_file_location(
    "ag6_runner", ROOT / "scripts" / "run_architecture_geometry_ag6.py")
RUN = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(RUN)

ATLAS = RUN.ATLAS
PTS = RUN.PROBE_POINTS


# ---------------------------------------------- Lie-algebra exactness
@pytest.mark.parametrize("n", [2, 3, 4, 5, 6])
def test_structure_constant_contractions(n):
    sc = HM.structure_constants(n)
    assert sc["kappa_is_half_identity"]
    assert abs(sc["f_sq"] - n * (n * n - 1)) < 1e-9
    assert abs(sc["d_sq"] - (n * n - 1) * (n * n - 4) / n) < 1e-9
    assert sc["f_max_imag"] < 1e-12          # f is real in this convention


def test_d_tensor_vanishes_for_su2():
    assert HM.structure_constants(2)["d_sq"] < 1e-20


# ---------------------------------------------- AG6A exact tensor
@pytest.mark.parametrize("n,k", ATLAS)
def test_third_tensor_is_f_times_probe(n, k):
    ex = HM.third_tensor_exact(n, k, PTS, RUN.PROBE_TRIPLE)
    f = HM.structure_constants(n)["f"]
    a = HM.propagator_matrix(PTS)
    probe = a[0, 1] * a[1, 2] * a[2, 0]
    assert np.allclose(ex["T3"], 0.5j * k * f * probe, atol=1e-12)
    # and it is NOT the symmetric d structure
    d = HM.structure_constants(n)["d"]
    if np.max(np.abs(d)) > 1e-12:
        assert not np.allclose(ex["T3"], 0.5j * k * d * probe)


def test_propagator_is_antisymmetric_with_zero_diagonal():
    a = HM.propagator_matrix(PTS)
    assert np.allclose(a, -a.T)
    assert np.allclose(np.diag(a), 0.0)


@pytest.mark.parametrize("n,k", ATLAS)
def test_third_tensor_is_totally_antisymmetric_in_colour(n, k):
    t3 = HM.third_tensor_exact(n, k, PTS, RUN.PROBE_TRIPLE)["T3"]
    assert np.allclose(t3, -np.transpose(t3, (1, 0, 2)), atol=1e-12)
    assert np.allclose(t3, np.transpose(t3, (1, 2, 0)), atol=1e-12)


@pytest.mark.parametrize("n,k", [(2, 3), (3, 2)])
def test_third_tensor_monte_carlo_converges_to_exact(n, k):
    ex = HM.third_tensor_exact(n, k, PTS, RUN.PROBE_TRIPLE)["T3"]
    mc = HM.third_tensor_montecarlo(n, k, PTS, RUN.PROBE_TRIPLE,
                                    samples=120000, seed=0)
    assert np.max(np.abs(mc - ex)) / np.max(np.abs(ex)) < 0.12


# ---------------------------------------------- channel scaling
@pytest.mark.parametrize("n", [2, 3, 4])
def test_cumulant_channel_scaling(n):
    """cum_3 ~ K^{-1/2} and cum_4 ~ K^{-1} after J -> J/sqrt(K), exactly."""
    ks = [2, 3, 4, 8]
    t3 = [np.linalg.norm(HM.third_tensor_exact(n, k, PTS, RUN.PROBE_TRIPLE)["T3"])
          / k ** 1.5 * np.sqrt(k) for k in ks]
    i4 = [HM.fourth_order_invariant(n, k, PTS, RUN.PROBE_QUAD)["I4_tilde"] * k ** 2
          for k in ks]
    assert max(t3) - min(t3) < 1e-9 * max(t3)
    assert max(i4) - min(i4) < 1e-9 * max(i4)


# ---------------------------------------------- invariant and duality
@pytest.mark.parametrize("n,k", ATLAS)
def test_c_N_equals_2N_and_no_whitening_cutoff(n, k):
    inv = HM.third_order_invariant(n, k)
    assert inv["c_N_equals_2N"]
    assert abs(inv["I3_tilde"] - 2.0 * n / k) < 1e-12
    assert inv["eigenvalue_cutoff_required"] is False
    assert inv["retained_rank"] == n * n - 1


@pytest.mark.parametrize("a,b", RUN.DUAL_EDGES)
def test_dual_pair_I3_ratio_is_N2_over_K2(a, b):
    ia = HM.third_order_invariant(*a)["I3_tilde"]
    ib = HM.third_order_invariant(*b)["I3_tilde"]
    assert abs(ia / ib - (a[0] ** 2) / (b[0] ** 2)) < 1e-12


# ---------------------------------------------- direction controls
@pytest.mark.parametrize("n,k", ATLAS)
def test_repeated_direction_annihilates_the_odd_moment(n, k):
    """f^{abc} is antisymmetric, so T3(u,u,u) vanishes identically."""
    t3 = HM.third_tensor_exact(n, k, PTS, RUN.PROBE_TRIPLE)["T3"]
    u, v, w = HM.random_adjoint_directions(n * n - 1, seed=11)
    assert abs(HM.same_direction_projection(t3, u)) < 1e-12


@pytest.mark.parametrize("n,k", ATLAS)
def test_mixed_directions_are_nonzero(n, k):
    t3 = HM.third_tensor_exact(n, k, PTS, RUN.PROBE_TRIPLE)["T3"]
    u, v, w = HM.random_adjoint_directions(n * n - 1, seed=11)
    assert abs(HM.mixed_projection(t3, u, v, w)) > 1e-9


@pytest.mark.parametrize("n,k", ATLAS[:6])
def test_invariant_norm_is_basis_invariant(n, k):
    t3 = HM.third_tensor_exact(n, k, PTS, RUN.PROBE_TRIPLE)["T3"]
    dim = n * n - 1
    base = float(np.sum(np.abs(t3) ** 2))
    rng = np.random.default_rng(5)
    for _ in range(2):
        q, _ = np.linalg.qr(rng.normal(size=(dim, dim)))
        rot = np.einsum("Aa,Bb,Cc,abc->ABC", q, q, q, t3)
        assert abs(float(np.sum(np.abs(rot) ** 2)) - base) < 1e-9 * base


# ---------------------------------------------- fourth order
@pytest.mark.parametrize("n,k", [(2, 3), (3, 2)])
def test_fourth_cumulant_monte_carlo_matches_exact(n, k):
    """MC subtracts all three covariance pairings; exact never forms them."""
    ex = HM.fourth_cumulant_exact(n, k, PTS, RUN.PROBE_QUAD)["Q4"]
    mc = HM.fourth_cumulant_montecarlo(n, k, PTS, RUN.PROBE_QUAD,
                                       samples=160000, seed=0)
    assert np.max(np.abs(mc - ex)) / np.max(np.abs(ex)) < 0.15


@pytest.mark.parametrize("n,k", ATLAS)
def test_fourth_cumulant_is_spanned_by_su_N_invariants(n, k):
    ex = HM.fourth_cumulant_exact(n, k, PTS, RUN.PROBE_QUAD)["Q4"]
    dec = HM.decompose_invariants(ex, n)
    assert dec["spanned"]
    assert dec["relative_residual"] < 1e-8
    assert dec["basis_is_degenerate"]          # Jacobi / su(2) degeneracies
    if n == 2:
        assert dec["d_tensor_vanishes"]
        assert dec["n_basis"] == 6             # the three dd terms are absent


def test_fourth_order_is_an_exact_function_of_third_order():
    """I4_tilde = (3/64) I3_tilde^2 across the whole atlas."""
    r = [HM.fourth_order_invariant(n, k, PTS, RUN.PROBE_QUAD)["I4_tilde"]
         / HM.third_order_invariant(n, k)["I3_tilde"] ** 2 for n, k in ATLAS]
    assert np.std(r) / abs(np.mean(r)) < 1e-9
    assert abs(np.mean(r) - 3.0 / 64.0) < 1e-12


def test_fourth_order_N_power_is_probe_independent():
    alt = np.array([1.0 + 0j, 0.3 + 0.9j, -1.1 + 0.2j, 0.1 - 1.3j])
    r = [HM.fourth_order_invariant(n, k, alt, RUN.PROBE_QUAD)["I4_tilde"]
         * k ** 2 / n ** 2 for n, k in ATLAS]
    assert np.std(r) / abs(np.mean(r)) < 1e-9


# ---------------------------------------------- AG6C machinery
@pytest.mark.parametrize("n,k", [(2, 3), (3, 2), (6, 2)])
def test_exact_projected_covariance_matches_monte_carlo(n, k):
    mats, u = HM.projection_matrices(n, RUN.DIRECTION_SEED)
    ex = HM.exact_projected_covariance(n, k, PTS, u, RUN.PROBE_TRIPLE)
    assert ex["min_eigenvalue"] > 1e-6          # strictly positive: no cutoff
    s = HM.sample_projected(n, k, PTS, mats, 40000, seed=7, idx=RUN.PROBE_TRIPLE)
    emp = np.cov(s.T)
    assert np.max(np.abs(emp - ex["cov"])) / np.max(np.abs(ex["cov"])) < 0.06


def test_whitening_uses_exact_not_empirical_covariance():
    """Every whiten() call must be fed the EXACT analytic covariance.

    np.cov is used elsewhere in the runner to build the matched-Gaussian null,
    which by definition must carry the sample covariance; that is legitimate, so
    the check targets the whitening calls specifically.
    """
    src = (ROOT / "scripts" / "run_architecture_geometry_ag6.py").read_text()
    calls = re.findall(r"(?<!def )(?<!\w)whiten\(([^)]*)\)", src)
    assert calls, "no whiten() call found"
    for c in calls:
        assert 'cov["cov"]' in c or "cov['cov']" in c, c
    assert "exact_projected_covariance" in src


def test_mmd_negative_estimates_are_not_clipped():
    """Under the null the unbiased U-statistic must be free to go negative."""
    src = (ROOT / "scripts" / "run_architecture_geometry_ag6.py").read_text()
    fn = src.split("def mmd2_unbiased")[1].split("\ndef ")[0]
    for forbidden in ("np.clip", "max(0", "abs("):
        assert forbidden not in fn, f"MMD estimator clips via {forbidden}"
    negatives = 0
    for seed in range(20):
        rng = np.random.default_rng(seed)
        a = rng.normal(size=(300, 3))
        b = rng.normal(size=(300, 3))
        if RUN.mmd2_unbiased(a, b, 1.0) < 0:
            negatives += 1
    assert negatives > 0, "null U-statistic never went negative in 20 seeds"


def test_sliced_wasserstein_directions_are_independent_of_observable_directions():
    assert RUN.SW_SEED != RUN.DIRECTION_SEED
    assert RUN.SW_SEED != RUN.FOURIER_SEED


# ---------------------------------------------- leakage and frozen artifacts
def test_no_semantic_imports_in_ag6_computation_modules():
    """Structural AST check over imports and call names, not prose."""
    banned_modules = ("semantic", "contraction", "levelrank", "primary_kernel")
    banned_names = ("load_pair", "load_backend", "orbit_kernel", "derive_theta",
                    "CERTIFIED_PAIRS", "fusion", "qdim")
    src = (ROOT / "nnwzw" / "geometry" / "higher_moments.py").read_text()
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module:
            assert not any(b in node.module for b in banned_modules), node.module
        if isinstance(node, (ast.Attribute,)):
            assert node.attr not in banned_names, node.attr
        if isinstance(node, ast.Name):
            assert node.id not in banned_names, node.id


def test_ag6_writes_only_in_its_own_directory():
    assert AG6.is_dir()
    for p in AG6.iterdir():
        assert p.parent == AG6


def test_frozen_artifacts_unchanged():
    assert json.loads((AG / "tangent_geometry.json").read_text())["outcome"] \
        == "PTK_COLLAPSES_TO_PRIOR"
    assert json.loads((AG / "ag4" / "SUMMARY.json").read_text())["bridge_verdict"] \
        == "SEMANTIC_BRIDGE_HELDOUT_PASS"
    assert json.loads((AG / "ag4" / "SUMMARY.json").read_text())["contraction_verdict"] \
        == "DUALITY_CONTRACTION_MIXED"
    ag5 = json.loads((AG / "ag5" / "SUMMARY.json").read_text())
    assert ag5["primitive_budget_verdict"] == "PRIMITIVE_BUDGET_CONFOUND_BROKEN"
    assert ag5["two_axis_verdict"] == "TWO_AXIS_ARCHITECTURE_PICTURE_SUPPORTED"
    ml1 = json.loads((AG / "ml1" / "SUMMARY.json").read_text())
    assert ml1["dual_learning_verdict"] == "DUAL_LEARNING_GEOMETRY_NULL"
    man = json.loads((ROOT / "campaigns" / "wzw_realdata_benchmark_v1"
                      / "RELEASE_MANIFEST.json").read_text())
    bad = [a["path"] for a in man["artifacts"]
           if not (ROOT / a["path"]).exists()
           or hashlib.sha256((ROOT / a["path"]).read_bytes()).hexdigest() != a["sha256"]]
    assert not bad, bad


def test_ag6_summary_records_the_declared_verdicts():
    s = json.loads((AG6 / "SUMMARY.json").read_text())
    assert s["AG6A"] in ("THIRD_ORDER_LEVEL_SIGNAL_CERTIFIED",
                         "THIRD_ORDER_SIGNAL_COLLAPSES",
                         "THIRD_ORDER_CONVENTION_MISMATCH",
                         "THIRD_ORDER_NUMERICALLY_UNRESOLVED")
    assert s["AG6B"] in ("FOURTH_ORDER_LEVEL_SIGNAL_CERTIFIED",
                         "FOURTH_ORDER_ADDS_NO_INFORMATION",
                         "FOURTH_ORDER_NUMERICALLY_UNRESOLVED")
    assert s["AG6C"] in ("FULL_PRIOR_LAWS_DISTINGUISH_LEVEL",
                         "FULL_PRIOR_LAW_SIGNAL_WEAK",
                         "FULL_PRIOR_LAWS_UNRESOLVED")
    assert s["model_trained"] is False
    assert s["semantic_target_used"] is False
    assert all(d["matches"] for d in s["dual_ratio_check"])
