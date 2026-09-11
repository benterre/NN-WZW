"""Tests for every analytic and invariance statement in the AG0-AG3 track."""
from __future__ import annotations

import itertools
import math

import numpy as np
import pytest

from nnwzw.capacity import level_rank_capacity as CAP
from nnwzw.geometry import architecture as ARCH
from nnwzw.geometry import current as CUR
from nnwzw.geometry import distances as DIST
from nnwzw.geometry import screening as SCR
from nnwzw.geometry import tangent as TAN

POINTS = ARCH.probe_grid()
LAMBDAS = ARCH.LAMBDA_GRID
ATLAS = ARCH.ATLAS


@pytest.fixture(scope="module")
def kernels():
    out = {}
    for n, k in ATLAS:
        raw, norm, h = CUR.analytic_kernels(n, k, POINTS, ARCH.EPSILON)
        out[(n, k)] = dict(raw=raw, norm=norm, h=h)
    return out


# ---------------------------------------------------------------- AG0
def test_probe_grid_is_frozen_and_real():
    assert POINTS.shape == (16,)
    assert np.isrealobj(POINTS)
    assert ARCH.EPSILON == 0.3
    assert LAMBDAS.shape == (41,)


def test_regulated_kernel_is_positive_definite_on_the_frozen_grid():
    """The AG grid must be real: on the complex circle H_eps is only complex
    symmetric, its hermitised part has negative eigenvalues, and d_eff acquires a
    pole.  On a real grid H_eps = G.G is PSD by the Schur product theorem."""
    h = CAP.regulated_two_point(POINTS, ARCH.EPSILON)
    assert np.allclose(h, h.conj().T)
    assert np.min(np.linalg.eigvalsh(h)) > 0
    g = 1.0 / np.sqrt((POINTS[:, None] - POINTS[None, :]) ** 2 + ARCH.EPSILON ** 2)
    assert np.allclose(g * g, h)
    assert np.min(np.linalg.eigvalsh(g)) > 0


@pytest.mark.parametrize("n,k", ATLAS)
def test_d_eff_is_bounded_by_the_matrix_dimension(n, k, kernels):
    """Guards the pole that a non-PSD grid produced (d_eff = 112.5 at dim 48)."""
    ev = DIST.spectrum(kernels[(n, k)]["norm"])
    curve = DIST.d_eff_curve(ev, LAMBDAS)
    assert np.all(curve > 0)
    assert np.max(curve) <= ev.size + 1e-8
    assert np.all(np.diff(curve) < 1e-12)          # monotone decreasing in lambda


@pytest.mark.parametrize("n", [2, 3, 4, 5])
def test_generator_normalization_is_kappa_identity_over_two(n):
    kappa = CAP.killing_metric(CAP.su_generators(n))
    assert np.allclose(kappa, np.eye(n * n - 1) / 2, atol=1e-12)
    assert ARCH.generator_normalization(n)["kappa_is_half_identity"]


@pytest.mark.parametrize("n", [2, 3, 4, 5])
def test_root_data_matches_A_series(n):
    rd = ARCH.root_data(n)
    assert rd["rank"] == n - 1
    # h^vee is DERIVED from the root-sum identity, not assumed
    assert abs(rd["h_vee"] - n) < 1e-9
    assert rd["n_positive_roots"] == n * (n - 1) // 2
    r = n - 1
    cartan = 2 * np.eye(r) - np.eye(r, k=1) - np.eye(r, k=-1)
    assert np.allclose(rd["simple_gram"], cartan, atol=1e-12)


@pytest.mark.parametrize("n,k", ATLAS)
def test_architecture_record_budgets(n, k):
    rec = ARCH.architecture_record(n, k)
    assert rec["primitive_channels"] == 2 * n * k
    assert rec["current_dimension"] == n * n - 1
    assert rec["boson_rank"] == n - 1
    assert rec["positive_root_count"] == n * (n - 1) // 2
    assert rec["n_integrable_primaries"] == math.comb(n + k - 1, k)


# ---------------------------------------------------------------- AG1
@pytest.mark.parametrize("n,k", ATLAS)
def test_analytic_kernel_matches_constructor(n, k, kernels):
    raw = kernels[(n, k)]["raw"]
    assert np.allclose(raw, CAP.current_gram(POINTS, ARCH.EPSILON, n, k), atol=1e-10)


@pytest.mark.parametrize("n,k", ATLAS)
def test_kronecker_certificate(n, k):
    cert = CAP.kronecker_certificate(POINTS, ARCH.EPSILON, n, k)
    assert cert["factorises"]
    assert cert["max_abs_deviation"] < 1e-10


@pytest.mark.parametrize("n,k", ATLAS)
def test_c_raw_equals_K_over_two_times_identity_kron_H(n, k, kernels):
    d = kernels[(n, k)]
    expected = (k / 2.0) * np.kron(np.eye(n * n - 1), d["h"])
    assert np.allclose(d["raw"], expected, atol=1e-12)
    assert np.allclose(d["norm"], d["raw"] / k, atol=1e-12)


def test_c_norm_is_independent_of_K(kernels):
    """C_norm = (1/2) I (x) H_eps carries no dependence on K whatsoever."""
    for n in (2, 3, 4, 5):
        same_n = [t for t in ATLAS if t[0] == n]
        for a, b in itertools.combinations(same_n, 2):
            assert np.allclose(kernels[a]["norm"], kernels[b]["norm"], atol=1e-12)


@pytest.mark.parametrize("n,k", ATLAS)
def test_norm_spectrum_is_half_H_with_multiplicity(n, k, kernels):
    d = kernels[(n, k)]
    ev = DIST.spectrum(d["norm"])
    h_ev = DIST.spectrum(d["h"]) / 2.0
    expected = np.sort(np.repeat(h_ev, n * n - 1))[::-1]
    assert np.allclose(ev, expected, atol=1e-10)


@pytest.mark.parametrize("n,k", ATLAS)
def test_trace_identity(n, k, kernels):
    d = kernels[(n, k)]
    assert np.isclose(np.trace(d["raw"]).real,
                      (k / 2.0) * (n * n - 1) * np.trace(d["h"]).real, rtol=1e-12)


def test_step_w1_is_exactly_zero_for_identical_measures():
    """The regression this estimator exists to prevent.

    Quantile matching between order statistics of different sample sizes gives a
    spurious ~1e-2 residual for two samples describing the identical measure.
    """
    base = np.array([5.0, 3.0, 3.0, 1.0, 0.5])
    a = np.repeat(base, 3)
    b = np.repeat(base, 8)
    assert DIST.wasserstein1_normalized(a, b) < 1e-12
    q = np.linspace(0, 1, 512)
    naive = np.trapz(np.abs(np.quantile(np.sort(a) / a.mean(), q)
                            - np.quantile(np.sort(b) / b.mean(), q)), q)
    assert naive > 1e-3          # the artifact is real and would have been reported


def test_intensive_current_shape_is_universal_across_the_atlas(kernels):
    """AG1 prediction, strong form: intensive shape identical for ALL 28 pairs."""
    for a, b in itertools.combinations(ATLAS, 2):
        d = DIST.wasserstein1_normalized(DIST.spectrum(kernels[a]["norm"]),
                                         DIST.spectrum(kernels[b]["norm"]))
        assert d < 1e-10, f"{a} vs {b} intensive distance {d}"


def test_extensive_current_distance_nonzero_exactly_when_dimensions_differ(kernels):
    for a, b in itertools.combinations(ATLAS, 2):
        d = DIST.wasserstein1_raw(DIST.spectrum(kernels[a]["norm"]),
                                  DIST.spectrum(kernels[b]["norm"]))
        differ = (a[0] * a[0]) != (b[0] * b[0])
        assert (d > 1e-8) == differ


def test_intensive_d_eff_curve_is_universal(kernels):
    """d_eff/(N^2-1) is the same curve for every theory in the atlas."""
    curves = []
    for n, k in ATLAS:
        ev = DIST.spectrum(kernels[(n, k)]["norm"])
        curves.append(DIST.d_eff_curve(ev, LAMBDAS) / (n * n - 1))
    for c in curves[1:]:
        assert np.allclose(c, curves[0], atol=1e-10)


def test_bures_requires_equal_dimension_and_padding_is_labelled_non_canonical(kernels):
    a, b = kernels[(2, 3)]["norm"], kernels[(3, 2)]["norm"]
    with pytest.raises(ValueError):
        DIST.bures_wasserstein(a, b)
    pad = DIST.bures_zero_padded(a, b)
    assert pad["padding_applied"] is True
    assert pad["canonical"] is False
    assert pad["caveat"]


def test_bures_is_canonical_only_for_equal_dimension_pairs(kernels):
    n_canonical = 0
    for a, b in itertools.combinations(ATLAS, 2):
        res = CUR.intensive_extensive_pair(
            CUR.kernel_report(a[0], a[1], POINTS, ARCH.EPSILON, LAMBDAS),
            CUR.kernel_report(b[0], b[1], POINTS, ARCH.EPSILON, LAMBDAS),
            LAMBDAS, kernels[a], kernels[b])
        assert res["bures_is_canonical"] == (a[0] == b[0])
        n_canonical += res["bures_is_canonical"]
    assert n_canonical == 5


# ---------------------------------------------------------------- AG2
@pytest.mark.parametrize("n,k", ATLAS)
def test_screening_gram_is_cartan_over_N_plus_K(n, k):
    rep = SCR.screening_report(n, k)
    assert rep["gram_is_cartan_over_N_plus_K"]
    assert rep["h_vee_equals_N"]
    r = n - 1
    cartan = 2 * np.eye(r) - np.eye(r, k=1) - np.eye(r, k=-1)
    assert np.allclose(np.array(rep["gram"]), cartan / (n + k), atol=1e-10)
    assert rep["screening_rank"] == n - 1


@pytest.mark.parametrize("n,k", ATLAS)
def test_cartan_spectrum_matches_closed_form(n, k):
    rep = SCR.screening_report(n, k)
    r = n - 1
    analytic = np.sort([2 - 2 * math.cos(math.pi * j / (r + 1))
                        for j in range(1, r + 1)])
    assert np.allclose(np.sort(np.array(rep["cartan_spectrum"])), analytic, atol=1e-10)
    assert rep["cartan_spectrum_matches_analytic"]


def test_screening_incidence_marked_not_available_not_invented():
    rep = SCR.screening_report(3, 2)
    assert rep["screening_incidence_status"] == "NOT_AVAILABLE"
    assert "screen" in rep["screening_incidence_reason"]
    # the genuinely-implemented object is reported under its own separate name
    assert "cartan_current_root_incidence" in rep


def test_dual_partners_share_denominator_but_differ_in_screening_rank():
    for a, b in ARCH.DUAL_EDGES:
        ra, rb = SCR.screening_report(*a), SCR.screening_report(*b)
        assert np.isclose(ra["denominator"], rb["denominator"], atol=1e-9)
        assert ra["screening_rank"] != rb["screening_rank"]


# ---------------------------------------------------------------- invariance
@pytest.mark.parametrize("n,k", ATLAS)
def test_current_spectrum_invariant_under_nuisance_transforms(n, k, kernels):
    c = kernels[(n, k)]["raw"]
    dim, m = n * n - 1, ARCH.PROBE_POINTS
    base = DIST.spectrum(c)
    for mat in (ARCH.perm_primitive_channels(c, dim, m),
                ARCH.perm_current_generators(c, dim, m),
                ARCH.unitary_generator_basis(c, dim, m)):
        assert np.allclose(DIST.spectrum(mat), base, atol=1e-8)


@pytest.mark.parametrize("n,k", ATLAS)
def test_global_rescaling_is_invariant_after_renormalization(n, k, kernels):
    c = kernels[(n, k)]["raw"]
    base = DIST.spectrum(c)
    scaled = DIST.spectrum(ARCH.global_normalization(c))
    assert not np.allclose(scaled, base)                 # the transform does bite
    assert np.allclose(scaled / scaled.sum(), base / base.sum(), atol=1e-12)


@pytest.mark.parametrize("n,k", ATLAS)
def test_simple_root_permutation_leaves_screening_spectrum_unchanged(n, k):
    g = np.array(SCR.screening_report(n, k)["gram"])
    assert np.allclose(DIST.spectrum(ARCH.perm_simple_roots(g)),
                       DIST.spectrum(g), atol=1e-10)


# ---------------------------------------------------------------- AG3
def test_ptk_propagator_squares_to_the_certified_kernel():
    pts = TAN.ptk_probe_grid()
    g = TAN.propagator(pts, TAN.PTK_EPSILON)
    assert np.allclose(g * g, CAP.regulated_two_point(pts, TAN.PTK_EPSILON), atol=1e-12)
    assert np.min(np.linalg.eigvalsh(g)) > 0             # genuinely PSD


@pytest.mark.parametrize("n,k", [(2, 3), (3, 2), (2, 5)])
def test_ptk_is_exactly_twice_the_prior_covariance(n, k):
    pts = TAN.ptk_probe_grid()
    theta, c_raw = TAN.analytic_ptk(n, k, pts, TAN.PTK_EPSILON)
    assert np.allclose(theta, 2.0 * c_raw, atol=1e-12)
    ev_t, ev_c = DIST.spectrum(theta), DIST.spectrum(c_raw)
    assert np.allclose(ev_t / ev_t.sum(), ev_c / ev_c.sum(), atol=1e-12)


def test_ptk_monte_carlo_agrees_with_the_analytic_form():
    pts = TAN.ptk_probe_grid()
    theta_a, c_raw = TAN.analytic_ptk(2, 3, pts, TAN.PTK_EPSILON)
    theta, cov = TAN.monte_carlo_ptk(2, 3, pts, TAN.PTK_EPSILON, seed=0, samples=8000)
    assert np.max(np.abs(theta - theta_a)) / np.max(np.abs(theta_a)) < 0.05
    assert np.max(np.abs(cov - c_raw)) / np.max(np.abs(c_raw)) < 0.10


def test_ptk_is_not_called_an_ntk():
    rep = TAN.ptk_report(2, 3)
    assert rep["is_ntk"] is False
    assert rep["object_name"].startswith("PRIOR TANGENT KERNEL")
    assert "primitive Gaussian coordinate" in rep["xi_is"]
    assert rep["outcome"] == "PTK_COLLAPSES_TO_PRIOR"
