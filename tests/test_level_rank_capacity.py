"""Focused tests for the level-rank capacity audit."""
from __future__ import annotations
import json, math, sys
from pathlib import Path
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from nnwzw.capacity import level_rank_capacity as C

CAMPAIGN = ROOT / "campaigns" / "level_rank_capacity_v1"
PAIRS = [(2, 3), (2, 4), (2, 5), (3, 4), (3, 7)]


@pytest.mark.parametrize("n,k", PAIRS)
def test_primitive_count_is_invariant_under_level_rank(n, k):
    assert C.primitive_channels(n, k) == C.primitive_channels(k, n) == 2 * n * k


@pytest.mark.parametrize("n,k", PAIRS)
def test_current_width_is_generally_not_invariant(n, k):
    assert C.current_width(n) == n * n - 1
    if n != k:
        assert C.current_width(n) != C.current_width(k)


@pytest.mark.parametrize("n,k", PAIRS)
def test_current_compute_ratio_is_n_over_k(n, k):
    forward = C.current_compute(n, k)["multiplications"]
    reverse = C.current_compute(k, n)["multiplications"]
    assert forward == n * n * k
    assert forward / reverse == pytest.approx(n / k)


@pytest.mark.parametrize("n,k", [(2, 3), (3, 2), (3, 4), (2, 5)])
def test_direct_contraction_matches_the_analytic_counts(n, k):
    rng = np.random.default_rng(11)
    control = C.direct_tensor_contraction_cost(n, k, rng)
    analytic = C.current_compute(n, k)
    assert control["matches_einsum"]
    assert control["multiplications"] == analytic["multiplications"]
    assert control["additions"] == analytic["additions"]


def test_projection_is_kept_out_of_the_architectural_count():
    cost = C.current_compute(3, 7)
    assert cost["projection_is_implementation_dependent"] is True
    assert cost["multiplications"] == 3 * 3 * 7


@pytest.mark.parametrize("n,k", [(2, 3), (3, 2), (3, 7), (7, 3)])
def test_current_gram_factorises_as_kronecker(n, k):
    points = np.exp(2j * np.pi * np.arange(6) / 6)
    cert = C.kronecker_certificate(points, 0.3, n, k)
    assert cert["factorises"] and cert["kappa_is_scalar"]
    assert cert["kappa_scale"] == pytest.approx(0.5)


@pytest.mark.parametrize("n,k", [(2, 3), (3, 4), (3, 7)])
def test_spectrum_rank_trace_and_norm_follow_the_product_laws(n, k):
    points = np.exp(2j * np.pi * np.arange(8) / 8)
    profile = C.spectrum_profile(points, 0.3, n, k, [1.0])
    assert profile["spectrum_matches_kronecker"]
    assert profile["rank"] == profile["rank_product_law"]
    assert profile["trace"] == pytest.approx(profile["trace_product_law"])
    assert profile["operator_norm"] == pytest.approx(profile["operator_norm_product_law"])


@pytest.mark.parametrize("n,k", [(2, 3), (3, 4)])
def test_effective_dimension_matches_the_analytic_formula(n, k):
    points = np.exp(2j * np.pi * np.arange(8) / 8)
    lambdas = [1e-3, 1e-1, 1.0, 10.0]
    profile = C.spectrum_profile(points, 0.3, n, k, lambdas)
    for lam in lambdas:
        assert profile["effective_dimension"][str(lam)] == pytest.approx(
            profile["effective_dimension_analytic"][str(lam)])


def test_rank_is_width_times_sample_points():
    points = np.exp(2j * np.pi * np.arange(6) / 6)
    assert C.spectrum_profile(points, 0.3, 3, 7, [1.0])["rank"] == C.current_width(3) * 6


def test_wrong_copy_multiplicity_breaks_level_scaling():
    points = np.exp(2j * np.pi * np.arange(8) / 8)
    base = C.spectrum_profile(points, 0.3, 3, 4, [1.0])
    doubled = C.spectrum_profile(points, 0.3, 3, 8, [1.0])
    assert doubled["trace"] == pytest.approx(2 * base["trace"])
    assert doubled["trace"] != pytest.approx(base["trace"])


def test_shuffled_generator_basis_preserves_the_spectrum():
    points = np.exp(2j * np.pi * np.arange(6) / 6)
    generators = C.su_generators(3)
    order = np.random.default_rng(3).permutation(len(generators))
    shuffled = np.array([[np.trace(generators[order[a]] @ generators[order[b]])
                          for b in range(len(order))] for a in range(len(order))])
    gram = 4 * np.kron(shuffled, C.regulated_two_point(points, 0.3))
    base = C.current_gram(points, 0.3, 3, 4)
    a = np.sort(np.linalg.eigvalsh((gram + gram.conj().T) / 2).real)
    b = np.sort(np.linalg.eigvalsh((base + base.conj().T) / 2).real)
    assert np.max(np.abs(a - b)) < 1e-8 * max(1.0, float(np.max(np.abs(b))))


def test_normalized_currents_remove_amplitude_but_not_multiplicity():
    """J/sqrt(K) equalises the scale; the (N^2-1) degeneracy still differs."""
    points = np.exp(2j * np.pi * np.arange(8) / 8)
    left = C.spectrum_profile(points, 0.3, 3, 1, [1.0])
    right = C.spectrum_profile(points, 0.3, 4, 1, [1.0])
    assert left["operator_norm"] == pytest.approx(right["operator_norm"])
    assert left["rank"] != right["rank"]
    assert left["rank"] == 8 * 8 and right["rank"] == 15 * 8


def test_campaign_records_that_u37_is_not_certified_here():
    path = CAMPAIGN / "summary.json"
    if not path.exists():
        pytest.skip("campaign not yet run")
    summary = json.loads(path.read_text())
    assert summary["u37_u73_is_certified_here"] is False
    assert "NOT CERTIFIED" in summary["u37_status"]
    assert summary["no_duality_claimed"] is True


def test_campaign_controls_all_pass():
    path = CAMPAIGN / "summary.json"
    if not path.exists():
        pytest.skip("campaign not yet run")
    controls = json.loads(path.read_text())["controls"]
    assert controls["direct_contraction_matches_cost_counts"]
    assert controls["gram_spectrum_matches_kronecker_formula"]
    assert controls["wrong_copy_multiplicity_breaks_level_scaling"]
    assert controls["shuffled_generator_basis_preserves_spectrum"]
    norm = controls["normalized_currents_remove_amplitude_not_multiplicity"]
    assert norm["amplitude_equalised"] and norm["multiplicity_still_differs"]


def test_semantic_counts_are_backend_labelled_and_swap_invariant():
    path = CAMPAIGN / "semantic_interface.json"
    if not path.exists():
        pytest.skip("campaign not yet run")
    payload = json.loads(path.read_text())
    assert "never as neural" in payload["backend_origin_note"]
    for row in payload["rows"]:
        assert row["u_primary_invariant_under_swap"] is True
        assert row["u_primary_count"] == math.comb(row["N"] + row["K"], row["N"])
        assert row["nonzero_fusion_count"] is None


def test_no_expressivity_language_in_the_profiles():
    path = CAMPAIGN / "pairwise_capacity_profiles.json"
    if not path.exists():
        pytest.skip("campaign not yet run")
    text = path.read_text().lower()
    for word in ("vc dimension", "expressivity", "universal approximation"):
        assert word not in text
