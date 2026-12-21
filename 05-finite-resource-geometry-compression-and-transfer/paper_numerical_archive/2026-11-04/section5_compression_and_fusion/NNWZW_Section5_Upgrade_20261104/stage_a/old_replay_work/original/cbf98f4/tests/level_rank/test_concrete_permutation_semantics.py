"""MANDATORY REGRESSION: concrete permutations versus alignment classes.

Aut-equivalent permutations have identical exact tensor action up to semantic
automorphism, but an imperfect learned teacher need not be Aut(M)-invariant.

Quotienting by ``S_Q / Aut(M)`` is therefore correct for every exact
tensor-level quantity and WRONG for learned transport.  A first version of the
final confirmation campaign keyed its student cache by alignment class and
silently conflated distinct learned transports on the one pair with nontrivial
Aut(M); these tests are the guard against that regression returning.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from nnwzw.levelrank import alignment as al
from nnwzw.levelrank import backend as bk
from nnwzw.levelrank import features as ft
from nnwzw.levelrank import models as md

def _backend_available() -> bool:
    try:
        bk.experiments_root()
    except bk.BackendNotFound:
        return False
    return True


pytestmark = pytest.mark.skipif(not _backend_available(),
                                reason="nnwzw_experiments backend not available")


AUT_PAIR = ("SU(3)_4 <-> SU(4)_3", (3, 4), (4, 3))   # the only pair with |Aut| = 2


@pytest.fixture(scope="module")
def pair():
    return bk.load_pair(*AUT_PAIR)


@pytest.fixture(scope="module")
def info(pair):
    return al.analyse(pair["M_left"], pair["M_right"])


# --- the premise: Aut(M) is nontrivial exactly here ----------------------------

def test_the_pair_under_test_really_has_nontrivial_automorphisms(info):
    assert len(info["aut_right"]) == 2, "this regression is vacuous with trivial Aut"


# --- exact quantities ARE class functions --------------------------------------

def test_exact_distortion_is_constant_on_an_alignment_class(pair, info):
    """Quotienting is legitimate for exact tensor quantities."""
    sigma = [s for s in info["aut_right"] if s != al.identity(pair["Q"])][0]
    for key in info["keys"]:
        conjugate = al.compose(sigma, key)
        a = al.distortion(pair["M_left"], pair["M_right"], key)
        b = al.distortion(pair["M_left"], pair["M_right"], conjugate)
        assert (a["d0"], a["d1"], a["d2sq"]) == (b["d0"], b["d1"], b["d2sq"])
        assert np.array_equal(a["mask"], b["mask"])


def test_aut_conjugates_are_genuinely_different_permutations(pair, info):
    sigma = [s for s in info["aut_right"] if s != al.identity(pair["Q"])][0]
    distinct = [k for k in info["keys"] if al.compose(sigma, k) != k]
    assert distinct, "Aut acts trivially on every class key -- premise broken"


# --- learned transport is NOT a class function ---------------------------------

def _ridge_teacher(pair):
    feats = ft.local_features(pair["right_theory"], *pair["right_nk"])
    units, x, y = ft.triple_polynomial_rows(
        pair["right_theory"].orbits, feats, pair["M_right_exact"], pair["Q"])
    weights = md.ridge_fit(x, y)
    return ft.unit_means(md.ridge_predict(weights, x), units, pair["triples"])


def test_exact_transport_is_identical_across_aut_conjugates(pair, info):
    """The premise of the quotient: exact labels do not see the difference."""
    q, triples = pair["Q"], pair["triples"]
    sigma = [s for s in info["aut_right"] if s != al.identity(q)][0]
    exact = {t: float(pair["M_right"][t]) for t in triples}
    perm = info["wrong"][len(info["wrong"]) // 2]
    conjugate = al.compose(sigma, perm)
    assert perm != conjugate
    assert ({t: exact[al.act(t, perm)] for t in triples}
            == {t: exact[al.act(t, conjugate)] for t in triples})


def test_an_imperfect_teacher_breaks_the_class_equivalence(pair, info):
    """The core regression, with an explicitly non-Aut-invariant teacher.

    Any teacher that distinguishes the two orbits Aut(M_R) exchanges transports
    Aut-conjugate permutations to different pseudo-labels, even though their
    exact tensor action is identical.  This is deterministic and instant; the
    MLP test below is the same statement with a real learned teacher.
    """
    q, triples = pair["Q"], pair["triples"]
    sigma = [s for s in info["aut_right"] if s != al.identity(q)][0]
    moved = [i for i in range(q) if sigma[i] != i]
    assert moved, "Aut generator fixes every orbit -- premise broken"

    # a teacher that reads the exact tensor but is biased on one exchanged orbit
    teacher = {t: float(pair["M_right"][t]) + (0.5 if t[0] == moved[0] else 0.0)
               for t in triples}
    perm = info["wrong"][len(info["wrong"]) // 2]
    conjugate = al.compose(sigma, perm)

    pl_a = md.transport_pseudo_labels(teacher, perm, triples)
    pl_b = md.transport_pseudo_labels(teacher, conjugate, triples)
    assert max(abs(pl_a[t] - pl_b[t]) for t in triples) > 1e-9, (
        "a deliberately Aut-asymmetric teacher still transported identically; "
        "the transport was silently canonicalised")


def test_ridge_teacher_happens_to_be_aut_invariant_here(pair, info):
    """Provenance, and the reason the bug hid for a whole campaign.

    On this pair the ridge teacher is Aut(M_R)-invariant to machine precision,
    so the ridge-based gauge-transfer campaign could key its cache by alignment
    class without ever producing a wrong number.  That is a property of this
    teacher on this pair -- NOT a licence to key learned caches by class.
    """
    q, triples = pair["Q"], pair["triples"]
    sigma = [s for s in info["aut_right"] if s != al.identity(q)][0]
    teacher = _ridge_teacher(pair)
    deviation = max(abs(teacher[t] - teacher[al.act(t, sigma)]) for t in triples)
    assert deviation < 1e-12


@pytest.mark.slow
def test_frozen_mlp_teacher_is_not_aut_invariant(pair, info):
    """The real evidence: the frozen MLP teacher is NOT Aut(M)-invariant.

    This is what made the class-keyed cache produce two different students for
    one alignment class in the first confirmation run.  ~8 s.
    """
    q, triples = pair["Q"], pair["triples"]
    sigma = [s for s in info["aut_right"] if s != al.identity(q)][0]
    feats = ft.local_features(pair["right_theory"], *pair["right_nk"])
    units, z, y = ft.slot_rows(pair["right_theory"].orbits, feats,
                               pair["M_right_exact"], q)
    everything = np.ones(len(y), bool)
    model, _sel = md.fit_mlp(z, y, "right", {"right": feats.shape[1]}, 7000,
                             everything, everything)
    teacher, _var, _sym = md.mlp_unit_predictions(model, z, "right", units, triples)
    deviation = max(abs(teacher[t] - teacher[al.act(t, sigma)]) for t in triples)
    assert deviation > 1e-4, (
        "the frozen MLP teacher came out Aut-invariant; if this ever holds, "
        "re-derive whether class keying is safe before relying on it")

    perm = info["wrong"][len(info["wrong"]) // 2]
    pl_a = md.transport_pseudo_labels(teacher, perm, triples)
    pl_b = md.transport_pseudo_labels(teacher, al.compose(sigma, perm), triples)
    assert max(abs(pl_a[t] - pl_b[t]) for t in triples) > 1e-4


def test_cache_key_is_injective_on_concrete_permutations(pair, info):
    """``student_cache_key`` must separate what ``canonical_class`` merges."""
    q = pair["Q"]
    sigma = [s for s in info["aut_right"] if s != al.identity(q)][0]
    ident = al.identity(q)
    perm = info["wrong"][0]
    conjugate = al.compose(sigma, perm)

    assert al.canonical_class(perm, info["aut_right"]) == \
        al.canonical_class(conjugate, info["aut_right"]), "premise: same class"
    assert md.student_cache_key(perm, ident, ident) != \
        md.student_cache_key(conjugate, ident, ident), \
        "cache key collapsed two distinct learned transports"


def test_cache_key_inverts_the_gauge(pair):
    """``sigma_R^-1 pi sigma_L`` pulls a gauged alignment back to canonical
    coordinates, so CERTIFIED always lands on theta itself."""
    q, theta = pair["Q"], pair["theta"]
    for seed in range(6):
        trials, _mode, _u = al.gauge_ensemble(q, 1000 + seed, n_sampled=1)
        sigma_l, sigma_r = trials[seed % len(trials)]
        theta_sigma = al.theta_gauged(theta, sigma_l, sigma_r)
        assert md.student_cache_key(theta_sigma, sigma_l, sigma_r) == theta


def test_certified_uses_theta_sigma_not_a_class_representative(pair, info):
    """CERTIFIED must transport with Theta^sigma itself.

    On this pair Theta^sigma is frequently NOT the smallest member of its class,
    so substituting the class representative is a detectable substitution.
    """
    q, theta = pair["Q"], pair["theta"]
    trials, _mode, _u = al.gauge_ensemble(q, 20260809, n_sampled=40)
    differs = 0
    for sigma_l, sigma_r in trials[:40]:
        gauged = al.analyse(al.relabel(pair["M_left"], sigma_l),
                            al.relabel(pair["M_right"], sigma_r))
        theta_sigma = al.theta_gauged(theta, sigma_l, sigma_r)
        if al.canonical_class(theta_sigma, gauged["aut_right"]) != theta_sigma:
            differs += 1
    assert differs > 0, (
        "Theta^sigma coincided with its class representative in every sampled "
        "gauge -- this test can no longer detect the substitution")


def test_blind_identity_is_the_literal_identity_permutation(pair):
    """BLIND_IDENTITY must use the identity in the relabelled coordinates, so
    its pull-back is sigma_R^-1 sigma_L -- uniform over S_Q under independent
    gauges, which is exactly what makes it a legitimate convention-blind
    baseline rather than a restatement of the backend's labelling."""
    q = pair["Q"]
    ident = al.identity(q)
    trials, mode, _u = al.gauge_ensemble(q, 7, n_sampled=50)
    pulled = {md.student_cache_key(ident, sl, sr) for sl, sr in trials}
    assert len(pulled) > 1, "blind identity collapsed to a single alignment"
    for sigma_l, sigma_r in trials[:10]:
        assert md.student_cache_key(ident, sigma_l, sigma_r) == \
            al.compose(al.invert(sigma_r), sigma_l)


# --- documentation guard -------------------------------------------------------

def test_the_warning_is_written_down_where_it_matters():
    models_text = " ".join((ROOT / "nnwzw" / "levelrank" / "models.py").read_text().split())
    align_text = " ".join((ROOT / "nnwzw" / "levelrank" / "alignment.py").read_text().split())
    assert "need not be Aut(M)-invariant" in models_text
    assert "concrete" in models_text.lower()
    assert "need not be Aut(M)-invariant" in align_text
    assert "Never key a learned transport or student cache by this value" in align_text
