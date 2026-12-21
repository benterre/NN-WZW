"""AG2: convention-explicit Wakimoto / screening geometry.

What the repository actually implements
---------------------------------------
``Wakimoto_claude.py`` implements the free-field (Wakimoto) realisation of the
Cartan currents,

    H^a(z) = i sqrt(k + h_vee) (alpha_a^vee . dphi(z))
             + sum_{beta>0} (beta, alpha_a^vee) gamma^beta(z) beta_beta(z)

and the background-charge scale ``a_rho^2 = (rho,rho)/(k + h_vee)``.  The boson
carrying the screening momentum is therefore normalised with ``1/sqrt(k+h_vee)``
-- that factor is implemented, not assumed here.

It does **not** implement a screening operator: the string "screen" does not
occur in either Wakimoto module.  So the simple-screening Gram is *derived* from
the implemented boson normalisation,

    G^screen_ab = (alpha_a, alpha_b) / (k + h_vee)

and for ``A_{N-1}`` -- where the implementation normalises every root to length
squared 2, so the simple-root Gram IS the Cartan matrix -- this is exactly

    G^screen = A_{N-1} / (N + K)        since h_vee = N.

Both the proportionality and the constant are verified numerically against the
implemented root data rather than asserted.  The *screening-current incidence*
on beta-gamma fields is reported NOT_AVAILABLE, because no screening current
exists in the implementation and constructing one would introduce new theory
assumptions.  The distinct, genuinely implemented Cartan-current-to-root
incidence ``(beta, alpha_a^vee)`` is reported separately under its own name.
"""
from __future__ import annotations

import math

import numpy as np

from . import architecture as ARCH
from . import distances as D

INCIDENCE_STATUS = "NOT_AVAILABLE"
INCIDENCE_REASON = (
    "no screening current is implemented in Wakimoto_claude.py or Wakimoto.py "
    "(the string 'screen' does not occur in either), so the support of simple "
    "screening currents on beta-gamma fields cannot be read off without "
    "introducing new theory assumptions")


def screening_report(n: int, k: int) -> dict:
    rd = ARCH.root_data(n)
    rank = rd["rank"]
    gram_roots = rd["simple_gram"]
    h_vee = rd["h_vee"]
    denom = k + h_vee
    gram = gram_roots / denom
    ev = D.spectrum(gram)
    tr = float(np.real(np.trace(gram)))
    gram_tn = gram / tr if tr else gram
    ev_tn = D.spectrum(gram_tn)
    cartan_pred = np.sort([2 - 2 * math.cos(math.pi * j / (rank + 1))
                           for j in range(1, rank + 1)])
    # Cartan-current-to-root incidence: implemented, and NOT the screening one
    alg = ARCH._simple_lie_algebra(n - 1)
    bcoef = alg.positive @ alg.simple_covee.T          # (P, rank)
    sv = np.linalg.svd(bcoef, compute_uv=False)
    return dict(
        theory=ARCH.theory_label(n, k), N=n, K=k,
        screening_rank=rank, screening_count=rank,
        boson_rank=n - 1, positive_root_count=n * (n - 1) // 2,
        dual_coxeter=h_vee, denominator=float(denom),
        convention=("G^screen_ab = (alpha_a, alpha_b)/(k + h_vee); the "
                    "1/sqrt(k+h_vee) boson normalisation is implemented in "
                    "Wakimoto_claude.py"),
        gram=gram.tolist(),
        gram_is_cartan_over_N_plus_K=bool(np.allclose(
            gram, rd["cartan"] / (n + k), atol=1e-12)),
        proportionality_constant=float(1.0 / (n + k)),
        simple_gram_is_cartan=bool(np.allclose(gram_roots, rd["cartan"], atol=1e-12)),
        h_vee_equals_N=bool(abs(h_vee - n) < 1e-9),
        spectrum=[float(x) for x in ev],
        trace=tr, frobenius=float(np.linalg.norm(gram, "fro")),
        spectral_entropy=D.spectral_entropy(ev),
        effective_rank=D.effective_rank(ev),
        trace_normalized_spectrum=[float(x) for x in ev_tn],
        trace_normalized_entropy=D.spectral_entropy(ev_tn),
        cartan_spectrum=[float(x) for x in np.sort(D.spectrum(rd["cartan"]))],
        cartan_spectrum_analytic=[float(x) for x in cartan_pred],
        cartan_spectrum_matches_analytic=bool(np.allclose(
            np.sort(D.spectrum(rd["cartan"])), cartan_pred, atol=1e-10)),
        screening_incidence_status=INCIDENCE_STATUS,
        screening_incidence_reason=INCIDENCE_REASON,
        cartan_current_root_incidence=dict(
            note=("implemented as (beta, alpha_a^vee) in the certified Cartan "
                  "current; this is NOT the screening incidence"),
            shape=[int(bcoef.shape[0]), int(bcoef.shape[1])],
            singular_values=[float(x) for x in sv]),
    )


def screening_pair(a: dict, b: dict) -> dict:
    ea, eb = np.array(a["spectrum"]), np.array(b["spectrum"])
    ta, tb = np.array(a["trace_normalized_spectrum"]), np.array(
        b["trace_normalized_spectrum"])
    same = a["screening_rank"] == b["screening_rank"]
    out = dict(
        rank_difference=a["screening_rank"] - b["screening_rank"],
        trace_difference=a["trace"] - b["trace"],
        extensive_spectral_W1=D.wasserstein1_raw(ea, eb),
        intensive_spectral_W1=D.wasserstein1_normalized(ea, eb),
        trace_normalized_spectral_W1=D.wasserstein1_raw(ta, tb),
        equal_rank=bool(same))
    if same:
        out["bures"] = D.bures_wasserstein(np.array(a["gram"]), np.array(b["gram"]))
        out["bures_is_canonical"] = True
    else:
        pad = D.bures_zero_padded(np.array(a["gram"]), np.array(b["gram"]))
        out["bures_zero_padded"] = pad["value"]
        out["bures_is_canonical"] = False
        out["padding_caveat"] = pad["caveat"]
    return out
