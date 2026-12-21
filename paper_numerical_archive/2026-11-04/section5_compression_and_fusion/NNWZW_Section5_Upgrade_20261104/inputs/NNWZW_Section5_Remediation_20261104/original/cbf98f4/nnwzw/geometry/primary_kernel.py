"""ML1A/ML1B: the architecture-induced primary kernel and its semantic quotient.

Derivation of the bosonic charge convention (NOT assumed)
---------------------------------------------------------
``Wakimoto_claude.py`` fixes the free-field sector by three implemented facts:

1. ``T_b = -1/2 sum_j (dphi_j)^2`` -- canonically normalised bosons, so
   ``<dphi_i(z) phi_j(0)> = -delta_ij / z``.
2. The Cartan current is
   ``H^a = i sqrt(k+h_vee) sum_j (alpha^vee_a)_j dphi_j + ghost terms``.
3. The background-charge sector is ``T_d = i a_rho (rho_hat . d2phi)`` with
   ``a_rho = |rho| / sqrt(k + h_vee)`` (stated in the module docstring and
   implemented as ``a_rho2 = (rho,rho)/(k + h_vee)``), so the background charge
   VECTOR is ``Q = rho / sqrt(k + h_vee)``.

Contract ``H^a`` with a vertex operator ``e^{i a . phi}``:

    H^a(z) e^{i a.phi}(0) ~ sqrt(k+h_vee) (alpha^vee_a . a) / z ,

and a primary of highest weight ``lambda`` must have ``H^a`` eigenvalue
``(lambda, alpha^vee_a)``.  Therefore

    **q_lambda = lambda / sqrt(k + h_vee)**

-- the charge is ``lambda``, NOT ``lambda + rho``.  The ``rho`` shift lives in
the background charge ``Q``, not in the vertex charge.

Independent check (implemented as a test): in this convention the Coulomb-gas
weight of ``e^{i q . phi}`` is ``h = 1/2 |q|^2 + Q . q``, which gives

    h_lambda = [(lambda,lambda) + 2(lambda,rho)] / (2(k+h_vee))
             = (lambda, lambda + 2 rho) / (2(k+h_vee)) ,

exactly the Sugawara conformal weight.  The convention is therefore fixed by
the implementation and verified against an independent identity.

The induced kernel
------------------
The Gaussian primitive prior makes the charge vectors themselves the primitive
coordinates, so the exact parameter-free induced Gram is

    K_primary(lambda, mu) = <q_lambda, q_mu> = (lambda, mu) / (k + h_vee).

No bandwidth and no tuned kernel is introduced.  The exponentiated
vertex-operator covariance ``exp(q_l . q_m G(z,w))`` is deliberately NOT used:
it requires a regulated propagator value ``G``, which would be exactly the
bandwidth parameter this campaign forbids.
"""
from __future__ import annotations

import numpy as np

from . import architecture as ARCH
from ..levelrank import backend as BK

TOL = 1e-10


def algebra_data(n: int) -> dict:
    """Root/weight data for A_{n-1} in the repository's own normalisation."""
    alg = ARCH._simple_lie_algebra(n - 1)
    av = np.array(alg.simple_covee, dtype=float)      # rows: simple coroots
    # fundamental weights W satisfy  W av^T = I
    weights = np.linalg.inv(av.T) if av.size else np.zeros((0, 0))
    rho = np.array(alg.rho, dtype=float)
    return dict(rank=alg.rank, h_vee=float(alg.h_vee), rho=rho,
                simple=np.array(alg.simple, dtype=float), simple_covee=av,
                fundamental_weights=weights,
                rho_is_sum_of_fundamental_weights=bool(
                    np.allclose(weights.sum(axis=0), rho, atol=1e-9)))


def weight_vector(n: int, dynkin) -> np.ndarray:
    """Ambient weight vector of a primary given its Dynkin labels."""
    w = algebra_data(n)["fundamental_weights"]
    d = np.asarray(dynkin, dtype=float)
    if w.size == 0:
        return np.zeros(0)
    return d @ w


def primary_charge(n: int, k: int, dynkin) -> np.ndarray:
    """``q_lambda = lambda / sqrt(k + h_vee)``, derived above."""
    ad = algebra_data(n)
    return weight_vector(n, dynkin) / np.sqrt(k + ad["h_vee"])


def background_charge(n: int, k: int) -> np.ndarray:
    """``Q = rho / sqrt(k + h_vee)`` -- the implemented ``a_rho`` direction."""
    ad = algebra_data(n)
    return ad["rho"] / np.sqrt(k + ad["h_vee"])


def conformal_weight_from_charge(q: np.ndarray, bg: np.ndarray) -> float:
    """Coulomb-gas weight ``h = 1/2 |q|^2 + Q.q`` in this convention."""
    return float(0.5 * np.dot(q, q) + np.dot(bg, q))


def sugawara_weight(n: int, k: int, dynkin) -> float:
    """``h = (lambda, lambda + 2 rho) / (2(k + h_vee))`` -- independent formula."""
    ad = algebra_data(n)
    lam = weight_vector(n, dynkin)
    return float((np.dot(lam, lam) + 2.0 * np.dot(lam, ad["rho"]))
                 / (2.0 * (k + ad["h_vee"])))


def theory_primaries(n: int, k: int) -> list:
    return [tuple(p) for p in BK.load_backend()._load_theory(n, k).parts]


def primary_kernel(n: int, k: int) -> dict:
    """``K_primary(lambda,mu) = (lambda,mu)/(k+h_vee)`` over all integrable primaries."""
    parts = theory_primaries(n, k)
    charges = np.array([primary_charge(n, k, p) for p in parts])
    kmat = charges @ charges.T
    ev = np.linalg.eigvalsh((kmat + kmat.T) / 2)
    return dict(
        theory=ARCH.theory_label(n, k), N=n, K=k,
        parts=parts, charges=charges, K_primary=kmat,
        n_primaries=len(parts),
        rank=int(np.linalg.matrix_rank(kmat, tol=1e-10 * max(1.0, abs(ev).max()))),
        max_possible_rank=n - 1,
        spectrum=[float(x) for x in np.sort(ev)[::-1]],
        min_eigenvalue=float(ev.min()),
        is_psd=bool(ev.min() > -1e-10 * max(1.0, abs(ev).max())),
        trace=float(np.trace(kmat)))


# --------------------------------------------------------------------------
# ML1B -- exact orbit quotient
# --------------------------------------------------------------------------
def orbit_kernel(n: int, k: int) -> dict:
    """``K_Q(a,b) = 1/(|a||b|) sum_{lambda in a, mu in b} K_primary(lambda,mu)``.

    The fusion tensor is not used anywhere in this construction.

    Because ``K_primary`` is bilinear in the charges, the exact orbit average is
    the Gram of the ORBIT-MEAN charges; this identity is asserted by a test and
    is the reason the quotient can degenerate (see ``orbit_mean_charges``).
    """
    theory = BK.load_backend()._load_theory(n, k)
    orbits = [list(o) for o in theory.orbits]
    kp = primary_kernel(n, k)
    kmat, q = kp["K_primary"], kp["charges"]
    nq = len(orbits)
    kq = np.zeros((nq, nq))
    for i, oi in enumerate(orbits):
        for j, oj in enumerate(orbits):
            kq[i, j] = kmat[np.ix_(oi, oj)].sum() / (len(oi) * len(oj))
    means = np.array([q[o].mean(axis=0) for o in orbits])
    ev = np.linalg.eigvalsh((kq + kq.T) / 2)
    spread = float(np.max(np.abs(means - means[0]))) if len(means) else 0.0
    return dict(
        theory=kp["theory"], N=n, K=k, Q=nq,
        orbits=orbits, orbit_sizes=[len(o) for o in orbits],
        K_Q=kq, orbit_mean_charges=means,
        equals_gram_of_orbit_means=bool(np.allclose(kq, means @ means.T, atol=1e-12)),
        orbit_mean_spread=spread,
        all_orbit_means_coincide=bool(spread < TOL),
        rank=int(np.linalg.matrix_rank(kq, tol=1e-10 * max(1.0, abs(ev).max()))),
        spectrum=[float(x) for x in np.sort(ev)[::-1]],
        min_eigenvalue=float(ev.min()),
        is_psd=bool(ev.min() > -1e-10 * max(1.0, abs(ev).max())),
        trace=float(np.trace(kq)),
        is_constant=bool(np.allclose(kq, kq[0, 0], atol=TOL)),
        fusion_tensor_used=False)


def pull_back_through_theta(kq: np.ndarray, theta) -> np.ndarray:
    """Represent a target-side orbit kernel in the source's canonical labels."""
    p = np.asarray(theta, dtype=int)
    return kq[np.ix_(p, p)]
