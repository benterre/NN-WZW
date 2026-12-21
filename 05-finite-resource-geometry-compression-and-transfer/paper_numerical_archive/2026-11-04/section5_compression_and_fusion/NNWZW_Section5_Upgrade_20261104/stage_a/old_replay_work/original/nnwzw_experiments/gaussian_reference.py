"""Exact-covariance Gaussian reference for the Wakimoto free fields.

The previous Gaussian-reference backend delegated to the finite-feature mode
sampler, whose two-point functions are *not* the ideal singular propagators
(its boson variance was O(100) and its beta-gamma cross-propagator did not
equal 1/(z-w)). That mis-normalization, not the normal ordering, caused the
~10^3 failure of the connected three-current estimator.

This module samples the holomorphic free fields ``beta, gamma, dgamma, dphi``
at a fixed set of points with the *exact* ideal pseudo-covariance

    <beta(z) gamma(w)>  = +1 / (z - w)
    <beta(z) dgamma(w)> = +1 / (z - w)^2
    <dphi(z) dphi(w)>   = -1 / (z - w)^2
    <gamma gamma> = <beta beta> = ... = 0

so that, by Wick's theorem, sample correlators of the Wakimoto currents
reproduce the exact Wick reference up to Monte-Carlo error.

The sampler uses an Autonne-Takagi factorization ``Sigma = A A^T`` driven by a
*real* standard Gaussian, which keeps the field magnitudes minimal (a real
embedding with an inflated Hermitian covariance would otherwise destroy the
signal-to-noise ratio of the cubic composite ``:gamma^2 beta:``).

Equal-point (coincident) contractions are regularized to zero: the ideal
singular propagator ``1/(z-w)`` has no finite part at ``z = w`` (minimal /
Hadamard subtraction). Connected correlators at distinct points are independent
of this choice; it only fixes the within-current normal-ordering constant.
"""

from __future__ import annotations

import numpy as np

FIELD_ORDER = ("beta", "gamma", "dgamma", "dphi")

# Regularized equal-point contraction values (diagonal of the covariance).
EQUAL_POINT_BETA_GAMMA = 0.0 + 0.0j
EQUAL_POINT_BETA_DGAMMA = 0.0 + 0.0j
EQUAL_POINT_DPHI_DPHI = 0.0 + 0.0j


def ideal_field_covariance(z: np.ndarray) -> np.ndarray:
    """Holomorphic pseudo-covariance ``Sigma_{ab} = <F_a F_b>``.

    The field vector is ``F = (beta_1..beta_n, gamma_1..gamma_n,
    dgamma_1..dgamma_n, dphi_1..dphi_n)``. The matrix is complex symmetric.
    """

    z = np.asarray(z, dtype=complex)
    n = len(z)
    m = 4 * n
    sigma = np.zeros((m, m), dtype=complex)

    def idx(field: int, point: int) -> int:
        return field * n + point

    for i in range(n):
        for j in range(n):
            sep = z[i] - z[j]
            # <beta(z_i) gamma(z_j)> = 1/(z_i - z_j)
            bg = (1.0 / sep) if i != j else EQUAL_POINT_BETA_GAMMA
            sigma[idx(0, i), idx(1, j)] = bg
            sigma[idx(1, j), idx(0, i)] = bg
            # <beta(z_i) dgamma(z_j)> = 1/(z_i - z_j)^2
            bdg = (1.0 / sep ** 2) if i != j else EQUAL_POINT_BETA_DGAMMA
            sigma[idx(0, i), idx(2, j)] = bdg
            sigma[idx(2, j), idx(0, i)] = bdg
            # <dphi(z_i) dphi(z_j)> = -1/(z_i - z_j)^2
            pp = (-1.0 / sep ** 2) if i != j else EQUAL_POINT_DPHI_DPHI
            sigma[idx(3, i), idx(3, j)] = pp
    return sigma


def takagi_factor(sigma: np.ndarray, tol: float = 1.0e-12) -> np.ndarray:
    """Return ``A`` (complex, m x r) with ``A A^T = Sigma`` for symmetric Sigma.

    Autonne-Takagi via the real symmetric embedding
    ``G = [[Re Sigma, Im Sigma], [Im Sigma, -Re Sigma]]`` whose positive
    eigenpairs ``(mu_k, [p_k; q_k])`` give Takagi vectors ``u_k = p_k + i q_k``
    with ``Sigma = sum_k mu_k u_k u_k^T``.
    """

    sigma = np.asarray(sigma, dtype=complex)
    m = sigma.shape[0]
    g = np.block([[sigma.real, sigma.imag], [sigma.imag, -sigma.real]])
    eigvals, eigvecs = np.linalg.eigh(g)
    columns = []
    for k in range(2 * m):
        mu = eigvals[k]
        if mu > tol:
            vec = eigvecs[:, k]
            u = vec[:m] + 1j * vec[m:]
            columns.append(np.sqrt(mu) * u)
    if not columns:
        return np.zeros((m, 0), dtype=complex)
    return np.array(columns).T


def _split_fields(fields: np.ndarray, n: int) -> dict[str, np.ndarray]:
    return {
        "beta": fields[:, 0:n],
        "gamma": fields[:, n:2 * n],
        "dgamma": fields[:, 2 * n:3 * n],
        "dphi": fields[:, 3 * n:4 * n],
    }


def sample_exact_covariance_free_fields(
    z: np.ndarray,
    n_samples: int,
    seed: int,
) -> dict[str, np.ndarray]:
    """Sample ``beta, gamma, dgamma, dphi`` with the exact ideal covariance.

    Returns arrays of shape ``(n_samples, n_points)`` so the result is a
    drop-in replacement for the finite-feature ``sample_su2_free_fields``.
    """

    z = np.asarray(z, dtype=complex)
    n = len(z)
    sigma = ideal_field_covariance(z)
    factor = takagi_factor(sigma)
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((n_samples, factor.shape[1]))
    fields = x @ factor.T  # (n_samples, 4n)
    return _split_fields(fields, n)


def sample_corrected_finite_feature_free_fields(
    z: np.ndarray,
    N: int,
    n_samples: int,
    seed: int,
) -> dict[str, np.ndarray]:
    """Corrected finite-feature sampler: a random-feature GP approximation.

    The exact field has pseudo-covariance ``Sigma = A A^T`` (Takagi factor ``A``,
    shape ``m x r``). With ``N`` random features the field is

        F = (A Q) x,    Q = G / sqrt(N) in R^{r x N},  x ~ N(0, I_N),

    whose realized pseudo-covariance is ``A (Q Q^T) A^T``. Since
    ``E[Q Q^T] = I_r`` and ``Q Q^T -> I_r`` as ``N -> inf``, the realized
    covariance converges to the ideal ``Sigma`` with an ``O(1/sqrt(N))`` bias.
    This is a genuine finite-width (``N``-neuron) model that targets the ideal
    propagators, unlike the legacy Fourier-mode sampler.
    """

    z = np.asarray(z, dtype=complex)
    n = len(z)
    factor = takagi_factor(ideal_field_covariance(z))
    r = factor.shape[1]
    rng = np.random.default_rng(seed)
    Q = rng.standard_normal((r, N)) / np.sqrt(N)
    feature_map = factor @ Q  # (m, N) complex random features
    x = rng.standard_normal((n_samples, N))
    fields = x @ feature_map.T  # (n_samples, 4n)
    return _split_fields(fields, n)


def sample_finite_feature_free_fields(
    z: np.ndarray,
    N: int,
    n_samples: int,
    seed: int,
    k: int = 2,
    mode: str = "corrected",
) -> dict[str, np.ndarray]:
    """Dispatch finite-feature field sampling by covariance mode.

    ``corrected`` uses the random-feature GP that targets the ideal propagators;
    ``legacy`` uses the original Fourier-mode sampler whose holomorphic
    pseudo-covariance does not match ``1/(z-w)``.
    """

    if mode == "corrected":
        return sample_corrected_finite_feature_free_fields(z, N, n_samples, seed)
    if mode == "legacy":
        from .ensembles import EnsembleSpec, make_ensemble

        spec = EnsembleSpec(backend="finite_features", N=N, n_samples=n_samples, seed=seed)
        return make_ensemble(spec).sample_su2_free_fields(np.asarray(z, dtype=complex), k)
    raise ValueError(f"unknown feature-covariance mode: {mode}")
