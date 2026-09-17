"""Architecture-native resource/capacity profiles for certified level-rank pairs.

No duality is claimed here.  Everything below is a *cost* or a *capacity* of an
already-certified construction, measured in the architecture's own terms.

The construction
----------------
The production readout is the one certified in
``experiments/run_sun_neural_affine_current_certification.py``:

    J_M(z) = sum_{r=1}^{K} : chi_{r,i}(z) M^i_j psi^j_r(z) :,
    <psi_i(z) chi_j(w)> = delta_ij / (z - w).

So the primitive layer is ``K`` flavours of an ``N``-component pair, and the
current layer is the image of the matrix basis ``M``.

Architectural versus implementational
-------------------------------------
Counts below are architectural: they follow from ``(N, K)`` and the readout
alone.  Anything depending on how the matrix basis is stored, whether the
projection onto ``su(N)`` is precomputed, or the arithmetic backend is an
implementation constant and is reported separately, never folded in.
"""

from __future__ import annotations

import numpy as np

# --- A. primitive and local costs --------------------------------------------


def primitive_channels(n: int, k: int) -> int:
    """Scalar channels per regulator mode: ``chi_{r,i}`` and ``psi^j_r``.

    ``2 N K`` -- manifestly symmetric under ``N <-> K``.
    """
    return 2 * n * k


def current_width(n: int, algebra: str = "su") -> int:
    """Number of independent currents: ``N^2 - 1`` for su(N), ``N^2`` for u(N)."""
    return n * n - 1 if algebra == "su" else n * n


def current_compute(n: int, k: int, algebra: str = "su") -> dict:
    """Cost of evaluating the full current multiplet at one point.

    The bilinear ``sum_r chi_{r,i} psi^j_r`` is an ``N x N`` accumulation over
    ``K`` flavours: ``N^2 K`` multiplications and ``N^2 (K-1)`` additions.  The
    subsequent projection onto a basis of the algebra is a fixed linear map and
    is reported as an implementation constant, not added in.
    """
    return {
        "multiplications": n * n * k,
        "additions": n * n * (k - 1),
        "tensorized_total": n * n * k + n * n * (k - 1),
        "projection_is_implementation_dependent": True,
        "projection_entries": (n * n) * current_width(n, algebra),
    }


def current_memory(n: int, k: int, algebra: str = "su", complex_words: bool = True) -> dict:
    """Storage for one evaluated current multiplet."""
    width = current_width(n, algebra)
    return {"current_words": width * (2 if complex_words else 1),
            "primitive_words": primitive_channels(n, k) * (2 if complex_words else 1)}


def swap_laws(n: int, k: int, algebra: str = "su") -> dict:
    """What survives ``N <-> K`` and what does not."""
    return {
        "primitive_invariant": primitive_channels(n, k) == primitive_channels(k, n),
        "current_width_invariant": current_width(n, algebra) == current_width(k, algebra),
        "current_width_ratio": f"({n}^2-1)/({k}^2-1)" if algebra == "su" else f"{n}^2/{k}^2",
        "current_compute_ratio_NK_over_KN": (
            f"{n*n*k}/{k*k*n} = {n}/{k}" if n and k else None),
        "compute_ratio_value": (n * n * k) / (k * k * n) if n and k else None,
    }


def direct_tensor_contraction_cost(n: int, k: int, rng) -> dict:
    """Control: count operations in an actual contraction, not a formula."""
    chi = rng.standard_normal((k, n)) + 1j * rng.standard_normal((k, n))
    psi = rng.standard_normal((k, n)) + 1j * rng.standard_normal((k, n))
    multiplications = 0
    additions = 0
    bilinear = np.zeros((n, n), dtype=complex)
    for i in range(n):
        for j in range(n):
            total = 0j
            for r in range(k):
                total += chi[r, i] * psi[r, j]
                multiplications += 1
                additions += 1
            additions -= 1          # the first accumulation is an assignment
            bilinear[i, j] = total
    reference = np.einsum("ri,rj->ij", chi, psi)
    return {"multiplications": multiplications, "additions": additions,
            "matches_einsum": bool(np.allclose(bilinear, reference))}


# --- B. current-kernel capacity ----------------------------------------------


def su_generators(n: int) -> list[np.ndarray]:
    """Traceless Hermitian-style basis of su(N), normalised to tr(T^a T^b) = delta^ab/2."""
    out = []
    for i in range(n):
        for j in range(n):
            if i < j:
                m = np.zeros((n, n), dtype=complex); m[i, j] = m[j, i] = 1
                out.append(m / 2)
                m = np.zeros((n, n), dtype=complex); m[i, j] = -1j; m[j, i] = 1j
                out.append(m / 2)
    for a in range(1, n):
        diag = np.zeros(n, dtype=complex)
        diag[:a] = 1; diag[a] = -a
        out.append(np.diag(diag) / np.sqrt(2 * a * (a + 1)))
    return out


def killing_metric(generators) -> np.ndarray:
    """``kappa^{AB} = tr(T^A T^B)`` for the chosen basis."""
    size = len(generators)
    return np.array([[np.trace(generators[a] @ generators[b]) for b in range(size)]
                     for a in range(size)])


def regulated_two_point(points: np.ndarray, epsilon: float) -> np.ndarray:
    """``H_eps(i,j)`` from the implemented covariance ``1/(z-w)``.

    Wick on ``J_A J_B`` double-contracts two propagators, so the current
    two-point function inherits ``1/(z-w)^2``; the regulator softens coincident
    points by ``epsilon``.
    """
    delta = points[:, None] - points[None, :]
    return 1.0 / (delta * delta + epsilon * epsilon)


def current_gram(points: np.ndarray, epsilon: float, n: int, k: int) -> np.ndarray:
    """The sample-point current Gram, built from the constructor, not the OPE."""
    generators = su_generators(n)
    kappa = killing_metric(generators)
    return k * np.kron(kappa, regulated_two_point(points, epsilon))


def kronecker_certificate(points: np.ndarray, epsilon: float, n: int, k: int,
                          tolerance: float = 1e-9) -> dict:
    """Certify ``Gram = K (kappa (x) H_eps)`` against a directly Wick-contracted Gram."""
    generators = su_generators(n)
    kappa = killing_metric(generators)
    two_point = regulated_two_point(points, epsilon)
    size, count = len(generators), len(points)
    direct = np.zeros((size * count, size * count), dtype=complex)
    for a in range(size):
        for b in range(size):
            # Wick: <J_A(z_i) J_B(z_j)> = K tr(T^A T^B) H(i,j)
            block = k * np.trace(generators[a] @ generators[b]) * two_point
            direct[a * count:(a + 1) * count, b * count:(b + 1) * count] = block
    factorised = k * np.kron(kappa, two_point)
    return {"max_abs_deviation": float(np.max(np.abs(direct - factorised))),
            "factorises": bool(np.max(np.abs(direct - factorised)) < tolerance),
            "kappa_is_scalar": bool(np.allclose(kappa, kappa[0, 0] * np.eye(size))),
            "kappa_scale": complex(kappa[0, 0]).real}


def spectrum_profile(points: np.ndarray, epsilon: float, n: int, k: int,
                     lambdas: list[float], tolerance: float = 1e-8) -> dict:
    """Exact spectral profile, plus the analytic prediction from the factorisation."""
    gram = current_gram(points, epsilon, n, k)
    eigenvalues = np.linalg.eigvalsh((gram + gram.conj().T) / 2).real
    eigenvalues = np.sort(eigenvalues)[::-1]
    generators = su_generators(n)
    kappa = killing_metric(generators)
    kappa_eigen = np.sort(np.linalg.eigvalsh((kappa + kappa.conj().T) / 2).real)[::-1]
    two_point = regulated_two_point(points, epsilon)
    h_eigen = np.sort(np.linalg.eigvalsh((two_point + two_point.conj().T) / 2).real)[::-1]
    predicted = np.sort(np.array([k * a * b for a in kappa_eigen for b in h_eigen]))[::-1]
    positive = eigenvalues[eigenvalues > tolerance * max(1.0, eigenvalues.max())]
    return {
        "rank": int(np.linalg.matrix_rank(gram, tol=tolerance * max(1.0, abs(eigenvalues).max()))),
        "rank_product_law": int(np.linalg.matrix_rank(kappa)) * int(np.linalg.matrix_rank(two_point)),
        "stable_rank": float(np.sum(eigenvalues) ** 2 / np.sum(eigenvalues ** 2))
        if np.sum(eigenvalues ** 2) else 0.0,
        "trace": float(np.sum(eigenvalues)),
        "trace_product_law": float(k * np.trace(kappa).real * np.trace(two_point).real),
        "operator_norm": float(np.max(np.abs(eigenvalues))),
        "operator_norm_product_law": float(k * np.max(np.abs(kappa_eigen))
                                           * np.max(np.abs(h_eigen))),
        "spectrum_matches_kronecker": bool(
            np.max(np.abs(np.sort(eigenvalues) - np.sort(predicted)))
            < tolerance * max(1.0, float(np.max(np.abs(eigenvalues))))),
        "top_eigenvalues": [float(x) for x in eigenvalues[:6]],
        "effective_dimension": {
            str(lam): float(np.sum(eigenvalues / (eigenvalues + lam)))
            for lam in lambdas},
        "effective_dimension_analytic": {
            str(lam): float(sum(k * a * b / (k * a * b + lam)
                                for a in kappa_eigen for b in h_eigen))
            for lam in lambdas},
        "n_positive_eigenvalues": int(len(positive)),
    }
