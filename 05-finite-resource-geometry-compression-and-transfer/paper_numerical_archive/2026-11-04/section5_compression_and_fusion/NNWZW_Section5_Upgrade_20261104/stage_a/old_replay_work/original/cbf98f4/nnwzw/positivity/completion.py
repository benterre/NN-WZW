"""P0B: what fixes the stochastic completion beyond the holomorphic moments.

Finite quadratic model
----------------------
Latent circular complex Gaussian ``eta`` with ``E[eta eta^dagger] = I`` and
``E[eta eta^T] = 0``; quadratic readouts ``X_alpha = eta^dagger B_alpha eta``.

B1 (theorem).  Every *holomorphic* joint moment of the ``X_alpha`` is a sum of
cyclic traces ``tr(B_{s1} ... B_{sn})``.  Under a similarity
``B_alpha -> S^{-1} B_alpha S`` with ``S`` invertible,

    tr(S^{-1}B_{s1}S S^{-1}B_{s2}S ...) = tr(B_{s1} ... B_{sn}) ,

so every holomorphic moment is preserved.  The *conjugated* moments are not:
``E[X_alpha conj(X_beta)]`` involves ``tr(B_alpha B_beta^dagger)``, and
``(S^{-1} B S)^dagger = S^dagger B^dagger S^{-dagger}`` differs from
``S^{-1} B^dagger S`` unless ``S`` is unitary.  Hence the holomorphic moment
functional does not identify the stochastic law.

Hypotheses: finite-dimensional latent space; centred circular complex Gaussian
with unit covariance and vanishing pseudo-covariance; quadratic readouts; ``S``
invertible.  Nothing is claimed about infinite-dimensional fields.

B2.  Absorbing the similarity into a positive Hermitian metric ``G = S S^dagger``
on latent space, the adjoint becomes ``B^{dagger_G} = G^{-1} B^dagger G`` and the
conjugated moments depend on the completion only through ``G``.  Laws with
identical holomorphic moments are therefore parametrised by positive-definite
Hermitian ``G`` modulo the stabiliser (global scale and any unitary commuting
with every ``B_alpha``).  This is proved here only for the finite-dimensional
quadratic model.
"""
from __future__ import annotations

import numpy as np

TOL = 1e-9


def cyclic_trace(mats) -> complex:
    out = np.eye(mats[0].shape[0], dtype=complex)
    for m in mats:
        out = out @ m
    return complex(np.trace(out))


def similarity(mats, s: np.ndarray):
    si = np.linalg.inv(s)
    return [si @ m @ s for m in mats]


def holomorphic_moments(mats, order: int = 4) -> np.ndarray:
    """All cyclic traces up to ``order`` -- the holomorphic moment data."""
    import itertools
    out = []
    for n in range(2, order + 1):
        for combo in itertools.product(range(len(mats)), repeat=n):
            out.append(cyclic_trace([mats[i] for i in combo]))
    return np.array(out)


def conjugated_moments(mats) -> np.ndarray:
    """``tr(B_a B_b^dagger)`` -- the mixed star-moments."""
    return np.array([[complex(np.trace(a @ b.conj().T)) for b in mats]
                     for a in mats])


def random_similarity(dim: int, seed: int, unitary: bool = False) -> np.ndarray:
    rng = np.random.default_rng(seed)
    a = rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim))
    if unitary:
        q, r = np.linalg.qr(a)
        return q @ np.diag(np.diag(r) / np.abs(np.diag(r)))
    return a


# --------------------------------------------------------------------------
# B3 -- star / metric equations
# --------------------------------------------------------------------------
def star_metric_equations(mats, weights) -> np.ndarray:
    """Build the linear system ``B_a^dagger G = w_a G B_a`` for Hermitian ``G``.

    ``weights[a]`` is the reflection factor for observable ``a``.  For a weight-one
    chiral current on the unit circle in radial quantisation,
    ``J(z)^dagger = z_bar^{-2} J(1/z_bar)``, and on ``|z| = 1`` this is
    ``J(z)^dagger = z^2 J(z)``, so ``w = z^2``.
    """
    dim = mats[0].shape[0]
    rows = []
    for b, w in zip(mats, weights):
        # vec(B^dagger G - w G B) = [ (I (x) B^dagger) - w (B^T (x) I) ] vec(G)
        rows.append(np.kron(np.eye(dim), b.conj().T)
                    - w * np.kron(b.T, np.eye(dim)))
    return np.vstack(rows)


def solve_star_metric(mats, weights, tol: float = 1e-9) -> dict:
    """Solution space of the star equations, and whether it meets a positive metric.

    The Kronecker identity ``vec(A X B) = (B^T (x) A) vec(X)`` uses COLUMN-major
    vectorisation, so solution vectors are reshaped with ``order="F"``.
    """
    dim = mats[0].shape[0]
    a = star_metric_equations(mats, weights)
    _u, s, vh = np.linalg.svd(a)
    scale = max(1.0, float(s.max())) if len(s) else 1.0
    null_rows = [i for i in range(len(s)) if s[i] < tol * scale]
    null_rows += list(range(len(s), a.shape[1]))      # rows beyond rank
    sols, residuals = [], []
    for i in null_rows:
        v = vh[i].conj()
        g = v.reshape(dim, dim, order="F")
        res = max(float(np.max(np.abs(b.conj().T @ g - w * g @ b)))
                  for b, w in zip(mats, weights))
        sols.append(g)
        residuals.append(res)
    hermitian, positive = [], []
    for g in sols:
        gh = (g + g.conj().T) / 2
        ga = (g - g.conj().T) / 2
        nrm = max(np.linalg.norm(g), 1e-300)
        hermitian.append(bool(np.linalg.norm(ga) / nrm < 1e-9))
        ev = np.linalg.eigvalsh(gh / nrm)
        positive.append(bool(ev.min() > 1e-9))
    return dict(dim_latent=dim, n_equations=a.shape[0],
                solution_space_dimension=len(sols),
                max_residual=float(max(residuals)) if residuals else 0.0,
                smallest_singular_values=[float(x) for x in np.sort(s)[:5]],
                n_hermitian_solutions=int(sum(hermitian)),
                any_hermitian_solution=bool(any(hermitian)),
                any_positive_definite_solution=bool(any(positive)),
                n_solutions_tested=len(sols))


# --------------------------------------------------------------------------
# B4 -- nested-probe projective consistency
# --------------------------------------------------------------------------
def propagator(points: np.ndarray) -> np.ndarray:
    m = len(points)
    a = np.zeros((m, m), dtype=complex)
    for i in range(m):
        for j in range(m):
            if i != j:
                a[i, j] = 1.0 / (points[i] - points[j])
    return a


def current_moments_on_probe_set(points: np.ndarray, k: int, n_colour: int,
                                 kappa: float = 0.5) -> dict:
    """Exact holomorphic and conjugated two-current moments on a probe set.

    ``E[J^a_m J^b_n]      = K kappa delta^{ab} A_mn A_nm``   (holomorphic)
    ``E[J^a_m conj(J^b_n)] = K kappa delta^{ab} delta_mn (A A^dagger)_mm``  (conjugated)

    The conjugated variance sums over EVERY probe in the set, which is exactly why
    enlarging the probe set changes the law of the currents already present.
    """
    a = propagator(points)
    aah = a @ a.conj().T
    m = len(points)
    holo = np.zeros((m, m), dtype=complex)
    conj = np.zeros((m, m), dtype=complex)
    for i in range(m):
        for j in range(m):
            holo[i, j] = k * kappa * a[i, j] * a[j, i]
        conj[i, i] = k * kappa * aah[i, i]
    return dict(holomorphic=holo, conjugated=conj, AAdag=aah)


def nested_consistency(points_small: np.ndarray, points_large: np.ndarray,
                       k: int, n_colour: int) -> dict:
    """Marginalise the larger law onto the smaller coordinates and compare."""
    idx = []
    for z in points_small:
        hit = np.where(np.abs(points_large - z) < 1e-12)[0]
        if len(hit) == 0:
            raise ValueError("points_small is not a subset of points_large")
        idx.append(int(hit[0]))
    idx = np.array(idx)
    small = current_moments_on_probe_set(points_small, k, n_colour)
    large = current_moments_on_probe_set(points_large, k, n_colour)
    holo_large = large["holomorphic"][np.ix_(idx, idx)]
    conj_large = large["conjugated"][np.ix_(idx, idx)]
    return dict(
        n_small=len(points_small), n_large=len(points_large),
        holomorphic_max_deviation=float(np.max(np.abs(holo_large
                                                      - small["holomorphic"]))),
        conjugated_max_deviation=float(np.max(np.abs(conj_large
                                                     - small["conjugated"]))),
        holomorphic_consistent=bool(np.allclose(holo_large, small["holomorphic"],
                                                atol=1e-10)),
        conjugated_consistent=bool(np.allclose(conj_large, small["conjugated"],
                                               atol=1e-10)),
        conjugated_diag_small=[float(np.real(x))
                               for x in np.diag(small["conjugated"])],
        conjugated_diag_marginalised=[float(np.real(x))
                                      for x in np.diag(conj_large)])


# --------------------------------------------------------------------------
# support-restricted whitening (adversarial control 3)
# --------------------------------------------------------------------------
def support_restricted_whitening(cov: np.ndarray, tol: float = 1e-10) -> dict:
    """Whiten only on the support; never pseudo-invert across a null direction."""
    herm = (cov + cov.conj().T) / 2
    ev, vec = np.linalg.eigh(herm)
    scale = max(1.0, float(np.abs(ev).max()))
    keep = ev > tol * scale
    rank = int(keep.sum())
    w = vec[:, keep] @ np.diag(ev[keep] ** -0.5)
    return dict(rank=rank, full_dimension=len(ev),
                is_singular=bool(rank < len(ev)),
                min_retained_eigenvalue=float(ev[keep].min()) if rank else None,
                n_null_directions=int((~keep).sum()),
                whitener=w)
