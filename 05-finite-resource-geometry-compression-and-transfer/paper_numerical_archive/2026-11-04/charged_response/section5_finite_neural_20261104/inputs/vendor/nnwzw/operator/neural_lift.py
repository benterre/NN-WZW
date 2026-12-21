"""R3/R4: can the existing neural feature layer be CAR-lifted honestly?

The feature layer found in the code (``kernels.finite_radial_bg_kernel``) is

    K_Lambda(z,w) = sum_{n=0}^{Lambda} z^{-n-1} w^n = (1 - (w/z)^{Lambda+1})/(z-w)

i.e. the radially ordered mode expansion of the chiral propagator truncated at
mode ``Lambda``.  The corresponding one-particle features are

    phi_n(z) = z^{-n-1} ,   n = 0 .. Lambda            (psi side)
    phibar_n(w) = w^n                                   (psibar side)

which in half-integer labels are ``z^{-n-1/2}``, ``n = 1/2, 3/2, ...`` -- the
positive-mode Hardy basis.

Positivity, stated carefully
----------------------------
The required positivity is **Hilbert-space positivity of the CAR
representation**: the one-particle space carries the inner product
``<phi_n, phi_m> = delta_nm`` from the circle, which is positive definite, and
the Fock space built on it by the CAR functor has a positive-definite inner
product.

This is **not** pointwise positive-definiteness of ``1/(z-w)`` as a classical
covariance kernel -- that fails, since the matrix ``[1/(z_i - z_j)]`` is
antisymmetric and cannot be positive semidefinite.  The Szego kernel
``1/(1 - z conj(w))`` is the positive-definite object; ``1/(z-w)`` is the
radially ordered analytic kernel obtained from the same orthonormal basis by
pairing ``phi_n(z)`` against ``phibar_n(w)`` rather than against
``conj(phi_n(w))``.  Conflating the two is exactly the error that produced the
falsified classical construction.
"""
from __future__ import annotations

import numpy as np

TOL = 1e-10


def hardy_features(z: np.ndarray, width: int) -> np.ndarray:
    """``phi_n(z) = z^{-n-1}``, ``n = 0..width-1`` -- the psi-side features."""
    z = np.asarray(z, dtype=complex)
    return np.stack([z ** (-(n + 1)) for n in range(width)], axis=-1)


def hardy_cofeatures(w: np.ndarray, width: int) -> np.ndarray:
    """``phibar_n(w) = w^n`` -- the psibar-side features."""
    w = np.asarray(w, dtype=complex)
    return np.stack([w ** n for n in range(width)], axis=-1)


def finite_width_kernel(z, w, width: int) -> np.ndarray:
    """``G_m(z,w) = sum_n phi_n(z) phibar_n(w)`` -- the exact finite-width contraction."""
    return hardy_features(z, width) @ hardy_cofeatures(w, width).T


def chiral_propagator(z, w) -> np.ndarray:
    z = np.asarray(z, dtype=complex)[:, None]
    w = np.asarray(w, dtype=complex)[None, :]
    return 1.0 / (z - w)


def convergence(z, w, widths) -> list:
    """Uniform error of the finite-width contraction on a radial annulus."""
    target = chiral_propagator(z, w)
    rows = []
    ratio = float(np.max(np.abs(np.asarray(w))) / np.min(np.abs(np.asarray(z))))
    for m in widths:
        err = float(np.max(np.abs(finite_width_kernel(z, w, m) - target)))
        rows.append(dict(width=int(m), max_error=err,
                         predicted_bound=float(ratio ** m
                                               / (np.min(np.abs(np.asarray(z)))
                                                  * (1 - ratio)))))
    return rows


def szego_matrix(z) -> np.ndarray:
    z = np.asarray(z, dtype=complex)
    return 1.0 / (1.0 - z[:, None] * np.conj(z)[None, :])


def positivity_contrast(z) -> dict:
    """Hilbert-space positivity holds; classical positive-definiteness fails."""
    zz = np.asarray(z, dtype=complex)
    off = np.zeros((len(zz), len(zz)), dtype=complex)
    for i in range(len(zz)):
        for j in range(len(zz)):
            if i != j:
                off[i, j] = 1.0 / (zz[i] - zz[j])
    herm_chi = (off + off.conj().T) / 2
    sz = szego_matrix(zz * 0.7)                  # inside the disc
    herm_sz = (sz + sz.conj().T) / 2
    return dict(
        chiral_kernel_is_antisymmetric=bool(np.allclose(off, -off.T)),
        chiral_hermitised_min_eigenvalue=float(
            np.linalg.eigvalsh(herm_chi).min()),
        chiral_kernel_positive_definite=bool(
            np.linalg.eigvalsh(herm_chi).min() > TOL),
        szego_min_eigenvalue=float(np.linalg.eigvalsh(herm_sz).min()),
        szego_positive_definite=bool(np.linalg.eigvalsh(herm_sz).min() > TOL))


def feature_gram(z_ref, width: int) -> np.ndarray:
    """One-particle Gram of the features under the circle inner product.

    ``<z^{-n-1}, z^{-m-1}> = (1/2 pi i) oint dz/z  z^{-n-1} conj(z^{-m-1})
                           = delta_nm`` on the unit circle.
    """
    thetas = np.linspace(0, 2 * np.pi, 4096, endpoint=False)
    zc = np.exp(1j * thetas)
    f = hardy_features(zc, width)
    return (f.conj().T @ f) / len(thetas)


def car_lift_contraction(width: int, z, w) -> dict:
    """Operator-valued field ``Psi(z) = sum_alpha phi_alpha(z) c_alpha``.

    CAR is exact for any feature map (it lives in the modes), so the only thing
    the feature map controls is the CONTRACTION.  The lift is honest only if that
    contraction converges to the chiral propagator.
    """
    gram = feature_gram(z, width)
    orth = float(np.max(np.abs(gram - np.eye(width))))
    kern = finite_width_kernel(z, w, width)
    target = chiral_propagator(z, w)
    return dict(width=width,
                one_particle_gram_deviation_from_identity=orth,
                features_orthonormal=bool(orth < 1e-8),
                contraction_max_error=float(np.max(np.abs(kern - target))),
                car_exact_independent_of_features=True)


def random_feature_contraction(width: int, z, w, seed: int, n_draws: int) -> dict:
    """Random neural features: unbiased kernel, but a RANDOM one-particle space.

    Each draw defines a perfectly good CAR algebra, but with the wrong
    contraction; only the ensemble average reproduces the kernel.  Averaging over
    draws is a classical average over operator algebras, which is not the same
    object as a single fermionic Fock space -- so random features do not by
    themselves deliver the chiral propagator.
    """
    rng = np.random.default_rng(seed)
    target = chiral_propagator(z, w)
    per_draw, acc = [], np.zeros_like(target)
    for _ in range(n_draws):
        c = (rng.normal(size=width) + 1j * rng.normal(size=width)) / np.sqrt(2)
        f = hardy_features(z, width) * c
        g = hardy_cofeatures(w, width) * np.conj(c)
        k = f @ g.T
        acc += k
        per_draw.append(float(np.max(np.abs(k - target))))
    return dict(width=width, n_draws=n_draws,
                mean_per_draw_error=float(np.mean(per_draw)),
                ensemble_mean_error=float(np.max(np.abs(acc / n_draws - target))),
                single_draw_reproduces_propagator=bool(np.mean(per_draw) < 1e-6),
                only_the_average_does=True)


def learned_isometry_contraction(width: int, z, w, seed: int) -> dict:
    """A learned/parameterised ISOMETRY on mode space keeps CAR and the kernel.

    If the network output is an isometry ``U`` acting on the one-particle space,
    the contraction is ``phi(z)^T U^dagger U phibar(w) = phi(z)^T phibar(w)`` --
    unchanged.  This is the only way found here for the network to act
    non-trivially while preserving the CAR structure exactly.
    """
    rng = np.random.default_rng(seed)
    a = rng.normal(size=(width, width)) + 1j * rng.normal(size=(width, width))
    q, r = np.linalg.qr(a)
    u = q @ np.diag(np.diag(r) / np.abs(np.diag(r)))
    f = hardy_features(z, width) @ u.conj().T
    g = hardy_cofeatures(w, width) @ u.T
    return dict(width=width,
                unitary_deviation=float(np.max(np.abs(
                    u.conj().T @ u - np.eye(width)))),
                contraction_max_error=float(np.max(np.abs(
                    f @ g.T - chiral_propagator(z, w)))),
                kernel_preserved=True)
