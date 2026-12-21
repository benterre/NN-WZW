"""Free-field kernels and small finite-cutoff helpers.

The experiment layer works in local complex coordinates and extracts Laurent
jets rather than trying to compare full coordinate-space correlators globally.
The reference kernels here encode the singular OPE conventions used by the
manuscript.
"""

from __future__ import annotations

import numpy as np


EPS = 1.0e-14


def beta_gamma_kernel(z: np.ndarray | complex, w: np.ndarray | complex) -> np.ndarray:
    """Reference beta(z) gamma(w) kernel, 1 / (z - w)."""

    sep = np.asarray(z, dtype=complex) - np.asarray(w, dtype=complex)
    return np.where(np.abs(sep) > EPS, 1.0 / sep, 0.0)


def gamma_beta_kernel(z: np.ndarray | complex, w: np.ndarray | complex) -> np.ndarray:
    """Reference gamma(z) beta(w) kernel, -1 / (z - w)."""

    sep = np.asarray(z, dtype=complex) - np.asarray(w, dtype=complex)
    return np.where(np.abs(sep) > EPS, -1.0 / sep, 0.0)


def dphi_dphi_kernel(z: np.ndarray | complex, w: np.ndarray | complex) -> np.ndarray:
    """Reference dphi(z) dphi(w) kernel, -1 / (z - w)^2."""

    sep = np.asarray(z, dtype=complex) - np.asarray(w, dtype=complex)
    return np.where(np.abs(sep) > EPS, -1.0 / sep**2, 0.0)


def finite_radial_bg_kernel(
    z: np.ndarray | complex,
    w: np.ndarray | complex,
    cutoff: int,
) -> np.ndarray:
    """Mode-cutoff beta-gamma kernel for the radial expansion |z| > |w|.

    K_Lambda(z,w) = sum_{n=0}^Lambda z^{-n-1} w^n.
    This is a finite-cutoff reference, not the main extraction target.
    """

    z_arr = np.asarray(z, dtype=complex)
    w_arr = np.asarray(w, dtype=complex)
    ratio = np.where(np.abs(z_arr) > EPS, w_arr / z_arr, 0.0)
    sep = z_arr - w_arr
    exact = np.where(np.abs(sep) > EPS, (1.0 - ratio ** (cutoff + 1)) / sep, 0.0)
    return exact


def smooth_cutoff_weight(modes: np.ndarray, cutoff: float) -> np.ndarray:
    """Gaussian spectral cutoff weights normalized to max one."""

    cutoff = max(float(cutoff), 1.0)
    return np.exp(-0.5 * (np.asarray(modes, dtype=float) / cutoff) ** 2)


def hard_cutoff_modes(width: int, cutoff: int | None = None) -> np.ndarray:
    """Integer modes for finite-feature experiments."""

    if cutoff is None:
        cutoff = max(4, int(np.ceil(np.sqrt(width))))
    return np.arange(-int(cutoff), int(cutoff) + 1, dtype=float)


def vertex_factor(points: np.ndarray, charges: np.ndarray) -> complex:
    """Free-boson vertex factor for phi phi ~ -log(z-w).

    For vertex charges a_i this returns prod_{i<j} (z_i-z_j)^(-a_i a_j)
    on the principal branch. It is intentionally small and explicit because
    the KZ script treats this as a preliminary contour-quadrature diagnostic.
    """

    points = np.asarray(points, dtype=complex)
    charges = np.asarray(charges, dtype=complex)
    out = 1.0 + 0.0j
    for i in range(len(points)):
        for j in range(i + 1, len(points)):
            sep = points[i] - points[j]
            if abs(sep) < EPS:
                return np.nan + 0.0j
            out *= np.exp((-charges[i] * charges[j]) * np.log(sep))
    return out
