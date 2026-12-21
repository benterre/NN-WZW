"""Normal-ordering and connected-moment helpers."""

from __future__ import annotations

import numpy as np


def normal_order_product(A: np.ndarray, B: np.ndarray, contraction_diag: np.ndarray) -> np.ndarray:
    """Point-split normal ordered product :AB: = AB - <AB>_diag."""

    return A * B - contraction_diag[None, :]


def normal_order_triple(
    A: np.ndarray,
    B: np.ndarray,
    C: np.ndarray,
    K_ab: np.ndarray,
    K_ac: np.ndarray,
    K_bc: np.ndarray,
) -> np.ndarray:
    """Gaussian triple normal ordering on the diagonal."""

    return A * B * C - K_ab[None, :] * C - K_ac[None, :] * B - K_bc[None, :] * A


def equal_point_contraction(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Empirical equal-point contraction ``C_AB(z,z) = E[A(z) B(z)]`` per point.

    For the beta-gamma system this returns ``C_{gamma beta}(z,z)`` (or
    ``C_{beta gamma}`` depending on argument order). Averaging is over the
    sample axis (axis 0), giving one value per insertion point.
    """

    return np.mean(np.asarray(A) * np.asarray(B), axis=0)


def wick_normal_order_gamma_beta(gamma: np.ndarray, beta: np.ndarray, C_gb: np.ndarray) -> np.ndarray:
    """Finite-cutoff Wick product ``:gamma beta:(z) = gamma beta - C_{gamma beta}``."""

    return normal_order_product(gamma, beta, C_gb)


def wick_normal_order_gamma2_beta(
    gamma: np.ndarray,
    beta: np.ndarray,
    C_gb: np.ndarray,
    C_gg: np.ndarray | None = None,
) -> np.ndarray:
    """Finite-cutoff Wick product ``:gamma^2 beta:``.

    With ``C_{gamma gamma} = 0`` this is ``gamma^2 beta - 2 C_{gamma beta} gamma``;
    the residual ``- C_{gamma gamma} beta`` term is included for completeness in
    case the backend has a nonzero equal-point gamma-gamma contraction.
    """

    if C_gg is None:
        C_gg = np.zeros_like(C_gb)
    return gamma * gamma * beta - 2.0 * C_gb[None, :] * gamma - C_gg[None, :] * beta


def connected_three_point(X: np.ndarray, Y: np.ndarray, Z: np.ndarray) -> complex:
    """Third cumulant for one-dimensional sample arrays."""

    X = np.asarray(X, dtype=complex)
    Y = np.asarray(Y, dtype=complex)
    Z = np.asarray(Z, dtype=complex)
    ex = np.mean(X)
    ey = np.mean(Y)
    ez = np.mean(Z)
    return (
        np.mean(X * Y * Z)
        - np.mean(X * Y) * ez
        - np.mean(X * Z) * ey
        - np.mean(Y * Z) * ex
        + 2.0 * ex * ey * ez
    )
