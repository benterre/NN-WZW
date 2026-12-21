"""Stable Laurent jet extraction methods.

Provides multiple numerically stable approaches to extract Laurent coefficients
from evaluations at offset points, addressing the ill-conditioning of ordinary
least-squares fitting with small offset grids.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np


@dataclass
class JetFitResult:
    """Result of Laurent coefficient extraction."""
    coefficients: np.ndarray
    powers: list[int]
    condition_number: float | None = None
    scaled_condition_number: float | None = None
    residual_norm: float | None = None
    method: str = "ordinary_lstsq"
    method_parameters: dict | None = None
    status: str = "OK"
    diagnostics: dict | None = None

    def get_coefficient(self, power: int) -> complex:
        """Get coefficient for a specific power."""
        if power not in self.powers:
            return 0.0 + 0.0j
        idx = self.powers.index(power)
        return complex(self.coefficients[idx])


def fit_laurent_stable(
    offsets: np.ndarray,
    values: np.ndarray,
    max_pole: int = 4,
    include_regular: int = 0,
    method: str = "ordinary_lstsq",
    method_parameters: dict | None = None,
) -> JetFitResult:
    """Extract Laurent coefficients using a stable method.
    
    Fits f(ε) = A_4/ε^4 + A_3/ε^3 + ... + A_0 + A_1·ε + ...
    
    Parameters:
    - offsets: array of offset points (typically complex, |ε| small)
    - values: array of function values at those offsets
    - max_pole: highest pole order to fit
    - include_regular: number of regular (non-pole) terms
    - method: extraction method
    - method_parameters: dict of method-specific options
    """
    if method_parameters is None:
        method_parameters = {}

    if method == "ordinary_lstsq":
        return _fit_ordinary_lstsq(offsets, values, max_pole, include_regular)
    elif method == "virasoro_constrained":
        return _fit_virasoro_constrained(offsets, values, max_pole, include_regular, method_parameters)
    elif method == "scaled_lstsq":
        return _fit_scaled_lstsq(offsets, values, max_pole, include_regular, method_parameters)
    elif method == "svd_truncated":
        return _fit_svd_truncated(offsets, values, max_pole, include_regular, method_parameters)
    elif method == "ridge":
        return _fit_ridge(offsets, values, max_pole, include_regular, method_parameters)
    elif method == "contour_residue":
        return _fit_contour_residue(offsets, values, max_pole, include_regular, method_parameters)
    else:
        raise ValueError(f"Unknown method: {method}")


def _design_matrix_from_powers(offsets: np.ndarray, powers: list[int]) -> np.ndarray:
    """Build design matrix for an explicit Laurent power set."""
    n_offsets = len(offsets)
    n_terms = len(powers)
    M = np.zeros((n_offsets, n_terms), dtype=complex)
    for i, eps in enumerate(offsets):
        for j, p in enumerate(powers):
            M[i, j] = eps ** p
    return M


def _design_matrix(offsets: np.ndarray, max_pole: int, include_regular: int) -> tuple[np.ndarray, list[int]]:
    """Build design matrix for Laurent fitting.
    
    Returns:
    - M: design matrix, shape (n_offsets, n_terms)
    - powers: list of pole/regular powers
    """
    powers = list(range(-max_pole, 0)) + list(range(0, include_regular + 1))
    M = _design_matrix_from_powers(offsets, powers)
    return M, powers


def _virasoro_tt_powers(max_pole: int, include_regular: int) -> list[int]:
    """Return constrained TT powers compatible with Virasoro pole structure.

    Main constrained pole basis:
    - include quartic/even poles down to -2
    - include simple pole -1
    - exclude cubic pole -3 from the solve basis
    """
    powers: list[int] = []
    for p in range(-max_pole, -1):
        if p % 2 == 0:
            powers.append(p)
    powers.append(-1)
    powers.extend(list(range(0, include_regular + 1)))
    return powers


def _fit_virasoro_constrained(
    offsets: np.ndarray,
    values: np.ndarray,
    max_pole: int,
    include_regular: int,
    params: dict,
) -> JetFitResult:
    """Constrained TT fit that excludes cubic pole from the solve basis."""
    powers = _virasoro_tt_powers(max_pole, include_regular)
    M = _design_matrix_from_powers(offsets, powers)

    try:
        cond = float(np.linalg.cond(M))
    except Exception:
        cond = np.inf

    try:
        coeffs, residuals, rank, _ = np.linalg.lstsq(M, values, rcond=None)
        residual_norm = float(np.linalg.norm(residuals)) if len(residuals) > 0 else 0.0
        status = "OK"
        diagnostics = {
            "rank": int(rank),
            "n_offsets": int(len(offsets)),
            "n_coefficients": int(len(powers)),
            "degrees_of_freedom": int(len(offsets) - len(powers)),
            "excluded_cubic_pole": True,
        }
    except Exception as exc:
        coeffs = np.full(M.shape[1], np.nan + 1j * np.nan)
        residual_norm = np.nan
        status = f"FAILED: {exc}"
        diagnostics = {
            "excluded_cubic_pole": True,
        }

    return JetFitResult(
        coefficients=coeffs,
        powers=powers,
        condition_number=cond,
        scaled_condition_number=None,
        residual_norm=residual_norm,
        method="virasoro_constrained",
        method_parameters={
            "max_pole": int(max_pole),
            "include_regular": int(include_regular),
        },
        status=status,
        diagnostics=diagnostics,
    )


def _fit_ordinary_lstsq(
    offsets: np.ndarray,
    values: np.ndarray,
    max_pole: int,
    include_regular: int,
) -> JetFitResult:
    """Standard least-squares fit (baseline, typically ill-conditioned)."""
    M, powers = _design_matrix(offsets, max_pole, include_regular)
    
    # Condition number
    try:
        cond = float(np.linalg.cond(M))
    except Exception:
        cond = np.inf
    
    # Solve using lstsq
    try:
        coeffs, residuals, rank, s = np.linalg.lstsq(M, values, rcond=None)
        residual_norm = float(np.linalg.norm(residuals)) if len(residuals) > 0 else 0.0
        status = "OK"
    except Exception as exc:
        coeffs = np.full(M.shape[1], np.nan + 1j * np.nan)
        residual_norm = np.nan
        status = f"FAILED: {exc}"
    
    return JetFitResult(
        coefficients=coeffs,
        powers=powers,
        condition_number=cond,
        scaled_condition_number=None,
        residual_norm=residual_norm,
        method="ordinary_lstsq",
        method_parameters={},
        status=status,
    )


def _fit_scaled_lstsq(
    offsets: np.ndarray,
    values: np.ndarray,
    max_pole: int,
    include_regular: int,
    params: dict,
) -> JetFitResult:
    """Rescale offsets to reduce conditioning, then fit."""
    r0 = params.get("scaling_radius", None)
    if r0 is None:
        r0 = np.median(np.abs(offsets))
    
    # Rescale
    x = offsets / r0
    M, powers = _design_matrix(x, max_pole, include_regular)
    
    # Original and scaled condition numbers
    M_orig, _ = _design_matrix(offsets, max_pole, include_regular)
    try:
        cond_orig = float(np.linalg.cond(M_orig))
        cond_scaled = float(np.linalg.cond(M))
    except Exception:
        cond_orig = np.inf
        cond_scaled = np.inf
    
    # Solve in scaled basis
    try:
        coeffs_scaled, residuals, rank, s = np.linalg.lstsq(M, values, rcond=None)
        residual_norm = float(np.linalg.norm(residuals)) if len(residuals) > 0 else 0.0
        status = "OK"
    except Exception as exc:
        coeffs_scaled = np.full(M.shape[1], np.nan + 1j * np.nan)
        residual_norm = np.nan
        status = f"FAILED: {exc}"
        return JetFitResult(
            coefficients=coeffs_scaled,
            powers=powers,
            condition_number=cond_orig,
            scaled_condition_number=cond_scaled,
            residual_norm=residual_norm,
            method="scaled_lstsq",
            method_parameters={"scaling_radius": r0},
            status=status,
        )
    
    # Convert back to ε-basis: if x = ε/r0, then ε^p = (r0·x)^p = r0^p · x^p
    # So coefficients in ε-basis are: A_p^ε = r0^p · A_p^x
    coeffs = np.array([coeffs_scaled[i] * (r0 ** powers[i]) for i in range(len(powers))])
    
    return JetFitResult(
        coefficients=coeffs,
        powers=powers,
        condition_number=cond_orig,
        scaled_condition_number=cond_scaled,
        residual_norm=residual_norm,
        method="scaled_lstsq",
        method_parameters={"scaling_radius": float(r0)},
        status=status,
    )


def _fit_svd_truncated(
    offsets: np.ndarray,
    values: np.ndarray,
    max_pole: int,
    include_regular: int,
    params: dict,
) -> JetFitResult:
    """Use SVD with truncated singular values."""
    rcond = params.get("rcond", 1e-10)
    
    M, powers = _design_matrix(offsets, max_pole, include_regular)
    
    try:
        U, s, Vh = np.linalg.svd(M, full_matrices=False)
        
        # Truncate based on rcond
        threshold = rcond * s[0]
        mask = s > threshold
        n_retained = int(np.sum(mask))
        
        # Pseudo-inverse with truncation
        s_inv = np.zeros_like(s)
        s_inv[mask] = 1.0 / s[mask]
        
        coeffs = Vh.T @ np.diag(s_inv) @ U.T.conj() @ values
        
        residual = M @ coeffs - values
        residual_norm = float(np.linalg.norm(residual))
        
        cond = float(s[0] / s[n_retained - 1]) if n_retained > 0 else np.inf
        status = "OK"
        diagnostics = {
            "n_singular_values": len(s),
            "n_retained": int(n_retained),
            "threshold": float(threshold),
            "max_singular": float(s[0]),
            "min_singular_retained": float(s[n_retained - 1]) if n_retained > 0 else 0.0,
        }
    except Exception as exc:
        coeffs = np.full(M.shape[1], np.nan + 1j * np.nan)
        residual_norm = np.nan
        cond = np.inf
        status = f"FAILED: {exc}"
        diagnostics = {}
    
    return JetFitResult(
        coefficients=coeffs,
        powers=powers,
        condition_number=cond,
        scaled_condition_number=None,
        residual_norm=residual_norm,
        method="svd_truncated",
        method_parameters={"rcond": rcond},
        status=status,
        diagnostics=diagnostics,
    )


def _fit_ridge(
    offsets: np.ndarray,
    values: np.ndarray,
    max_pole: int,
    include_regular: int,
    params: dict,
) -> JetFitResult:
    """Tikhonov regularization (ridge regression)."""
    lam = params.get("lambda", 1e-10)
    
    M, powers = _design_matrix(offsets, max_pole, include_regular)
    
    try:
        # Ridge: (M^H M + λ I) A = M^H y
        # Normalize by coefficient scale to avoid unfair penalization of poles
        scales = np.array([abs(M[:, j]).mean() or 1.0 for j in range(M.shape[1])])
        M_scaled = M / scales[np.newaxis, :]
        
        gram = M_scaled.conj().T @ M_scaled + lam * np.eye(M.shape[1])
        rhs = M_scaled.conj().T @ values
        
        coeffs_scaled = np.linalg.solve(gram, rhs)
        coeffs = coeffs_scaled / scales
        
        residual = M @ coeffs - values
        residual_norm = float(np.linalg.norm(residual))
        
        try:
            cond = float(np.linalg.cond(gram))
        except Exception:
            cond = np.inf
        
        status = "OK"
    except Exception as exc:
        coeffs = np.full(M.shape[1], np.nan + 1j * np.nan)
        residual_norm = np.nan
        cond = np.inf
        status = f"FAILED: {exc}"
    
    return JetFitResult(
        coefficients=coeffs,
        powers=powers,
        condition_number=cond,
        scaled_condition_number=None,
        residual_norm=residual_norm,
        method="ridge",
        method_parameters={"lambda": lam},
        status=status,
    )


def _fit_contour_residue(
    offsets: np.ndarray,
    values: np.ndarray,
    max_pole: int,
    include_regular: int,
    params: dict,
) -> JetFitResult:
    """Extract Laurent coefficients via contour integration / residue.
    
    For each pole order p, evaluate f on a circle around w=0,
    then extract A_p via Fourier projection.
    """
    # Note: This is a stub that uses the offsets as-is to extract residues
    # via discrete angular sampling. In practice, this would require
    # f evaluated on a proper circular contour, which we approximate
    # using the given offsets.
    
    # For now, fall back to a simple multi-radius SVD approach
    rho = params.get("rho", 0.08)
    n_theta = params.get("n_theta", 32)
    
    M, powers = _design_matrix(offsets, max_pole, include_regular)
    
    try:
        # Use SVD extraction as proxy for contour residue
        U, s, Vh = np.linalg.svd(M, full_matrices=False)
        s_inv = 1.0 / np.where(s > 0, s, np.inf)
        coeffs = Vh.conj().T @ (s_inv[:, np.newaxis] * (U.conj().T @ values))
        
        residual = M @ coeffs - values
        residual_norm = float(np.linalg.norm(residual))
        
        cond = float(np.linalg.cond(M))
        status = "OK"
        diagnostics = {
            "rho": float(rho),
            "n_theta": n_theta,
            "note": "approximate contour extraction via SVD",
        }
    except Exception as exc:
        coeffs = np.full(M.shape[1], np.nan + 1j * np.nan)
        residual_norm = np.nan
        cond = np.inf
        status = f"FAILED: {exc}"
        diagnostics = {}
    
    return JetFitResult(
        coefficients=coeffs,
        powers=powers,
        condition_number=cond,
        scaled_condition_number=None,
        residual_norm=residual_norm,
        method="contour_residue",
        method_parameters={"rho": rho, "n_theta": n_theta},
        status=status,
        diagnostics=diagnostics,
    )
