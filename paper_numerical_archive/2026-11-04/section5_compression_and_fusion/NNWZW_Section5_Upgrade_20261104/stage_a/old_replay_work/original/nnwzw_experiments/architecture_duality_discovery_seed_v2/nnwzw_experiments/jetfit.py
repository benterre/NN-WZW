"""Reusable Laurent-jet fitting utilities."""

from __future__ import annotations

import numpy as np


def _regular_powers(include_regular: bool | int) -> list[int]:
    if include_regular is False:
        return []
    if include_regular is True:
        return [0, 1]
    order = int(include_regular)
    if order < 0:
        return []
    return list(range(0, order + 1))


def fit_laurent_coefficients(
    delta: np.ndarray,
    values: np.ndarray,
    max_pole: int,
    include_regular: bool | int = True,
) -> dict:
    """Fit values(delta) to a Laurent basis.

    The fitted powers are -max_pole, ..., -1 and optionally regular powers
    0, 1, ..., regular_order. Complex-valued values are supported. If values
    has trailing dimensions, each trailing component is fit independently.
    """

    delta = np.asarray(delta, dtype=complex).reshape(-1)
    values_arr = np.asarray(values, dtype=complex)
    if values_arr.shape[0] != delta.shape[0]:
        raise ValueError("values must have the same leading dimension as delta")

    pole_powers = list(range(-int(max_pole), 0))
    powers = pole_powers + _regular_powers(include_regular)
    if not powers:
        raise ValueError("at least one Laurent power must be requested")

    design = np.column_stack([delta**p for p in powers])
    flat_values = values_arr.reshape(delta.shape[0], -1)
    coeffs, residuals, rank, singular_values = np.linalg.lstsq(
        design, flat_values, rcond=None
    )
    fitted = (design @ coeffs).reshape(values_arr.shape)
    coeff_shape = (len(powers),) + values_arr.shape[1:]
    coeffs = coeffs.reshape(coeff_shape)
    residual = values_arr - fitted
    denom = np.linalg.norm(values_arr.reshape(delta.shape[0], -1)) + 1.0e-15
    residual_norm = np.linalg.norm(residual.reshape(delta.shape[0], -1)) / denom

    return {
        "powers": np.array(powers, dtype=int),
        "coefficients": coeffs,
        "fitted": fitted,
        "residual": residual,
        "residual_norm": float(residual_norm),
        "rank": int(rank),
        "singular_values": singular_values,
    }


def singular_residual_norm(
    observed: np.ndarray,
    expected: np.ndarray,
    normalization: str = "relative",
) -> float:
    """Norm of observed minus expected singular coefficients."""

    observed = np.asarray(observed, dtype=complex)
    expected = np.asarray(expected, dtype=complex)
    diff = np.linalg.norm((observed - expected).ravel())
    if normalization == "absolute":
        return float(diff)
    if normalization != "relative":
        raise ValueError(f"unknown normalization: {normalization}")
    denom = np.linalg.norm(expected.ravel())
    if denom < 1.0e-14:
        return float(diff)
    return float(diff / denom)


def fit_power_law(widths: np.ndarray, errors: np.ndarray) -> dict:
    """Fit errors ~= amplitude * widths^exponent on a log-log scale."""

    widths = np.asarray(widths, dtype=float)
    errors = np.asarray(errors, dtype=float)
    mask = np.isfinite(widths) & np.isfinite(errors) & (widths > 0.0) & (errors > 0.0)
    if np.count_nonzero(mask) < 2:
        return {
            "exponent": np.nan,
            "intercept": np.nan,
            "amplitude": np.nan,
            "r_squared": np.nan,
            "n_fit": int(np.count_nonzero(mask)),
        }

    x = np.log(widths[mask])
    y = np.log(errors[mask])
    exponent, intercept = np.polyfit(x, y, 1)
    y_hat = exponent * x + intercept
    ss_res = float(np.sum((y - y_hat) ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    r_squared = 1.0 if ss_tot < 1.0e-30 else 1.0 - ss_res / ss_tot
    return {
        "exponent": float(exponent),
        "intercept": float(intercept),
        "amplitude": float(np.exp(intercept)),
        "r_squared": float(r_squared),
        "n_fit": int(np.count_nonzero(mask)),
    }
