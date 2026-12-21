"""Overflow-safe evaluation of the unchanged physical realified RMS metric.

Some finite, extreme-alpha quartet coefficients reach 1e177. Their RMS is
representable although directly squaring them overflows. Divide by the largest
magnitude before squaring, then restore the scale. This changes neither the
integrals, retained inverse-width powers, selected components nor metric.
"""
import numpy as np


def stable_rms(values, selected, geometries):
    cells = np.take(np.take(values, selected, axis=2), geometries, axis=3)
    # Scale Cartesian components first: even abs(1.3e308+1.3e308j)
    # overflows, although its realified RMS is the representable1.3e308.
    real, imag = np.asarray(cells.real), np.asarray(cells.imag)
    scale = np.max(np.maximum(np.abs(real), np.abs(imag)), axis=(2, 3), keepdims=True)
    normalized_real = np.zeros_like(real, dtype=float)
    normalized_imag = np.zeros_like(imag, dtype=float)
    finite_positive = np.isfinite(scale) & (scale > 0)
    with np.errstate(invalid="ignore", divide="ignore"):
        np.divide(real, scale, out=normalized_real, where=finite_positive)
        np.divide(imag, scale, out=normalized_imag, where=finite_positive)
    result = scale[..., 0, 0] * np.sqrt(np.mean(normalized_real**2 + normalized_imag**2, axis=(2, 3)) / 2)
    # Preserve true nonfinite input as invalid, rather than converting it to
    # zero through a masked division. Exact-zero input remains exact zero.
    result = np.where(np.isfinite(scale[..., 0, 0]), result, np.nan)
    return result
