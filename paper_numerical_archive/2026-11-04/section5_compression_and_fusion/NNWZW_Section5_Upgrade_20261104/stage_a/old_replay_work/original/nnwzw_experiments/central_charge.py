"""Sugawara central-charge utilities and numerical T(z)T(w) extraction.

Exact/reference central charges plus an optional numerical extraction of the
SU(2) central charge from the stress-tensor two-point function

    T(z) T(w) ~ (c/2)/(z-w)^4 + 2 T(w)/(z-w)^2 + dT(w)/(z-w),

so that ``<T(z)T(w)> = (c/2)/(z-w)^4`` in the vacuum (the lower OPE terms have
vanishing one-point functions).

The SU(2) numerical extraction builds the Sugawara stress tensor from the
exact-covariance Wakimoto currents:

    T = (1/(2(k+2))) ( 2 :J^3 J^3: + :J^+ J^-: + :J^- J^+: ).

This current-bilinear estimate reproduces the central-charge *scaling*
``(c_eff/2)/(z-w)^4`` but carries a small systematic offset for ``k != 2``
because it omits the Wakimoto boson background-charge improvement term
``~ d^2 phi`` in ``T``. It is therefore reported as an approximate diagnostic;
the exact Sugawara value remains the source of truth.
"""

from __future__ import annotations

import numpy as np

from .gaussian_reference import sample_exact_covariance_free_fields
from .readouts_su2 import su2_currents_from_fields


def su_central_charge(N: int, k: int) -> float:
    """Affine ``SU(N)_k`` central charge ``c = k (N^2 - 1) / (k + N)``."""

    return k * (N ** 2 - 1) / (k + N)


def sugawara_central_charge_from_currents(dim_g: int, h_dual: int, k: int) -> float:
    """Sugawara central charge ``c = k dim(g) / (k + h^dual)``.

    For ``SU(N)``: ``dim(g) = N^2 - 1`` and ``h^dual = N``, reducing to
    :func:`su_central_charge`.
    """

    return k * dim_g / (k + h_dual)


def _su2_stress_tensor(currents: dict[str, np.ndarray], k: int) -> np.ndarray:
    """Sugawara T(z_i) from normal-ordered current bilinears, per point."""

    K = k + 2

    def normal_ordered(a: str, b: str) -> np.ndarray:
        prod = currents[a] * currents[b]
        return prod - np.mean(prod, axis=0, keepdims=True)

    return (1.0 / (2.0 * K)) * (
        2.0 * normal_ordered("3", "3")
        + normal_ordered("+", "-")
        + normal_ordered("-", "+")
    )


def extract_su2_central_charge_numerical(
    k: int,
    n_samples: int = 300000,
    seed: int = 1234,
    separations: tuple[float, ...] = (0.2, 0.3, 0.4, 0.5),
    base_point: complex = 0.3 + 0.1j,
) -> dict:
    """Numerically extract the SU(2)_k central charge from ``<T(z)T(w)>``.

    Returns a dict with ``c_extracted`` (extrapolated to zero separation),
    ``c_exact``, ``method``, and the per-separation ``s^4 <T T>`` values.
    """

    s4_cov = []
    for s in separations:
        w = base_point
        z = w + s
        points = np.array([z, w], dtype=complex)
        fields = sample_exact_covariance_free_fields(points, n_samples, seed)
        currents = su2_currents_from_fields(fields, k)
        T = _su2_stress_tensor(currents, k)
        Tz, Tw = T[:, 0], T[:, 1]
        cov = np.mean(Tz * Tw) - np.mean(Tz) * np.mean(Tw)
        s4_cov.append(2.0 * (z - w) ** 4 * cov)
    s4_real = np.array([v.real for v in s4_cov], dtype=float)
    s = np.array(separations, dtype=float)
    # Extrapolate s^4 <TT> -> c/2 ... actually 2 s^4 <TT> -> c, in s^2.
    design = np.vstack([np.ones_like(s), s ** 2, s ** 4]).T
    coef, *_ = np.linalg.lstsq(design, s4_real, rcond=None)
    c_extracted = float(coef[0])
    c_exact = su_central_charge(2, k)
    return {
        "k": k,
        "c_extracted": c_extracted,
        "c_exact": c_exact,
        "abs_error": abs(c_extracted - c_exact),
        "rel_error": abs(c_extracted - c_exact) / abs(c_exact),
        "method": "numerical_TT_current_bilinear",
        "s4_cov_real": s4_real.tolist(),
        "separations": list(separations),
        "note": "current-bilinear estimate; omits the Wakimoto boson background-charge improvement term, so it is approximate for k != 2",
    }
