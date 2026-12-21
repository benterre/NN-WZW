"""Generic radial singular-kernel finite-feature targets.

The target is the chiral radial expansion of

    K_s(z,w) = 1 / (z - w)^s,    |z| > |w|,

with a two-endpoint regulator

    K_{s;u,v}(z,w) = u^(s/2)/(z-u w)^s - v^(s/2)/(z-v w)^s.

The logarithmic boson is not forced into this module: it is the formal
``s -> 0`` primitive whose derivatives produce the ``s=2`` current kernel.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np


def pochhammer(a: float, m: int) -> float:
    """Return the rising Pochhammer symbol ``(a)_m``."""

    if m < 0:
        raise ValueError("m must be nonnegative")
    if m == 0:
        return 1.0
    return float(math.exp(math.lgamma(float(a) + m) - math.lgamma(float(a))))


def _binomial_coeff(s: float, m: int) -> float:
    return float(math.exp(math.lgamma(float(s) + m) - math.lgamma(float(s)) - math.lgamma(m + 1.0)))


def radial_weight(s: float, m: int, u: float, v: float) -> float:
    """Coefficient weight for the regulated radial expansion."""

    if m < 0:
        raise ValueError("m must be nonnegative")
    if not (0.0 <= v < u < 1.0):
        raise ValueError("expected 0 <= v < u < 1")
    return _binomial_coeff(s, m) * (u ** (m + 0.5 * s) - v ** (m + 0.5 * s))


def radial_Z(s: float, u: float, v: float, m_max: int | None = None) -> float:
    """Normalization of the radial sampling weights."""

    if m_max is None:
        return float(u ** (0.5 * s) / (1.0 - u) ** s - v ** (0.5 * s) / (1.0 - v) ** s)
    weights = [radial_weight(s, m, u, v) for m in range(int(m_max) + 1)]
    return float(np.sum(weights))


def radial_probabilities(s: float, u: float, v: float, m_max: int) -> np.ndarray:
    """Truncated probability vector for modes ``m=0..m_max``."""

    weights = np.asarray([radial_weight(s, m, u, v) for m in range(int(m_max) + 1)], dtype=float)
    total = float(np.sum(weights))
    if not np.isfinite(total) or total <= 0.0:
        raise ValueError("invalid radial weight normalization")
    return weights / total


def sample_radial_modes(
    rng: Any,
    s: float,
    u: float,
    v: float,
    n_features: int,
    m_max: int,
) -> np.ndarray:
    """Sample radial modes from the truncated coefficient distribution."""

    generator = rng if isinstance(rng, np.random.Generator) else np.random.default_rng(rng)
    probs = radial_probabilities(s, u, v, m_max)
    return generator.choice(np.arange(int(m_max) + 1, dtype=int), size=int(n_features), p=probs)


def K_s_target(z: complex, w: complex, s: float, u: float, v: float) -> complex:
    """Exact two-endpoint regulated singular kernel."""

    zc = complex(z)
    wc = complex(w)
    return u ** (0.5 * s) / (zc - u * wc) ** s - v ** (0.5 * s) / (zc - v * wc) ** s


def K_s_empirical(
    z: complex,
    w: complex,
    modes: np.ndarray,
    s: float,
    u: float,
    v: float,
    m_max: int,
) -> complex:
    """Finite-feature radial estimator.

    The Pochhammer/binomial factor is included in the mode sampling
    distribution, so the estimator is ``Z * mean(z^-s * (w/z)^m)``.
    """

    zc = complex(z)
    wc = complex(w)
    mode_arr = np.asarray(modes, dtype=int)
    z_norm = zc ** (-s)
    ratio = wc / zc
    return complex(radial_Z(s, u, v, m_max) * np.mean(z_norm * ratio ** mode_arr))
