"""Exact Wick/free-field reference for SU(2)_k Wakimoto currents.

This module computes ``<J^a(z1) J^b(z2) J^c(z3)>`` exactly by explicit
free-field contraction rules, not by finite neural sampling. It defines the
*reference target* used by the connected three-current validation ladder.

The Wakimoto currents are

    J^+ = beta
    J^3 = -:gamma beta: + i sqrt(K/2) dphi
    J^- = -:gamma^2 beta: + i sqrt(2K) gamma dphi + k dgamma

with ``K = k + 2`` (the shifted level used throughout the suite). The ideal
singular contraction rules match :mod:`nnwzw_experiments.kernels`:

    <beta(z) gamma(w)>   = +1 / (z - w)
    <gamma(z) beta(w)>   = -1 / (z - w)
    <beta(z) dgamma(w)>  = +1 / (z - w)^2
    <dgamma(z) beta(w)>  = +1 / (z - w)^2
    <dphi(z) dphi(w)>    = -1 / (z - w)^2

All other pair contractions vanish. Within a single normal-ordered current the
fields are not self-contracted; only contractions between currents at distinct
points contribute, so every contracted pair joins two different point indices.
"""

from __future__ import annotations

import numpy as np


# A "factor" is (field_type, point_index). field_type in
# {"beta", "gamma", "dgamma", "dphi"}; point_index selects z[point_index].
Factor = tuple[str, int]


def current_terms(label: str, k: int) -> list[tuple[complex, list[str]]]:
    """Return the Wakimoto current as a list of (coefficient, [field types]).

    Each entry is one normal-ordered monomial in the free fields. ``label`` is
    one of ``"3"``, ``"+"``, ``"-"``.
    """

    K = float(k) + 2.0
    if label == "+":
        return [(1.0 + 0.0j, ["beta"])]
    if label == "3":
        return [
            (-1.0 + 0.0j, ["gamma", "beta"]),
            (1j * np.sqrt(K / 2.0), ["dphi"]),
        ]
    if label == "-":
        return [
            (-1.0 + 0.0j, ["gamma", "gamma", "beta"]),
            (1j * np.sqrt(2.0 * K), ["gamma", "dphi"]),
            (float(k) + 0.0j, ["dgamma"]),
        ]
    raise ValueError(f"unknown SU(2) current label: {label}")


def pair_contraction(factor_a: Factor, factor_b: Factor, z: np.ndarray) -> complex:
    """Two-point contraction of two free-field factors at distinct points."""

    type_a, point_a = factor_a
    type_b, point_b = factor_b
    if point_a == point_b:
        # Normal ordering removes same-current self-contractions.
        return 0.0 + 0.0j
    za = z[point_a]
    zb = z[point_b]
    sep = za - zb
    if type_a == "beta" and type_b == "gamma":
        return 1.0 / sep
    if type_a == "gamma" and type_b == "beta":
        return -1.0 / sep
    if type_a == "beta" and type_b == "dgamma":
        return 1.0 / sep ** 2
    if type_a == "dgamma" and type_b == "beta":
        return 1.0 / sep ** 2
    if type_a == "dphi" and type_b == "dphi":
        return -1.0 / sep ** 2
    return 0.0 + 0.0j


def _perfect_matching_sum(factors: list[Factor], z: np.ndarray) -> complex:
    """Sum over perfect matchings of bosonic free fields (Wick's theorem).

    The beta-gamma ghosts and the boson dphi are bosonic, so reordering
    introduces no signs; the antisymmetry lives entirely in the ordered pair
    contraction values. Pairs joining the same point index contract to zero.
    """

    if len(factors) == 0:
        return 1.0 + 0.0j
    if len(factors) % 2 == 1:
        return 0.0 + 0.0j
    head = factors[0]
    rest = factors[1:]
    total = 0.0 + 0.0j
    for idx in range(len(rest)):
        partner = rest[idx]
        value = pair_contraction(head, partner, z)
        if value == 0.0:
            continue
        remaining = rest[:idx] + rest[idx + 1:]
        total += value * _perfect_matching_sum(remaining, z)
    return total


def wick_three_current_correlator(
    component: tuple[str, str, str],
    z: np.ndarray,
    k: int,
) -> complex:
    """Exact ``<J^a(z1) J^b(z2) J^c(z3)>`` by explicit Wick contraction."""

    z = np.asarray(z, dtype=complex)
    a, b, c = component
    total = 0.0 + 0.0j
    for coeff_a, types_a in current_terms(a, k):
        for coeff_b, types_b in current_terms(b, k):
            for coeff_c, types_c in current_terms(c, k):
                factors: list[Factor] = []
                factors.extend((t, 0) for t in types_a)
                factors.extend((t, 1) for t in types_b)
                factors.extend((t, 2) for t in types_c)
                contraction = _perfect_matching_sum(factors, z)
                if contraction == 0.0:
                    continue
                total += coeff_a * coeff_b * coeff_c * contraction
    return total


def coordinate_prefactor(z: np.ndarray) -> complex:
    """``z12 z23 z31`` for the three insertion points."""

    z = np.asarray(z, dtype=complex)
    z12 = z[0] - z[1]
    z23 = z[1] - z[2]
    z31 = z[2] - z[0]
    return z12 * z23 * z31


def wick_scaled_amplitude(
    component: tuple[str, str, str],
    z: np.ndarray,
    k: int,
) -> complex:
    """``A^{abc} = z12 z23 z31 <J^a J^b J^c>`` (coordinate-independent target)."""

    return coordinate_prefactor(z) * wick_three_current_correlator(component, z, k)


def su2_cartan_weyl_fabc(component: tuple[str, str, str]) -> float:
    """Antisymmetric metric-raised structure constant, ``f^{3+-} = 1``."""

    base = ("3", "+", "-")
    if sorted(component) != sorted(base):
        return 0.0
    perm = [base.index(x) for x in component]
    inversions = sum(
        1 for i in range(3) for j in range(i + 1, 3) if perm[i] > perm[j]
    )
    return -1.0 if inversions % 2 else 1.0


def cartan_weyl_target_guess(component: tuple[str, str, str], k: int) -> complex:
    """The guessed affine target ``-k f^{abc}_{CW}``."""

    return -float(k) * su2_cartan_weyl_fabc(component) + 0.0j
