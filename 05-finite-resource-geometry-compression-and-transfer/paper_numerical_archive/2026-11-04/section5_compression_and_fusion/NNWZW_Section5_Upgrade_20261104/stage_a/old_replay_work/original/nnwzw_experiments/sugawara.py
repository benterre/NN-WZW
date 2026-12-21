"""SU(2) Sugawara composite readout utilities.

The stress tensor here is not a primitive field.  It is the composite readout
formed after the affine currents have been solved from the local Wakimoto
dictionary and tested in the empirical affine-closure layer.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any

import numpy as np


def su2_sugawara_central_charge(k: int | float) -> float:
    """Return the SU(2)_k Sugawara central charge ``c = 3k/(k+2)``."""

    k_float = float(k)
    return 3.0 * k_float / (k_float + 2.0)


def su2_sugawara_readout_spec(k: int | float) -> dict[str, Any]:
    """Return a structured specification of the SU(2) Sugawara readout.

    The affine-current convention is the same one used by the empirical affine
    closure layer:

        J+ = beta
        J3 = -:gamma beta: + i sqrt((k+2)/2) dphi
        J- = -:gamma^2 beta: + i sqrt(2(k+2)) :gamma dphi: + k dgamma

    The Sugawara tensor is

        T = 1/(k+2) [ :J3 J3: + 1/2(:J+ J-: + :J- J+:) ].
    """

    k_float = float(k)
    K = k_float + 2.0
    return {
        "algebra": "su2",
        "level": k_float,
        "shifted_level": K,
        "denominator": K,
        "central_charge": su2_sugawara_central_charge(k_float),
        "current_convention": {
            "J+": "beta",
            "J3": "-:gamma beta: + i sqrt((k+2)/2) dphi",
            "J-": "-:gamma^2 beta: + i sqrt(2(k+2)) :gamma dphi: + k dgamma",
        },
        "normal_ordering": "diagonal covariance subtraction",
        "terms": [
            {"coefficient": 1.0 / K, "expression": ":J3 J3:"},
            {"coefficient": 0.5 / K, "expression": ":J+ J-:"},
            {"coefficient": 0.5 / K, "expression": ":J- J+:"},
        ],
    }


def su2_sugawara_denominator(k: int | float, control: str = "none") -> float:
    """Return the denominator used by a Sugawara sensitivity/control variant."""

    k_float = float(k)
    if control == "wrong_sugawara_denominator":
        return k_float + 1.0
    return k_float + 2.0


def su2_sugawara_ladder_weights(control: str = "none") -> tuple[float, float]:
    """Return weights for ``:J+J-:`` and ``:J-J+:`` in the ladder part."""

    if control == "omit_ladder_symmetrization":
        return 1.0, 0.0
    return 0.5, 0.5


def su2_current_monomial_terms(
    k: int | float,
    control: str = "none",
) -> dict[str, list[tuple[complex, tuple[str, ...]]]]:
    """Solved affine-current monomial terms in Wakimoto primitives."""

    k_float = float(k)
    K = k_float + 2.0
    j3_dphi = 1j * np.sqrt(K / 2.0)
    jm_dgamma = k_float + 0.0j
    if control in {"wrong_dphi_coefficient", "wrong_current_coefficients"}:
        j3_dphi = 1j * np.sqrt(k_float / 2.0)
    if control in {"wrong_dgamma_coefficient", "wrong_current_coefficients"}:
        jm_dgamma = k_float + 1.0 + 0.0j
    return {
        "+": [(1.0 + 0.0j, ("beta",))],
        "3": [
            (-1.0 + 0.0j, ("gamma", "beta")),
            (j3_dphi, ("dphi",)),
        ],
        "-": [
            (-1.0 + 0.0j, ("gamma", "gamma", "beta")),
            (1j * np.sqrt(2.0 * K), ("gamma", "dphi")),
            (jm_dgamma, ("dgamma",)),
        ],
    }


def su2_sugawara_monomial_terms(k: int | float, control: str = "none") -> list[tuple[complex, tuple[str, ...]]]:
    """Expand the Sugawara readout into normal-ordered primitive monomials."""

    denominator = su2_sugawara_denominator(k, control)
    ladder_plus, ladder_minus = su2_sugawara_ladder_weights(control)
    currents = su2_current_monomial_terms(k, control=control)
    current_pairs = [
        (1.0, "3", "3"),
        (ladder_plus, "+", "-"),
        (ladder_minus, "-", "+"),
    ]
    terms: list[tuple[complex, tuple[str, ...]]] = []
    for pair_weight, left, right in current_pairs:
        for coeff_left, fields_left in currents[left]:
            for coeff_right, fields_right in currents[right]:
                coeff = (pair_weight / denominator) * coeff_left * coeff_right
                terms.append((complex(coeff), tuple(fields_left + fields_right)))
    return terms


def covariance_entry_from_primitive_coefficients(
    field_a: str,
    point_a: int,
    field_b: str,
    point_b: int,
    locations: np.ndarray,
    primitive_coefficients: dict[str, complex],
    raw_covariance: np.ndarray | None = None,
    allow_same_point: bool = False,
) -> complex:
    """Typed finite-feature covariance entry for primitive Wakimoto fields."""

    if point_a == point_b:
        if not allow_same_point or raw_covariance is None:
            return 0.0 + 0.0j
        n_points = len(locations)
        offset = {"beta": 0, "gamma": 1, "dgamma": 2, "dphi": 3}
        return complex(raw_covariance[offset[field_a] * n_points + point_a, offset[field_b] * n_points + point_b])

    sep = locations[point_a] - locations[point_b]
    if field_a == "beta" and field_b == "gamma":
        return primitive_coefficients["beta_gamma"] / sep
    if field_a == "gamma" and field_b == "beta":
        return primitive_coefficients["gamma_beta"] / sep
    if field_a == "beta" and field_b == "dgamma":
        return primitive_coefficients["beta_dgamma"] / sep**2
    if field_a == "dgamma" and field_b == "beta":
        return primitive_coefficients["dgamma_beta"] / sep**2
    if field_a == "dphi" and field_b == "dphi":
        return primitive_coefficients["dphi_dphi"] / sep**2
    return 0.0 + 0.0j


def _canonical_factors(factors: tuple[tuple[str, int], ...]) -> tuple[tuple[str, int], ...]:
    return tuple(sorted(factors, key=lambda item: (item[1], item[0])))


def wick_matching_sum(
    factors: tuple[tuple[str, int], ...],
    locations: np.ndarray,
    primitive_coefficients: dict[str, complex],
    raw_covariance: np.ndarray | None = None,
    allow_same_point: bool = False,
) -> complex:
    """Bosonic Wick matching sum for primitive factors."""

    factors = _canonical_factors(tuple(factors))

    @lru_cache(maxsize=None)
    def rec(state: tuple[tuple[str, int], ...]) -> complex:
        if not state:
            return 1.0 + 0.0j
        if len(state) % 2:
            return 0.0 + 0.0j
        head = state[0]
        rest = state[1:]
        total = 0.0 + 0.0j
        for idx, partner in enumerate(rest):
            contraction = covariance_entry_from_primitive_coefficients(
                head[0],
                head[1],
                partner[0],
                partner[1],
                locations,
                primitive_coefficients,
                raw_covariance=raw_covariance,
                allow_same_point=allow_same_point,
            )
            if abs(contraction) < 1.0e-30:
                continue
            remaining = rest[:idx] + rest[idx + 1:]
            total += contraction * rec(_canonical_factors(remaining))
        return total

    return rec(factors)


def sugawara_wick_correlator(
    locations: np.ndarray,
    point_indices: tuple[int, ...],
    k: int | float,
    primitive_coefficients: dict[str, complex],
    control: str = "none",
    raw_covariance: np.ndarray | None = None,
    allow_same_point: bool = False,
) -> complex:
    """Evaluate ``<T(point_1)...T(point_n)>`` by empirical primitive Wick rules."""

    terms = su2_sugawara_monomial_terms(k, control=control)
    total = 0.0 + 0.0j

    def walk(pos: int, coeff: complex, factors: list[tuple[str, int]]) -> None:
        nonlocal total
        if pos == len(point_indices):
            total += coeff * wick_matching_sum(
                tuple(factors),
                np.asarray(locations, dtype=complex),
                primitive_coefficients,
                raw_covariance=raw_covariance,
                allow_same_point=allow_same_point,
            )
            return
        point = point_indices[pos]
        for term_coeff, fields in terms:
            walk(pos + 1, coeff * term_coeff, factors + [(field, point) for field in fields])

    walk(0, 1.0 + 0.0j, [])
    return total


def wick_operator_correlator(
    operator_terms: list[list[tuple[complex, tuple[str, ...]]]],
    point_indices: tuple[int, ...],
    locations: np.ndarray,
    primitive_coefficients: dict[str, complex],
    raw_covariance: np.ndarray | None = None,
    allow_same_point: bool = False,
) -> complex:
    """Evaluate a normal-ordered Wick correlator for arbitrary local operators.

    ``operator_terms[i]`` is the primitive-monomial expansion of the operator
    inserted at ``point_indices[i]``.
    """

    total = 0.0 + 0.0j

    def walk(pos: int, coeff: complex, factors: list[tuple[str, int]]) -> None:
        nonlocal total
        if pos == len(operator_terms):
            total += coeff * wick_matching_sum(
                tuple(factors),
                np.asarray(locations, dtype=complex),
                primitive_coefficients,
                raw_covariance=raw_covariance,
                allow_same_point=allow_same_point,
            )
            return
        point = point_indices[pos]
        for term_coeff, fields in operator_terms[pos]:
            walk(pos + 1, coeff * term_coeff, factors + [(field, point) for field in fields])

    walk(0, 1.0 + 0.0j, [])
    return total
