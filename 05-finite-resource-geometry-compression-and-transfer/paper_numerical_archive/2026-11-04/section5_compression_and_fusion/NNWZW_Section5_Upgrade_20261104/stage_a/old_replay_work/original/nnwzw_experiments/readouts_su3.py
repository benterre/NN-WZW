"""SU(3)_k positive-sector readout data and singular jets."""

from __future__ import annotations

import numpy as np


CARTAN_MATRIX = np.array([[2.0, -1.0], [-1.0, 2.0]])
ROOTS = {
    "1": np.array([2.0, -1.0]),
    "2": np.array([-1.0, 2.0]),
    "12": np.array([1.0, 1.0]),
}
POSITIVE_ROOTS = ("1", "2", "12")


def deterministic_root_values(seed: int) -> dict[str, complex]:
    """Stable nonzero root-field placeholders for coefficient tests."""

    rng = np.random.default_rng(seed)
    values = {}
    for root in POSITIVE_ROOTS:
        z = rng.normal() + 1j * rng.normal()
        values[root] = z / (abs(z) + 1.0e-12)
    return values


def su3_expected_hh_coefficients(k: int) -> np.ndarray:
    """Double-pole coefficients in H^i H^j."""

    return k * CARTAN_MATRIX


def su3_expected_he_coefficients(root_values: dict[str, complex]) -> dict[tuple[int, str], complex]:
    """Simple-pole coefficients in H^i E^alpha."""

    coeffs: dict[tuple[int, str], complex] = {}
    for root, alpha in ROOTS.items():
        for i in range(2):
            coeffs[(i, root)] = alpha[i] * root_values[root]
    return coeffs
