"""Offset-grid utilities for SU(2) Sugawara TT Laurent extraction."""

from __future__ import annotations

import numpy as np

from nnwzw_experiments.experiments.run_su2_affine_empirical_closure import OFFSETS


TT_OFFSET_GRIDS: dict[str, np.ndarray] = {
    "six_default": np.asarray(OFFSETS, dtype=complex),
    "ten_balanced": np.array([
        0.055,
        0.070,
        0.085,
        0.100,
        0.115,
        0.130,
        0.145,
        0.160,
        0.175,
        0.190,
    ], dtype=complex),
    "twelve_balanced": np.array([
        0.045,
        0.058,
        0.071,
        0.084,
        0.097,
        0.110,
        0.123,
        0.136,
        0.149,
        0.162,
        0.175,
        0.188,
    ], dtype=complex),
    "sixteen_balanced": np.array([
        0.040,
        0.050,
        0.060,
        0.070,
        0.080,
        0.090,
        0.100,
        0.110,
        0.120,
        0.130,
        0.140,
        0.150,
        0.160,
        0.170,
        0.180,
        0.190,
    ], dtype=complex),
    "twelve_geometric": np.geomspace(0.045, 0.188, 12).astype(complex),
    "sixteen_geometric": np.geomspace(0.040, 0.190, 16).astype(complex),
}


def grid_names() -> list[str]:
    """Return supported TT offset-grid names."""
    return list(TT_OFFSET_GRIDS.keys())


def get_tt_offsets(grid: str, angle: float = 0.0) -> np.ndarray:
    """Return offsets for a named grid.

    The optional angle rotates all offsets by ``exp(i*angle)`` so future
    contour-style tests can sample complex angular rays while preserving the
    same radial envelope.
    """
    if grid not in TT_OFFSET_GRIDS:
        raise ValueError(f"unknown TT offset grid: {grid}")
    base = np.asarray(TT_OFFSET_GRIDS[grid], dtype=complex)
    if abs(angle) < 1.0e-15:
        return np.array(base, copy=True)
    phase = np.exp(1j * float(angle))
    return np.array(base * phase, copy=True)
