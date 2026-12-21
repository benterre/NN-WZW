#!/usr/bin/env python3
"""Blind, family-agnostic isomorphism solver for finite based fusion rings.

The solver only sees arrays and label colors.  It does not import or inspect
family/rank/level metadata and therefore can be used for blind calibration.
"""

from __future__ import annotations

import hashlib
import itertools
import json
from dataclasses import asdict, dataclass
from typing import Any, Sequence

import numpy as np


def _digest(value: Any) -> str:
    blob = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(blob).hexdigest()[:24]


def _rounded(x: float, digits: int = 8) -> float:
    y = round(float(x), digits)
    return 0.0 if abs(y) < 10 ** (-digits) else y


def characteristic_polynomial(matrix: np.ndarray, digits: int = 5) -> tuple[float, ...]:
    """Tolerance-aware characteristic polynomial, highest power first."""
    coeff = np.real_if_close(np.poly(np.asarray(matrix, dtype=float))).real
    out: list[float] = []
    for value in coeff:
        nearest = round(float(value))
        if abs(float(value) - nearest) <= 10 ** (-(digits - 2)):
            out.append(float(nearest))
        else:
            out.append(_rounded(float(value), digits))
    return tuple(out)


def conjugation_from_tensor(tensor: np.ndarray, vacuum: int = 0) -> tuple[int, ...]:
    """Recover dual labels from N[a,b,vacuum] = delta[b,conj(a)]."""
    N = np.asarray(tensor)
    out: list[int] = []
    for a in range(N.shape[0]):
        hits = np.flatnonzero(N[a, :, vacuum] == 1)
        if len(hits) != 1 or np.count_nonzero(N[a, :, vacuum]) != 1:
            raise ValueError(f"fusion tensor does not determine unique conjugate for label {a}")
        out.append(int(hits[0]))
    if any(out[out[a]] != a for a in range(len(out))):
        raise ValueError("recovered conjugation is not involutive")
    return tuple(out)


def label_spectral_colors(tensor: np.ndarray) -> tuple[tuple[Any, ...], ...]:
    """Per-label colors made from permutation-invariant matrix data."""
    N = np.asarray(tensor)
    colors = []
    for a in range(N.shape[0]):
        M = N[a]
        colors.append(
            (
                characteristic_polynomial(M),
                _rounded(np.trace(M)),
                _rounded(np.vdot(M, M).real),
                int(np.count_nonzero(M)),
                _rounded(np.max(np.abs(M))),
                _rounded(np.sum(M)),
            )
        )
    return tuple(colors)


def _validate_inputs(
    tensor: np.ndarray,
    quantum_dimensions: Sequence[float],
    conjugation: Sequence[int],
    vacuum: int,
    *,
    allow_nonintegral: bool,
    require_vacuum_identity: bool,
) -> np.ndarray:
    N = np.asarray(tensor)
    if N.ndim != 3 or len(set(N.shape)) != 1:
        raise ValueError("fusion tensor must be cubic")
    if not allow_nonintegral and not np.allclose(N, np.rint(N), atol=1e-9):
        raise ValueError("fusion tensor must be integral")
    N = N.astype(float) if allow_nonintegral else np.rint(N).astype(np.int64)
    n = N.shape[0]
    if not 0 <= vacuum < n:
        raise ValueError("vacuum index out of range")
    if len(quantum_dimensions) != n or len(conjugation) != n:
        raise ValueError("color arrays have wrong length")
    if np.min(N) < -1e-9:
        raise ValueError("fusion tensor has negative entries")
    if require_vacuum_identity and np.max(np.abs(N[vacuum] - np.eye(n))) > 1e-9:
        raise ValueError("vacuum is not a fusion identity")
    return N


def _joint_refinement(
    left: np.ndarray,
    right: np.ndarray,
    left_qdims: Sequence[float],
    right_qdims: Sequence[float],
    left_conj: Sequence[int],
    right_conj: Sequence[int],
    left_vacuum: int,
    right_vacuum: int,
) -> tuple[list[str], list[str]]:
    """Joint color refinement; shared hashes make colors cross-ring comparable."""

    def initial(N, qdims, conj, vacuum):
        spectral = label_spectral_colors(N)
        return [
            _digest(
                (
                    "vac" if a == vacuum else "nonvac",
                    _rounded(qdims[a]),
                    conj[a] == a,
                    spectral[a],
                    tuple(sorted(_rounded(x) for x in N[a].ravel())),
                )
            )
            for a in range(N.shape[0])
        ]

    lc = initial(left, left_qdims, left_conj, left_vacuum)
    rc = initial(right, right_qdims, right_conj, right_vacuum)
    for _ in range(max(left.shape[0], 1)):
        def refine(N, colors, conj):
            result = []
            for a in range(N.shape[0]):
                interactions = sorted(
                    (colors[b], colors[c], _rounded(N[a, b, c]))
                    for b in range(N.shape[0])
                    for c in range(N.shape[0])
                    if N[a, b, c] != 0
                )
                result.append(_digest((colors[a], colors[conj[a]], interactions)))
            return result

        new_l = refine(left, lc, left_conj)
        new_r = refine(right, rc, right_conj)
        if new_l == lc and new_r == rc:
            break
        lc, rc = new_l, new_r
    return lc, rc


def tensor_residual(
    source: np.ndarray,
    target: np.ndarray,
    permutation: Sequence[int],
    *,
    tolerance: float = 1e-8,
) -> tuple[int, float]:
    """Return complete mismatch count and maximum absolute tensor residual."""
    p = np.asarray(permutation, dtype=int)
    pulled = np.asarray(target)[np.ix_(p, p, p)]
    delta = np.asarray(source) - pulled
    absolute = np.abs(delta)
    return int(np.count_nonzero(absolute > tolerance)), float(np.max(absolute, initial=0.0))


def is_fusion_automorphism(tensor: np.ndarray, permutation: Sequence[int], vacuum: int = 0) -> bool:
    p = tuple(int(x) for x in permutation)
    return (
        len(p) == len(set(p)) == np.asarray(tensor).shape[0]
        and p[vacuum] == vacuum
        and tensor_residual(tensor, tensor, p)[0] == 0
    )


@dataclass(frozen=True)
class FusionMapCertificate:
    source_dimension: int
    target_dimension: int
    vacuum_preserved: bool
    color_histograms_match: bool
    permutations: list[list[int]]
    n_maps_returned: int
    enumeration_truncated: bool
    complete_triples_checked: int
    tensor_mismatches: int
    maximum_tensor_residual: float
    qdim_maximum_residual: float
    conjugation_preserved: bool
    automorphism_group_certified: bool
    target_automorphisms: list[list[int]]
    status: str

    @property
    def passed(self) -> bool:
        return self.status in {
            "FUSION_RING_EQUIVALENCE_CERTIFIED",
            "FINITE_TENSOR_ALGEBRA_EQUIVALENCE_CERTIFIED",
        }

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _enumerate_color_preserving_maps(
    left: np.ndarray,
    right: np.ndarray,
    left_colors: Sequence[str],
    right_colors: Sequence[str],
    left_conj: Sequence[int],
    right_conj: Sequence[int],
    left_vacuum: int,
    right_vacuum: int,
    *,
    limit: int,
    tolerance: float,
) -> tuple[list[list[int]], bool]:
    n = left.shape[0]
    domains = {
        a: [b for b in range(n) if right_colors[b] == left_colors[a]]
        for a in range(n)
    }
    if right_vacuum not in domains[left_vacuum]:
        return [], False
    domains[left_vacuum] = [right_vacuum]
    mapping = [-1] * n
    inverse = [-1] * n
    mapping[left_vacuum] = right_vacuum
    inverse[right_vacuum] = left_vacuum
    solutions: list[list[int]] = []
    truncated = False

    def consistent(a: int, ma: int) -> bool:
        ca = left_conj[a]
        if mapping[ca] >= 0 and mapping[ca] != right_conj[ma]:
            return False
        if inverse[right_conj[ma]] >= 0 and inverse[right_conj[ma]] != ca:
            return False
        assigned = [x for x, y in enumerate(mapping) if y >= 0 and x != a]
        trial = assigned + [a]
        for x, y, z in itertools.product(trial, repeat=3):
            mx = ma if x == a else mapping[x]
            my = ma if y == a else mapping[y]
            mz = ma if z == a else mapping[z]
            if abs(float(left[x, y, z]) - float(right[mx, my, mz])) > tolerance:
                return False
        return True

    def search() -> None:
        nonlocal truncated
        if truncated:
            return
        if all(x >= 0 for x in mapping):
            mismatch, _ = tensor_residual(left, right, mapping, tolerance=tolerance)
            if mismatch == 0:
                solutions.append(list(mapping))
                if len(solutions) > limit:
                    truncated = True
            return
        unassigned = [a for a in range(n) if mapping[a] < 0]
        a = min(
            unassigned,
            key=lambda x: (
                sum(inverse[b] < 0 for b in domains[x]),
                x,
            ),
        )
        for ma in domains[a]:
            if inverse[ma] >= 0 or not consistent(a, ma):
                continue
            mapping[a] = ma
            inverse[ma] = a
            search()
            inverse[ma] = -1
            mapping[a] = -1
            if truncated:
                return

    search()
    return solutions[:limit], truncated


def recover_fusion_maps(
    source_tensor: np.ndarray,
    target_tensor: np.ndarray,
    source_quantum_dimensions: Sequence[float],
    target_quantum_dimensions: Sequence[float],
    *,
    source_vacuum: int = 0,
    target_vacuum: int = 0,
    source_conjugation: Sequence[int] | None = None,
    target_conjugation: Sequence[int] | None = None,
    max_maps: int = 256,
    certify_automorphisms: bool = True,
    allow_nonintegral: bool = False,
    require_vacuum_identity: bool = True,
    tolerance: float = 1e-8,
) -> FusionMapCertificate:
    """Recover all color-compatible maps up to ``max_maps``.

    Family names and known level-rank formulas are deliberately absent from
    this interface.
    """
    if np.asarray(source_tensor).shape != np.asarray(target_tensor).shape:
        return FusionMapCertificate(
            int(np.asarray(source_tensor).shape[0]),
            int(np.asarray(target_tensor).shape[0]),
            False,
            False,
            [],
            0,
            False,
            0,
            0,
            0,
            float("inf"),
            False,
            False,
            [],
            "NO_MAP_DIMENSION_MISMATCH",
        )
    if source_conjugation is None:
        source_conjugation = conjugation_from_tensor(source_tensor, source_vacuum)
    if target_conjugation is None:
        target_conjugation = conjugation_from_tensor(target_tensor, target_vacuum)
    left = _validate_inputs(
        source_tensor,
        source_quantum_dimensions,
        source_conjugation,
        source_vacuum,
        allow_nonintegral=allow_nonintegral,
        require_vacuum_identity=require_vacuum_identity,
    )
    right = _validate_inputs(
        target_tensor,
        target_quantum_dimensions,
        target_conjugation,
        target_vacuum,
        allow_nonintegral=allow_nonintegral,
        require_vacuum_identity=require_vacuum_identity,
    )
    lc, rc = _joint_refinement(
        left,
        right,
        source_quantum_dimensions,
        target_quantum_dimensions,
        source_conjugation,
        target_conjugation,
        source_vacuum,
        target_vacuum,
    )
    hist_match = sorted(lc) == sorted(rc)
    maps: list[list[int]] = []
    truncated = False
    if hist_match:
        maps, truncated = _enumerate_color_preserving_maps(
            left,
            right,
            lc,
            rc,
            source_conjugation,
            target_conjugation,
            source_vacuum,
            target_vacuum,
            limit=max_maps,
            tolerance=tolerance,
        )
    target_autos: list[list[int]] = []
    auto_truncated = False
    if maps and certify_automorphisms:
        tc_l, tc_r = _joint_refinement(
            right,
            right,
            target_quantum_dimensions,
            target_quantum_dimensions,
            target_conjugation,
            target_conjugation,
            target_vacuum,
            target_vacuum,
        )
        target_autos, auto_truncated = _enumerate_color_preserving_maps(
            right,
            right,
            tc_l,
            tc_r,
            target_conjugation,
            target_conjugation,
            target_vacuum,
            target_vacuum,
            limit=max_maps,
            tolerance=tolerance,
        )
    if maps:
        mismatches, residual = tensor_residual(
            left, right, maps[0], tolerance=tolerance
        )
        qdim_residual = float(
            np.max(
                np.abs(
                    np.asarray(source_quantum_dimensions)
                    - np.asarray(target_quantum_dimensions)[np.asarray(maps[0])]
                )
            )
        )
        conjugation_ok = all(
            maps[0][source_conjugation[a]] == target_conjugation[maps[0][a]]
            for a in range(left.shape[0])
        )
    else:
        mismatches, residual, qdim_residual, conjugation_ok = 0, 0, float("inf"), False
    automorphism_certified = bool(
        maps
        and not truncated
        and not auto_truncated
        and all(is_fusion_automorphism(right, p, target_vacuum) for p in target_autos)
    )
    if maps and not truncated and automorphism_certified:
        status = (
            "FUSION_RING_EQUIVALENCE_CERTIFIED"
            if (not allow_nonintegral and require_vacuum_identity)
            else "FINITE_TENSOR_ALGEBRA_EQUIVALENCE_CERTIFIED"
        )
    elif maps:
        status = "MAP_RECOVERY_UNDERDETERMINED_BEYOND_CERTIFIED_AUTOMORPHISM_GROUP"
    else:
        status = "NO_EXPLICIT_FUSION_MAP"
    return FusionMapCertificate(
        source_dimension=left.shape[0],
        target_dimension=right.shape[0],
        vacuum_preserved=bool(maps and maps[0][source_vacuum] == target_vacuum),
        color_histograms_match=hist_match,
        permutations=maps,
        n_maps_returned=len(maps),
        enumeration_truncated=truncated or auto_truncated,
        complete_triples_checked=left.shape[0] ** 3 if maps else 0,
        tensor_mismatches=mismatches,
        maximum_tensor_residual=residual,
        qdim_maximum_residual=qdim_residual,
        conjugation_preserved=conjugation_ok,
        automorphism_group_certified=automorphism_certified,
        target_automorphisms=target_autos,
        status=status,
    )


__all__ = [
    "FusionMapCertificate",
    "characteristic_polynomial",
    "conjugation_from_tensor",
    "is_fusion_automorphism",
    "label_spectral_colors",
    "recover_fusion_maps",
    "tensor_residual",
]
