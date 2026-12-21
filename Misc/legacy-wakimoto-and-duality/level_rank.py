"""Exact affine-WZW validation and bounded level-rank discovery tools.

This module complements the random-feature estimators in ``Wakimoto_claude.py``.
The latter measure vacuum/current correlators; this module computes the finite,
representation-resolved rational data needed to test level-rank duality:
integrable weights, Kac-Peterson modular matrices, Verlinde fusion, simple-current
orbits, conformal-embedding branching matrices, and fusion-closed subsectors.

Long roots have squared length two throughout.  All numerical identities retain
their unrounded residuals and are validated before fusion coefficients are cast
to integers.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
from itertools import product
import json
import math
import os
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp

from Wakimoto_claude import SimpleLieAlgebra


Label = Tuple[int, ...]


def _complex_residual(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.max(np.abs(np.asarray(a) - np.asarray(b))))


def _jsonify(value):
    """Convert NumPy-rich result structures to deterministic JSON values."""
    if isinstance(value, np.ndarray):
        if np.iscomplexobj(value):
            return {"real": value.real.tolist(), "imag": value.imag.tolist()}
        return value.tolist()
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.complexfloating, complex)):
        return {"real": float(np.real(value)), "imag": float(np.imag(value))}
    if isinstance(value, tuple):
        return [_jsonify(v) for v in value]
    if isinstance(value, list):
        return [_jsonify(v) for v in value]
    if isinstance(value, dict):
        return {str(k): _jsonify(v) for k, v in value.items()}
    return value


def _save_json(path: os.PathLike, payload: Mapping) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_jsonify(dict(payload)), indent=2, sort_keys=True),
                    encoding="utf-8")
    return path


def _save_figure_pair(fig, stem: os.PathLike) -> Tuple[Path, Path]:
    stem = Path(stem)
    stem.parent.mkdir(parents=True, exist_ok=True)
    pdf = stem.with_suffix(".pdf")
    jpg = stem.with_suffix(".jpg")
    fig.savefig(pdf, bbox_inches="tight")
    fig.savefig(jpg, dpi=300, bbox_inches="tight")
    return pdf, jpg


def _integer_compositions_bounded(comarks: Sequence[int], level: int) -> List[Label]:
    """All non-negative Dynkin labels with dot(comarks, label) <= level."""
    comarks = tuple(int(x) for x in comarks)
    out: List[Label] = []

    def visit(i: int, remaining: int, prefix: Tuple[int, ...]):
        if i == len(comarks):
            out.append(prefix)
            return
        mark = comarks[i]
        for value in range(remaining // mark + 1):
            visit(i + 1, remaining - mark * value, prefix + (value,))

    visit(0, int(level), ())
    return sorted(out, key=lambda x: (sum(x), x))


def _matrix_key(matrix: np.ndarray, decimals: int = 10) -> bytes:
    rounded = np.round(matrix, decimals=decimals)
    rounded[np.abs(rounded) < 10 ** (-decimals)] = 0.0
    return rounded.tobytes()


def generate_weyl_group(simple_roots: np.ndarray,
                        max_order: int = 100_000) -> Tuple[np.ndarray, np.ndarray]:
    """Generate a finite Weyl group as orthogonal reflection matrices.

    The routine is intended for low-rank validation.  It refuses unexpectedly
    large groups instead of silently consuming unbounded memory.
    """
    simple_roots = np.asarray(simple_roots, dtype=float)
    rank = simple_roots.shape[1]
    identity = np.eye(rank)
    generators = [
        identity - 2.0 * np.outer(alpha, alpha) / np.dot(alpha, alpha)
        for alpha in simple_roots
    ]
    elements = [identity]
    signs = [1]
    seen = {_matrix_key(identity): 0}
    cursor = 0
    while cursor < len(elements):
        element = elements[cursor]
        sign = signs[cursor]
        cursor += 1
        for reflection in generators:
            candidate = reflection @ element
            key = _matrix_key(candidate)
            if key in seen:
                continue
            if len(elements) >= max_order:
                raise RuntimeError(
                    f"Weyl group exceeded max_order={max_order}; use a closed-form "
                    "modular matrix or raise the explicit safety cap."
                )
            seen[key] = len(elements)
            elements.append(candidate)
            signs.append(-sign)
    return np.asarray(elements), np.asarray(signs, dtype=int)


@dataclass(frozen=True)
class ModularValidation:
    symmetry: float
    unitarity: float
    charge_conjugation: float
    modular_relation: float
    fusion_rounding: float
    fusion_imaginary: float
    fusion_negative: int
    fusion_associativity: float

    @property
    def passed(self) -> bool:
        return (
            self.symmetry < 1e-9
            and self.unitarity < 1e-9
            and self.charge_conjugation < 1e-8
            and self.modular_relation < 1e-8
            and self.fusion_rounding < 1e-7
            and self.fusion_imaginary < 1e-8
            and self.fusion_negative == 0
            and self.fusion_associativity < 1e-8
        )


class AffineWZWData:
    """Exact rational data of an untwisted affine WZW theory at integer level."""

    def __init__(self, algebra: SimpleLieAlgebra, level: int,
                 max_weyl_order: int = 100_000):
        if int(level) != level or level < 1:
            raise ValueError("The compact integrable WZW level must be a positive integer")
        self.g = algebra
        self.level = int(level)
        self.rank = algebra.rank
        self.max_weyl_order = int(max_weyl_order)
        self.simple_roots = np.asarray(algebra.simple, dtype=float)
        self.simple_coroots = np.asarray(algebra.simple_covee, dtype=float)

        # Rows omega_i satisfy (omega_i, alpha_j^vee) = delta_ij.
        self.fundamental_weights = np.linalg.inv(self.simple_coroots.T)
        rho_from_weights = self.fundamental_weights.sum(axis=0)
        if not np.allclose(rho_from_weights, algebra.rho, atol=1e-8):
            raise AssertionError("Fundamental-weight and positive-root Weyl vectors disagree")
        self.rho = rho_from_weights

        self.highest_root, self.highest_root_coefficients = self._find_highest_root()
        theta2 = float(np.dot(self.highest_root, self.highest_root))
        self.comarks = np.rint(
            2.0 * self.fundamental_weights @ self.highest_root / theta2
        ).astype(int)
        if np.any(self.comarks <= 0):
            raise AssertionError(f"Invalid comarks {self.comarks.tolist()}")
        self.labels: Tuple[Label, ...] = tuple(
            _integer_compositions_bounded(self.comarks, self.level)
        )
        self.label_index = {label: i for i, label in enumerate(self.labels)}
        self.weight_vectors = np.asarray([
            np.asarray(label, dtype=float) @ self.fundamental_weights
            for label in self.labels
        ])

    def _find_highest_root(self) -> Tuple[np.ndarray, np.ndarray]:
        candidates = []
        for root in np.asarray(self.g.positive):
            if not np.isclose(np.dot(root, root), 2.0, atol=1e-8):
                continue
            coefficients = np.linalg.solve(self.simple_roots.T, root)
            coefficients = np.rint(coefficients).astype(int)
            if np.any(coefficients < 0):
                continue
            candidates.append((int(coefficients.sum()), root, coefficients))
        if not candidates:
            raise AssertionError("Could not locate a positive highest long root")
        _, root, coefficients = max(candidates, key=lambda x: x[0])
        return np.asarray(root, dtype=float), np.asarray(coefficients, dtype=int)

    @property
    def name(self) -> str:
        return f"{self.g.label()}_{self.level}"

    @cached_property
    def conformal_weights(self) -> np.ndarray:
        numerator = np.einsum(
            "ij,ij->i", self.weight_vectors, self.weight_vectors + 2.0 * self.rho
        )
        return numerator / (2.0 * (self.level + self.g.h_vee))

    @property
    def central_charge(self) -> float:
        return float(self.g.c_sugawara(self.level))

    @cached_property
    def finite_dimensions(self) -> np.ndarray:
        positive = np.asarray(self.g.positive)
        denom = positive @ self.rho
        dimensions = []
        for weight in self.weight_vectors:
            ratios = (positive @ (weight + self.rho)) / denom
            dimensions.append(float(np.prod(ratios)))
        return np.rint(dimensions).astype(int)

    @cached_property
    def weyl_group(self) -> Tuple[np.ndarray, np.ndarray]:
        return generate_weyl_group(self.simple_roots, self.max_weyl_order)

    @cached_property
    def S(self) -> np.ndarray:
        n_primary = len(self.labels)
        if n_primary == 1:
            return np.ones((1, 1), dtype=complex)
        # Large exceptional Weyl groups are unnecessary at level one.  E6_1
        # is the pointed Z3 category and E7_1 the pointed Z2 category.  These
        # closed forms are independently checked by the modular relations.
        if self.g.family == "E" and self.g.n == 6 and self.level == 1:
            omega = np.exp(2j * np.pi / 3)
            return np.array([[1, 1, 1],
                             [1, omega ** 2, omega],
                             [1, omega, omega ** 2]], dtype=complex) / math.sqrt(3)
        if self.g.family == "E" and self.g.n == 7 and self.level == 1:
            return np.array([[1, 1], [1, -1]], dtype=complex) / math.sqrt(2)
        elements, signs = self.weyl_group
        shifted = self.weight_vectors + self.rho[None, :]
        raw = np.zeros((n_primary, n_primary), dtype=complex)
        denominator = self.level + self.g.h_vee
        for element, sign in zip(elements, signs):
            transformed = shifted @ element.T
            phases = transformed @ shifted.T
            raw += sign * np.exp(-2j * np.pi * phases / denominator)
        norm = math.sqrt(float(np.sum(np.abs(raw[0]) ** 2)))
        if norm == 0:
            raise ArithmeticError("Kac-Peterson vacuum row vanished")
        matrix = raw / norm
        matrix *= np.exp(-1j * np.angle(matrix[0, 0]))
        if matrix[0, 0].real < 0:
            matrix *= -1
        return matrix

    @cached_property
    def T(self) -> np.ndarray:
        phases = np.exp(2j * np.pi * (self.conformal_weights - self.central_charge / 24.0))
        return np.diag(phases)

    @cached_property
    def quantum_dimensions(self) -> np.ndarray:
        values = self.S[:, 0] / self.S[0, 0]
        return np.real_if_close(values, tol=1000).real

    @cached_property
    def total_quantum_dimension(self) -> float:
        return float(1.0 / abs(self.S[0, 0]))

    @cached_property
    def conjugation_matrix(self) -> np.ndarray:
        candidate = self.S @ self.S
        rounded = np.rint(candidate.real).astype(int)
        rounded[np.abs(rounded) < 1] = 0
        return rounded

    @cached_property
    def conjugates(self) -> Tuple[int, ...]:
        return tuple(int(np.argmax(row)) for row in self.conjugation_matrix)

    @cached_property
    def fusion_raw(self) -> np.ndarray:
        inv_vacuum = 1.0 / self.S[0]
        return np.einsum(
            "is,js,ks,s->ijk",
            self.S, self.S, self.S.conj(), inv_vacuum,
            optimize=True,
        )

    @cached_property
    def fusion(self) -> np.ndarray:
        raw = self.fusion_raw
        integers = np.rint(raw.real).astype(int)
        residual = max(float(np.max(np.abs(raw.imag))),
                       float(np.max(np.abs(raw.real - integers))))
        if residual > 1e-7 or np.min(integers) < 0:
            raise ArithmeticError(
                f"Verlinde coefficients for {self.name} failed integer validation: "
                f"residual={residual:.3e}, minimum={np.min(integers)}"
            )
        return integers

    @cached_property
    def simple_currents(self) -> Tuple[int, ...]:
        out = []
        for i, dimension in enumerate(self.quantum_dimensions):
            if abs(dimension - 1.0) > 1e-8:
                continue
            matrix = self.fusion[i]
            if np.all(matrix.sum(axis=0) == 1) and np.all(matrix.sum(axis=1) == 1):
                out.append(i)
        return tuple(out)

    def conformal_block_dimension(self, labels: Sequence[object],
                                  genus: int = 0) -> int:
        """Dimension of a WZW conformal-block space from the Verlinde formula.

        Entries of ``labels`` may be Dynkin-label tuples or primary indices.
        The convention is the all-outgoing block on a connected genus-``g``
        curve.  In particular, a sphere block is non-zero only when the
        inserted sectors can fuse to the vacuum.
        """
        if int(genus) != genus or genus < 0:
            raise ValueError("genus must be a non-negative integer")
        indices = []
        for label in labels:
            if isinstance(label, (int, np.integer)):
                index = int(label)
                if index < 0 or index >= len(self.labels):
                    raise IndexError(f"primary index {index} is out of range")
            else:
                key = tuple(int(x) for x in label)
                index = self.label_index[key]
            indices.append(index)

        # dim V_g(lambda_1,...,lambda_n)
        # = sum_s S_{0s}^{2-2g-n} prod_i S_{lambda_i,s}.
        exponent = 2 - 2 * int(genus) - len(indices)
        terms = self.S[0] ** exponent
        for index in indices:
            terms = terms * self.S[index]
        raw = np.sum(terms)
        rounded = int(np.rint(raw.real))
        residual = max(abs(float(raw.imag)), abs(float(raw.real) - rounded))
        if residual > 1e-7 or rounded < 0:
            raise ArithmeticError(
                f"Conformal-block dimension for {self.name} failed integer "
                f"validation: value={raw}, residual={residual:.3e}"
            )
        return rounded

    def validate(self) -> ModularValidation:
        n = len(self.labels)
        identity = np.eye(n)
        charge = self.conjugation_matrix
        st = self.S @ self.T
        fusion_raw = self.fusion_raw
        fusion_int = np.rint(fusion_raw.real).astype(int)

        # Associativity is checked through commuting fusion matrices and a
        # direct basis-product identity.  The latter is integer-exact.
        fusion_associativity = 0.0
        if n <= 80:
            fusion = self.fusion
            for i in range(n):
                for j in range(n):
                    left = fusion[i] @ fusion[j]
                    right = np.tensordot(fusion[i, j], fusion, axes=(0, 0))
                    fusion_associativity = max(
                        fusion_associativity, float(np.max(np.abs(left - right)))
                    )

        return ModularValidation(
            symmetry=_complex_residual(self.S, self.S.T),
            unitarity=_complex_residual(self.S @ self.S.conj().T, identity),
            charge_conjugation=_complex_residual(self.S @ self.S, charge),
            modular_relation=_complex_residual(np.linalg.matrix_power(st, 3), charge),
            fusion_rounding=float(np.max(np.abs(fusion_raw.real - fusion_int))),
            fusion_imaginary=float(np.max(np.abs(fusion_raw.imag))),
            fusion_negative=int(np.sum(fusion_int < 0)),
            fusion_associativity=fusion_associativity,
        )

    def record(self, include_matrices: bool = True) -> Dict:
        validation = self.validate()
        result = {
            "name": self.name,
            "family": self.g.family,
            "rank_parameter": self.g.n,
            "rank": self.rank,
            "level": self.level,
            "dimension": self.g.dim,
            "dual_coxeter": self.g.h_vee,
            "central_charge": self.central_charge,
            "comarks": self.comarks,
            "highest_root_coefficients": self.highest_root_coefficients,
            "labels": self.labels,
            "conformal_weights": self.conformal_weights,
            "finite_dimensions": self.finite_dimensions,
            "quantum_dimensions": self.quantum_dimensions,
            "total_quantum_dimension": self.total_quantum_dimension,
            "conjugates": self.conjugates,
            "simple_currents": self.simple_currents,
            "validation": validation.__dict__,
            "passed": validation.passed,
        }
        if include_matrices:
            result.update(S=self.S, T=self.T, fusion=self.fusion)
        return result


# ---------------------------------------------------------------------------
# Type-A Young diagrams and simple-current orbits
# ---------------------------------------------------------------------------


def su_dynkin_to_partition(label: Sequence[int], rank: Optional[int] = None) -> Tuple[int, ...]:
    """Finite SU(N) Dynkin labels to an N-row partition (last row zero)."""
    label = tuple(int(x) for x in label)
    N = len(label) + 1 if rank is None else int(rank)
    if len(label) != N - 1:
        raise ValueError("SU(N) label must have N-1 entries")
    return tuple(sum(label[i:]) for i in range(N - 1)) + (0,)


def su_partition_to_dynkin(partition: Sequence[int], rank: int) -> Label:
    """Reduce determinant columns and convert a partition to SU(rank) labels."""
    N = int(rank)
    rows = list(int(x) for x in partition) + [0] * max(0, N - len(partition))
    if len(rows) > N and any(rows[N:]):
        raise ValueError(f"Partition {tuple(partition)} has more than {N} nonzero rows")
    rows = rows[:N]
    floor = rows[-1]
    rows = [x - floor for x in rows]
    if any(rows[i] < rows[i + 1] for i in range(N - 1)):
        raise ValueError("Partition rows must be weakly decreasing")
    return tuple(rows[i] - rows[i + 1] for i in range(N - 1))


def transpose_partition(partition: Sequence[int]) -> Tuple[int, ...]:
    rows = tuple(int(x) for x in partition if int(x) > 0)
    if not rows:
        return ()
    return tuple(sum(row >= column for row in rows) for column in range(1, rows[0] + 1))


def su_level_rank_transpose(label: Sequence[int], N: int, K: int) -> Label:
    partition = su_dynkin_to_partition(label, N)
    return su_partition_to_dynkin(transpose_partition(partition), K)


def su_simple_current(label: Sequence[int], level: int, power: int = 1) -> Label:
    label = tuple(int(x) for x in label)
    N = len(label) + 1
    a0 = int(level) - sum(label)
    if a0 < 0:
        raise ValueError("Label is not integrable at this level")
    affine = (a0,) + label
    shift = int(power) % N
    if shift:
        affine = affine[-shift:] + affine[:-shift]
    return tuple(affine[1:])


def su_simple_current_orbit(label: Sequence[int], level: int) -> Tuple[Label, ...]:
    label = tuple(int(x) for x in label)
    orbit: List[Label] = []
    current = label
    while current not in orbit:
        orbit.append(current)
        current = su_simple_current(current, level)
    return tuple(orbit)


def su_orbits(theory: AffineWZWData) -> Tuple[Tuple[int, ...], ...]:
    if theory.g.family != "A":
        raise ValueError("Simple-current orbit helper is specific to type A")
    unseen = set(range(len(theory.labels)))
    orbits = []
    while unseen:
        index = min(unseen)
        labels = su_simple_current_orbit(theory.labels[index], theory.level)
        indices = tuple(theory.label_index[x] for x in labels)
        orbits.append(indices)
        unseen.difference_update(indices)
    return tuple(orbits)


def orbit_fusion(theory: AffineWZWData,
                 orbits: Optional[Sequence[Sequence[int]]] = None) -> np.ndarray:
    """Fusion of simple-current equivalence classes using fixed representatives."""
    if orbits is None:
        orbits = su_orbits(theory)
    orbits = tuple(tuple(int(i) for i in orbit) for orbit in orbits)
    out = np.zeros((len(orbits), len(orbits), len(orbits)), dtype=int)
    for a, orbit_a in enumerate(orbits):
        for b, orbit_b in enumerate(orbits):
            product_row = theory.fusion[orbit_a[0], orbit_b[0]]
            for c, orbit_c in enumerate(orbits):
                out[a, b, c] = int(np.sum(product_row[list(orbit_c)]))
    return out


def level_rank_orbit_map(left: AffineWZWData,
                         right: AffineWZWData) -> Dict[int, int]:
    if left.g.family != "A" or right.g.family != "A":
        raise ValueError("Type-A theories required")
    N, K = left.g.n + 1, right.g.n + 1
    if left.level != K or right.level != N:
        raise ValueError("The pair is not SU(N)_K versus SU(K)_N")
    left_orbits, right_orbits = su_orbits(left), su_orbits(right)
    right_lookup = {index: orbit_id for orbit_id, orbit in enumerate(right_orbits)
                    for index in orbit}
    mapping = {}
    for orbit_id, orbit in enumerate(left_orbits):
        label = left.labels[orbit[0]]
        dual_label = su_level_rank_transpose(label, N, K)
        mapping[orbit_id] = right_lookup[right.label_index[dual_label]]
    return mapping


def validate_type_a_level_rank(left: AffineWZWData,
                               right: AffineWZWData) -> Dict:
    """Validate type-A orbit fusion, q-dimensions, and modular phase relation."""
    N, K = left.g.n + 1, right.g.n + 1
    mapping = level_rank_orbit_map(left, right)
    left_orbits, right_orbits = su_orbits(left), su_orbits(right)
    order = [mapping[i] for i in range(len(left_orbits))]
    fusion_left = orbit_fusion(left, left_orbits)
    fusion_right_all = orbit_fusion(right, right_orbits)
    fusion_right = fusion_right_all[np.ix_(order, order, order)]
    q_left = np.asarray([left.quantum_dimensions[o[0]] for o in left_orbits])
    q_right = np.asarray([right.quantum_dimensions[right_orbits[j][0]] for j in order])

    # Naculich-Schnitzer phase relation on transpose representatives.
    modular_residuals = []
    modular_residuals_opposite = []
    for a, orbit_a in enumerate(left_orbits):
        ia = orbit_a[0]
        la = left.labels[ia]
        ra = sum(su_dynkin_to_partition(la, N))
        da = su_level_rank_transpose(la, N, K)
        ja = right.label_index[da]
        for b, orbit_b in enumerate(left_orbits):
            ib = orbit_b[0]
            lb = left.labels[ib]
            rb = sum(su_dynkin_to_partition(lb, N))
            db = su_level_rank_transpose(lb, N, K)
            jb = right.label_index[db]
            phase = np.exp(2j * np.pi * ra * rb / (N * K))
            predicted = math.sqrt(N / K) * phase * np.conj(left.S[ia, ib])
            predicted_opposite = math.sqrt(N / K) * np.conj(phase) * np.conj(left.S[ia, ib])
            modular_residuals.append(abs(right.S[ja, jb] - predicted))
            modular_residuals_opposite.append(abs(right.S[ja, jb] - predicted_opposite))

    return {
        "left": left.name,
        "right": right.name,
        "central_charge_sum": left.central_charge + right.central_charge,
        "parent_c": N * K - 1,
        "left_primary_count": len(left.labels),
        "right_primary_count": len(right.labels),
        "left_orbits": [[left.labels[i] for i in orbit] for orbit in left_orbits],
        "right_orbits": [[right.labels[i] for i in orbit] for orbit in right_orbits],
        "orbit_map": mapping,
        "orbit_fusion_left": fusion_left,
        "orbit_fusion_right": fusion_right,
        "fusion_residual": int(np.max(np.abs(fusion_left - fusion_right))),
        "quantum_dimension_residual": float(np.max(np.abs(q_left - q_right))),
        "modular_phase_residual": float(max(modular_residuals)),
        "modular_phase_residual_opposite_sign": float(max(modular_residuals_opposite)),
    }


# ---------------------------------------------------------------------------
# Conformal embedding SU(N)_K x SU(K)_N in SU(NK)_1
# ---------------------------------------------------------------------------


def partitions_of_size(size: int, max_rows: int, max_columns: int) -> List[Tuple[int, ...]]:
    """Partitions of ``size`` fitting in a max_rows x max_columns rectangle."""
    out: List[Tuple[int, ...]] = []

    def visit(remaining: int, rows_left: int, ceiling: int, prefix: Tuple[int, ...]):
        if rows_left == 0:
            if remaining == 0:
                out.append(prefix)
            return
        for row in range(min(ceiling, remaining), -1, -1):
            visit(remaining - row, rows_left - 1, row, prefix + (row,))

    visit(int(size), int(max_rows), int(max_columns), ())
    return [tuple(x for x in partition if x > 0) for partition in out]


def affine_type_a_diagrams(N: int, K: int) -> List[Tuple[int, ...]]:
    """Pauly's finite set Y_aff(N,K) of affine Young diagrams.

    A diagram has N rows, y_1-y_N <= K, and 0 <= y_N <= K-1.
    Each SU(N)_K weight therefore has exactly K representatives.
    """
    labels = _integer_compositions_bounded((1,) * (N - 1), K)
    diagrams = []
    for label in labels:
        base = su_dynkin_to_partition(label, N)
        for floor in range(K):
            diagrams.append(tuple(row + floor for row in base))
    return sorted(diagrams, key=lambda y: (sum(y) % (N * K), sum(y), y))


def affine_transpose_partition(diagram: Sequence[int], N: int, K: int) -> Tuple[int, ...]:
    """Affine transpose Y_aff(N,K) -> Y_aff(K,N), including double rectangles."""
    rows = tuple(int(x) for x in diagram)
    if len(rows) != N or rows[0] - rows[-1] > K or rows[-1] >= K:
        raise ValueError(f"{rows} is not an affine Young diagram of type ({N},{K})")
    first = tuple(min(K, row) for row in rows)
    second = tuple(max(row - K, 0) for row in rows)
    first_t = list(transpose_partition(first)) + [0] * K
    second_t = list(transpose_partition(second)) + [0] * K
    return tuple(first_t[i] + second_t[i] for i in range(K))


def type_a_embedding_branching(left: AffineWZWData, right: AffineWZWData,
                               parent: AffineWZWData) -> Dict:
    """Affine Young-diagram branching and modular-intertwiner checks.

    This implements the multiplicity-free branching rule over Pauly's finite
    set Y_aff(N,K), including diagrams in the double rectangle.  The subset
    Y_fin gives the grade-zero skew-Cauchy decomposition; the remaining diagrams
    contribute at positive affine grade.
    """
    N, K = left.g.n + 1, right.g.n + 1
    if left.level != K or right.level != N:
        raise ValueError("Children must be SU(N)_K and SU(K)_N")
    if parent.g.family != "A" or parent.g.n + 1 != N * K or parent.level != 1:
        raise ValueError("Parent must be SU(NK)_1")

    child_pairs = [(i, j) for i in range(len(left.labels)) for j in range(len(right.labels))]
    pair_index = {pair: p for p, pair in enumerate(child_pairs)}
    B = np.zeros((len(parent.labels), len(child_pairs)), dtype=int)
    branches = []
    parent_by_charge = {}
    for charge in range(N * K):
        parent_label = tuple(1 if i == charge - 1 else 0 for i in range(N * K - 1)) \
            if charge else (0,) * (N * K - 1)
        parent_by_charge[charge] = (parent_label, parent.label_index[parent_label])

    for diagram in affine_type_a_diagrams(N, K):
        charge = sum(diagram) % (N * K)
        parent_label, parent_i = parent_by_charge[charge]
        transposed = affine_transpose_partition(diagram, N, K)
        left_label = su_partition_to_dynkin(diagram, N)
        right_label = su_partition_to_dynkin(transposed, K)
        i, j = left.label_index[left_label], right.label_index[right_label]
        B[parent_i, pair_index[(i, j)]] += 1
        grade = (left.conformal_weights[i] + right.conformal_weights[j]
                 - parent.conformal_weights[parent_i])
        branches.append({
            "parent": parent_label,
            "diagram": diagram,
            "transpose": transposed,
            "left": left_label,
            "right": right_label,
            "grade": float(grade),
            "finite_dimension_left": int(left.finite_dimensions[i]),
            "finite_dimension_right": int(right.finite_dimensions[j]),
        })

    S_child = np.kron(left.S, right.S)
    T_child = np.kron(left.T, right.T)
    return {
        "B": B,
        "child_pairs": [(left.labels[i], right.labels[j]) for i, j in child_pairs],
        "branches": branches,
        "S_residual": _complex_residual(B @ S_child, parent.S @ B),
        "T_residual": _complex_residual(B @ T_child, parent.T @ B),
        "grade_integer_residual": float(max(
            abs(branch["grade"] - round(branch["grade"])) for branch in branches
        )),
        "central_charge_residual": float(abs(
            left.central_charge + right.central_charge - parent.central_charge
        )),
    }


# ---------------------------------------------------------------------------
# Fusion-closed sectors and isomorphism search
# ---------------------------------------------------------------------------


def is_fusion_closed(fusion: np.ndarray, subset: Sequence[int]) -> bool:
    subset = tuple(sorted(set(int(x) for x in subset)))
    included = set(subset)
    for i in subset:
        for j in subset:
            support = np.flatnonzero(fusion[i, j])
            if any(int(k) not in included for k in support):
                return False
    return True


def fusion_closed_subsets(theory: AffineWZWData, max_size: int = 8) -> List[Tuple[int, ...]]:
    """Enumerate closure-generated fusion subsets from all small seed sets."""
    n = len(theory.labels)
    found = {(0,)}

    def closure(seed: Iterable[int]) -> Optional[Tuple[int, ...]]:
        current = set(int(x) for x in seed)
        current.add(0)
        changed = True
        while changed:
            changed = False
            for i in list(current):
                current.add(theory.conjugates[i])
            if len(current) > max_size:
                return None
            snapshot = list(current)
            for i in snapshot:
                for j in snapshot:
                    current.update(int(k) for k in np.flatnonzero(theory.fusion[i, j]))
                    if len(current) > max_size:
                        return None
            changed = set(snapshot) != current
        return tuple(sorted(current))

    frontier = [(0,)]
    while frontier:
        subset = frontier.pop()
        for candidate in range(1, n):
            if candidate in subset:
                continue
            closed = closure(subset + (candidate,))
            if closed is not None and closed not in found:
                found.add(closed)
                frontier.append(closed)
    return sorted(found, key=lambda x: (len(x), x))


def _sector_signature(theory: AffineWZWData, index: int,
                      orientation: int = 1, decimals: int = 8) -> Tuple:
    twist = np.exp(2j * np.pi * orientation * theory.conformal_weights[index])
    fusion_eigen = np.linalg.eigvals(theory.fusion[index].astype(float))
    fusion_spectrum = tuple(sorted(
        (round(float(z.real), decimals), round(float(z.imag), decimals))
        for z in fusion_eigen
    ))
    return (
        round(float(theory.quantum_dimensions[index]), decimals),
        round(float(twist.real), decimals),
        round(float(twist.imag), decimals),
        theory.conjugates[index] == index,
        fusion_spectrum,
    )


def find_fusion_isomorphisms(left: AffineWZWData, left_subset: Sequence[int],
                             right: AffineWZWData, right_subset: Sequence[int],
                             orientation: int = 1,
                             tol: float = 1e-7) -> List[Dict[int, int]]:
    """Backtracking based-ring isomorphisms with q-dimension/twist pruning."""
    L = tuple(sorted(set(int(x) for x in left_subset)))
    R = tuple(sorted(set(int(x) for x in right_subset)))
    if len(L) != len(R) or 0 not in L or 0 not in R:
        return []
    if not is_fusion_closed(left.fusion, L) or not is_fusion_closed(right.fusion, R):
        return []

    candidates: Dict[int, List[int]] = {}
    for i in L:
        options = []
        for j in R:
            if i == 0 and j != 0:
                continue
            if i != 0 and j == 0:
                continue
            if abs(left.quantum_dimensions[i] - right.quantum_dimensions[j]) > tol:
                continue
            twist_l = np.exp(2j * np.pi * left.conformal_weights[i])
            twist_r = np.exp(2j * np.pi * orientation * right.conformal_weights[j])
            if abs(twist_l - twist_r) > tol:
                continue
            options.append(j)
        if not options:
            return []
        candidates[i] = options

    order = sorted(L, key=lambda i: (i == 0, len(candidates[i])))
    if 0 in order:
        order.remove(0)
        order.insert(0, 0)
    solutions: List[Dict[int, int]] = []

    def compatible(mapping: Dict[int, int], i: int, j: int) -> bool:
        trial = dict(mapping)
        trial[i] = j
        if left.conjugates[i] in trial:
            expected = right.conjugates[j]
            if trial[left.conjugates[i]] != expected:
                return False
        mapped_left = list(trial)
        for a in mapped_left:
            for b in mapped_left:
                for c in mapped_left:
                    if left.fusion[a, b, c] != right.fusion[trial[a], trial[b], trial[c]]:
                        return False
        return True

    def visit(position: int, mapping: Dict[int, int], used: set):
        if position == len(order):
            solutions.append(dict(mapping))
            return
        i = order[position]
        for j in candidates[i]:
            if j in used:
                continue
            if compatible(mapping, i, j):
                mapping[i] = j
                used.add(j)
                visit(position + 1, mapping, used)
                used.remove(j)
                del mapping[i]

    visit(0, {}, set())
    return solutions


def sector_match_record(left: AffineWZWData, left_subset: Sequence[int],
                        right: AffineWZWData, right_subset: Sequence[int],
                        mapping: Mapping[int, int], orientation: int) -> Dict:
    left_subset = tuple(left_subset)
    right_subset = tuple(right_subset)
    retained_left = float(np.sum(left.quantum_dimensions[list(left_subset)] ** 2)
                          / np.sum(left.quantum_dimensions ** 2))
    retained_right = float(np.sum(right.quantum_dimensions[list(right_subset)] ** 2)
                           / np.sum(right.quantum_dimensions ** 2))
    return {
        "left": left.name,
        "right": right.name,
        "orientation": "same" if orientation == 1 else "reversed",
        "left_labels": [left.labels[i] for i in left_subset],
        "right_labels": [right.labels[i] for i in right_subset],
        "mapping": {left.labels[i]: right.labels[j] for i, j in mapping.items()},
        "retained_quantum_dimension_fraction_left": retained_left,
        "retained_quantum_dimension_fraction_right": retained_right,
        "unmatched_left": [left.labels[i] for i in range(len(left.labels)) if i not in left_subset],
        "unmatched_right": [right.labels[i] for i in range(len(right.labels)) if i not in right_subset],
    }


# ---------------------------------------------------------------------------
# Fibonacci category and benchmark drivers
# ---------------------------------------------------------------------------


def fibonacci_data(chirality: int = 1) -> Dict[str, np.ndarray]:
    """A unitary gauge for Fibonacci F and R data.

    ``chirality=-1`` complex-conjugates the braiding while leaving fusion and F.
    """
    phi = (1.0 + math.sqrt(5.0)) / 2.0
    F = np.array([[1.0 / phi, 1.0 / math.sqrt(phi)],
                  [1.0 / math.sqrt(phi), -1.0 / phi]], dtype=complex)
    R = np.diag([np.exp(-4j * np.pi / 5), np.exp(3j * np.pi / 5)])
    if chirality < 0:
        R = R.conj()
    sigma1 = R
    sigma2 = F @ R @ F
    braid_residual = _complex_residual(sigma1 @ sigma2 @ sigma1,
                                       sigma2 @ sigma1 @ sigma2)
    f_unitarity_residual = _complex_residual(F @ F.conj().T, np.eye(2))
    f_involution_residual = _complex_residual(F @ F, np.eye(2))
    return {"F": F, "R": R, "sigma1": sigma1, "sigma2": sigma2,
            "braid_residual": braid_residual,
            "F_unitarity_residual": f_unitarity_residual,
            "F_involution_residual": f_involution_residual}


def fibonacci_block_dimensions(theory: AffineWZWData, nontrivial: object,
                               max_insertions: int = 10) -> Dict[int, int]:
    """Sphere-block dimensions for repeated Fibonacci-anyon insertions."""
    if isinstance(nontrivial, (int, np.integer)):
        index = int(nontrivial)
    else:
        index = theory.label_index[tuple(int(x) for x in nontrivial)]
    return {
        n: theory.conformal_block_dimension([index] * n)
        for n in range(2, int(max_insertions) + 1)
    }


def fibonacci_balancing_residual(theory: AffineWZWData, nontrivial: object,
                                 chirality: int = 1) -> float:
    """Check the two Fibonacci R eigenvalues against WZW topological twists."""
    if isinstance(nontrivial, (int, np.integer)):
        index = int(nontrivial)
    else:
        index = theory.label_index[tuple(int(x) for x in nontrivial)]
    theta = np.exp(2j * np.pi * theory.conformal_weights[index])
    r = fibonacci_data(chirality)["R"].diagonal()
    targets = np.array([1.0 / theta ** 2, 1.0 / theta], dtype=complex)
    return _complex_residual(r ** 2, targets)


def su2_four_fundamental_kz_monodromy(level: int = 3,
                                      radius: float = 0.2) -> Dict:
    """Numerically continue the two four-fundamental SU(2) KZ blocks.

    The invariant subspace of four spin-1/2 representations is constructed
    directly inside ``(C^2)^tensor4``.  On this two-dimensional space the KZ
    connection is

        dF/dz = 2 [Omega_12/z + Omega_23/(z-1)] F/(k+2).

    Counter-clockwise loops around zero and one are integrated independently.
    Their eigenvalues must equal the exponentials of the local residues, or,
    equivalently, ``exp(2 pi i (h_channel - 2 h_fund))``.
    """
    if int(level) != level or level < 1:
        raise ValueError("level must be a positive integer")
    if not 0 < radius < 0.5:
        raise ValueError("radius must lie between zero and one half")

    sx = np.array([[0, 1], [1, 0]], dtype=complex) / 2
    sy = np.array([[0, -1j], [1j, 0]], dtype=complex) / 2
    sz = np.array([[1, 0], [0, -1]], dtype=complex) / 2
    generators = (sx, sy, sz)
    identity2 = np.eye(2, dtype=complex)

    def local(operator: np.ndarray, site: int) -> np.ndarray:
        factors = [identity2] * 4
        factors[site] = operator
        result = factors[0]
        for factor in factors[1:]:
            result = np.kron(result, factor)
        return result

    local_generators = [[local(t, site) for t in generators] for site in range(4)]
    total = [sum(local_generators[site][a] for site in range(4)) for a in range(3)]
    total_casimir = sum(operator @ operator for operator in total)
    eigenvalues, eigenvectors = np.linalg.eigh(total_casimir)
    invariant = eigenvectors[:, np.abs(eigenvalues) < 1e-10]
    if invariant.shape[1] != 2:
        raise AssertionError("Four spin-1/2 representations must have two singlets")

    def pair_casimir(first: int, second: int) -> np.ndarray:
        ambient = sum(local_generators[first][a] @ local_generators[second][a]
                      for a in range(3))
        return invariant.conj().T @ ambient @ invariant

    omega12 = pair_casimir(0, 1)
    channel_values, channel_basis = np.linalg.eigh(omega12)
    omega12 = channel_basis.conj().T @ omega12 @ channel_basis
    omega23 = channel_basis.conj().T @ pair_casimir(1, 2) @ channel_basis
    denominator = float(level + 2)

    def continue_loop(center: complex, theta0: float) -> np.ndarray:
        initial = np.eye(2, dtype=complex).reshape(-1)

        def equation(t: float, flat: np.ndarray) -> np.ndarray:
            angle = theta0 + t
            z = center + radius * np.exp(1j * angle)
            dz = 1j * radius * np.exp(1j * angle)
            # The factor two converts the spin-physics generators
            # Tr(t_a t_b)=delta_ab/2 to the long-root-squared-two WZW
            # convention used by h_lambda=(lambda,lambda+2rho)/2(k+h^vee).
            connection = 2.0 * (omega12 / z + omega23 / (z - 1.0)) / denominator
            return (dz * connection @ flat.reshape(2, 2)).reshape(-1)

        solution = solve_ivp(
            equation, (0.0, 2.0 * np.pi), initial,
            rtol=2e-11, atol=2e-13, method="DOP853"
        )
        if not solution.success:
            raise ArithmeticError(f"KZ continuation failed: {solution.message}")
        return solution.y[:, -1].reshape(2, 2)

    monodromy_zero = continue_loop(0.0, 0.0)
    monodromy_one = continue_loop(1.0, np.pi)
    expected = np.exp(4j * np.pi * channel_values / denominator)

    def eigenvalue_residual(matrix: np.ndarray) -> float:
        actual = np.linalg.eigvals(matrix)
        direct = max(abs(actual[0] - expected[0]), abs(actual[1] - expected[1]))
        swapped = max(abs(actual[0] - expected[1]), abs(actual[1] - expected[0]))
        return float(min(direct, swapped))

    su2 = _theory("A", 1, int(level))
    fundamental = su2.label_index[(1,)]
    channels = (su2.label_index[(0,)], su2.label_index[(2,)])
    weight_expected = np.exp(2j * np.pi * (
        su2.conformal_weights[list(channels)]
        - 2.0 * su2.conformal_weights[fundamental]
    ))
    return {
        "level": int(level),
        "radius": float(radius),
        "omega12": omega12,
        "omega23": omega23,
        "residue_eigenvalues": channel_values,
        "monodromy_zero": monodromy_zero,
        "monodromy_one": monodromy_one,
        "expected_eigenvalues": expected,
        "conformal_weight_eigenvalues": weight_expected,
        "residue_weight_residual": _complex_residual(expected, weight_expected),
        "zero_eigenvalue_residual": eigenvalue_residual(monodromy_zero),
        "one_eigenvalue_residual": eigenvalue_residual(monodromy_one),
    }


def su2_four_fundamental_kz_path(level: int = 3,
                                 x_values: np.ndarray | None = None,
                                 x0: float = 0.08) -> Dict:
    """Evaluate the two fundamental SU(2) KZ solutions on the real interval.

    The channel basis and normalization conventions are identical to
    :func:`su2_four_fundamental_kz_monodromy`.  Two columns are initialized at
    ``x0`` with the leading channel powers obtained by diagonalizing the
    residue at zero, then transported with the exact rational KZ connection.
    The regular Frobenius-series corrections at ``x0`` are intentionally not
    supplied: exact and random-feature connections start from the same seed,
    so this isolates propagation error without claiming an OPE-normalized
    physical block.  These solutions are the rational-kernel target for
    replacing ``1/z`` by a projected random-Fourier estimate.
    """
    if x_values is None:
        x_values = np.linspace(0.1, 0.9, 81)
    x_values = np.asarray(x_values, dtype=float)
    if np.any(x_values <= 0) or np.any(x_values >= 1):
        raise ValueError("x_values must lie strictly between zero and one")
    if not 0 < x0 < min(x_values):
        raise ValueError("x0 must lie between zero and the first evaluation point")

    base = su2_four_fundamental_kz_monodromy(level)
    omega12 = np.asarray(base["omega12"], dtype=complex)
    omega23 = np.asarray(base["omega23"], dtype=complex)
    denominator = float(level + 2)
    exponents = 2.0 * np.diag(omega12).real / denominator
    initial = np.diag(x0 ** exponents).astype(complex)

    def equation(x: float, flat: np.ndarray) -> np.ndarray:
        connection = 2.0 * (omega12 / x + omega23 / (x - 1.0)) / denominator
        return (connection @ flat.reshape(2, 2)).reshape(-1)

    solution = solve_ivp(
        equation, (x0, float(np.max(x_values))), initial.reshape(-1),
        t_eval=np.sort(np.unique(x_values)), rtol=2e-11, atol=2e-13,
        method="DOP853",
    )
    if not solution.success:
        raise ArithmeticError(f"KZ path integration failed: {solution.message}")
    matrices = solution.y.T.reshape(-1, 2, 2)
    order = np.searchsorted(solution.t, x_values)
    return {
        "level": int(level), "x0": float(x0), "x": x_values,
        "blocks": matrices[order], "omega12": omega12,
        "omega23": omega23, "exponents": exponents,
    }


def _theory(family: str, rank_parameter: int, level: int) -> AffineWZWData:
    return AffineWZWData(SimpleLieAlgebra(family, rank_parameter), level)


def run_su23_su32_validation(output_root: os.PathLike = ".") -> Dict:
    """Run and save the complete exact base benchmark."""
    output_root = Path(output_root)
    data_dir = output_root / "data" / "level_rank"
    figure_dir = output_root / "figures" / "level_rank"
    su2 = _theory("A", 1, 3)
    su3 = _theory("A", 2, 2)
    su6 = _theory("A", 5, 1)

    lr = validate_type_a_level_rank(su2, su3)
    embedding = type_a_embedding_branching(su2, su3, su6)

    fib2 = (su2.label_index[(0,)], su2.label_index[(2,)])
    fib3 = (su3.label_index[(0, 0)], su3.label_index[(1, 1)])
    fib_maps = find_fusion_isomorphisms(su2, fib2, su3, fib3, orientation=-1)
    fib_record = (sector_match_record(su2, fib2, su3, fib3, fib_maps[0], -1)
                  if fib_maps else None)
    fib = fibonacci_data(1)
    anti_fib = fibonacci_data(-1)
    blocks_su2 = fibonacci_block_dimensions(su2, (2,))
    blocks_su3 = fibonacci_block_dimensions(su3, (1, 1))
    kz = su2_four_fundamental_kz_monodromy(3)

    payload = {
        "benchmark": "SU(2)_3 <-> SU(3)_2 in SU(6)_1",
        "su2": su2.record(),
        "su3": su3.record(),
        "su6": su6.record(),
        "level_rank": lr,
        "embedding": embedding,
        "fibonacci_sector": fib_record,
        "fibonacci_braid_residual": fib["braid_residual"],
        "anti_fibonacci_braid_residual": anti_fib["braid_residual"],
        "braid_conjugation_residual": _complex_residual(fib["R"], anti_fib["R"].conj()),
        "fibonacci_F_unitarity_residual": fib["F_unitarity_residual"],
        "fibonacci_balancing_residual_su2": fibonacci_balancing_residual(su2, (2,), 1),
        "fibonacci_balancing_residual_su3_reversed": fibonacci_balancing_residual(
            su3, (1, 1), -1
        ),
        "fibonacci_sphere_block_dimensions_su2": blocks_su2,
        "fibonacci_sphere_block_dimensions_su3": blocks_su3,
        "fibonacci_block_dimension_residual": max(
            abs(blocks_su2[n] - blocks_su3[n]) for n in blocks_su2
        ),
        "su2_four_fundamental_KZ": kz,
    }
    _save_json(data_dir / "validation_su2_3_su3_2.json", payload)
    np.savez_compressed(
        data_dir / "validation_su2_3_su3_2.npz",
        labels_su2=np.asarray(su2.labels, dtype=int),
        labels_su3=np.asarray(su3.labels, dtype=int),
        h_su2=su2.conformal_weights,
        h_su3=su3.conformal_weights,
        qdim_su2=su2.quantum_dimensions,
        qdim_su3=su3.quantum_dimensions,
        S_su2=su2.S,
        S_su3=su3.S,
        fusion_su2=su2.fusion,
        fusion_su3=su3.fusion,
        branching=embedding["B"],
        KZ_omega12=kz["omega12"], KZ_omega23=kz["omega23"],
        KZ_monodromy_zero=kz["monodromy_zero"],
        KZ_monodromy_one=kz["monodromy_one"],
    )

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    axes[0].scatter(su2.conformal_weights % 1, su2.quantum_dimensions,
                    s=70, label=r"$SU(2)_3$")
    axes[0].scatter(su3.conformal_weights % 1, su3.quantum_dimensions,
                    marker="s", s=60, label=r"$SU(3)_2$")
    axes[0].set_xlabel(r"$h\;({\rm mod}\ 1)$")
    axes[0].set_ylabel("quantum dimension")
    axes[0].set_title("module fingerprints")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    residual_names = ["unitarity", "$(ST)^3=C$", "fusion", "branch $S$", "branch $T$",
                      "KZ mono."]
    residual_values = [
        max(su2.validate().unitarity, su3.validate().unitarity),
        max(su2.validate().modular_relation, su3.validate().modular_relation),
        max(su2.validate().fusion_rounding, su3.validate().fusion_rounding),
        embedding["S_residual"], embedding["T_residual"],
        max(kz["zero_eigenvalue_residual"], kz["one_eigenvalue_residual"]),
    ]
    axes[1].bar(residual_names, np.maximum(residual_values, 1e-17))
    axes[1].axhline(1e-10, color="black", linestyle="--", linewidth=1,
                    label=r"$10^{-10}$ target")
    axes[1].set_yscale("log")
    axes[1].set_ylabel("maximum absolute residual")
    axes[1].set_title("validation residuals")
    axes[1].tick_params(axis="x", rotation=25)
    axes[1].legend(fontsize=8)
    axes[1].grid(True, axis="y", alpha=0.3)
    fig.suptitle(r"Exact level--rank benchmark: $SU(2)_3\leftrightarrow SU(3)_2$")
    fig.tight_layout()
    pdf, jpg = _save_figure_pair(fig, figure_dir / "su2_3_su3_2_validation")
    plt.close(fig)
    payload["figures"] = {"pdf": str(pdf), "jpg": str(jpg)}
    return payload


def run_g2_f4_validation(output_root: os.PathLike = ".") -> Dict:
    """Validate G2_1 x F4_1 in E8_1, including exceptional branching."""
    output_root = Path(output_root)
    data_dir = output_root / "data" / "level_rank"
    figure_dir = output_root / "figures" / "level_rank"
    g2 = _theory("G", 2, 1)
    f4 = _theory("F", 4, 1)
    e8 = _theory("E", 8, 1)

    # Child ordering is (0,0), (0,w4), (w1,0), (w1,w4).
    B = np.array([[1, 0, 0, 1]], dtype=int)
    S_child = np.kron(g2.S, f4.S)
    T_child = np.kron(g2.T, f4.T)
    nontrivial_g = 1
    nontrivial_f = 1
    finite_branch_dimension = (
        g2.g.dim + f4.g.dim
        + int(g2.finite_dimensions[nontrivial_g] * f4.finite_dimensions[nontrivial_f])
    )
    payload = {
        "benchmark": "G2_1 x F4_1 in E8_1",
        "g2": g2.record(),
        "f4": f4.record(),
        "e8": e8.record(),
        "branching": B,
        "S_residual": _complex_residual(B @ S_child, e8.S @ B),
        "T_residual": _complex_residual(B @ T_child, e8.T @ B),
        "central_charge_residual": abs(g2.central_charge + f4.central_charge - e8.central_charge),
        "extension_weight_residual": abs(
            g2.conformal_weights[nontrivial_g]
            + f4.conformal_weights[nontrivial_f] - 1.0
        ),
        "fusion_residual": int(np.max(np.abs(g2.fusion - f4.fusion))),
        "finite_branch_dimension": finite_branch_dimension,
        "expected_e8_adjoint_dimension": 248,
        "finite_branch_dimension_residual": abs(finite_branch_dimension - 248),
        "fibonacci_sphere_block_dimensions_g2": fibonacci_block_dimensions(
            g2, nontrivial_g
        ),
        "fibonacci_sphere_block_dimensions_f4": fibonacci_block_dimensions(
            f4, nontrivial_f
        ),
    }
    payload["fibonacci_block_dimension_residual"] = max(
        abs(payload["fibonacci_sphere_block_dimensions_g2"][n]
            - payload["fibonacci_sphere_block_dimensions_f4"][n])
        for n in payload["fibonacci_sphere_block_dimensions_g2"]
    )
    _save_json(data_dir / "validation_g2_1_f4_1.json", payload)
    np.savez_compressed(
        data_dir / "validation_g2_1_f4_1.npz",
        h_g2=g2.conformal_weights, h_f4=f4.conformal_weights,
        qdim_g2=g2.quantum_dimensions, qdim_f4=f4.quantum_dimensions,
        S_g2=g2.S, S_f4=f4.S, fusion_g2=g2.fusion, fusion_f4=f4.fusion,
        branching=B,
    )

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.1))
    names = [r"$G_2{}_1$", r"$F_4{}_1$", r"$E_8{}_1$"]
    charges = [g2.central_charge, f4.central_charge, e8.central_charge]
    axes[0].bar(names, charges, color=["C0", "C1", "C2"])
    axes[0].plot([-0.4, 1.4], [e8.central_charge, e8.central_charge], "k--", lw=1,
                 label=r"$c(G_2{}_1)+c(F_4{}_1)=8$")
    axes[0].set_ylabel("central charge")
    axes[0].set_title("conformal embedding")
    axes[0].legend(fontsize=8)
    axes[0].grid(True, axis="y", alpha=0.3)

    residual_names = ["$S$", "$T$", "$c$", "$h_{\rm ext}$", "fusion", "dim 248"]
    residual_values = [
        payload["S_residual"], payload["T_residual"],
        payload["central_charge_residual"], payload["extension_weight_residual"],
        payload["fusion_residual"], payload["finite_branch_dimension_residual"],
    ]
    axes[1].bar(residual_names, np.maximum(residual_values, 1e-17), color="C4")
    axes[1].axhline(1e-10, color="black", linestyle="--", linewidth=1)
    axes[1].set_yscale("log")
    axes[1].set_ylabel("maximum absolute residual")
    axes[1].set_title("branching and Fibonacci checks")
    axes[1].grid(True, axis="y", alpha=0.3)
    fig.suptitle(r"Exceptional control: $G_2{}_1\times F_4{}_1\subset E_8{}_1$")
    fig.tight_layout()
    pdf, jpg = _save_figure_pair(fig, figure_dir / "g2_1_f4_1_validation")
    plt.close(fig)
    payload["figures"] = {"pdf": str(pdf), "jpg": str(jpg)}
    return payload


def run_su27_g22_validation(output_root: os.PathLike = ".") -> Dict:
    """Blind-recovery control for SU(2)_7 x G2_2 in E7_1."""
    output_root = Path(output_root)
    data_dir = output_root / "data" / "level_rank"
    figure_dir = output_root / "figures" / "level_rank"
    su2 = _theory("A", 1, 7)
    g2 = _theory("G", 2, 2)
    e7 = _theory("E", 7, 1)

    even = tuple(su2.label_index[(j,)] for j in (0, 2, 4, 6))
    all_g2 = tuple(range(len(g2.labels)))
    maps = find_fusion_isomorphisms(su2, even, g2, all_g2, orientation=-1)
    if not maps:
        raise AssertionError("The expected SU(2)_7-even/G2_2 reversed sector was not recovered")
    mapping = maps[0]
    child_pairs = [(i, j) for i in range(len(su2.labels)) for j in range(len(g2.labels))]
    pair_index = {pair: p for p, pair in enumerate(child_pairs)}
    S_child = np.kron(su2.S, g2.S)
    T_child = np.kron(su2.T, g2.T)

    B = np.zeros((2, len(child_pairs)), dtype=int)
    for i, j in mapping.items():
        B[0, pair_index[(i, j)]] = 1
    # The vacuum-row modular equation determines the other E7_1 row.
    inferred = (B[0] @ S_child - e7.S[0, 0] * B[0]) / e7.S[0, 1]
    inferred_int = np.rint(inferred.real).astype(int)
    inference_residual = max(float(np.max(np.abs(inferred.imag))),
                             float(np.max(np.abs(inferred.real - inferred_int))))
    if inference_residual > 1e-9 or np.min(inferred_int) < 0:
        raise ArithmeticError("Failed to infer a non-negative integral E7 branching row")
    B[1] = inferred_int

    branches = []
    for parent_i in range(2):
        for pair_flat in np.flatnonzero(B[parent_i]):
            i, j = child_pairs[int(pair_flat)]
            grade = (su2.conformal_weights[i] + g2.conformal_weights[j]
                     - e7.conformal_weights[parent_i])
            branches.append({
                "parent": e7.labels[parent_i],
                "left": su2.labels[i],
                "right": g2.labels[j],
                "grade": float(grade),
                "finite_dimension_product": int(
                    su2.finite_dimensions[i] * g2.finite_dimensions[j]
                ),
            })
    extension_primary_grade_one_dimension = sum(
        branch["finite_dimension_product"] for branch in branches
        if branch["parent"] == e7.labels[0] and abs(branch["grade"] - 1) < 1e-9
    )
    child_current_dimension = su2.g.dim + g2.g.dim
    vacuum_grade_one_dimension = extension_primary_grade_one_dimension + child_current_dimension
    fundamental_grade_zero_dimension = sum(
        branch["finite_dimension_product"] for branch in branches
        if branch["parent"] == e7.labels[1] and abs(branch["grade"]) < 1e-9
    )

    payload = {
        "benchmark": "SU(2)_7 x G2_2 in E7_1",
        "su2": su2.record(), "g2": g2.record(), "e7": e7.record(),
        "sector_map": {su2.labels[i]: g2.labels[j] for i, j in mapping.items()},
        "branching": B,
        "branches": branches,
        "inference_residual": inference_residual,
        "S_residual": _complex_residual(B @ S_child, e7.S @ B),
        "T_residual": _complex_residual(B @ T_child, e7.T @ B),
        "central_charge_residual": abs(su2.central_charge + g2.central_charge - 7.0),
        "grade_integer_residual": float(max(
            abs(branch["grade"] - round(branch["grade"])) for branch in branches
        )),
        "extension_primary_grade_one_dimension": extension_primary_grade_one_dimension,
        "child_current_dimension": child_current_dimension,
        "vacuum_grade_one_dimension": vacuum_grade_one_dimension,
        "expected_e7_adjoint_dimension": 133,
        "fundamental_grade_zero_dimension": fundamental_grade_zero_dimension,
        "expected_e7_fundamental_dimension": 56,
    }
    _save_json(data_dir / "validation_su2_7_g2_2.json", payload)
    np.savez_compressed(
        data_dir / "validation_su2_7_g2_2.npz",
        S_su2=su2.S, S_g2=g2.S, S_e7=e7.S,
        fusion_su2=su2.fusion, fusion_g2=g2.fusion,
        branching=B,
    )

    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.2))
    for i in even:
        axes[0].scatter(su2.conformal_weights[i] % 1, su2.quantum_dimensions[i],
                        color="C0", s=60)
    for j in all_g2:
        axes[0].scatter((-g2.conformal_weights[j]) % 1, g2.quantum_dimensions[j],
                        color="C1", marker="s", s=55)
    axes[0].set_xlabel(r"twist exponent ($h$ for $SU(2)$, $-h$ for $G_2$)")
    axes[0].set_ylabel("quantum dimension")
    axes[0].set_title("orientation-reversed sector fingerprints")
    axes[0].grid(True, alpha=0.3)

    residual_names = ["$S$", "$T$", "$c$", "grades", "row inference"]
    residual_values = [payload["S_residual"], payload["T_residual"],
                       payload["central_charge_residual"],
                       payload["grade_integer_residual"], payload["inference_residual"]]
    axes[1].bar(residual_names, np.maximum(residual_values, 1e-17), color="C3")
    axes[1].axhline(1e-10, color="black", linestyle="--", linewidth=1)
    axes[1].set_yscale("log")
    axes[1].set_ylabel("maximum absolute residual")
    axes[1].set_title(r"$E_7{}_1$ branching checks")
    axes[1].grid(True, axis="y", alpha=0.3)
    fig.suptitle(r"Blind recovery: $SU(2)_7\times G_2{}_2\subset E_7{}_1$")
    fig.tight_layout()
    pdf, jpg = _save_figure_pair(fig, figure_dir / "su2_7_g2_2_validation")
    plt.close(fig)
    payload["figures"] = {"pdf": str(pdf), "jpg": str(jpg)}
    return payload


def build_catalogue(specs: Sequence[Tuple[str, int, int]],
                    output_root: os.PathLike = ".",
                    max_primaries: int = 120) -> Tuple[List[AffineWZWData], List[Dict]]:
    theories: List[AffineWZWData] = []
    skipped = []
    for family, rank_parameter, level in specs:
        theory = _theory(family, rank_parameter, level)
        if len(theory.labels) > max_primaries:
            skipped.append({"spec": (family, rank_parameter, level),
                            "reason": "primary cap", "count": len(theory.labels)})
            continue
        validation = theory.validate()
        if not validation.passed:
            skipped.append({"spec": (family, rank_parameter, level),
                            "reason": "validation failed", "validation": validation.__dict__})
            continue
        theories.append(theory)
    payload = {
        "theories": [theory.record(include_matrices=False) for theory in theories],
        "skipped": skipped,
        "max_primaries": max_primaries,
    }
    _save_json(Path(output_root) / "data" / "level_rank" / "theory_catalogue.json", payload)
    return theories, skipped


def run_sectorial_search(theories: Sequence[AffineWZWData],
                         output_root: os.PathLike = ".",
                         max_sector_size: int = 6,
                         min_sector_size: int = 2) -> List[Dict]:
    """Search all bounded fusion-closed subsectors for oriented/reversed matches."""
    closures = {theory.name: fusion_closed_subsets(theory, max_sector_size)
                for theory in theories}
    matches: List[Dict] = []
    for a, left in enumerate(theories):
        for right in theories[a + 1:]:
            for left_subset in closures[left.name]:
                if len(left_subset) < min_sector_size:
                    continue
                for right_subset in closures[right.name]:
                    if len(left_subset) != len(right_subset):
                        continue
                    for orientation in (1, -1):
                        isomorphisms = find_fusion_isomorphisms(
                            left, left_subset, right, right_subset, orientation
                        )
                        for mapping in isomorphisms:
                            matches.append(sector_match_record(
                                left, left_subset, right, right_subset, mapping, orientation
                            ))
    matches.sort(key=lambda x: (
        -min(x["retained_quantum_dimension_fraction_left"],
             x["retained_quantum_dimension_fraction_right"]),
        x["left"], x["right"], x["orientation"],
    ))
    _save_json(Path(output_root) / "data" / "level_rank" / "sectorial_matches.json",
               {"matches": matches, "max_sector_size": max_sector_size})
    return matches


def default_scan_specs() -> List[Tuple[str, int, int]]:
    """Conservative low-rank/low-level catalogue used by the reproducible scan."""
    specs: List[Tuple[str, int, int]] = []
    specs += [("A", 1, k) for k in range(1, 9)]
    specs += [("A", 2, k) for k in range(1, 7)]
    specs += [("A", 3, k) for k in range(1, 5)]
    specs += [("A", 4, k) for k in range(1, 4)]
    specs += [("B", n, k) for n in (2, 3, 4) for k in range(1, 4)]
    specs += [("C", n, k) for n in (2, 3, 4) for k in range(1, 4)]
    specs += [("D", 4, k) for k in range(1, 3)]
    specs += [("G", 2, k) for k in range(1, 5)]
    specs += [("F", 4, k) for k in range(1, 3)]
    return specs


def _deduplicate_sector_matches(matches: Sequence[Dict]) -> List[Dict]:
    """Keep one ring isomorphism per theory/subset/orientation combination."""
    seen = set()
    out = []
    for match in matches:
        key = (
            match["left"], match["right"], match["orientation"],
            tuple(tuple(x) for x in match["left_labels"]),
            tuple(tuple(x) for x in match["right_labels"]),
        )
        if key in seen:
            continue
        seen.add(key)
        out.append(match)
    return out


def find_holomorphic_e8_extensions(theories: Sequence[AffineWZWData],
                                   max_support: int = 8,
                                   tol: float = 1e-9) -> List[Dict]:
    """Find multiplicity-free child extensions with c_left+c_right=8.

    For a one-character E8_1 parent, a branching row b must satisfy b S=b and
    b T=T_E8 b.  This exhaustive subset search is bounded by ``max_support`` and
    is used as a control/discovery calculation, not as a general integer solver.
    """
    results = []
    for a, left in enumerate(theories):
        for right in theories[a:]:
            if abs(left.central_charge + right.central_charge - 8.0) > tol:
                continue
            S = np.kron(left.S, right.S)
            Tdiag = np.kron(np.diag(left.T), np.diag(right.T))
            target_t = np.exp(-2j * np.pi * 8.0 / 24.0)
            eligible = [i for i, phase in enumerate(Tdiag) if abs(phase - target_t) < tol]
            vacuum = 0
            if vacuum not in eligible or len(eligible) > 22:
                continue
            nonvacuum = [i for i in eligible if i != vacuum]
            # Enumerate supports by bit mask only for the tightly T-filtered set.
            for mask in range(1 << len(nonvacuum)):
                support = [vacuum] + [nonvacuum[i] for i in range(len(nonvacuum))
                                      if mask & (1 << i)]
                if len(support) > max_support:
                    continue
                b = np.zeros(S.shape[0], dtype=float)
                b[support] = 1.0
                residual = _complex_residual(b @ S, b)
                if residual >= tol:
                    continue
                pairs = [(index // len(right.labels), index % len(right.labels))
                         for index in support]
                results.append({
                    "left": left.name,
                    "right": right.name,
                    "support": [(left.labels[i], right.labels[j]) for i, j in pairs],
                    "S_residual": residual,
                    "T_residual": float(max(abs(Tdiag[index] - target_t)
                                             for index in support)),
                })
    return results


def run_discovery_scan(output_root: os.PathLike = ".",
                       specs: Optional[Sequence[Tuple[str, int, int]]] = None,
                       max_primaries: int = 80,
                       max_sector_size: int = 6) -> Dict:
    """Run the bounded exact scan and save catalogue, matches, and summary plot."""
    output_root = Path(output_root)
    specs = list(default_scan_specs() if specs is None else specs)
    theories, skipped = build_catalogue(specs, output_root, max_primaries)
    raw_matches = run_sectorial_search(
        theories, output_root, max_sector_size=max_sector_size, min_sector_size=2
    )
    matches = _deduplicate_sector_matches(raw_matches)

    # Retain genuinely non-pointed sectors for the research shortlist.
    theory_by_name = {theory.name: theory for theory in theories}
    shortlist = []
    for match in matches:
        left = theory_by_name[match["left"]]
        indices = [left.label_index[tuple(label)] for label in match["left_labels"]]
        if max(left.quantum_dimensions[indices]) <= 1.0 + 1e-8:
            continue
        shortlist.append(match)

    type_a_controls = []
    for left in theories:
        if left.g.family != "A":
            continue
        N, K = left.g.n + 1, left.level
        for right in theories:
            if right.g.family == "A" and right.g.n + 1 == K and right.level == N:
                if left.name <= right.name:
                    type_a_controls.append(validate_type_a_level_rank(left, right))
    holomorphic = find_holomorphic_e8_extensions(theories)

    # Best retained fraction per pair for a compact search map.
    names = [theory.name for theory in theories]
    name_index = {name: i for i, name in enumerate(names)}
    score = np.zeros((len(names), len(names)))
    for match in shortlist:
        i, j = name_index[match["left"]], name_index[match["right"]]
        value = min(match["retained_quantum_dimension_fraction_left"],
                    match["retained_quantum_dimension_fraction_right"])
        score[i, j] = score[j, i] = max(score[i, j], value)

    fig, ax = plt.subplots(figsize=(max(9, 0.24 * len(names)),
                                    max(8, 0.24 * len(names))))
    image = ax.imshow(score, vmin=0, vmax=1, cmap="viridis", interpolation="nearest")
    ax.set_xticks(range(len(names)))
    ax.set_yticks(range(len(names)))
    ax.set_xticklabels(names, rotation=90, fontsize=6)
    ax.set_yticklabels(names, fontsize=6)
    ax.set_title("Best non-pointed fusion-closed sector match\n"
                 "(minimum retained squared-quantum-dimension fraction)")
    fig.colorbar(image, ax=ax, fraction=0.025, pad=0.02)
    fig.tight_layout()
    pdf, jpg = _save_figure_pair(fig, output_root / "figures" / "level_rank" /
                                 "sectorial_discovery_map")
    plt.close(fig)

    payload = {
        "spec_count": len(specs),
        "validated_theory_count": len(theories),
        "skipped": skipped,
        "raw_match_count": len(raw_matches),
        "deduplicated_match_count": len(matches),
        "nonpointed_shortlist_count": len(shortlist),
        "type_a_controls": type_a_controls,
        "holomorphic_e8_extensions": holomorphic,
        "shortlist": shortlist,
        "figures": {"pdf": str(pdf), "jpg": str(jpg)},
    }
    _save_json(output_root / "data" / "level_rank" / "discovery_summary.json", payload)
    np.savez_compressed(output_root / "data" / "level_rank" / "discovery_map.npz",
                        names=np.asarray(names), score=score)
    return payload


__all__ = [
    "AffineWZWData", "ModularValidation", "affine_transpose_partition",
    "affine_type_a_diagrams", "build_catalogue", "fibonacci_balancing_residual",
    "fibonacci_block_dimensions", "fibonacci_data",
    "find_fusion_isomorphisms", "fusion_closed_subsets", "generate_weyl_group",
    "find_holomorphic_e8_extensions",
    "is_fusion_closed", "level_rank_orbit_map", "orbit_fusion",
    "partitions_of_size", "run_discovery_scan", "run_g2_f4_validation",
    "run_sectorial_search", "run_su23_su32_validation",
    "run_su27_g22_validation",
    "sector_match_record", "su_dynkin_to_partition", "su_level_rank_transpose",
    "su_orbits", "su_partition_to_dynkin", "su_simple_current",
    "su_simple_current_orbit", "transpose_partition", "type_a_embedding_branching",
    "su2_four_fundamental_kz_monodromy", "validate_type_a_level_rank",
]
