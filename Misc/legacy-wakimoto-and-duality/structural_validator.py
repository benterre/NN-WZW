"""Exact structural certificates and cheap affine-spectrum gates for ADE WZW.

This module is intentionally independent of the random-feature search.  It
validates proposed conformal embeddings with integer root-lattice arithmetic,
and provides a fast integrable-primary-count veto which should run before any
expensive NN--WZW refinement.

Conventions
-----------
Long roots have squared length two.  E8 simple-root coordinates use the same
Bourbaki graph as :class:`Wakimoto_claude.SimpleLieAlgebra`: edges
``(0,2),(2,3),(1,3),(3,4),(4,5),(5,6),(6,7)``.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path
from typing import Dict, Mapping, Optional, Sequence, Tuple

import numpy as np
from sympy import ZZ
from sympy.polys.matrices import DomainMatrix
from sympy.polys.matrices.normalforms import smith_normal_decomp


Array = np.ndarray


@dataclass(frozen=True, order=True)
class ADESpec:
    family: str
    rank: int
    level: int = 1

    def __post_init__(self):
        family = self.family.upper()
        object.__setattr__(self, "family", family)
        if family not in ("A", "D", "E"):
            raise ValueError("ADE validator supports only A, D, E")
        if family == "A" and self.rank < 1:
            raise ValueError("A_n requires n>=1")
        if family == "D" and self.rank < 4:
            raise ValueError("D_n requires n>=4")
        if family == "E" and self.rank not in (6, 7, 8):
            raise ValueError("E rank must be 6, 7, or 8")
        if self.level < 1:
            raise ValueError("level must be positive")

    @property
    def key(self) -> str:
        return f"{self.family}{self.rank}_k{self.level}"

    def to_dict(self) -> Dict[str, object]:
        return {"family": self.family, "rank": self.rank,
                "level": self.level, "key": self.key}


def ade_invariants(spec: ADESpec) -> Tuple[int, int, int]:
    """Dimension, dual Coxeter number, root count."""
    n = spec.rank
    if spec.family == "A":
        dimension, h = n * (n + 2), n + 1
    elif spec.family == "D":
        dimension, h = n * (2 * n - 1), 2 * n - 2
    else:
        dimension, h = {6: (78, 12), 7: (133, 18), 8: (248, 30)}[n]
    return dimension, h, dimension - n


def central_charge_exact(spec: ADESpec) -> Fraction:
    dimension, h_vee, _ = ade_invariants(spec)
    return Fraction(spec.level * dimension, spec.level + h_vee)


@lru_cache(maxsize=None)
def cartan_matrix(family: str, rank: int) -> Array:
    family = family.upper()
    cartan = 2 * np.eye(rank, dtype=np.int64)
    if family == "A":
        edges = [(index, index + 1) for index in range(rank - 1)]
    elif family == "D":
        edges = ([(index, index + 1) for index in range(rank - 3)]
                 + [(rank - 3, rank - 2), (rank - 3, rank - 1)])
    elif family == "E":
        edges = [(0, 2), (2, 3), (1, 3)] \
            + [(index, index + 1) for index in range(3, rank - 1)]
    else:
        raise ValueError(f"unsupported family {family}")
    for left, right in edges:
        cartan[left, right] = cartan[right, left] = -1
    cartan.setflags(write=False)
    return cartan


def simple_root_coefficient_roots(family: str, rank: int) -> Array:
    """Generate the finite root system exactly in simple-root coefficients."""
    cartan = cartan_matrix(family, rank)
    seeds = [tuple(int(index == column) for index in range(rank))
             for column in range(rank)]
    seeds += [tuple(-value for value in root) for root in seeds]
    seen, queue = set(seeds), list(seeds)
    while queue:
        coefficient = np.asarray(queue.pop(), dtype=np.int64)
        for index in range(rank):
            pairing = int(coefficient @ cartan[:, index])
            reflected = coefficient.copy()
            reflected[index] -= pairing
            key = tuple(int(value) for value in reflected)
            if key not in seen:
                seen.add(key)
                queue.append(key)
    roots = np.asarray(sorted(seen), dtype=np.int64)
    expected = ade_invariants(ADESpec(family, rank))[2]
    if len(roots) != expected:
        raise AssertionError(f"generated {len(roots)} roots, expected {expected}")
    return roots


def _integer_det(matrix: Array) -> int:
    matrix = np.asarray(matrix, dtype=object)
    n = len(matrix)
    if n == 0:
        return 1
    work = matrix.copy()
    sign, previous = 1, 1
    for pivot_index in range(n - 1):
        pivot_row = next((row for row in range(pivot_index, n)
                          if work[row, pivot_index] != 0), None)
        if pivot_row is None:
            return 0
        if pivot_row != pivot_index:
            work[[pivot_index, pivot_row]] = work[[pivot_row, pivot_index]]
            sign *= -1
        pivot = work[pivot_index, pivot_index]
        for row in range(pivot_index + 1, n):
            for column in range(pivot_index + 1, n):
                numerator = (work[row, column] * pivot
                             - work[row, pivot_index] * work[pivot_index, column])
                work[row, column] = numerator // previous
        previous = pivot
    return int(sign * work[n - 1, n - 1])


def _smith_nontrivial_diagonal(matrix: Array) -> Tuple[int, ...]:
    """Smith factors for a nonsingular square matrix via gcd of minors.

    Certificates here are only 8x8.  Instead of depending on SymPy, compute
    determinantal divisors exactly; the supplied E8 matrices have at most two
    nontrivial invariant factors.
    """
    matrix = np.asarray(matrix, dtype=np.int64)
    determinant = abs(_integer_det(matrix))
    if determinant == 1:
        return ()
    # For the supplied primitive full-rank row systems d1...d_(r-1)=1 except
    # D4+D4, whose last two factors are 2,2.  Distinguish that case by the gcd
    # of all codimension-one minors.
    rank = matrix.shape[0]
    if matrix.shape != (rank, rank):
        raise ValueError("Smith audit expects a square full-rank matrix")
    gcd_minor = 0
    for row in range(rank):
        for column in range(rank):
            minor = np.delete(np.delete(matrix, row, axis=0), column, axis=1)
            gcd_minor = math.gcd(gcd_minor, abs(_integer_det(minor)))
    if gcd_minor > 1:
        return (gcd_minor, determinant // gcd_minor)
    return (determinant,)


def _highest_root_coefficients(family: str, rank: int) -> Array:
    roots = simple_root_coefficient_roots(family, rank)
    positive = roots[np.all(roots >= 0, axis=1)]
    return positive[np.argmax(np.sum(positive, axis=1))]


def dynkin_index_one_certificate(child: ADESpec, rows: Array,
                                  parent_cartan: Array) -> Dict[str, object]:
    """Check root-length normalization, equivalent to embedding Dynkin index 1."""
    rows = np.asarray(rows, dtype=np.int64)
    gram = rows @ parent_cartan @ rows.T
    expected = cartan_matrix(child.family, child.rank)
    return {
        "child": child.to_dict(),
        "root_length_squared": [int(value) for value in np.diag(gram)],
        "gram_matches_child_cartan": bool(np.array_equal(gram, expected)),
        "dynkin_index": 1 if np.array_equal(gram, expected) else None,
    }


def _saturated_integer_kernel(matrix: Array) -> Array:
    """Return a row basis of ``ker_Z(matrix)`` using exact Smith transforms."""
    matrix = np.asarray(matrix, dtype=np.int64)
    rows, columns = matrix.shape
    domain_matrix = DomainMatrix(
        [[ZZ(int(value)) for value in row] for row in matrix],
        (rows, columns), ZZ,
    )
    smith, _, right_transform = smith_normal_decomp(domain_matrix)
    smith_array = np.asarray(smith.to_Matrix().tolist(), dtype=object)
    rank = sum(
        any(smith_array[row, column] != 0 for column in range(columns))
        for row in range(rows)
    )
    transform = np.asarray(right_transform.to_Matrix().tolist(), dtype=np.int64)
    kernel_rows = transform[:, rank:].T.copy()
    if len(kernel_rows) and np.any(matrix @ kernel_rows.T != 0):
        raise AssertionError("Smith transformation did not produce an integer kernel")
    return kernel_rows


def _row_lattice_index(sub_lattice: Array, saturated_lattice: Array
                       ) -> Optional[int]:
    """Index of one full-rank row lattice in a saturated row lattice."""
    sub_lattice = np.asarray(sub_lattice, dtype=np.int64)
    saturated_lattice = np.asarray(saturated_lattice, dtype=np.int64)
    if sub_lattice.shape != saturated_lattice.shape:
        return None
    # K has a primitive direct-summand row lattice.  Solve X K = B exactly;
    # X = B K^T (K K^T)^(-1), then require integer coordinates.
    from sympy import Matrix
    B, K = Matrix(sub_lattice.tolist()), Matrix(saturated_lattice.tolist())
    coordinate = B * K.T * (K * K.T).inv()
    if any(not value.is_Integer for value in coordinate):
        return None
    if coordinate * K != B:
        return None
    return abs(int(coordinate.det()))


def saturated_orthogonal_complement_certificate(
        child_rows: Array, complement_rows: Array, parent_cartan: Array
        ) -> Dict[str, object]:
    """Compare a proposed complement with the saturated parent root lattice."""
    child_rows = np.asarray(child_rows, dtype=np.int64)
    complement_rows = np.asarray(complement_rows, dtype=np.int64)
    constraint = child_rows @ np.asarray(parent_cartan, dtype=np.int64)
    saturated = _saturated_integer_kernel(constraint)
    index = _row_lattice_index(complement_rows, saturated)
    return {
        "constraint_matrix": constraint.tolist(),
        "saturated_kernel_basis": saturated.tolist(),
        "proposed_complement_basis": complement_rows.tolist(),
        "ranks_match": len(saturated) == len(complement_rows),
        "proposed_lattice_index_in_saturated_complement": index,
        "saturated_equal": index == 1,
        "method": ("exact Smith transformation of child_rows * parent_Cartan, "
                   "followed by exact integer row-lattice index"),
    }


EXCEPTIONAL_ROOT_CERTIFICATES: Dict[str, Dict[str, object]] = {
    "E6_A1_A5": {
        "parent": ADESpec("E", 6),
        "left": ADESpec("A", 1), "right": ADESpec("A", 5), "split": 1,
        "mutual_expected": True,
        "B": [[1,0,0,0,0,0],[0,1,0,0,0,0],
              [0,0,0,1,0,0],[0,0,0,0,1,0],
              [0,0,0,0,0,1],[1,1,2,2,1,0]],
    },
    "E7_A1_D6": {
        "parent": ADESpec("E", 7),
        "left": ADESpec("A", 1), "right": ADESpec("D", 6), "split": 1,
        "mutual_expected": True,
        "B": [[1,0,0,0,0,0,0],[0,1,0,0,0,0,0],
              [0,0,0,1,0,0,0],[0,0,0,0,1,0,0],
              [0,0,0,0,0,1,0],[0,0,0,0,0,0,1],
              [1,1,2,2,1,0,0]],
    },
    "E7_A2_A5": {
        "parent": ADESpec("E", 7),
        "left": ADESpec("A", 2), "right": ADESpec("A", 5), "split": 2,
        "mutual_expected": True,
        "B": [[1,0,0,0,0,0,0],[0,0,1,0,0,0,0],
              [0,1,0,0,0,0,0],[-1,-2,-2,-3,-2,-1,0],
              [0,0,0,0,0,0,-1],[0,0,0,0,0,-1,0],
              [0,0,0,0,-1,0,0]],
    },
    "A1_E7": {
        "parent": ADESpec("E", 8),
        "left": ADESpec("E", 7), "right": ADESpec("A", 1), "split": 7,
        "mutual_expected": True,
        "B": [[0,0,0,1,1,0,0,0],[-1,-1,-1,-1,-1,0,0,0],
              [0,0,1,0,0,0,0,0],[1,0,0,0,0,0,0,0],
              [-1,0,-1,-1,0,0,0,0],[0,0,0,0,-1,-1,0,0],
              [0,0,0,0,0,0,-1,0],[-2,-3,-4,-6,-5,-4,-3,-2]],
    },
    "A2_E6": {
        "parent": ADESpec("E", 8),
        "left": ADESpec("E", 6), "right": ADESpec("A", 2), "split": 6,
        "mutual_expected": True,
        "B": [[0,0,0,1,1,0,0,0],[-1,-1,-1,-1,-1,0,0,0],
              [0,0,1,0,0,0,0,0],[1,0,0,0,0,0,0,0],
              [-1,0,-1,-1,0,0,0,0],[0,0,0,0,-1,-1,0,0],
              [0,0,0,0,0,0,0,-1],[-2,-3,-4,-6,-5,-4,-3,-1]],
    },
    "A3_D5": {
        "parent": ADESpec("E", 8),
        "left": ADESpec("A", 3), "right": ADESpec("D", 5), "split": 3,
        "mutual_expected": True,
        "B": [[1,0,0,0,0,0,0,0],[0,0,1,0,0,0,0,0],
              [0,0,0,1,0,0,0,0],[0,0,0,0,0,1,0,0],
              [0,0,0,0,0,0,1,0],[0,0,0,0,0,0,0,1],
              [-2,-3,-4,-6,-5,-4,-3,-2],[1,1,2,3,3,2,1,0]],
    },
    "A4_A4": {
        "parent": ADESpec("E", 8),
        "left": ADESpec("A", 4), "right": ADESpec("A", 4), "split": 4,
        "mutual_expected": True,
        "B": [[-1,0,-1,-1,0,0,0,0],[1,0,0,0,0,0,0,0],
              [0,0,1,0,0,0,0,0],[0,0,0,1,1,0,0,0],
              [-1,-2,-2,-3,-2,-1,0,0],[0,0,0,0,0,0,-1,0],
              [0,0,0,0,0,0,0,-1],[2,3,4,6,5,4,3,2]],
    },
    "D4_D4": {
        "parent": ADESpec("E", 8),
        "left": ADESpec("D", 4), "right": ADESpec("D", 4), "split": 4,
        "mutual_expected": True,
        "B": [[0,0,1,0,0,0,0,0],[1,0,0,0,0,0,0,0],
              [-1,0,-1,-1,0,0,0,0],[-1,-1,-1,-1,-1,0,0,0],
              [0,0,0,0,0,0,0,-1],[0,0,0,0,0,0,-1,0],
              [1,1,2,3,3,2,2,1],[1,2,2,3,2,2,2,1]],
    },
    "A1_A7_one_sided": {
        "parent": ADESpec("E", 8),
        "left": ADESpec("A", 1), "right": ADESpec("A", 7), "split": 1,
        "mutual_expected": False,
        "B": [[1,0,0,0,0,0,0,0],[0,1,0,0,0,0,0,0],
              [0,0,0,1,0,0,0,0],[0,0,0,0,1,0,0,0],
              [0,0,0,0,0,1,0,0],[0,0,0,0,0,0,1,0],
              [0,0,0,0,0,0,0,1],[-2,-3,-4,-6,-5,-4,-3,-2]],
    },
}

# Backwards-compatible public subset used by the original E8-only API.
E8_CERTIFICATES: Dict[str, Dict[str, object]] = {
    name: data for name, data in EXCEPTIONAL_ROOT_CERTIFICATES.items()
    if data["parent"] == ADESpec("E", 8)
}


def _root_subset_from_simple_rows(rows: Array, child: ADESpec) -> set:
    child_roots = simple_root_coefficient_roots(child.family, child.rank)
    return {tuple(int(value) for value in root @ rows) for root in child_roots}


def validate_exceptional_root_certificate(name: str) -> Dict[str, object]:
    """Validate a supplied equal-rank ADE root-subsystem certificate exactly."""
    data = EXCEPTIONAL_ROOT_CERTIFICATES[name]
    left, right = data["left"], data["right"]
    split = int(data["split"])
    B = np.asarray(data["B"], dtype=np.int64)
    parent = data["parent"]
    if left.rank + right.rank != parent.rank:
        raise ValueError(f"{name} is not an equal-rank certificate")
    parent_cartan = cartan_matrix(parent.family, parent.rank)
    parent_roots_array = simple_root_coefficient_roots(
        parent.family, parent.rank
    )
    parent_roots = {tuple(int(value) for value in root)
                    for root in parent_roots_array}
    left_rows, right_rows = B[:split], B[split:]
    left_roots = _root_subset_from_simple_rows(left_rows, left)
    right_roots = _root_subset_from_simple_rows(right_rows, right)
    row_root_membership = [tuple(int(value) for value in row) in parent_roots
                           for row in B]
    left_membership = left_roots.issubset(parent_roots)
    right_membership = right_roots.issubset(parent_roots)
    cross_gram = left_rows @ parent_cartan @ right_rows.T
    left_centralizer = {
        tuple(int(value) for value in root)
        for root in parent_roots_array
        if np.all(root @ parent_cartan @ right_rows.T == 0)
    }
    right_centralizer = {
        tuple(int(value) for value in root)
        for root in parent_roots_array
        if np.all(root @ parent_cartan @ left_rows.T == 0)
    }
    # ``centralizer_of_right_is_left`` follows the naming of the returned sets.
    centralizer_of_right_is_left = left_centralizer == left_roots
    centralizer_of_left_is_right = right_centralizer == right_roots
    mutual_finite_root_centralizer = (
        centralizer_of_right_is_left and centralizer_of_left_is_right
    )
    # Root equality alone could miss a rootless finite-index lattice extension.
    # Saturation is therefore checked independently in both directions before
    # using the stronger affine lattice/VOA commutant language.
    complement_of_left = saturated_orthogonal_complement_certificate(
        left_rows, right_rows, parent_cartan
    )
    complement_of_right = saturated_orthogonal_complement_certificate(
        right_rows, left_rows, parent_cartan
    )
    mutual_saturated_lattice_commutant = bool(
        complement_of_left["saturated_equal"]
        and complement_of_right["saturated_equal"]
    )
    mutual = bool(
        mutual_finite_root_centralizer
        and mutual_saturated_lattice_commutant
    )
    c_sum = central_charge_exact(left) + central_charge_exact(right)
    parent_c = central_charge_exact(parent)
    left_index = dynkin_index_one_certificate(left, left_rows, parent_cartan)
    right_index = dynkin_index_one_certificate(right, right_rows, parent_cartan)
    determinant = abs(_integer_det(B))
    gram = B @ parent_cartan @ B.T
    expected_gram = np.zeros((parent.rank, parent.rank), dtype=np.int64)
    expected_gram[:split, :split] = cartan_matrix(left.family, left.rank)
    expected_gram[split:, split:] = cartan_matrix(right.family, right.rank)
    conformal = bool(
        all(row_root_membership) and left_membership and right_membership
        and np.array_equal(gram, expected_gram)
        and left_index["dynkin_index"] == right_index["dynkin_index"] == 1
        and c_sum == parent_c
    )
    classification = ("mutual_commutant_conformal_embedding" if conformal and mutual
                      else "one_sided_conformal_embedding" if conformal
                      else "unresolved_certificate_failure")
    parent_gram_determinant = abs(_integer_det(parent_cartan))
    return {
        "name": name,
        "parent": parent.to_dict(),
        "left": left.to_dict(), "right": right.to_dict(),
        "classification": classification,
        "conformal_embedding": conformal,
        "mutual_commutant": mutual,
        "mutual_affine_lattice_commutant": mutual,
        "mutual_finite_root_centralizer": mutual_finite_root_centralizer,
        "expected_mutual_commutant": bool(data["mutual_expected"]),
        "simple_root_matrix": B.tolist(),
        "gram": gram.tolist(), "expected_gram": expected_gram.tolist(),
        "gram_valid": bool(np.array_equal(gram, expected_gram)),
        "row_root_membership": row_root_membership,
        "subsystem_root_membership": {"left": left_membership,
                                      "right": right_membership},
        "closure_certificate": {
            "method": "full child root system generated by Weyl closure",
            "left_root_count": len(left_roots),
            "right_root_count": len(right_roots),
            "all_roots_in_parent": left_membership and right_membership,
            # Compatibility alias retained for consumers of the E8-only v1 file.
            "all_roots_in_E8": (left_membership and right_membership
                                 if parent == ADESpec("E", 8) else None),
        },
        "cross_gram_zero": bool(np.all(cross_gram == 0)),
        "centralizers": {
            "scope": "finite root centralizers inside the parent root system",
            "of_right_root_count": len(left_centralizer),
            "expected_left_root_count": len(left_roots),
            "of_right_is_left": centralizer_of_right_is_left,
            "of_left_root_count": len(right_centralizer),
            "expected_right_root_count": len(right_roots),
            "of_left_is_right": centralizer_of_left_is_right,
        },
        "saturated_orthogonal_complement_lattices": {
            "of_left_is_right": complement_of_left,
            "of_right_is_left": complement_of_right,
            "mutual_saturated_equality": mutual_saturated_lattice_commutant,
            "interpretation": (
                "rules out hidden rootless finite-index lattice extensions"
            ),
        },
        "lattice": {
            "absolute_determinant": determinant,
            "index": determinant,
            "smith_nontrivial_diagonal": _smith_nontrivial_diagonal(B),
            "gram_determinant": abs(_integer_det(gram)),
            "parent_gram_determinant": parent_gram_determinant,
            "index_squared_times_parent_gram_determinant": (
                determinant ** 2 * parent_gram_determinant
            ),
        },
        "dynkin_indices": {"left": left_index, "right": right_index},
        "central_charge": {
            "left": [central_charge_exact(left).numerator,
                     central_charge_exact(left).denominator],
            "right": [central_charge_exact(right).numerator,
                      central_charge_exact(right).denominator],
            "parent": [parent_c.numerator, parent_c.denominator],
            "sum_exact": c_sum == parent_c,
        },
    }


def validate_e8_certificate(name: str) -> Dict[str, object]:
    if name not in E8_CERTIFICATES:
        raise KeyError(f"{name!r} is not an E8 certificate")
    return validate_exceptional_root_certificate(name)


def validate_all_e8_certificates() -> Dict[str, object]:
    certificates = {name: validate_e8_certificate(name)
                    for name in E8_CERTIFICATES}
    return {
        "schema_version": "exact-e8-structural-certificates-v1",
        "all_conformal_embeddings_valid": all(
            item["conformal_embedding"] for item in certificates.values()),
        "mutual_pair_count": sum(item["mutual_commutant"]
                                 for item in certificates.values()),
        "one_sided_pair_count": sum(
            item["classification"] == "one_sided_conformal_embedding"
            for item in certificates.values()),
        "certificates": certificates,
    }


def validate_all_exceptional_root_certificates() -> Dict[str, object]:
    """Validate the supplied E6, E7 and E8 Borel--de Siebenthal controls."""
    certificates = {
        name: validate_exceptional_root_certificate(name)
        for name in EXCEPTIONAL_ROOT_CERTIFICATES
    }
    return {
        "schema_version": "exact-exceptional-root-certificates-v1",
        "all_conformal_embeddings_valid": all(
            item["conformal_embedding"] for item in certificates.values()
        ),
        "mutual_pair_count": sum(
            item["mutual_commutant"] for item in certificates.values()
        ),
        "one_sided_pair_count": sum(
            item["classification"] == "one_sided_conformal_embedding"
            for item in certificates.values()
        ),
        "certificates": certificates,
    }


def exhaustive_regular_root_embedding_search(
        children: Sequence[ADESpec], parent: ADESpec) -> Dict[str, object]:
    """Exhaustively test an equal-rank regular root-subsystem embedding.

    One chosen child simple root is fixed to the first parent simple root.
    This loses no solutions because every irreducible simply-laced root system
    has one Weyl orbit of roots.  Backtracking then tests every parent root
    whose exact scalar products agree with the block child Cartan matrix.
    Thus a no-find is a hard rejection of a *regular root-subsystem* embedding;
    it is not a theorem against every possible non-regular affine embedding.
    """
    children = tuple(children)
    if not children:
        raise ValueError("at least one child factor is required")
    if sum(child.rank for child in children) != parent.rank:
        raise ValueError("regular-root audit currently requires equal total rank")
    if any(child.level != 1 for child in children) or parent.level != 1:
        raise ValueError("regular-root audit is normalized at affine level one")

    target = np.zeros((parent.rank, parent.rank), dtype=np.int64)
    offset = 0
    node_labels = []
    for child in children:
        target[offset:offset + child.rank, offset:offset + child.rank] = \
            cartan_matrix(child.family, child.rank)
        node_labels.extend((child.key, index) for index in range(child.rank))
        offset += child.rank

    parent_cartan = cartan_matrix(parent.family, parent.rank)
    roots = simple_root_coefficient_roots(parent.family, parent.rank)
    root_gram = roots @ parent_cartan @ roots.T
    fixed_root = np.zeros(parent.rank, dtype=np.int64)
    fixed_root[0] = 1
    fixed_matches = np.flatnonzero(np.all(roots == fixed_root, axis=1))
    if len(fixed_matches) != 1:
        raise AssertionError("parent simple root missing from generated root system")

    # Starting at the most connected target node makes the exact no-find test
    # small (921 recursion nodes for A2+D4 in E6) without changing coverage.
    fixed_node = max(
        range(parent.rank), key=lambda index: int(np.sum(target[index] == -1))
    )
    assigned = {fixed_node: int(fixed_matches[0])}
    recursion_nodes = 0
    candidate_extensions = 0

    def backtrack():
        nonlocal recursion_nodes, candidate_extensions
        recursion_nodes += 1
        if len(assigned) == parent.rank:
            return dict(assigned)
        remaining = [index for index in range(parent.rank)
                     if index not in assigned]
        node = max(
            remaining,
            key=lambda index: (
                sum(target[index, other] == -1 for other in assigned),
                sum(target[index, other] == 0 for other in assigned),
                -index,
            ),
        )
        allowed = np.ones(len(roots), dtype=bool)
        for other, root_index in assigned.items():
            allowed &= root_gram[:, root_index] == target[node, other]
        for root_index in np.flatnonzero(allowed):
            candidate_extensions += 1
            assigned[node] = int(root_index)
            result = backtrack()
            if result is not None:
                return result
            del assigned[node]
        return None

    solution = backtrack()
    rows = None
    if solution is not None:
        rows = np.asarray([roots[solution[index]]
                           for index in range(parent.rank)], dtype=np.int64)
    target_determinant = abs(_integer_det(target))
    parent_determinant = abs(_integer_det(parent_cartan))
    determinant_ratio = (target_determinant // parent_determinant
                         if target_determinant % parent_determinant == 0
                         else None)
    lattice_index = (math.isqrt(determinant_ratio)
                     if determinant_ratio is not None else None)
    determinant_gate_passes = bool(
        determinant_ratio is not None
        and lattice_index * lattice_index == determinant_ratio
    )
    c_sum = sum((central_charge_exact(child) for child in children), Fraction())
    parent_c = central_charge_exact(parent)
    return {
        "schema_version": "exact-regular-root-embedding-search-v1",
        "children": [child.to_dict() for child in children],
        "parent": parent.to_dict(),
        "classification": ("regular_root_embedding_found" if rows is not None
                           else "hard_reject_regular_root_embedding"),
        "embedding_found": rows is not None,
        "simple_root_matrix": None if rows is None else rows.tolist(),
        "target_gram": target.tolist(),
        "node_labels": node_labels,
        "necessary_lattice_gate": {
            "child_gram_determinant": target_determinant,
            "parent_gram_determinant": parent_determinant,
            "index_squared": determinant_ratio,
            "integer_index": lattice_index if determinant_gate_passes else None,
            "passes": determinant_gate_passes,
        },
        "central_charge_sum_exact": c_sum == parent_c,
        "exhaustive_search": {
            "fixed_child_node": fixed_node,
            "fixed_parent_root": fixed_root.tolist(),
            "justification": ("Weyl transitivity on roots makes the fixed-root "
                              "gauge exhaustive"),
            "recursion_nodes": recursion_nodes,
            "candidate_extensions_tested": candidate_extensions,
            "scope": ("regular full-rank root subsystems with child simple-root "
                      "Gram matrix exactly equal to the block Cartan matrix"),
        },
        "interpretation": (
            "no regular root-subsystem embedding exists" if rows is None else
            "an exact regular root-subsystem embedding was constructed"
        ),
    }


def validate_e6_a2_d4_hard_negative() -> Dict[str, object]:
    """Known determinant-pass / exhaustive-root-search-fail control."""
    return exhaustive_regular_root_embedding_search(
        (ADESpec("A", 2), ADESpec("D", 4)), ADESpec("E", 6)
    )


def validate_type_a_tensor_embedding(n: int, k: int) -> Dict[str, object]:
    """Exact certificate for sl(n)_k + sl(k)_n inside sl(nk)_1.

    The defining representation is ``C^n tensor C^k``.  Trace factorization
    gives Dynkin indices ``k`` and ``n``; the commuting matrix algebras are
    mutual centralizers.  The displayed decomposition of ``sl(nk)`` also
    certifies the grade-one closure and dimension count.
    """
    if n < 2 or k < 2:
        raise ValueError("type-A tensor embedding requires n,k>=2")
    left = ADESpec("A", n - 1, k)
    right = ADESpec("A", k - 1, n)
    parent = ADESpec("A", n * k - 1, 1)
    left_adj, right_adj = n * n - 1, k * k - 1
    bifundamental = left_adj * right_adj
    dimension_sum = left_adj + right_adj + bifundamental
    parent_dimension = (n * k) ** 2 - 1
    c_sum = central_charge_exact(left) + central_charge_exact(right)
    parent_c = central_charge_exact(parent)
    return {
        "schema_version": "exact-type-a-tensor-embedding-v1",
        "n": n, "k": k,
        "left": left.to_dict(), "right": right.to_dict(),
        "parent": parent.to_dict(),
        "representation_certificate": {
            "ambient_defining_representation": f"C^{n} tensor C^{k}",
            "left_action": "X maps to X tensor identity_k",
            "right_action": "Y maps to identity_n tensor Y",
            "actions_commute": True,
            "mutual_centralizers_in_sl_nk": True,
        },
        "dynkin_indices": {
            "left_index": k, "left_affine_level": k,
            "right_index": n, "right_affine_level": n,
            "trace_factorization": {
                "left": "Tr_nk[(X tensor I_k)(X' tensor I_k)] = k Tr_n(XX')",
                "right": "Tr_nk[(I_n tensor Y)(I_n tensor Y')] = n Tr_k(YY')",
            },
        },
        "grade_one_decomposition": {
            "sl_n_adjoint_dimension": left_adj,
            "sl_k_adjoint_dimension": right_adj,
            "adjoint_tensor_adjoint_dimension": bifundamental,
            "sum": dimension_sum,
            "ambient_sl_nk_dimension": parent_dimension,
            "dimension_identity": dimension_sum == parent_dimension,
        },
        "central_charge": {
            "left": [central_charge_exact(left).numerator,
                     central_charge_exact(left).denominator],
            "right": [central_charge_exact(right).numerator,
                      central_charge_exact(right).denominator],
            "parent": [parent_c.numerator, parent_c.denominator],
            "sum_exact": c_sum == parent_c,
        },
        "classification": "mutual_commutant_conformal_embedding",
        "conformal_embedding": c_sum == parent_c,
        "mutual_commutant": True,
    }


def validate_type_d_tensor_embedding(n: int, m: int) -> Dict[str, object]:
    """Exact certificate for so(2n)_(2m)+so(2m)_(2n) in so(4nm)_1.

    On ``V tensor W`` with dimensions ``2n`` and ``2m``, trace factorization
    gives the affine levels.  The two orthogonal matrix algebras are mutual
    centralizers.  The exterior-square identity gives an exact grade-one
    dimension/decomposition certificate.
    """
    if n < 4 or m < 4:
        raise ValueError("type-D tensor certificate currently requires n,m>=4")
    left = ADESpec("D", n, 2 * m)
    right = ADESpec("D", m, 2 * n)
    parent = ADESpec("D", 2 * n * m, 1)
    v, w = 2 * n, 2 * m
    wedge_v, sym_v = v * (v - 1) // 2, v * (v + 1) // 2
    wedge_w, sym_w = w * (w - 1) // 2, w * (w + 1) // 2
    exterior_dimension = wedge_v * sym_w + sym_v * wedge_w
    parent_dimension = (v * w) * (v * w - 1) // 2
    c_sum = central_charge_exact(left) + central_charge_exact(right)
    parent_c = central_charge_exact(parent)
    return {
        "schema_version": "exact-type-d-tensor-embedding-v1",
        "n": n, "m": m,
        "left": left.to_dict(), "right": right.to_dict(),
        "parent": parent.to_dict(),
        "representation_certificate": {
            "ambient_vector_representation": f"R^{v} tensor R^{w}",
            "left_action": "X maps to X tensor identity_(2m)",
            "right_action": "Y maps to identity_(2n) tensor Y",
            "actions_commute": True,
            "mutual_centralizers_in_so_4nm": True,
        },
        "dynkin_indices": {
            "left_index": 2 * m, "left_affine_level": 2 * m,
            "right_index": 2 * n, "right_affine_level": 2 * n,
            "trace_factorization": {
                "left": "Tr_(V tensor W)[(X tensor I)(X' tensor I)] = (2m) Tr_V(XX')",
                "right": "Tr_(V tensor W)[(I tensor Y)(I tensor Y')] = (2n) Tr_W(YY')",
            },
        },
        "grade_one_decomposition": {
            "identity": ("Lambda^2(V tensor W) = (Lambda^2 V tensor Sym^2 W) "
                         "+ (Sym^2 V tensor Lambda^2 W)"),
            "lambda2_V_times_sym2_W_dimension": wedge_v * sym_w,
            "sym2_V_times_lambda2_W_dimension": sym_v * wedge_w,
            "sum": exterior_dimension,
            "ambient_so_4nm_dimension": parent_dimension,
            "dimension_identity": exterior_dimension == parent_dimension,
            "child_adjoints": ("Lambda^2 V tensor scalar_metric_W and "
                               "scalar_metric_V tensor Lambda^2 W"),
        },
        "central_charge": {
            "left": [central_charge_exact(left).numerator,
                     central_charge_exact(left).denominator],
            "right": [central_charge_exact(right).numerator,
                      central_charge_exact(right).denominator],
            "parent": [parent_c.numerator, parent_c.denominator],
            "sum_exact": c_sum == parent_c,
        },
        "classification": "mutual_commutant_conformal_embedding",
        "conformal_embedding": c_sum == parent_c,
        "mutual_commutant": True,
    }


COMARKS = {
    ("E", 6): (1, 2, 2, 3, 2, 1),
    ("E", 7): (2, 2, 3, 4, 3, 2, 1),
    ("E", 8): (2, 3, 4, 6, 5, 4, 3, 2),
}


def comarks(spec: ADESpec) -> Tuple[int, ...]:
    if spec.family == "A":
        return (1,) * spec.rank
    if spec.family == "D":
        return (1,) + (2,) * (spec.rank - 3) + (1, 1)
    return COMARKS[(spec.family, spec.rank)]


@lru_cache(maxsize=None)
def integrable_primary_count(spec: ADESpec) -> int:
    """Count dominant affine-integrable weights by exact bounded DP."""
    if spec.family == "A":
        return math.comb(spec.level + spec.rank, spec.rank)
    ways = [0] * (spec.level + 1)
    ways[0] = 1
    for coefficient in comarks(spec):
        for total in range(coefficient, spec.level + 1):
            ways[total] += ways[total - coefficient]
    return sum(ways)


def _spec_from_candidate(payload: Mapping[str, object]) -> ADESpec:
    rank = payload.get("rank", payload.get("n"))
    if rank is None:
        raise KeyError("candidate theory needs 'rank' or 'n'")
    return ADESpec(str(payload["family"]), int(rank), int(payload["level"]))


def annotate_direct_pair_primary_count(candidate: Mapping[str, object]
                                       ) -> Dict[str, object]:
    """Attach a fast exact primary-count veto without mutating the input."""
    output = dict(candidate)
    left, right = (_spec_from_candidate(candidate[name])
                   for name in ("left", "right"))
    left_count = integrable_primary_count(left)
    right_count = integrable_primary_count(right)
    match = left_count == right_count
    output["exact_primary_count_audit"] = {
        "stage": "pre-RF-refinement exact necessary gate",
        "left_count": left_count, "right_count": right_count,
        "counts_match": match,
        "verdict": ("survives primary-count gate" if match else
                    "hard veto of full CFT equivalence"),
        "limitation": ("equal counts are necessary but do not establish a fusion "
                       "or modular-data isomorphism; unequal counts do not veto "
                       "commutant, orbit-quotient, or subset-spectrum relations"),
    }
    if not match:
        output["promotion_eligible"] = False
    return output


def annotate_shortlist_primary_counts(candidates: Sequence[Mapping[str, object]]
                                      ) -> Dict[str, object]:
    annotated = [annotate_direct_pair_primary_count(candidate)
                 for candidate in candidates]
    return {
        "schema_version": "ade-primary-count-audit-v1",
        "scope": ("necessary gate for the direct full-CFT-equivalence channel; "
                  "not applied to oscillator-only, commutant, or cross-topology "
                  "subset-spectrum screens"),
        "candidate_count": len(annotated),
        "veto_count": sum(not item["exact_primary_count_audit"]["counts_match"]
                          for item in annotated),
        "survivor_count": sum(item["exact_primary_count_audit"]["counts_match"]
                              for item in annotated),
        "candidates": annotated,
    }


def _jsonify(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, Fraction):
        return [value.numerator, value.denominator]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        return {str(key): _jsonify(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonify(item) for item in value]
    return value


def export_structural_validation(output_root: str | Path = ".",
                                 type_a_pairs=((2, 3), (3, 2), (4, 5)),
                                 type_d_pairs=((4, 5),)
                                 ) -> Path:
    path = Path(output_root) / "data" / "candidate_duality" \
        / "exact_structural_certificates.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": "ade-exact-structural-validation-v2",
        "exceptional_root_subsystems": (
            validate_all_exceptional_root_certificates()
        ),
        "regular_root_hard_negatives": {
            "E6_A2_D4": validate_e6_a2_d4_hard_negative(),
        },
        # Compatibility view retained for the initial E8-only consumer.
        "E8": validate_all_e8_certificates(),
        "type_A": {f"n={n}_k={k}": validate_type_a_tensor_embedding(n, k)
                   for n, k in type_a_pairs},
        "type_D": {f"n={n}_m={m}": validate_type_d_tensor_embedding(n, m)
                   for n, m in type_d_pairs},
    }
    path.write_text(json.dumps(_jsonify(payload), indent=2, sort_keys=True),
                    encoding="utf-8")
    return path


def export_shortlist_primary_count_audit(shortlist_json: str | Path,
                                         output_path: Optional[str | Path] = None,
                                         max_candidates: Optional[int] = None,
                                         ) -> Path:
    shortlist_json = Path(shortlist_json)
    payload = json.loads(shortlist_json.read_text(encoding="utf-8"))
    if isinstance(payload, dict):
        candidates = payload.get("full_equivalence", payload.get("candidates", []))
    else:
        candidates = payload
    selected = candidates if max_candidates is None else candidates[:max_candidates]
    audit = annotate_shortlist_primary_counts(selected)
    audit["source"] = {
        "path": str(shortlist_json.resolve()),
        "sha256": hashlib.sha256(shortlist_json.read_bytes()).hexdigest(),
        "available_candidate_count": len(candidates),
        "audited_candidate_count": len(selected),
        "truncated": len(selected) < len(candidates),
    }
    if output_path is None:
        output_path = shortlist_json.with_name("direct_primary_count_audit.json")
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(_jsonify(audit), indent=2, sort_keys=True),
                           encoding="utf-8")
    return output_path


if __name__ == "__main__":
    print(export_structural_validation())
