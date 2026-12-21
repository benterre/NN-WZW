"""Elementary normal-polynomial readouts for the supplied Wakimoto fields.

This module contains no sampling, target-correlator substitution, or progress
session.  ``build_theory`` expands the general component formula supplied by
the user into sparse polynomials.  A ``phiA`` atom with derivative one means
partial phi^A; derivative two means partial^2 phi^A.

Products here are elementary free-field normal products.  They are not affine
normal products of two composite currents.  In particular, the stress tensor
is built from its supplied free-field expression, not by multiplying currents.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from math import isfinite, sqrt
from numbers import Number
from typing import Iterable, Mapping

import numpy as np


@dataclass(frozen=True, order=True)
class Atom:
    """One elementary field and its nonnegative holomorphic derivative order."""

    species: str
    derivative: int = 0

    def __post_init__(self) -> None:
        if not self.species:
            raise ValueError("An atom needs a nonempty species name.")
        if not isinstance(self.derivative, int) or self.derivative < 0:
            raise ValueError("The derivative order must be a nonnegative integer.")


Monomial = tuple[Atom, ...]


class Polynomial:
    """A readable sparse sum of elementary normal monomials.

    ``terms`` maps sorted tuples of atoms to complex coefficients.  The empty
    tuple represents the identity.  Coefficients are combined exactly as
    floating arithmetic produces them; small coefficients are not discarded.
    """

    def __init__(self, terms: Mapping[Monomial, complex] | None = None) -> None:
        combined: dict[Monomial, complex] = {}
        for atoms, coefficient in (terms or {}).items():
            monomial = tuple(sorted(atoms))
            combined[monomial] = combined.get(monomial, 0j) + complex(coefficient)
        self.terms = {atoms: c for atoms, c in combined.items() if c != 0}

    @classmethod
    def zero(cls) -> Polynomial:
        return cls()

    @classmethod
    def constant(cls, value: complex) -> Polynomial:
        return cls({(): complex(value)})

    @classmethod
    def atom(cls, species: str, derivative: int = 0) -> Polynomial:
        return cls({(Atom(species, derivative),): 1})

    @classmethod
    def from_terms(cls, terms: Iterable[tuple[complex, Monomial]]) -> Polynomial:
        """Combine terms supplied as ``(coefficient, atoms)`` pairs."""
        result: dict[Monomial, complex] = {}
        for coefficient, atoms in terms:
            monomial = tuple(sorted(atoms))
            result[monomial] = result.get(monomial, 0j) + coefficient
        return cls(result)

    @property
    def degree(self) -> int:
        """Largest number of elementary factors, counting repeated factors."""
        return max((len(atoms) for atoms in self.terms), default=0)

    def __add__(self, other: Polynomial | complex) -> Polynomial:
        if isinstance(other, Number):
            other = Polynomial.constant(other)
        if not isinstance(other, Polynomial):
            return NotImplemented
        return Polynomial.from_terms(
            (coefficient, atoms)
            for polynomial in (self, other)
            for atoms, coefficient in polynomial.terms.items()
        )

    def __radd__(self, other: Polynomial | complex) -> Polynomial:
        return self + other

    def __neg__(self) -> Polynomial:
        return self.scale(-1)

    def __sub__(self, other: Polynomial | complex) -> Polynomial:
        return self + (-other)

    def __rsub__(self, other: Polynomial | complex) -> Polynomial:
        return (-self) + other

    def scale(self, coefficient: complex) -> Polynomial:
        return Polynomial({atoms: coefficient * c for atoms, c in self.terms.items()})

    def __mul__(self, other: Polynomial | complex) -> Polynomial:
        if isinstance(other, Number):
            return self.scale(other)
        if not isinstance(other, Polynomial):
            return NotImplemented
        return Polynomial.from_terms(
            (left_c * right_c, left_atoms + right_atoms)
            for left_atoms, left_c in self.terms.items()
            for right_atoms, right_c in other.terms.items()
        )

    def __rmul__(self, other: Polynomial | complex) -> Polynomial:
        return self * other

    def __truediv__(self, divisor: complex) -> Polynomial:
        return self.scale(1 / divisor)

    def __pow__(self, exponent: int) -> Polynomial:
        if not isinstance(exponent, int) or exponent < 0:
            raise ValueError("Polynomial powers must be nonnegative integers.")
        result = Polynomial.constant(1)
        for _ in range(exponent):
            result = result * self
        return result

    def differentiate(self) -> Polynomial:
        """Apply the holomorphic Leibniz rule, retaining multiplicities."""
        differentiated: list[tuple[complex, Monomial]] = []
        for atoms, coefficient in self.terms.items():
            for index, atom in enumerate(atoms):
                factors = list(atoms)
                factors[index] = Atom(atom.species, atom.derivative + 1)
                differentiated.append((coefficient, tuple(factors)))
        return Polynomial.from_terms(differentiated)

    def __repr__(self) -> str:
        return f"Polynomial({self.terms!r})"


@dataclass(frozen=True)
class TheoryReadouts:
    """Field inventory and readouts in a normalized Hermitian generator basis."""

    rank_n: int
    level: float
    scalar_species: tuple[str, ...]
    ghost_pairs: tuple[tuple[str, str], ...]
    currents: dict[str, Polynomial]
    stress: Polynomial
    generators: dict[str, np.ndarray]

    @property
    def cartesian(self) -> tuple[Polynomial, ...]:
        return tuple(self.currents.values())


def generator_basis(rank_n: int) -> dict[str, np.ndarray]:
    """Return t^a with tr(t^a t^b)=delta_ab/2.

    SU(2) uses Pauli order and SU(3) uses Gell-Mann order.  For larger n,
    symmetric/antisymmetric root pairs are in lexicographic order, followed
    by the diagonal generators D_1,...,D_(n-1).
    """
    if not isinstance(rank_n, int) or isinstance(rank_n, bool) or rank_n < 2:
        raise ValueError("rank_n must be an integer at least two.")

    symmetric: dict[tuple[int, int], np.ndarray] = {}
    antisymmetric: dict[tuple[int, int], np.ndarray] = {}
    diagonal: dict[int, np.ndarray] = {}
    for i, j in combinations(range(1, rank_n + 1), 2):
        matrix = np.zeros((rank_n, rank_n), dtype=complex)
        matrix[i - 1, j - 1] = matrix[j - 1, i - 1] = 0.5
        symmetric[i, j] = matrix
        matrix = np.zeros((rank_n, rank_n), dtype=complex)
        matrix[i - 1, j - 1] = -0.5j
        matrix[j - 1, i - 1] = 0.5j
        antisymmetric[i, j] = matrix
    for a in range(1, rank_n):
        entries = np.zeros(rank_n)
        entries[:a] = 1
        entries[a] = -a
        diagonal[a] = np.diag(entries / sqrt(2 * a * (a + 1))).astype(complex)

    if rank_n == 2:
        ordered = [symmetric[1, 2], antisymmetric[1, 2], diagonal[1]]
    elif rank_n == 3:
        ordered = [
            symmetric[1, 2], antisymmetric[1, 2], diagonal[1],
            symmetric[1, 3], antisymmetric[1, 3],
            symmetric[2, 3], antisymmetric[2, 3], diagonal[2],
        ]
    else:
        ordered = [
            matrix
            for pair in symmetric
            for matrix in (symmetric[pair], antisymmetric[pair])
        ] + list(diagonal.values())
    return {f"J{index}": matrix for index, matrix in enumerate(ordered, start=1)}


def build_theory(rank_n: int, level: float) -> TheoryReadouts:
    """Expand the user's general SU(n)_K current and stress formulas.

    n denotes the matrix size, not network width.  Frequency sharing belongs
    to the sampling law and does not change these polynomial readouts.
    """
    generators = generator_basis(rank_n)
    if not isfinite(level) or level <= 0:
        raise ValueError("The affine level must be finite and positive.")
    level = float(level)
    scalar_species = tuple(f"phi{a}" for a in range(1, rank_n))

    # Multi-digit indices are separated so species names remain unambiguous.
    def name(prefix: str, i: int, j: int) -> str:
        return f"{prefix}{i}{j}" if rank_n < 10 else f"{prefix}_{i}_{j}"

    ghost_pairs = tuple(
        (name("beta", i, j), name("gamma", i, j))
        for i, j in combinations(range(1, rank_n + 1), 2)
    )

    def beta(i: int, j: int) -> Polynomial:
        return Polynomial.atom(name("beta", i, j))

    def gamma(i: int, j: int) -> Polynomial:
        if i == j:
            return Polynomial.constant(1)
        if i > j:
            return Polynomial.zero()
        return Polynomial.atom(name("gamma", i, j))

    cartan_entries = np.zeros((rank_n - 1, rank_n))
    for a in range(1, rank_n):
        cartan_entries[a - 1, :a] = 1 / sqrt(2 * a * (a + 1))
        cartan_entries[a - 1, a] = -a / sqrt(2 * a * (a + 1))

    # Cache the bracket in the supplied chain formula.  The derivative acts
    # only on gamma^(r,s0), never on a subsequent chain factor.
    brackets: dict[tuple[int, int], Polynomial] = {}
    for s0 in range(1, rank_n + 1):
        for r in range(1, rank_n + 1):
            bracket = Polynomial.zero()
            for u in range(1, s0 + 1):
                for v in range(s0 + 1, rank_n + 1):
                    bracket += beta(u, v) * gamma(r, v) * gamma(u, s0)
            boson = sum(
                (cartan_entries[a - 1, s0 - 1] * Polynomial.atom(f"phi{a}", 1)
                 for a in range(1, rank_n)),
                Polynomial.zero(),
            )
            bracket += 1j * sqrt(2 * (level + rank_n)) * gamma(r, s0) * boson
            bracket -= (level + rank_n - s0) * gamma(r, s0).differentiate()
            brackets[s0, r] = bracket

    currents: dict[str, Polynomial] = {}
    for label, generator in generators.items():
        current = Polynomial.zero()
        for length in range(1, rank_n + 1):
            for chain in combinations(range(1, rank_n + 1), length):
                chain_product = Polynomial.constant((-1) ** (length - 1))
                for start, end in zip(chain[:-1], chain[1:]):
                    chain_product *= gamma(start, end)
                for r in range(1, rank_n + 1):
                    coefficient = generator[chain[-1] - 1, r - 1]
                    if coefficient != 0:
                        current += coefficient * brackets[chain[0], r] * chain_product
        currents[label] = current

    stress = Polynomial.zero()
    for a, species in enumerate(scalar_species, start=1):
        scalar_current = Polynomial.atom(species, 1)
        # rho_A = sqrt(A(A+1))/2 in this orthonormal boson basis;
        # roots have squared length two, as stipulated in the notes.
        rho_a = sqrt(a * (a + 1)) / 2
        stress -= scalar_current**2 / 2
        stress -= 1j * rho_a / sqrt(level + rank_n) * Polynomial.atom(species, 2)
    for beta_species, gamma_species in ghost_pairs:
        stress -= Polynomial.atom(beta_species) * Polynomial.atom(gamma_species, 1)

    return TheoryReadouts(
        rank_n=rank_n,
        level=level,
        scalar_species=scalar_species,
        ghost_pairs=ghost_pairs,
        currents=currents,
        stress=stress,
        generators=generators,
    )
