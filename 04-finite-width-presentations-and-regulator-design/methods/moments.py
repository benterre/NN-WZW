"""Exact finite-width feature combinatorics, with numerical radial integrals.

Gaussian readout coefficients and the scalar phases are integrated exactly.
The angular frequency integral becomes a Bessel function.  Only a finite
one-dimensional radial integral is numerical.  In particular, same-neuron
terms and same-insertion conditional contractions are retained.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import lru_cache
from itertools import product
import math
from typing import Iterable, Sequence

import numpy as np
from scipy.special import jv

from spectral import SpectralLaw


class ResourceLimitError(ValueError):
    """A requested exact compilation exceeds its explicit resource guard."""


@dataclass(frozen=True)
class Factor:
    """An elementary field derivative at a particular complex insertion."""

    species: str
    derivative: int
    position: complex

    def __post_init__(self):
        if self.derivative < 0 or int(self.derivative) != self.derivative:
            raise ValueError("Derivative orders must be nonnegative integers.")
        amplitude_group(self.species)


def amplitude_group(species: str) -> str:
    """Independent real amplitude/phase species, with paired ghost amplitudes."""
    if species.startswith("phi"):
        return "scalar:" + species
    if species.startswith("beta"):
        return "ghost:" + species[4:]
    if species.startswith("gamma"):
        return "ghost:" + species[5:]
    raise ValueError(f"Unrecognized elementary species {species!r}.")


def _sort_key(factor: Factor):
    return factor.species, factor.derivative, factor.position.real, factor.position.imag


def _canonical(factors: Iterable[Factor]) -> tuple[Factor, ...]:
    return tuple(sorted(factors, key=_sort_key))


def _gaussian_even_moment(count: int) -> int:
    return math.prod(range(1, count, 2)) if count % 2 == 0 else 0


def _amplitude_parity(factors: Sequence[Factor]) -> bool:
    counts = Counter(amplitude_group(f.species) for f in factors)
    return all(count % 2 == 0 for count in counts.values())


def _ghost_gaussian_moment(factors: Sequence[Factor], signs: Sequence[int]) -> complex:
    """Integrate a product of two-component linear forms in b,c exactly.

    The Fourier coefficients follow the notes' asymmetric convention:
    beta = -i sqrt(L) (c u - b v), gamma = sqrt(L) (b u + c v).
    The common sqrt(2 L), momentum and angular powers are handled outside.
    Polynomial multiplication here is ordinary Isserlis integration written
    as independent univariate Gaussian moments; it avoids random amplitudes.
    """
    coefficients = np.array([1.0 + 0j])
    for factor, sign in zip(factors, signs):
        if factor.species.startswith("beta"):
            b_coefficient, c_coefficient = 0.5j * sign, -0.5j
        else:
            b_coefficient, c_coefficient = 0.5, 0.5 * sign
        updated = np.zeros(len(coefficients) + 1, dtype=complex)
        updated[:-1] += b_coefficient * coefficients
        updated[1:] += c_coefficient * coefficients
        coefficients = updated
    degree = len(factors)
    return sum(
        coefficients[c_count]
        * _gaussian_even_moment(c_count)
        * _gaussian_even_moment(degree - c_count)
        for c_count in range(0, degree + 1, 2)
    )


@dataclass(frozen=True)
class FourierRecipe:
    degree: int
    angular_order: int
    harmonics: tuple[tuple[complex, complex], ...]


@lru_cache(maxsize=16_384)
def _feature_recipe(factors: tuple[Factor, ...], scalar_phase_mode="independent") -> FourierRecipe:
    """Compile a one-neuron moment without a regulator or alpha value.

    Each trigonometric factor has two Fourier signs.  Scalar phase balance
    removes exactly the unbalanced choices.  Independent Gaussian species
    are integrated before averaging the common frequency.  Signed position
    sums, including sums rather than differences, remain in the result.
    """
    degree = len(factors)
    if not factors or not _amplitude_parity(factors):
        return FourierRecipe(degree, 0, ())
    scalar_groups = defaultdict(list)
    ghost_groups = defaultdict(list)
    ghost_count = 0
    for index, factor in enumerate(factors):
        if factor.species.startswith("phi"):
            scalar_groups[factor.species].append(index)
        else:
            ghost_groups[amplitude_group(factor.species)].append(index)
            ghost_count += 1
    angular_order = sum(f.derivative for f in factors) + ghost_count // 2
    scalar_gaussian = math.prod(_gaussian_even_moment(len(indices)) for indices in scalar_groups.values())
    common_constant = scalar_gaussian * 2 ** (ghost_count // 2)
    terms = defaultdict(complex)
    # Gaussian amplitude parity remains species-specific in both phase modes.
    # A shared additive phase balances the TOTAL scalar Fourier charge; it
    # permits charges +2 and -2 in distinct scalar species at the same neuron.
    phase_groups = (tuple(index for indices in scalar_groups.values() for index in indices),)
    if scalar_phase_mode == "independent":
        phase_groups = tuple(scalar_groups.values())
    for signs in product((-1, 1), repeat=degree):
        if any(sum(signs[index] for index in indices) != 0 for indices in phase_groups):
            continue
        coefficient = complex(common_constant)
        for factor, sign in zip(factors, signs):
            coefficient *= (1j * sign) ** factor.derivative
        for indices in ghost_groups.values():
            coefficient *= _ghost_gaussian_moment(
                tuple(factors[index] for index in indices), tuple(signs[index] for index in indices)
            )
        if coefficient == 0:
            continue
        position_counts = defaultdict(int)
        for factor, sign in zip(factors, signs):
            position_counts[factor.position] += sign
        position_sum = sum(position * count for position, count in position_counts.items())
        if position_sum == 0 and angular_order > 0:
            continue
        # Opposite signed sums differ by (-1)^n after angle averaging.
        if position_sum.real < 0 or (position_sum.real == 0 and position_sum.imag < 0):
            position_sum = -position_sum
            coefficient *= (-1) ** angular_order
        terms[position_sum] += coefficient
    harmonics = tuple(
        (position, coefficient)
        for position, coefficient in sorted(terms.items(), key=lambda item: (item[0].real, item[0].imag))
        if coefficient != 0
    )
    return FourierRecipe(degree, angular_order, harmonics)


def resolve_scalar_phase_mode(pool_mode, scalar_phase_mode):
    """The paper shares phases in its main ensemble, not in its control.

    Explicit independent phases retain the archived October 12 convention.
    Sharing phases across independent frequency banks is a different ensemble
    requiring joint phase-coupled partitions and is deliberately not exposed.
    """
    if scalar_phase_mode == "auto":
        return "shared" if pool_mode == "shared" else "independent"
    if scalar_phase_mode not in ("shared", "independent"):
        raise ValueError("scalar_phase_mode must be auto, shared or independent")
    if scalar_phase_mode == "shared" and pool_mode != "shared":
        raise ValueError("Shared scalar phases require the shared frequency mode")
    return scalar_phase_mode


@lru_cache(maxsize=32_768)
def _partition_choices(factors: tuple[Factor, ...]):
    """Blocks containing the first labelled factor, aggregated by multiplicity.

    Identical factors are grouped, avoiding enumeration of interchangeable
    labels.  The binomial weight restores their exact labelled count.
    Each amplitude species must occur an even number of times in a block.
    """
    if not factors:
        return ()
    counts = Counter(factors)
    original_counts = counts.copy()
    first = factors[0]
    counts[first] -= 1
    unique = tuple(sorted(counts, key=_sort_key))
    answer = []
    for chosen in product(*(range(counts[factor] + 1) for factor in unique)):
        if (1 + sum(chosen)) % 2:
            continue
        block_counts = dict(zip(unique, chosen))
        block_counts[first] += 1
        group_counts = Counter()
        for factor, count in block_counts.items():
            group_counts[amplitude_group(factor.species)] += count
        if any(count % 2 for count in group_counts.values()):
            continue
        block = []
        remainder = []
        multiplicity = 1
        for factor in unique:
            block.extend([factor] * block_counts[factor])
            remainder.extend([factor] * (original_counts[factor] - block_counts[factor]))
            multiplicity *= math.comb(counts[factor], block_counts[factor] - int(factor == first))
        answer.append((_canonical(block), _canonical(remainder), multiplicity))
    return tuple(answer)


@lru_cache(maxsize=256)
def _falling_factorial_coefficients(half_degree: int, blocks: int):
    """(N)_blocks / N**half_degree as a polynomial in t=1/N."""
    # Python integers prevent silent int64 overflow if the degree guard is raised.
    polynomial = [1]
    for j in range(1, blocks):
        updated = [0] * (len(polynomial) + 1)
        for power, coefficient in enumerate(polynomial):
            updated[power] += coefficient
            updated[power + 1] -= j * coefficient
        polynomial = updated
    return np.asarray([0] * (half_degree - blocks) + polynomial, dtype=float)


class FiniteMomentEngine:
    """Integrate finite-width readout polynomials in either permitted pool mode.

    ``shared`` uses one frequency for every field at each neuron index.
    ``independent-pairs`` gives each scalar and each complete beta/gamma pair
    its own frequency pool.  Gaussian coefficients remain independent across
    scalar species and ghost pairs in both modes.

    The default degree guard admits the requested two-point and ordinary
    higher stress/current probes.  A larger degree is an explicit expensive
    request, because feature partitions and Fourier signs grow rapidly.
    """

    def __init__(
        self,
        law: SpectralLaw,
        pool_mode: str = "shared",
        max_degree: int = 12,
        max_expression_products: int = 100_000,
        scalar_phase_mode: str = "independent",
    ):
        if pool_mode not in ("shared", "independent-pairs"):
            raise ValueError("pool_mode must be shared or independent-pairs.")
        self.law = law
        self.pool_mode = pool_mode
        self.scalar_phase_mode = resolve_scalar_phase_mode(pool_mode, scalar_phase_mode)
        self.max_degree = max_degree
        self.max_expression_products = max_expression_products
        self._feature_cache = {}
        self._partition_cache = {(): np.array([1.0 + 0j])}
        self._coefficient_cache = {}
        self._gaussian_cache = {(): 1.0 + 0j}

    def _shared_feature_moment(self, factors: tuple[Factor, ...]) -> complex:
        if not factors:
            return 1.0 + 0j
        if factors in self._feature_cache:
            return self._feature_cache[factors]
        if not _amplitude_parity(factors):
            return 0.0 + 0j
        if len(factors) > self.max_degree:
            raise ResourceLimitError(
                f"Elementary degree {len(factors)} exceeds max_degree={self.max_degree}. "
                "Raise the guard explicitly after a timing pilot."
            )
        recipe = _feature_recipe(factors, self.scalar_phase_mode)
        n = recipe.angular_order
        power = n - 1 - (recipe.degree - 2) * self.law.alpha
        integral = 0.0 + 0j
        for position_sum, coefficient in recipe.harmonics:
            radius = abs(position_sum)
            angle_factor = np.exp(-1j * n * np.angle(position_sum)) if radius else 1.0
            integral += coefficient * (1j ** n) * angle_factor * self.law.radial_integral(power, n, radius)
        answer = self.law.L ** (recipe.degree // 2 - 1) * integral
        self._feature_cache[factors] = answer
        return complex(answer)

    def feature_moment(self, factors: Iterable[Factor]) -> complex:
        """Joint normalized one-neuron moment, including its pool-sharing law."""
        factors = _canonical(factors)
        if self.pool_mode == "shared":
            return self._shared_feature_moment(factors)
        groups = defaultdict(list)
        for factor in factors:
            groups[amplitude_group(factor.species)].append(factor)
        return complex(math.prod(self._shared_feature_moment(_canonical(group)) for group in groups.values()))

    def feature_radial_values(self, factors: Iterable[Factor], radii):
        """Exact one-common-frequency moment conditional only on its radius.

        Gaussian amplitudes, scalar phases and the frequency angle have all
        been integrated.  Averaging these values under this law's radial
        probability density gives the shared-block ``feature_moment``.
        For independent-pairs diagrams, call this separately on each block
        belonging to one scalar or one ghost pair.  Products need independent
        radial draws per distinct block; using one radius in every block
        would change the expectation.
        """
        factors = _canonical(factors)
        radii = np.asarray(radii, dtype=float)
        if not np.all(np.isfinite(radii)) or np.any(radii <= 0):
            raise ValueError("Conditional radii must be finite and positive.")
        if not factors:
            return np.ones_like(radii, dtype=complex)
        if not _amplitude_parity(factors):
            return np.zeros_like(radii, dtype=complex)
        if len(factors) > self.max_degree:
            raise ResourceLimitError(f"Degree {len(factors)} exceeds max_degree={self.max_degree}.")
        return self.feature_recipe_radial_values(_feature_recipe(factors, self.scalar_phase_mode), radii)

    def feature_recipe_radial_values(self, recipe: FourierRecipe, radii):
        """Evaluate a compiled FourierRecipe at radii without re-expanding atoms.

        This also supports recipes rescaled by a deterministic coefficient,
        enabling the reduced sampler to deduplicate equivalent block kernels
        before making their independent radial draws.
        """
        radii = np.asarray(radii, dtype=float)
        if not np.all(np.isfinite(radii)) or np.any(radii <= 0):
            raise ValueError("Conditional radii must be finite and positive.")
        if recipe.degree == 0:
            return np.ones_like(radii, dtype=complex)
        if recipe.degree > self.max_degree:
            raise ResourceLimitError(f"Degree {recipe.degree} exceeds max_degree={self.max_degree}.")
        n = recipe.angular_order
        result = np.zeros_like(radii, dtype=complex)
        for position_sum, coefficient in recipe.harmonics:
            radius = abs(position_sum)
            angle_factor = np.exp(-1j * n * np.angle(position_sum)) if radius else 1.0
            result += coefficient * 1j ** n * angle_factor * jv(n, 2 * radius * radii)
        scale = np.exp(
            recipe.degree / 2 * self.law.log_L
            + (n - recipe.degree * self.law.alpha) * np.log(radii)
        )
        return scale * result

    def _partition_products(self, factors: tuple[Factor, ...]):
        """q_b = sum over b distinct-feature blocks of products of their means."""
        if factors in self._partition_cache:
            return self._partition_cache[factors]
        half_degree = len(factors) // 2
        result = np.zeros(half_degree + 1, dtype=complex)
        for block, remainder, multiplicity in _partition_choices(factors):
            block_mean = self._shared_feature_moment(block)
            if block_mean == 0:
                continue
            lower = self._partition_products(remainder)
            result[1 : len(lower) + 1] += multiplicity * block_mean * lower
        self._partition_cache[factors] = result
        return result

    def _shared_moment_coefficients(self, factors: tuple[Factor, ...]):
        if factors in self._coefficient_cache:
            return self._coefficient_cache[factors]
        if not factors:
            return np.array([1.0 + 0j])
        if not _amplitude_parity(factors):
            return np.array([0.0 + 0j])
        if len(factors) > self.max_degree:
            raise ResourceLimitError(f"Degree {len(factors)} exceeds max_degree={self.max_degree}.")
        half_degree = len(factors) // 2
        products_by_count = self._partition_products(factors)
        result = np.zeros(half_degree, dtype=complex)
        for blocks in range(1, half_degree + 1):
            falling = _falling_factorial_coefficients(half_degree, blocks)
            result[: len(falling)] += products_by_count[blocks] * falling
        self._coefficient_cache[factors] = result
        return result

    def moment_coefficients(self, factors: Iterable[Factor]):
        """Return constant, 1/N, 1/N**2, ... for an elementary product."""
        factors = _canonical(factors)
        if self.pool_mode == "shared":
            return self._shared_moment_coefficients(factors).copy()
        groups = defaultdict(list)
        for factor in factors:
            groups[amplitude_group(factor.species)].append(factor)
        result = np.array([1.0 + 0j])
        for group in groups.values():
            result = np.convolve(result, self._shared_moment_coefficients(_canonical(group)))
        return result

    def finite_moment(self, factors: Iterable[Factor], width: int) -> complex:
        if width < 1 or int(width) != width:
            raise ValueError("Network width must be a positive integer.")
        return complex(np.polynomial.polynomial.polyval(1 / width, self.moment_coefficients(factors)))

    def _readout_terms(self, operators: Sequence, positions: Sequence[complex]):
        if len(operators) != len(positions):
            raise ValueError("One insertion position is required per operator.")
        if not operators:
            return {(): 1.0 + 0j}
        count = math.prod(len(operator.terms) for operator in operators)
        if count > self.max_expression_products:
            raise ResourceLimitError(
                f"Readout product has {count} term combinations, exceeding "
                f"max_expression_products={self.max_expression_products}."
            )
        # Combine equivalent products before doing expensive radial integration.
        combined_terms = defaultdict(complex)
        for selected in product(*(operator.terms.items() for operator in operators)):
            multiplier = 1.0 + 0j
            factors = []
            for (atoms, coefficient), position in zip(selected, positions):
                multiplier *= coefficient
                factors.extend(Factor(atom.species, atom.derivative, complex(position)) for atom in atoms)
            combined_terms[_canonical(factors)] += multiplier
        return combined_terms

    def coefficients(self, operators: Sequence, positions: Sequence[complex]):
        """Integrate products of algebra.Polynomial readouts at fixed positions.

        ``operator.terms`` maps tuples of ``Atom(species, derivative)`` to
        coefficients.  No continuum target or normal-ordering adjustment is
        used here.  The caller chooses the readouts before comparison.
        """
        combined_terms = self._readout_terms(operators, positions)
        result = np.array([0.0 + 0j])
        for factors, multiplier in combined_terms.items():
            if multiplier == 0:
                continue
            contribution = self.moment_coefficients(factors)
            if len(contribution) > len(result):
                result = np.pad(result, (0, len(contribution) - len(result)))
            result[: len(contribution)] += multiplier * contribution
        return result

    def _gaussian_moment(self, factors: tuple[Factor, ...]) -> complex:
        """Complete elementary Wick pairing using integrated covariances.

        This directly evaluates the N=infinity elementary Gaussian limit;
        it does not compute or discard finite-width corrections afterwards.
        Repeated labels are combined with their exact pairing multiplicity.
        """
        if factors in self._gaussian_cache:
            return self._gaussian_cache[factors]
        if len(factors) % 2 or not _amplitude_parity(factors):
            return 0.0 + 0j
        if len(factors) > self.max_degree:
            raise ResourceLimitError(f"Degree {len(factors)} exceeds max_degree={self.max_degree}.")
        first = factors[0]
        counts = Counter(factors[1:])
        answer = 0.0 + 0j
        for second, multiplicity in counts.items():
            contraction = self.feature_moment((first, second))
            if contraction == 0:
                continue
            remaining = list(factors[1:])
            remaining.remove(second)
            answer += multiplicity * contraction * self._gaussian_moment(tuple(remaining))
        self._gaussian_cache[factors] = answer
        return complex(answer)

    def gaussian_correlator(self, operators: Sequence, positions: Sequence[complex]) -> complex:
        """Evaluate only the elementary Gaussian limit at the same regulator."""
        return complex(sum(
            multiplier * self._gaussian_moment(factors)
            for factors, multiplier in self._readout_terms(operators, positions).items()
            if multiplier != 0
        ))

    def correlator(self, operators: Sequence, positions: Sequence[complex], width: int) -> complex:
        if width < 1 or int(width) != width:
            raise ValueError("Network width must be a positive integer.")
        return complex(np.polynomial.polynomial.polyval(1 / width, self.coefficients(operators, positions)))

    def diagnostics(self):
        """Local cache sizes and numerical scope for result metadata."""
        return {
            "pool_mode": self.pool_mode,
            "scalar_phase_mode": self.scalar_phase_mode,
            "quadrature_order": self.law.order,
            "max_degree": self.max_degree,
            "feature_moments": len(self._feature_cache),
            "partition_states": len(self._partition_cache),
            "finite_moment_polynomials": len(self._coefficient_cache),
            "gaussian_moments": len(self._gaussian_cache),
            "feature_recipe_cache": _feature_recipe.cache_info()._asdict(),
        }
