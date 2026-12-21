"""Finite feature-index coefficients for actual reciprocal-coset readouts.

The compiler accepts rational elementary-normal polynomials in the historical
``xi, p, q`` representation.  It integrates independent Gaussian amplitudes,
then joint scalar phases and common frequency angles.  No current-algebra
target is imported.  The finite radial integrals retain both endpoints.

``s`` denotes xi/sqrt(lambda)=-i*partial(phi); ``p=-beta`` and ``q=-gamma``.
The ``lambdas`` dictionary supplies the square of xi's scalar coefficient.
The default ghost law is the draft's asymmetric normalization. Historical
symmetric ghosts are a separately named convention.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
from itertools import product
from math import comb, factorial, prod
from pathlib import Path
import sys
import time

import numpy as np
from scipy.special import jv, logsumexp, roots_legendre

F = Fraction
ZERO = (F(0), F(0))
ONE = (F(1), F(0))


def rational_complex(value):
    if isinstance(value, tuple):
        return F(value[0]), F(value[1])
    if isinstance(value, (F, int)):
        return F(value), F(0)
    return F(float(value.real)), F(float(value.imag))


def add_coefficient(left, right):
    return left[0] + right[0], left[1] + right[1]


def multiply_coefficient(left, right):
    return left[0] * right[0] - left[1] * right[1], left[0] * right[1] + left[1] * right[0]


def _add_term(table, key, coefficient):
    table[key] = add_coefficient(table.get(key, ZERO), coefficient)


def _parity(monomial):
    return frozenset(sid for sid, count in Counter(sid for _, sid, _ in monomial).items() if count % 2)


@dataclass
class CompiledObservable:
    """Canonical readout expression, with laws recorded before integration."""
    expression: dict
    insertions: int
    sharing: str
    ghost_convention: str
    scalar_phases: str
    diagnostics: dict


def compile_observable(polys, lambdas, *, sharing="shared", ghost_convention="draft",
                       scalar_phases="shared", reporter=None):
    """Compile rational readouts by amplitude-parity meet-in-the-middle joins.

    A group key retains each independent amplitude species, even when multiple
    species have identical field patterns. Species names can then be removed
    because all amplitude laws coincide. This does not factor shared frequencies.
    """
    if sharing not in ("shared", "independent-pairs"):
        raise ValueError("Unknown sharing rule")
    if ghost_convention not in ("draft", "symmetric"):
        raise ValueError("Unknown ghost convention")
    if scalar_phases not in ("shared", "independent"):
        raise ValueError("Unknown scalar phase rule")
    if sharing != "shared" and scalar_phases != "independent":
        raise ValueError("Independent frequency banks require independent scalar phases")
    started = time.perf_counter()
    split = len(polys) // 2

    def half_choices(operators, offset, allowed=None):
        result = defaultdict(list)
        for choice in product(*(operator.items() for operator in operators)):
            signature = frozenset()
            coefficient = ONE
            for monomial, value in choice:
                signature = signature.symmetric_difference(_parity(monomial))
                coefficient = multiply_coefficient(coefficient, rational_complex(value))
            if allowed is not None and signature not in allowed:
                continue
            fields = tuple((kind, sid, derivative, offset + insertion)
                           for insertion, (monomial, _) in enumerate(choice)
                           for kind, sid, derivative in monomial)
            result[signature].append((fields, coefficient))
        return result

    left = half_choices(polys[:split], 0)
    right = half_choices(polys[split:], split, left)
    compatible = sum(len(rows) * len(right.get(signature, ())) for signature, rows in left.items())
    expression = {}
    progress = reporter.task(total=compatible or None, description="Canonical amplitude products", unit="products") if reporter else None
    try:
        for signature, rows in left.items():
            for fields_left, coefficient_left in rows:
                for fields_right, coefficient_right in right.get(signature, ()):
                    groups = defaultdict(list)
                    for kind, sid, derivative, position in fields_left + fields_right:
                        groups[(kind == "s", sid)].append((kind, derivative, position))
                    coefficient = multiply_coefficient(coefficient_left, coefficient_right)
                    scalar_factor = prod(F(lambdas[sid]) ** (len(fields) // 2)
                                         for (scalar, sid), fields in groups.items() if scalar)
                    coefficient = multiply_coefficient(coefficient, (scalar_factor, F(0)))
                    key = tuple(sorted(tuple(sorted(fields)) for fields in groups.values()))
                    _add_term(expression, key, coefficient)
                    if progress is not None:
                        progress.advance()
    except KeyboardInterrupt:
        if progress is not None:
            progress.cancel()
        raise
    except BaseException:
        if progress is not None:
            progress.fail()
        raise
    else:
        if progress is not None:
            progress.complete()
    expression = {key: value for key, value in expression.items() if value != ZERO}
    return CompiledObservable(expression, len(polys), sharing, ghost_convention, scalar_phases,
                              {"raw_products": prod(len(p) for p in polys), "compatible_products": compatible,
                               "canonical_products": len(expression), "compile_seconds": time.perf_counter() - started})


def _canonical_atoms(atoms):
    """Relabel amplitude groups while preserving their whole factor pattern."""
    groups = defaultdict(list)
    for kind, group, derivative, insertion in atoms:
        groups[group].append((kind, derivative, insertion))
    patterns = sorted(tuple(sorted(fields)) for fields in groups.values())
    return tuple((kind, group, derivative, insertion)
                 for group, pattern in enumerate(patterns)
                 for kind, derivative, insertion in pattern)


def _atoms_from_groups(groups):
    return tuple((kind, group, derivative, insertion)
                 for group, pattern in enumerate(groups)
                 for kind, derivative, insertion in pattern)


@lru_cache(maxsize=65536)
def _block_choices(atoms):
    """Parity-admissible first-block choices with identical-factor multiplicity."""
    counts = Counter(atoms)
    first = atoms[0]
    groups = defaultdict(list)
    for atom in sorted(counts):
        groups[atom[1]].append(atom)
    selections = []
    for group, fields in groups.items():
        options = []
        for chosen in product(*(range(counts[field] + 1) for field in fields)):
            total = sum(chosen)
            if total % 2 or (group == first[1] and chosen[fields.index(first)] == 0):
                continue
            block, remainder = [], []
            multiplicity = 1
            for atom, count in zip(fields, chosen):
                block.extend([atom] * count)
                remainder.extend([atom] * (counts[atom] - count))
                multiplicity *= comb(counts[atom] - int(atom == first), count - int(atom == first))
            options.append((tuple(block), tuple(remainder), multiplicity))
        selections.append(options)
    result = []
    for choices in product(*selections):
        block = tuple(atom for b, _, _ in choices for atom in b)
        remainder = tuple(atom for _, r, _ in choices for atom in r)
        multiplicity = prod(count for _, _, count in choices)
        result.append((_canonical_atoms(block), _canonical_atoms(remainder), multiplicity))
    return tuple(result)


def _even_gaussian(count):
    return prod(range(1, count, 2)) if count % 2 == 0 else 0


@lru_cache(maxsize=65536)
def _group_fourier(pattern, insertions, ghost_convention, scalar_phases):
    """Integrate one amplitude species before combining its common frequency.

    Dyadic Gaussian/Fourier coefficients are computed with integers and powers
    of i; Fraction preserves all exact cancellations in the returned recipe.
    """
    n = len(pattern)
    scalar = pattern[0][0] == "s"
    out = {}
    for signs in product((-1, 1), repeat=n):
        phase_charge = sum(signs) if scalar else 0
        if scalar and scalar_phases == "independent" and phase_charge:
            continue
        wave = [0] * insertions
        derivative_factor = 1 + 0j
        for (kind, derivative, insertion), sign in zip(pattern, signs):
            wave[insertion] += sign
            derivative_factor *= (1j * sign) ** (derivative + int(scalar))
        if scalar:
            value = (-1j) ** n * _even_gaussian(n) * derivative_factor
        else:
            coefficients = [1 + 0j]
            for (kind, _, _), sign in zip(pattern, signs):
                if kind == "p":
                    a, b = 1j * sign, -1j
                else:
                    a, b = 1, sign
                updated = [0j] * (len(coefficients) + 1)
                for j, coefficient in enumerate(coefficients):
                    updated[j] += coefficient * a
                    updated[j + 1] += coefficient * b
                coefficients = updated
            gaussian = sum(value * _even_gaussian(n - j) * _even_gaussian(j)
                           for j, value in enumerate(coefficients))
            value = gaussian * derivative_factor / 2 ** (n // 2)
            if ghost_convention == "symmetric":
                # beta_symmetric=e^(+i pi/4) beta_draft and gamma vice versa.
                # Even group degree makes the exponent an integer power of i.
                charge = sum(1 if kind == "p" else -1 for kind, _, _ in pattern)
                value *= 1j ** (charge // 2)
        if value:
            _add_term(out, (phase_charge, tuple(wave)), rational_complex(value))
    return {key: value for key, value in out.items() if value != ZERO}


@lru_cache(maxsize=65536)
def feature_recipe(atoms, insertions, ghost_convention="draft", scalar_phases="shared"):
    """One joint feature block as exact coefficients times radial symbols."""
    groups = defaultdict(list)
    power = 0
    ghost_count = 0
    for kind, group, derivative, insertion in atoms:
        groups[group].append((kind, derivative, insertion))
        power += derivative + int(kind == "s")
        ghost_count += kind != "s"
    power += ghost_count // 2
    if any(len(pattern) % 2 for pattern in groups.values()):
        return {}
    combined = {(0, (0,) * insertions): ONE}
    for pattern in groups.values():
        local = _group_fourier(tuple(sorted(pattern)), insertions, ghost_convention, scalar_phases)
        updated = {}
        for (charge, wave), coefficient in combined.items():
            for (other_charge, other_wave), other in local.items():
                key = charge + other_charge, tuple(a + b for a, b in zip(wave, other_wave))
                _add_term(updated, key, multiply_coefficient(coefficient, other))
        combined = {key: value for key, value in updated.items() if value != ZERO}
    out = {}
    angular_factor = rational_complex(1j ** power)
    for (charge, wave), coefficient in combined.items():
        if charge or (not any(wave) and power > 0):
            continue
        coefficient = multiply_coefficient(coefficient, angular_factor)
        if next((x for x in wave if x), 1) < 0:
            wave = tuple(-x for x in wave)
            coefficient = multiply_coefficient(coefficient, (F((-1) ** power), F(0)))
        _add_term(out, (len(atoms) // 2, power, wave), coefficient)
    return {key: value for key, value in out.items() if value != ZERO}


@lru_cache(maxsize=128)
def falling_coefficients(half_degree, blocks):
    coefficients = [1]
    for j in range(blocks):
        updated = [0] * (len(coefficients) + 1)
        for index, value in enumerate(coefficients):
            updated[index] += value
            updated[index + 1] -= j * value
        coefficients = updated
    while len(coefficients) > 1 and coefficients[-1] == 0:
        coefficients.pop()
    return tuple([0] * (half_degree - blocks) + coefficients)


class RadialEvaluator:
    """Vector-alpha quadrature and exact finite-index polynomial assembly.

    ``coefficients`` returns axes (inverse-width degree, alpha). Long-double
    accumulation and absolute-term sums expose cancellation. Comparing two
    independent quadrature orders supplies the integration diagnostic; it is
    not a rigorous error bound or sampling uncertainty.
    """
    def __init__(self, alphas, positions, *, ir=.03, uv=80., epsilon=.15,
                 regulator="smooth-ir", order=24, p0=1.):
        self.alphas = np.asarray(alphas, dtype=np.longdouble)
        self.positions = tuple(complex(z) for z in positions)
        self.ir, self.uv, self.epsilon, self.regulator = ir, uv, epsilon, regulator
        self.order, self.p0 = order, p0
        if not 0 < ir < uv or epsilon < 0 or p0 <= 0:
            raise ValueError("Invalid finite annulus")
        if regulator not in ("exponential", "smooth-ir", "symmetric"):
            raise ValueError("Unknown regulator")
        self.radials, self.blocks, self.partitions, self.moments = {}, {}, {}, {}
        self.radial_absolute, self.block_absolute = {}, {}
        self.partition_absolute, self.moment_absolute = {}, {}
        self.maximum_reduction_terms = 1
        self._quadrature_cache = {}
        p, weight = self.quadrature(0.)
        logs = (np.log(weight)[None, :] + 2 * self.alphas[:, None] * np.log(p[None, :] / p0)
                + self.log_regulator(p)[None, :] - np.log(p)[None, :])
        self.log_L = logsumexp(logs, axis=1)

    def log_regulator(self, p):
        out = -self.epsilon * p
        if self.epsilon == 0:
            return np.zeros_like(p)
        if self.regulator == "smooth-ir":
            out = out + np.log(-np.expm1(-p / self.epsilon))
        elif self.regulator == "symmetric":
            out = out - self.epsilon / p
        return out

    def quadrature(self, radius):
        # Each panel spans at most roughly one oscillation of the highest wave.
        # Log panels separately resolve extreme-alpha endpoint concentration.
        panels = max(1, int(np.ceil((self.uv - self.ir) * radius / np.pi)))
        if panels not in self._quadrature_cache:
            endpoints = np.unique(np.r_[np.geomspace(self.ir, self.uv, max(2, int(np.ceil(np.log(self.uv / self.ir) / .2)) + 1)),
                                         np.linspace(self.ir, self.uv, panels + 1)])
            x, w = roots_legendre(self.order)
            half = np.diff(endpoints) / 2
            p = ((endpoints[1:] + endpoints[:-1])[:, None] / 2 + half[:, None] * x).ravel()
            weight = (half[:, None] * w).ravel()
            self._quadrature_cache[panels] = p.astype(np.longdouble), weight.astype(np.longdouble)
            self.maximum_reduction_terms = max(self.maximum_reduction_terms, len(p))
        return self._quadrature_cache[panels]

    def radial(self, symbol):
        if symbol not in self.radials:
            half_degree, power, wave = symbol
            z = sum(value * point for value, point in zip(wave, self.positions))
            radius = abs(z)
            if radius == 0 and power:
                answer = np.zeros(len(self.alphas), dtype=np.clongdouble)
                absolute = np.zeros(len(self.alphas), dtype=np.longdouble)
            else:
                p, weight = self.quadrature(radius)
                log_weight = (np.log(weight)[None, :] + self.log_regulator(p)[None, :]
                              + (power - 1) * np.log(p)[None, :]
                              + (half_degree - 1) * self.log_L[:, None]
                              - 2 * (half_degree - 1) * self.alphas[:, None] * np.log(p[None, :] / self.p0))
                bessel = jv(power, np.asarray(2 * radius * p, dtype=float)).astype(np.longdouble)
                angle = np.clongdouble(np.exp(-1j * power * np.angle(z))) if radius else np.clongdouble(1)
                integrand = np.exp(log_weight) * bessel[None, :]
                answer = np.sum(integrand, axis=1) * angle
                absolute = np.sum(abs(integrand), axis=1)
            self.radials[symbol] = answer
            self.radial_absolute[symbol] = absolute
        return self.radials[symbol]

    def block(self, atoms, observable):
        key = atoms, observable.ghost_convention, observable.scalar_phases
        if key not in self.blocks:
            recipe = feature_recipe(atoms, observable.insertions, observable.ghost_convention, observable.scalar_phases)
            value = np.zeros(len(self.alphas), dtype=np.clongdouble)
            absolute = np.zeros(len(self.alphas), dtype=np.longdouble)
            for symbol, coefficient in recipe.items():
                c = np.clongdouble(float(coefficient[0])) + 1j * np.clongdouble(float(coefficient[1]))
                value += c * self.radial(symbol)
                absolute += abs(c) * self.radial_absolute[symbol]
            self.blocks[key] = value
            self.block_absolute[key] = absolute
            self.maximum_reduction_terms = max(self.maximum_reduction_terms, len(recipe))
        return self.blocks[key]

    def partition_products(self, atoms, observable):
        key = atoms, observable.ghost_convention, observable.scalar_phases
        if key not in self.partitions:
            result = np.zeros((len(atoms) // 2 + 1, len(self.alphas)), dtype=np.clongdouble)
            absolute = np.zeros_like(result.real)
            if not atoms:
                result[0] = 1
                absolute[0] = 1
            else:
                for block, remainder, multiplicity in _block_choices(atoms):
                    block_value = self.block(block, observable)
                    block_key = block, observable.ghost_convention, observable.scalar_phases
                    if not np.any(block_value) and not np.any(self.block_absolute[block_key]):
                        continue
                    lower = self.partition_products(remainder, observable)
                    result[1:len(lower) + 1] += multiplicity * block_value[None, :] * lower
                    lower_key = remainder, observable.ghost_convention, observable.scalar_phases
                    absolute[1:len(lower) + 1] += (multiplicity * self.block_absolute[block_key][None, :]
                                                  * self.partition_absolute[lower_key])
                self.maximum_reduction_terms = max(self.maximum_reduction_terms, len(_block_choices(atoms)))
            self.partitions[key] = result
            self.partition_absolute[key] = absolute
        return self.partitions[key]

    def moment(self, atoms, observable):
        key = atoms, observable.sharing, observable.ghost_convention, observable.scalar_phases
        if key not in self.moments:
            if observable.sharing == "independent-pairs" and len({atom[1] for atom in atoms}) > 1:
                groups = defaultdict(list)
                for atom in atoms:
                    groups[atom[1]].append(atom)
                result = np.ones((1, len(self.alphas)), dtype=np.clongdouble)
                absolute = np.ones_like(result.real)
                for group in groups.values():
                    group = _canonical_atoms(group)
                    other = self.moment(group, observable)
                    other_key = group, observable.sharing, observable.ghost_convention, observable.scalar_phases
                    other_absolute = self.moment_absolute[other_key]
                    updated = np.zeros((len(result) + len(other) - 1, len(self.alphas)), dtype=np.clongdouble)
                    updated_absolute = np.zeros_like(updated.real)
                    for j, row in enumerate(result):
                        updated[j:j + len(other)] += row * other
                        updated_absolute[j:j + len(other)] += absolute[j] * other_absolute
                    result = updated
                    absolute = updated_absolute
            else:
                half_degree = len(atoms) // 2
                result = np.zeros((max(1, half_degree), len(self.alphas)), dtype=np.clongdouble)
                absolute = np.zeros_like(result.real)
                if not atoms:
                    result[0] = 1
                    absolute[0] = 1
                else:
                    products_by_count = self.partition_products(atoms, observable)
                    partition_key = atoms, observable.ghost_convention, observable.scalar_phases
                    absolute_products = self.partition_absolute[partition_key]
                    for blocks in range(1, half_degree + 1):
                        for degree, multiplier in enumerate(falling_coefficients(half_degree, blocks)):
                            result[degree] += multiplier * products_by_count[blocks]
                            absolute[degree] += abs(multiplier) * absolute_products[blocks]
            self.moments[key] = result
            self.moment_absolute[key] = absolute
        return self.moments[key]

    def coefficients(self, observable, reporter=None):
        if observable.insertions > len(self.positions):
            raise ValueError("One separated position per insertion is required")
        size = max((sum(map(len, groups)) // 2 for groups in observable.expression), default=1)
        result = np.zeros((max(1, size), len(self.alphas)), dtype=np.clongdouble)
        absolute = np.zeros_like(result.real)
        items = list(observable.expression.items())
        iterator = reporter.track(items, description="Joint feature coefficients", unit="patterns") if reporter else items
        for groups, coefficient in iterator:
            atoms = _atoms_from_groups(groups)
            moment = self.moment(atoms, observable)
            c = np.clongdouble(float(coefficient[0])) + 1j * np.clongdouble(float(coefficient[1]))
            term = c * moment
            result[:len(term)] += term
            key = atoms, observable.sharing, observable.ghost_convention, observable.scalar_phases
            absolute[:len(term)] += abs(c) * self.moment_absolute[key]
        reduction_count = max(1, self.maximum_reduction_terms, len(items))
        # A deliberately conservative operation-count indicator includes
        # quadrature summation, Fourier sums and all polynomial products.
        # It does not bound Bessel evaluation or quadrature truncation error.
        reduction_count *= max(4, 4 * size)
        gamma = reduction_count * np.finfo(np.longdouble).eps
        gamma = gamma / (1 - gamma) if gamma < 1 else np.inf
        cache_bytes = sum(value.nbytes for cache in
                          (self.radials, self.blocks, self.partitions, self.moments,
                           self.radial_absolute, self.block_absolute, self.partition_absolute, self.moment_absolute)
                          for value in cache.values())
        return result, {"absolute_term_sum": absolute,
                        "roundoff_indicator": absolute * gamma,
                        "roundoff_scope": "conservative propagated absolute products times operation-count gamma; excludes quadrature truncation and special-function error",
                        "maximum_reduction_terms": self.maximum_reduction_terms,
                        "numeric_cache_bytes": cache_bytes,
                        "accumulation_dtype": np.dtype(np.longdouble).name,
                        "accumulation_epsilon": float(np.finfo(np.longdouble).eps),
                        "extra_precision_over_float64": bool(np.finfo(np.longdouble).eps < np.finfo(float).eps),
                        "radial_integrals": len(self.radials), "joint_blocks": len(self.blocks),
                        "partition_states": len(self.partitions), "quadrature_order": self.order}


def evaluate_coefficients(compiled, alphas, positions, **options):
    """Convenience API; reuse RadialEvaluator directly for a whole probe bank."""
    return RadialEvaluator(alphas, positions, **options).coefficients(compiled)


def independent_reference(polys, lambdas, positions, law, width=None, *, sharing="shared",
                          scalar_phases="shared", ghost_convention="draft"):
    """Small-case check using the earlier independent generic index recurrence.

    ``law`` is a spectral.SpectralLaw object. This deliberately expands the raw
    polynomial products, so use direct readouts/small parent probes rather than
    full coset stress cubes. No production coefficient cache is consulted.
    """
    directory = str(Path(__file__).resolve().parent.parent)
    if directory not in sys.path:
        sys.path.insert(0, directory)
    from algebra import Atom, Polynomial
    from moments import FiniteMomentEngine
    converted = []
    for poly in polys:
        terms = []
        for monomial, coefficient in poly.items():
            real, imaginary = rational_complex(coefficient)
            value = complex(float(real), float(imaginary))
            atoms = []
            for kind, species, derivative in monomial:
                if kind == "s":
                    atoms.append(Atom("phi" + species, derivative + 1))
                    value *= -1j * np.sqrt(float(lambdas[species]))
                else:
                    atoms.append(Atom(("beta" if kind == "p" else "gamma") + species, derivative))
                    value *= -1
                    if ghost_convention == "symmetric":
                        value *= np.exp((1 if kind == "p" else -1) * 1j * np.pi / 4)
            terms.append((value, tuple(atoms)))
        converted.append(Polynomial.from_terms(terms))
    engine = FiniteMomentEngine(law, pool_mode=sharing, scalar_phase_mode=scalar_phases)
    coefficients = engine.coefficients(converted, positions)
    if width is None:
        return coefficients
    return complex(np.polynomial.polynomial.polyval(1 / width, coefficients))
