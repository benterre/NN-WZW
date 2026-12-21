"""Use the project's existing exact u=p+q, v=q-p integration coordinates.

This is a linear transport of the same draft fields, not a ghost-normalization
change. PairGraphBuilder already supports these coordinates. The helpers here
transport Gaussian limit checks and the stable Gaussian intercept in the same
way; finite-width coefficients still come from the complete index graph.
"""
from collections import Counter, defaultdict
from fractions import Fraction
from functools import lru_cache
import math

from gaussian_paths import GaussianReadoutEvaluator
from shared_coefficients import _canonical_atoms, _atoms_from_groups
from charged_features import feature_recipe


class TransportedGaussianEvaluator(GaussianReadoutEvaluator):
    def pair(self, atoms, compiled):
        key = atoms, compiled.insertions, compiled.ghost_convention, compiled.scalar_phases
        if key not in self.pair_cache:
            import numpy as np
            value = 0j
            for (_, harmonic, wave), coefficient in feature_recipe(
                atoms, compiled.insertions, compiled.ghost_convention, compiled.scalar_phases
            ).items():
                point = sum(z*charge for z, charge in zip(self.positions, wave))
                radius = abs(point)
                if radius == 0 and harmonic:
                    continue
                radial = self.law.radial_integral(harmonic-1, harmonic, radius)
                value += complex(float(coefficient[0]), float(coefficient[1]))*radial*np.exp(-1j*harmonic*np.angle(point))
            self.pair_cache[key] = value
        return self.pair_cache[key]

    def moment(self, atoms, compiled):
        key = atoms, compiled.ghost_convention, compiled.scalar_phases
        if key not in self.moment_cache:
            if not atoms:
                return 1.+0j
            first, rest = atoms[0], atoms[1:]
            value = 0j
            for second, multiplicity in Counter(rest).items():
                if second[1] != first[1]:
                    continue
                if first[0] != "s" and first[0] == second[0]:
                    continue
                pair = self.pair(_canonical_atoms((first, second)), compiled)
                if pair:
                    remaining = list(rest); remaining.remove(second)
                    value += multiplicity*pair*self.moment(_canonical_atoms(remaining), compiled)
            self.moment_cache[key] = value
        return self.moment_cache[key]


def continuum_moment(observable, positions):
    """Contract transported elementary fields; no stress/CFT formula enters."""
    def pair(a, b):
        kind, d, slot = a; other, e, second = b
        if slot == second:
            return 0j
        if kind == other == "s":
            sign, pole = 1, 2
        elif (kind, other) in (("p", "q"), ("u", "v")):
            sign, pole = (-1 if kind == "p" else -2), 1
        elif (kind, other) in (("q", "p"), ("v", "u")):
            sign, pole = (1 if kind == "q" else 2), 1
        else:
            return 0j
        return sign*(-1)**d*math.factorial(pole+d+e-1)/math.factorial(pole-1)/(positions[slot]-positions[second])**(pole+d+e)

    @lru_cache(maxsize=None)
    def wick(group):
        if not group:return 1.+0j
        return sum(pair(group[0], group[i])*wick(group[1:i]+group[i+1:]) for i in range(1, len(group)))

    terms = [complex(float(c[0]), float(c[1]))*math.prod(wick(g) for g in groups)
             for groups, c in observable.expression.items()]
    return complex(math.fsum(x.real for x in terms), math.fsum(x.imag for x in terms))


def untransport_pair_polynomial(observable):
    """Exact finite-law control in p/q coordinates, used only for small TTT.

    Conditional covariances obey qq=-pp and qp=-pq in the draft features,
    including all derivatives. Thus uv=-2pp+2pq, vu=-2pp-2pq. No angular or
    frequency average is taken in this identity.
    """
    from dataclasses import replace
    result = defaultdict(lambda: [Fraction(0), Fraction(0)])
    for groups, coefficient in observable.expression.items():
        polynomial = {(): Fraction(1)}
        for group in groups:
            a, b = group
            if a[0] not in ("u", "v"):
                choices = [(group, Fraction(1))]
            elif a[0] == b[0]:
                choices = []
            else:
                pp = tuple(sorted((("p", *a[1:]), ("p", *b[1:]))))
                pq = tuple(sorted((("p", *a[1:]), ("q", *b[1:]))))
                choices = [(pp, Fraction(-2)), (pq, Fraction(2 if a[0] == "u" else -2))]
            updated = defaultdict(Fraction)
            for monomial, weight in polynomial.items():
                for pattern, factor in choices:
                    updated[tuple(sorted((*monomial, pattern)))] += weight*factor
            polynomial = {k: v for k, v in updated.items() if v}
        for monomial, weight in polynomial.items():
            result[monomial][0] += weight*Fraction(coefficient[0])
            result[monomial][1] += weight*Fraction(coefficient[1])
    return replace(observable, expression={k: tuple(v) for k, v in result.items() if any(v)})
