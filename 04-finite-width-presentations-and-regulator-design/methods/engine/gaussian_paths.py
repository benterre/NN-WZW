"""Regulator paths of the actual readouts after analytic width removal.

Only elementary Wick pairings enter this explicit Gaussian limit.  Finite-width
results MUST use shared_coefficients instead.  Pair integrals use the earlier
independently tested endpoint-preserving radial integration-by-parts routine.
No WZW target is returned by the forward evaluator.
"""
from collections import Counter
from functools import lru_cache
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from spectral import SpectralLaw
from shared_coefficients import _canonical_atoms, _atoms_from_groups, feature_recipe


class GaussianReadoutEvaluator:
    def __init__(self, positions, *, ir, uv, epsilon, regulator, order=32):
        self.positions = tuple(positions)
        self.law = SpectralLaw(0., epsilon, ir, uv, regulator, order)
        self.pair_cache = {}
        self.moment_cache = {}

    def pair(self, atoms, compiled):
        key = atoms, compiled.insertions, compiled.ghost_convention, compiled.scalar_phases
        if key not in self.pair_cache:
            recipe = feature_recipe(atoms, compiled.insertions,
                                    compiled.ghost_convention, compiled.scalar_phases)
            value = 0j
            for (half_degree, harmonic, wave), coefficient in recipe.items():
                assert half_degree == 1
                point = sum(z * charge for z, charge in zip(self.positions, wave))
                radius = abs(point)
                if radius == 0 and harmonic:
                    continue
                radial = self.law.radial_integral(harmonic - 1, harmonic, radius)
                value += complex(float(coefficient[0]), float(coefficient[1])) * radial * np.exp(-1j * harmonic * np.angle(point))
            self.pair_cache[key] = value
        return self.pair_cache[key]

    def moment(self, atoms, compiled):
        key = atoms, compiled.ghost_convention, compiled.scalar_phases
        if key not in self.moment_cache:
            if not atoms:
                self.moment_cache[key] = 1.+0j
                return 1.+0j
            first, rest = atoms[0], atoms[1:]
            # These elementary Gaussian zero covariances are independently
            # established for every alpha and finite radial profile.  This
            # pruning is valid ONLY here, after analytic width removal.
            counts = Counter((a[0], a[1]) for a in atoms)
            ghosts = {group for kind, group in counts if kind != "s"}
            if any(counts["p", group] != counts["q", group] for group in ghosts):
                self.moment_cache[key] = 0j
                return 0j
            value = 0j
            for second, multiplicity in Counter(rest).items():
                if second[1] != first[1]:
                    continue
                if first[0] != "s" and first[0] == second[0]:
                    continue
                pair_value = self.pair(_canonical_atoms((first, second)), compiled)
                remaining = list(rest)
                remaining.remove(second)
                value += multiplicity * pair_value * self.moment(_canonical_atoms(remaining), compiled)
            self.moment_cache[key] = value
        return self.moment_cache[key]

    def evaluate(self, compiled):
        terms = [complex(float(c[0]), float(c[1])) * self.moment(_atoms_from_groups(groups), compiled)
                 for groups, c in compiled.expression.items()]
        # Separate compensated real/imaginary summation is sufficient for this
        # Gaussian-only path. Refinement remains an empirical integration check.
        import math
        return complex(math.fsum(v.real for v in terms), math.fsum(v.imag for v in terms))
