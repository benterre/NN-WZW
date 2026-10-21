"""Exact p/q coordinate transport u=p+q, v=q-p for Gaussian integration.

This preserves the draft neural features pointwise: p=(u-v)/2, q=(u+v)/2.
The real Gaussian amplitudes combine into b-i*c and b+i*c; consequently only
charge-balanced u/v moments survive, even conditional on shared W. This is an
arithmetic coordinate change, not a new ensemble or a ghost phase convention.
"""
from collections import defaultdict
from functools import lru_cache
from itertools import product
from math import factorial

import shared_coefficients as core
from dag_engine import GraphBuilder


@lru_cache(maxsize=65536)
def group_fourier(pattern, insertions, scalar_phases="shared"):
    if pattern[0][0] == "s":
        return core._group_fourier(pattern, insertions, "draft", scalar_phases)
    number_u = sum(kind == "u" for kind, _, _ in pattern)
    number_v = sum(kind == "v" for kind, _, _ in pattern)
    if number_u != number_v:
        return {}
    result = {}
    for signs in product((-1, 1), repeat=len(pattern)):
        wave = [0]*insertions
        coefficient = core.F(factorial(number_u)), core.F(0)
        for (kind, derivative, slot), sign in zip(pattern, signs):
            wave[slot] += sign
            unit = (1+1j*sign if kind == "u" else 1-1j*sign)*(1j*sign)**derivative
            coefficient = core.multiply_coefficient(coefficient, core.rational_complex(unit))
        if coefficient != core.ZERO:
            core._add_term(result, (0, tuple(wave)), coefficient)
    return {key: value for key, value in result.items() if value != core.ZERO}


def feature_recipe(atoms, insertions, ghost_convention="draft", scalar_phases="shared"):
    if not any(atom[0] in ("u", "v") for atom in atoms):
        return core.feature_recipe(atoms, insertions, ghost_convention, scalar_phases)
    if ghost_convention != "draft":
        raise ValueError("Charged coordinates are derived for the chosen draft normalization")
    groups = defaultdict(list)
    power = ghost_count = 0
    for kind, species, derivative, slot in atoms:
        groups[species].append((kind, derivative, slot))
        power += derivative + int(kind == "s")
        ghost_count += kind != "s"
    power += ghost_count//2
    combined = {(0, (0,)*insertions): core.ONE}
    for fields in groups.values():
        local = group_fourier(tuple(sorted(fields)), insertions, scalar_phases)
        updated = {}
        for (charge, wave), coefficient in combined.items():
            for (other_charge, other_wave), value in local.items():
                key = charge+other_charge, tuple(a+b for a, b in zip(wave, other_wave))
                core._add_term(updated, key, core.multiply_coefficient(coefficient, value))
        combined = {key: value for key, value in updated.items() if value != core.ZERO}
        if not combined:
            return {}
    result = {}
    angular = core.rational_complex(1j**power)
    for (charge, wave), coefficient in combined.items():
        if charge or (not any(wave) and power > 0):
            continue
        value = core.multiply_coefficient(coefficient, angular)
        if next((v for v in wave if v), 1) < 0:
            wave = tuple(-v for v in wave)
            value = core.multiply_coefficient(value, (core.F((-1)**power), core.F(0)))
        core._add_term(result, (len(atoms)//2, power, wave), value)
    return {key: value for key, value in result.items() if value != core.ZERO}


class ChargedGraphBuilder(GraphBuilder):
    def block(self, atoms):
        if atoms not in self.blocks:
            recipe = feature_recipe(atoms, self.observable.insertions,
                                    self.observable.ghost_convention, self.observable.scalar_phases)
            self.blocks[atoms] = self.linear((self.intern(("radial", symbol)), value)
                                             for symbol, value in recipe.items())
        return self.blocks[atoms]


def compile_charged(observable):
    """Use the original feature-partition recurrence with transported blocks."""
    from dag_engine import ArithmeticGraph, _prune
    builder = ChargedGraphBuilder(observable)
    size = max((sum(map(len, groups))//2 for groups in observable.expression), default=1)
    rows = [[] for _ in range(max(1, size))]
    for groups, coefficient in observable.expression.items():
        for degree, child in enumerate(builder.moment(core._atoms_from_groups(groups))):
            if child:
                rows[degree].append((child, coefficient))
    outputs = tuple(builder.linear(terms) for terms in rows)
    nodes, outputs, references = _prune(builder.nodes, outputs)
    return ArithmeticGraph(nodes, outputs, references,
        {"insertions": observable.insertions, "coordinate_change": "u=p+q;v=q-p, exact draft field transport",
         "exact_zero_degrees": [j for j, root in enumerate(outputs) if nodes[root][0] == "zero"]})
