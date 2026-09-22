"""Exact endpoint Wirtinger derivatives of finite-annulus radial recipes.

The derivative is applied before any engineering/generator normalization.
Every frequency wave is retained, including non-translation-invariant terms.
"""
from fractions import Fraction
from collections import defaultdict


def differentiate_recipe(recipe, slot, order=1):
    if slot not in range(4) or not isinstance(order, int) or order < 0:
        raise ValueError('Use endpoint 0..3 and a nonnegative integer order')
    result = dict(recipe)
    for _ in range(order):
        out = defaultdict(lambda: (Fraction(0), Fraction(0)))
        for (degree, factors), coefficient in result.items():
            for index, (multiplicity, harmonic, wave) in enumerate(factors):
                weight = -wave[slot]
                if not weight:
                    continue
                changed = list(factors)
                changed[index] = (multiplicity, harmonic + 1, wave)
                key = (degree, tuple(sorted(changed)))
                previous = out[key]
                out[key] = (previous[0] + weight * coefficient[0],
                            previous[1] + weight * coefficient[1])
        result = {key: value for key, value in out.items() if any(value)}
    return result


def descendants(recipe, orders):
    result = dict(recipe)
    for slot, order in enumerate(orders):
        result = differentiate_recipe(result, slot, order)
    return result
