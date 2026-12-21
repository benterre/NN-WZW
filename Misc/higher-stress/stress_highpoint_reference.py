"""Independent vacuum Virasoro benchmarks, separate from neural readouts.

The Ward recursion retains the central, double-pole and simple-pole terms of
the TT OPE. A cycle-cover evaluation supplies an independent numerical check
and a shorter evaluation of the same rational function through five points.
These functions never generate finite-width neural moments.
"""
from __future__ import annotations

from collections import defaultdict
from fractions import Fraction
from functools import lru_cache
from itertools import permutations
import numpy as np


def add_edge(edges, first, second, power):
    """Canonicalize an inverse power of a complex separation, keeping signs."""
    sign = 1
    if first > second:
        first, second = second, first
        sign = (-1)**power
    counts = {(a, b): p for a, b, p in edges}
    counts[first, second] = counts.get((first, second), 0) + power
    return tuple((a, b, p) for (a, b), p in sorted(counts.items())), sign


@lru_cache(maxsize=None)
def ward_polynomial(slots):
    """Return rational coefficients indexed by central-charge power and edges."""
    if not slots:
        return {(0, ()): Fraction(1)}
    if len(slots) == 1:
        return {}
    first, rest = slots[0], slots[1:]
    result = defaultdict(Fraction)
    lower = ward_polynomial(rest)
    for second in rest:
        for (c_power, edges), weight in ward_polynomial(tuple(s for s in rest if s != second)).items():
            new, sign = add_edge(edges, first, second, 4)
            result[c_power+1, new] += sign*weight/2
        for (c_power, edges), weight in lower.items():
            new, sign = add_edge(edges, first, second, 2)
            result[c_power, new] += 2*sign*weight
            # Differentiate every factor of the lower correlator, rather than
            # replacing the simple pole by a fitted or expected coefficient.
            for a, b, power in edges:
                if second not in (a, b):
                    continue
                derivative = -power if second == a else power
                differentiated, _ = add_edge(edges, a, b, 1)
                new, sign = add_edge(differentiated, first, second, 1)
                result[c_power, new] += derivative*sign*weight
    return {key: weight for key, weight in result.items() if weight}


def ward_moment(central_charge, positions):
    positions = np.asarray(positions, dtype=complex)
    answer = np.zeros(positions.shape[:-1], dtype=complex)
    for (c_power, edges), weight in ward_polynomial(tuple(range(positions.shape[-1]))).items():
        term = np.full(answer.shape, float(weight)*central_charge**c_power, dtype=complex)
        for a, b, power in edges:
            term /= (positions[..., a]-positions[..., b])**power
        answer += term
    return answer


@lru_cache(maxsize=None)
def cycle_covers(number):
    """Enumerate derangements; two-cycles retain disconnected TT products."""
    covers = []
    for image in permutations(range(number)):
        if any(i == j for i, j in enumerate(image)):
            continue
        seen, cycles = set(), 0
        for start in range(number):
            if start in seen:
                continue
            cycles += 1
            index = start
            while index not in seen:
                seen.add(index)
                index = image[index]
        covers.append((image, cycles))
    return tuple(covers)


def stress_moment(central_charge, positions):
    """Full ordinary T^n vacuum reference, including disconnected contributions."""
    positions = np.asarray(positions, dtype=complex)
    number = positions.shape[-1]
    if not 2 <= number <= 5:
        raise ValueError("This reference is checked for two through five T fields")
    answer = np.zeros(positions.shape[:-1], dtype=complex)
    for image, cycles in cycle_covers(number):
        term = np.full(answer.shape, (central_charge/2)**cycles, dtype=complex)
        for i, j in enumerate(image):
            term /= (positions[..., i]-positions[..., j])**2
        answer += term
    return answer


def target(pair, positions):
    """Reference parameters only; the finite field evaluator never calls this."""
    n, k = map(int, pair)
    return stress_moment(k*(n*n-1)/(k+n), positions)


def reference_checks():
    probes = np.array([[.4+.2j, -.1+.3j, .21-.43j, -.55-.27j, .63-.16j],
                       [-.61+.04j, .17-.33j, .34+.19j, -.11+.69j, .57+.48j]])
    largest = 0.
    for central in (9/5, 2., 32/7):
        for number in (2, 3, 4, 5):
            positions = probes[:, :number]
            expected = stress_moment(central, positions)
            ward = ward_moment(central, positions)
            largest = max(largest, float(np.max(abs(ward-expected)/np.maximum(1., abs(expected)))))
            reverse = stress_moment(central, positions[:, ::-1])
            largest = max(largest, float(np.max(abs(reverse-expected)/np.maximum(1., abs(expected)))))
    if largest > 1e-10:
        raise ArithmeticError("Independent Virasoro reference check failed: "+str(largest))
    return dict(passed=True, maximum_relative_residual=largest,
                methods=["TT OPE Ward recursion with explicit derivatives", "derangement cycle covers"],
                connected_subtraction=False)
