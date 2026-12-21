"""Exact finite-moment compilation for a factorized physical readout.

The resulting expressions contain either conditional covariance pairs (common
frequency bank) or complete one-species moments (independent-pairs control).
Frequency integration is a separate operation. No affine target is used here.
"""
from collections import defaultdict
from fractions import Fraction as F
from functools import lru_cache
import math

from circuit_moments import MomentReducer
from full_rank_bank import operator
from shared_coefficients import CompiledObservable


def compile_moment(engine, readout, pattern, mode, reporter=None, **options):
    roots, scales = zip(*(operator(engine, readout, name) for name in pattern))
    reducer = MomentReducer(engine, tuple(range(len(pattern))), mode=mode, **options)
    root = reducer.reduce(roots, reporter=reporter)
    polynomial = reducer.expand_kernels(root)
    expression = defaultdict(F)
    for monomial, coefficient in polynomial.items():
        groups = tuple(sorted(reducer.kernel_patterns[node][0] for node in monomial))
        expression[groups] += coefficient
    # Persist ordinary Fraction coefficients even when elimination used native
    # GMP. Scientific caches then remain independent of the optional backend.
    expression = {key: (F(weight), F(0)) for key, weight in expression.items() if weight}
    observable = CompiledObservable(expression, len(pattern), mode, "draft",
                    "shared" if mode == "shared" else "independent",
                    {"conditional_terms": len(expression), "species": reducer.diagnostics,
                     "remaining_nodes": len(reducer.engine.nodes)})
    return observable, math.prod(scales)


def mapped(observable, slots, insertions=4):
    """Transport lower finite moments to their actual spectator positions."""
    from dataclasses import replace
    expression = defaultdict(lambda: [F(0), F(0)])
    for groups, coefficient in observable.expression.items():
        key = tuple(sorted(tuple(sorted((kind, d, slots[i]) for kind, d, i in group))
                           for group in groups))
        expression[key][0] += coefficient[0]
        expression[key][1] += coefficient[1]
    return replace(observable, insertions=insertions,
                   expression={key: tuple(value) for key, value in expression.items()
                               if any(value)})


def frequency_graph(observable):
    if observable.sharing == "shared":
        from pair_block_graph import compile_pairs
        return compile_pairs(observable.expression, observable.insertions)
    from dag_engine import compile_dag
    return compile_dag(observable)


def gaussian_continuum(observable, positions):
    """Contract the compiled fields with elementary Cauchy kernels.

    This independent limit check never supplies finite-width coefficients.
    Local elementary normal products have zero same-insertion contractions.
    Scalar lambda factors have already entered the compiled rational weights.
    """
    def covariance(a, b):
        kind, d, slot = a
        other, e, second = b
        if slot == second:
            return 0j
        distance = positions[slot]-positions[second]
        if kind == other == "s":
            sign, pole = 1, 2
        elif (kind, other) == ("p", "q"):
            sign, pole = -1, 1
        elif (kind, other) == ("q", "p"):
            sign, pole = 1, 1
        else:
            return 0j
        return sign*(-1)**d*math.factorial(pole+d+e-1)/math.factorial(pole-1)/distance**(pole+d+e)

    @lru_cache(maxsize=None)
    def wick(group):
        if not group:
            return 1.+0j
        if len(group) % 2:
            return 0j
        return sum(covariance(group[0], group[i])*wick(group[1:i]+group[i+1:])
                   for i in range(1, len(group)))

    answer = 0j
    for groups, weight in observable.expression.items():
        answer += complex(float(weight[0]), float(weight[1]))*math.prod(wick(group) for group in groups)
    return answer
