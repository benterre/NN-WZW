"""Exact feature-index graph for products of conditional covariances.

Conditional Gaussian pairing has already joined each pair's two amplitude
fields at the same neuron. Enumerate multisets of those pairs rather than
labelled subsets of all elementary fields. Binomial multiplicities retain
every repeated feature and every falling-factorial inverse-width term.
"""
from collections import Counter
from fractions import Fraction as F
from functools import lru_cache
from itertools import product
from math import comb, prod
import time

import shared_coefficients as core
from dag_engine import ArithmeticGraph, GraphBuilder, _prune


def counts_key(patterns):
    return tuple(sorted(Counter(patterns).items()))


class PairGraphBuilder(GraphBuilder):
    def __init__(self, insertions):
        observable = core.CompiledObservable({}, insertions, "shared", "draft", "shared", {})
        super().__init__(observable)
        self.pair_partitions = {}

    def block(self, atoms):
        if any(atom[0] in ("u", "v") for atom in atoms):
            from charged_features import feature_recipe
            if atoms not in self.blocks:
                recipe = feature_recipe(atoms, self.observable.insertions, "draft", "shared")
                self.blocks[atoms] = self.linear((self.intern(("radial", symbol)), coefficient)
                                                for symbol, coefficient in recipe.items())
            return self.blocks[atoms]
        return super().block(atoms)

    @lru_cache(maxsize=100000)
    def block_pairs(self, counts):
        atoms = []
        species = 0
        for pattern, count in counts:
            for _ in range(count):
                atoms.extend((kind, species, derivative, slot) for kind, derivative, slot in pattern)
                species += 1
        # The existing exact Fourier block remains the integration authority;
        # the reorganization changes only combinatorial subset enumeration.
        return self.block(core._canonical_atoms(atoms))

    def products_by_count(self, counts):
        if counts not in self.pair_partitions:
            size = sum(count for _, count in counts)
            terms = [[] for _ in range(size+1)]
            if not counts:
                terms[0].append((1, core.ONE))
            else:
                ranges = [range(1, counts[0][1]+1)] + [range(count+1) for _, count in counts[1:]]
                for chosen in product(*ranges):
                    block = tuple((pattern, take) for (pattern, _), take in zip(counts, chosen) if take)
                    remainder = tuple((pattern, count-take) for (pattern, count), take in zip(counts, chosen) if count > take)
                    node = self.block_pairs(block)
                    if not node:
                        continue
                    multiplicity = comb(counts[0][1]-1, chosen[0]-1)
                    multiplicity *= prod(comb(count, take) for (_, count), take in zip(counts[1:], chosen[1:]))
                    for number, child in enumerate(self.products_by_count(remainder)):
                        if child:
                            terms[number+1].append((self.multiply(node, child), (F(multiplicity), F(0))))
            self.pair_partitions[counts] = tuple(self.linear(rows) for rows in terms)
        return self.pair_partitions[counts]

    def pair_moment(self, counts):
        size = sum(count for _, count in counts)
        terms = [[] for _ in range(max(1, size))]
        if not size:
            return (1,)
        by_count = self.products_by_count(counts)
        for number in range(1, size+1):
            for degree, weight in enumerate(core.falling_coefficients(size, number)):
                if weight:
                    terms[degree].append((by_count[number], (F(weight), F(0))))
        return tuple(self.linear(rows) for rows in terms)


def compile_pairs(expression, insertions, reporter=None):
    """expression maps tuples of independent amplitude-pair patterns to weights."""
    started = time.perf_counter()
    builder = PairGraphBuilder(insertions)
    degree = max((len(groups) for groups in expression), default=1)
    rows = [[] for _ in range(max(1, degree))]
    iterator = list(expression.items())
    if reporter:
        iterator = reporter.track(iterator, description="Freeze covariance-pair graph", unit="patterns")
    for groups, coefficient in iterator:
        if any(len(pattern) != 2 for pattern in groups):
            raise ValueError("Conditional covariance templates must each have two amplitude fields")
        for j, child in enumerate(builder.pair_moment(counts_key(groups))):
            if child:
                rows[j].append((child, coefficient))
    outputs = tuple(builder.linear(terms) for terms in rows)
    nodes, outputs, references = _prune(builder.nodes, outputs)
    return ArithmeticGraph(nodes, outputs, references,
        {"insertions": insertions, "sharing": "shared", "ghost_convention": "draft", "scalar_phases": "shared",
         "algorithm": "conditional-Gaussian-pair-multiset-partitions-v1", "nodes": len(nodes),
         "build_seconds": time.perf_counter()-started,
         "exact_zero_degrees": [i for i, root in enumerate(outputs) if nodes[root][0] == "zero"]})
