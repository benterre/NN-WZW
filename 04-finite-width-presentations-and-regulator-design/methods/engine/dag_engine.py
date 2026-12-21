"""A cached arithmetic graph for repeated finite-width stress integrations.

This is a separate optional evaluator. It freezes the same exact amplitude,
phase and feature-index algebra as shared_coefficients.py into a factored DAG.
Only its radial leaves depend on alpha, positions, regulator and endpoints.
Reference counts release numerical arrays after their last use, allowing a
301-alpha evaluation without retaining every joint-moment array in memory.

No continuum target enters compilation or evaluation. The graph's rational
weighted sums and every falling-factorial power are retained.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from fractions import Fraction
import hashlib
from pathlib import Path
import pickle
import time

import numpy as np

import shared_coefficients as core


@dataclass
class ArithmeticGraph:
    nodes: tuple
    outputs: tuple
    references: tuple
    metadata: dict


class GraphBuilder:
    """Intern exact rational linear sums and commutative product nodes."""
    def __init__(self, observable):
        self.observable = observable
        self.nodes = [("zero",), ("one",)]
        self.interned = {node: i for i, node in enumerate(self.nodes)}
        self.blocks, self.partitions, self.moments = {}, {}, {}

    def intern(self, node):
        if node not in self.interned:
            self.interned[node] = len(self.nodes)
            self.nodes.append(node)
        return self.interned[node]

    def linear(self, terms):
        combined = {}
        for child, coefficient in terms:
            if child and coefficient != core.ZERO:
                core._add_term(combined, child, coefficient)
        terms = tuple((child, coefficient) for child, coefficient in sorted(combined.items())
                      if coefficient != core.ZERO)
        if not terms:
            return 0
        if len(terms) == 1 and terms[0][1] == core.ONE:
            return terms[0][0]
        return self.intern(("linear", terms))

    def multiply(self, left, right):
        if not left or not right:
            return 0
        if left == 1:
            return right
        if right == 1:
            return left
        return self.intern(("product", min(left, right), max(left, right)))

    def block(self, atoms):
        if atoms not in self.blocks:
            recipe = core.feature_recipe(atoms, self.observable.insertions,
                                         self.observable.ghost_convention, self.observable.scalar_phases)
            self.blocks[atoms] = self.linear((self.intern(("radial", symbol)), coefficient)
                                             for symbol, coefficient in recipe.items())
        return self.blocks[atoms]

    def partition_products(self, atoms):
        if atoms not in self.partitions:
            terms = [[] for _ in range(len(atoms)//2 + 1)]
            if not atoms:
                terms[0].append((1, core.ONE))
            else:
                for block, remainder, multiplicity in core._block_choices(atoms):
                    block_node = self.block(block)
                    if not block_node:
                        continue
                    lower = self.partition_products(remainder)
                    coefficient = Fraction(multiplicity), Fraction(0)
                    for count, child in enumerate(lower):
                        if child:
                            terms[count+1].append((self.multiply(block_node, child), coefficient))
            self.partitions[atoms] = tuple(self.linear(row) for row in terms)
        return self.partitions[atoms]

    def moment(self, atoms):
        if atoms not in self.moments:
            if self.observable.sharing == "independent-pairs" and len({atom[1] for atom in atoms}) > 1:
                groups = defaultdict(list)
                for atom in atoms:
                    groups[atom[1]].append(atom)
                result = (1,)
                for group in groups.values():
                    other = self.moment(core._canonical_atoms(group))
                    terms = [[] for _ in range(len(result)+len(other)-1)]
                    for j, left in enumerate(result):
                        for k, right in enumerate(other):
                            terms[j+k].append((self.multiply(left, right), core.ONE))
                    result = tuple(self.linear(row) for row in terms)
            else:
                half_degree = len(atoms)//2
                terms = [[] for _ in range(max(1, half_degree))]
                if not atoms:
                    terms[0].append((1, core.ONE))
                else:
                    products_by_count = self.partition_products(atoms)
                    for blocks in range(1, half_degree+1):
                        for degree, multiplier in enumerate(core.falling_coefficients(half_degree, blocks)):
                            if multiplier:
                                terms[degree].append((products_by_count[blocks],
                                                      (Fraction(multiplier), Fraction(0))))
                result = tuple(self.linear(row) for row in terms)
            self.moments[atoms] = result
        return self.moments[atoms]


def _children(node):
    if node[0] == "linear":
        return tuple(child for child, coefficient in node[1])
    if node[0] == "product":
        return node[1:]
    return ()


def _prune(nodes, outputs):
    """Remove unused symbolic nodes and count each remaining numerical use."""
    required = set(outputs)
    pending = list(outputs)
    while pending:
        for child in _children(nodes[pending.pop()]):
            if child not in required:
                required.add(child)
                pending.append(child)
    old_ids = sorted(required)
    mapping = {old: new for new, old in enumerate(old_ids)}
    compact = []
    for old in old_ids:
        node = nodes[old]
        if node[0] == "linear":
            node = ("linear", tuple((mapping[child], c) for child, c in node[1]))
        elif node[0] == "product":
            node = ("product", mapping[node[1]], mapping[node[2]])
        compact.append(node)
    outputs = tuple(mapping[root] for root in outputs)
    references = [0] * len(compact)
    for node in compact:
        for child in _children(node):
            references[child] += 1
    for root in outputs:
        references[root] += 1
    return tuple(compact), outputs, tuple(references)


def compile_dag(observable, *, readout_hash=None, reporter=None):
    """Compile once, independently of every numerical radial integration."""
    started = time.perf_counter()
    builder = GraphBuilder(observable)
    size = max((sum(map(len, groups))//2 for groups in observable.expression), default=1)
    terms = [[] for _ in range(max(1, size))]
    items = list(observable.expression.items())
    bar = reporter.track(items, description="Freeze joint-moment graph", unit="patterns") if reporter and items else items
    for groups, coefficient in bar:
        moments = builder.moment(core._atoms_from_groups(groups))
        for degree, child in enumerate(moments):
            if child:
                terms[degree].append((child, coefficient))
    outputs = tuple(builder.linear(row) for row in terms)
    nodes, outputs, references = _prune(builder.nodes, outputs)
    metadata = {
        "algorithm": "factored-joint-feature-arithmetic-dag-v1",
        "sharing": observable.sharing,
        "scalar_phases": observable.scalar_phases,
        "ghost_convention": observable.ghost_convention,
        "insertions": observable.insertions,
        "expression_sha256": hashlib.sha256(repr(sorted(observable.expression.items())).encode()).hexdigest(),
        "readout_hash": readout_hash,
        "dag_source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "moment_source_sha256": hashlib.sha256(Path(core.__file__).read_bytes()).hexdigest(),
        "canonical_products": len(items),
        "nodes_before_pruning": len(builder.nodes),
        "nodes": len(nodes),
        "radial_leaves": sum(node[0] == "radial" for node in nodes),
        "joint_blocks": len(builder.blocks),
        "partition_states": len(builder.partitions),
        "build_seconds": time.perf_counter()-started,
        "exact_zero_degrees": [degree for degree, root in enumerate(outputs) if nodes[root][0] == "zero"],
        "scope": "Full finite feature-index polynomial; rational graph; no continuum-null reduction",
    }
    return ArithmeticGraph(nodes, outputs, references, metadata)


def save_dag(graph, path):
    """Save a graph together with its actual code/readout hashes."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as stream:
        pickle.dump(graph, stream, protocol=5)


def load_dag(path):
    with Path(path).open("rb") as stream:
        graph = pickle.load(stream)
    if not isinstance(graph, ArithmeticGraph):
        raise TypeError("Not an arithmetic graph cache")
    return graph


def evaluate_dag(graph, evaluator, *, reporter=None):
    """Evaluate alpha vectors with reference-counted array lifetime.

    Roundoff estimates propagate through the *actual factored operations*.
    Radial truncation and special-function errors still require independent
    integration refinement. These are never interpreted as Monte Carlo bars.
    """
    started = time.perf_counter()
    if graph.metadata["insertions"] > len(evaluator.positions):
        raise ValueError("One separated position per insertion is required")
    count = len(evaluator.alphas)
    values, absolutes, errors = [None]*len(graph.nodes), [None]*len(graph.nodes), [None]*len(graph.nodes)
    references = list(graph.references)
    epsilon = np.finfo(np.longdouble).eps
    live_bytes = peak_bytes = 0

    def gamma(operations):
        factor = operations * epsilon
        return factor/(1-factor) if factor < 1 else np.inf

    iterator = range(len(graph.nodes))
    if reporter:
        iterator = reporter.track(iterator, description="Evaluate cached moment graph", unit="nodes")
    for index in iterator:
        node = graph.nodes[index]
        kind = node[0]
        if kind in ("zero", "one"):
            value = np.full(count, int(kind == "one"), dtype=np.clongdouble)
            absolute = value.real.copy()
            error = np.zeros(count, dtype=np.longdouble)
        elif kind == "radial":
            value = evaluator.radial(node[1])
            absolute = evaluator.radial_absolute[node[1]]
            error = absolute * gamma(4*evaluator.maximum_reduction_terms+16)
        elif kind == "linear":
            value = np.zeros(count, dtype=np.clongdouble)
            absolute = np.zeros(count, dtype=np.longdouble)
            error = np.zeros(count, dtype=np.longdouble)
            for child, (real, imaginary) in node[1]:
                coefficient = np.clongdouble(float(real)) + 1j*np.clongdouble(float(imaginary))
                value += coefficient * values[child]
                absolute += abs(coefficient) * absolutes[child]
                error += abs(coefficient) * errors[child]
            error += gamma(8*len(node[1])+8)*absolute
        elif kind == "product":
            left, right = node[1:]
            value = values[left]*values[right]
            absolute = absolutes[left]*absolutes[right]
            error = (absolutes[left]*errors[right] + absolutes[right]*errors[left]
                     + errors[left]*errors[right] + gamma(8)*absolute)
        else:
            raise ValueError(f"Unrecognized graph node {kind}")
        values[index], absolutes[index], errors[index] = value, absolute, error
        live_bytes += value.nbytes + absolute.nbytes + error.nbytes
        peak_bytes = max(peak_bytes, live_bytes)
        for child in _children(node):
            references[child] -= 1
            if references[child] == 0:
                live_bytes -= values[child].nbytes + absolutes[child].nbytes + errors[child].nbytes
                values[child] = absolutes[child] = errors[child] = None
    coefficients = np.stack([values[root] for root in graph.outputs])
    absolute = np.stack([absolutes[root] for root in graph.outputs])
    roundoff = np.stack([errors[root] for root in graph.outputs])
    diagnostic = {
        "absolute_term_sum": absolute,
        "roundoff_indicator": roundoff,
        "roundoff_scope": "DAG operation-wise propagated arithmetic bound; independent radial order refinement required; special-function error excluded",
        "accumulation_dtype": np.dtype(np.longdouble).name,
        "accumulation_epsilon": float(epsilon),
        "extra_precision_over_float64": bool(epsilon < np.finfo(float).eps),
        "numeric_peak_live_bytes": peak_bytes,
        "numeric_cache_bytes": peak_bytes,
        "numeric_memory_scope": "Peak live graph arrays; excludes Python graph objects, radial cache and quadrature work arrays",
        "retained_radial_cache_bytes": sum(value.nbytes for cache in
                                           (evaluator.radials, evaluator.radial_absolute)
                                           for value in cache.values()),
        "radial_integrals": len(evaluator.radials),
        "graph_nodes": len(graph.nodes),
        "exact_zero_degrees": graph.metadata["exact_zero_degrees"],
        "quadrature_order": evaluator.order,
        "seconds": time.perf_counter()-started,
    }
    return coefficients, diagnostic
