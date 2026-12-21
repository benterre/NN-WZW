"""Exact common-pool graph after conditional Gaussian covariance collection.

This optional graph keeps the original finite law but performs Isserlis's
theorem before feature-index partitions. Each covariance kernel is one empirical
feature mean, so a degree-2h elementary product has only h index factors.
No same-insertion contraction or inverse-width coefficient is dropped.
"""
from __future__ import annotations

from fractions import Fraction
import hashlib
from pathlib import Path
import time

import shared_coefficients as core
import dag_engine as dag
import conditional_polynomial_audit as conditional


class KernelGraphBuilder(dag.GraphBuilder):
    """Intern kernel Fourier blocks and ordinary multiset index partitions."""
    def __init__(self, observable, recipe, choices):
        super().__init__(observable)
        self.recipe = recipe
        self.choices = choices

    def block(self, kernels):
        if kernels not in self.blocks:
            recipe = self.recipe(kernels, self.observable.insertions)
            self.blocks[kernels] = self.linear(
                (self.intern(("radial", symbol)), coefficient)
                for symbol, coefficient in recipe.items())
        return self.blocks[kernels]

    def partition_products(self, kernels):
        if kernels not in self.partitions:
            terms = [[] for _ in range(len(kernels) + 1)]
            if not kernels:
                terms[0].append((1, core.ONE))
            else:
                for block, remainder, multiplicity in self.choices(kernels):
                    block_node = self.block(block)
                    if not block_node:
                        continue
                    lower = self.partition_products(remainder)
                    coefficient = Fraction(multiplicity), Fraction(0)
                    for count, child in enumerate(lower):
                        if child:
                            terms[count + 1].append((self.multiply(block_node, child), coefficient))
            self.partitions[kernels] = tuple(self.linear(row) for row in terms)
        return self.partitions[kernels]

    def moment(self, kernels):
        if kernels not in self.moments:
            degree = len(kernels)
            terms = [[] for _ in range(max(1, degree))]
            if not kernels:
                terms[0].append((1, core.ONE))
            else:
                products = self.partition_products(kernels)
                for blocks in range(1, degree + 1):
                    for power, multiplier in enumerate(core.falling_coefficients(degree, blocks)):
                        if multiplier:
                            terms[power].append((products[blocks], (Fraction(multiplier), Fraction(0))))
            self.moments[kernels] = tuple(self.linear(row) for row in terms)
        return self.moments[kernels]


def compile_kernel_dag(observable, *, kernel_polynomial=None, readout_hash=None, reporter=None):
    """Compile the full shared-frequency/common-phase/draft-ghost expectation.

    Independent frequency banks require species labels that this universal
    covariance collection intentionally removes. They therefore continue to
    use the original compiler; unsupported laws raise an explicit exception.
    """
    if (observable.sharing, observable.scalar_phases, observable.ghost_convention) != (
            "shared", "shared", "draft"):
        raise ValueError("Kernel graph currently supports only the shared/common-phase/draft law")
    # The adapter is separately audited against literal feature Fourier maps.
    import conditional_kernel_recipes as kernels

    started = time.perf_counter()
    if kernel_polynomial is None:
        if reporter and observable.expression:
            with reporter.task("Collect conditional Gaussian covariances", total=len(observable.expression), unit="patterns") as task:
                kernel_polynomial = conditional.collect(observable, task)
        else:
            kernel_polynomial = conditional.collect(observable)
    builder = KernelGraphBuilder(observable, kernels.kernel_recipe, kernels.kernel_block_choices)
    # Preserve the original output degree axis even when conditional collection
    # cancels its highest coefficients exactly.
    maximum_degree = max((sum(map(len, groups)) // 2 for groups in observable.expression), default=1)
    terms = [[] for _ in range(max(1, maximum_degree))]
    iterator = list(kernel_polynomial.items())
    if reporter and iterator:
        iterator = reporter.track(iterator, description="Freeze covariance-kernel graph", unit="monomials")
    for monomial, coefficient in iterator:
        for power, child in enumerate(builder.moment(monomial)):
            if child:
                terms[power].append((child, coefficient))
    roots = tuple(builder.linear(row) for row in terms)
    nodes, outputs, references = dag._prune(builder.nodes, roots)
    metadata = {
        "algorithm": "conditional-gaussian-kernel-arithmetic-dag-v1",
        "sharing": observable.sharing, "scalar_phases": observable.scalar_phases,
        "ghost_convention": observable.ghost_convention, "insertions": observable.insertions,
        "expression_sha256": hashlib.sha256(repr(sorted(observable.expression.items())).encode()).hexdigest(),
        "kernel_polynomial_sha256": hashlib.sha256(repr(sorted(kernel_polynomial.items())).encode()).hexdigest(),
        "readout_hash": readout_hash,
        "dag_source_sha256": hashlib.sha256(Path(dag.__file__).read_bytes()).hexdigest(),
        "moment_source_sha256": hashlib.sha256(Path(core.__file__).read_bytes()).hexdigest(),
        "kernel_dag_source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "conditional_source_sha256": hashlib.sha256(Path(conditional.__file__).read_bytes()).hexdigest(),
        "kernel_recipe_source_sha256": hashlib.sha256(Path(kernels.__file__).read_bytes()).hexdigest(),
        "canonical_products": len(observable.expression),
        "kernel_monomials": len(kernel_polynomial),
        "nodes_before_pruning": len(builder.nodes), "nodes": len(nodes),
        "radial_leaves": sum(node[0] == "radial" for node in nodes),
        "joint_blocks": len(builder.blocks), "partition_states": len(builder.partitions),
        "build_seconds": time.perf_counter() - started,
        "exact_zero_degrees": [j for j, root in enumerate(outputs) if nodes[root][0] == "zero"],
        "scope": "Exact conditional Gaussian collection and complete feature-index polynomial; same-insertion kernels retained",
    }
    return dag.ArithmeticGraph(nodes, outputs, references, metadata)
