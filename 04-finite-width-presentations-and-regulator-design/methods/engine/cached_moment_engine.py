"""Bounded memoization of exact covariance polynomials during elimination.

The arithmetic and overflow-to-factorization rule are identical to the
reference MomentCircuit. Only the cache admission policy changes: frequently
reused polynomials longer than32 terms can be retained within an explicit
total-monomial budget. Cache entries never alter or truncate a polynomial.
"""
from collections import OrderedDict

import moment_circuit as reference
from circuit_moments import MomentReducer
from checkpoint_moments import CheckpointReducer


class PolynomialCache(OrderedDict):
    def __init__(self, budget=250000):
        super().__init__()
        self.budget = int(budget)
        self.terms = self.peak_terms = self.hits = self.misses = self.evictions = 0

    def __getitem__(self, key):
        value = super().__getitem__(key)
        self.move_to_end(key)
        self.hits += 1
        return value

    def __setitem__(self, key, value):
        cost = max(1, len(value))
        if cost > self.budget:
            return
        if key in self:
            previous = super().__getitem__(key)
            self.terms -= max(1, len(previous))
            super().__delitem__(key)
        while self and self.terms+cost > self.budget:
            _, old = self.popitem(last=False)
            self.terms -= max(1, len(old)); self.evictions += 1
        super().__setitem__(key, value)
        self.terms += cost
        self.peak_terms = max(self.peak_terms, self.terms)

    def info(self):
        return {"budget_terms": self.budget, "retained_terms": self.terms, "peak_terms": self.peak_terms,
                "hits": self.hits, "misses": self.misses, "evictions": self.evictions}


class CachedMomentCircuit(reference.MomentCircuit):
    def __init__(self, *args, polynomial_cache_terms=250000, **kwargs):
        super().__init__(*args, **kwargs)
        self.kernel_poly_cache = PolynomialCache(polynomial_cache_terms)
        self.kernel_poly_cache[0] = {}
        self.kernel_poly_cache[1] = {(): reference.F(1)}

    def kernel_product(self, factors):
        # Keep the reference's exact traversal, summation and guard order.
        # The cache is the only difference, so the resulting circuit can be
        # compared node-for-node before benchmarking any numerical integral.
        F, limit = reference.F, self.kernel_product_limit

        def multiply(left, right):
            result = {}
            if len(left)*len(right) > 4*limit:
                raise OverflowError
            for a, weight in left.items():
                for b, other in right.items():
                    key = tuple(sorted(a+b))
                    result[key] = result.get(key, F(0))+weight*other
                    if len(result) > limit:
                        raise OverflowError
            return {key: value for key, value in result.items() if value}

        def polynomial(node):
            if node in self.kernel_poly_cache:
                return self.kernel_poly_cache[node]
            self.kernel_poly_cache.misses += 1
            item = self.nodes[node]
            if item[0] == "kernel":
                result = {(node,): F(1)}
            elif item[0] == "constant":
                result = {(): item[1]} if item[1] else {}
            elif item[0] == "linear":
                result = {}
                for child, weight in item[1]:
                    for monomial, value in polynomial(child).items():
                        result[monomial] = result.get(monomial, F(0))+weight*value
                    if len(result) > limit:
                        raise OverflowError
                result = {key: value for key, value in result.items() if value}
            elif item[0] == "product":
                result = multiply(polynomial(item[1]), polynomial(item[2]))
            else:
                raise ValueError("Amplitude-dependent term entered kernel-only normalization")
            self.kernel_poly_cache[node] = result
            return result

        try:
            answer = {(): F(1)}
            for node in factors:
                answer = multiply(answer, polynomial(node))
            return answer
        except OverflowError:
            return None


class CachedMomentReducer(MomentReducer):
    def __init__(self, *args, polynomial_cache_terms=250000, **kwargs):
        self.polynomial_cache_terms = polynomial_cache_terms
        super().__init__(*args, **kwargs)
        self.upgrade_cache()

    def upgrade_cache(self):
        # Both are ordinary Python classes with the same instance layout.
        # No node, dependency, coefficient or kernel identifier is changed.
        self.engine.__class__ = CachedMomentCircuit
        self.engine.kernel_poly_cache = PolynomialCache(self.polynomial_cache_terms)

    def compact(self, root):
        old = self.engine
        if self.diagnostics:
            self.diagnostics[-1]["kernel_polynomial_cache"] = old.kernel_poly_cache.info()
        keep, stack = set(), [root]
        while stack:
            node = stack.pop()
            if node in keep:
                continue
            keep.add(node)
            item = old.nodes[node]
            if item[0] == "linear":
                stack.extend(child for child, _ in item[1])
            elif item[0] == "product":
                stack.extend(item[1:])
        new = CachedMomentCircuit(max_nodes=old.max_nodes, max_dependency_bytes=old.max_dependency_bytes,
                                  polynomial_cache_terms=self.polynomial_cache_terms)
        new.lambdas = old.lambdas.copy()
        remap = {0: 0, 1: 1}
        for node in sorted(keep):
            item = old.nodes[node]
            if item[0] == "constant":
                remap[node] = new.linear(((1, item[1]),))
            elif item[0] == "field":
                remap[node] = new.intern(item, (item[1],))
            elif item[0] == "kernel":
                remap[node] = new.intern(item, ())
            elif item[0] == "linear":
                remap[node] = new.linear((remap[child], weight) for child, weight in item[1])
            else:
                remap[node] = new.mul(remap[item[1]], remap[item[2]])
        self.kernels = {signature: remap[node] for signature, node in self.kernels.items() if node in keep}
        self.kernel_patterns = {remap[node]: pattern for node, pattern in self.kernel_patterns.items() if node in keep}
        self.engine = new
        self.wick.cache_clear(); self.positioned.cache_clear()
        return remap[root]


class CachedCheckpointReducer(CheckpointReducer, CachedMomentReducer):
    def restore(self):
        result = super().restore()
        self.upgrade_cache()
        return result
