"""Compact species-dependency storage for Gaussian elimination circuits.

Readout differentiation needs individual field jets. Species elimination only
needs to know which independent amplitude bank remains. An integer bit mask
stores that exact information without hundreds of Python set entries per node.
"""
from fractions import Fraction as F
import sys

from readout_circuit import Circuit


class MomentCircuit(Circuit):
    def __init__(self, max_nodes=1000000, max_dependency_bytes=256*1024**2):
        super().__init__(max_nodes=max_nodes)
        self.dependencies = [0, 0]
        self.species_bits = {}
        self.max_dependency_bytes = max_dependency_bytes
        self.dependency_bytes = 0
        self.kernel_product_limit = 4096
        self.kernel_poly_cache = {0: {}, 1: {(): F(1)}}

    def mask(self, dependencies):
        if isinstance(dependencies, int):
            return dependencies
        result = 0
        for atom in dependencies:
            species = atom[1]
            if species not in self.species_bits:
                self.species_bits[species] = 1 << len(self.species_bits)
            result |= self.species_bits[species]
        return result

    def intern(self, node, dependencies):
        if node not in self.ids:
            mask = self.mask(dependencies)
            if self.max_nodes and len(self.nodes) >= self.max_nodes:
                raise MemoryError("Declared moment-circuit node budget reached")
            size = sys.getsizeof(mask)
            if self.dependency_bytes+size > self.max_dependency_bytes:
                raise MemoryError("Declared moment-circuit bitmask byte budget reached")
            self.ids[node] = len(self.nodes)
            self.nodes.append(node)
            self.dependencies.append(mask)
            self.memberships += mask.bit_count()
            self.dependency_bytes += size
        return self.ids[node]

    def linear(self, terms):
        result = {}
        pending = list(terms)
        while pending:
            child, weight = pending.pop()
            weight = F(weight)
            if child and weight:
                if self.nodes[child][0] == "linear":
                    pending.extend((node, weight*c) for node, c in self.nodes[child][1])
                else:
                    result[child] = result.get(child, F(0))+weight
        rows = tuple(sorted((child, weight) for child, weight in result.items() if weight))
        if not rows:
            return 0
        if len(rows) == 1 and rows[0][1] == 1:
            return rows[0][0]
        mask = 0
        for child, _ in rows:
            mask |= self.dependencies[child]
        return self.intern(("linear", rows), mask)

    def has_species(self, node, species):
        return bool(self.dependencies[node] & self.species_bits.get(species, 0))

    def mul(self, a, b):
        """Canonical commutative products, including exact scalar factors.

        Elimination repeatedly re-associates the same polynomial. A binary
        storage tree without this normalization treats (a*b)*c and a*(b*c)
        as unrelated expressions and misses exact cancellations. Flattening
        products changes storage only; sums are never distributed here.
        """
        if not a or not b:
            return 0
        factors, pending, weight = [], [a, b], F(1)
        while pending:
            node = pending.pop()
            item = self.nodes[node]
            if item[0] == "constant":
                weight *= item[1]
            elif item[0] == "linear" and len(item[1]) == 1:
                child, coefficient = item[1][0]
                weight *= coefficient
                pending.append(child)
            elif item[0] == "product":
                pending.extend(item[1:])
            else:
                factors.append(node)
        if not weight:
            return 0
        factors.sort()

        # Once amplitudes have gone from a coefficient, small covariance
        # polynomials can be canonicalized fully. This exposes cancellations
        # between products of sums before they multiply the next species.
        # A storage limit keeps larger expressions factored; it never drops
        # terms or replaces a polynomial by a continuum identity.
        if (any(self.nodes[node][0] == "linear" for node in factors)
                and all(not self.dependencies[node] for node in factors)):
            polynomial = self.kernel_product(factors)
            if polynomial is not None:
                terms = []
                for monomial, coefficient in polynomial.items():
                    def monomial_tree(lo, hi):
                        if lo == hi:
                            return 1
                        if hi-lo == 1:
                            return monomial[lo]
                        mid = (lo+hi)//2
                        left = monomial_tree(lo, mid)
                        right = monomial_tree(mid, hi)
                        return self.intern(("product", left, right), 0)
                    terms.append((monomial_tree(0, len(monomial)), coefficient*weight))
                return self.linear(terms)

        def tree(lo, hi):
            if lo == hi:
                return 1
            if hi-lo == 1:
                return factors[lo]
            mid = (lo+hi)//2
            left, right = tree(lo, mid), tree(mid, hi)
            return self.intern(("product", left, right),
                               self.dependencies[left] | self.dependencies[right])

        root = tree(0, len(factors))
        return self.linear(((root, weight),)) if weight != 1 else root

    def kernel_product(self, factors):
        """Return a small exact kernel polynomial, or retain factorization."""
        limit = self.kernel_product_limit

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
            if len(result) <= 32:
                self.kernel_poly_cache[node] = result
            return result

        try:
            answer = {(): F(1)}
            for node in factors:
                answer = multiply(answer, polynomial(node))
            return answer
        except OverflowError:
            return None

    def species_at(self, node):
        mask = self.dependencies[node]
        return {species for species, bit in self.species_bits.items() if mask & bit}
