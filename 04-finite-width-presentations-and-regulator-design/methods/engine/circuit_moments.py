"""Gaussian-species elimination directly on factorized finite readouts.

For a shared feature bank, amplitudes are integrated conditionally on W/eta.
The result remains a polynomial in conditional covariances; frequency mixing
is a separate step and must not be replaced by Gaussian cross-Wick averages.
For independent-pair banks, each complete species moment can instead be
integrated before proceeding to the next species.
"""
from collections import Counter, defaultdict
from fractions import Fraction as F
from functools import lru_cache
import hashlib

from readout_circuit import Circuit
from moment_circuit import MomentCircuit
from shared_coefficients import _group_fourier


@lru_cache(maxsize=20000)
def independent_signature(pattern, insertions):
    """Certify exact local zero/equivalence before expanding the next species.

    Independent pools permit the COMPLETE frequency moment here. In particular
    qq and pp elementary covariances vanish exactly by angular parity. Leaving
    those as unresolved formal symbols causes a needless combinatorial blowup.
    """
    from dag_engine import compile_dag
    from shared_coefficients import CompiledObservable
    observable = CompiledObservable({(pattern,): (F(1), F(0))}, insertions,
                                    "independent-pairs", "draft", "independent", {})
    if any(kind in ("u", "v") for kind, _, _ in pattern):
        from charged_features import compile_charged
        graph = compile_charged(observable)
    else:
        graph = compile_dag(observable)
    if all(graph.nodes[root][0] == "zero" for root in graph.outputs):
        return None
    signatures = []
    for item in graph.nodes:
        if item[0] == "linear":
            normalized = "linear", tuple((signatures[child], str(c)) for child, c in item[1])
        elif item[0] == "product":
            normalized = "product", tuple(sorted((signatures[item[1]], signatures[item[2]])))
        else:
            normalized = item
        signatures.append(hashlib.sha256(repr(normalized).encode()).hexdigest())
    return tuple(signatures[root] for root in graph.outputs)


class MomentReducer:
    def __init__(self, source, positions, *, mode="shared", max_nodes=1000000, max_local_terms=50000,
                 elimination_order="outer", charged=False):
        self.source, self.positions, self.mode = source, positions, mode
        self.engine = MomentCircuit(max_nodes=max_nodes)
        self.engine.lambdas = source.lambdas.copy()
        self.max_local_terms = max_local_terms
        self.kernels = {}
        self.kernel_patterns = {}
        self.kernel_serial = 0
        self.diagnostics = []
        self.elimination_order = elimination_order
        self.charged = charged

    @lru_cache(maxsize=None)
    def positioned(self, node, slot):
        item = self.source.nodes[node]
        if item[0] == "constant":
            return self.engine.linear(((1, item[1]),))
        if item[0] == "field":
            atom = item[1] + (slot,)
            if self.charged and atom[0] in ("p", "q"):
                _, species, derivative, point = atom
                u = "u", species, derivative, point
                v = "v", species, derivative, point
                a = self.engine.intern(("field", u), (u,))
                b = self.engine.intern(("field", v), (v,))
                return self.engine.linear(((a, F(1, 2)), (b, F(-1, 2) if atom[0] == "p" else F(1, 2))))
            return self.engine.intern(("field", atom), (atom,))
        if item[0] == "linear":
            return self.engine.linear((self.positioned(child, slot), c) for child, c in item[1])
        return self.engine.mul(self.positioned(item[1], slot), self.positioned(item[2], slot))

    def covariance(self, first, second):
        """Exact normalized conditional covariance, retaining phase harmonics."""
        k, species, d, slot = first
        other_kind, other_species, e, other_slot = second
        if species != other_species:
            return 0
        pattern = tuple(sorted(((k, d, slot), (other_kind, e, other_slot))))
        if self.charged:
            from charged_features import group_fourier
            recipe = group_fourier(pattern, len(self.positions), "shared")
        else:
            recipe = _group_fourier(pattern, len(self.positions), "draft", "shared")
        if not recipe:
            return 0
        scalar = k == "s"
        power = d+e+(2 if scalar else 1)
        rows = sorted(recipe.items())
        head = rows[0][1]
        leading = head[0] if head[0] else head[1]
        signature = power, tuple((wave, (c[0]/leading, c[1]/leading)) for wave, c in rows)
        if signature not in self.kernels:
            self.kernels[signature] = self.engine.intern(("kernel", self.kernel_serial), ())
            self.kernel_serial += 1
            self.kernel_patterns[self.kernels[signature]] = pattern, leading
        node = self.kernels[signature]
        _, representative_leading = self.kernel_patterns[node]
        coefficient = leading/representative_leading
        if scalar:
            coefficient *= self.source.lambdas[species]
        return self.engine.linear(((node, coefficient),))

    @lru_cache(maxsize=100000)
    def wick(self, monomial):
        if not monomial:
            return 1
        if len(monomial) % 2:
            return 0
        if self.charged and monomial[0][0] != "s":
            if sum(kind == "u" for kind, _, _, _ in monomial) != sum(kind == "v" for kind, _, _, _ in monomial):
                return 0
        first, tail = monomial[0], monomial[1:]
        terms = []
        counts = defaultdict(int)
        for index, other in enumerate(tail):
            covariance = self.covariance(first, other)
            if covariance:
                remainder = tail[:index] + tail[index+1:]
                counts[(covariance, remainder)] += 1
        for (covariance, remainder), count in counts.items():
            terms.append((self.engine.mul(covariance, self.wick(remainder)), F(count)))
        return self.engine.linear(terms)

    def independent_moment(self, monomial):
        if len(monomial) % 2:
            return 0
        if not monomial:
            return 1
        if self.charged and monomial[0][0] != "s":
            if sum(kind == "u" for kind, _, _, _ in monomial) != sum(kind == "v" for kind, _, _, _ in monomial):
                return 0
        pattern = tuple(sorted((k, d, slot) for k, _, d, slot in monomial))
        signature = independent_signature(pattern, len(self.positions))
        if signature is None:
            return 0
        signature = "independent", signature
        if signature not in self.kernels:
            node = self.engine.intern(("kernel", self.kernel_serial), ())
            self.kernel_serial += 1
            self.kernels[signature] = node
            self.kernel_patterns[node] = pattern, F(1)
        coefficient = (self.source.lambdas[monomial[0][1]]**(len(monomial)//2)
                       if monomial[0][0] == "s" else F(1))
        return self.engine.linear(((self.kernels[signature], coefficient),))

    def integrate_species_expanded(self, root, species):
        engine = self.engine

        @lru_cache(maxsize=None)
        def polynomial(node):
            if not engine.has_species(node, species):
                return {(): node}
            item = engine.nodes[node]
            if item[0] == "field":
                return {(item[1],): 1}
            result = defaultdict(list)
            if item[0] == "linear":
                for child, coefficient in item[1]:
                    for monomial, value in polynomial(child).items():
                        result[monomial].append((value, coefficient))
            else:
                a, b = item[1:]
                for left, value in polynomial(a).items():
                    for right, other in polynomial(b).items():
                        result[tuple(sorted(left+right))].append((engine.mul(value, other), F(1)))
            if len(result) > self.max_local_terms:
                raise MemoryError("Local Gaussian elimination term budget reached")
            return {monomial: engine.linear(rows) for monomial, rows in result.items()}

        terms = []
        values = polynomial(root)
        for monomial, coefficient in values.items():
            moment = self.wick(monomial) if self.mode == "shared" else self.independent_moment(monomial)
            if moment:
                terms.append((engine.mul(coefficient, moment), F(1)))
        result = engine.linear(terms)
        self.diagnostics.append({"species": species, "local_terms": len(values), "nodes": len(engine.nodes)})
        polynomial.cache_clear()
        return result

    def integrate_species(self, root, species):
        """Demand only coefficients whose exact local moment is nonzero.

        Expanding all residual coefficients first can allocate millions of
        products that Gaussian/angle parity immediately annihilates. Supports
        contain no residual circuits; the weighted coefficient DAG is built
        only after the corresponding conditional/full local moment survives.
        """
        engine = self.engine

        @lru_cache(maxsize=None)
        def support(node):
            if not engine.has_species(node, species):
                return frozenset(((),))
            item = engine.nodes[node]
            if item[0] == "field":
                return frozenset(((item[1],),))
            if item[0] == "linear":
                result = set().union(*(support(child) for child, _ in item[1]))
            else:
                result = set()
                for a in support(item[1]):
                    for b in support(item[2]):
                        result.add(tuple(sorted(a+b)))
                        if len(result) > self.max_local_terms:
                            raise MemoryError("Local Gaussian support budget reached")
            if len(result) > self.max_local_terms:
                raise MemoryError("Local Gaussian support budget reached")
            return frozenset(result)

        def subtract(target, selected):
            tail = list(target)
            for atom in selected:
                try:
                    tail.remove(atom)
                except ValueError:
                    return None
            return tuple(tail)

        @lru_cache(maxsize=None)
        def coefficient(node, monomial):
            if monomial not in support(node):
                return 0
            if not engine.has_species(node, species):
                return node
            item = engine.nodes[node]
            if item[0] == "field":
                return 1
            if item[0] == "linear":
                return engine.linear((coefficient(child, monomial), weight) for child, weight in item[1])
            a, b = item[1:]
            terms = []
            for left in support(a):
                right = subtract(monomial, left)
                if right is not None and right in support(b):
                    terms.append((engine.mul(coefficient(a, left), coefficient(b, right)), F(1)))
            return engine.linear(terms)

        root_support = support(root)
        terms = []
        for monomial in sorted(root_support):
            moment = self.wick(monomial) if self.mode == "shared" else self.independent_moment(monomial)
            if moment:
                terms.append((engine.mul(coefficient(root, monomial), moment), F(1)))
        result = engine.linear(terms)
        self.diagnostics.append({"species": species, "local_terms": len(root_support),
                                 "nonzero_local_moments": len(terms), "nodes": len(engine.nodes)})
        support.cache_clear(); coefficient.cache_clear()
        return result

    def compact(self, root):
        """Release dead elimination intermediates after every Gaussian species.

        Old nodes are immutable and otherwise accumulate across hundreds of
        species. Only the current root and its descendants affect the moment.
        Reindexing changes storage only; exact coefficients/fields are retained.
        """
        old = self.engine
        keep = set()
        stack = [root]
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
        new = MomentCircuit(max_nodes=old.max_nodes, max_dependency_bytes=old.max_dependency_bytes)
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

    def reduce(self, roots, reporter=None):
        """Integrate amplitude species without expanding all triangular paths."""
        root = 1
        for slot, source_root in enumerate(roots):
            root = self.engine.mul(root, self.positioned(source_root, slot))
        species = sorted(self.engine.species_at(root),
                         key=lambda sid: (int(sid[1:].split("_")[0]), sid[0], sid))
        if self.elimination_order == "inner":
            species.reverse()
        elif self.elimination_order == "scalar-first":
            species.sort(key=lambda sid: (sid[0] != "b", -int(sid[1:].split("_")[0]), sid))
        adaptive = self.elimination_order == "minimum-overlap"
        remaining = set(species)
        steps = range(len(species))
        iterator = reporter.track(steps, description="Eliminate Gaussian species", unit="species") if reporter else steps
        for step in iterator:
            sid = self.minimum_overlap(remaining) if adaptive else species[step]
            root = self.integrate_species(root, sid)
            root = self.compact(root)
            self.diagnostics[-1]["retained_nodes"] = len(self.engine.nodes)
            remaining.remove(sid)
        if self.engine.dependencies[root]:
            raise AssertionError("Unintegrated amplitude species remain")
        return root

    def minimum_overlap(self, remaining):
        """Choose a storage order using actual remaining circuit overlaps.

        A species present in both factors of many products tends to create
        more Wick-coefficient intermediates. Count repeated dependency masks
        once, then choose the smallest overlap/occurrence score. This changes
        the order of exact Gaussian integrations, never their finite law.
        """
        engine = self.engine
        absent = remaining.difference(engine.species_bits)
        if absent:
            # Exact earlier cancellations can remove an entire unused bank.
            # Its integral is then the unit factor; do not look up a deleted
            # dependency bit or reinterpret the missing species as a failure.
            return min(absent)
        overlaps, occurrences = Counter(), Counter()
        for node, mask in zip(engine.nodes, engine.dependencies):
            if mask:
                occurrences[mask] += 1
            if node[0] == "product":
                overlap = engine.dependencies[node[1]] & engine.dependencies[node[2]]
                if overlap:
                    overlaps[overlap] += 1
        bits = {engine.species_bits[sid]: sid for sid in remaining}
        costs = {sid: [0, 0] for sid in remaining}
        for kind, counts in enumerate((overlaps, occurrences)):
            for mask, count in counts.items():
                while mask:
                    bit = mask & -mask
                    sid = bits.get(bit)
                    if sid is not None:
                        costs[sid][kind] += count
                    mask ^= bit
        return min(remaining, key=lambda sid: (*costs[sid], sid))

    def expand_kernels(self, root, max_terms=1000000):
        """Export the conditional polynomial, with an explicit memory guard."""
        engine = self.engine
        @lru_cache(maxsize=None)
        def expand(node):
            item = engine.nodes[node]
            if item[0] == "constant":
                return {(): item[1]} if item[1] else {}
            if item[0] == "kernel":
                return {(node,): F(1)}
            answer = defaultdict(F)
            if item[0] == "linear":
                for child, weight in item[1]:
                    for monomial, value in expand(child).items():
                        answer[monomial] += weight*value
            elif item[0] == "product":
                for left, value in expand(item[1]).items():
                    for right, other in expand(item[2]).items():
                        answer[tuple(sorted(left+right))] += value*other
            else:
                raise ValueError("An amplitude field remains in the reduced expression")
            if len(answer) > max_terms:
                raise MemoryError("Conditional-kernel polynomial budget reached")
            return {monomial: value for monomial, value in answer.items() if value}
        return expand(root)
