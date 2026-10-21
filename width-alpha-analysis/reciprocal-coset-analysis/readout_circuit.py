"""Factorized exact Wakimoto currents and affine normal products.

This is an arithmetic storage backend, not a different finite readout. It
avoids expanding every root path in a large triangular parent. Coefficients
are exact Fractions. The elementary-normal expression is recoverable with
expand() on small examples for independent comparison with ExactWick.
"""
from fractions import Fraction as F
from functools import lru_cache
from math import factorial


class Circuit:
    def __init__(self, max_nodes=None, max_memberships=None):
        self.nodes = [("constant", F(0)), ("constant", F(1))]
        self.ids = {node: i for i, node in enumerate(self.nodes)}
        self.dependencies = [frozenset(), frozenset()]
        self.lambdas = {}
        self.max_nodes, self.max_memberships = max_nodes, max_memberships
        self.memberships = 0

    def intern(self, node, dependencies):
        if node not in self.ids:
            dependencies = frozenset(dependencies)
            if self.max_nodes and len(self.nodes) >= self.max_nodes:
                raise MemoryError("Declared readout-circuit node budget reached")
            if self.max_memberships and self.memberships+len(dependencies) > self.max_memberships:
                raise MemoryError("Declared readout-circuit dependency budget reached")
            self.ids[node] = len(self.nodes)
            self.nodes.append(node)
            self.dependencies.append(dependencies)
            self.memberships += len(dependencies)
        return self.ids[node]

    def field(self, kind, species, derivative=0):
        atom = kind, species, derivative
        return self.intern(("field", atom), (atom,))

    def linear(self, terms):
        result = {}
        pending = list(terms)
        while pending:
            child, coefficient = pending.pop()
            coefficient = F(coefficient)
            if child and coefficient:
                if self.nodes[child][0] == "linear":
                    pending.extend((node, coefficient*c) for node, c in self.nodes[child][1])
                else:
                    result[child] = result.get(child, F(0)) + coefficient
        rows = tuple(sorted((child, coefficient) for child, coefficient in result.items() if coefficient))
        if not rows:
            return 0
        if len(rows) == 1 and rows[0][1] == 1:
            return rows[0][0]
        return self.intern(("linear", rows), set().union(*(self.dependencies[child] for child, _ in rows)))

    def add(self, *children):
        return self.linear((child, 1) for child in children)

    def mul(self, a, b):
        if not a or not b:
            return 0
        if a == 1:
            return b
        if b == 1:
            return a
        a, b = sorted((a, b))
        return self.intern(("product", a, b), self.dependencies[a] | self.dependencies[b])

    @lru_cache(maxsize=None)
    def partial(self, node, atom):
        if atom not in self.dependencies[node]:
            return 0
        item = self.nodes[node]
        if item[0] == "field":
            return int(item[1] == atom)
        if item[0] == "linear":
            return self.linear((self.partial(child, atom), c) for child, c in item[1])
        if item[0] == "product":
            a, b = item[1:]
            return self.add(self.mul(self.partial(a, atom), b), self.mul(a, self.partial(b, atom)))
        return 0

    @lru_cache(maxsize=None)
    def derivative(self, node):
        item = self.nodes[node]
        if item[0] == "field":
            kind, species, d = item[1]
            return self.field(kind, species, d+1)
        if item[0] == "linear":
            return self.linear((self.derivative(child), c) for child, c in item[1])
        if item[0] == "product":
            a, b = item[1:]
            return self.add(self.mul(self.derivative(a), b), self.mul(a, self.derivative(b)))
        return 0

    def derivative_order(self, node, order):
        for _ in range(order):
            node = self.derivative(node)
        return node

    def parent(self, n, level=1, offset=0):
        """Literal historical recursion p=-beta, q=-gamma, factorized only."""
        if n == 1:
            return [[0]], 0
        child, stress = self.parent(n-1, level+1, offset+1)
        sid = f"b{offset}"
        lam = F(level+n, n*(n-1)); self.lambdas[sid] = lam
        xi = self.field("s", sid)
        ps = [self.field("p", f"g{offset}_{offset+i+1}") for i in range(n-1)]
        qs = [self.field("q", f"g{offset}_{offset+i+1}") for i in range(n-1)]
        pq = self.add(*(self.mul(p, q) for p, q in zip(ps, qs)))
        matrix = [[0]*n for _ in range(n)]
        matrix[0][0] = self.linear(((xi, n-1), (pq, -1)))
        for i in range(n-1):
            matrix[0][i+1] = self.linear(((ps[i], -1),))
            matrix[i+1][0] = self.linear(
                [(self.mul(qs[i], pq), 1)] + [(self.mul(child[i][j], qs[j]), 1) for j in range(n-1)]
                + [(self.mul(qs[i], xi), -n), (self.derivative(qs[i]), level)])
            for j in range(n-1):
                matrix[i+1][j+1] = self.add(child[i][j], self.linear(((xi, -1),)) if i == j else 0,
                                           self.mul(qs[i], ps[j]))
        stress = self.linear([(stress, 1), (self.mul(xi, xi), 1/(2*lam)),
                              (self.derivative(xi), 1/(2*lam))]
                             + [(self.mul(p, self.derivative(q)), -1) for p, q in zip(ps, qs)])
        return matrix, stress

    def embed(self, matrix, small, large, second=False):
        if second:
            return [[self.add(*(matrix[a*large+i][a*large+j] for a in range(small)))
                     for j in range(large)] for i in range(large)]
        return [[self.add(*(matrix[i*large+a][j*large+a] for a in range(large)))
                 for j in range(small)] for i in range(small)]

    def affine_normal(self, left, right):
        """Exact elementary-normal expansion of the affine constant term.

        A current is at most linear in each beta/xi and has no derivative beta.
        At most two cross contractions occur. Single contractions carry the
        corresponding Taylor derivative; the double beta/gamma contraction
        has coefficient -1/2 times a second left Taylor derivative.
        """
        answer = [(self.mul(left, right), F(1))]
        right_atoms = self.dependencies[right]
        for atom in self.dependencies[left]:
            kind, species, derivative = atom
            if kind == "s":
                partners = [(atom, self.lambdas[species], 2)] if derivative == 0 else []
            elif kind == "p" and derivative == 0:
                partners = [(("q", species, d), F(-1), 1+d) for d in (0, 1)]
            elif kind == "q":
                partners = [(("p", species, 0), F((-1)**derivative), 1+derivative)]
            else:
                raise ValueError("Affine current atom outside the audited derivative scope")
            for partner, coefficient, pole in partners:
                if partner in right_atoms:
                    a = self.derivative_order(self.partial(left, atom), pole)
                    b = self.partial(right, partner)
                    answer.append((self.mul(a, b), coefficient/F(factorial(pole))))
        left_p = [a for a in self.dependencies[left] if a[0] == "p"]
        right_p = {a[1] for a in right_atoms if a[0] == "p"}
        for p in left_p:
            qi = "q", p[1], 0
            if qi not in right_atoms:
                continue
            a = self.partial(left, p)
            for q in self.dependencies[a]:
                if q[0] == "q" and q[2] == 0 and q[1] in right_p:
                    b = self.partial(self.partial(right, qi), ("p", q[1], 0))
                    if b:
                        left_remaining = self.derivative_order(self.partial(a, q), 2)
                        answer.append((self.mul(left_remaining, b), F(-1, 2)))
        return self.linear(answer)

    def affine_stress(self, matrix, level):
        dimension = len(matrix)
        trace = self.add(*(matrix[i][i] for i in range(dimension)))
        terms = [(self.affine_normal(matrix[i][j], matrix[j][i]), F(1, 2*(level+dimension)))
                 for i in range(dimension) for j in range(dimension)]
        if trace:
            terms.append((self.affine_normal(trace, trace), F(-1, 2*dimension*(level+dimension))))
        return self.linear(terms)

    @lru_cache(maxsize=None)
    def expand(self, node):
        """Small-rank verification only: materialize the exact polynomial."""
        from models import add, scale
        from exact_readout import mul
        item = self.nodes[node]
        if item[0] == "constant":
            return {(): item[1]} if item[1] else {}
        if item[0] == "field":
            return {(item[1],): F(1)}
        if item[0] == "linear":
            return add(*(scale(self.expand(child), coefficient) for child, coefficient in item[1]))
        return mul(self.expand(item[1]), self.expand(item[2]))

    def values(self, atoms):
        """Evaluate the literal finite readout on supplied elementary field jets."""
        values = []
        for item in self.nodes:
            if item[0] == "constant":
                value = float(item[1])
            elif item[0] == "field":
                value = atoms[item[1]]
            elif item[0] == "linear":
                value = sum(float(c)*values[child] for child, c in item[1])
            else:
                value = values[item[1]]*values[item[2]]
            values.append(value)
        return values
