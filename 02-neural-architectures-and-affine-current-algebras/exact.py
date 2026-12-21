"""Exact commuting Wick calculus. No target correlator enters the evaluator.

A field is (kind, derivative), where a=partial(phi), b=beta, g=gamma.
Products in a polynomial are elementary Wick ordered. OPE regular coefficients
are calculated, not equated with commutative multiplication.
"""
from collections import defaultdict
from functools import lru_cache
from itertools import product
from math import factorial
import sympy as s

k, Q = s.symbols('k Q', positive=True)


def reduce(c):
    n, d = s.fraction(s.cancel(c))
    relation = Q**2 - 2*(k+2)
    n = s.rem(n, relation, Q)
    d = s.rem(d, relation, Q)
    return s.cancel(n/d)


def clean(p):
    return {m: v for m, c in p.items() if (v := reduce(c)) != 0}


def add(*ps):
    out = defaultdict(lambda: s.S.Zero)
    for p in ps:
        for m, c in p.items():
            out[m] += c
    return clean(out)


def scale(p, c):
    return clean({m: c*v for m, v in p.items()})


def mul(*ps):
    out = {(): s.S.One}
    for p in ps:
        tmp = defaultdict(lambda: s.S.Zero)
        for a, x in out.items():
            for b, y in p.items():
                tmp[tuple(sorted(a+b))] += x*y
        out = clean(tmp)
    return out


def field(kind, derivative=0):
    return {((kind, derivative),): s.S.One}


def derivative(p):
    out = defaultdict(lambda: s.S.Zero)
    for mon, c in p.items():
        for j, (kind, d) in enumerate(mon):
            other = list(mon)
            other[j] = (kind, d+1)
            out[tuple(sorted(other))] += c
    return clean(out)


a, b, g = (field(x) for x in ('a', 'b', 'g'))


def currents(sigma):
    e = b
    h = add(scale(a, s.I*Q), scale(mul(b, g), -2*sigma))
    f = add(scale(mul(a, g), s.I*sigma*Q),
            scale(derivative(g), sigma*k), scale(mul(b, g, g), -1))
    T = add(scale(mul(a, a), -s.Rational(1, 2)),
            scale(derivative(a), -s.I/Q),
            scale(mul(b, derivative(g)), sigma))
    J = (scale(add(e, f), s.Rational(1, 2)),
         scale(add(e, scale(f, -1)), 1/(2*s.I)), scale(h, s.Rational(1, 2)))
    return dict(e=e, h=h, f=f, T=T, J=J)


class ExactWick:
    def __init__(self, sigma, boson_scale=1, ghost_scale=1):
        self.sigma = sigma
        self.boson_scale = s.sympify(boson_scale)
        self.ghost_scale = s.sympify(ghost_scale)

    def pair(self, x, y):
        tx, dx = x
        ty, dy = y
        if tx == ty == 'a':
            c, p = -self.boson_scale, 2
        elif (tx, ty) == ('b', 'g'):
            c, p = self.sigma*self.ghost_scale, 1
        elif (tx, ty) == ('g', 'b'):
            c, p = -self.sigma*self.ghost_scale, 1
        else:
            return s.S.Zero, 0
        return c*(-1)**dx*s.factorial(p+dx+dy-1)/s.factorial(p-1), p+dx+dy

    @lru_cache(None)
    def match(self, left, right):
        if not left:
            return (((), right, 0, s.S.One),)
        x, tail = left[0], left[1:]
        out = []
        for aa, bb, p, c in self.match(tail, right):
            out.append(((x,)+aa, bb, p, c))
        for j, y in enumerate(right):
            v, q = self.pair(x, y)
            if v:
                for aa, bb, p, c in self.match(tail, right[:j]+right[j+1:]):
                    out.append((aa, bb, p+q, v*c))
        return tuple(out)

    @staticmethod
    @lru_cache(None)
    def taylor(mon, order):
        if not mon:
            return (((), s.S.One),) if order == 0 else ()
        out = []
        kind, d = mon[0]
        for n in range(order+1):
            for tail, c in ExactWick.taylor(mon[1:], order-n):
                out.append((tuple(sorted(((kind, d+n),)+tail)), c/s.factorial(n)))
        return tuple(out)

    def ope(self, left, right, regular=False):
        out = defaultdict(lambda: defaultdict(lambda: s.S.Zero))
        for x, cx in left.items():
            for y, cy in right.items():
                for aa, bb, p, c in self.match(x, y):
                    for t in range(p+int(regular)):
                        for mon, v in self.taylor(aa, t):
                            out[p-t][tuple(sorted(mon+bb))] += cx*cy*c*v
        return {p: v for p, poly in out.items() if (v := clean(poly))}

    def normal(self, left, right):
        return self.ope(left, right, regular=True).get(0, {})

    def moment(self, operators, positions):
        """Complete labelled pairings, NOT an OPE/Ward recursion."""
        out = s.S.Zero
        for terms in product(*(tuple(op.items()) for op in operators)):
            coefficient = s.prod(c for mon, c in terms)
            fields = tuple((i, x) for i, (mon, c) in enumerate(terms) for x in mon)

            @lru_cache(None)
            def visit(items):
                if not items:
                    return s.S.One
                if len(items) % 2:
                    return s.S.Zero
                (ix, x), tail = items[0], items[1:]
                v = s.S.Zero
                for j, (iy, y) in enumerate(tail):
                    if ix == iy:
                        continue
                    c, p = self.pair(x, y)
                    if c:
                        v += c/(positions[ix]-positions[iy])**p * visit(tail[:j]+tail[j+1:])
                return v

            out += coefficient*visit(fields)
        return reduce(s.factor(out))


def same(p, q):
    return not add(p, scale(q, -1))


def same_ope(p, q):
    return all(same(p.get(n, {}), q.get(n, {})) for n in set(p)|set(q))


def affine_expected(x, y, model):
    e, h, f = (model[x] for x in ('e', 'h', 'f'))
    table = {('h', 'h'): {2: {(): 2*k}},
             ('h', 'e'): {1: scale(e, 2)}, ('e', 'h'): {1: scale(e, -2)},
             ('h', 'f'): {1: scale(f, -2)}, ('f', 'h'): {1: scale(f, 2)},
             ('e', 'f'): {2: {(): k}, 1: h},
             ('f', 'e'): {2: {(): k}, 1: scale(h, -1)}}
    return table.get((x, y), {})


def chevallley_ward(word, positions):
    """Independent target recursion, used only AFTER free-field evaluation."""
    if not word:
        return s.S.One
    if len(word) == 1:
        return s.S.Zero
    metric = {('h','h'): 2*k, ('e','f'): k, ('f','e'): k}
    bracket = {('h','e'): (2,'e'), ('e','h'): (-2,'e'),
               ('h','f'): (-2,'f'), ('f','h'): (2,'f'),
               ('e','f'): (1,'h'), ('f','e'): (-1,'h')}
    out = 0
    for j in range(1, len(word)):
        d = positions[0]-positions[j]
        remaining = word[1:j]+word[j+1:]
        zz = positions[1:j]+positions[j+1:]
        out += metric.get((word[0], word[j]), 0)/d**2 * chevallley_ward(remaining, zz)
        if (word[0], word[j]) in bracket:
            c, t = bracket[(word[0], word[j])]
            out += c/d * chevallley_ward((t,)+remaining, (positions[j],)+zz)
    return s.factor(out)


def serialize(p):
    return {' '.join(kind+str(d) for kind, d in mon) or '1': str(c)
            for mon, c in sorted(p.items())}


def serialize_ope(p):
    return {str(n): serialize(v) for n, v in sorted(p.items(), reverse=True)}
