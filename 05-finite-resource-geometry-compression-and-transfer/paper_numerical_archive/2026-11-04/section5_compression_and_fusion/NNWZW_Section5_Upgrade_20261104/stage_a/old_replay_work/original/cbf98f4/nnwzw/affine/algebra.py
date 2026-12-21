"""S1: finite ``sl(N)`` data in the matrix-unit basis, with exact arithmetic.

Basis and normalisation
-----------------------
The basis is ``{E_ij : i != j} u {H_a = E_aa - E_{a+1,a+1}}``, so every
structure constant is an integer:

    [E_ij, E_kl] = delta_jk E_il - delta_li E_kj .

The invariant form is the defining-representation trace form ``(X,Y) = tr(XY)``.
For ``sl(N)`` all roots are long, the highest root is ``theta = e_1 - e_N`` with
``E_theta = E_1N``, and ``(H_theta, H_theta) = 2``: this is the normalisation in
which the affine level is an integer,

    [X_m, Y_n] = [X,Y]_{m+n} + k m delta_{m+n,0} tr(XY) .

That central term is *not* inserted by hand here: ``nnwzw.operator.car`` derives
``S(A,B) = tr(PA(1-P)B) - tr(PB(1-P)A) = K m tr(T^a T^b) delta_{m+n,0}`` from the
CAR sea, and :mod:`nnwzw.affine.fock` checks the two against each other.

The compact real form is used for the Hermitian adjoint, ``E_ij^dagger = E_ji``
and ``H_a^dagger = H_a``, hence ``(X_m)^dagger = (X^dagger)_{-m}``.
"""
from __future__ import annotations

import itertools
from fractions import Fraction

Q = Fraction


# ---------------------------------------------------------------- exact linalg
def mat_zeros(r, c):
    return [[Q(0)] * c for _ in range(r)]


def mat_mul(a, b):
    n, m, p = len(a), len(b), len(b[0])
    out = mat_zeros(n, p)
    for i in range(n):
        ai = a[i]
        oi = out[i]
        for t in range(m):
            v = ai[t]
            if v:
                bt = b[t]
                for j in range(p):
                    if bt[j]:
                        oi[j] += v * bt[j]
    return out


def mat_sub(a, b):
    return [[a[i][j] - b[i][j] for j in range(len(a[0]))] for i in range(len(a))]


def mat_T(a):
    return [list(col) for col in zip(*a)]


def solve_exact(a, b):
    """Solve ``a x = b`` exactly for a square non-singular rational ``a``."""
    n = len(a)
    p = len(b[0])
    aug = [list(a[i]) + list(b[i]) for i in range(n)]
    row = 0
    for col in range(n):
        piv = next((r for r in range(row, n) if aug[r][col]), None)
        if piv is None:
            raise ValueError("singular matrix")
        aug[row], aug[piv] = aug[piv], aug[row]
        pv = aug[row][col]
        aug[row] = [v / pv for v in aug[row]]
        for r in range(n):
            if r != row and aug[r][col]:
                f = aug[r][col]
                aug[r] = [aug[r][j] - f * aug[row][j] for j in range(n + p)]
        row += 1
    return [aug[i][n:] for i in range(n)]


# ------------------------------------------------------------------- algebra
class SLN:
    """The Lie algebra ``sl(N)`` in the matrix-unit basis."""

    def __init__(self, n: int):
        self.n = n
        self.basis_labels = []
        for i, j in itertools.product(range(n), repeat=2):
            if i != j:
                self.basis_labels.append(("E", i, j))
        for a in range(n - 1):
            self.basis_labels.append(("H", a, a))
        self.dim = len(self.basis_labels)
        assert self.dim == n * n - 1
        self.mats = [self._label_matrix(lb) for lb in self.basis_labels]
        self._index = {lb: i for i, lb in enumerate(self.basis_labels)}
        self.dual_coxeter = n
        self._struct = self._structure_constants()
        self._traceform = [[self._trace(self.mats[a], self.mats[b])
                            for b in range(self.dim)] for a in range(self.dim)]
        self._adjoint = [self._index[self._dagger_label(lb)]
                         for lb in self.basis_labels]

    # -- basic matrix helpers -------------------------------------------------
    def _label_matrix(self, lb):
        n = self.n
        m = mat_zeros(n, n)
        if lb[0] == "E":
            m[lb[1]][lb[2]] = Q(1)
        else:
            a = lb[1]
            m[a][a] = Q(1)
            m[a + 1][a + 1] = Q(-1)
        return m

    def _dagger_label(self, lb):
        return ("E", lb[2], lb[1]) if lb[0] == "E" else lb

    @staticmethod
    def _trace(a, b):
        return sum(a[i][j] * b[j][i] for i in range(len(a)) for j in range(len(a)))

    def expand(self, m):
        """Coefficients of a traceless matrix in the basis."""
        n = self.n
        out = [Q(0)] * self.dim
        for i in range(n):
            for j in range(n):
                if i != j and m[i][j]:
                    out[self._index[("E", i, j)]] = m[i][j]
        run = Q(0)
        for a in range(n - 1):
            run += m[a][a]
            out[self._index[("H", a, a)]] = run
        return out

    def _structure_constants(self):
        out = {}
        for a in range(self.dim):
            for b in range(self.dim):
                comm = mat_sub(mat_mul(self.mats[a], self.mats[b]),
                               mat_mul(self.mats[b], self.mats[a]))
                coeffs = self.expand(comm)
                out[(a, b)] = tuple((c, coeffs[c]) for c in range(self.dim) if coeffs[c])
        return out

    def bracket(self, a: int, b: int):
        """``[X^a, X^b]`` as a sparse list of ``(index, coefficient)``."""
        return self._struct[(a, b)]

    def trace_form(self, a: int, b: int) -> Fraction:
        return self._traceform[a][b]

    def adjoint_index(self, a: int) -> int:
        """Index of ``(X^a)^dagger`` in the compact real form."""
        return self._adjoint[a]

    # -- representations ------------------------------------------------------
    def defining_rep(self):
        return Representation(self, [ [row[:] for row in m] for m in self.mats ],
                              [[Q(1) if i == j else Q(0) for j in range(self.n)]
                               for i in range(self.n)], label="defining")

    def tensor_square_rep(self):
        n = self.n
        d = n * n
        mats = []
        for a in range(self.dim):
            x = self.mats[a]
            m = mat_zeros(d, d)
            for i in range(n):
                for j in range(n):
                    for p in range(n):
                        if x[p][i]:
                            m[p * n + j][i * n + j] += x[p][i]
                        if x[p][j]:
                            m[i * n + p][i * n + j] += x[p][j]
            mats.append(m)
        gram = [[Q(1) if i == j else Q(0) for j in range(d)] for i in range(d)]
        return Representation(self, mats, gram, label="tensor2")

    def sym2_rep(self):
        return self._tensor2_subspace(symmetric=True)

    def wedge2_rep(self):
        return self._tensor2_subspace(symmetric=False)

    def _tensor2_subspace(self, symmetric: bool):
        n = self.n
        t2 = self.tensor_square_rep()
        cols = []
        for i in range(n):
            for j in range(i, n):
                if i == j:
                    if not symmetric:
                        continue
                    v = [Q(0)] * (n * n)
                    v[i * n + i] = Q(1)
                else:
                    v = [Q(0)] * (n * n)
                    v[i * n + j] = Q(1)
                    v[j * n + i] = Q(1) if symmetric else Q(-1)
                cols.append(v)
        bmat = mat_T(cols)                      # (n^2) x dim
        return t2.restrict(bmat, label="sym2" if symmetric else "wedge2")

    def trivial_rep(self):
        return Representation(self, [mat_zeros(1, 1) for _ in range(self.dim)],
                              [[Q(1)]], label="trivial")


class Representation:
    """A finite-dimensional rep with an explicit invariant Hermitian form."""

    def __init__(self, alg: SLN, mats, gram, label: str = ""):
        self.alg = alg
        self.mats = mats
        self.gram = gram
        self.dim = len(gram)
        self.label = label

    def restrict(self, bmat, label=""):
        """Restrict to the span of the columns of ``bmat`` (exact)."""
        bt = mat_T(bmat)
        g = mat_mul(bt, mat_mul(self.gram, bmat))
        mats = []
        for x in self.mats:
            rhs = mat_mul(bt, mat_mul(self.gram, mat_mul(x, bmat)))
            mats.append(solve_exact([row[:] for row in g], rhs))
        return Representation(self.alg, mats, g, label=label)

    def casimir(self):
        """``Omega = sum_A X^A X_A`` with dual bases w.r.t. the trace form."""
        alg = self.alg
        dual = solve_exact([row[:] for row in alg._traceform],
                           [[Q(1) if i == j else Q(0) for j in range(alg.dim)]
                            for i in range(alg.dim)])
        out = mat_zeros(self.dim, self.dim)
        for a in range(alg.dim):
            for b in range(alg.dim):
                if dual[a][b]:
                    prod = mat_mul(self.mats[a], self.mats[b])
                    for i in range(self.dim):
                        for j in range(self.dim):
                            if prod[i][j]:
                                out[i][j] += dual[a][b] * prod[i][j]
        return out

    def conformal_weight(self, level: int) -> Fraction:
        """``h = Omega / (2(k + h^vee))``; Omega must act as a scalar."""
        om = self.casimir()
        c = om[0][0]
        for i in range(self.dim):
            for j in range(self.dim):
                expect = c if i == j else Q(0)
                if om[i][j] != expect:
                    raise ValueError("Casimir is not scalar: rep is reducible")
        return Q(c, 2 * (level + self.alg.dual_coxeter))
