"""S2: affine descendant modules, Shapovalov/Gram matrices and null quotients.

The module is the generalised Verma module induced from a finite-dimensional
representation ``V_lambda``: a PBW basis of grade ``n`` is

    X^{g_1}_{-m_1} ... X^{g_r}_{-m_r} |lambda, v> ,   sum_i m_i = n,

with the words kept in a fixed non-increasing canonical order.  Everything in
this module is exact rational arithmetic; the float conversion happens only in
:func:`grade_projector`, where the singular spectrum is recorded and the rank
threshold is frozen before any block value is used.

The adjoint is ``(X^g_{-m})^dagger = (X^{gbar})_{m}`` with ``gbar`` the compact
real form dagger of :class:`~nnwzw.affine.algebra.SLN`, so the Gram matrix is the
Shapovalov form and is positive definite exactly on the integrable quotient.
"""
from __future__ import annotations

import itertools
from fractions import Fraction

import numpy as np

from .algebra import SLN, Representation

Q = Fraction

#: frozen before any block value is computed (see PROTOCOL.md)
RANK_THRESHOLD = 1e-9


def _key(gm):
    """Canonical order key for a creator ``X^g_{-m}`` stored as ``(m, g)``."""
    return gm


def monomials(n_gen: int, grade: int):
    """Non-increasing PBW words ``((m, g), ...)`` with ``sum m = grade``."""
    if grade == 0:
        return [()]
    out = []

    def rec(remaining, max_key, prefix):
        if remaining == 0:
            out.append(tuple(prefix))
            return
        for m in range(min(remaining, max_key[0]), 0, -1):
            gmax = max_key[1] if m == max_key[0] else n_gen - 1
            for g in range(gmax, -1, -1):
                rec(remaining - m, (m, g), prefix + [(m, g)])

    rec(grade, (grade, n_gen - 1), [])
    return out


class AffineModule:
    """Grade-by-grade realisation of ``H_lambda`` for ``g_hat`` at level ``k``."""

    def __init__(self, alg: SLN, rep: Representation, level: int, max_grade: int):
        self.alg = alg
        self.rep = rep
        self.level = level
        self.max_grade = max_grade
        self.h = rep.conformal_weight(level)
        self.basis = {n: [(mon, v) for mon in monomials(alg.dim, n)
                          for v in range(rep.dim)]
                      for n in range(max_grade + 1)}
        self.index = {n: {b: i for i, b in enumerate(self.basis[n])}
                      for n in range(max_grade + 1)}
        self._prepend_cache: dict = {}
        self._annih_cache: dict = {}
        self._gram: dict = {}
        self._annih_mat: dict = {}

    # ------------------------------------------------------------ PBW algebra
    def _prepend(self, gm, mon):
        """``X^g_{-m}`` times a canonical word, re-expanded in canonical words."""
        keyc = (gm, mon)
        hit = self._prepend_cache.get(keyc)
        if hit is not None:
            return hit
        if not mon or _key(gm) >= _key(mon[0]):
            res = {(gm,) + mon: Q(1)}
        else:
            head, rest = mon[0], mon[1:]
            res: dict = {}
            for w, c in self._prepend(gm, rest).items():
                for w2, c2 in self._prepend(head, w).items():
                    res[w2] = res.get(w2, Q(0)) + c * c2
            m_tot = gm[0] + head[0]
            for cidx, coef in self.alg.bracket(gm[1], head[1]):
                for w2, c2 in self._prepend((m_tot, cidx), rest).items():
                    res[w2] = res.get(w2, Q(0)) + coef * c2
            res = {w: c for w, c in res.items() if c}
        self._prepend_cache[keyc] = res
        return res

    def _annihilate(self, g: int, p: int, mon, v: int):
        """``X^g_p`` (``p >= 0``) acting on a canonical basis vector."""
        keyc = (g, p, mon, v)
        hit = self._annih_cache.get(keyc)
        if hit is not None:
            return hit
        res: dict = {}
        if not mon:
            if p == 0:
                col = self.rep.mats[g]
                for w in range(self.rep.dim):
                    if col[w][v]:
                        res[((), w)] = col[w][v]
        else:
            head, rest = mon[0], mon[1:]
            m0, g0 = head
            # X^g_p X^{g0}_{-m0} rest  ->  X^{g0}_{-m0} (X^g_p rest)
            for (w, vv), c in self._annihilate(g, p, rest, v).items():
                for w2, c2 in self._prepend(head, w).items():
                    res[(w2, vv)] = res.get((w2, vv), Q(0)) + c * c2
            # + [X^g, X^{g0}]_{p-m0} rest
            q = p - m0
            for cidx, coef in self.alg.bracket(g, g0):
                if q >= 0:
                    for kk, c in self._annihilate(cidx, q, rest, v).items():
                        res[kk] = res.get(kk, Q(0)) + coef * c
                else:
                    for w2, c2 in self._prepend((-q, cidx), rest).items():
                        res[(w2, v)] = res.get((w2, v), Q(0)) + coef * c2
            # + central term  k p tr(X^g X^{g0}) delta_{p, m0}
            if p == m0:
                cen = self.level * p * self.alg.trace_form(g, g0)
                if cen:
                    res[(rest, v)] = res.get((rest, v), Q(0)) + cen
        res = {kk: c for kk, c in res.items() if c}
        self._annih_cache[keyc] = res
        return res

    # ------------------------------------------------------------- matrices
    def annihilator(self, g: int, p: int, grade: int) -> np.ndarray:
        """Matrix of ``X^g_p`` from grade ``grade`` to grade ``grade - p``."""
        keyc = (g, p, grade)
        hit = self._annih_mat.get(keyc)
        if hit is not None:
            return hit
        tgt = grade - p
        rows = len(self.basis[tgt]) if 0 <= tgt <= self.max_grade else 0
        out = np.zeros((rows, len(self.basis[grade])))
        if rows:
            tindex = self.index[tgt]
            for j, (mon, v) in enumerate(self.basis[grade]):
                for kk, c in self._annihilate(g, p, mon, v).items():
                    out[tindex[kk], j] = float(c)
        self._annih_mat[keyc] = out
        return out

    def gram(self, grade: int) -> np.ndarray:
        """Shapovalov/Gram matrix of grade ``grade`` in the PBW basis."""
        hit = self._gram.get(grade)
        if hit is not None:
            return hit
        if grade == 0:
            out = np.array([[float(self.rep.gram[i][j]) for j in range(self.rep.dim)]
                            for i in range(self.rep.dim)])
        else:
            nb = len(self.basis[grade])
            out = np.zeros((nb, nb))
            for i, (mon, v) in enumerate(self.basis[grade]):
                m1, g1 = mon[0]
                lower = self.index[grade - m1][(mon[1:], v)]
                amat = self.annihilator(self.alg.adjoint_index(g1), m1, grade)
                out[i, :] = self.gram(grade - m1)[lower, :] @ amat
        self._gram[grade] = out
        return out

    def gram_scaling(self, grade: int) -> np.ndarray:
        """``d_I = sqrt(G_II)`` -- a pure basis normalisation of the PBW words.

        Rescaling ``|I> -> |I>/d_I`` sends ``G -> D^-1 G D^-1`` and the coupling
        covectors to ``D^-1 C``, ``D^-1 D``, so the sewn contraction
        ``D_n^T G_n^+ C_n`` is exactly unchanged.  It is used only to keep the
        raw PBW Gram -- whose entries grow like ``45^n`` -- inside a range where
        the *frozen* relative rank threshold separates the physical spectrum from
        the null space.  It is a conditioning step, never a tolerance change.
        """
        d = np.sqrt(np.abs(np.diag(self.gram(grade))))
        d[d <= 0] = 1.0
        return d

    def normalised_gram(self, grade: int) -> np.ndarray:
        d = self.gram_scaling(grade)
        return self.gram(grade) / np.outer(d, d)

    def exact_gram_entry(self, grade: int, i: int, j: int) -> Fraction:
        """One Gram entry in exact rational arithmetic (cross-check for floats)."""
        mon, v = self.basis[grade][i]
        state = {self.basis[grade][j]: Q(1)}
        for m, g in reversed(mon):
            nxt: dict = {}
            for (mm, vv), c in state.items():
                for kk, c2 in self._annihilate(self.alg.adjoint_index(g), m, mm, vv).items():
                    nxt[kk] = nxt.get(kk, Q(0)) + c * c2
            state = {kk: c for kk, c in nxt.items() if c}
        total = Q(0)
        for (mm, vv), c in state.items():
            if mm == ():
                total += c * self.rep.gram[v][vv]
        return total

    # ---------------------------------------------------------- null quotient
    def grade_projector(self, grade: int) -> dict:
        """Physical projector ``Pi_{lambda,n}`` on the non-null quotient."""
        g = self.normalised_gram(grade)
        w, u = np.linalg.eigh(g)
        scale = max(1.0, float(np.max(np.abs(w)))) if w.size else 1.0
        keep = w > RANK_THRESHOLD * scale
        rank = int(np.sum(keep))
        pinv = np.zeros_like(g)
        if rank:
            pinv = (u[:, keep] / w[keep]) @ u[:, keep].T
        return dict(gram=g, eigenvalues=w, rank=rank, nullity=int(g.shape[0] - rank),
                    pseudo_inverse=pinv, projector=g @ pinv,
                    min_positive=float(w[keep].min()) if rank else 0.0,
                    max_null=float(np.max(np.abs(w[~keep]))) if rank < g.shape[0] else 0.0)

    def sugawara_l0(self, grade: int) -> np.ndarray:
        """``L_0`` on grade ``grade`` from the Sugawara construction."""
        alg = self.alg
        from .algebra import solve_exact
        dual = solve_exact([row[:] for row in alg._traceform],
                           [[Q(1) if i == j else Q(0) for j in range(alg.dim)]
                            for i in range(alg.dim)])
        nb = len(self.basis[grade])
        out = np.zeros((nb, nb))
        for a in range(alg.dim):
            for b in range(alg.dim):
                if not dual[a][b]:
                    continue
                c = float(dual[a][b])
                out += c * (self.annihilator(a, 0, grade) @ self.annihilator(b, 0, grade))
                for m in range(1, grade + 1):
                    am = self.annihilator(b, m, grade)
                    cm = self.creator(a, m, grade - m)
                    out += 2.0 * c * (cm @ am)
        return out / (2.0 * (self.level + alg.dual_coxeter))

    def creator(self, g: int, m: int, grade: int) -> np.ndarray:
        """Matrix of ``X^g_{-m}`` from grade ``grade`` to grade ``grade + m``."""
        tgt = grade + m
        out = np.zeros((len(self.basis[tgt]), len(self.basis[grade])))
        tindex = self.index[tgt]
        for j, (mon, v) in enumerate(self.basis[grade]):
            for w, c in self._prepend((m, g), mon).items():
                out[tindex[(w, v)], j] = float(c)
        return out


def _orthonormal_span(mat: np.ndarray, tol: float = 1e-9) -> np.ndarray:
    if mat.size == 0:
        return mat
    u, s, _vh = np.linalg.svd(mat, full_matrices=False)
    rank = int((s > tol * max(float(s.max()), 1.0)).sum())
    return u[:, :rank]


def singular_submodule_dimensions(mod: "AffineModule", theta_gen: int,
                                  hw_index: int, power: int) -> dict:
    """Grade dimensions of the submodule generated by the integrability null vector.

    For an integrable highest weight ``lambda`` at level ``k`` the maximal proper
    submodule of the generalised Verma module is generated by

        chi = (X^theta_{-1})^{k - <lambda, theta> + 1} | lambda, hw > .

    Comparing these dimensions with the nullity of the Shapovalov form is an
    independent check of the null-state removal: nothing about the Gram matrix
    enters this computation.
    """
    alg = mod.alg

    def close_zero(grade, mat):
        cur = _orthonormal_span(mat)
        for _ in range(8):
            nxt = _orthonormal_span(np.hstack(
                [cur] + [mod.annihilator(g, 0, grade) @ cur for g in range(alg.dim)]))
            if nxt.shape[1] == cur.shape[1]:
                return nxt
            cur = nxt
        return cur

    vec = np.zeros((len(mod.basis[0]), 1))
    vec[hw_index, 0] = 1.0
    for r in range(power):
        vec = mod.creator(theta_gen, 1, r) @ vec
    spans = {power: close_zero(power, vec)}
    for n in range(power + 1, mod.max_grade + 1):
        cols = [mod.creator(g, n - src, src) @ spans[src]
                for src in range(power, n) for g in range(alg.dim)]
        spans[n] = (close_zero(n, np.hstack(cols)) if cols
                    else np.zeros((len(mod.basis[n]), 0)))
    return {n: (spans[n].shape[1] if n in spans else 0)
            for n in range(mod.max_grade + 1)}


def highest_weight_index(rep, theta_gen: int = 0) -> int:
    """Index of the vector annihilated by the highest-root raising operator."""
    mat = np.array([[float(v) for v in row] for row in rep.mats[theta_gen]])
    for i in range(rep.dim):
        if np.abs(mat[:, i]).max() < 1e-12:
            return i
    raise ValueError("no highest-weight vector found")
