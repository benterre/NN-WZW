"""S2/S3 cross-check: the same current modes acting in the explicit CAR Fock space.

Six complex NS fermions ``psi^A_n``, ``A = 1..6 = C^2 (x) C^3``, ``n`` half-integer,
with the Dirac sea ``n < 0`` filled.  The ``su(2)_3`` current modes are the
fermion bilinears already certified in :mod:`nnwzw.operator.car`,

    J^a_m = sum_n (t^a (x) I_3)^A_B (psi^A_{n-m})^dagger psi^B_n ,

so the level and the Shapovalov form used by :mod:`nnwzw.affine.module` are
*checked against* the CAR inner product rather than assumed.  Only a finite mode
window is kept; every quantity is recomputed at two window sizes and the result
is accepted only where it is window-independent.
"""
from __future__ import annotations

import itertools

import numpy as np

FLAVOURS = 6


def window_modes(width: int):
    """Window ``(A, 2n)`` with ``|n| <= width - 1/2``, ordered; sea is ``n < 0``."""
    twon = [t for t in range(-(2 * width - 1), 2 * width, 2)]
    return [(a, t) for t in twon for a in range(FLAVOURS)]


class FockWindow:
    def __init__(self, width: int):
        self.width = width
        self.modes = window_modes(width)
        self.order = {m: i for i, m in enumerate(self.modes)}
        self.sea = frozenset(m for m in self.modes if m[1] < 0)

    def energy(self, state) -> float:
        e = 0.0
        for a, t in state:
            if t > 0:
                e += t / 2.0
        for m in self.sea:
            if m not in state:
                e += -m[1] / 2.0
        return e

    def _cdag(self, alpha, state, coeff, out):
        if alpha in state:
            return
        sign = (-1) ** sum(1 for b in state if self.order[b] < self.order[alpha])
        new = frozenset(state | {alpha})
        out[new] = out.get(new, 0.0) + sign * coeff

    def _c(self, beta, state, coeff, out):
        if beta not in state:
            return
        sign = (-1) ** sum(1 for b in state if self.order[b] < self.order[beta])
        new = frozenset(state - {beta})
        out[new] = out.get(new, 0.0) + sign * coeff

    def apply_current(self, tmat: np.ndarray, m: int, vec: dict) -> dict:
        """``J_m`` for the one-particle flavour matrix ``tmat`` (6x6, traceless)."""
        out: dict = {}
        for state, coeff in vec.items():
            for (b, tn) in list(state):
                tgt = tn - 2 * m
                if abs(tgt) > 2 * self.width - 1:
                    continue
                for a in range(FLAVOURS):
                    val = tmat[a, b]
                    if val == 0:
                        continue
                    tmp: dict = {}
                    self._c((b, tn), state, coeff * val, tmp)
                    for s2, c2 in tmp.items():
                        self._cdag((a, tgt), s2, c2, out)
        return {s: c for s, c in out.items() if abs(c) > 1e-14}

    def boundary_safe(self, vec: dict, m_used: int) -> bool:
        """True if no occupied/empty mode sits within ``m_used`` of the window edge."""
        edge = 2 * self.width - 1
        for state in vec:
            for a, t in state:
                if t > 0 and t > edge - 2 * m_used:
                    return False
            for mm in self.sea:
                if mm not in state and -mm[1] > edge - 2 * m_used:
                    return False
        return True


def embed_su2(tmat2: np.ndarray) -> np.ndarray:
    """``t (x) I_3`` on ``C^6 = C^2 (x) C^3`` -- the level-rank embedding."""
    return np.kron(np.asarray(tmat2, dtype=float), np.eye(3))


def inner(v1: dict, v2: dict) -> float:
    return sum(v1[s] * v2[s] for s in v1.keys() & v2.keys())


def vacuum(win: FockWindow) -> dict:
    return {win.sea: 1.0}


def charge2_primary(win: FockWindow, su2_pair, su3_pair) -> dict:
    """A ``(j=1, 3bar)`` primary: two fermions added at mode ``-1/2`` ... ``+1/2``.

    ``su2_pair`` and ``su3_pair`` give the SU(2) and SU(3) components of the two
    added fermions; the SU(2) content of ``Lambda^2`` with a fixed antisymmetric
    SU(3) partner is the spin-1 triplet.
    """
    out: dict = {}
    for (i1, r1, c1) in su2_pair:
        for (i2, r2, c2) in su3_pair:
            a1, a2 = 3 * i1 + r1, 3 * i2 + r2
            if a1 == a2:
                continue
            tmp: dict = {}
            win._cdag((a1, 1), win.sea, c1 * c2, tmp)
            for s, cc in tmp.items():
                win._cdag((a2, 1), s, cc, out)
    return {s: c for s, c in out.items() if abs(c) > 1e-14}


def word_state(win: FockWindow, tmats, word, base: dict) -> dict:
    """``X^{g_1}_{-m_1} ... X^{g_r}_{-m_r} |base>`` in the Fock window."""
    vec = base
    for (m, g) in reversed(word):
        vec = win.apply_current(tmats[g], -m, vec)
    return vec
