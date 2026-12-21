"""S3/S4: descendant three-point couplings and the affine sewing formula.

Couplings come from the affine Ward identity ``[J^a_n, V_i(z)] = z^n t^a_i V_i(z)``
alone.  With the standard frame ``(z_1, z_2, z_3, z_4) = (0, x, 1, infinity)``,

    |u(x)> = phi_2(x)|phi_1>            satisfies  X^g_m |u_n> = t^g_(2) |u_{n-m}>  (m >= 1),
    <W|    = <phi_4|phi_3(1)            satisfies  <W| X^g_{-m} = - t^g_(3) <W|     (m >= 1),

the second because ``<0|J^a_{-m} = 0`` for ``m >= 0`` and ``z_4^{-m} -> 0``.
Because ``z_3 = 1`` every mode number drops out of the bra recursion; the grade
enters only through the Gram matrix.  Neither recursion sees a KZ solution.

The primary couplings themselves are *solved* from ``J^g_0`` invariance, not
written down in a chosen Clebsch convention, so no phase or normalisation choice
is smuggled in.
"""
from __future__ import annotations

from fractions import Fraction

import numpy as np

from .algebra import SLN, Representation
from .module import AffineModule

Q = Fraction


def _null_space(a: np.ndarray, tol: float = 1e-10):
    _u, s, vh = np.linalg.svd(a)
    scale = max(1.0, float(s.max())) if s.size else 1.0
    n_null = int(np.sum(s < tol * scale)) + (a.shape[1] - len(s))
    return vh[a.shape[1] - n_null:].conj().T


def orthonormal_rep(rep: Representation) -> list[np.ndarray]:
    """Rep matrices in an orthonormal basis, so ``rho(X^dagger) = rho(X)^dagger``."""
    g = np.array([[float(v) for v in row] for row in rep.gram])
    w, u = np.linalg.eigh(g)
    lmat = (u * np.sqrt(w)) @ u.T
    linv = (u / np.sqrt(w)) @ u.T
    return [lmat @ np.array([[float(v) for v in row] for row in m]).astype(complex) @ linv
            for m in rep.mats], lmat


def hermitian_mixing(alg: SLN) -> np.ndarray:
    """Complex coefficients taking the matrix-unit basis to ``tr(T^aT^b)=delta/2``."""
    n = alg.n
    raw = []
    for i in range(n):
        for j in range(i + 1, n):
            e_ij = alg._index[("E", i, j)]
            e_ji = alg._index[("E", j, i)]
            v = np.zeros(alg.dim, dtype=complex)
            v[e_ij] = 0.5
            v[e_ji] = 0.5
            raw.append(v)
            v = np.zeros(alg.dim, dtype=complex)
            v[e_ij] = -0.5j
            v[e_ji] = 0.5j
            raw.append(v)
    for a in range(n - 1):
        v = np.zeros(alg.dim, dtype=complex)
        v[alg._index[("H", a, a)]] = 1.0
        raw.append(v)
    defn = [np.array([[complex(x) for x in row] for row in m]) for m in alg.mats]
    mats = [sum(c[g] * defn[g] for g in range(alg.dim)) for c in raw]
    # Gram-Schmidt on the trace form of the defining representation
    out_c, out_m = [], []
    for c, m in zip(raw, mats):
        for c2, m2 in zip(out_c, out_m):
            ov = 2.0 * np.trace(m2.conj().T @ m)
            c = c - ov * c2
            m = m - ov * m2
        nrm = np.sqrt(2.0 * np.trace(m.conj().T @ m).real)
        out_c.append(c / nrm)
        out_m.append(m / nrm)
    return np.array(out_c)


def hermitian_generators(rep: Representation, mixing: np.ndarray) -> list[np.ndarray]:
    ortho, _ = orthonormal_rep(rep)
    return [sum(mixing[a, g] * ortho[g] for g in range(len(ortho)))
            for a in range(mixing.shape[0])]


# ----------------------------------------------------------------- couplings
def primary_ket_coupling(alg, rep_lambda, rep1, rep2) -> np.ndarray:
    """Solve ``rho_lambda(X) u = (t_1 + t_2) u`` -- the (12) primary coupling."""
    dl, d1, d2 = rep_lambda.dim, rep1.dim, rep2.dim
    ml = [np.array([[float(v) for v in r] for r in m]) for m in rep_lambda.mats]
    # external labels are the SOURCE basis of the intertwiner V_1 x V_2 -> H_lambda,
    # so the algebra acts on them through the transposed matrix
    m1 = [np.array([[float(v) for v in r] for r in m]).T for m in rep1.mats]
    m2 = [np.array([[float(v) for v in r] for r in m]).T for m in rep2.mats]
    rows = []
    for g in range(alg.dim):
        op = (np.einsum("vw,xy,zt->vxzwyt", ml[g], np.eye(d1), np.eye(d2))
              - np.einsum("vw,xy,zt->vxzwyt", np.eye(dl), m1[g], np.eye(d2))
              - np.einsum("vw,xy,zt->vxzwyt", np.eye(dl), np.eye(d1), m2[g]))
        rows.append(op.reshape(dl * d1 * d2, dl * d1 * d2))
    ns = _null_space(np.vstack(rows))
    if ns.shape[1] != 1:
        raise ValueError(f"(12) coupling space has dimension {ns.shape[1]}, expected 1")
    return ns[:, 0].reshape(dl, d1, d2)


def primary_bra_coupling(alg, rep_lambda, rep3, rep4) -> np.ndarray:
    """Solve ``D rho_lambda(X) = -(t_3 + t_4) D`` -- the (34) primary coupling."""
    dl, d3, d4 = rep_lambda.dim, rep3.dim, rep4.dim
    ml = [np.array([[float(v) for v in r] for r in m]) for m in rep_lambda.mats]
    m3 = [np.array([[float(v) for v in r] for r in m]).T for m in rep3.mats]
    m4 = [np.array([[float(v) for v in r] for r in m]).T for m in rep4.mats]
    rows = []
    for g in range(alg.dim):
        op = (np.einsum("wv,xy,zt->vxzwyt", ml[g], np.eye(d3), np.eye(d4))
              + np.einsum("vw,xy,zt->vxzwyt", np.eye(dl), m3[g], np.eye(d4))
              + np.einsum("vw,xy,zt->vxzwyt", np.eye(dl), np.eye(d3), m4[g]))
        rows.append(op.reshape(dl * d3 * d4, dl * d3 * d4))
    ns = _null_space(np.vstack(rows))
    if ns.shape[1] != 1:
        raise ValueError(f"(34) coupling space has dimension {ns.shape[1]}, expected 1")
    return ns[:, 0].reshape(dl, d3, d4)


def ket_covectors(mod: AffineModule, rep2, u0: np.ndarray, max_grade: int):
    """``C_n[I, mu1, mu2] = <lambda,n,I | u_n>`` from the affine Ward identity."""
    g0 = np.array([[float(v) for v in r] for r in mod.rep.gram])
    m2 = [np.array([[float(v) for v in r] for r in m]).T for m in rep2.mats]
    adj = mod.alg.adjoint_index
    out = [np.einsum("vw,wab->vab", g0, u0)]
    for n in range(1, max_grade + 1):
        prev = out
        cur = np.zeros((len(mod.basis[n]),) + u0.shape[1:], dtype=complex)
        for i, (mon, v) in enumerate(mod.basis[n]):
            m1, g1 = mon[0]
            lower = mod.index[n - m1][(mon[1:], v)]
            cur[i] = np.einsum("bz,az->ab", m2[adj(g1)], prev[n - m1][lower])
        out.append(cur)
    return out


def bra_covectors(mod: AffineModule, rep3, d0: np.ndarray, max_grade: int):
    """``D_n[I, mu3, mu4] = <W | lambda,n,I>``; every mode number drops out."""
    m3 = [np.array([[float(v) for v in r] for r in m]).T for m in rep3.mats]
    out = [d0.astype(complex)]
    for n in range(1, max_grade + 1):
        cur = np.zeros((len(mod.basis[n]),) + d0.shape[1:], dtype=complex)
        for i, (mon, v) in enumerate(mod.basis[n]):
            m1, g1 = mon[0]
            lower = mod.index[n - m1][(mon[1:], v)]
            cur[i] = -np.einsum("ax,xb->ab", m3[g1], out[n - m1][lower])
        out.append(cur)
    return out


def sewn_tensors(mod: AffineModule, ccov, dcov, max_grade: int, threshold: float):
    """``T_n = D_n G_n^+ C_n`` as tensors in ``V_3 x V_4 x V_1 x V_2``."""
    tens, diag = [], []
    for n in range(max_grade + 1):
        # basis-normalised PBW words: exactly equivalent, far better conditioned
        scl = mod.gram_scaling(n)
        g = mod.normalised_gram(n)
        w, u = np.linalg.eigh(g)
        scale = max(1.0, float(np.max(np.abs(w))))
        keep = w > threshold * scale
        c = (ccov[n].reshape(g.shape[0], -1).T / scl).T
        d = (dcov[n].reshape(g.shape[0], -1).T / scl).T
        y = (u[:, keep] / w[keep]) @ (u[:, keep].T @ c)
        t = d.T @ y
        tens.append(t.reshape(dcov[n].shape[1], dcov[n].shape[2],
                              ccov[n].shape[1], ccov[n].shape[2]))
        diag.append(dict(grade=n, span=int(g.shape[0]), rank=int(keep.sum()),
                         min_positive=float(w[keep].min()),
                         max_null=float(np.max(np.abs(w[~keep]))) if (~keep).any() else 0.0))
    return tens, diag


class SewnBlock:
    """One channel of an affine-sewn four-point block."""

    def __init__(self, alg: SLN, level: int, rep_lambda, reps, max_grade: int,
                 threshold: float, name: str = ""):
        self.alg, self.level, self.name = alg, level, name
        self.reps = reps
        self.module = AffineModule(alg, rep_lambda, level, max_grade)
        self.h_lambda = rep_lambda.conformal_weight(level)
        self.h_ext = [r.conformal_weight(level) for r in reps]
        self.alpha = self.h_lambda - self.h_ext[0] - self.h_ext[1]
        self.u0 = primary_ket_coupling(alg, rep_lambda, reps[0], reps[1])
        self.d0 = primary_bra_coupling(alg, rep_lambda, reps[2], reps[3])
        self.ccov = ket_covectors(self.module, reps[1], self.u0, max_grade)
        self.dcov = bra_covectors(self.module, reps[2], self.d0, max_grade)
        self.tensors, self.gram_diagnostics = sewn_tensors(
            self.module, self.ccov, self.dcov, max_grade, threshold)
        self.max_grade = max_grade

    def to_basis(self, mats):
        """Re-express the sewn tensors after external basis changes ``rho -> M rho M^-1``.

        Every external index is the *source* basis of an intertwiner, so it
        carries the transposed action and transforms with ``M^{-T}``.
        """
        inv = [np.linalg.inv(m).T for m in mats]
        return [np.einsum("pa,qb,rc,sd,pqrs->abcd", inv[2], inv[3], inv[0], inv[1], t)
                for t in self.tensors]

    def hat_rho(self, site: int, g: int) -> np.ndarray:
        """Action of ``X^g`` on external index ``site`` (transposed convention)."""
        return np.array([[float(v) for v in r]
                         for r in self.reps[site].mats[g]]).T

    def series(self, x, n_max=None):
        n_max = self.max_grade if n_max is None else n_max
        tot = np.zeros_like(self.tensors[0], dtype=complex)
        for n in range(n_max + 1):
            tot = tot + (x ** n) * self.tensors[n]
        return (x ** float(self.alpha)) * tot


def intertwiner(mats_a, mats_b, tol: float = 1e-9) -> np.ndarray:
    """The unique (up to scale) ``L`` with ``L A^a = B^a L`` for all ``a``.

    Used only to identify two bases of the *same* representation; it is fixed by
    Schur's lemma, not fitted to any block value.
    """
    da, db = mats_a[0].shape[0], mats_b[0].shape[0]
    rows = []
    for x, y in zip(mats_a, mats_b):
        rows.append(np.kron(np.eye(db), x.T) - np.kron(y, np.eye(da)))
    ns = _null_space(np.vstack(rows), tol)
    if ns.shape[1] != 1:
        raise ValueError(f"intertwiner space has dimension {ns.shape[1]}")
    return ns[:, 0].reshape(db, da)


def channel_basis(residue: np.ndarray, exponents):
    """Columns of the residue eigenbasis ordered by the given exponents."""
    w, v = np.linalg.eig(residue)
    out, used = [], set()
    for target in exponents:
        best = min((i for i in range(len(w)) if i not in used),
                   key=lambda i: abs(w[i] - target))
        used.add(best)
        out.append((complex(w[best]), v[:, best]))
    return out
