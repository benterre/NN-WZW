"""S0: the strengthened local-wedge no-go, via skew Howe duality.

Theorem (local-wedge background).  Let ``H_L`` be any finite spatial one-particle
space and ``E = C^6``.  Skew Cauchy/Howe duality gives

    Lambda^6(H_L (x) E) = (+)_{lambda |- 6} S^lambda H_L (x) S^{lambda^T} E .

``S^{lambda^T} C^6`` is ``SL(6)``-trivial exactly when ``lambda^T = (1^6)``, i.e.
``lambda = (6)``, so

    [ Lambda^6(H_L (x) C^6) ]^{SU(6)}  =  Sym^6 H_L (x) det(C^6) .

Hence *every* SU(6)-invariant charge-6 background is ``B (x) epsilon`` with
``B in (Sym^6 H_L)^*`` -- one symmetric spatial tensor times the unique internal
volume form.  This is strictly stronger than the Phase 2d Schur argument, which
only excluded invariant six-dimensional *subspaces*: it excludes every invariant
background, decomposable or not.

Corollary.  For the declared local ``(1,1,2,2)`` wedge vertices the six wedge
factors are ``v_b = phi_b (x) f_b`` with the channel entering only through the
flavour vectors ``f_b``.  Contracting with ``B (x) epsilon`` factorises,

    A_c(x) = s_B(x) . C_c ,   s_B(x) = B(phi_1, ..., phi_6),  C_c = epsilon(f_1,...,f_6),

so every channel ratio ``A_c/A_c'`` is independent of ``x``.  The certified KZ
channels require ``F_1/F_0 ~ x^{2/5}``, so the ansatz is excluded:
``FINITE_L_LOCAL_WEDGE_BACKGROUND_NO_GO``.

This is a theorem about the declared local-wedge ansatz only.  It says nothing
against affine free-fermion conformal blocks in general -- indeed
:mod:`nnwzw.affine.sewing` builds one that does reproduce ``x^{2/5}``.
"""
from __future__ import annotations

import itertools
from math import comb

import numpy as np

CHARGE = 6
FLAVOURS = 6


def weight_zero_basis(width: int):
    """Charge-6 wedge states with one fermion of each flavour: ``(m_0,...,m_5)``."""
    return list(itertools.product(range(width), repeat=FLAVOURS))


def _mode(a: int, m: int, width: int) -> int:
    """Single-particle index of spatial mode ``m``, flavour ``a`` (flavour fastest)."""
    return m * FLAVOURS + a


def _sorted_sign(indices):
    """Sign taking ``indices`` to increasing order; ``None`` if repeated."""
    idx = list(indices)
    if len(set(idx)) != len(idx):
        return None, None
    sign = 1
    for i in range(len(idx)):
        for j in range(i + 1, len(idx)):
            if idx[i] > idx[j]:
                sign = -sign
    return tuple(sorted(idx)), sign


def raising_images(width: int):
    """Matrices of every ``E^{AB}`` (A != B) out of the zero-weight sector."""
    basis = weight_zero_basis(width)
    index = {b: i for i, b in enumerate(basis)}
    ops = []
    for a, b in itertools.permutations(range(FLAVOURS), 2):
        target: dict = {}
        cols, rows, vals = [], [], []
        for j, occ in enumerate(basis):
            src = [_mode(f, occ[f], width) for f in range(FLAVOURS)]
            # replace the flavour-b fermion by flavour a at the same spatial mode
            new = list(src)
            new[b] = _mode(a, occ[b], width)
            key, sign = _sorted_sign(new)
            if key is None:
                continue
            if key not in target:
                target[key] = len(target)
            rows.append(target[key])
            cols.append(j)
            vals.append(float(sign))
        mat = np.zeros((len(target), len(basis)))
        for r, c, v in zip(rows, cols, vals):
            mat[r, c] += v
        ops.append(mat)
    return basis, index, ops


def invariant_dimension(width: int, tol: float = 1e-9) -> dict:
    """Dimension of the SU(6)-invariant charge-6 sector, computed directly."""
    basis, _index, ops = raising_images(width)
    ops = [o for o in ops if o.size]
    if not ops:
        return dict(width=width, weight_zero_dim=len(basis), rank=0,
                    invariant_dim=len(basis), predicted=comb(width + 5, 6),
                    matches=bool(len(basis) == comb(width + 5, 6)))
    stacked = np.vstack(ops)
    s = np.linalg.svd(stacked, compute_uv=False)
    scale = max(1.0, float(s.max())) if s.size else 1.0
    rank = int(np.sum(s > tol * scale))
    dim = len(basis) - rank
    return dict(width=width, weight_zero_dim=len(basis), rank=rank,
                invariant_dim=dim, predicted=comb(width + 5, 6),
                matches=bool(dim == comb(width + 5, 6)))


def symmetric_invariants(width: int) -> np.ndarray:
    """The explicit ``Sym^6 H_L (x) det`` invariants in the zero-weight basis."""
    basis = weight_zero_basis(width)
    index = {b: i for i, b in enumerate(basis)}
    cols = []
    for combo in itertools.combinations_with_replacement(range(width), CHARGE):
        v = np.zeros(len(basis))
        for perm in set(itertools.permutations(combo)):
            v[index[perm]] += 1.0
        cols.append(v)
    return np.array(cols).T


def verify_structure(width: int, tol: float = 1e-9) -> dict:
    """Check the explicit ``B (x) epsilon`` family *is* the whole invariant sector."""
    basis, _index, ops = raising_images(width)
    sym = symmetric_invariants(width)
    killed = max([float(np.abs(op @ sym).max()) for op in ops if op.size] + [0.0])
    s_sym = np.linalg.svd(sym, compute_uv=False)
    info = invariant_dimension(width, tol)
    info.update(explicit_family_dim=int(np.sum(s_sym > tol * max(1.0, s_sym.max()))),
                explicit_family_is_invariant=float(killed),
                family_spans_invariants=bool(
                    int(np.sum(s_sym > tol * max(1.0, s_sym.max()))) == info["invariant_dim"]))
    return info


def factorisation_rank(width: int, seed: int = 0, n_spatial: int = 6,
                       n_flavour: int = 6) -> dict:
    """Corollary check: ``A[spatial, flavour]`` must have rank one.

    Rank one is exactly the statement ``A_c(x) = s_B(x) C_c``: the channel enters
    only through a constant factor, so every channel ratio is ``x``-independent.
    A rank above one would be needed for a channel ratio that moves with ``x``.
    """
    rng = np.random.default_rng(seed)
    basis = weight_zero_basis(width)
    index = {b: i for i, b in enumerate(basis)}
    bvec = symmetric_invariants(width) @ rng.normal(size=comb(width + 5, 6))
    spatials = [rng.normal(size=(CHARGE, width)) for _ in range(n_spatial)]
    flavours = [rng.normal(size=(CHARGE, FLAVOURS)) for _ in range(n_flavour)]
    amat = np.zeros((n_spatial, n_flavour))
    for i, phi in enumerate(spatials):
        for j, f in enumerate(flavours):
            tot = 0.0
            for occ in basis:
                coeff = bvec[index[occ]]
                if coeff == 0.0:
                    continue
                m = np.array([[phi[b][occ[A]] * f[b][A] for b in range(CHARGE)]
                              for A in range(FLAVOURS)])
                tot += coeff * float(np.linalg.det(m))
            amat[i, j] = tot
    sv = np.linalg.svd(amat, compute_uv=False)
    return dict(width=width, singular_values=[float(v) for v in sv],
                rank_one_ratio=float(sv[1] / sv[0]) if sv[0] else 0.0,
                is_rank_one=bool(sv[1] < 1e-9 * sv[0]))
