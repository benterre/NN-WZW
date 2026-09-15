"""Phase 2d C1-C5: charged CAR vertices, branching intertwiners, projector->block map.

Conventions fixed once
----------------------
Spatial one-particle space ``H_L`` with Hardy evaluation vectors
``phi(z)_n = z^{-n-1}``, ``n = 0..L-1`` (the R3 convention, whose contraction
against ``w^n`` converges to ``1/(z-w)``).  Internal space ``E = C^6 = C^2 (x) C^3``
with the SU(2) factor first.  Fermions are created by ``c^dag(u)`` for
``u in H_L (x) E``; the empty state is the reference and radial ordering is
``|z_1| > |z_2| > ...``.  CAR is exact for any feature map.
"""
from __future__ import annotations

import itertools

import numpy as np

TOL = 1e-10


def evaluation_vector(z: complex, L: int) -> np.ndarray:
    return np.array([z ** (-(n + 1)) for n in range(L)], dtype=complex)


def hardy_projector(L: int, m: int) -> np.ndarray:
    p = np.zeros((L, L), dtype=complex)
    p[:m, :m] = np.eye(m)
    return p


# ---------------- C4: branching intertwiners ----------------
def lambda2_basis():
    """Ordered basis of ``Lambda^2 E`` with ``E = C^2 (x) C^3`` (dim 15)."""
    return [(a, b) for a, b in itertools.combinations(range(6), 2)]


def _idx(i, r):
    """SU(2) index i in 0..1, SU(3) index r in 0..2  ->  flat E index."""
    return 3 * i + r


def branching_projectors():
    """``Lambda^2(C^2 (x) C^3) = (Sym^2 C^2 (x) Lambda^2 C^3) + (Lambda^2 C^2 (x) Sym^2 C^3)``.

    Dimensions ``3*3 = 9`` and ``1*6 = 6``, summing to ``15``.  The first branch is
    the SU(2) triplet with the SU(3) ``3bar``; the second is the SU(2) singlet with
    the SU(3) ``6``.  Retained together so the second can serve as a control.
    """
    basis = lambda2_basis()
    pos = {p: k for k, p in enumerate(basis)}
    dim = len(basis)

    def wedge(u, v):
        out = np.zeros(dim, dtype=complex)
        for a in range(6):
            for b in range(6):
                if a == b or abs(u[a] * v[b]) < 1e-300:
                    continue
                coef = u[a] * v[b]
                if a < b:
                    out[pos[(a, b)]] += coef
                else:
                    out[pos[(b, a)]] -= coef
        return out

    e2 = [np.eye(2)[i] for i in range(2)]
    e3 = [np.eye(3)[r] for r in range(3)]

    def vec(i, r):
        out = np.zeros(6, dtype=complex)
        out[_idx(i, r)] = 1.0
        return out

    triplet, singlet = [], []
    # Sym^2 C^2 (x) Lambda^2 C^3   -> SU(2) triplet, SU(3) 3bar
    sym2 = [(0, 0), (0, 1), (1, 1)]
    anti3 = [(0, 1), (0, 2), (1, 2)]
    for (i, j) in sym2:
        for (r, s) in anti3:
            v = wedge(vec(i, r), vec(j, s)) + wedge(vec(j, r), vec(i, s))
            triplet.append(v)
    # Lambda^2 C^2 (x) Sym^2 C^3   -> SU(2) singlet, SU(3) 6
    sym3 = [(0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2)]
    for (r, s) in sym3:
        v = wedge(vec(0, r), vec(1, s)) + wedge(vec(0, s), vec(1, r))
        singlet.append(v)
    del e2, e3

    def orth(vs):
        m = np.array(vs).T
        q, _ = np.linalg.qr(m)
        return q[:, :np.linalg.matrix_rank(m, tol=1e-9)]

    qt, qs = orth(triplet), orth(singlet)
    return dict(basis=basis,
                triplet_basis=qt, singlet_basis=qs,
                dim_triplet=qt.shape[1], dim_singlet=qs.shape[1],
                P_triplet=qt @ qt.conj().T, P_singlet=qs @ qs.conj().T,
                orthogonal=bool(np.max(np.abs(qt.conj().T @ qs)) < 1e-10),
                completeness=float(np.max(np.abs(
                    qt @ qt.conj().T + qs @ qs.conj().T - np.eye(len(basis))))))


# ---------------- C2/C3/C5: charged amplitude ----------------
def charge6_background(L: int, spatial: np.ndarray) -> list:
    """Charge-6 SU(6)-singlet Fock bra: one spatial covector times all six flavors.

    The internal structure is forced: ``Lambda^6(C^6)`` is one dimensional, so the
    SU(6) singlet ``epsilon`` is unique up to scale.  The SPATIAL vector is the
    remaining choice, and that is exactly the normalisation input this construction
    needs.
    """
    out = []
    for a in range(6):
        v = np.zeros(L * 6, dtype=complex)
        flav = np.zeros(6, dtype=complex)
        flav[a] = 1.0
        v[:] = np.kron(spatial, flav)
        out.append(v)
    return out


def one_particle_vectors(z_list, flavours, proj: np.ndarray, L: int) -> list:
    """Combined (spatial (x) flavour) vectors for the inserted fermions."""
    out = []
    for z, f in zip(z_list, flavours):
        s = proj @ evaluation_vector(z, L)
        out.append(np.kron(s, np.asarray(f, dtype=complex)))
    return out


def slater_amplitude(bra_vectors, ket_vectors) -> complex:
    """Exact finite-L wedge/determinant matrix element ``det <w_a | u_b>``."""
    m = np.array([[np.vdot(w, u) for u in ket_vectors] for w in bra_vectors])
    return complex(np.linalg.det(m))


def lambda2_flavour_pair(vec15, basis):
    """Expand a Lambda^2 E tensor into its (flavour_a, flavour_b) wedge terms."""
    terms = []
    for coef, (a, b) in zip(vec15, basis):
        if abs(coef) > 1e-14:
            fa = np.zeros(6, dtype=complex); fa[a] = 1.0
            fb = np.zeros(6, dtype=complex); fb[b] = 1.0
            terms.append((complex(coef), fa, fb))
    return terms


def charged_amplitude(x: float, proj: np.ndarray, L: int,
                      beta3, beta4, a1, a2, basis,
                      background_spatial: np.ndarray) -> complex:
    """Charge-6 CAR matrix element for externals (1,1,2,2) at (0,x,1,inf)->(z1..z4).

    Two fermions sit at ``z_3`` and two at ``z_4``, each pair carrying a
    ``Lambda^2 E`` flavour tensor; the single fermions at ``z_1, z_2`` carry
    ``a1, a2 in E``.  Everything is built from ``proj``, fixed evaluation vectors,
    fixed charged vertices, the fixed branching tensors and the fixed charge-sector
    bra.  There is no fitted output coefficient anywhere.
    """
    z1, z2, z3, z4 = 4.0, 1.0 / max(x, 1e-12), 1.6, 2.7
    bra = charge6_background(L, background_spatial)
    total = 0.0 + 0.0j
    for c3, f3a, f3b in lambda2_flavour_pair(beta3, basis):
        for c4, f4a, f4b in lambda2_flavour_pair(beta4, basis):
            kets = one_particle_vectors(
                [z1, z2, z3, z3, z4, z4],
                [a1, a2, f3a, f3b, f4a, f4b], proj, L)
            total += c3 * c4 * slater_amplitude(bra, kets)
    return total


def block_matrix(x: float, proj: np.ndarray, L: int, br: dict,
                 background_spatial: np.ndarray) -> np.ndarray:
    """``F_P(x)`` with rows/columns labelled by the two frozen fusion channels."""
    basis = br["basis"]
    chans = [br["triplet_basis"][:, 0], br["singlet_basis"][:, 0]]
    a1 = np.zeros(6, dtype=complex); a1[_idx(0, 0)] = 1.0
    a2 = np.zeros(6, dtype=complex); a2[_idx(1, 1)] = 1.0
    out = np.zeros((2, 2), dtype=complex)
    for i, bi in enumerate(chans):
        for j, bj in enumerate(chans):
            out[i, j] = charged_amplitude(x, proj, L, bi, bj, a1, a2, basis,
                                          background_spatial)
    return out
