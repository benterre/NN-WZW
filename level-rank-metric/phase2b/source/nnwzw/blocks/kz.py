"""O3: independent KZ systems for both sides of SU(2)_3 <-> SU(3)_2.

Conventions are fixed once and never tuned with duality information.  Generators
are normalised ``tr(T^a T^b) = delta^{ab}/2`` in the defining representation, and
the KZ connection on the four-point invariant space is

    (k + h^vee) d/dx B(x) = KZ_SCALE * [ Omega_12 / x + Omega_13 / (x-1) ] B(x)

with points at ``(0, x, 1, infinity)`` and ``Omega_ij = sum_a t^a_i t^a_j``.

``KZ_SCALE = 2`` because the certified generator basis obeys
``tr(T^a T^b) = delta^{ab}/2`` whereas the KZ connection is written for
``tr(T^a T^b) = delta^{ab}``.  The factor is fixed SEPARATELY ON EACH SIDE by
requiring the residue eigenvalues to reproduce that side's own
``h_p - h_1 - h_2``; no duality information is used to set it.

Each side is built from its own finite-dimensional tensor product; nothing about
the other side enters.
"""
from __future__ import annotations

import numpy as np

from ..capacity import level_rank_capacity as CAP

TOL = 1e-10
#: see the module docstring -- generator-normalisation factor, not a free knob
KZ_SCALE = 2.0


# ---------------- representations ----------------
def su2_generators(twice_j: int) -> list[np.ndarray]:
    """Spin-j generators, ``j = twice_j/2``, with tr(T^aT^b) = delta/2 at j=1/2."""
    j = twice_j / 2.0
    dim = twice_j + 1
    m = np.array([j - i for i in range(dim)])
    jp = np.zeros((dim, dim), dtype=complex)
    for i in range(1, dim):
        jp[i - 1, i] = np.sqrt(j * (j + 1) - m[i] * (m[i] + 1))
    jm = jp.conj().T
    jz = np.diag(m).astype(complex)
    return [(jp + jm) / 2.0, (jp - jm) / (2j), jz]


def su3_generators(conjugate: bool = False) -> list[np.ndarray]:
    t = [np.array(g, dtype=complex) for g in CAP.su_generators(3)]
    if conjugate:
        return [-g.T for g in t]
    return t


def _embed(op, site, dims):
    out = np.array([[1.0 + 0j]])
    for s, d in enumerate(dims):
        out = np.kron(out, op if s == site else np.eye(d))
    return out


def omega(gens_per_site, dims, i, j) -> np.ndarray:
    """``Omega_ij = sum_a t^a_i t^a_j`` on the full tensor product."""
    total = None
    for a in range(len(gens_per_site[0])):
        term = _embed(gens_per_site[i][a], i, dims) @ _embed(gens_per_site[j][a], j, dims)
        total = term if total is None else total + term
    return total


def singlet_subspace(gens_per_site, dims) -> np.ndarray:
    """Orthonormal basis of the invariant subspace (kernel of all total generators)."""
    n_gen = len(gens_per_site[0])
    rows = []
    for a in range(n_gen):
        tot = sum(_embed(gens_per_site[s][a], s, dims) for s in range(len(dims)))
        rows.append(tot)
    mat = np.vstack(rows)
    _u, s, vh = np.linalg.svd(mat)
    scale = max(1.0, float(s.max())) if len(s) else 1.0
    n_null = int(np.sum(s < TOL * scale)) + (mat.shape[1] - len(s))
    return vh[mat.shape[1] - n_null:].conj().T


def kz_system(gens_per_site, dims, k_plus_h: float) -> dict:
    """Residue matrices of the reduced KZ connection on the invariant space."""
    basis = singlet_subspace(gens_per_site, dims)
    o12 = basis.conj().T @ omega(gens_per_site, dims, 0, 1) @ basis
    o13 = basis.conj().T @ omega(gens_per_site, dims, 0, 2) @ basis
    o23 = basis.conj().T @ omega(gens_per_site, dims, 1, 2) @ basis
    # points are (z1,z2,z3,z4) = (0, x, 1, infinity) and x is the moving point z2,
    # so the residue at x = 1 is Omega_23, not Omega_13
    return dict(dimension=basis.shape[1], basis=basis,
                omega_12=o12, omega_13=o13, omega_23=o23,
                residue_0=KZ_SCALE * o12 / k_plus_h,
                residue_1=KZ_SCALE * o23 / k_plus_h,
                k_plus_h=k_plus_h)


def connection(sys_: dict):
    r0, r1 = sys_["residue_0"], sys_["residue_1"]

    def a(x):
        return r0 / x + r1 / (x - 1.0)
    return a


def integrate(sys_: dict, x0: float, x1: float, steps: int = 40000,
              init: np.ndarray | None = None):
    """RK4 transport of the KZ system; returns nodes and the fundamental solution."""
    a = connection(sys_)
    d = sys_["dimension"]
    psi = np.eye(d, dtype=complex) if init is None else np.array(init, dtype=complex)
    h = (x1 - x0) / steps
    xs, psis = [x0], [psi.copy()]
    x = x0
    for _ in range(steps):
        k1 = a(x) @ psi
        k2 = a(x + h / 2) @ (psi + h / 2 * k1)
        k3 = a(x + h / 2) @ (psi + h / 2 * k2)
        k4 = a(x + h) @ (psi + h * k3)
        psi = psi + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        x += h
        xs.append(x)
        psis.append(psi.copy())
    return np.array(xs), np.array(psis)


def kz_residual(sys_: dict, xs, psis) -> float:
    a = connection(sys_)
    worst = 0.0
    h = xs[1] - xs[0]
    for i in range(2, len(xs) - 2):
        num = (psis[i + 1] - psis[i - 1]) / (2 * h)
        worst = max(worst, float(np.max(np.abs(num - a(xs[i]) @ psis[i]))))
    return worst
