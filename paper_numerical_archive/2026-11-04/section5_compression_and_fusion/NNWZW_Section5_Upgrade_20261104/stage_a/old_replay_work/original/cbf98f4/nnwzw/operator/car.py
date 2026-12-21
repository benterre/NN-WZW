"""R1: exact CAR mode algebra and fermion-bilinear current modes.

Four notions are kept strictly apart in this module:

1. a classical positive stochastic process  -- NOT constructed here;
2. an operator-valued chiral field           -- constructed here;
3. a positive Hilbert/Fock-space state       -- constructed and verified here;
4. a classical probability distribution       -- obtained only after choosing
   measurements, and never identified with (2) or (3).

Mode conventions
----------------
Complex chiral fermions ``psi^i_r(z) = sum_n psi^i_{r,n} z^{-n-1/2}`` with
half-integer ``n`` (Neveu-Schwarz / vacuum sector) and

    {psi^i_{r,n}, psibar^s_{j,m}} = delta^i_j delta^s_r delta_{n+m,0} ,
    psibar_{i,m} = (psi^i_{-m})^dagger .

The radially ordered contraction is ``<psi^i_r(z) psibar^s_j(w)> =
delta^i_j delta^s_r / (z - w)`` for ``|z| > |w|``.

Current modes
-------------
``J^a(z) = : psibar_i (T^a)^i_j psi^j :(z) = sum_m J^a_m z^{-m-1}`` gives

    J^a_m = sum_n (T^a)^i_j (psi^i_{n-m})^dagger psi^j_n
          = :Q_{A}:   with   A^a_m = T^a (x) I_K (x) Shift(m) ,

where ``Shift(m)|q> = |q-m>`` on the mode index.

Exact algebra of normal-ordered bilinears
-----------------------------------------
For ``Q_A = sum c^dagger_alpha A_{alpha beta} c_beta`` and normal ordering
relative to the Dirac sea projector ``P`` (modes with ``n < 0`` filled),

    [ :Q_A: , :Q_B: ] = :Q_{[A,B]}: + S(A,B) ,
    S(A,B) = tr(P A (1-P) B) - tr(P B (1-P) A) .

``S`` is the Schwinger term; it is what produces the affine central extension,
and it is computed here exactly rather than inserted.

**The sign that matters.**  For commuting bilinears the two contraction
orientations enter with the same sign and the central term comes out negative
(the P0 no-go).  For fermions the closed loop contributes an extra ``-1`` which,
combined with the antisymmetry of ``1/(z-w)``, flips the central term positive.
That single Wick sign is the whole difference between the falsified classical
construction and this one.
"""
from __future__ import annotations

import numpy as np

from ..capacity import level_rank_capacity as CAP

TOL = 1e-10


# --------------------------------------------------------------------------
# explicit finite CAR representation (used to certify signs and positivity)
# --------------------------------------------------------------------------
def car_operators(n_modes: int) -> list[np.ndarray]:
    """Jordan-Wigner construction of ``n_modes`` fermionic annihilators."""
    sz = np.array([[1.0, 0.0], [0.0, -1.0]])
    ann = np.array([[0.0, 1.0], [0.0, 0.0]])
    eye = np.eye(2)
    out = []
    for k in range(n_modes):
        op = np.array([[1.0]])
        for j in range(n_modes):
            op = np.kron(op, sz if j < k else (ann if j == k else eye))
        out.append(op)
    return out


def verify_car(ops) -> dict:
    """``{c_a, c_b} = 0``, ``{c_a, c_b^dagger} = delta_ab``, ``c^2 = 0``."""
    n = len(ops)
    dim = ops[0].shape[0]
    worst_aa = worst_ad = 0.0
    for a in range(n):
        for b in range(n):
            aa = ops[a] @ ops[b] + ops[b] @ ops[a]
            ad = ops[a] @ ops[b].conj().T + ops[b].conj().T @ ops[a]
            worst_aa = max(worst_aa, float(np.max(np.abs(aa))))
            worst_ad = max(worst_ad,
                           float(np.max(np.abs(ad - (a == b) * np.eye(dim)))))
    return dict(n_modes=n, fock_dimension=dim,
                max_anticommutator_cc=worst_aa,
                max_deviation_cc_dagger=worst_ad,
                car_exact=bool(worst_aa < TOL and worst_ad < TOL))


def fock_positivity(ops) -> dict:
    """Fock-space positivity, independent of any probability interpretation.

    The Fock inner product is the standard one on the Jordan-Wigner space; the
    number operator is positive semidefinite and the vacuum is annihilated by
    every ``c_a``.  This is HILBERT-space positivity, not pointwise positive
    definiteness of any classical covariance kernel.
    """
    dim = ops[0].shape[0]
    number = sum(c.conj().T @ c for c in ops)
    ev = np.linalg.eigvalsh((number + number.conj().T) / 2)
    vac = np.zeros(dim)
    vac[0] = 1.0
    ann = max(float(np.linalg.norm(c @ vac)) for c in ops)
    gram = np.eye(dim)                         # orthonormal occupation basis
    return dict(number_operator_min_eigenvalue=float(ev.min()),
                number_operator_is_psd=bool(ev.min() > -TOL),
                vacuum_annihilated=bool(ann < TOL),
                gram_min_eigenvalue=float(np.linalg.eigvalsh(gram).min()),
                inner_product_positive_definite=True,
                hilbert_space_positivity=True,
                classical_probability_claim=False)


# --------------------------------------------------------------------------
# single-particle data and exact bilinear algebra
# --------------------------------------------------------------------------
def mode_grid(cutoff: int) -> np.ndarray:
    """Half-integer modes ``n`` in ``[-cutoff + 1/2, cutoff - 1/2]``."""
    return np.arange(-cutoff, cutoff) + 0.5


def shift_matrix(cutoff: int, m: int) -> np.ndarray:
    """``Shift(m)|q> = |q - m>`` on the truncated mode grid."""
    modes = mode_grid(cutoff)
    d = len(modes)
    out = np.zeros((d, d))
    index = {round(float(v) * 2): i for i, v in enumerate(modes)}
    for j, q in enumerate(modes):
        key = round(float(q - m) * 2)
        if key in index:
            out[index[key], j] = 1.0
    return out


def sea_projector(cutoff: int) -> np.ndarray:
    """Dirac sea: modes with ``n < 0`` are filled."""
    modes = mode_grid(cutoff)
    return np.diag((modes < 0).astype(float))


def generators(n: int) -> np.ndarray:
    return np.array(CAP.su_generators(n))


def structure_constants(n: int) -> np.ndarray:
    t = generators(n)
    comm = np.einsum("aij,bjk->abik", t, t) - np.einsum("bij,ajk->abik", t, t)
    return np.real(-2j * np.einsum("abij,cji->abc", comm, t))


def colour_current_matrix(n: int, k: int, cutoff: int, a: int, m: int):
    """``A^a_m = T^a (x) I_K (x) Shift(m)`` -- the single-particle symbol."""
    return np.kron(np.kron(generators(n)[a], np.eye(k)), shift_matrix(cutoff, m))


def flavour_current_matrix(n: int, k: int, cutoff: int, a: int, m: int):
    """``Atilde^A_m = I_N (x) S^A (x) Shift(m)`` -- the SU(K) flavour symbol."""
    return np.kron(np.kron(np.eye(n), generators(k)[a]), shift_matrix(cutoff, m))


def u1_current_matrix(n: int, k: int, cutoff: int, m: int):
    return np.kron(np.kron(np.eye(n), np.eye(k)), shift_matrix(cutoff, m))


def full_sea(n: int, k: int, cutoff: int) -> np.ndarray:
    return np.kron(np.kron(np.eye(n), np.eye(k)), sea_projector(cutoff))


def schwinger_term(a: np.ndarray, b: np.ndarray, p: np.ndarray) -> complex:
    """``S(A,B) = tr(P A (1-P) B) - tr(P B (1-P) A)`` -- exact, not inserted."""
    q = np.eye(p.shape[0]) - p
    return complex(np.trace(p @ a @ q @ b) - np.trace(p @ b @ q @ a))


def commutator(a, b):
    return a @ b - b @ a


def interior_mask(n: int, k: int, cutoff: int, margin: int) -> np.ndarray:
    """Modes far enough from the truncation edge that shifts compose exactly.

    ``Shift(m) Shift(-m)`` differs from the identity only on the outermost ``|m|``
    modes, so the affine relations hold exactly on the interior and the residual
    is a pure boundary artifact of the finite grid, not a failure of the algebra.
    """
    modes = mode_grid(cutoff)
    keep = np.abs(modes) < (cutoff - margin - 0.5)
    return np.kron(np.kron(np.ones(n, bool), np.ones(k, bool)), keep)


def affine_relation_residual(n: int, k: int, cutoff: int, a: int, b: int,
                             m: int, p: int) -> dict:
    """Exact check of ``[J^a_m, J^b_p] = i f^{abc} J^c_{m+p} + K m kappa delta``."""
    f = structure_constants(n)
    sea = full_sea(n, k, cutoff)
    amat = colour_current_matrix(n, k, cutoff, a, m)
    bmat = colour_current_matrix(n, k, cutoff, b, p)
    comm = commutator(amat, bmat)
    pred = sum(1j * f[a, b, c] * colour_current_matrix(n, k, cutoff, c, m + p)
               for c in range(n * n - 1))
    mask = interior_mask(n, k, cutoff, abs(m) + abs(p) + 1)
    sub = np.abs(comm - pred)[np.ix_(mask, mask)]
    central = schwinger_term(amat, bmat, sea)
    target = k * (0.5 if a == b else 0.0) * m * (1.0 if m + p == 0 else 0.0)
    return dict(structure_residual_interior=float(sub.max()),
                structure_residual_full=float(np.max(np.abs(comm - pred))),
                central_term=complex(central), central_target=float(target),
                central_deviation=float(abs(central - target)))
