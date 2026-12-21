"""P0A: the classical commuting-field sign obstruction.

Frozen convention (A0)
----------------------
Hermitian generators ``tr(T^a T^b) = delta^{ab}/2``, ``[T^a,T^b] = i f^{abc} T^c``.
The certified target OPE, with the signs extracted from the certification code
rather than from documentation, is

    J^a(z) J^b(w) ~ sigma_k K delta^{ab}/2 / (z-w)^2
                  + sigma_f i f^{abc} J^c(w) / (z-w) ,

with ``sigma_k = +1`` and ``sigma_f = +1``.

The theorem (A2)
----------------
Let ``chi_i(z)``, ``psi^j(z)`` be **commuting** complex random fields (no
positivity assumed, no Gaussianity assumed) and let the current be the bilinear
``J_M(z) = : chi_i(z) M^i_j psi^j(z) :``.  Write the single cross-covariance

    H(z,w) = E[ psi^i(z) chi_j(w) ] / delta^i_j .

Because the variables commute, ``E[chi_j(w) psi^i(z)] = E[psi^i(z) chi_j(w)]``,
so the *same* function ``H`` governs both orientations: the contraction of
``psi(w)`` with ``chi(z)`` is ``H(w,z)``, not an independent function.

Then the two-current OPE is

    single pole:  H(z,w) J_{MN}(w) + H(w,z) J_{NM}(w)
    double pole:  tr(MN) H(z,w) H(w,z)     (times the channel count K)

Affine closure demands the single pole be the *commutator*, which forces
``H(w,z) = -H(z,w)``: H must be antisymmetric.  Writing ``H(z,w) = c/(z-w)``
gives

    sigma_f = c ,      sigma_k = -c^2 ,      hence   **sigma_k = -sigma_f^2** .

The quantity ``sigma_k / sigma_f^2 = -1`` is invariant under every rescaling
``J -> lambda J`` (which sends ``sigma_k -> lambda^2 sigma_k``,
``sigma_f -> lambda sigma_f``), so no choice of normalisation can repair it.
The certified convention requires ``sigma_k / sigma_f^2 = +1``.

Hypotheses actually used
------------------------
1. commuting (not anticommuting) random variables -- **this is what does the work**;
2. the current is bilinear of the form ``chi M psi``;
3. a single chiral cross-contraction ``E[psi chi]`` with a first-order pole;
4. affine closure: the simple pole is the commutator current.

Positivity is **not** used, Gaussianity is **not** used, and no locality or probe
assumption beyond the pole order is used.  The obstruction is therefore a
commutativity obstruction, not a positivity obstruction.

Why psi-psi and chi-chi contractions do not rescue it
-----------------------------------------------------
``E[psi^j(z) psi^l(w)]`` carries two fundamental colour indices; for ``N >= 3``
there is no invariant tensor there, so it vanishes by colour invariance.  For
``N = 2`` the epsilon tensor exists, but a single ``psi-psi`` contraction leaves
a ``chi(z) chi(w)`` bilinear, which is not a current, so the algebra fails to
close on currents.  Requiring affine closure removes these terms in every case.
"""
from __future__ import annotations

import numpy as np

from ..capacity import level_rank_capacity as CAP

#: signs extracted from the certification code (see CERTIFIED_OPE_CONVENTION.json)
CERTIFIED_SIGMA_K = +1
CERTIFIED_SIGMA_F = +1


def generators(n: int) -> np.ndarray:
    return np.array(CAP.su_generators(n))


def structure_constants(n: int) -> np.ndarray:
    t = generators(n)
    comm = np.einsum("aij,bjk->abik", t, t) - np.einsum("bij,ajk->abik", t, t)
    return np.real(-2j * np.einsum("abij,cji->abc", comm, t))


def ope_from_cross_covariance(c: complex) -> dict:
    """Signs implied by a commuting bilinear realization with ``H = c/(z-w)``."""
    return dict(c=complex(c), sigma_f=complex(c), sigma_k=complex(-c * c),
                invariant_sigma_k_over_sigma_f_sq=complex(-1.0),
                affine_closure_requires_antisymmetric_H=True)


def classical_invariant(sigma_k: complex, sigma_f: complex) -> complex:
    """``sigma_k / sigma_f^2`` -- invariant under every rescaling ``J -> lambda J``."""
    return complex(sigma_k / (sigma_f ** 2))


def two_current_double_pole(h_zw: complex, h_wz: complex, m: np.ndarray,
                            n_mat: np.ndarray, k: int) -> complex:
    """``K tr(MN) H(z,w) H(w,z)`` -- the Wick double contraction."""
    return complex(k * np.trace(m @ n_mat) * h_zw * h_wz)


def certification_double_pole(h_zw: complex, m: np.ndarray, n_mat: np.ndarray,
                              k: int) -> complex:
    """What the certification code actually forms: ``K tr(MN) H(z,w)^2``.

    This differs from the Wick contraction by using the SAME orientation twice.
    """
    return complex(k * np.trace(m @ n_mat) * h_zw * h_zw)


# --------------------------------------------------------------------------
# A3 -- convention repair table
# --------------------------------------------------------------------------
#: Each entry records how a candidate "trivial repair" acts on the two OPE signs.
#: ``lam`` is the rescaling J -> lam J (sigma_k -> lam^2 sigma_k, sigma_f -> lam sigma_f);
#: ``c_flip`` flips the sign of the cross-covariance H (sigma_f -> -sigma_f,
#: sigma_k unchanged); ``f_flip`` flips the structure constants.
REPAIRS = (
    dict(name="J -> -J", lam=-1.0, c_flip=False, f_flip=False,
         hermiticity="preserved", note="pure rescaling"),
    dict(name="J -> iJ", lam=1j, c_flip=False, f_flip=False,
         hermiticity="BROKEN (current becomes anti-Hermitian)",
         note="flips the double pole but squares into sigma_f too"),
    dict(name="T^a -> -T^a", lam=-1.0, c_flip=False, f_flip=True,
         hermiticity="preserved", note="f -> -f and J -> -J together"),
    dict(name="anti-Hermitian generators T -> iT", lam=1.0, c_flip=False,
         f_flip=True, hermiticity="changes generator class",
         note="different convention, not a map to the frozen one"),
    dict(name="transpose generators T -> T^T", lam=1.0, c_flip=False, f_flip=True,
         hermiticity="preserved", note="f -> -f, tr(TT) unchanged"),
    dict(name="conjugate generators T -> conj(T)", lam=1.0, c_flip=False,
         f_flip=True, hermiticity="preserved", note="f -> -f"),
    dict(name="exchange chi <-> psi", lam=1.0, c_flip=True, f_flip=False,
         hermiticity="preserved", note="H(z,w) -> H(w,z) = -H(z,w)"),
    dict(name="reverse Cauchy kernel A -> -A", lam=1.0, c_flip=True, f_flip=False,
         hermiticity="preserved", note="c -> -c"),
    dict(name="reverse radial/OPE ordering z <-> w", lam=1.0, c_flip=True,
         f_flip=False, hermiticity="preserved", note="swaps the two orientations"),
)


def apply_repair(repair: dict, sigma_k: complex, sigma_f: complex) -> dict:
    """Act with a candidate repair on the realised OPE signs."""
    lam = repair["lam"]
    sk = (lam ** 2) * sigma_k
    sf = lam * sigma_f
    if repair["c_flip"]:
        sf = -sf
    if repair["f_flip"]:
        sf = -sf
    return dict(sigma_k=complex(sk), sigma_f=complex(sf),
                invariant=complex(sk / (sf ** 2)))


def fundamental_squared_invariants(n: int) -> int:
    """Number of SU(N)-invariant tensors ``T^{ij}`` in fundamental (x) fundamental.

    Zero for N >= 3, one (the epsilon tensor) for N = 2.  This is why a
    ``psi-psi`` contraction is forbidden by colour invariance for N >= 3.
    """
    t = generators(n)
    rows = []
    for a in range(len(t)):
        # infinitesimal invariance: T^a_{ik} X^{kj} + X^{ik} (T^a)^T_{kj} = 0
        rows.append(np.kron(t[a], np.eye(n)) + np.kron(np.eye(n), t[a]))
    mat = np.vstack(rows)
    _u, s, _vh = np.linalg.svd(mat)
    scale = max(1.0, float(s.max()))
    return int(n * n - int(np.sum(s > 1e-9 * scale)))
