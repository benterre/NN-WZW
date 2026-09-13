"""AG6: connected higher moments of the current prior.

Implemented architecture (certified, not reconstructed)
------------------------------------------------------
``run_sun_neural_affine_current_certification`` defines the current as a chiral
bilinear readout

    J_M(z) = sum_{r=1}^K : chi_{r,i}(z) M^i_j psi^j_r(z) : ,
    <psi^j_r(z) chi_{s,i}(w)> = delta_{rs} delta^j_i / (z - w) ,

certified against the affine OPE
``J_A(z) J_B(w) ~ K tr(AB)/(z-w)^2 + J_{[A,B]}(w)/(z-w)``.

The propagator is **antisymmetric** in its probe arguments.  That single fact
fixes the whole third-order structure, and it is why the answer is ``f`` and not
``d``: the two cyclic contraction orders acquire opposite probe signs, so the
colour traces enter as a COMMUTATOR.

Connected moments of bilinears
------------------------------
For a circular complex Gaussian ``eta`` with ``E[eta eta^dagger] = I`` and
bilinears ``Q_i = eta^dagger M_i eta``, the connected n-point cumulant is the sum
over the ``(n-1)!`` cyclic orderings

    cum_n(Q_1,...,Q_n) = sum_{cyclic sigma} tr(M_{sigma_1} ... M_{sigma_n}) .

With ``M_i = I_K (x) A_i (x) (E_{m_i} A)`` -- ``A_i`` the colour matrix, ``E_m``
the probe projector and ``A`` the propagator matrix -- the channel index
contributes an overall factor ``K``, so every connected cumulant is *linear* in
``K``.  Cumulants are additive over the ``K`` independent channels, hence for
``J_hat = J / sqrt(K)``

    cum_n(J_hat) = K^{1 - n/2} cum_n(X)      (n=2: K^0, n=3: K^{-1/2}, n=4: K^{-1})

which is the predeclared channel-scaling hypothesis, proven directly from the
implemented construction rather than assumed.

Third-order result
------------------
    T3[a,b,c; z1,z2,z3] = (i K / 2) f^{abc} A_12 A_23 A_31

pure imaginary times a real structure constant in the Hermitian-generator
convention ``tr(T^a T^b) = delta^{ab}/2``.  Only ``f^{abc}`` appears; the
symmetric ``d^{abc}`` is absent because the probe factor is antisymmetric.
"""
from __future__ import annotations

import itertools

import numpy as np

from ..capacity import level_rank_capacity as CAP

TOL = 1e-10


# --------------------------------------------------------------------------
# Lie-algebra invariants in the certified generator convention
# --------------------------------------------------------------------------
def generators(n: int) -> np.ndarray:
    """Certified su(N) basis with ``tr(T^a T^b) = delta^{ab}/2``."""
    return np.array(CAP.su_generators(n))


def structure_constants(n: int) -> dict:
    """``f^{abc}`` and ``d^{abc}`` from the implemented generators.

    ``[T^a,T^b] = i f^{abc} T^c``  ->  ``f^{abc} = -2i tr([T^a,T^b] T^c)``
    ``{T^a,T^b} = delta^{ab} I/N + d^{abc} T^c``  ->  ``d^{abc} = 2 tr({T^a,T^b} T^c)``
    """
    t = generators(n)
    comm = np.einsum("aij,bjk->abik", t, t) - np.einsum("bij,ajk->abik", t, t)
    anti = np.einsum("aij,bjk->abik", t, t) + np.einsum("bij,ajk->abik", t, t)
    f = -2j * np.einsum("abij,cji->abc", comm, t)
    d = 2.0 * np.einsum("abij,cji->abc", anti, t)
    return dict(
        f=np.real_if_close(f, tol=1e6).real, d=np.real_if_close(d, tol=1e6).real,
        f_max_imag=float(np.max(np.abs(f.imag))),
        d_max_imag=float(np.max(np.abs(d.imag))),
        f_sq=float(np.sum(np.real(f) ** 2)), d_sq=float(np.sum(np.real(d) ** 2)),
        f_sq_analytic=float(n * (n * n - 1)),
        d_sq_analytic=float((n * n - 1) * (n * n - 4) / n),
        kappa_is_half_identity=bool(np.allclose(
            np.einsum("aij,bji->ab", t, t), np.eye(n * n - 1) / 2, atol=1e-12)))


# --------------------------------------------------------------------------
# AG6A -- exact connected three-current tensor
# --------------------------------------------------------------------------
def propagator_matrix(points: np.ndarray) -> np.ndarray:
    """``A_mn = 1/(z_m - z_n)`` with ``A_mm = 0`` (normal ordering removes the
    self-contraction), hence exactly antisymmetric."""
    m = len(points)
    a = np.zeros((m, m), dtype=complex)
    for i in range(m):
        for j in range(m):
            if i != j:
                a[i, j] = 1.0 / (points[i] - points[j])
    return a


def probe_three_point(a: np.ndarray, m: int, n: int, p: int) -> complex:
    return a[m, n] * a[n, p] * a[p, m]


def third_tensor_exact(n_colour: int, k: int, points: np.ndarray,
                       idx=(0, 1, 2)) -> dict:
    """``T3[a,b,c] = (i K/2) f^{abc} A_12 A_23 A_31`` at one probe triple."""
    sc = structure_constants(n_colour)
    a = propagator_matrix(points)
    probe = probe_three_point(a, *idx)
    t3 = 0.5j * k * sc["f"] * probe
    return dict(T3=t3, probe_factor=complex(probe), f=sc["f"], d=sc["d"],
                lie_structure="f^{abc} only (antisymmetric); d^{abc} absent",
                is_pure_imaginary_times_real_tensor=bool(
                    np.max(np.abs((t3 / (1j * probe)).imag)) < 1e-9),
                K_dependence="linear in K")


def third_tensor_montecarlo(n_colour: int, k: int, points: np.ndarray,
                            idx=(0, 1, 2), samples: int = 200000,
                            seed: int = 0, batch: int = 20000) -> np.ndarray:
    """Connected third moment by direct simulation of the chiral bilinear.

    Realisation with the exact required contraction structure: ``chi = conj(eta)``
    and ``psi = A eta`` for circular complex ``eta`` with unit covariance gives
    ``E[psi(z_m) chi(z_n)] = A_mn`` and kills every other second moment.
    """
    t = generators(n_colour)
    a = propagator_matrix(points)
    dim, m = len(t), len(points)
    rng = np.random.default_rng(seed)
    acc = np.zeros((dim, dim, dim), dtype=complex)
    done = 0
    while done < samples:
        b = min(batch, samples - done)
        eta = (rng.normal(size=(b, k, n_colour, m))
               + 1j * rng.normal(size=(b, k, n_colour, m))) / np.sqrt(2)
        psi = np.einsum("mp,bcjp->bcjm", a, eta)
        # J^A_m = sum_{r,i,j} conj(eta_{r,i,m}) T^A_ij psi_{r,j,m}
        j = np.einsum("bcim,Aij,bcjm->bAm", eta.conj(), t, psi)
        j1, j2, j3 = j[:, :, idx[0]], j[:, :, idx[1]], j[:, :, idx[2]]
        # all first moments vanish identically here, so the third moment IS the
        # third cumulant; the mean is nevertheless subtracted explicitly
        j1 = j1 - j1.mean(0)
        j2 = j2 - j2.mean(0)
        j3 = j3 - j3.mean(0)
        acc += np.einsum("bA,bB,bC->ABC", j1, j2, j3)
        done += b
    return acc / samples


def same_direction_projection(t3: np.ndarray, u: np.ndarray) -> complex:
    return complex(np.einsum("ABC,A,B,C->", t3, u, u, u))


def mixed_projection(t3: np.ndarray, u, v, w) -> complex:
    return complex(np.einsum("ABC,A,B,C->", t3, u, v, w))


def random_adjoint_directions(dim: int, seed: int, count: int = 3) -> np.ndarray:
    """Independent unit directions, drawn independently of any current sample."""
    rng = np.random.default_rng(seed)
    u = rng.normal(size=(count, dim))
    return u / np.linalg.norm(u, axis=1, keepdims=True)


# --------------------------------------------------------------------------
# AG6A -- exact whitening and the intensive invariant
# --------------------------------------------------------------------------
def third_order_invariant(n_colour: int, k: int) -> dict:
    """``I3_tilde = ||T3_white||_F^2 / dim(g)`` with the common probe factor divided out.

    The covariance factorises exactly as ``C = (K/2) I_{N^2-1} (x) H``, so the
    whitening factorises too.  The ADJOINT block ``(K/2) I`` is strictly positive
    with no regulator and no pseudo-inverse, so whitening needs no eigenvalue
    cutoff and no theory-dependent choice.  The probe block is common to every
    theory in the atlas (it depends only on the frozen probe configuration), and
    is divided out as ``C_probe``.

    After ``J -> J/sqrt(K)``:
        T3_hat = K^{-1/2} (i/2) f^{abc} (x) P
        C_hat  = (1/2) I (x) H          ->  C_hat^{-1/2} = sqrt(2) I (x) H^{-1/2}
        T3_white = K^{-1/2} i sqrt(2) f^{abc} (x) P_white
        ||T3_white||_F^2 = 2 K^{-1} sum (f^{abc})^2 ||P_white||_F^2
        I3_tilde = 2 sum(f^{abc})^2 / ((N^2-1) K) = 2N/K
    """
    sc = structure_constants(n_colour)
    dim = n_colour * n_colour - 1
    c_n = 2.0 * sc["f_sq"] / dim
    return dict(
        N=n_colour, K=k, dim_adjoint=dim,
        f_sq=sc["f_sq"], f_sq_analytic=sc["f_sq_analytic"],
        c_N=c_n, c_N_analytic=2.0 * n_colour,
        c_N_equals_2N=bool(abs(c_n - 2.0 * n_colour) < 1e-9),
        I3_tilde=c_n / k, I3_tilde_analytic=2.0 * n_colour / k,
        whitening="exact; adjoint block (K/2)I strictly positive",
        eigenvalue_cutoff_required=False,
        retained_rank=dim,
        probe_factor_separated=True)


# --------------------------------------------------------------------------
# AG6B -- connected fourth cumulant
# --------------------------------------------------------------------------
def colour_trace_four(n_colour: int) -> np.ndarray:
    """``tr(T^a T^b T^c T^d)`` computed pairwise so su(6) stays tractable."""
    t = generators(n_colour)
    pair = np.einsum("aij,bjk->abik", t, t)
    return np.einsum("abij,cdji->abcd", pair, pair)


def fourth_cumulant_exact(n_colour: int, k: int, points: np.ndarray,
                          idx=(0, 1, 2, 3)) -> dict:
    """``Q4 = K sum over the 3! cyclic orders of tr(T..T..T..T..) * probe``.

    Built from the exact cyclic formula, so the covariance pairings are never
    present to begin with rather than being subtracted numerically.
    """
    a = propagator_matrix(points)
    tr = colour_trace_four(n_colour)
    dim = n_colour * n_colour - 1
    tot = np.zeros((dim,) * 4, dtype=complex)
    probe_terms, colour_terms = {}, {}
    for perm in itertools.permutations(range(1, 4)):
        order = (0,) + perm
        probe = 1.0 + 0.0j
        for s in range(4):
            probe *= a[idx[order[s]], idx[order[(s + 1) % 4]]]
        # slot s of `tr` must carry the free index of current order[s]
        block = np.transpose(tr, np.argsort(order))
        tot += k * probe * block
        key = "".join(map(str, order))
        probe_terms[key] = complex(probe)
        colour_terms[key] = block
    return dict(Q4=tot, probe_terms=probe_terms, colour_terms=colour_terms,
                K_dependence="linear in K")


def invariant_basis(n_colour: int) -> dict:
    """The SU(N)-invariant rank-4 tensors that can appear in Q4's colour part."""
    sc = structure_constants(n_colour)
    f, d = sc["f"], sc["d"]
    dim = n_colour * n_colour - 1
    i = np.eye(dim)
    basis = {
        "delta_ab_delta_cd": np.einsum("ab,cd->abcd", i, i),
        "delta_ac_delta_bd": np.einsum("ac,bd->abcd", i, i),
        "delta_ad_delta_bc": np.einsum("ad,bc->abcd", i, i),
        "d_abe_d_cde": np.einsum("abe,cde->abcd", d, d),
        "d_ace_d_bde": np.einsum("ace,bde->abcd", d, d),
        "d_ade_d_bce": np.einsum("ade,bce->abcd", d, d),
        "f_abe_f_cde": np.einsum("abe,cde->abcd", f, f),
        "f_ace_f_bde": np.einsum("ace,bde->abcd", f, f),
        "f_ade_f_bce": np.einsum("ade,bce->abcd", f, f),
    }
    return {k: v for k, v in basis.items() if np.max(np.abs(v)) > 1e-12}


def decompose_invariants(tensor: np.ndarray, n_colour: int) -> dict:
    """Least-squares decomposition onto the invariant basis.

    The basis is linearly DEPENDENT (Jacobi relates the three ``ff`` terms, and
    for su(2) every ``d`` term vanishes identically), so coefficients are not
    unique; the fit residual and the detected degeneracies are reported instead
    of pretending to a unique answer.
    """
    basis = invariant_basis(n_colour)
    names = list(basis)
    a = np.stack([basis[k].ravel() for k in names], axis=1)
    y = tensor.ravel()
    coef, *_ = np.linalg.lstsq(a, y, rcond=None)
    resid = float(np.linalg.norm(a @ coef - y) / max(np.linalg.norm(y), 1e-300))
    rank = int(np.linalg.matrix_rank(a, tol=1e-9 * max(1.0, float(np.abs(a).max()))))
    return dict(
        basis_names=names, n_basis=len(names), basis_rank=rank,
        basis_is_degenerate=bool(rank < len(names)),
        coefficients={k: complex(c) for k, c in zip(names, coef)},
        relative_residual=resid,
        spanned=bool(resid < 1e-8),
        d_tensor_vanishes=bool(n_colour == 2))


def fourth_cumulant_montecarlo(n_colour: int, k: int, points: np.ndarray,
                               idx=(0, 1, 2, 3), samples: int = 400000,
                               seed: int = 0, batch: int = 20000) -> np.ndarray:
    """Connected 4th cumulant by MC, with all covariance pairings subtracted."""
    t = generators(n_colour)
    a = propagator_matrix(points)
    dim, m = len(t), len(points)
    rng = np.random.default_rng(seed)
    m4 = np.zeros((dim,) * 4, dtype=complex)
    c12 = np.zeros((dim, dim), dtype=complex)
    c13 = np.zeros((dim, dim), dtype=complex)
    c14 = np.zeros((dim, dim), dtype=complex)
    c23 = np.zeros((dim, dim), dtype=complex)
    c24 = np.zeros((dim, dim), dtype=complex)
    c34 = np.zeros((dim, dim), dtype=complex)
    done = 0
    while done < samples:
        b = min(batch, samples - done)
        eta = (rng.normal(size=(b, k, n_colour, m))
               + 1j * rng.normal(size=(b, k, n_colour, m))) / np.sqrt(2)
        psi = np.einsum("mp,bcjp->bcjm", a, eta)
        j = np.einsum("bcim,Aij,bcjm->bAm", eta.conj(), t, psi)
        x = [j[:, :, idx[s]] for s in range(4)]
        x = [xi - xi.mean(0) for xi in x]
        m4 += np.einsum("bA,bB,bC,bD->ABCD", *x)
        c12 += np.einsum("bA,bB->AB", x[0], x[1])
        c13 += np.einsum("bA,bB->AB", x[0], x[2])
        c14 += np.einsum("bA,bB->AB", x[0], x[3])
        c23 += np.einsum("bA,bB->AB", x[1], x[2])
        c24 += np.einsum("bA,bB->AB", x[1], x[3])
        c34 += np.einsum("bA,bB->AB", x[2], x[3])
        done += b
    n = samples
    m4 /= n
    for c in (c12, c13, c14, c23, c24, c34):
        c /= n
    # connected = raw 4th moment minus the three covariance pairings
    q4 = (m4
          - np.einsum("AB,CD->ABCD", c12, c34)
          - np.einsum("AC,BD->ABCD", c13, c24)
          - np.einsum("AD,BC->ABCD", c14, c23))
    return q4


# --------------------------------------------------------------------------
# AG6B -- intensive fourth-order invariant
# --------------------------------------------------------------------------
def fourth_order_invariant(n_colour: int, k: int, points: np.ndarray,
                           idx=(0, 1, 2, 3)) -> dict:
    """``I4_tilde = ||Q4_white||_F^2 / dim(g)`` for the normalised current.

    Unlike the third order, the three reversal-classes carry DIFFERENT probe
    factors, so colour and probe do not factorise into a single common scalar.
    The probe factors are nevertheless theory-independent numbers at a frozen
    configuration, so they are reported explicitly and are identical across the
    atlas.  Adjoint whitening contributes ``(sqrt 2)^4 = 4``.
    """
    ex = fourth_cumulant_exact(n_colour, k, points, idx)
    dim = n_colour * n_colour - 1
    q4_hat = ex["Q4"] / (k ** 2)                 # J -> J/sqrt(K): K^{1-4/2}=K^{-1}
    q4_white = 4.0 * q4_hat
    norm2 = float(np.sum(np.abs(q4_white) ** 2))
    return dict(N=n_colour, K=k, dim_adjoint=dim,
                I4_tilde=norm2 / dim,
                Q4_frobenius=float(np.sqrt(norm2)),
                probe_terms={k2: complex(v) for k2, v in ex["probe_terms"].items()},
                K_scaling_exponent=-2.0)


# --------------------------------------------------------------------------
# AG6C -- projected prior law
# --------------------------------------------------------------------------
def projection_matrices(n_colour: int, seed: int) -> tuple:
    """Three independent unit adjoint directions, contracted into N x N matrices.

    Directions are drawn from this theory's own adjoint sphere, independently of
    any current draw and independently of each other.
    """
    t = generators(n_colour)
    dim = len(t)
    u = random_adjoint_directions(dim, seed, 3)
    return tuple(np.einsum("a,aij->ij", u[p], t) for p in range(3)), u


def exact_projected_covariance(n_colour: int, k: int, points: np.ndarray,
                               u: np.ndarray, idx=(0, 1, 2)) -> dict:
    """Exact covariance of the realified projected observable.

    ``E[X_p X_q]      = (u_p . u_q)/2 * (-A_{mp mq}^2)``
    ``E[X_p conj(X_q)] = (u_p . u_q)/2 * delta_{mp mq} (A A^dagger)_{mp mp}``

    both independent of ``K`` after ``J -> J/sqrt(K)``.  Used for whitening so
    that no empirical covariance from the test sample ever enters.
    """
    a = propagator_matrix(points)
    aah = a @ a.conj().T
    g = u @ u.T
    pseudo = np.zeros((3, 3), dtype=complex)
    herm = np.zeros((3, 3), dtype=complex)
    for p in range(3):
        for q in range(3):
            mp, mq = idx[p], idx[q]
            pseudo[p, q] = 0.5 * g[p, q] * (-(a[mp, mq] ** 2))
            if mp == mq:
                herm[p, q] = 0.5 * g[p, q] * aah[mp, mp]
    # realify: R = (Re X1, Im X1, Re X2, Im X2, Re X3, Im X3)
    cov = np.zeros((6, 6))
    for p in range(3):
        for q in range(3):
            c, s = herm[p, q], pseudo[p, q]
            cov[2 * p, 2 * q] = 0.5 * np.real(c + s)
            cov[2 * p + 1, 2 * q + 1] = 0.5 * np.real(c - s)
            cov[2 * p, 2 * q + 1] = 0.5 * np.imag(-c + s)
            cov[2 * p + 1, 2 * q] = 0.5 * np.imag(c + s)
    cov = (cov + cov.T) / 2
    return dict(cov=cov, pseudo=pseudo, hermitian=herm,
                min_eigenvalue=float(np.linalg.eigvalsh(cov).min()))


def sample_projected(n_colour: int, k: int, points: np.ndarray, mats,
                     n_draws: int, seed: int, idx=(0, 1, 2),
                     batch: int = 20000) -> np.ndarray:
    """Draw the realified projected observable; one row per full prior draw."""
    rng = np.random.default_rng(seed)
    a = propagator_matrix(points)
    out = np.empty((n_draws, 6))
    done = 0
    while done < n_draws:
        b = min(batch, n_draws - done)
        eta = (rng.normal(size=(b, k, n_colour, len(points)))
               + 1j * rng.normal(size=(b, k, n_colour, len(points)))) / np.sqrt(2)
        psi = np.einsum("mp,bcjp->bcjm", a, eta)
        cols = []
        for p in range(3):
            m = idx[p]
            x = np.einsum("bci,ij,bcj->b", eta[:, :, :, m].conj(), mats[p],
                          psi[:, :, :, m]) / np.sqrt(k)
            cols.append(x)
        blk = np.empty((b, 6))
        for p, x in enumerate(cols):
            blk[:, 2 * p] = x.real
            blk[:, 2 * p + 1] = x.imag
        out[done:done + b] = blk
        done += b
    return out
