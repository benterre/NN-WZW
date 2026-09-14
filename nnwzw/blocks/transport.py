"""O4/O5: the common SU(6)_1 ambient block and the derived level-rank pairing.

Derivation, not fitting
-----------------------
The ambient object is the ``NK = 6`` fermion Fock space of R2.  The external
states carry fermion numbers ``(1,1,2,2)`` with free-fermion weights ``|lambda|/2``
(R5), and the unique ambient intermediate has fermion number 2.  Its exponents at
both ``x = 0`` and ``x = 1`` vanish, so the ambient block is CONSTANT.

The pairing is therefore characterised by the horizontality condition

    d/dx [ f(x) * B_A(x)^T P B_B(x) ] = 0   for all KZ solutions

which, using both KZ systems, is the pair of exact matrix equations

    (1/6) P + R_0^{A,T} P + P R_0^B = 0        (at x = 0)
    (1/3) P + R_1^{A,T} P + P R_1^B = 0        (at x = 1)

with ``f(x) = x^{1/6} (1-x)^{1/3}`` the U(1) factor, whose exponents are the
free-fermion charge weights ``q^2 / (2 N K)``.  ``P`` is solved from these
equations; no block value is used to infer it.
"""
from __future__ import annotations

import numpy as np

from fractions import Fraction

TOL = 1e-9
#: U(1) exponents:  h_{q=2} - 2 h_{q=1} = 4/12 - 2/12,  h_{q=3} - h_{q=1} - h_{q=2}
U1_EXPONENT_0 = Fraction(1, 6)
U1_EXPONENT_1 = Fraction(1, 3)


def u1_factor(x):
    return np.asarray(x, dtype=float) ** float(U1_EXPONENT_0) \
        * (1.0 - np.asarray(x, dtype=float)) ** float(U1_EXPONENT_1)


def u1_log_derivative(x):
    return float(U1_EXPONENT_0) / x + float(U1_EXPONENT_1) / (x - 1.0)


def _horizontality_block(ra, rb, alpha, dim_a, dim_b):
    """vec form of ``alpha P + R_A^T P + P R_B = 0`` (column-major vec)."""
    return (alpha * np.eye(dim_a * dim_b)
            + np.kron(np.eye(dim_b), ra.T)
            + np.kron(rb.T, np.eye(dim_a)))


def solve_pairing(sys_a: dict, sys_b: dict) -> dict:
    """Solve the two horizontality equations for the bilinear pairing ``P``."""
    da, db = sys_a["dimension"], sys_b["dimension"]
    m0 = _horizontality_block(sys_a["residue_0"], sys_b["residue_0"],
                              float(U1_EXPONENT_0), da, db)
    m1 = _horizontality_block(sys_a["residue_1"], sys_b["residue_1"],
                              float(U1_EXPONENT_1), da, db)
    mat = np.vstack([m0, m1])
    _u, s, vh = np.linalg.svd(mat)
    scale = max(1.0, float(s.max()))
    null = [i for i in range(len(s)) if s[i] < TOL * scale]
    null += list(range(len(s), mat.shape[1]))
    sols = [vh[i].conj().reshape(da, db, order="F") for i in null]
    best = sols[0] if sols else np.zeros((da, db), dtype=complex)
    resid0 = float(np.max(np.abs(
        float(U1_EXPONENT_0) * best + sys_a["residue_0"].T @ best
        + best @ sys_b["residue_0"]))) if sols else np.inf
    resid1 = float(np.max(np.abs(
        float(U1_EXPONENT_1) * best + sys_a["residue_1"].T @ best
        + best @ sys_b["residue_1"]))) if sols else np.inf
    return dict(
        solution_space_dimension=len(sols),
        P=best, rank=int(np.linalg.matrix_rank(best, tol=1e-8)) if sols else 0,
        residual_at_0=resid0, residual_at_1=resid1,
        singular_values=[float(x) for x in np.sort(s)[:4]],
        derived_from_block_values=False)


def horizontality_error(sys_a, sys_b, pmat, xs, psis_a, psis_b) -> dict:
    """Numerically check that ``f(x) B_A^T P B_B`` is constant along the flow."""
    vals = []
    for i, x in enumerate(xs):
        m = psis_a[i].T @ pmat @ psis_b[i] * u1_factor(x)
        vals.append(m)
    vals = np.array(vals)
    ref = vals[0]
    drift = float(np.max(np.abs(vals - ref)) / max(np.max(np.abs(ref)), 1e-300))
    return dict(relative_drift=drift,
                constant=bool(drift < 1e-6),
                first=np.abs(ref).tolist(),
                last=np.abs(vals[-1]).tolist())


def transported_block(pmat, psi_b, x):
    """``U_x B_B`` with the U(1) scalar included, as a vector in the A channel basis."""
    return (pmat @ psi_b) * u1_factor(x)


def fidelity_amplitude_phase(ba, bb) -> dict:
    """Projective fidelity, amplitude mismatch and phase-sensitive error."""
    na, nb = np.linalg.norm(ba), np.linalg.norm(bb)
    if na < 1e-300 or nb < 1e-300:
        return dict(fidelity=0.0, amplitude_error=np.inf, phase_error=np.inf)
    overlap = complex(np.vdot(ba, bb))
    fid = float(abs(overlap) ** 2 / (na ** 2 * nb ** 2))
    amp = float(abs(na - nb) / max(na, nb))
    phase = float(np.linalg.norm(ba / na - bb / nb * np.exp(1j * np.angle(overlap))))
    return dict(fidelity=fid, amplitude_error=amp, phase_error=phase)


def monodromy(sys_, x_mid: float, radius: float, n_steps: int = 4000,
              around: float = 0.0) -> np.ndarray:
    """Analytic continuation of the fundamental solution around a singular point."""
    from .kz import connection
    a = connection(sys_)
    d = sys_["dimension"]
    psi = np.eye(d, dtype=complex)
    start = x_mid
    r = abs(start - around)
    theta0 = np.angle(complex(start - around))
    dtheta = 2 * np.pi / n_steps
    for i in range(n_steps):
        th = theta0 + i * dtheta
        z = around + r * np.exp(1j * th)
        dz = 1j * r * np.exp(1j * th) * dtheta
        k1 = a(z) @ psi
        k2 = a(z + dz / 2) @ (psi + dz / 2 * k1)
        k3 = a(z + dz / 2) @ (psi + dz / 2 * k2)
        k4 = a(z + dz) @ (psi + dz * k3)
        psi = psi + dz / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return psi


def reconstruct_A_from_B(pmat, psi_b, x, const):
    """Transport the B-side solution to the A side through the flat pairing.

    The pairing gives ``f(x) B_A(x)^T P B_B(x) = C`` with ``C`` a constant matrix
    fixed ONCE at the base point by declared normalisation.  Hence

        B_A(x)^T = C (f(x) P B_B(x))^{-1}   =>   B_A(x) = (f(x) P B_B(x))^{-T} C^T

    Because ``B_A`` and ``B_B`` are integrated INDEPENDENTLY, agreement across the
    interval is a genuine test, not an algebraic identity: only the value at the
    base point is used as input.
    """
    m = u1_factor(x) * (pmat @ psi_b)
    return np.linalg.inv(m).T @ const.T


def transport_validation(pmat, xs, psis_a, psis_b, base_index: int = 0) -> list:
    """Per-cross-ratio reconstruction error, amplitude and phase, from one base point."""
    x0 = xs[base_index]
    const = u1_factor(x0) * (psis_a[base_index].T @ pmat @ psis_b[base_index])
    rows = []
    for i, x in enumerate(xs):
        rec = reconstruct_A_from_B(pmat, psis_b[i], x, const)
        true = psis_a[i]
        num = float(np.linalg.norm(rec - true))
        den = max(float(np.linalg.norm(true)), 1e-300)
        col_a, col_r = true[:, 0], rec[:, 0]
        fa = fidelity_amplitude_phase(col_a, col_r)
        rows.append(dict(x=float(x), relative_block_error=num / den,
                         fidelity=fa["fidelity"],
                         amplitude_error=fa["amplitude_error"],
                         phase_error=fa["phase_error"]))
    return rows
