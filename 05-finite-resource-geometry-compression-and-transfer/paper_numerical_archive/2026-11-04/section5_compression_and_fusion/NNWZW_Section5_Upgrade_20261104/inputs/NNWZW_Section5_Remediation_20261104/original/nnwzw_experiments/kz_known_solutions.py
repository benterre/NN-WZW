"""Known four-spin-1/2 SU(2)_k KZ solution via the reduced ODE in cross-ratio x.

The four spin-1/2 conformal blocks live in the 2-dimensional space of global
SU(2) singlets in ``V^{\\otimes 4}`` (``V`` = spin-1/2). Fixing the conformal
frame ``z_1 = 0, z_2 = x, z_3 = 1, z_4 = \\infty``, the KZ system reduces to the
2x2 matrix ODE

    (k+2) f'(x) = [ A_0 / x + A_1 / (x-1) ] f(x),

where ``A_0`` and ``A_1`` are the metric-raised Casimirs ``Omega_{12}`` and
``Omega_{23}`` projected onto the singlet subspace. The two exponents of
``A_0/(k+2)`` at ``x=0`` are exactly the conformal-block exponents:

    identity channel:  -3/(2(k+2))   (intermediate spin 0),
    adjoint  channel:  +1/(2(k+2))   (intermediate spin 1).

The ODE is integrated from the leading small-x asymptotics with scipy if
available, else a deterministic NumPy RK4 integrator.
"""

from __future__ import annotations

import numpy as np

from .experiments.run_su2_kz_residual import (
    omega_matrices_for_convention,
    spin_half_matrices,
)

CHANNELS = ("identity", "adjoint")


def _global_generators() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mats = spin_half_matrices("polynomial")
    t3, tp, tm = mats["t3"], mats["tp"], mats["tm"]
    ident = np.eye(2, dtype=complex)

    def glob(op: np.ndarray) -> np.ndarray:
        total = np.zeros((16, 16), dtype=complex)
        for site in range(4):
            factors = [op if i == site else ident for i in range(4)]
            kron = factors[0]
            for f in factors[1:]:
                kron = np.kron(kron, f)
            total += kron
        return total

    return glob(t3), glob(tp), glob(tm)


def singlet_subspace() -> np.ndarray:
    """Orthonormal 16x2 basis of the global-SU(2) singlet subspace."""

    j3, jp, jm = _global_generators()
    stacked = np.vstack([j3, jp, jm])
    _, s, vh = np.linalg.svd(stacked)
    rank = int(np.sum(s > 1e-9))
    return vh[rank:].conj().T  # 16 x (16-rank) == 16 x 2


def reduced_kz_matrices(omega_convention: str = "cartan_weyl_metric_raised") -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(B, A0, A1)``: singlet basis and projected ``Omega_{12}, Omega_{23}``."""

    basis = singlet_subspace()
    omegas = omega_matrices_for_convention(omega_convention, "polynomial")
    a0 = basis.conj().T @ omegas[(0, 1)] @ basis
    a1 = basis.conj().T @ omegas[(1, 2)] @ basis
    return basis, a0, a1


def _channel_initial(a0: np.ndarray, K: float, channel: str, x0: complex) -> np.ndarray:
    """Leading small-x asymptotic ``v(x0) ~ x0^{mu} u`` for the chosen channel."""

    eigvals, eigvecs = np.linalg.eig(a0 / K)
    order = np.argsort(eigvals.real)  # most negative first = identity channel
    if channel == "identity":
        idx = order[0]
    elif channel == "adjoint":
        idx = order[-1]
    else:
        raise ValueError(f"unknown channel: {channel}")
    mu = eigvals[idx]
    vec = eigvecs[:, idx]
    return (x0 ** mu) * vec


def _rk4(deriv, x0: complex, v0: np.ndarray, x_target: complex, n_steps: int) -> np.ndarray:
    h = (x_target - x0) / n_steps
    x = x0
    v = v0.astype(complex)
    for _ in range(n_steps):
        k1 = deriv(x, v)
        k2 = deriv(x + 0.5 * h, v + 0.5 * h * k1)
        k3 = deriv(x + 0.5 * h, v + 0.5 * h * k2)
        k4 = deriv(x + h, v + h * k3)
        v = v + (h / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
        x = x + h
    return v


def solve_four_spin_half_kz(
    k: int,
    x_values: np.ndarray,
    channel: str = "identity",
    omega_convention: str = "cartan_weyl_metric_raised",
    x0: float = 1.0e-3,
) -> tuple[np.ndarray, dict]:
    """Solve the reduced four-spin-1/2 KZ ODE.

    Returns ``(F, metadata)`` where ``F`` has shape ``(len(x_values), 2)`` giving
    the singlet-subspace solution vector at each ``x``. ``metadata['method']`` is
    ``numerical_ode`` (scipy or RK4) or ``unavailable``.
    """

    x_values = np.atleast_1d(np.asarray(x_values, dtype=complex))
    K = float(k) + 2.0
    _, a0, a1 = reduced_kz_matrices(omega_convention)

    def deriv(x, v):
        return (a0 / (x) + a1 / (x - 1.0)) @ v / K

    v0 = _channel_initial(a0, K, channel, complex(x0))

    method = "numerical_ode"
    try:
        from scipy.integrate import solve_ivp

        # scipy solve_ivp does not take complex t; integrate each target along a
        # real parameter s in [0,1] mapping x0 -> x_target.
        out = np.zeros((len(x_values), 2), dtype=complex)
        for idx, x_t in enumerate(x_values):
            def rhs_s(s, y, x_t=x_t):
                x = complex(x0) + s * (x_t - complex(x0))
                yv = y[:2] + 1j * y[2:]
                dv = (a0 / x + a1 / (x - 1.0)) @ yv / K * (x_t - complex(x0))
                return np.concatenate([dv.real, dv.imag])
            y0 = np.concatenate([v0.real, v0.imag])
            sol = solve_ivp(rhs_s, (0.0, 1.0), y0, rtol=1e-10, atol=1e-12, dense_output=False)
            yf = sol.y[:, -1]
            out[idx] = yf[:2] + 1j * yf[2:]
        return out, {"method": method, "channel": channel, "x0": x0, "integrator": "scipy_solve_ivp"}
    except Exception:
        out = np.zeros((len(x_values), 2), dtype=complex)
        for idx, x_t in enumerate(x_values):
            out[idx] = _rk4(deriv, complex(x0), v0, complex(x_t), n_steps=4000)
        return out, {"method": method, "channel": channel, "x0": x0, "integrator": "numpy_rk4"}


def kz_ode_residual(
    k: int,
    x: complex,
    channel: str = "identity",
    omega_convention: str = "cartan_weyl_metric_raised",
    h: float = 1e-5,
) -> float:
    """Relative residual of the reduced KZ ODE at ``x`` (finite-difference check).

    Solves the block at ``x-h, x, x+h`` and checks
    ``(k+2) v'(x) = [A0/x + A1/(x-1)] v(x)``. Tiny values validate the
    ODE/invariant-subspace implementation.
    """

    K = float(k) + 2.0
    _, a0, a1 = reduced_kz_matrices(omega_convention)
    sols, _ = solve_four_spin_half_kz(
        k, np.array([x - h, x, x + h], dtype=complex), channel=channel, omega_convention=omega_convention
    )
    vm, vx, vp = sols[0], sols[1], sols[2]
    dv = (vp - vm) / (2.0 * h)
    rhs = (a0 / x + a1 / (x - 1.0)) @ vx / K
    return float(np.linalg.norm(dv - rhs) / (np.linalg.norm(rhs) + 1e-30))


def cross_ratio(z: np.ndarray) -> complex:
    """``x = (z1-z2)(z3-z4) / ((z1-z3)(z2-z4))`` (= z2 when (z1,z3,z4)=(0,1,inf))."""

    z = np.asarray(z, dtype=complex)
    return (z[0] - z[1]) * (z[2] - z[3]) / ((z[0] - z[2]) * (z[1] - z[3]))


def embed_singlet(v: np.ndarray) -> np.ndarray:
    """Embed a singlet-subspace 2-vector into the full 16-dim space."""

    basis = singlet_subspace()
    return basis @ np.asarray(v, dtype=complex)
