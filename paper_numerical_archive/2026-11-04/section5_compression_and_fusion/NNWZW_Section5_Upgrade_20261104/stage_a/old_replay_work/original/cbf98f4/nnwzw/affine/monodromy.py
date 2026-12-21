"""S9: monodromy hardening for the level-rank pairing.

Two independent settlements of the ``3.7e-4`` residual left by Test One.

1.  Analytic.  The pairing solves the ``x = 0`` horizontality equation exactly,
    ``(1/6) P + R_0^{A,T} P + P R_0^B = 0``.  Setting
    ``G(t) = e^{t/6} e^{t R_0^{A,T}} P e^{t R_0^B}`` gives
    ``G'(t) = (1/6) G + R_0^{A,T} G + G R_0^B`` with ``G(0) = P``, so ``G(t) = P``
    for all ``t`` by uniqueness.  At ``t = 2 pi i`` this is exactly the monodromy
    intertwining relation, with no numerics at all.

2.  Numerical.  The frozen contour integrator steps with the *chord* midpoint
    ``z + dz/2`` instead of the arc midpoint ``z(theta + dtheta/2)``, which is an
    ``O(h^2)`` local error and hence ``O(h)`` globally: the residual falls exactly
    as ``1 / n_steps``.  :func:`monodromy_arc` parameterises by the angle, restoring
    RK4 order, and the same residual drops to machine precision.

Neither route changes any frozen artifact; :func:`nnwzw.blocks.transport.monodromy`
is left exactly as it was and is re-run here only as a regression.
"""
from __future__ import annotations

import numpy as np

from ..blocks import kz


def monodromy_arc(sys_: dict, x_mid: float, radius: float, n_steps: int,
                  around: float = 0.0) -> np.ndarray:
    """Same contour as the frozen integrator, parameterised by arc angle."""
    a = kz.connection(sys_)
    d = sys_["dimension"]
    psi = np.eye(d, dtype=complex)
    r = abs(x_mid - around)
    th0 = np.angle(complex(x_mid - around))
    h = 2 * np.pi / n_steps

    def z(t):
        return around + r * np.exp(1j * t)

    def dz(t):
        return 1j * r * np.exp(1j * t)

    for i in range(n_steps):
        t = th0 + i * h
        k1 = a(z(t)) @ psi * dz(t)
        k2 = a(z(t + h / 2)) @ (psi + h / 2 * k1) * dz(t + h / 2)
        k3 = a(z(t + h / 2)) @ (psi + h / 2 * k2) * dz(t + h / 2)
        k4 = a(z(t + h)) @ (psi + h * k3) * dz(t + h)
        psi = psi + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return psi


def analytic_intertwining(sys_a: dict, sys_b: dict, pmat: np.ndarray,
                          u1_exponent: float = 1.0 / 6.0) -> dict:
    """``e^{2 pi i/6} e^{2 pi i R_0^{A,T}} P e^{2 pi i R_0^B} = P`` -- no contour."""
    from scipy.linalg import expm
    lhs = (np.exp(2j * np.pi * u1_exponent)
           * expm(2j * np.pi * sys_a["residue_0"].T) @ pmat
           @ expm(2j * np.pi * sys_b["residue_0"]))
    return dict(residual=float(np.max(np.abs(lhs - pmat))),
                relative=float(np.max(np.abs(lhs - pmat)) / max(np.max(np.abs(pmat)), 1e-300)))


def eigenvalue_check(sys_: dict, mono: np.ndarray, exponents) -> dict:
    """Monodromy eigenvalues must be ``exp(2 pi i alpha)`` for the exact exponents."""
    got = np.sort_complex(np.linalg.eigvals(mono))
    want = np.sort_complex(np.array([np.exp(2j * np.pi * float(a)) for a in exponents]))
    return dict(eigenvalues=[[float(v.real), float(v.imag)] for v in got],
                predicted=[[float(v.real), float(v.imag)] for v in want],
                max_deviation=float(np.max(np.abs(got - want))))
