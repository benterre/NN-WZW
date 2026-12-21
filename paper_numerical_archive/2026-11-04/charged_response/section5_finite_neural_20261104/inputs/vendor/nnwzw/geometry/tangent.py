"""AG3: prior tangent kernel (PTK) feasibility -- deliberately NOT called an NTK.

What ``xi`` is in this code base
--------------------------------
The current sector contains **no trainable parameters**.  ``Wakimoto_claude.py``
builds currents from free-field modes (bosons and beta-gamma ghost pairs) drawn
from a fixed Gaussian measure, and ``level_rank_capacity`` builds the current
Gram from the same fixed architecture data.  So ``xi`` is the *primitive
Gaussian coordinate*, not a trainable weight, and the object below is the
PRIOR TANGENT KERNEL / Jacobian Gram

    Theta(x,x') = E_mu[ grad_xi O(x;xi) grad_xi O(x';xi)^dagger ]

not a neural tangent kernel.  Calling it an NTK would misdescribe the
parameterisation.

Analytic result (derived before measuring)
------------------------------------------
The certified current is *bilinear* in the primitive coordinates: Wick on
``J_A J_B`` double-contracts two propagators, which is exactly why the current
two-point function carries ``H_eps = G . G``.  Write the whitened primitives as
``psi = L eta`` with ``L L^T = G`` and ``eta`` iid standard, and

    J^A_m = sum_c conj(psi_{c,.,m})^T T^A psi_{c,.,m}.

Then the holomorphic half of the Jacobian Gram evaluates to

    sum_{c,j,p} E[ dJ^A_m/d eta * conj(dJ^B_n/d eta) ]
      = K (L L^T)_{mn} (L L^T)_{mn} tr(T^A T^B)
      = K H_{mn} kappa^{AB}
      = C^{AB}_raw(m,n),

and the antiholomorphic half contributes an identical copy, so

    Theta = 2 * C_raw   exactly.

The PTK is therefore a scalar multiple of the prior covariance in this sector and
carries no geometry the current covariance does not already carry.  Per the gate
instruction this is reported as a structural result and nothing further is added.
"""
from __future__ import annotations

import numpy as np

from ..capacity import level_rank_capacity as CAP
from . import architecture as ARCH
from . import distances as D

#: AG3 uses a real probe grid so the propagator G is a genuine PSD kernel
#: (inverse multiquadric) whose elementwise square is exactly the certified
#: H_eps.  Declared before running.
PTK_PROBE_POINTS = 6
PTK_EPSILON = ARCH.EPSILON
PTK_SEEDS = (0, 1, 2, 3)
PTK_SAMPLES = 40000
XI_KIND = "primitive Gaussian coordinate (free-field mode), NOT a trainable parameter"


def ptk_probe_grid() -> np.ndarray:
    return np.linspace(-1.0, 1.0, PTK_PROBE_POINTS)


def propagator(points: np.ndarray, epsilon: float) -> np.ndarray:
    """Inverse multiquadric ``G_{mn} = 1/sqrt((x_m-x_n)^2 + eps^2)``.

    Positive definite, and ``G . G`` (elementwise) is exactly the certified
    ``regulated_two_point`` kernel, so the induced current covariance is the
    certified one.
    """
    d = points[:, None] - points[None, :]
    return 1.0 / np.sqrt(d * d + epsilon * epsilon)


def analytic_ptk(n: int, k: int, points: np.ndarray, epsilon: float):
    """``Theta = 2 C_raw`` from the derivation above."""
    gens = CAP.su_generators(n)
    kappa = CAP.killing_metric(gens).real
    h = CAP.regulated_two_point(points, epsilon)
    c_raw = k * np.kron(kappa, h)
    return 2.0 * c_raw, c_raw


def monte_carlo_ptk(n: int, k: int, points: np.ndarray, epsilon: float,
                    seed: int, samples: int):
    """Deterministic-seed Monte Carlo estimate of the Jacobian Gram."""
    rng = np.random.default_rng(seed)
    gens = np.array(CAP.su_generators(n))          # (dim, N, N)
    dim, m = len(gens), len(points)
    g = propagator(points, epsilon)
    lmat = np.linalg.cholesky(g + 1e-12 * np.eye(m))
    theta = np.zeros((dim * m, dim * m), dtype=complex)
    cov = np.zeros((dim * m, dim * m), dtype=complex)
    jbar = np.zeros(dim * m, dtype=complex)
    batch = 2000
    done = 0
    while done < samples:
        b = min(batch, samples - done)
        # eta: (b, K, N, M) complex standard
        eta = (rng.normal(size=(b, k, n, m)) + 1j * rng.normal(size=(b, k, n, m))) / np.sqrt(2)
        psi = np.einsum("mp,bcip->bcim", lmat, eta)
        # J^A_m = sum_c conj(psi_{c,i,m}) T^A_{ij} psi_{c,j,m}
        jvals = np.einsum("bcim,aij,bcjm->bam", psi.conj(), gens, psi).reshape(b, dim * m)
        # dJ^A_m/d eta_{c,j,p} = (sum_i conj(psi_{c,i,m}) T^A_{ij}) L_{mp}
        left = np.einsum("bcim,aij->bcajm", psi.conj(), gens)
        # row index must be (A, m) -- the same flattening as J above
        gr1 = np.einsum("bcajm,mp->bamcjp", left, lmat)
        # dJ^A_m/d conj(eta_{c,i,p}) = (T^A_{ij} psi_{c,j,m}) conj(L_{mp})
        right = np.einsum("aij,bcjm->bcaim", gens, psi)
        gr2 = np.einsum("bcaim,mp->bamcip", right, lmat.conj())
        f1 = gr1.reshape(b, dim * m, -1)
        f2 = gr2.reshape(b, dim * m, -1)
        theta += np.einsum("bxu,byu->xy", f1, f1.conj()) \
            + np.einsum("bxu,byu->xy", f2, f2.conj())
        cov += np.einsum("bx,by->xy", jvals, jvals.conj())
        jbar += jvals.sum(0)
        done += b
    theta /= samples
    cov = cov / samples - np.outer(jbar / samples, (jbar / samples).conj())
    return theta, cov


def ptk_report(n: int, k: int) -> dict:
    pts = ptk_probe_grid()
    theta_a, c_raw = analytic_ptk(n, k, pts, PTK_EPSILON)
    per_seed = []
    for s in PTK_SEEDS:
        th, cv = monte_carlo_ptk(n, k, pts, PTK_EPSILON, s, PTK_SAMPLES)
        scale = float(np.real(np.trace(th) / np.trace(c_raw)))
        per_seed.append(dict(
            seed=s,
            mc_vs_analytic_theta_rel=float(np.max(np.abs(th - theta_a))
                                           / np.max(np.abs(theta_a))),
            mc_cov_vs_analytic_rel=float(np.max(np.abs(cv - c_raw))
                                         / np.max(np.abs(c_raw))),
            theta_over_C_trace_ratio=scale))
    ev_t, ev_c = D.spectrum(theta_a), D.spectrum(c_raw)
    ratios = [r["theta_over_C_trace_ratio"] for r in per_seed]
    return dict(
        theory=ARCH.theory_label(n, k), N=n, K=k,
        xi_is=XI_KIND, object_name="PRIOR TANGENT KERNEL (Jacobian Gram)",
        is_ntk=False,
        probe_points=PTK_PROBE_POINTS, epsilon=PTK_EPSILON,
        samples_per_seed=PTK_SAMPLES, seeds=list(PTK_SEEDS),
        analytic_relation="Theta = 2 * C_raw (exact)",
        analytic_ratio_check=float(np.max(np.abs(theta_a - 2.0 * c_raw))),
        monte_carlo=per_seed,
        mc_ratio_mean=float(np.mean(ratios)), mc_ratio_std=float(np.std(ratios)),
        non_degenerate=bool(np.min(ev_t) > 1e-12 * float(np.max(ev_t))),
        rank=int(np.linalg.matrix_rank(theta_a, tol=1e-10 * float(np.max(ev_t)))),
        rank_equals_C_rank=bool(
            np.linalg.matrix_rank(theta_a, tol=1e-10 * float(np.max(ev_t)))
            == np.linalg.matrix_rank(c_raw, tol=1e-10 * float(np.max(ev_c)))),
        top_eigenvalues=[float(x) for x in ev_t[:6]],
        spectral_entropy=D.spectral_entropy(ev_t),
        effective_rank=D.effective_rank(ev_t),
        normalized_spectrum_equals_C=bool(np.allclose(
            ev_t / ev_t.sum(), ev_c / ev_c.sum(), atol=1e-12)),
        d_eff=[float(x) for x in D.d_eff_curve(ev_t, ARCH.LAMBDA_GRID)],
        adds_geometry_beyond_prior=False,
        outcome="PTK_COLLAPSES_TO_PRIOR")
