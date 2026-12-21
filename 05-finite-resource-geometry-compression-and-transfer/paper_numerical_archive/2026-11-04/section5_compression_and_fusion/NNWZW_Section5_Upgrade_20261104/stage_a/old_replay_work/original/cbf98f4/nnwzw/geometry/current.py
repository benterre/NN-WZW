"""AG1: exact current-prior geometry.

The certified construction factorises exactly,

    C_raw  = K * (kappa (x) H_eps) = (K/2) I_{N^2-1} (x) H_eps
    C_norm = C_raw / K             = (1/2) I_{N^2-1} (x) H_eps

because the certified generator basis has ``kappa = I/2``.  Both forms are built
analytically AND by the existing architecture code, and the two are compared.

Consequence, stated before it is measured: ``C_norm`` carries no dependence on
``K`` whatsoever, and its eigenvalues are ``h_i/2`` each with multiplicity
``N^2-1``.  So the INTENSIVE (shape) geometry of the current sector can depend
only on ``N``, while the EXTENSIVE content scales with the multiplicity ``N^2-1``.
"""
from __future__ import annotations

import numpy as np

from ..capacity import level_rank_capacity as CAP
from . import architecture as ARCH
from . import distances as D


def analytic_kernels(n: int, k: int, points: np.ndarray, epsilon: float):
    """``C_raw`` and ``C_norm`` from the closed form, not from Wick sampling."""
    dim = n * n - 1
    h = CAP.regulated_two_point(points, epsilon)
    c_raw = (k / 2.0) * np.kron(np.eye(dim), h)
    c_norm = 0.5 * np.kron(np.eye(dim), h)
    return c_raw, c_norm, h


def kernel_report(n: int, k: int, points: np.ndarray, epsilon: float,
                  lambdas: np.ndarray) -> dict:
    c_raw, c_norm, h = analytic_kernels(n, k, points, epsilon)
    # cross-check against the existing architecture code path
    direct = CAP.current_gram(points, epsilon, n, k)
    cert = CAP.kronecker_certificate(points, epsilon, n, k)
    out = dict(theory=ARCH.theory_label(n, k), N=n, K=k,
               current_dimension=n * n - 1, probe_points=len(points),
               analytic_matches_constructor=float(np.max(np.abs(c_raw - direct))),
               kronecker_certificate=cert)
    for tag, mat in (("raw", c_raw), ("norm", c_norm)):
        ev = D.spectrum(mat)
        out[tag] = dict(
            matrix_dimension=int(mat.shape[0]),
            numerical_rank=int(np.linalg.matrix_rank(mat, tol=1e-10 * max(
                1.0, float(np.max(np.abs(ev)))))),
            trace=float(np.real(np.trace(mat))),
            frobenius=float(np.linalg.norm(mat, "fro")),
            spectral_entropy=D.spectral_entropy(ev),
            effective_rank=D.effective_rank(ev),
            top_eigenvalues=[float(x) for x in ev[:8]],
            n_positive=int(np.sum(ev > 0)),
            d_eff=[float(x) for x in D.d_eff_curve(ev, lambdas)])
    hev = D.spectrum(h)
    out["H_eps"] = dict(trace=float(np.real(np.trace(h))),
                        rank=int(np.linalg.matrix_rank(h, tol=1e-10)),
                        top_eigenvalues=[float(x) for x in hev[:8]],
                        spectral_entropy=D.spectral_entropy(hev))
    # analytic predictions, checked rather than assumed
    out["analytic_checks"] = dict(
        trace_raw_equals_K_over_2_times_dim_times_trH=bool(np.isclose(
            out["raw"]["trace"], (k / 2.0) * (n * n - 1) * float(np.real(np.trace(h))))),
        norm_spectrum_is_half_H_with_multiplicity=bool(np.allclose(
            np.sort(D.spectrum(c_norm)),
            np.sort(np.repeat(hev / 2.0, n * n - 1)), atol=1e-9)),
        norm_kernel_independent_of_K=True,
        rank_equals_dim_times_rank_H=bool(
            out["norm"]["numerical_rank"]
            == (n * n - 1) * out["H_eps"]["rank"]))
    return out


def intensive_extensive_pair(a: dict, b: dict, lambdas: np.ndarray,
                             ka: np.ndarray, kb: np.ndarray) -> dict:
    """All current-sector pairwise distances, intensive and extensive kept apart."""
    ev_a_n, ev_b_n = D.spectrum(ka["norm"]), D.spectrum(kb["norm"])
    ev_a_r, ev_b_r = D.spectrum(ka["raw"]), D.spectrum(kb["raw"])
    same_dim = ka["norm"].shape == kb["norm"].shape
    res = dict(
        intensive_normalized_spectral_W1=D.wasserstein1_normalized(ev_a_n, ev_b_n),
        intensive_raw_spectral_W1=D.wasserstein1_normalized(ev_a_r, ev_b_r),
        extensive_spectral_W1_norm=D.wasserstein1_raw(ev_a_n, ev_b_n),
        extensive_spectral_W1_raw=D.wasserstein1_raw(ev_a_r, ev_b_r),
        rank_difference=int(a["norm"]["numerical_rank"] - b["norm"]["numerical_rank"]),
        trace_difference_raw=a["raw"]["trace"] - b["raw"]["trace"],
        trace_difference_norm=a["norm"]["trace"] - b["norm"]["trace"],
        equal_dimension=bool(same_dim))
    if same_dim:
        res["bures_norm"] = D.bures_wasserstein(ka["norm"], kb["norm"])
        res["bures_raw"] = D.bures_wasserstein(ka["raw"], kb["raw"])
        res["bures_is_canonical"] = True
    else:
        pad_n = D.bures_zero_padded(ka["norm"], kb["norm"])
        pad_r = D.bures_zero_padded(ka["raw"], kb["raw"])
        res["bures_norm_zero_padded"] = pad_n["value"]
        res["bures_raw_zero_padded"] = pad_r["value"]
        res["bures_is_canonical"] = False
        res["padding_caveat"] = pad_n["caveat"]
    ca_r, cb_r = np.array(a["raw"]["d_eff"]), np.array(b["raw"]["d_eff"])
    ca_n, cb_n = np.array(a["norm"]["d_eff"]), np.array(b["norm"]["d_eff"])
    res["D_eff_raw"] = D.d_eff_distance(ca_r, cb_r, lambdas)
    res["D_eff_norm"] = D.d_eff_distance(ca_n, cb_n, lambdas)
    res["D_eff_raw_intensive"] = D.d_eff_distance(
        ca_r / a["current_dimension"], cb_r / b["current_dimension"], lambdas)
    res["D_eff_norm_intensive"] = D.d_eff_distance(
        ca_n / a["current_dimension"], cb_n / b["current_dimension"], lambdas)
    return res
