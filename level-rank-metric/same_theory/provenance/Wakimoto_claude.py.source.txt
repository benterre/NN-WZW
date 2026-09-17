"""
Wakimoto_claude.py
==================

Optimized Monte-Carlo estimator for the neural-network ("cosnet") Wakimoto
free-field construction of WZW models, generalizing Wakimoto.py.

Contents
--------
1.  SU(2)_k Wakimoto machine (as in WZW.tex, section "Wakimoto machine"),
    with two estimation modes:
      * mc       : sample all random variables (a_i, b_i, c_i, W_i, phases)
                   -- the original strategy;
      * analytic : integrate the Gaussian weights a_i, b_i, c_i out exactly
                   per sample via Isserlis/Wick.  Conditional on (W, phases)
                   every field is a *linear* form in the Gaussians, hence any
                   product correlator reduces to a sum of products of
                   conditional covariances.  This removes all the Gaussian
                   variance and is the main accuracy/speed optimization.

2.  General simple Lie algebra g ("Wakimoto machine"):
    field content = rank(g) free bosons phi_j + one beta/gamma pair per
    positive root (Wakimoto / Feigin-Frenkel).  Cartan currents (a = simple
    root label):

        H^a(z) = i sqrt(k + h_vee) (alpha_a_vee . dphi(z))
                 + sum_{beta > 0} (beta, alpha_a_vee) gamma^beta(z) beta_beta(z)

    which reproduces h(z) of su(2)_k, and whose CFT-limit two-point function
    is  k (alpha_a_vee, alpha_b_vee)/z^2  thanks to the identity
    sum_{beta>0} (beta,x)(beta,y) = h_vee (x,y)   [(theta,theta)=2 norm.]

3.  Free-field (Wakimoto) stress tensor, sector by sector:

        T(z) = -1/2 (dphi.dphi) + i a_rho (rho_hat . d2phi)
               + sum_{alpha>0} beta_alpha dgamma^alpha ,
        a_rho = |rho| / sqrt(k + h_vee).

    Its CFT central charge is  r + 2|Delta_+| - 12 (rho,rho)/(k+h_vee)
    = k dim(g)/(k+h_vee)  (Freudenthal-de Vries), i.e. exactly Sugawara.
    Each sector's statistical two-point function has a known exact
    Bessel-integral normalization, so a per-sector "measured central charge"
    can be reconstructed and level-rank duality sum rules tested:

        A-type:  c(su(N)_k) + c(su(k)_N) = Nk - 1
        B/D    :  c(so(N)_k) + c(so(k)_N) = Nk / 2
        C-type :  c(sp(N)_k) + c(sp(k)_N) = 2 Nk

Statistical conventions (sigma = 1 everywhere), matching WZW.tex:
    p_A(W)   = e^{-eps |W|} / (Z |W|^2) on the annulus,
    Z        = 2 pi (Ei(-eps L_UV) - Ei(-eps L_IR))     (-> 2 pi ln(UV/IR))
    I_n(a,b) = int_a^b x^{n-1} J_n(x) e^{-eps' x} dx,   eps' = eps/(2 m r)

Exact statistical building blocks (one field copy, w = 0, r = |z|):
    E[dphi(z) dphi(0)]   = -(pi /(4 Z)) I_2(2r)/z^2
    E[d2phi(z) d2phi(0)] = +(pi /(16 Z)) I_4(2r)/z^4
    E[beta(z) gamma(0)]  = -(2 pi i / Z) I_1(2r)/z
    E[beta(z) dgamma(0)] = -(i pi / Z) I_2(2r)/z^2

All computations are CUDA-ready via CuPy (falls back to NumPy).
"""

import json
import math
import os
import sys
import time
from itertools import product

import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from tqdm import tqdm
from scipy import integrate
from scipy.special import expi, gammainc, gammaincinv, jv

try:
    import cupy as cp
    _ = cp.zeros(1)  # verify a usable device
    HAS_CUPY = True
    from cupyx.scipy import special as gpu_special
except Exception:
    cp = np
    HAS_CUPY = False
    gpu_special = None

import shutil
USE_TEX = shutil.which("latex") is not None
plt.rcParams.update({
    "text.usetex": USE_TEX,
    "font.family": "serif",
    **({"font.serif": ["Computer Modern"],
        "text.latex.preamble": r"\usepackage{amsmath}\usepackage{amssymb}"} if USE_TEX else {}),
})

DATA_DIR = "data"        # cached MC arrays (per-batch), gitignored
FIG_DIR = "figures"      # all generated PDF figures
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(FIG_DIR, exist_ok=True)


def _savefig(name):
    """Save the current matplotlib figure into FIG_DIR and report the path."""
    path = os.path.join(FIG_DIR, name)
    plt.savefig(path, dpi=300, bbox_inches="tight")
    print(f"  saved {path}")
    return path


# ╔══════════════════════════════════════════════════════════════════════╗
# ║  Helpers                                                             ║
# ╚══════════════════════════════════════════════════════════════════════╝

def _to_numpy(a):
    if HAS_CUPY and isinstance(a, cp.ndarray):
        return cp.asnumpy(a) # type: ignore
    return np.asarray(a)


def BesselJ_integral(n, a, b, e):
    """I_n^e(a,b) = int_a^b x^(n-1) J_n(x) exp(-e x) dx."""
    integrand = lambda x: x ** (n - 1) * jv(n, x) * np.exp(-e * x)
    val, _ = integrate.quad(integrand, a, b, epsabs=1e-9, limit=2000)
    return val


# ╔══════════════════════════════════════════════════════════════════════╗
# ║  Exact statistical correlators (Bessel-integral library)             ║
# ╚══════════════════════════════════════════════════════════════════════╝

class ExactStat:
    """Exact statistical predictions for the cutoff/regulated ensemble."""

    def __init__(self, k_min, k_max, epsilon):
        self.k_min, self.k_max, self.epsilon = k_min, k_max, epsilon
        if epsilon == 0:
            self.Z = 2 * np.pi * np.log(k_max / k_min)
        else:
            self.Z = 2 * np.pi * (expi(-epsilon * k_max) - expi(-epsilon * k_min))
        self._cache = {}

    def In(self, n, m, z_values):
        """Array of I_n(2 m r L_IR, 2 m r L_UV) with regulator eps/(2 m r)."""
        key = (n, m, tuple(np.round(np.abs(np.asarray(z_values)), 12)))
        if key not in self._cache:
            r = np.abs(np.asarray(z_values))
            self._cache[key] = np.array([
                BesselJ_integral(n, 2 * m * ri * self.k_min, 2 * m * ri * self.k_max,
                                 self.epsilon / (2 * m * ri)) for ri in r])
        return self._cache[key]

    # -- elementary two-point functions (w = 0) ---------------------------
    def dphidphi(self, z):
        return -(np.pi / (4 * self.Z)) * self.In(2, 1, z) / z ** 2

    def d2phid2phi(self, z):
        return (np.pi / (16 * self.Z)) * self.In(4, 1, z) / z ** 4

    def betagamma(self, z):
        return -(2j * np.pi / self.Z) * self.In(1, 1, z) / z

    def beta_dgamma(self, z):
        return -(1j * np.pi / self.Z) * self.In(2, 1, z) / z ** 2

    # -- su(2)_k currents (WZW.tex results, incl. 1/N terms, w = 0) -------
    def hh_su2(self, z, N, k):
        t1 = (k + 2) * (np.pi / (2 * self.Z)) * self.In(2, 1, z) / z ** 2
        t2 = (16 * np.pi ** 2 / self.Z ** 2) * ((N - 1) / N) * self.In(1, 1, z) ** 2 / z ** 2
        return t1 + t2

    def ef_su2(self, z, N, k):
        t1 = (1j * np.pi * k / self.Z) * self.In(2, 1, z) / z ** 2
        t2 = (2 * np.pi / (N * self.Z)) * self.In(2, 1, z) / z ** 2
        return t1 + t2

    def TT_su2(self, z, N, k, denom_shift=2):
        """E[T T] for T = (h^2/2 + 2 e f)/(2(k+denom_shift)); commuting fields
        give T = -1/2 (dphi)^2 - lam beta dgamma, lam = k/(k+denom_shift)."""
        lam = k / (k + denom_shift)
        I2 = self.In(2, 1, z)
        I4b = self.In(4, 2, z)                       # I_4(4r)
        lead = (np.pi ** 2 * I2 ** 2 / (self.Z ** 2 * z ** 4)) * (1 / 32 - lam ** 2) * ((N - 1) / N)
        sub = (np.pi * I4b / (self.Z * z ** 4)) * (3 / 4096 - lam ** 2 / 32) / N
        return lead + sub

    # -- Cartan matrix correlator, general g (w = 0) -----------------------
    def HH(self, z, M_ab, S_ab, k, h_vee, N):
        """E[H^a H^b](z, 0) given coroot Gram matrix entry M_ab and
        S_ab = sum_{beta>0}(beta, a_vee)(beta, b_vee) (= h_vee M_ab)."""
        t1 = (k + h_vee) * M_ab * (np.pi / (4 * self.Z)) * self.In(2, 1, z) / z ** 2
        t2 = S_ab * (4 * np.pi ** 2 / self.Z ** 2) * ((N - 1) / N) * self.In(1, 1, z) ** 2 / z ** 2
        return t1 + t2

    # -- stress-tensor sector normalizations (per unit central charge) ----
    def eta_boson(self, z, N):
        """E[T_b T_b] for ONE boson (c = 1), incl. 1/N term."""
        I2 = self.In(2, 1, z)
        I4b = self.In(4, 2, z)
        return ((N - 1) / N) * np.pi ** 2 * I2 ** 2 / (32 * self.Z ** 2 * z ** 4) \
            + (3 * np.pi / (4096 * N * self.Z)) * I4b / z ** 4

    def eta_ghost(self, z, N):
        """E[(beta dgamma)(z)(beta dgamma)(0)] for ONE pair (c = 2)."""
        I2 = self.In(2, 1, z)
        I4b = self.In(4, 2, z)
        return -((N - 1) / N) * np.pi ** 2 * I2 ** 2 / (self.Z ** 2 * z ** 4) \
            - (np.pi / (32 * N * self.Z)) * I4b / z ** 4

    def eta_dilaton_unit(self, z):
        """E[d2phi(z) d2phi(0)]; T_d = i a d2phi gives C_dd = -a^2 * this,
        and the CFT central-charge deficit is Delta c = -12 a^2."""
        return self.d2phid2phi(z)


# ╔══════════════════════════════════════════════════════════════════════╗
# ║  Exact regulated momentum sampling  (replaces re-weighting)          ║
# ╚══════════════════════════════════════════════════════════════════════╝

class AnnulusSampler:
    """Draw |W| = k from p(k) ~ exp(-eps k)/k on [k_min, k_max] exactly via
    a tabulated inverse CDF.  Removes all importance-weight variance that the
    exp(-eps sum k)/mean(...) re-weighting used to introduce."""

    def __init__(self, k_min, k_max, epsilon, table=8192):
        self.k_min, self.k_max, self.epsilon = k_min, k_max, epsilon
        if epsilon > 0:
            kg = np.logspace(np.log10(k_min), np.log10(k_max), table)
            cdf = expi(-epsilon * kg) - expi(-epsilon * k_min)
            cdf /= cdf[-1]
            # ensure strict monotonicity for interp
            cdf = np.maximum.accumulate(cdf)
            self._cdf = cp.asarray(cdf)
            self._logk = cp.asarray(np.log(kg))
        else:
            self._cdf = None

    def sample(self, shape, rng):
        u = rng.random(shape, dtype=cp.float64) if HAS_CUPY else rng.random(shape)
        if self._cdf is None:
            return self.k_min * (self.k_max / self.k_min) ** u
        return cp.exp(cp.interp(u.ravel(), self._cdf, self._logk)).reshape(shape)


def _rng(seed):
    return cp.random.default_rng(seed) if HAS_CUPY else np.random.default_rng(seed)


# ╔══════════════════════════════════════════════════════════════════════╗
# ║  Field sectors: per-sample geometry + conditional covariances        ║
# ╚══════════════════════════════════════════════════════════════════════╝
#
# Conditional on (W, phases) all fields are linear in the iid N(0,1) weights,
# so Isserlis/Wick with the covariances below is EXACT.  Covariances carry a
# batch dimension: shapes (B, n_z) [z vs 0] or (B,) [coincident].

N_CHUNK = 512   # mode-chunk size (memory bound: B * N_CHUNK * n_z per array)


class GhostPair:
    """One beta/gamma pair.  Conditional covariances (w = 0), with all
    Wick monomials whose W-angular mean is EXACTLY zero already dropped
    (e.g. the coincident E[beta dgamma] = (2i/N) sum W^2, whose angular
    average vanishes identically) -- this leaves every expectation value
    unchanged while removing the dominant heavy-tail variance.

        gg   = E[gamma(z) gamma(0)] = E[beta(z) beta(0)] = (2/N) sum W cos
        bg   = E[beta(z) gamma(0)]  = -(2i/N) sum W sin,   gb = -bg
        bdg  = E[beta(z) dgamma(0)] = E[dgamma(z) beta(0)] = (2i/N) sum W^2 cos
        dgdg = E[dgamma(z) dgamma(0)] = -(2/N) sum W^3 cos
        gg0  = E[gamma(0)^2] = (2/N) sum W
    """

    def __init__(self, sampler, N, B, xs, ys, rng):
        n_z = xs.shape[0]
        gg = cp.zeros((B, n_z), dtype=cp.complex128)
        bg = cp.zeros((B, n_z), dtype=cp.complex128)
        bdg = cp.zeros((B, n_z), dtype=cp.complex128)
        dgdg = cp.zeros((B, n_z), dtype=cp.complex128)
        gg0 = cp.zeros((B,), dtype=cp.complex128)
        done = 0
        while done < N:
            m = min(N_CHUNK, N - done)
            k = sampler.sample((B, m), rng)
            phi = 2 * np.pi * rng.random((B, m))
            cphi, sphi = cp.cos(phi), cp.sin(phi)
            # args = W z + Wb zb = 2 k (x cos phi - y sin phi)   (real!)
            args = 2.0 * k[:, :, None] * (cphi[:, :, None] * xs[None, None, :]
                                          - sphi[:, :, None] * ys[None, None, :])
            cos_a, sin_a = cp.cos(args), cp.sin(args)
            W = k * cp.exp(1j * phi)
            gg += cp.sum(W[:, :, None] * cos_a, axis=1)
            bg += cp.sum(W[:, :, None] * sin_a, axis=1)
            bdg += cp.sum(W[:, :, None] ** 2 * cos_a, axis=1)
            dgdg += cp.sum(W[:, :, None] ** 3 * cos_a, axis=1)
            gg0 += cp.sum(W, axis=1)
            done += m
            del args, cos_a, sin_a
        self.gg = (2.0 / N) * gg
        self.bg = (-2j / N) * bg
        self.gb = -self.bg
        self.bdg = (2j / N) * bdg
        self.dgdg = (-2.0 / N) * dgdg
        self.gg0 = (2.0 / N) * gg0

    def betadgamma_2pt(self):
        """Wick E[(beta dgamma)(z)(beta dgamma)(0)] within this pair
        (exactly-zero-mean coincident term dropped)."""
        return self.bdg * self.bdg + self.gg * self.dgdg

    def gammabeta_2pt(self):
        """Wick E[(gamma beta)(z)(gamma beta)(0)] within this pair.
        Coincident E[gamma beta] = 0 identically, so only 2 terms."""
        return self.gg * self.gg + self.gb * self.bg


class BosonField:
    """One free boson.  The uniform phases gamma_i are integrated out
    analytically (exact), and exactly-zero-mean angular monomials dropped:

        Abar = E_gamma[dphi(z) dphi(0)] = (1/2N) sum W^2 cos(args)
        w4c  = (1/N^2) sum W^4 cos(2 args)   (diagonal of pp-products)
        qq   = E_gamma[d2phi(z) d2phi(0)] = (1/2N) sum W^4 cos(args)

    Wick pieces:  E[dphi(z)^2 dphi(0)^2]  -> 2 Abar^2 + w4c/8   (+ exact-0)
    """

    def __init__(self, sampler, N, B, xs, ys, rng):
        n_z = xs.shape[0]
        Abar = cp.zeros((B, n_z), dtype=cp.complex128)
        w4c = cp.zeros((B, n_z), dtype=cp.complex128)
        qq = cp.zeros((B, n_z), dtype=cp.complex128)
        done = 0
        while done < N:
            m = min(N_CHUNK, N - done)
            k = sampler.sample((B, m), rng)
            phi = 2 * np.pi * rng.random((B, m))
            cphi, sphi = cp.cos(phi), cp.sin(phi)
            args = 2.0 * k[:, :, None] * (cphi[:, :, None] * xs[None, None, :]
                                          - sphi[:, :, None] * ys[None, None, :])
            W2 = (k * cp.exp(1j * phi)) ** 2
            cos_a = cp.cos(args)
            Abar += cp.sum(W2[:, :, None] * cos_a, axis=1)
            qq += cp.sum(W2[:, :, None] ** 2 * cos_a, axis=1)
            w4c += cp.sum(W2[:, :, None] ** 2 * cp.cos(2 * args), axis=1)
            done += m
            del args, cos_a
        self.Abar = Abar / (2 * N)
        self.qq = qq / (2 * N)
        self.w4c = w4c / N ** 2

    def dphi2_2pt(self):
        """E[dphi(z)^2 dphi(0)^2], gamma-averaged, exact-zero terms dropped."""
        return 2 * self.Abar ** 2 + self.w4c / 8


# ╔══════════════════════════════════════════════════════════════════════╗
# ║  Welford accumulator over batches                                    ║
# ╚══════════════════════════════════════════════════════════════════════╝

class Welford:
    def __init__(self, shape):
        self.mean = cp.zeros(shape, dtype=cp.complex128)
        self.M2 = cp.zeros(shape, dtype=cp.float64)
        self.n = 0

    def add(self, batch):
        self.n += 1
        delta = batch - self.mean
        self.mean += delta / self.n
        self.M2 += (delta * cp.conj(batch - self.mean)).real

    def result(self):
        var = self.M2 / max(self.n - 1, 1)
        err = cp.sqrt(var / self.n)
        return _to_numpy(self.mean), _to_numpy(err)


def _load_or_compute(path, z_points, compute):
    """Cache mean/err arrays keyed by file path + z grid (like the old code)."""
    try:
        d = np.load(path)
        if np.array_equal(d["z_points"], z_points):
            out = d["mean"], d["err"]
            d.close()
            print(f"  loaded cached {path}")
            return out
        d.close()
    except Exception:
        pass
    mean, err = compute()
    np.savez_compressed(path, mean=mean, err=err, z_points=z_points)
    print(f"  saved {path}")
    return mean, err


def _load_or_compute_batches(path, z_points, compute):
    """Like _load_or_compute but also keeps the per-batch means, so that any
    derived quantity (fits, calibrated ratios) gets honest errors."""
    try:
        d = np.load(path)
        if np.array_equal(d["z_points"], z_points) and "batches" in d.files:
            out = d["mean"], d["err"], d["batches"]
            d.close()
            print(f"  loaded cached {path}")
            return out
        d.close()
    except Exception:
        pass
    mean, err, batches = compute()
    np.savez_compressed(path, mean=mean, err=err, batches=batches,
                        z_points=z_points)
    print(f"  saved {path}")
    return mean, err, batches


# ╔══════════════════════════════════════════════════════════════════════╗
# ║  SU(2)_k Wakimoto machine                                            ║
# ╚══════════════════════════════════════════════════════════════════════╝

class WZWSU2:
    """
    e = beta,
    h = i sqrt(2(k+2)) dphi + 2 gamma beta,
    f = -i sqrt(2(k+2)) dphi gamma - k dgamma - beta gamma^2,
    T = (h^2/2 + 2 e f)/(2(k + denom_shift))     [notes: denom_shift = 2]
      = -1/2 (dphi)^2 - lam beta dgamma,  lam = k/(k + denom_shift).

    modes: 'analytic' (Wick over Gaussians, default) or 'mc' (full sampling).
    """

    EST = ["hh", "ef", "eT", "hT", "fT", "TT"]

    def __init__(self, k=1, N=100, k_min=1e-3, k_max=1e3, epsilon=0.1,
                 mode="analytic", denom_shift=2, seed=1234):
        self.k, self.N = k, N
        self.k_min, self.k_max, self.epsilon = k_min, k_max, epsilon
        self.mode = mode
        self.denom_shift = denom_shift
        self.seed = seed
        self.sampler = AnnulusSampler(k_min, k_max, epsilon)
        self.exact = ExactStat(k_min, k_max, epsilon)

    # ------------------------------------------------------------------
    def _batch_analytic(self, B, xs, ys, rng):
        k2, lam = self.k + 2, self.k / (self.k + self.denom_shift)
        gh = GhostPair(self.sampler, self.N, B, xs, ys, rng)
        bo = BosonField(self.sampler, self.N, B, xs, ys, rng)
        n_z = xs.shape[0]
        out = cp.zeros((6, n_z), dtype=cp.complex128)

        # <h h>: -2(k+2) pp + 4 * Wick[gamma beta gamma beta]
        hh = -2 * k2 * bo.Abar + 4 * gh.gammabeta_2pt()
        # <e f>: -k C[b,dg] - (C[bb] C[gg](0,0) + 2 C[bg] C[bg](0,0)=0)
        ef = -self.k * gh.bdg - gh.gg * gh.gg0[:, None]
        # <T T>: boson-ghost cross terms have exactly zero mean -> dropped
        TT = 0.25 * bo.dphi2_2pt() + lam ** 2 * gh.betadgamma_2pt()

        out[0] = cp.mean(hh, axis=0)
        out[1] = cp.mean(ef, axis=0)
        # eT, hT, fT vanish identically (odd Gaussian moments): exact zeros
        out[5] = cp.mean(TT, axis=0)
        return out

    # ------------------------------------------------------------------
    def _batch_mc(self, B, xs, ys, rng):
        """Full sampling of a_i, b_i, c_i (optimized version of the original)."""
        N, k2 = self.N, self.k + 2
        q = math.sqrt(2 * k2)
        lamd = 2 * (self.k + self.denom_shift)

        invs = 1.0 / math.sqrt(N)

        # --- ghost sector (its own momenta) ---
        kk = self.sampler.sample((B, N), rng)
        phi = 2 * np.pi * rng.random((B, N))
        a = rng.standard_normal((B, N))
        b = rng.standard_normal((B, N))
        cphi, sphi = cp.cos(phi), cp.sin(phi)
        args = 2.0 * kk[:, :, None] * (cphi[:, :, None] * xs[None, None, :]
                                       - sphi[:, :, None] * ys[None, None, :])
        cos_a, sin_a = cp.cos(args), cp.sin(args)
        W = kk * cp.exp(1j * phi)
        upref = cp.sqrt(2 * kk) * cp.exp(0.5j * phi)

        e_0 = invs * cp.sum(b * upref, axis=1)
        g_0 = invs * cp.sum(a * upref, axis=1)
        dg_0 = 1j * invs * cp.sum(W * b * upref, axis=1)

        au = a[:, :, None] * upref[:, :, None]
        bu = b[:, :, None] * upref[:, :, None]
        g_z = invs * cp.sum(au * cos_a + 1j * bu * sin_a, axis=1)
        e_z = invs * cp.sum(bu * cos_a - 1j * au * sin_a, axis=1)
        dg_z = 1j * invs * cp.sum(W[:, :, None] * (1j * au * sin_a + bu * cos_a), axis=1)
        del args, cos_a, sin_a, au, bu

        # --- boson sector (independent momenta, as in analytic mode) ---
        kb = self.sampler.sample((B, N), rng)
        phib = 2 * np.pi * rng.random((B, N))
        gph = 2 * np.pi * rng.random((B, N))
        c = rng.standard_normal((B, N))
        cphib, sphib = cp.cos(phib), cp.sin(phib)
        argsb = 2.0 * kb[:, :, None] * (cphib[:, :, None] * xs[None, None, :]
                                        - sphib[:, :, None] * ys[None, None, :])
        Wb = kb * cp.exp(1j * phib)
        dp_0 = -invs * cp.sum(Wb * c * cp.sin(gph), axis=1)
        # dphi(z) = -1/sqrt(N) sum c W sin(args + gph)
        sin_zg = (cp.sin(argsb) * cp.cos(gph)[:, :, None]
                  + cp.cos(argsb) * cp.sin(gph)[:, :, None])
        dp_z = -invs * cp.sum(c[:, :, None] * Wb[:, :, None] * sin_zg, axis=1)
        del argsb, sin_zg

        # --- currents ---
        h_0 = 1j * q * dp_0 + 2 * g_0 * e_0
        f_0 = -1j * q * dp_0 * g_0 - self.k * dg_0 - g_0 ** 2 * e_0
        T_0 = (0.5 * h_0 ** 2 + 2 * e_0 * f_0) / lamd
        h_z = 1j * q * dp_z + 2 * g_z * e_z
        f_z = -1j * q * dp_z * g_z - self.k * dg_z - g_z ** 2 * e_z
        T_z = (0.5 * h_z ** 2 + 2 * e_z * f_z) / lamd

        n_z = xs.shape[0]
        out = cp.empty((6, n_z), dtype=cp.complex128)
        out[0] = cp.mean(h_z * h_0[:, None], axis=0)
        out[1] = cp.mean(e_z * f_0[:, None], axis=0)
        out[2] = cp.mean(e_z * T_0[:, None], axis=0)
        out[3] = cp.mean(h_z * T_0[:, None], axis=0)
        out[4] = cp.mean(f_z * T_0[:, None], axis=0)
        out[5] = cp.mean(T_z * T_0[:, None], axis=0)
        return out

    # ------------------------------------------------------------------
    def check_2pt(self, z_points, n_batches=100, batch_size=1024):
        z = np.asarray(z_points, dtype=np.complex128)
        xs = cp.asarray(np.real(z))
        ys = cp.asarray(np.imag(z))
        acc = Welford((6, len(z)))
        seeds = np.random.SeedSequence(self.seed).generate_state(n_batches)
        fn = self._batch_analytic if self.mode == "analytic" else self._batch_mc
        for bi in tqdm(range(n_batches),
                       desc=f"su(2)_{self.k} [{self.mode}] N={self.N}"):
            acc.add(fn(batch_size, xs, ys, _rng(int(seeds[bi]))))
        return acc.result()

    # ------------------------------------------------------------------
    def plot_2pt(self, n_z=60, z_min=1e-1, z_max=1.0,
                 n_batches=100, batch_size=1024, tag=""):
        z_points = np.linspace(np.real(z_min), np.real(z_max), n_z) \
            + 1j * np.linspace(np.imag(z_min), np.imag(z_max), n_z)
        r = np.abs(z_points)
        samples = n_batches * batch_size

        path = (f"{DATA_DIR}/WZW_su2_N={self.N}_k={self.k}_KMIN={self.k_min}"
                f"_KMAX={self.k_max}_samples={samples:.2e}_e={self.epsilon}"
                f"_{self.mode}{tag}_claude.npz")
        mean, err = _load_or_compute(
            path, z_points,
            lambda: self.check_2pt(z_points, n_batches, batch_size))

        ex_hh = self.exact.hh_su2(r, self.N, self.k)
        ex_ef = self.exact.ef_su2(r, self.N, self.k)
        ex_TT = self.exact.TT_su2(r, self.N, self.k, self.denom_shift)

        fig, axes = plt.subplots(2, 3, figsize=(13, 7))
        eps_s = rf"$\epsilon={self.epsilon}$, " if self.epsilon > 0 else ""
        fig.suptitle(
            rf"$\widehat{{\mathfrak{{su}}(2)}}_{{{self.k}}}$ 2pt functions "
            rf"({self.mode} mode, $N={self.N}$, " + eps_s +
            rf"$\Lambda_{{\rm IR}}={self.k_min}$, $\Lambda_{{\rm UV}}={self.k_max}$, "
            f"{n_batches}$\\times${batch_size} samples)", fontsize=13)

        panels = [
            (r"$|\langle h(z)h(0)\rangle|$", 0, np.abs(ex_hh)),
            (r"$|\langle e(z)f(0)\rangle|$", 1, np.abs(ex_ef)),
            (r"$|\langle e(z)T(0)\rangle|$", 2, np.zeros_like(r)),
            (r"$|\langle h(z)T(0)\rangle|$", 3, np.zeros_like(r)),
            (r"$|\langle f(z)T(0)\rangle|$", 4, np.zeros_like(r)),
            (r"$|\langle T(z)T(0)\rangle|$", 5, np.abs(ex_TT)),
        ]
        for ax, (title, idx, exact_curve) in zip(axes.flat, panels):
            ax.errorbar(r, np.abs(mean[idx]), yerr=err[idx], fmt="o", ms=2,
                        color=f"C{idx}", alpha=0.8, label="MC")
            ax.plot(r, exact_curve, lw=1, color="black", label="exact")
            ax.set_xlabel(r"$|z|$")
            ax.set_title(title)
            ax.legend(fontsize=8)
            ax.grid(True, alpha=0.3)
        plt.tight_layout()
        out = (f"WZW_su2_opes_k={self.k}_N={self.N}_UV={self.k_max:g}"
               f"_sample={samples:.0e}_e={self.epsilon}_{self.mode}{tag}_claude.pdf")
        plt.close(fig)
        _savefig(out)
        return mean, err, (ex_hh, ex_ef, ex_TT)


# ╔══════════════════════════════════════════════════════════════════════╗
# ║  Normalized SU(2) random-feature Ward identities and screenings      ║
# ╚══════════════════════════════════════════════════════════════════════╝

class SU2RandomFeatureDynamics:
    """Full-field random-feature tests beyond vacuum two-point functions.

    The older :class:`WZWSU2` deliberately keeps the raw statistical field
    normalization and compares it with regulated Bessel kernels.  Composite
    primary and screening tests are clearer after canonical normalization.
    In the scaling window the raw propagators are

        <dphi dphi> ~ -kappa/z^2,  kappa = pi/(2 Z),
        <beta gamma> ~ g/z,         g = -2 pi i/Z.

    Dividing phi by sqrt(kappa), and beta/gamma by sqrt(-g), gives the usual
    long-root-squared-two Wakimoto convention with
    beta(z) gamma(w) ~ -1/(z-w).  This class samples the actual random Fourier
    fields (not just exact affine data), forms the full SU(2) currents and the
    quantum background-charge stress tensor, and probes a highest-weight
    exponential and the first-kind screening current.
    """

    def __init__(self, k=3, N=512, k_min=1e-3, k_max=1e3,
                 epsilon=0.01, seed=918273, radial_cdf_table=262144):
        self.k = int(k)
        self.N = int(N)
        self.k_min = float(k_min)
        self.k_max = float(k_max)
        self.epsilon = float(epsilon)
        self.seed = int(seed)
        self.radial_cdf_table = int(radial_cdf_table)
        self.sampler = AnnulusSampler(
            k_min, k_max, epsilon, table=self.radial_cdf_table
        )
        self.exact = ExactStat(k_min, k_max, epsilon)
        self.boson_scale = math.sqrt(np.pi / (2.0 * self.exact.Z))
        self.ghost_scale = complex(np.sqrt(2j * np.pi / self.exact.Z))

    def _fields(self, B, points, rng):
        """Sample canonically normalized phi, dphi, d2phi, beta, gamma, dgamma."""
        points = cp.asarray(points, dtype=cp.complex128)
        xs, ys = points.real, points.imag
        P = len(points)
        gamma = cp.zeros((B, P), dtype=cp.complex128)
        beta = cp.zeros((B, P), dtype=cp.complex128)
        dgamma = cp.zeros((B, P), dtype=cp.complex128)
        phi_field = cp.zeros((B, P), dtype=cp.float64)
        dphi = cp.zeros((B, P), dtype=cp.complex128)
        d2phi = cp.zeros((B, P), dtype=cp.complex128)
        inv_sqrt_n = 1.0 / math.sqrt(self.N)

        done = 0
        while done < self.N:
            m = min(64, self.N - done)

            # One first-order bosonic beta-gamma system.
            momentum = self.sampler.sample((B, m), rng)
            angle = 2 * np.pi * rng.random((B, m))
            a = rng.standard_normal((B, m))
            b = rng.standard_normal((B, m))
            c_angle, s_angle = cp.cos(angle), cp.sin(angle)
            args = 2.0 * momentum[:, :, None] * (
                c_angle[:, :, None] * xs[None, None, :]
                - s_angle[:, :, None] * ys[None, None, :]
            )
            cos_args, sin_args = cp.cos(args), cp.sin(args)
            W = momentum * cp.exp(1j * angle)
            prefactor = cp.sqrt(2.0 * momentum) * cp.exp(0.5j * angle)
            au = a[:, :, None] * prefactor[:, :, None]
            bu = b[:, :, None] * prefactor[:, :, None]
            gamma += cp.sum(au * cos_args + 1j * bu * sin_args, axis=1)
            beta += cp.sum(bu * cos_args - 1j * au * sin_args, axis=1)
            dgamma += 1j * cp.sum(
                W[:, :, None] * (1j * au * sin_args + bu * cos_args), axis=1
            )

            # An independent scalar Fourier field.
            momentum_b = self.sampler.sample((B, m), rng)
            angle_b = 2 * np.pi * rng.random((B, m))
            phase_b = 2 * np.pi * rng.random((B, m))
            coefficient = rng.standard_normal((B, m))
            cb, sb = cp.cos(angle_b), cp.sin(angle_b)
            args_b = 2.0 * momentum_b[:, :, None] * (
                cb[:, :, None] * xs[None, None, :]
                - sb[:, :, None] * ys[None, None, :]
            ) + phase_b[:, :, None]
            Wb = momentum_b * cp.exp(1j * angle_b)
            weighted = coefficient[:, :, None]
            phi_field += cp.sum(weighted * cp.cos(args_b), axis=1)
            dphi -= cp.sum(weighted * Wb[:, :, None] * cp.sin(args_b), axis=1)
            d2phi -= cp.sum(weighted * Wb[:, :, None] ** 2 * cp.cos(args_b), axis=1)

            done += m
            del args, cos_args, sin_args, au, bu, args_b, weighted

        ghost_norm = inv_sqrt_n / self.ghost_scale
        boson_norm = inv_sqrt_n / self.boson_scale
        return {
            "gamma": gamma * ghost_norm,
            "beta": beta * ghost_norm,
            "dgamma": dgamma * ghost_norm,
            "phi": phi_field * boson_norm,
            "dphi": dphi * boson_norm,
            "d2phi": d2phi * boson_norm,
        }

    def _operators(self, fields):
        q = math.sqrt(2.0 * (self.k + 2.0))
        Q = 1.0 / q
        beta, gamma = fields["beta"], fields["gamma"]
        dgamma = fields["dgamma"]
        dphi, d2phi = fields["dphi"], fields["d2phi"]
        e = beta
        h = 1j * q * dphi + 2.0 * gamma * beta
        f = -1j * q * dphi * gamma - self.k * dgamma - beta * gamma ** 2
        # Quantum Wakimoto tensor.  This is intentionally not the commuting
        # classical simplification used by the legacy two-point diagnostic.
        T = -0.5 * dphi ** 2 - 1j * Q * d2phi - beta * dgamma
        return {"e": e, "h": h, "f": f, "T": T}

    def _conditional_covariances(self, B, points, rng):
        """Gaussian/phase-integrated covariances for arbitrary insertions.

        Only momenta and their angular directions remain stochastic.  The
        output matrices use blocks (phi,dphi,d2phi) and
        (beta,gamma,dgamma), each of size ``3*len(points)``.
        """
        points = cp.asarray(points, dtype=cp.complex128)
        xs, ys = points.real, points.imag
        P = len(points)
        cbos = cp.zeros((B, 3 * P, 3 * P), dtype=cp.complex128)
        cghost = cp.zeros_like(cbos)

        def block(matrix, a, b, value):
            matrix[:, a * P:(a + 1) * P, b * P:(b + 1) * P] += value

        done = 0
        while done < self.N:
            m = min(64, self.N - done)

            # Scalar: the uniform Fourier phase is integrated exactly.
            kb = self.sampler.sample((B, m), rng)
            ab = 2 * np.pi * rng.random((B, m))
            cab, sab = cp.cos(ab), cp.sin(ab)
            argb = 2.0 * kb[:, :, None] * (
                cab[:, :, None] * xs[None, None, :]
                - sab[:, :, None] * ys[None, None, :]
            )
            c, s = cp.cos(argb), cp.sin(argb)
            W = kb * cp.exp(1j * ab)

            def bouter(power, left, right):
                return cp.einsum("bm,bmp,bmq->bpq", W ** power, left, right,
                                 optimize=True)

            def dcos(power):
                return bouter(power, c, c) + bouter(power, s, s)

            def dsin(power):
                return bouter(power, s, c) - bouter(power, c, s)

            block(cbos, 0, 0, 0.5 * dcos(0))
            block(cbos, 0, 1, 0.5 * dsin(1))
            block(cbos, 1, 0, -0.5 * dsin(1))
            block(cbos, 0, 2, -0.5 * dcos(2))
            block(cbos, 2, 0, -0.5 * dcos(2))
            block(cbos, 1, 1, 0.5 * dcos(2))
            block(cbos, 1, 2, 0.5 * dsin(3))
            block(cbos, 2, 1, -0.5 * dsin(3))
            block(cbos, 2, 2, 0.5 * dcos(4))

            # Ghost: both Gaussian coefficients are integrated by covariance.
            kg = self.sampler.sample((B, m), rng)
            ag = 2 * np.pi * rng.random((B, m))
            cag, sag = cp.cos(ag), cp.sin(ag)
            argg = 2.0 * kg[:, :, None] * (
                cag[:, :, None] * xs[None, None, :]
                - sag[:, :, None] * ys[None, None, :]
            )
            cg, sg = cp.cos(argg), cp.sin(argg)
            Wg = kg * cp.exp(1j * ag)

            def gouter(power, left, right):
                return cp.einsum("bm,bmp,bmq->bpq", Wg ** power, left, right,
                                 optimize=True)

            csum1 = gouter(1, cg, cg) - gouter(1, sg, sg)
            sdiff1 = gouter(1, sg, cg) - gouter(1, cg, sg)
            cdiff2 = gouter(2, cg, cg) + gouter(2, sg, sg)
            ssum2 = gouter(2, sg, cg) + gouter(2, cg, sg)
            csum3 = gouter(3, cg, cg) - gouter(3, sg, sg)
            block(cghost, 0, 0, 2.0 * csum1)       # beta beta
            block(cghost, 1, 1, 2.0 * csum1)       # gamma gamma
            block(cghost, 0, 1, -2j * sdiff1)      # beta gamma
            block(cghost, 1, 0, 2j * sdiff1)       # gamma beta
            block(cghost, 0, 2, 2j * cdiff2)       # beta dgamma
            block(cghost, 2, 0, 2j * cdiff2)       # dgamma beta
            block(cghost, 1, 2, -2.0 * ssum2)      # gamma dgamma
            block(cghost, 2, 1, -2.0 * ssum2)      # dgamma gamma
            block(cghost, 2, 2, -2.0 * csum3)      # dgamma dgamma
            done += m
            del argb, c, s, argg, cg, sg

        cbos /= self.N * self.boson_scale ** 2
        cghost /= self.N * self.ghost_scale ** 2
        return cbos, cghost

    @staticmethod
    def _wick_no_self(covariance, variables):
        """Vectorized Wick moment, forbidding contractions within one :...:."""
        B = covariance.shape[0]
        variables = tuple(variables)
        if not variables:
            return cp.ones(B, dtype=cp.complex128)
        if len(variables) % 2:
            return cp.zeros(B, dtype=cp.complex128)
        first_index, first_group = variables[0]
        total = cp.zeros(B, dtype=cp.complex128)
        for position in range(1, len(variables)):
            second_index, second_group = variables[position]
            if second_group == first_group:
                continue
            remainder = variables[1:position] + variables[position + 1:]
            total += covariance[:, first_index, second_index] \
                * SU2RandomFeatureDynamics._wick_no_self(covariance, remainder)
        return total

    def _operator_terms(self, name, point, group, P):
        """Normal-ordered polynomial terms (coefficient, bosons, ghosts)."""
        q = math.sqrt(2.0 * (self.k + 2.0))
        Q = 1.0 / q
        ph, dp, d2 = point, P + point, 2 * P + point
        be, ga, dg = point, P + point, 2 * P + point
        if name == "e":
            return [(1.0, (), ((be, group),))]
        if name == "h":
            return [(1j * q, ((dp, group),), ()),
                    (2.0, (), ((ga, group), (be, group)))]
        if name == "f":
            return [(-1j * q, ((dp, group),), ((ga, group),)),
                    (-self.k, (), ((dg, group),)),
                    (-1.0, (), ((be, group), (ga, group), (ga, group)))]
        if name == "T":
            return [(-0.5, ((dp, group), (dp, group)), ()),
                    (-1j * Q, ((d2, group),), ()),
                    (-1.0, (), ((be, group), (dg, group)))]
        raise KeyError(name)

    def _polynomial_expectation(self, specifications, cbos, cghost, P):
        term_lists = [self._operator_terms(name, point, group, P)
                      for group, (name, point) in enumerate(specifications)]
        total = cp.zeros(cbos.shape[0], dtype=cp.complex128)
        for chosen in product(*term_lists):
            coefficient = 1.0 + 0.0j
            boson_variables, ghost_variables = (), ()
            for term_coefficient, bosons, ghosts in chosen:
                coefficient *= term_coefficient
                boson_variables += bosons
                ghost_variables += ghosts
            total += coefficient \
                * self._wick_no_self(cbos, boson_variables) \
                * self._wick_no_self(cghost, ghost_variables)
        return total

    def _ratios_from_covariances(self, cbos, cghost, separations,
                                 spectator, spin):
        """Assemble all observables from one or more covariance samples."""
        separations = cp.asarray(separations, dtype=cp.float64)
        m = len(separations)
        P, w, y = m + 2, m, m + 1

        def average(specifications):
            return cp.mean(self._polynomial_expectation(
                specifications, cbos, cghost, P
            ))

        rows = [[] for _ in range(10)]
        central_charge = 3.0 * self.k / (self.k + 2.0)
        ef_spectator = average((("e", w), ("f", y)))
        fe_spectator = average((("f", w), ("e", y)))
        hh_spectator = average((("h", w), ("h", y)))

        # Vertex source l=i*a*(phi_w-phi_y), conditional characteristic and
        # shifted means C l.  Normal ordering removes same-insertion Wick
        # contractions from T and h.
        phi_w, phi_y = w, y

        def vertex_data(charge):
            variance = (cbos[:, phi_w, phi_w] + cbos[:, phi_y, phi_y]
                        - 2.0 * cbos[:, phi_w, phi_y])
            weight = cp.exp(-0.5 * charge ** 2 * variance)
            shift = 1j * charge * (cbos[:, :, phi_w] - cbos[:, :, phi_y])
            return weight, shift

        a_primary = math.sqrt(2.0 / (self.k + 2.0)) * float(spin)
        primary_weight, primary_shift = vertex_data(a_primary)
        primary_denominator = cp.mean(primary_weight)
        a_screen = -math.sqrt(2.0 / (self.k + 2.0))
        screen_weight, screen_shift = vertex_data(a_screen)
        screen_ghost = cghost[:, w, P + y]  # <beta(w) gamma(y)>
        screen_denominator = cp.mean(screen_weight * screen_ghost)

        q = math.sqrt(2.0 * (self.k + 2.0))
        Q = 1.0 / q
        for index, separation in enumerate(separations):
            rows[0].append(separation ** 2 * average((("h", index), ("h", w)))
                           / (2.0 * self.k))
            rows[1].append(separation ** 2 * average((("e", index), ("f", w)))
                           / self.k)
            rows[2].append(separation ** 4 * average((("T", index), ("T", w)))
                           / (central_charge / 2.0))
            rows[3].append(separation * average(
                (("h", index), ("e", w), ("f", y))) / (2.0 * ef_spectator))
            rows[4].append(separation * average(
                (("h", index), ("f", w), ("e", y))) / (-2.0 * fe_spectator))
            rows[5].append(separation * average(
                (("e", index), ("f", w), ("h", y))) / hh_spectator)

            dp, d2 = P + index, 2 * P + index
            # h has no same-point ghost expectation after normal ordering.
            primary_h_value = 1j * q * primary_shift[:, dp]
            primary_T_value = (-0.5 * primary_shift[:, dp] ** 2
                               - 1j * Q * primary_shift[:, d2])
            rows[6].append(separation * cp.mean(
                primary_weight * primary_h_value) / primary_denominator)
            rows[7].append(separation ** 2 * cp.mean(
                primary_weight * primary_T_value) / primary_denominator)

            # Screening Ward identities.  The ghost composite contributions
            # connect only different normal-ordered insertion groups.
            be_z, ga_z, dg_z = index, P + index, 2 * P + index
            ghost_h_pair = 2.0 * (
                cghost[:, ga_z, w] * cghost[:, be_z, P + y]
                + cghost[:, ga_z, P + y] * cghost[:, be_z, w]
            )
            screen_h_value = 1j * q * screen_shift[:, dp] * screen_ghost \
                + ghost_h_pair
            ghost_T_pair = (
                cghost[:, be_z, w] * cghost[:, dg_z, P + y]
                + cghost[:, be_z, P + y] * cghost[:, dg_z, w]
            )
            screen_T_value = ((-0.5 * screen_shift[:, dp] ** 2
                               - 1j * Q * screen_shift[:, d2]) * screen_ghost
                              - ghost_T_pair)
            rows[8].append(separation * cp.mean(
                screen_weight * screen_h_value) / screen_denominator)
            rows[9].append(separation ** 2 * cp.mean(
                screen_weight * screen_T_value) / screen_denominator)

        return cp.asarray(rows)

    def _ideal_cft_ratios(self, separations, spectator, spin):
        """Operator-algebra targets from canonical unregulated propagators."""
        separations = np.asarray(separations, dtype=float)
        points = np.concatenate([separations.astype(complex),
                                 np.asarray([0.0 + 0.0j, complex(spectator)])])
        P = len(points)
        cbos = np.zeros((1, 3 * P, 3 * P), dtype=complex)
        cghost = np.zeros_like(cbos)
        for p in range(P):
            for q in range(P):
                if p == q:
                    continue
                delta = points[p] - points[q]
                cbos[0, p, q] = -np.log(abs(delta))
                cbos[0, P + p, q] = -1.0 / delta
                cbos[0, p, P + q] = 1.0 / delta
                cbos[0, 2 * P + p, q] = 1.0 / delta ** 2
                cbos[0, p, 2 * P + q] = 1.0 / delta ** 2
                cbos[0, P + p, P + q] = -1.0 / delta ** 2
                cbos[0, P + p, 2 * P + q] = -2.0 / delta ** 3
                cbos[0, 2 * P + p, P + q] = 2.0 / delta ** 3
                cbos[0, 2 * P + p, 2 * P + q] = 6.0 / delta ** 4
                cghost[0, p, P + q] = -1.0 / delta
                cghost[0, P + p, q] = 1.0 / delta
                cghost[0, p, 2 * P + q] = -1.0 / delta ** 2
                cghost[0, 2 * P + p, q] = -1.0 / delta ** 2
        return _to_numpy(self._ratios_from_covariances(
            cp.asarray(cbos), cp.asarray(cghost),
            separations, spectator, spin,
        ))

    @staticmethod
    def _fill_projected_pair(cbos, cghost, p, q, P, delta,
                             I1, I2, I4):
        """Fill one angular-projected ordered pair from radial kernels."""
        K1 = I1 / delta
        K2 = I2 / (2.0 * delta ** 2)
        K4 = I4 / (8.0 * delta ** 4)
        cbos[0, P + p, q] = -K1
        cbos[0, p, P + q] = K1
        cbos[0, 2 * P + p, q] = K2
        cbos[0, p, 2 * P + q] = K2
        cbos[0, P + p, P + q] = -K2
        cbos[0, 2 * P + p, 2 * P + q] = K4
        cghost[0, p, P + q] = -K1
        cghost[0, P + p, q] = K1
        cghost[0, p, 2 * P + q] = -K2
        cghost[0, 2 * P + p, q] = -K2

    def _projected_covariance_batch(self, feature_count, separations,
                                    spectator, rng):
        """Measure holomorphic kernels with importance-stratified features.

        The original radial feature law is proportional to
        ``exp(-epsilon*k)/k``.  In the moment ``I_n`` the observable supplies
        ``k**n``.  Sampling instead from

            q_n(k) proportional to k**(n-1) exp(-epsilon*k)

        and retaining the exact normalization is ordinary importance
        sampling of the same Fourier-feature expectation.  It turns the
        ultraviolet-heavy ``x**4 J_4(x)`` estimator into a bounded Bessel
        average and is essential for a useful stress-tensor error bar.
        """
        separations = np.asarray(separations, dtype=float)
        points = np.concatenate([separations.astype(complex),
                                 np.asarray([0.0 + 0.0j, complex(spectator)])])
        P = len(points)
        cbos = cp.zeros((1, 3 * P, 3 * P), dtype=cp.complex128)
        cghost = cp.zeros_like(cbos)
        feature_count = int(feature_count)
        radii = sorted({round(abs(points[p] - points[q]), 14)
                        for p in range(P) for q in range(P) if p != q})
        cache = {radius: {} for radius in radii}
        if self.epsilon <= 0:
            raise ValueError("projected importance sampling requires epsilon > 0")

        # One randomly shifted point per equal-probability stratum.  Integer
        # gamma shapes give the inverse CDF directly on CPU and CUDA.
        for order in (1, 2, 4):
            offset = rng.random()
            u = (cp.arange(feature_count, dtype=cp.float64) + offset) / feature_count
            p_lo = gpu_special.gammainc(order, self.epsilon * self.k_min) \
                if HAS_CUPY else gammainc(order, self.epsilon * self.k_min)
            p_hi = gpu_special.gammainc(order, self.epsilon * self.k_max) \
                if HAS_CUPY else gammainc(order, self.epsilon * self.k_max)
            probability = p_lo + u * (p_hi - p_lo)
            if HAS_CUPY:
                radial = gpu_special.gammaincinv(order, probability) / self.epsilon
            else:
                radial = gammaincinv(order, probability) / self.epsilon
            normalization = (math.gamma(order) / self.epsilon ** order
                             * float(_to_numpy(p_hi - p_lo)))
            for radius in radii:
                x = 2.0 * radius * radial
                if HAS_CUPY:
                    J0 = gpu_special.j0(x)
                    J1 = gpu_special.j1(x)
                else:
                    J0 = jv(0, x)
                    J1 = jv(1, x)
                if order == 1:
                    Jn = J1
                else:
                    J2 = 2.0 * J1 / x - J0
                    if order == 2:
                        Jn = J2
                    else:
                        J3 = 4.0 * J2 / x - J1
                        Jn = 6.0 * J3 / x - J2
                cache[radius][order] = (
                    normalization * (2.0 * radius) ** order * cp.mean(Jn)
                )
            del u, probability, radial

        for p in range(P):
            for q in range(P):
                if p == q:
                    continue
                delta = points[p] - points[q]
                radius = round(abs(delta), 14)
                self._fill_projected_pair(
                    cbos, cghost, p, q, P, delta,
                    *(cache[radius][order] for order in (1, 2, 4))
                )
        return cbos[0], cghost[0]

    def _finite_regulated_moments(self, radii, quadrature_order=24):
        """Independent finite-cutoff Gauss--Legendre targets for I1/I2/I4.

        Splitting the Bessel argument into intervals of length pi avoids the
        cancellation warnings produced by one very long adaptive integral.
        The target calculation shares neither samples nor inverse-CDF code
        with the stochastic estimator.
        """
        nodes, weights = np.polynomial.legendre.leggauss(quadrature_order)
        result = np.empty((3, len(np.atleast_1d(radii))), dtype=float)
        for column, radius in enumerate(np.atleast_1d(radii).astype(float)):
            lower = 2.0 * radius * self.k_min
            upper = 2.0 * radius * self.k_max
            decay = self.epsilon / (2.0 * radius)
            edges = np.arange(lower, upper, np.pi)
            if len(edges) == 0 or edges[0] != lower:
                edges = np.concatenate([[lower], edges])
            if edges[-1] < upper:
                edges = np.concatenate([edges, [upper]])
            left, right = edges[:-1], edges[1:]
            midpoint = 0.5 * (left + right)
            halfwidth = 0.5 * (right - left)
            x = midpoint[:, None] + halfwidth[:, None] * nodes[None, :]
            quadrature_weights = halfwidth[:, None] * weights[None, :]
            exponential = np.exp(-decay * x)
            for row, order in enumerate((1, 2, 4)):
                result[row, column] = np.sum(
                    quadrature_weights * x ** (order - 1)
                    * jv(order, x) * exponential
                )
        return result

    def _exact_regulated_ratios(self, separations, spectator, spin):
        """Exact Bessel-integral target for the angular-projected estimator."""
        separations = np.asarray(separations, dtype=float)
        points = np.concatenate([separations.astype(complex),
                                 np.asarray([0.0 + 0.0j, complex(spectator)])])
        P = len(points)
        cbos = np.zeros((1, 3 * P, 3 * P), dtype=complex)
        cghost = np.zeros_like(cbos)
        radii = sorted({round(abs(points[p] - points[q]), 14)
                        for p in range(P) for q in range(P) if p != q})
        moments = self._finite_regulated_moments(radii)
        cache = {radius: tuple(moments[:, index])
                 for index, radius in enumerate(radii)}
        for p in range(P):
            for q in range(P):
                if p == q:
                    continue
                delta = points[p] - points[q]
                radius = round(abs(delta), 14)
                self._fill_projected_pair(
                    cbos, cghost, p, q, P, delta, *cache[radius]
                )
        return _to_numpy(self._ratios_from_covariances(
            cp.asarray(cbos), cp.asarray(cghost),
            separations, spectator, spin,
        ))

    def _batch_covariance_mean(self, B, separations, spectator, rng):
        separations = cp.asarray(separations, dtype=cp.float64)
        points = cp.concatenate([
            separations.astype(cp.complex128),
            cp.asarray([0.0 + 0.0j, complex(spectator)], dtype=cp.complex128),
        ])
        cbos, cghost = self._conditional_covariances(B, points, rng)
        return cp.mean(cbos, axis=0), cp.mean(cghost, axis=0)

    def _batch_ratios_analytic(self, B, separations, spectator, spin, rng):
        """Finite-width conditional-Wick observables."""
        separations = cp.asarray(separations, dtype=cp.float64)
        points = cp.concatenate([
            separations.astype(cp.complex128),
            cp.asarray([0.0 + 0.0j, complex(spectator)], dtype=cp.complex128),
        ])
        cbos, cghost = self._conditional_covariances(B, points, rng)
        return self._ratios_from_covariances(
            cbos, cghost, separations, spectator, spin
        )

    def _batch_ratios(self, B, separations, spectator, spin, rng):
        separations = cp.asarray(separations, dtype=cp.float64)
        m = len(separations)
        points = cp.concatenate([
            separations.astype(cp.complex128),
            cp.asarray([0.0 + 0.0j, complex(spectator)], dtype=cp.complex128),
        ])
        fields = self._fields(B, points, rng)
        operators = self._operators(fields)
        e, h, f, T = (operators[name] for name in ("e", "h", "f", "T"))
        beta, gamma, phi_field = fields["beta"], fields["gamma"], fields["phi"]
        w, y = m, m + 1

        def mean(value):
            return cp.mean(value, axis=0)

        # Current two-point normalizations and three-point OPE/Ward ratios.
        hh = separations ** 2 * mean(h[:, :m] * h[:, w, None]) / (2.0 * self.k)
        ef = separations ** 2 * mean(e[:, :m] * f[:, w, None]) / self.k
        central_charge = 3.0 * self.k / (self.k + 2.0)
        tt = separations ** 4 * mean(T[:, :m] * T[:, w, None]) / (central_charge / 2.0)

        ef_spectator = mean(e[:, w] * f[:, y])
        fe_spectator = mean(f[:, w] * e[:, y])
        hh_spectator = mean(h[:, w] * h[:, y])
        h_e = separations * mean(h[:, :m] * e[:, w, None] * f[:, y, None]) \
            / (2.0 * ef_spectator)
        h_f = separations * mean(h[:, :m] * f[:, w, None] * e[:, y, None]) \
            / (-2.0 * fe_spectator)
        e_f = separations * mean(e[:, :m] * f[:, w, None] * h[:, y, None]) \
            / hh_spectator

        # Highest-weight exponential.  Opposite spectator charge keeps the
        # finite random field neutral; the local Ward coefficient is
        # independent of this infrared completion.
        a_primary = math.sqrt(2.0 / (self.k + 2.0)) * float(spin)
        vv = cp.exp(1j * a_primary * (phi_field[:, w] - phi_field[:, y]))
        vv_mean = mean(vv)
        primary_h = separations * mean(h[:, :m] * vv[:, None]) / vv_mean
        primary_T = separations ** 2 * mean(T[:, :m] * vv[:, None]) / vv_mean

        # First-kind screening S=beta exp(i a_s phi), with a_s=2Q.  Pair it
        # with gamma exp(-i a_s phi) only to make a non-zero two-point probe.
        a_screen = -math.sqrt(2.0 / (self.k + 2.0))
        screen_pair = (beta[:, w] * gamma[:, y]
                       * cp.exp(1j * a_screen
                                * (phi_field[:, w] - phi_field[:, y])))
        screen_mean = mean(screen_pair)
        screen_h = separations * mean(h[:, :m] * screen_pair[:, None]) / screen_mean
        screen_T = separations ** 2 * mean(T[:, :m] * screen_pair[:, None]) / screen_mean

        return cp.stack([
            hh, ef, tt, h_e, h_f, e_f,
            primary_h, primary_T, screen_h, screen_T,
        ])

    def run(self, separations=None, spectator=-2.0, spin=1.0,
            n_batches=32, batch_size=8192, estimator="analytic"):
        """Run the high-statistics test and return means, errors, and batches."""
        if separations is None:
            separations = np.geomspace(2.5e-1, 6.0e-1, 6)
        separations = np.asarray(separations, dtype=float)
        batch_values = []
        covariance_boson_batches = []
        covariance_ghost_batches = []
        seeds = np.random.SeedSequence(self.seed).generate_state(int(n_batches))
        for seed in tqdm(seeds, desc=(f"SU(2)_{self.k} RF dynamics "
                                     f"N={self.N}, B={batch_size}")):
            if estimator == "analytic":
                batch = self._batch_ratios_analytic(
                    int(batch_size), separations, spectator, spin, _rng(int(seed))
                )
            elif estimator == "factorized":
                cbos, cghost = self._batch_covariance_mean(
                    int(batch_size), separations, spectator, _rng(int(seed))
                )
                covariance_boson_batches.append(_to_numpy(cbos))
                covariance_ghost_batches.append(_to_numpy(cghost))
                continue
            elif estimator == "projected":
                cbos, cghost = self._projected_covariance_batch(
                    int(batch_size), separations, spectator, _rng(int(seed))
                )
                covariance_boson_batches.append(_to_numpy(cbos))
                covariance_ghost_batches.append(_to_numpy(cghost))
                continue
            elif estimator == "mc":
                batch = self._batch_ratios(
                    int(batch_size), separations, spectator, spin, _rng(int(seed))
                )
            else:
                raise ValueError(
                    "estimator must be 'projected', 'factorized', 'analytic', or 'mc'"
                )
            batch_values.append(_to_numpy(batch))
        if estimator in ("factorized", "projected"):
            covariance_boson_batches = np.asarray(covariance_boson_batches)
            covariance_ghost_batches = np.asarray(covariance_ghost_batches)
            cbos_mean = covariance_boson_batches.mean(axis=0, keepdims=True)
            cghost_mean = covariance_ghost_batches.mean(axis=0, keepdims=True)
            mean = _to_numpy(self._ratios_from_covariances(
                cp.asarray(cbos_mean), cp.asarray(cghost_mean),
                separations, spectator, spin,
            ))
            # Delete-one-batch jackknife: nonlinear ratios are formed only
            # after pooling, never averaged from noise-dominated denominators.
            jackknife = []
            if len(covariance_boson_batches) > 1:
                sum_b = covariance_boson_batches.sum(axis=0)
                sum_g = covariance_ghost_batches.sum(axis=0)
                for index in range(len(covariance_boson_batches)):
                    cb = (sum_b - covariance_boson_batches[index]) \
                        / (len(covariance_boson_batches) - 1)
                    cg = (sum_g - covariance_ghost_batches[index]) \
                        / (len(covariance_ghost_batches) - 1)
                    jackknife.append(_to_numpy(self._ratios_from_covariances(
                        cp.asarray(cb[None, ...]), cp.asarray(cg[None, ...]),
                        separations, spectator, spin,
                    )))
            batches = np.asarray(jackknife) if jackknife else mean[None, ...]
            jackknife_center = batches.mean(axis=0)
            err = np.sqrt((len(batches) - 1) / len(batches)
                          * np.sum(np.abs(batches - jackknife_center[None, ...]) ** 2,
                                   axis=0)) if len(batches) > 1 else np.zeros_like(mean.real)
        else:
            batches = np.asarray(batch_values)
            mean = batches.mean(axis=0)
            err = np.sqrt(np.sum(np.abs(batches - mean[None, ...]) ** 2, axis=0)
                          / (max(len(batches) - 1, 1) * len(batches)))
        names = np.asarray([
            "hh_2pt", "ef_2pt", "TT_2pt", "h_e_Ward", "h_f_Ward",
            "e_f_Ward", "primary_h_charge", "primary_T_weight",
            "screen_h_charge", "screen_T_weight",
        ])
        # Exact regulated infinite-width targets for vacuum two-point data.
        I1, I2, I4 = self._finite_regulated_moments(separations)
        kernel = I2 / 2.0
        q_squared = 2.0 * (self.k + 2.0)
        central_charge = 3.0 * self.k / (self.k + 2.0)
        target_hh = ((self.k + 2.0) * I2 - 4.0 * I1 ** 2) / (2.0 * self.k)
        target_ef = kernel
        target_TT = (1.5 * kernel ** 2
                     - I4 / (16.0 * (self.k + 2.0))) / (central_charge / 2.0)

        # Finite-spectator current, primary, and screening targets are built
        # from ideal CFT propagators through the identical Wick/operator code.
        regulated_targets = self._exact_regulated_ratios(
            separations, spectator, spin
        ).real
        targets = np.vstack([
            target_hh, target_ef, target_TT,
            regulated_targets[3], regulated_targets[4], regulated_targets[5],
            regulated_targets[6], regulated_targets[7],
            regulated_targets[8], regulated_targets[9],
        ])
        result = {
            "names": names, "targets": targets,
            "separations": separations, "spectator": float(spectator),
            "spin": float(spin), "mean": mean, "err": err, "batches": batches,
            "network_count": int(n_batches) * int(batch_size),
            "feature_draw_count_per_field": (
                int(n_batches) * int(batch_size)
                if estimator == "projected"
                else int(n_batches) * int(batch_size) * self.N
            ),
            "total_projected_radial_draws": (
                3 * int(n_batches) * int(batch_size)
                if estimator == "projected" else 0
            ),
            "n_batches": int(n_batches), "batch_size": int(batch_size),
            "N": self.N, "k": self.k, "k_min": self.k_min,
            "k_max": self.k_max, "epsilon": self.epsilon,
            "radial_cdf_table": self.radial_cdf_table,
            "estimator": estimator,
            "boson_scale": self.boson_scale, "ghost_scale": self.ghost_scale,
        }
        if estimator in ("factorized", "projected"):
            result["covariance_boson_batches"] = covariance_boson_batches
            result["covariance_ghost_batches"] = covariance_ghost_batches
        return result


def run_random_feature_level_rank(output_root=".", N=128, n_batches=100,
                                  batch_size=1_000_000, epsilon=0.03,
                                  estimator="projected"):
    """GPU-batched SU(2)_3 current/primary/screening convergence benchmark."""
    output_root = os.fspath(output_root)
    model = SU2RandomFeatureDynamics(k=3, N=N, epsilon=epsilon)
    result = model.run(n_batches=n_batches, batch_size=batch_size,
                       estimator=estimator)
    data_dir = os.path.join(output_root, "data", "level_rank")
    fig_dir = os.path.join(output_root, "figures", "level_rank")
    os.makedirs(data_dir, exist_ok=True)
    os.makedirs(fig_dir, exist_ok=True)
    stem = (f"random_feature_su2_3_{estimator}_N={N}_"
            f"features={result['feature_draw_count_per_field']:.0e}")
    np.savez_compressed(
        os.path.join(data_dir, stem + ".npz"),
        **{key: value for key, value in result.items()
           if isinstance(value, (np.ndarray, int, float, complex))},
    )

    pull = np.divide(
        np.abs(result["mean"].real - result["targets"]), result["err"],
        out=np.full_like(result["err"], np.inf), where=result["err"] > 0,
    )
    summary_path = os.path.join(data_dir, stem + ".json")
    summary = {
        "model": "canonical random-feature Wakimoto SU(2)_3",
        "estimator": estimator,
        "feature_draws_per_radial_moment": int(result["feature_draw_count_per_field"]),
        "total_projected_radial_draws": int(result["total_projected_radial_draws"]),
        "n_batches": int(result["n_batches"]),
        "batch_size": int(result["batch_size"]),
        "epsilon": float(result["epsilon"]),
        "k_min": float(result["k_min"]),
        "k_max": float(result["k_max"]),
        "separations": result["separations"].tolist(),
        "observables": {},
        "validation": {
            "criterion": "all real-part residuals below five jackknife standard errors",
            "max_pull": float(np.max(pull)),
            "passed": bool(np.all(np.isfinite(pull)) and np.max(pull) < 5.0),
        },
    }
    for index, name in enumerate(result["names"]):
        summary["observables"][str(name)] = {
            "target": result["targets"][index].tolist(),
            "measured_real": result["mean"][index].real.tolist(),
            "measured_imag": result["mean"][index].imag.tolist(),
            "jackknife_error": result["err"][index].tolist(),
            "pull": pull[index].tolist(),
            "max_pull": float(np.max(pull[index])),
        }
    with open(summary_path, "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)

    x = result["separations"]
    mean, err, targets = result["mean"], result["err"], result["targets"]
    names = result["names"]
    fig, axes = plt.subplots(2, 5, figsize=(18, 7.2), sharex=True)
    for index, ax in enumerate(axes.flat):
        ax.errorbar(x, mean[index].real, yerr=err[index], fmt="o-", ms=3,
                    lw=1, label="RF real part")
        ax.plot(x, mean[index].imag, "s--", ms=2.5, lw=0.8,
                label="RF imaginary part")
        ax.plot(x, targets[index], color="black", ls="--", lw=1,
                label="regulated WZW target")
        ax.set_xscale("log")
        ax.set_title(str(names[index]).replace("_", " "), fontsize=10)
        ax.grid(True, alpha=0.3)
        if index >= 5:
            ax.set_xlabel(r"OPE separation $s$")
        if index in (0, 5):
            ax.set_ylabel("normalized OPE coefficient")
    axes.flat[0].legend(fontsize=7)
    fig.suptitle(
        rf"Canonical random-feature $SU(2)_3$ dynamics ({estimator}): "
        rf"{result['feature_draw_count_per_field']:,} features per radial moment"
    )
    fig.tight_layout()
    pdf = os.path.join(fig_dir, stem + ".pdf")
    jpg = os.path.join(fig_dir, stem + ".jpg")
    fig.savefig(pdf, bbox_inches="tight")
    fig.savefig(jpg, dpi=300, bbox_inches="tight")
    plt.close(fig)

    convergence_files = {}
    if estimator in ("factorized", "projected"):
        available = len(result["covariance_boson_batches"])
        requested_prefixes = np.asarray([1, 2, 5, 10, 20, 50, 100])
        prefixes = requested_prefixes[requested_prefixes <= available]
        if prefixes[-1] != available:
            prefixes = np.concatenate([prefixes, [available]])
        convergence_mean = []
        for prefix in prefixes:
            cb = result["covariance_boson_batches"][:prefix].mean(
                axis=0, keepdims=True
            )
            cg = result["covariance_ghost_batches"][:prefix].mean(
                axis=0, keepdims=True
            )
            convergence_mean.append(_to_numpy(model._ratios_from_covariances(
                cp.asarray(cb), cp.asarray(cg),
                result["separations"], result["spectator"], result["spin"],
            )))
        convergence_mean = np.asarray(convergence_mean)
        target_scale = np.maximum(
            np.max(np.abs(result["targets"]), axis=1), 1e-12
        )
        convergence_residual = np.max(
            np.abs(convergence_mean.real - result["targets"][None, ...]), axis=2
        ) / target_scale[None, :]
        convergence_features = prefixes * int(result["batch_size"])
        convergence_stem = stem + "_convergence"
        convergence_data = os.path.join(data_dir, convergence_stem + ".npz")
        np.savez_compressed(
            convergence_data,
            feature_draws_per_radial_moment=convergence_features,
            prefixes=prefixes,
            names=result["names"],
            mean=convergence_mean,
            targets=result["targets"],
            max_relative_residual=convergence_residual,
        )
        convergence_figure, convergence_axis = plt.subplots(figsize=(9, 6))
        for index, name in enumerate(result["names"]):
            convergence_axis.plot(
                convergence_features, convergence_residual[:, index], "o-",
                ms=3, lw=1, label=str(name).replace("_", " "),
            )
        convergence_axis.set_xscale("log")
        convergence_axis.set_yscale("log")
        convergence_axis.set_xlabel("features per radial moment")
        convergence_axis.set_ylabel("maximum relative residual over separations")
        convergence_axis.grid(True, which="both", alpha=0.3)
        convergence_axis.legend(ncol=2, fontsize=8)
        convergence_axis.set_title(
            r"Importance-stratified random-feature convergence for $SU(2)_3$"
        )
        convergence_figure.tight_layout()
        convergence_pdf = os.path.join(fig_dir, convergence_stem + ".pdf")
        convergence_jpg = os.path.join(fig_dir, convergence_stem + ".jpg")
        convergence_figure.savefig(convergence_pdf, bbox_inches="tight")
        convergence_figure.savefig(convergence_jpg, dpi=300, bbox_inches="tight")
        plt.close(convergence_figure)
        convergence_files = {
            "convergence_data": convergence_data,
            "convergence_pdf": convergence_pdf,
            "convergence_jpg": convergence_jpg,
        }
        summary["convergence"] = {
            "feature_draws_per_radial_moment": convergence_features.tolist(),
            "max_relative_residual_by_observable": {
                str(name): convergence_residual[:, index].tolist()
                for index, name in enumerate(result["names"])
            },
        }

    summary["artifacts"] = {
        "npz": os.path.join(data_dir, stem + ".npz"),
        "figure_pdf": pdf,
        "figure_jpg": jpg,
        **convergence_files,
    }
    with open(summary_path, "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    result["files"] = {"data": os.path.join(data_dir, stem + ".npz"),
                       "summary": summary_path,
                       "pdf": pdf, "jpg": jpg, **convergence_files}
    result["pull"] = pull
    result["validation_passed"] = summary["validation"]["passed"]
    print(f"  max standardized residual: {np.max(pull):.2f}")
    print(f"  saved {summary_path}")
    print(f"  saved {pdf}")
    print(f"  saved {jpg}")
    return result


# ╔══════════════════════════════════════════════════════════════════════╗
# ║  Simple Lie algebras: root systems                                   ║
# ╚══════════════════════════════════════════════════════════════════════╝

class SimpleLieAlgebra:
    """Root data in an orthonormal basis of the root span, normalized so the
    highest root has (theta, theta) = 2."""

    def __init__(self, family, n):
        self.family, self.n = family, n
        simple, positive = self._build(family, n)
        # orthonormal basis of the span
        M = np.array(simple, dtype=float)
        u, s, vt = np.linalg.svd(M, full_matrices=False)
        basis = vt[s > 1e-10]                        # (rank, dim_embed)
        self.rank = basis.shape[0]
        self.simple = np.array([basis @ a for a in simple])
        self.positive = np.array([basis @ a for a in positive])
        # normalize (theta, theta) = 2
        lmax2 = max(np.dot(b, b) for b in self.positive)
        scale = math.sqrt(2.0 / lmax2)
        self.simple *= scale
        self.positive *= scale
        # coroots of simple roots
        self.simple_covee = np.array([2 * a / np.dot(a, a) for a in self.simple])
        self.rho = 0.5 * self.positive.sum(axis=0)
        # dual Coxeter number:  sum_{beta>0} beta_i beta_j = h_vee delta_ij
        Smat = self.positive.T @ self.positive
        self.h_vee = float(np.trace(Smat) / self.rank)
        assert np.allclose(Smat, self.h_vee * np.eye(self.rank), atol=1e-8), \
            f"root-sum identity failed for {family}{n}"
        self.dim = self.rank + 2 * len(self.positive)
        # Freudenthal-de Vries self-check
        assert abs(np.dot(self.rho, self.rho) - self.h_vee * self.dim / 12) < 1e-8

    @staticmethod
    def _build(family, n):
        e = lambda i, d: np.eye(d)[i]
        if family == "A":
            d = n + 1
            simple = [e(i, d) - e(i + 1, d) for i in range(n)]
            pos = [e(i, d) - e(j, d) for i in range(d) for j in range(i + 1, d)]
        elif family == "B":
            d = n
            simple = [e(i, d) - e(i + 1, d) for i in range(n - 1)] + [e(n - 1, d)]
            pos = ([e(i, d) - e(j, d) for i in range(d) for j in range(i + 1, d)]
                   + [e(i, d) + e(j, d) for i in range(d) for j in range(i + 1, d)]
                   + [e(i, d) for i in range(d)])
        elif family == "C":
            d = n
            simple = [e(i, d) - e(i + 1, d) for i in range(n - 1)] + [2 * e(n - 1, d)]
            pos = ([e(i, d) - e(j, d) for i in range(d) for j in range(i + 1, d)]
                   + [e(i, d) + e(j, d) for i in range(d) for j in range(i + 1, d)]
                   + [2 * e(i, d) for i in range(d)])
        elif family == "D":
            d = n
            simple = [e(i, d) - e(i + 1, d) for i in range(n - 1)] \
                + [e(n - 2, d) + e(n - 1, d)]
            pos = ([e(i, d) - e(j, d) for i in range(d) for j in range(i + 1, d)]
                   + [e(i, d) + e(j, d) for i in range(d) for j in range(i + 1, d)])
        elif family == "G":
            # G2 in 3d hyperplane
            simple = [np.array([1., -1., 0.]), np.array([-2., 1., 1.])]
            pos_raw = [(1, -1, 0), (-2, 1, 1), (-1, 0, 1), (0, -1, 1),
                       (1, -2, 1), (-1, -1, 2)]
            pos = [np.array(p, dtype=float) for p in pos_raw]
        elif family == "F":
            d = 4
            pos = ([e(i, d) - e(j, d) for i in range(d) for j in range(i + 1, d)]
                   + [e(i, d) + e(j, d) for i in range(d) for j in range(i + 1, d)]
                   + [e(i, d) for i in range(d)])
            half = []
            for s1 in (1, -1):
                for s2 in (1, -1):
                    for s3 in (1, -1):
                        v = 0.5 * np.array([1., s1, s2, s3])
                        if v @ np.array([1, 0, 0, 0]) > 0:
                            half.append(v)
            pos += half
            simple = [e(1, d) - e(2, d), e(2, d) - e(3, d), e(3, d),
                      0.5 * (e(0, d) - e(1, d) - e(2, d) - e(3, d))]
            # keep positivity wrt this simple system
            pos = SimpleLieAlgebra._filter_positive(pos, simple)
        elif family == "E":
            if n not in (6, 7, 8):
                raise ValueError("E family is implemented only for E6, E7, E8")
            # Bourbaki topology with the trivalent node at alpha_4:
            # alpha_1-alpha_3-alpha_4-alpha_5-...-alpha_n and alpha_2-alpha_4.
            cartan = 2 * np.eye(n, dtype=int)
            edges = [(0, 2), (2, 3), (1, 3)] \
                + [(i, i + 1) for i in range(3, n - 1)]
            for i, j in edges:
                cartan[i, j] = cartan[j, i] = -1
            # Rows of the Cholesky factor have Gram matrix equal to Cartan.
            simple = list(np.linalg.cholesky(cartan.astype(float)))
            # Generate the finite root system as Weyl-reflection closure in
            # the simple-root coefficient basis.  For simply-laced E_n,
            # s_i(c) = c - <sum_j c_j alpha_j, alpha_i^vee> e_i.
            seeds = [tuple(int(i == j) for i in range(n))
                     for j in range(n)]
            seeds += [tuple(-x for x in root) for root in seeds]
            seen = set(seeds)
            queue = list(seeds)
            while queue:
                coeff = np.asarray(queue.pop(), dtype=int)
                for i in range(n):
                    pairing = int(coeff @ cartan[:, i])
                    reflected = coeff.copy()
                    reflected[i] -= pairing
                    key = tuple(int(x) for x in reflected)
                    if key not in seen:
                        seen.add(key)
                        queue.append(key)
            positive_coeff = [np.asarray(c, dtype=float) for c in seen
                              if all(x >= 0 for x in c) and any(x > 0 for x in c)]
            pos = [coeff @ np.asarray(simple) for coeff in positive_coeff]
        else:
            raise ValueError(f"family {family} not implemented")
        if family in ("A", "B", "C", "D", "G"):
            pos = SimpleLieAlgebra._filter_positive(pos, simple)
        return simple, pos

    @staticmethod
    def _filter_positive(roots, simple):
        """Keep the orientation with positive expansion on simple roots."""
        S = np.array(simple, dtype=float).T
        out = []
        for b in roots:
            coef, *_ = np.linalg.lstsq(S, np.asarray(b, float), rcond=None)
            if coef.sum() > 0:
                out.append(np.asarray(b, float))
            else:
                out.append(-np.asarray(b, float))
        # dedupe
        uniq = []
        for b in out:
            if not any(np.allclose(b, u) for u in uniq):
                uniq.append(b)
        return uniq

    # exact CFT data ----------------------------------------------------
    def c_sugawara(self, k):
        return k * self.dim / (k + self.h_vee)

    def label(self):
        names = {"A": f"su({self.n + 1})", "B": f"so({2 * self.n + 1})",
                  "C": f"sp({self.n})", "D": f"so({2 * self.n})",
                  "E": f"E{self.n}", "G": "G2", "F": "F4"}
        return names[self.family]


# ╔══════════════════════════════════════════════════════════════════════╗
# ║  General-g Wakimoto machine                                          ║
# ╚══════════════════════════════════════════════════════════════════════╝

class WakimotoModel:
    """rank(g) bosons + one ghost pair per positive root, all with
    independent momenta.  Analytic (Wick) estimation throughout.

    Measured objects
    ----------------
    * Cartan current matrix  E[H^a(z) H^b(0)]  (a,b simple-root labels);
    * sector stress-tensor correlators:
        C_bb = E[T_b(z) T_b(0)],  T_b = -1/2 sum_j (dphi_j)^2
        C_gg = E[T_g(z) T_g(0)],  T_g = sum_alpha beta_alpha dgamma^alpha
        C_dd = E[T_d(z) T_d(0)],  T_d = i a_rho (rho_hat . d2phi)
      from which the central charge is reconstructed per sector.
    """

    def __init__(self, algebra: SimpleLieAlgebra, k=1, N=100,
                 k_min=1e-3, k_max=1e3, epsilon=0.1, seed=1234):
        self.g, self.k, self.N = algebra, k, N
        self.k_min, self.k_max, self.epsilon = k_min, k_max, epsilon
        self.seed = seed
        self.sampler = AnnulusSampler(k_min, k_max, epsilon)
        self.exact = ExactStat(k_min, k_max, epsilon)
        self.a_rho2 = float(np.dot(algebra.rho, algebra.rho)) / (k + algebra.h_vee)
        # rho direction in the orthonormal boson basis
        nrho = np.linalg.norm(algebra.rho)
        self.rho_hat = algebra.rho / nrho if nrho > 0 else algebra.rho

    # ------------------------------------------------------------------
    def _batch(self, B, xs, ys, rng):
        """Returns stacked estimators:
        [0 : r_s^2)                cartan matrix (row-major, simple roots)
        [r_s^2 + 0]                C_bb
        [r_s^2 + 1]                C_gg
        [r_s^2 + 2]                C_dd
        [r_s^2 + 3]                C_TT full T = T_b + T_g + T_d
        """
        g = self.g
        r, P = g.rank, len(g.positive)
        rs = len(g.simple)
        n_z = xs.shape[0]
        kh = self.k + g.h_vee

        bosons = [BosonField(self.sampler, self.N, B, xs, ys, rng)
                  for _ in range(r)]
        # ghost-pair covariances (loop to bound memory)
        ghosts = [GhostPair(self.sampler, self.N, B, xs, ys, rng)
                  for _ in range(P)]

        # -- Cartan matrix ------------------------------------------------
        # H^a = i sqrt(k+hv) sum_j (av_a)_j dphi_j + sum_beta (beta,av_a) g^b b_b
        av = g.simple_covee                                   # (rs, r)
        bcoef = g.positive @ av.T                             # (P, rs)
        cart = cp.zeros((rs, rs, n_z), dtype=cp.complex128)

        # boson part: -(k+hv) sum_j av_a_j av_b_j pp_j  (gamma-averaged)
        for j, bo in enumerate(bosons):
            m = cp.mean(bo.Abar, axis=0)
            for a in range(rs):
                for b in range(a, rs):
                    cart[a, b] += -kh * av[a, j] * av[b, j] * m
        # ghost part: same-pair Wick + cross-pair product of (zero) means;
        # coincident E[gamma beta] vanishes identically so cross-pair = 0.
        for p, gh in enumerate(ghosts):
            m = cp.mean(gh.gammabeta_2pt(), axis=0)
            for a in range(rs):
                for b in range(a, rs):
                    cart[a, b] += bcoef[p, a] * bcoef[p, b] * m
        for a in range(rs):
            for b in range(a):
                cart[a, b] = cart[b, a]

        # -- stress-tensor sectors -----------------------------------------
        # (all cross-sector and coincident-mean terms with exactly-zero
        #  expectation dropped; see GhostPair/BosonField docstrings)
        C_bb = sum(0.25 * bo.dphi2_2pt() for bo in bosons)
        C_gg = sum(gh.betadgamma_2pt() for gh in ghosts)
        # T_d = i a_rho sum_j n_j d2phi_j  ->  C_dd = -a^2 sum_j n_j^2 qq_j
        C_dd = -self.a_rho2 * sum(self.rho_hat[j] ** 2 * bosons[j].qq
                                  for j in range(r))
        C_TT = C_bb + C_gg + C_dd

        out = cp.zeros((rs * rs + 4, n_z), dtype=cp.complex128)
        out[:rs * rs] = cart.reshape(rs * rs, n_z)
        out[rs * rs + 0] = cp.mean(C_bb, axis=0)
        out[rs * rs + 1] = cp.mean(C_gg, axis=0)
        out[rs * rs + 2] = cp.mean(C_dd, axis=0)
        out[rs * rs + 3] = cp.mean(C_TT, axis=0)
        return out

    # ------------------------------------------------------------------
    def check(self, z_points, n_batches=100, batch_size=512):
        z = np.asarray(z_points, dtype=np.complex128)
        xs, ys = cp.asarray(np.real(z)), cp.asarray(np.imag(z))
        rs = len(self.g.simple)
        acc = Welford((rs * rs + 4, len(z)))
        store = np.empty((n_batches, rs * rs + 4, len(z)), dtype=np.complex128)
        seeds = np.random.SeedSequence(self.seed).generate_state(n_batches)
        for bi in tqdm(range(n_batches),
                       desc=f"{self.g.label()}_k={self.k} N={self.N}"):
            batch = self._batch(batch_size, xs, ys, _rng(int(seeds[bi])))
            acc.add(batch)
            store[bi] = _to_numpy(batch)
        mean, err = acc.result()
        return mean, err, store

    # ------------------------------------------------------------------
    def central_charges(self, z_points, mean, err):
        """Reconstruct per-sector central charges from measured amplitudes,
        via the exact statistical normalizations."""
        g, N = self.g, self.N
        rs = len(g.simple)
        r_abs = np.abs(np.asarray(z_points))
        eta_b = self.exact.eta_boson(r_abs, N)          # per boson (c=1)
        eta_g = self.exact.eta_ghost(r_abs, N)          # per pair  (c=2)
        eta_d = self.exact.eta_dilaton_unit(r_abs)      # E[d2phi d2phi]

        C_bb, C_gg, C_dd = mean[rs * rs + 0], mean[rs * rs + 1], mean[rs * rs + 2]
        E_bb, E_gg, E_dd = err[rs * rs + 0], err[rs * rs + 1], err[rs * rs + 2]

        def wavg(vals, errs):
            # z-points are computed from the SAME samples and are strongly
            # correlated: average the values, but do not scale errors by
            # 1/sqrt(n_z) -- quote the weighted mean error level instead.
            wa = 1.0 / np.maximum(errs, 1e-300) ** 2
            m = np.sum(vals * wa) / np.sum(wa)
            e = np.sqrt(np.sum(errs ** 2 * wa) / np.sum(wa))
            return m, e

        c_b, e_b = wavg(np.real(C_bb) / eta_b, np.abs(E_bb) / np.abs(eta_b))
        c_g2, e_g2 = wavg(np.real(C_gg) / (eta_g / 2), np.abs(E_gg) / np.abs(eta_g / 2))
        cd_meas = np.real(C_dd) / (-eta_d)              # = a_rho^2 measured
        a2, e_a2 = wavg(cd_meas, np.abs(E_dd) / np.abs(eta_d))
        c_d, e_d = -12 * a2, 12 * e_a2

        c_tot = c_b + c_g2 + c_d
        e_tot = math.sqrt(e_b ** 2 + e_g2 ** 2 + e_d ** 2)
        return dict(c_boson=(c_b, e_b), c_ghost=(c_g2, e_g2),
                    c_dilaton=(c_d, e_d), c_total=(c_tot, e_tot),
                    c_expected=dict(boson=g.rank, ghost=2 * len(g.positive),
                                    dilaton=-12 * self.a_rho2,
                                    total=g.c_sugawara(self.k)))


# ╔══════════════════════════════════════════════════════════════════════╗
# ║  MC calibration: reference shapes + MC-only central charges          ║
# ╚══════════════════════════════════════════════════════════════════════╝

def measure_reference_shapes(z_points, N=4096, k_min=1e-3, k_max=1e3,
                             epsilon=0.5, n_batches=600, batch_size=512,
                             seed=990):
    """MC-measured unit-theory correlators used to CALIBRATE the central
    charge extraction.  No analytic Bessel formulas enter anywhere -- the
    only theory input is the known central charge of three elementary free
    theories:
        R_b = <T_b T_b>  for ONE free boson, T_b = -1/2 (dphi)^2   (c = +1)
        R_g = <(beta dgamma)(z)(beta dgamma)(0)>, one ghost pair   (c = +2)
        R_d = <(i d2phi)(z)(i d2phi)(0)>, unit background charge   (dc = -12)
    plus, for the measured-level cross-check,
        R_J = <dphi(z) dphi(0)>  (one boson)
        R_C = <(gamma beta)(z)(gamma beta)(0)>  (one pair).
    """
    z = np.asarray(z_points, dtype=np.complex128)
    samples = n_batches * batch_size
    path = (f"{DATA_DIR}/WZW_refshapes_N={N}_KMIN={k_min}_KMAX={k_max}"
            f"_samples={samples:.2e}_e={epsilon}_nz={len(z)}_claude.npz")

    def compute():
        xs, ys = cp.asarray(np.real(z)), cp.asarray(np.imag(z))
        sampler = AnnulusSampler(k_min, k_max, epsilon)
        acc = Welford((5, len(z)))
        seeds = np.random.SeedSequence(seed).generate_state(n_batches)
        for bi in tqdm(range(n_batches), desc=f"reference shapes e={epsilon}"):
            rng = _rng(int(seeds[bi]))
            bo = BosonField(sampler, N, batch_size, xs, ys, rng)
            gh = GhostPair(sampler, N, batch_size, xs, ys, rng)
            batch = cp.empty((5, len(z)), dtype=cp.complex128)
            batch[0] = cp.mean(0.25 * bo.dphi2_2pt(), axis=0)
            batch[1] = cp.mean(gh.betadgamma_2pt(), axis=0)
            batch[2] = cp.mean(-bo.qq, axis=0)
            batch[3] = cp.mean(bo.Abar, axis=0)
            batch[4] = cp.mean(gh.gammabeta_2pt(), axis=0)
            acc.add(batch)
        return acc.result()

    mean, err = _load_or_compute(path, z, compute)
    return dict(R_b=np.real(mean[0]), R_g=np.real(mean[1]),
                R_d=np.real(mean[2]), R_J=np.real(mean[3]),
                R_C=np.real(mean[4]),
                E_b=np.abs(err[0]), E_g=np.abs(err[1]), E_d=np.abs(err[2]),
                E_J=np.abs(err[3]), E_C=np.abs(err[4]))


def _wlstsq_batches(X, y_batches, w):
    """Weighted least squares of each batch curve y_b(z) on columns of X.
    Returns coefficient array (n_par, n_batches).  Linear in the data, so
    per-batch solutions are unbiased and their scatter gives honest errors."""
    XtW = (X * w[:, None]).T
    return np.linalg.solve(XtW @ X, XtW @ y_batches.T)


def central_charges_mc(model, z_points, err, batches, ref):
    """Central charges extracted from the MC <TT> data, calibrated ONLY
    against the MC-measured reference shapes.  Three extractions:

    A (sector-calibrated): pointwise MC ratios
         c_A = <T_b T_b>/R_b + 2 <T_g T_g>/R_g - 12 <T_d T_d>/R_d ;
    B (full-<TT> shape fit): the expectation of the full curve is
         <TT> = r R_b + P R_g + a^2 R_d  with r = rank, P = |Delta_+|
         (integers fixed by the model's field content).  Subtract the
         quadratic sectors using the MEASURED reference curves and fit the
         single remaining parameter a^2 on the measured dilaton shape:
         c_B = r + 2P - 12 a^2.  Only MC curves + the integer field content
         enter -- no analytic formulas.
    C (naive quartic slope, negative control): fit <TT> = a/z^4 and quote
         a in single-boson units.  This is the notes' original strategy.

    Also extracts the level k_hat from the Cartan <H^a H^a> MC data via a
    two-shape fit on {-R_J, R_C}:  y = (k+hv)(-R_J) + hv R_C  =>
    k_hat = kappa_1 - kappa_2, all-MC.

    All per-batch quantities are linear in the batch data; errors are the
    standard error of the per-batch values.
    """
    g = model.g
    rs, r = len(g.simple), g.rank
    i_bb, i_gg, i_dd, i_tt = rs * rs + 0, rs * rs + 1, rs * rs + 2, rs * rs + 3
    Rb, Rg, Rd = ref["R_b"], ref["R_g"], ref["R_d"]
    z4 = np.abs(np.asarray(z_points)) ** 4
    tiny = 1e-300

    def wavg_b(vals_b, w):
        return (vals_b * w).sum(axis=1) / w.sum()

    # -- A: sector ratios with fixed (unbiased) weights --------------------
    w_bb = (Rb / np.maximum(np.abs(err[i_bb]), tiny)) ** 2
    w_gg = (Rg / np.maximum(np.abs(err[i_gg]), tiny)) ** 2
    w_dd = (Rd / np.maximum(np.abs(err[i_dd]), tiny)) ** 2
    cA_b = wavg_b(np.real(batches[:, i_bb]) / Rb, w_bb) \
        + 2 * wavg_b(np.real(batches[:, i_gg]) / Rg, w_gg) \
        - 12 * wavg_b(np.real(batches[:, i_dd]) / Rd, w_dd)

    # -- B: fit of the full <TT> curve --------------------------------------
    # <TT> = r R_b + P R_g + a^2 R_d ; subtract the known-multiplicity
    # quadratic sectors (measured curves) and fit a^2 on the dilaton shape.
    P = len(g.positive)
    w_tt = 1.0 / np.maximum(np.abs(err[i_tt]), tiny) ** 2
    resid = np.real(batches[:, i_tt]) - (r * Rb + P * Rg)[None, :]
    a2_b = (resid * (w_tt * Rd)[None, :]).sum(axis=1) / (w_tt * Rd ** 2).sum()
    cB_b = r + 2 * P - 12 * a2_b

    # -- C: naive quartic slope in single-boson units ----------------------
    def quartic_slope(y_b, w):
        return (w * y_b / z4[None, :]).sum(axis=1) / (w / z4 ** 2).sum()
    a_ref = float(quartic_slope(Rb[None, :], w_tt)[0])
    cN_b = quartic_slope(np.real(batches[:, i_tt]), w_tt) / a_ref

    # -- measured level from Cartan diagonal -------------------------------
    M = g.simple_covee @ g.simple_covee.T
    diag_b = np.mean([np.real(batches[:, a * rs + a]) / M[a, a]
                      for a in range(rs)], axis=0)              # (nb, n_z)
    ediag = np.mean([np.abs(err[a * rs + a]) / M[a, a] for a in range(rs)],
                    axis=0)
    w_k = 1.0 / np.maximum(ediag, tiny) ** 2
    Xk = np.stack([-ref["R_J"], ref["R_C"]], axis=1)
    solk = _wlstsq_batches(Xk, diag_b, w_k)                     # (2, nb)
    k_b = solk[0] - solk[1]

    def msem(x):
        return float(np.mean(x)), float(np.std(x, ddof=1) / math.sqrt(len(x)))

    return dict(cA=msem(cA_b), cB=msem(cB_b), c_naive=msem(cN_b),
                k_meas=msem(k_b), c_sugawara=g.c_sugawara(model.k))


# ╔══════════════════════════════════════════════════════════════════════╗
# ║  Drivers                                                             ║
# ╚══════════════════════════════════════════════════════════════════════╝

def zgrid(n_z=48, z_min=0.1, z_max=1.0):
    return np.linspace(z_min, z_max, n_z) + 0j


def run_su2(k=5, N=8192, n_batches=120, batch_size=1024, n_z=50,
            k_min=1e-3, k_max=1e3, epsilon=0.1, mode="analytic"):
    model = WZWSU2(k=k, N=N, k_min=k_min, k_max=k_max, epsilon=epsilon, mode=mode)
    return model.plot_2pt(n_z=n_z, n_batches=n_batches, batch_size=batch_size)


def run_general(family, n, k, N=4096, n_batches=200, batch_size=384, n_z=24,
                k_min=1e-3, k_max=1e3, epsilon=0.3, make_plots=True, seed=None):
    if seed is None:  # deterministic, distinct per algebra/level
        seed = 100000 + 97 * n + 1009 * k \
            + 31337 * {"A": 1, "B": 2, "C": 3, "D": 4,
                       "E": 5, "G": 6, "F": 7}[family]
    g = SimpleLieAlgebra(family, n)
    model = WakimotoModel(g, k=k, N=N, k_min=k_min, k_max=k_max,
                          epsilon=epsilon, seed=seed)
    z_points = zgrid(n_z)
    samples = n_batches * batch_size
    path = (f"{DATA_DIR}/WZW_g={family}{n}_k={k}_N={N}_KMIN={k_min}_KMAX={k_max}"
            f"_samples={samples:.2e}_e={epsilon}_claude.npz")
    mean, err, batches = _load_or_compute_batches(
        path, z_points, lambda: model.check(z_points, n_batches, batch_size))

    cc = model.central_charges(z_points, mean, err)
    ref = measure_reference_shapes(z_points, N=N, k_min=k_min, k_max=k_max,
                                   epsilon=epsilon)
    mc = central_charges_mc(model, z_points, err, batches, ref)
    rs = len(g.simple)
    r_abs = np.abs(z_points)

    if make_plots:
        # ---- Cartan current matrix figure --------------------------------
        M = g.simple_covee @ g.simple_covee.T
        S = (g.positive @ g.simple_covee.T).T @ (g.positive @ g.simple_covee.T)
        fig, axes = plt.subplots(rs, rs, figsize=(3.2 * rs, 2.8 * rs),
                                 squeeze=False)
        fig.suptitle(
            rf"{g.label()}$_{{k={k}}}$ Cartan current matrix "
            rf"$|\langle H^a(z) H^b(0)\rangle|$  ($N={N}$, $\epsilon={epsilon}$, "
            rf"$\Lambda_{{\rm UV}}={k_max:g}$, {samples:.0e} samples)",
            fontsize=12)
        for a in range(rs):
            for b in range(rs):
                ax = axes[a][b]
                idx = a * rs + b
                ax.errorbar(r_abs, np.abs(mean[idx]), yerr=err[idx], fmt="o",
                            ms=2, color=f"C{(a + b) % 10}", alpha=0.8, label="MC")
                exact_c = model.exact.HH(r_abs, M[a, b], S[a, b], k, g.h_vee, N)
                ax.plot(r_abs, np.abs(exact_c), lw=1, color="black", label="exact")
                ax.set_title(rf"$a={a + 1}$, $b={b + 1}$", fontsize=9)
                ax.grid(True, alpha=0.3)
                if a == rs - 1:
                    ax.set_xlabel(r"$|z|$")
                if a == 0 and b == 0:
                    ax.legend(fontsize=7)
        plt.tight_layout()
        out = (f"WZW_{family}{n}_k={k}_cartan_N={N}_sample={samples:.0e}"
               f"_e={epsilon}_claude.pdf")
        plt.close(fig)
        _savefig(out)

        # ---- sector stress tensor figure ----------------------------------
        fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
        eta_b = model.exact.eta_boson(r_abs, N)
        eta_g = model.exact.eta_ghost(r_abs, N)
        eta_d = model.exact.eta_dilaton_unit(r_abs)
        specs = [
            (rs * rs + 0, r"$\langle T_b T_b\rangle$", g.rank * eta_b),
            (rs * rs + 1, r"$\langle T_g T_g\rangle$", len(g.positive) * eta_g),
            (rs * rs + 2, r"$\langle T_d T_d\rangle$", -model.a_rho2 * eta_d),
        ]
        for ax, (idx, title, exact_c) in zip(axes, specs):
            ax.errorbar(r_abs, np.abs(mean[idx]), yerr=err[idx], fmt="o", ms=2,
                        alpha=0.8, label="MC")
            ax.plot(r_abs, np.abs(exact_c), lw=1, color="black", label="exact")
            ax.set_xlabel(r"$|z|$")
            ax.set_title(title)
            ax.set_yscale("log")
            ax.legend(fontsize=8)
            ax.grid(True, alpha=0.3)
        fig.suptitle(rf"{g.label()}$_{{k={k}}}$ stress-tensor sectors", fontsize=12)
        plt.tight_layout()
        out = (f"WZW_{family}{n}_k={k}_Tsectors_N={N}_sample={samples:.0e}"
               f"_e={epsilon}_claude.pdf")
        plt.close(fig)
        _savefig(out)

    print(f"  {g.label()}_k={k}: "
          f"MC c_A = {mc['cA'][0]:.3f}({mc['cA'][1]:.3f}), "
          f"MC c_B = {mc['cB'][0]:.3f}({mc['cB'][1]:.3f}), "
          f"naive c = {mc['c_naive'][0]:.3f}({mc['c_naive'][1]:.3f}), "
          f"k_hat = {mc['k_meas'][0]:.3f}({mc['k_meas'][1]:.3f}) "
          f"[Sugawara c = {mc['c_sugawara']:.3f}, k = {k}] | "
          f"exact-eta cross-check c = {cc['c_total'][0]:.3f}({cc['c_total'][1]:.3f})")
    return g, cc, mc


# ---------------------------------------------------------------------------
def run_su2_cscan(k_list=tuple(range(1, 11)), N=4096, n_batches=250,
                  batch_size=384, n_z=24, k_min=1e-3, k_max=1e3, epsilon=0.5):
    """MC central charge of su(2)_k vs k, extracted from <TT> simulations.
    Fixes the notes' quartic-slope table: the calibrated extractions recover
    3k/(k+2), while the naive slope (notes' strategy) visibly does not."""
    z_points = zgrid(n_z)
    ref = measure_reference_shapes(z_points, N=N, k_min=k_min, k_max=k_max,
                                   epsilon=epsilon)
    rows = []
    for k in k_list:
        _, _, mc = run_general("A", 1, k, N=N, n_batches=n_batches,
                               batch_size=batch_size, n_z=n_z, k_min=k_min,
                               k_max=k_max, epsilon=epsilon, make_plots=False)
        rows.append((k, *mc["cA"], *mc["cB"], *mc["c_naive"], *mc["k_meas"],
                     mc["c_sugawara"]))
        print(f"  su(2)_{k}: c_A={mc['cA'][0]:.3f}({mc['cA'][1]:.3f}) "
              f"c_B={mc['cB'][0]:.3f}({mc['cB'][1]:.3f}) "
              f"naive={mc['c_naive'][0]:.3f} k_hat={mc['k_meas'][0]:.3f} "
              f"[Sugawara {mc['c_sugawara']:.3f}]")
    arr = np.array(rows)
    np.savez_compressed(
        f"{DATA_DIR}/WZW_su2_cscan_N={N}_e={epsilon}_claude.npz", table=arr,
        columns=np.array(["k", "cA", "cA_err", "cB", "cB_err", "c_naive",
                          "c_naive_err", "k_meas", "k_meas_err", "c_sugawara"]))

    ks = arr[:, 0]
    kk = np.linspace(min(ks), max(ks), 200)
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4))
    ax = axes[0]
    ax.errorbar(ks, arr[:, 1], yerr=arr[:, 2], fmt="o", ms=4, label=r"MC $\hat c_A$ (sector-calibrated)")
    ax.errorbar(ks + 0.08, arr[:, 3], yerr=arr[:, 4], fmt="s", ms=4, label=r"MC $\hat c_B$ (full-$\langle TT\rangle$ fit)")
    ax.plot(kk, 3 * kk / (kk + 2), "k--", lw=1, label=r"$c = 3k/(k+2)$")
    ax.set_xlabel(r"$k$"); ax.set_ylabel(r"$\hat c$")
    ax.set_title("calibrated MC central charge")
    ax.legend(fontsize=8); ax.grid(True, alpha=0.3)
    ax = axes[1]
    ax.errorbar(ks, arr[:, 5], yerr=arr[:, 6], fmt="o", ms=4, color="C3",
                label=r"naive $a/z^4$ slope (boson units)")
    ax.plot(kk, 3 * kk / (kk + 2), "k--", lw=1, label=r"$c = 3k/(k+2)$")
    ax.set_xlabel(r"$k$")
    ax.set_title("naive quartic slope (notes' strategy)")
    ax.legend(fontsize=8); ax.grid(True, alpha=0.3)
    ax = axes[2]
    ax.errorbar(ks, arr[:, 7], yerr=arr[:, 8], fmt="o", ms=4, color="C2",
                label=r"MC $\hat k$ from $\langle H H\rangle$")
    ax.plot(kk, kk, "k--", lw=1, label=r"$\hat k = k$")
    ax.set_xlabel(r"$k$"); ax.set_ylabel(r"$\hat k$")
    ax.set_title("measured level")
    ax.legend(fontsize=8); ax.grid(True, alpha=0.3)
    fig.suptitle(rf"$\widehat{{\mathfrak{{su}}(2)}}_k$ from MC $\langle TT\rangle$ / $\langle HH\rangle$"
                 rf"  ($N={N}$, $\epsilon={epsilon}$, {n_batches * batch_size:.0e} samples)",
                 fontsize=12)
    plt.tight_layout()
    out = f"WZW_su2_c_vs_k_MC_N={N}_e={epsilon}_claude.pdf"
    plt.close(fig)
    _savefig(out)
    return arr


# ---------------------------------------------------------------------------
def run_level_rank(N=4096, n_batches=250, batch_size=384,
                   k_min=1e-3, k_max=1e3, epsilon=0.5,
                   max_emb_pairs=66, extras=(("G", 2, 3), ("F", 4, 2)),
                   n_z=24):
    """Level-rank duality from MC <TT> simulations.

    Checks, all with MC-extracted central charges (methods A and B):
      1. sum rules  c(g,k) + c(g~,k~) = {Nk-1, Nk/2, 2Nk}  (A/BD/C families);
      2. conformal-embedding checks with BOTH sides measured:
         c(su(N)_k) + c(su(k)_N) = c(su(Nk)_1)  [su(Nk)_1 also simulated];
      3. measured level k_hat of each algebra vs the defining rank of its dual;
      4. the naive quartic-slope sums (method C) as a negative control.
    """
    duals = [
        # A-type: su(N)_k <-> su(k)_N,  sum = Nk - 1 = c(su(Nk)_1)
        ("A", ("A", 1, 2), ("A", 1, 2), 2 * 2 - 1, ("A", 3, 1)),
        ("A", ("A", 1, 3), ("A", 2, 2), 2 * 3 - 1, ("A", 5, 1)),
        ("A", ("A", 1, 4), ("A", 3, 2), 2 * 4 - 1, ("A", 7, 1)),
        ("A", ("A", 2, 4), ("A", 3, 3), 3 * 4 - 1, ("A", 11, 1)),
        # D-type: so(2n)_k <-> so(k)_{2n}, sum = Nk/2
        ("D", ("D", 2, 6), ("D", 3, 4), 4 * 6 / 2, None),
        ("D", ("D", 3, 8), ("D", 4, 6), 6 * 8 / 2, None),
        # B-type: so(2n+1)
        ("B", ("B", 2, 7), ("B", 3, 5), 5 * 7 / 2, None),
        # C-type: sp(n)_k <-> sp(k)_n, sum = 2 n k
        ("C", ("C", 2, 3), ("C", 3, 2), 2 * 2 * 3, None),
    ]
    results = {}

    def get(spec):
        if spec not in results:
            fam, n, k = spec
            g, _, mc = run_general(fam, n, k, N=N, n_batches=n_batches,
                                   batch_size=batch_size, n_z=n_z,
                                   k_min=k_min, k_max=k_max, epsilon=epsilon,
                                   make_plots=False)
            results[spec] = (g, mc)
        return results[spec]

    rows = []
    for tag, s1, s2, exact_sum, emb in duals:
        g1, mc1 = get(s1)
        g2, mc2 = get(s2)
        row = dict(tag=tag, name1=f"{g1.label()}_{s1[2]}",
                   name2=f"{g2.label()}_{s2[2]}", exact_sum=exact_sum)
        for meth in ("cA", "cB", "c_naive"):
            c1, e1 = mc1[meth]
            c2, e2 = mc2[meth]
            es = 2 * e1 if s1 == s2 else math.sqrt(e1 ** 2 + e2 ** 2)
            row[meth] = (c1, e1, c2, e2, c1 + c2, es)
        row["pull"] = (row["cA"][4] - exact_sum) / row["cA"][5]
        # measured-level duality cross-check: k_hat(g1) should equal the
        # defining "N" of the partner (n2+1 for A, 2n2(+1) for B/D, n2 for C)
        defN = {"A": s2[1] + 1, "B": 2 * s2[1] + 1,
                "C": s2[1], "D": 2 * s2[1]}[tag]
        row["k1_meas"] = mc1["k_meas"]
        row["defN_partner"] = defN
        # conformal embedding: measure c(su(Nk)_1) too (skip the largest
        # algebras when max_emb_pairs caps the cost, e.g. on CPU)
        if emb is not None and emb[1] * (emb[1] + 1) // 2 <= max_emb_pairs:
            ge, mce = get(emb)
            row["emb_name"] = f"{ge.label()}_1"
            row["emb_cA"] = mce["cA"]
        rows.append(row)

    for spec in extras:
        get(spec)

    # ---- figure 1: measured vs Sugawara central charges (MC methods) ------
    fig, ax = plt.subplots(figsize=(7.5, 6))
    for spec, (g, mc) in sorted(results.items(), key=lambda t: t[1][0].dim):
        cs = g.c_sugawara(spec[2])
        ax.errorbar(cs, mc["cA"][0], yerr=mc["cA"][1], fmt="o", ms=5,
                    label=f"{g.label()}$_{{{spec[2]}}}$")
        ax.errorbar(cs, mc["cB"][0], yerr=mc["cB"][1], fmt="s", ms=4,
                    mfc="none", color=ax.lines[-1].get_color() if ax.lines else None,
                    alpha=0.7)
    lims = [0, max(g.c_sugawara(s[2]) for s, (g, _) in results.items()) * 1.1]
    ax.plot(lims, lims, "k--", lw=1, label=r"$\hat c = c_{\rm Sugawara}$")
    ax.set_xlabel(r"$c_{\rm Sugawara} = k\,\dim\mathfrak{g}/(k + h^\vee)$")
    ax.set_ylabel(r"MC $\hat c$ from $\langle TT\rangle$ (circles: A, squares: B)")
    ax.set_title(rf"MC central charges  ($N={N}$, $\epsilon={epsilon}$)")
    ax.legend(fontsize=7, ncol=2)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    out = f"WZW_central_charges_MC_N={N}_e={epsilon}_claude.pdf"
    plt.close(fig)
    _savefig(out)

    # ---- figure 2: duality sums (calibrated + naive control + embeddings) -
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    xs_ = np.arange(len(rows))
    labels = [f"{r_['name1']}\n+ {r_['name2']}" for r_ in rows]
    ax = axes[0]
    ax.errorbar(xs_ - 0.07, [r_["cA"][4] for r_ in rows],
                yerr=[r_["cA"][5] for r_ in rows], fmt="o", ms=6,
                label=r"MC method A: $\hat c + \hat{\tilde c}$")
    ax.errorbar(xs_ + 0.07, [r_["cB"][4] for r_ in rows],
                yerr=[r_["cB"][5] for r_ in rows], fmt="s", ms=5,
                label=r"MC method B (full-$\langle TT\rangle$ fit)")
    ax.plot(xs_, [r_["exact_sum"] for r_ in rows], "k_", ms=24,
            label="exact sum rule")
    emb_x = [i for i, r_ in enumerate(rows) if "emb_cA" in r_]
    if emb_x:
        ax.errorbar(emb_x, [rows[i]["emb_cA"][0] for i in emb_x],
                    yerr=[rows[i]["emb_cA"][1] for i in emb_x], fmt="D", ms=5,
                    color="C3", label=r"MC $\hat c({\rm su}(Nk)_1)$ (embedding)")
    ax.set_xticks(xs_); ax.set_xticklabels(labels, fontsize=7)
    ax.set_ylabel(r"$c + \tilde c$")
    ax.set_title("calibrated MC extractions")
    ax.legend(fontsize=8); ax.grid(True, alpha=0.3)

    ax = axes[1]
    ax.errorbar(xs_, [r_["c_naive"][4] for r_ in rows],
                yerr=[r_["c_naive"][5] for r_ in rows], fmt="o", ms=6,
                color="C3", label=r"naive $a/z^4$ slopes summed")
    ax.plot(xs_, [r_["exact_sum"] for r_ in rows], "k_", ms=24,
            label="exact sum rule")
    ax.set_xticks(xs_); ax.set_xticklabels(labels, fontsize=7)
    ax.set_title("naive quartic slope (negative control)")
    ax.legend(fontsize=8); ax.grid(True, alpha=0.3)
    fig.suptitle(rf"Level-rank duality from MC $\langle TT\rangle$  "
                 rf"($N={N}$, $\epsilon={epsilon}$, "
                 rf"{n_batches * batch_size:.0e} samples/algebra)", fontsize=12)
    plt.tight_layout()
    out = f"WZW_levelrank_MC_N={N}_e={epsilon}_claude.pdf"
    plt.close(fig)
    _savefig(out)

    # ---- save table --------------------------------------------------------
    np.savez_compressed(
        f"{DATA_DIR}/WZW_levelrank_MC_N={N}_e={epsilon}_claude.npz",
        rows=np.array([(r_["tag"], r_["name1"], r_["name2"],
                        *r_["cA"], *r_["cB"], *r_["c_naive"],
                        r_["exact_sum"], r_["pull"],
                        r_["k1_meas"][0], r_["k1_meas"][1],
                        r_["defN_partner"],
                        r_.get("emb_name", ""), *r_.get("emb_cA", (np.nan, np.nan)))
                       for r_ in rows], dtype=object),
        columns=np.array(["family", "g1", "g2",
                          "cA1", "eA1", "cA2", "eA2", "sumA", "esumA",
                          "cB1", "eB1", "cB2", "eB2", "sumB", "esumB",
                          "cN1", "eN1", "cN2", "eN2", "sumN", "esumN",
                          "exact_sum", "pullA", "k1_meas", "k1_err",
                          "defN_partner", "emb", "emb_c", "emb_err"]))

    print("\n============== LEVEL-RANK DUALITY (all-MC extraction) ==============")
    print(f"{'pair':<26}{'sum A':<18}{'sum B':<18}{'exact':<7}"
          f"{'pullA':<7}{'k1_hat':<14}{'N(dual)':<8}{'emb c(su(Nk)_1)'}")
    for r_ in rows:
        emb_s = (f"{r_['emb_cA'][0]:7.3f}±{r_['emb_cA'][1]:.3f} [{r_['emb_name']}]"
                 if "emb_cA" in r_ else "-")
        print(f"{r_['name1']}+{r_['name2']:<13} "
              f"{r_['cA'][4]:>7.3f}±{r_['cA'][5]:<7.3f} "
              f"{r_['cB'][4]:>7.3f}±{r_['cB'][5]:<7.3f} "
              f"{r_['exact_sum']:>5.2f} {r_['pull']:>6.2f} "
              f"{r_['k1_meas'][0]:>6.3f}±{r_['k1_meas'][1]:<5.3f} "
              f"{r_['defN_partner']:>4d}    {emb_s}")
    print("\nNaive quartic-slope sums (negative control):")
    for r_ in rows:
        print(f"  {r_['name1']}+{r_['name2']:<13} naive sum = "
              f"{r_['c_naive'][4]:>8.3f}±{r_['c_naive'][5]:<7.3f}"
              f"  vs exact {r_['exact_sum']:.2f}")
    return rows, results


# ---------------------------------------------------------------------------
def run_exact_level_rank(output_root="."):
    """Representation-resolved level-rank and conformal-embedding controls.

    Unlike ``run_level_rank`` (which measures vacuum/current central charges),
    this driver validates integrable modules, Kac-Peterson S/T, Verlinde fusion,
    simple-current orbit maps, affine branching, and exceptional commutants.
    """
    from level_rank import (run_g2_f4_validation, run_su23_su32_validation,
                            run_su27_g22_validation)
    print("\n============== EXACT LEVEL-RANK VALIDATION ==============")
    su = run_su23_su32_validation(output_root)
    gf = run_g2_f4_validation(output_root)
    sg = run_su27_g22_validation(output_root)
    print("  SU(2)_3 x SU(3)_2 in SU(6)_1: "
          f"S={su['embedding']['S_residual']:.2e}, "
          f"T={su['embedding']['T_residual']:.2e}")
    print("  G2_1 x F4_1 in E8_1: "
          f"S={gf['S_residual']:.2e}, T={gf['T_residual']:.2e}")
    print("  SU(2)_7 x G2_2 in E7_1: "
          f"S={sg['S_residual']:.2e}, T={sg['T_residual']:.2e}")
    return {"su2_su3": su, "g2_f4": gf, "su2_g2": sg}


def run_level_rank_discovery(output_root=".", max_primaries=80,
                             max_sector_size=6):
    """Run the bounded, exact, fusion-closed sector and commutant scan."""
    from level_rank import run_discovery_scan
    print("\n============== LEVEL-RANK DISCOVERY SCAN ==============")
    result = run_discovery_scan(output_root, max_primaries=max_primaries,
                                max_sector_size=max_sector_size)
    print(f"  validated theories: {result['validated_theory_count']}")
    print(f"  non-pointed sector matches: {result['nonpointed_shortlist_count']}")
    print(f"  E8-compatible extension rows: {len(result['holomorphic_e8_extensions'])}")
    return result


def run_global_nn_wzw(output_root="."):
    """Run infinite-width KZ, screening, and torus-worldsheet benchmarks."""
    from nn_wzw_global import save_global_benchmarks
    print("\n============== GLOBAL LARGE-WIDTH NN-WZW ==============")
    result = save_global_benchmarks(output_root)
    print("  plane RF-KZ max error: "
          f"{result['plane']['max_relative_block_error'][-1]:.3e}")
    print("  RF-screened block max error: "
          f"{result['random_feature_screening']['max_relative_block_error'][-1]:.3e}")
    print("  torus current/ghost errors: "
          f"{result['torus']['current_relative_sup_error'][-1]:.3e} / "
          f"{result['torus']['ghost_relative_sup_error'][-1]:.3e}")
    return result


def run_candidate_duality_sweep(output_root=".", max_rank=64, max_level=64,
                                top_n=200, refine_limit=0):
    """Run the typed large-width ADE candidate-duality sweep.

    The broad scan evaluates deterministic infinite-width probe kernels.
    Randomized Fourier quadrature is used only for candidates that survive the
    exact pre-refinement gates; ``refine_limit=0`` is therefore the safe
    production default.
    """
    from candidate_duality import run_candidate_duality_search
    print("\n============== NN--WZW CANDIDATE-DUALITY SWEEP ==============")
    result = run_candidate_duality_search(
        output_root=output_root,
        max_a_rank=max_rank,
        max_d_rank=max_rank,
        max_level=max_level,
        top_n=top_n,
        refine_limit=refine_limit,
    )
    print(f"  theories scanned: {result['catalogue']['theory_count']}")
    primary_audit = (result.get("direct_primary_count_audit")
                     or result.get("exact_promotion_gates", {}).get(
                         "direct_primary_count_audit", {}))
    print(f"  direct exact-spectrum survivors: "
          f"{primary_audit.get('survivor_count', 'n/a')}")
    print(f"  randomized refinements run: {result['counts']['refined']}")
    return result


# ╔══════════════════════════════════════════════════════════════════════╗
# ║  Entry point                                                         ║
# ╚══════════════════════════════════════════════════════════════════════╝

if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    t0 = time.time()
    print(f"backend: {'CuPy/CUDA' if HAS_CUPY else 'NumPy/CPU'}")

    if what in ("su2", "all"):
        # validation against the exact results of WZW.tex (notes setup e=0.1)
        for k in (1, 5):
            run_su2(k=k, mode="analytic")
        # high-precision demonstration at stronger regulator
        run_su2(k=5, epsilon=0.3, mode="analytic")
        # full-sampling reference (original strategy, same sample count)
        run_su2(k=5, N=1000, mode="mc")

    if what in ("general", "all"):
        for fam, n, k in [("A", 1, 5), ("A", 2, 3), ("B", 2, 2),
                          ("C", 2, 2), ("D", 4, 2), ("G", 2, 3)]:
            run_general(fam, n, k, n_z=48)

    if what in ("cscan", "all"):
        run_su2_cscan()

    if what in ("levelrank", "all"):
        run_level_rank()

    if what in ("exact-levelrank", "all"):
        run_exact_level_rank()

    if what == "discover-levelrank":
        run_level_rank_discovery()

    if what == "rf-levelrank":
        run_random_feature_level_rank()

    if what == "global-worldsheets":
        run_global_nn_wzw()

    if what == "candidate-dualities":
        run_candidate_duality_sweep()

    print(f"total wall time: {time.time() - t0:.1f} s")
