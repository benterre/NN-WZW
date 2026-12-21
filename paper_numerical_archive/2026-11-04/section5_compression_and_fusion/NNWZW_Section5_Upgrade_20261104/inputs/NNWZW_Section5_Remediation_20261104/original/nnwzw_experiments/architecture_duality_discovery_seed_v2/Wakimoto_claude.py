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

import math
import os
import sys
import time

import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from tqdm import tqdm
from scipy import integrate
from scipy.special import jv, expi

try:
    import cupy as cp
    _ = cp.zeros(1)  # verify a usable device
    HAS_CUPY = True
except Exception:
    cp = np
    HAS_CUPY = False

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
                 "G": "G2", "F": "F4"}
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
            + 31337 * {"A": 1, "B": 2, "C": 3, "D": 4, "G": 5, "F": 6}[family]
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

    print(f"total wall time: {time.time() - t0:.1f} s")
