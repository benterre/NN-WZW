"""Intensive vs extensive spectral distances.

The two are kept strictly apart and never collapsed into one scalar.

INTENSIVE  normalises away total trace and output multiplicity; it compares the
           spectral SHAPE per observable direction.
EXTENSIVE  preserves rank, trace and multiplicity.
"""
from __future__ import annotations

import numpy as np


def spectrum(mat: np.ndarray, tol: float = 1e-10) -> np.ndarray:
    herm = (mat + mat.conj().T) / 2
    ev = np.linalg.eigvalsh(herm).real
    ev[np.abs(ev) < tol * max(1.0, float(np.max(np.abs(ev))))] = 0.0
    return np.sort(ev)[::-1]


def spectral_entropy(ev: np.ndarray) -> float:
    p = ev[ev > 0]
    if p.size == 0:
        return 0.0
    p = p / p.sum()
    return float(-np.sum(p * np.log(p)))


def effective_rank(ev: np.ndarray) -> float:
    """Participation ratio ``(Tr C)^2 / Tr(C^2)``."""
    s2 = float(np.sum(ev ** 2))
    return float(np.sum(ev) ** 2 / s2) if s2 > 0 else 0.0


def d_eff_curve(ev: np.ndarray, lambdas: np.ndarray) -> np.ndarray:
    """``d_eff(lambda) = Tr[C (C + lambda I)^{-1}]``."""
    return np.array([float(np.sum(ev / (ev + lam))) for lam in lambdas])


def _step_w1(va: np.ndarray, wa: np.ndarray,
             vb: np.ndarray, wb: np.ndarray) -> float:
    """Exact W1 between two step measures: ``int |F_a(t) - F_b(t)| dt``.

    Uses the closed-form CDF rather than ``np.quantile``.  Quantile matching
    interpolates between *order statistics*, so two samples describing the
    identical measure with different multiplicities (48 = 3x16 eigenvalues
    versus 128 = 8x16) yield a spurious non-zero distance that does not vanish
    as the quantile grid is refined.  The step form is exactly zero when the
    two measures coincide, which is the statement AG1 has to adjudicate.
    """
    vals = np.unique(np.concatenate([va, vb]))
    if vals.size < 2:
        return 0.0
    fa = np.array([wa[va <= t].sum() for t in vals])
    fb = np.array([wb[vb <= t].sum() for t in vals])
    # F is constant on [vals[i], vals[i+1]); integrate the gap exactly
    return float(np.sum(np.abs(fa[:-1] - fb[:-1]) * np.diff(vals)))


def wasserstein1_normalized(ev_a: np.ndarray, ev_b: np.ndarray) -> float:
    """INTENSIVE. W1 between the two mean-one normalised spectral measures.

    Each spectrum becomes a probability measure (every eigenvalue carries mass
    ``1/n``) and is rescaled to mean one, so neither the total scale nor the
    number of eigenvalues enters: only the spectral *shape*.
    """
    a = np.sort(ev_a[ev_a > 0]); b = np.sort(ev_b[ev_b > 0])
    if a.size == 0 or b.size == 0:
        return float("nan")
    a = a / a.mean(); b = b / b.mean()
    return _step_w1(a, np.full(a.size, 1.0 / a.size),
                    b, np.full(b.size, 1.0 / b.size))


def wasserstein1_raw(ev_a: np.ndarray, ev_b: np.ndarray) -> float:
    """EXTENSIVE companion: ``int |N_a(t) - N_b(t)| dt`` on the counting measures.

    Every eigenvalue carries unit mass, so multiplicity and rank are retained
    rather than normalised away.  This is the eigenvalue-counting-function
    distance; it is well defined for unequal dimensions and grows with the
    multiplicity gap.
    """
    a, b = np.sort(ev_a), np.sort(ev_b)
    return _step_w1(a, np.ones(a.size), b, np.ones(b.size))


def bures_wasserstein(a: np.ndarray, b: np.ndarray) -> float:
    """Bures/Wasserstein distance between PSD matrices of EQUAL dimension."""
    if a.shape != b.shape:
        raise ValueError("bures_wasserstein requires equal dimensions")
    a = (a + a.conj().T) / 2
    b = (b + b.conj().T) / 2
    w, v = np.linalg.eigh(a)
    w = np.clip(w, 0, None)
    root = v @ np.diag(np.sqrt(w)) @ v.conj().T
    mid = root @ b @ root
    mw = np.clip(np.linalg.eigvalsh((mid + mid.conj().T) / 2).real, 0, None)
    val = float(np.real(np.trace(a) + np.trace(b)) - 2.0 * float(np.sum(np.sqrt(mw))))
    return float(np.sqrt(max(val, 0.0)))


def bures_zero_padded(a: np.ndarray, b: np.ndarray) -> dict:
    """Bures after embedding the smaller operator in the larger space.

    Zero-padding is a well-defined isometric embedding of a PSD operator into a
    larger space, but it is NOT canonical: it presumes the extra directions carry
    zero prior variance.  The result is therefore returned with an explicit flag
    and must never be quoted as the canonical distance.
    """
    da, db = a.shape[0], b.shape[0]
    d = max(da, db)
    pa = np.zeros((d, d), dtype=complex); pa[:da, :da] = a
    pb = np.zeros((d, d), dtype=complex); pb[:db, :db] = b
    return dict(value=bures_wasserstein(pa, pb),
                padding_applied=da != db, padded_to=d,
                canonical=da == db,
                caveat=("zero-padding assumes the absent directions carry zero "
                        "prior variance; not canonical for unequal dimensions"))


def d_eff_distance(curve_a: np.ndarray, curve_b: np.ndarray,
                   lambdas: np.ndarray) -> float:
    """``D_eff^2 = int [d_eff_A - d_eff_B]^2 d log lambda`` (returned as D_eff)."""
    log_lam = np.log(lambdas)
    return float(np.sqrt(np.trapz((curve_a - curve_b) ** 2, log_lam)))
