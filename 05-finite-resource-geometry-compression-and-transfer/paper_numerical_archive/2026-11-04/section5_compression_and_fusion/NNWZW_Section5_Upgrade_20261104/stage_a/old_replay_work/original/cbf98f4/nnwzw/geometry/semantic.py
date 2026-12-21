"""AG4A: semantic / modular geometry from the frozen backend modular data.

The fusion tensor is deliberately NOT used as the primary semantic metric: it was
already consumed in certifying the level-rank bridge, so it cannot serve as a
held-out observable.  The primary semantic object here is the modular probability
matrix ``p_a(b) = |S_ab|^2``, with quantum dimensions kept as a separate,
independently recorded diagnostic.
"""
from __future__ import annotations

import itertools
from fractions import Fraction

import numpy as np

from ..levelrank import backend as BK

#: numerical tolerance for the exact modular identities
TOL = 1e-9


# --------------------------------------------------------------------------
# AG4A.1 -- primary-level semantic objects
# --------------------------------------------------------------------------
def modular_data(n: int, k: int) -> dict:
    """S, |S|^2, quantum dimensions and the frozen simple-current orbits."""
    theory = BK.load_backend()._load_theory(n, k)
    s = np.array(theory.S, dtype=complex)
    p = np.abs(s) ** 2
    qdim = np.array([float(theory.qdim[part]) for part in theory.parts])
    orbits = [list(o) for o in theory.orbits]
    return dict(
        theory=f"SU({n})_{k}", N=n, K=k, S=s, P=p, qdim=qdim,
        parts=list(theory.parts), orbits=orbits,
        orbit_sizes=[len(o) for o in orbits],
        n_primaries=len(theory.parts), Q=len(orbits),
        simple_current_order=int(theory.simple_current_order),
        has_fixed_point=len({len(o) for o in orbits}) > 1)


def verify_modular_probabilities(md: dict) -> dict:
    """``|S_ab|^2`` must be a genuine stochastic matrix."""
    p = md["P"]
    return dict(
        nonnegative=bool(np.all(p >= -TOL)),
        min_entry=float(p.min()),
        rows_sum_to_one=bool(np.allclose(p.sum(axis=1), 1.0, atol=TOL)),
        max_row_sum_deviation=float(np.max(np.abs(p.sum(axis=1) - 1.0))),
        s_unitary=bool(np.allclose(md["S"] @ md["S"].conj().T,
                                   np.eye(len(md["S"])), atol=TOL)),
        s_symmetric=bool(np.allclose(md["S"], md["S"].T, atol=TOL)))


def phase_transform(s: np.ndarray, seed: int = 0) -> np.ndarray:
    """Allowed row/column phase change ``S -> D_r S D_c`` (unit-modulus diagonals)."""
    rng = np.random.default_rng(seed)
    dr = np.exp(2j * np.pi * rng.random(s.shape[0]))
    dc = np.exp(2j * np.pi * rng.random(s.shape[1]))
    return np.diag(dr) @ s @ np.diag(dc)


def quantum_dimensions(md: dict) -> dict:
    """``d_a = S_0a / S_00`` in the repository's existing convention.

    Recorded separately from the modular-probability diagnostics and never mixed
    into them.
    """
    s = md["S"]
    derived = np.real(s[0] / s[0, 0])
    stored = md["qdim"]
    return dict(
        d=[float(x) for x in derived],
        matches_backend_qdim=bool(np.allclose(derived, stored, atol=1e-9)),
        max_deviation_from_backend=float(np.max(np.abs(derived - stored))),
        total_quantum_dimension_squared=float(np.sum(derived ** 2)),
        d_0_is_one=bool(abs(derived[0] - 1.0) < TOL))


# --------------------------------------------------------------------------
# AG4A.2 -- quotient to simple-current semantic sectors
# --------------------------------------------------------------------------
def orbit_probabilities(md: dict) -> np.ndarray:
    """``p_q(q') = (1/|q|) sum_{a in q} sum_{b in q'} |S_ab|^2``.

    Orbit sizes are never assumed equal: the ``1/|q|`` average is over the source
    orbit only, so fixed-point orbits (SU(2)_4, SU(4)_2) are handled exactly.
    """
    p, orbits = md["P"], md["orbits"]
    q = len(orbits)
    out = np.zeros((q, q))
    for i, oi in enumerate(orbits):
        for j, oj in enumerate(orbits):
            out[i, j] = p[np.ix_(oi, oj)].sum()
        out[i] /= len(oi)
    return out


def verify_orbit_probabilities(pq: np.ndarray) -> dict:
    return dict(
        nonnegative=bool(np.all(pq >= -TOL)),
        rows_sum_to_one=bool(np.allclose(pq.sum(axis=1), 1.0, atol=TOL)),
        max_row_sum_deviation=float(np.max(np.abs(pq.sum(axis=1) - 1.0))))


def hellinger(p: np.ndarray, q: np.ndarray) -> float:
    """``H(p,q) = (1/sqrt 2) || sqrt p - sqrt q ||_2``; in [0, 1]."""
    return float(np.linalg.norm(np.sqrt(np.clip(p, 0, None))
                                - np.sqrt(np.clip(q, 0, None))) / np.sqrt(2.0))


def intrinsic_semantic_distances(pq: np.ndarray) -> np.ndarray:
    """Within-theory semantic-sector distance matrix ``d_sem(q,r) = H(p_q, p_r)``."""
    q = pq.shape[0]
    d = np.zeros((q, q))
    for i in range(q):
        for j in range(i + 1, q):
            d[i, j] = d[j, i] = hellinger(pq[i], pq[j])
    return d


def orbit_quantum_dimension_feature(md: dict) -> dict:
    """Orbit-level quantum-dimension feature from the exact primary dimensions."""
    d = np.real(md["S"][0] / md["S"][0, 0])
    totals = np.array([float(d[o].sum()) for o in md["orbits"]])
    return dict(orbit_qdim_total=[float(x) for x in totals],
                orbit_qdim_share=[float(x) for x in totals / totals.sum()],
                orbit_sizes=md["orbit_sizes"])


def semantic_measure(md: dict, weighting: str = "orbit_size") -> np.ndarray:
    """Probability weight on semantic sectors.

    ``orbit_size`` weights an orbit by the number of primaries it contains, which
    is the honest measure when the simple-current action has fixed points; the
    uniform measure is recorded alongside it as a secondary convention.
    """
    sizes = np.array(md["orbit_sizes"], dtype=float)
    if weighting == "uniform":
        return np.full(len(sizes), 1.0 / len(sizes))
    return sizes / sizes.sum()


def theory_semantic_record(n: int, k: int) -> dict:
    md = modular_data(n, k)
    pq = orbit_probabilities(md)
    d = intrinsic_semantic_distances(pq)
    return dict(md=md, p_orbit=pq, d_intrinsic=d,
                qdim=quantum_dimensions(md),
                orbit_qdim=orbit_quantum_dimension_feature(md),
                mu_orbit_size=semantic_measure(md, "orbit_size"),
                mu_uniform=semantic_measure(md, "uniform"),
                checks=dict(primary=verify_modular_probabilities(md),
                            orbit=verify_orbit_probabilities(pq)))
