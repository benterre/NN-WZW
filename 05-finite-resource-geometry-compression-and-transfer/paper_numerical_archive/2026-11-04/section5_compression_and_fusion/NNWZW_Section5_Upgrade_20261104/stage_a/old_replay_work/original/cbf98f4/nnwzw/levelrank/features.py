"""Architecture-native local features and semantic representative averaging.

Features come from a primary's own Dynkin labels via the frozen
``nnwzw.interface.level_rank_features`` module, which is structurally unable to
see fusion coefficients, modular data, orbit ids or targets.  Nothing here
widens that interface.
"""
from __future__ import annotations

import itertools

import numpy as np

from ..interface.level_rank_features import FEATURE_SETS
from .backend import load_backend

DEFAULT_FEATURE_SET = "full_local"


def dynkin_labels(theory, n: int):
    backend = load_backend()
    out = []
    for part in theory.parts:
        padded = list(backend._pad_full(part, n - 1)) + [0]
        out.append(tuple(padded[j] - padded[j + 1] for j in range(n - 1)))
    return out


def local_features(theory, n: int, k: int, name: str = DEFAULT_FEATURE_SET) -> np.ndarray:
    """One feature row per local primary."""
    fn = FEATURE_SETS[name]
    return np.array([fn(lbl, n, k) for lbl in dynkin_labels(theory, n)], float)


def _enumerate_rows(orbits, tensor, q):
    """Every primary triple, grouped by its semantic orbit triple, in a
    canonical primary-index order so a semantic relabelling permutes unit
    labels without reshuffling training rows."""
    units, prim, ys = [], [], []
    for unit in sorted(itertools.product(range(q), repeat=3)):
        a, b, c = unit
        for i in orbits[a]:
            for j in orbits[b]:
                for l in orbits[c]:
                    units.append(unit)
                    prim.append((i, j, l))
                    ys.append(float(tensor[unit]))
    order = sorted(range(len(prim)), key=lambda x: prim[x])
    return ([units[x] for x in order], [prim[x] for x in order],
            np.array([ys[x] for x in order], float))


def slot_rows(orbits, feats: np.ndarray, tensor, q):
    """Rows as three per-slot feature blocks -- what the symmetric-triple MLP
    consumes, since it encodes each primary before symmetrising."""
    units, prim, y = _enumerate_rows(orbits, tensor, q)
    z = [np.array([feats[p[s]] for p in prim], float) for s in range(3)]
    return units, z, y


def triple_polynomial_rows(orbits, feats: np.ndarray, tensor, q):
    """Rows under the permutation-symmetric triple map
    ``[sum z, sum_{i<j} z_i z_j, z_1 z_2 z_3]`` -- what the ridge student
    consumes directly."""
    units, z, y = slot_rows(orbits, feats, tensor, q)
    x = np.concatenate([z[0] + z[1] + z[2],
                        z[0] * z[1] + z[0] * z[2] + z[1] * z[2],
                        z[0] * z[1] * z[2]], axis=1)
    return units, x, y


def relabelled_orbits(theory, sigma):
    """Orbit list under a semantic relabelling: the orbit that was ``o`` is now
    indexed ``sigma[o]`` and holds the same local primaries."""
    out = [None] * len(theory.orbits)
    for o, orbit in enumerate(theory.orbits):
        out[sigma[o]] = orbit
    return out


def unit_means(pred: np.ndarray, units, keys):
    """Semantic prediction = mean over the local representative triples of a
    semantic unit.  This is the only place representatives are collapsed."""
    index = {}
    for i, u in enumerate(units):
        index.setdefault(u, []).append(i)
    return {u: float(pred[index[u]].mean()) for u in keys}


def unit_representative_variance(pred: np.ndarray, units, keys) -> float:
    index = {}
    for i, u in enumerate(units):
        index.setdefault(u, []).append(i)
    return float(np.mean([pred[index[u]].var() for u in keys]))


def semantic_scores(mu: dict, exact: dict, keys) -> dict:
    """Target semantic MAE / RMSE / exact-rounded accuracy / support accuracy."""
    p = np.array([mu[u] for u in keys], float)
    y = np.array([exact[u] for u in keys], float)
    rounded = np.clip(np.sign(p) * np.floor(np.abs(p) + 0.5), 0, None)
    return {
        "mae": float(np.mean(np.abs(p - y))),
        "rmse": float(np.sqrt(np.mean((p - y) ** 2))),
        "exact_rounded_accuracy": float(np.mean(rounded == y)),
        "support_accuracy": float(np.mean((p > 0.5) == (y > 0.5))),
    }


def constant_baseline_mae(exact: dict, keys) -> float:
    """MAE of the MAE-optimal constant predictor, which is the *median* of the
    target values -- not the mean."""
    y = np.array([exact[u] for u in keys], float)
    return float(np.mean(np.abs(np.median(y) - y)))
