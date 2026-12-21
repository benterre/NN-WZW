"""Certified-pair loading and exact semantic-tensor construction.

This is the single place where the level-rank experiments touch the frozen
pre-discovery backend.  Everything downstream works with the plain data
structures returned here, so no campaign driver needs to know where the backend
lives or how its internals are spelled.

The backend (``nnwzw_experiments``) is a separate, unversioned research tree.
Its location is resolved, never hard-coded -- see :func:`experiments_root`.
"""
from __future__ import annotations

import csv
import hashlib
import itertools
import os
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]

#: Pairs whose BOTH affine/primary sides and whose cominimal bridge are
#: certified in the frozen backend.  ``left`` is the lower-rank side.
CERTIFIED_PAIRS = (
    ("SU(2)_3 <-> SU(3)_2", (2, 3), (3, 2)),
    ("SU(2)_4 <-> SU(4)_2", (2, 4), (4, 2)),
    ("SU(2)_5 <-> SU(5)_2", (2, 5), (5, 2)),
    ("SU(3)_4 <-> SU(4)_3", (3, 4), (4, 3)),
)

#: Pairs that passed the frozen source-learnability gate, written source ->
#: target.  The other two remain in the exact atlas but are PAIR_NOT_LEARNABLE
#: for the frozen downstream task.
LEARNABLE_PAIRS = (
    ("SU(5)_2 -> SU(2)_5", (2, 5), (5, 2)),
    ("SU(4)_3 -> SU(3)_4", (3, 4), (4, 3)),
)

NOT_LEARNABLE = ("SU(2)_3 <-> SU(3)_2", "SU(2)_4 <-> SU(4)_2")

CERTIFICATION_ARTIFACTS = (
    "sun_neural_primary_certification_by_theory.csv",
    "sun_cominimal_level_rank_closure_by_pair.csv",
    "sun_neural_affine_current_certification.csv",
)

#: Verlinde fusion arrives as floats.  Entries are compared against their
#: nearest integer and the worst residual is recorded before any integer is
#: adopted; integrality of orbit multiplicities is then *verified*, never
#: assumed (the simple-current action is not free on SU(2)_4 <-> SU(4)_2).
ROUNDING_TOLERANCE = 1e-6

_ENV_VAR = "NNWZW_EXPERIMENTS"
_backend_module = None


class BackendNotFound(RuntimeError):
    """The pre-discovery backend tree could not be located."""


def experiments_root(explicit: str | os.PathLike | None = None) -> Path:
    """Locate the ``nnwzw_experiments`` backend tree.

    Resolution order: explicit argument, then ``$NNWZW_EXPERIMENTS``, then a
    sibling of this repository.  Never hard-coded to one machine.
    """
    candidates = []
    if explicit:
        candidates.append(Path(explicit))
    if os.environ.get(_ENV_VAR):
        candidates.append(Path(os.environ[_ENV_VAR]))
    candidates.append(REPO_ROOT.parent / "nnwzw_experiments")
    for cand in candidates:
        cand = cand.expanduser()
        if (cand / "experiments" / "run_sun_cominimal_level_rank_closure.py").exists():
            return cand.resolve()
    raise BackendNotFound(
        "Could not locate the nnwzw_experiments backend tree.\n"
        f"Tried: {', '.join(str(c) for c in candidates)}\n"
        f"Set {_ENV_VAR}=/path/to/nnwzw_experiments, or pass --experiments-root."
    )


def load_backend(explicit: str | os.PathLike | None = None):
    """Import the frozen backend module, resolving its path first."""
    global _backend_module
    if _backend_module is not None and explicit is None:
        return _backend_module
    root = experiments_root(explicit)
    for p in (root.parent, root, root / "experiments"):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))
    import run_sun_cominimal_level_rank_closure as backend  # noqa: E402

    _backend_module = backend
    return backend


def artifact_hashes(explicit=None) -> dict[str, str]:
    root = experiments_root(explicit)
    return {a: hashlib.sha256((root / "outputs" / a).read_bytes()).hexdigest()
            for a in CERTIFICATION_ARTIFACTS}


# --------------------------------------------------------------------------
# certification gates
# --------------------------------------------------------------------------

def certification_rows(explicit=None) -> list[dict]:
    """Re-read the four frozen certification gates for every certified pair.

    Negative controls are certified by *failing* their target, which the
    backend records as ``PASS_NEGATIVE_CONTROL``; both count as passing.
    """
    root = experiments_root(explicit)
    out_dir = root / "outputs"
    by_theory = {r["theory"]: r
                 for r in csv.DictReader((out_dir / CERTIFICATION_ARTIFACTS[0]).open())}
    by_pair = {r["pair_label"]: r
               for r in csv.DictReader((out_dir / CERTIFICATION_ARTIFACTS[1]).open())}
    affine = list(csv.DictReader((out_dir / CERTIFICATION_ARTIFACTS[2]).open()))
    ok_status = ("PASS", "PASS_NEGATIVE_CONTROL")
    rows = []
    for label, left, right in CERTIFIED_PAIRS:
        tl, tr = theory_name(*left), theory_name(*right)
        pair_row = by_pair.get(f"{tr} <-> {tl}") or by_pair.get(f"{tl} <-> {tr}")
        aff = {t: [r for r in affine if r["theory"] == t] for t in (tl, tr)}
        row = {
            "pair": label, "left_theory": tl, "right_theory": tr,
            "left_NK": list(left), "right_NK": list(right),
            "affine_PASS": all(bool(aff[t]) and all(r["status"] in ok_status for r in aff[t])
                               for t in (tl, tr)),
            "affine_rows": {t: len(aff[t]) for t in (tl, tr)},
            "primary_alcove_CERTIFIED": all(
                by_theory[t]["final_label"].endswith("CERTIFIED")
                and int(by_theory[t]["n_weights_tested"])
                == int(by_theory[t]["n_primary_readouts_implemented"])
                for t in (tl, tr)),
            "weights_tested": {t: int(by_theory[t]["n_weights_tested"]) for t in (tl, tr)},
            "cominimal_map_well_defined": pair_row["orbit_map_well_defined"] == "True",
            "cominimal_map_bijective": pair_row["orbit_map_bijective"] == "True",
            "orbit_fusion_PASS": (pair_row["fusion_status"] == "PASS"
                                  and int(pair_row["fusion_mismatches"]) == 0),
            "fusion_triples_total": int(pair_row["fusion_triples_total"]),
            "backend_final_label": pair_row["final_label"],
            "simple_current_orders": [int(pair_row["simple_current_A_order"]),
                                      int(pair_row["simple_current_B_order"])],
        }
        row["all_gates_PASS"] = all(row[k] for k in (
            "affine_PASS", "primary_alcove_CERTIFIED", "cominimal_map_well_defined",
            "cominimal_map_bijective", "orbit_fusion_PASS"))
        rows.append(row)
    return rows


def theory_name(n: int, k: int) -> str:
    return f"SU({n})_{k}"


# --------------------------------------------------------------------------
# exact semantic tensors
# --------------------------------------------------------------------------

def exact_orbit_tensor(theory) -> tuple[dict[tuple[int, int, int], Fraction], float]:
    """Exact orbit-fusion tensor as ``Fraction`` values, plus the worst residual
    between a raw Verlinde entry and its nearest integer."""
    backend = load_backend()
    del backend
    resid = float(np.max(np.abs(theory.fusion - np.rint(theory.fusion))))
    F = np.rint(theory.fusion).astype(np.int64)
    q = len(theory.orbits)
    tensor = {}
    for a, b, c in itertools.product(range(q), repeat=3):
        s = int(F[np.ix_(theory.orbits[a], theory.orbits[b], theory.orbits[c])].sum())
        tensor[(a, b, c)] = Fraction(s, len(theory.orbits[a]) * len(theory.orbits[b]))
    return tensor, resid


def derive_theta(left_theory, right_theory, right_nk) -> tuple[int, ...]:
    """The certified orbit bijection, from the backend's own transpose
    canonicalisation followed by reduction to the dual simple-current orbit."""
    backend = load_backend()
    mapping = {}
    for oid, orbit in enumerate(left_theory.orbits):
        rep = left_theory.parts[orbit[0]]
        canonical, _ = backend._canonicalize_transpose_to_su_weight(rep, right_nk[0])
        key = backend._pad_full(canonical, right_nk[0] - 1)
        idx = right_theory.idx.get(key)
        if idx is None:
            idx = right_theory.idx.get(tuple(x for x in canonical if x > 0))
        mapping[oid] = int(right_theory.orbit_of[idx]) if idx is not None else None
    return tuple(mapping[i] for i in range(len(left_theory.orbits)))


def load_pair(label: str, left_nk, right_nk, experiments_root_path=None) -> dict:
    """Everything the exact experiments need about one certified pair.

    Returns integer numpy tensors (verified integral), the exact ``Fraction``
    tensors, the certified ``theta``, and both backend theory objects.
    """
    backend = load_backend(experiments_root_path)
    left = backend._load_theory(*left_nk)
    right = backend._load_theory(*right_nk)
    m_left_frac, resid_l = exact_orbit_tensor(left)
    m_right_frac, resid_r = exact_orbit_tensor(right)
    resid = max(resid_l, resid_r)
    if resid >= ROUNDING_TOLERANCE:
        raise AssertionError(f"{label}: Verlinde rounding residual {resid} >= {ROUNDING_TOLERANCE}")
    integral = all(v.denominator == 1
                   for v in list(m_left_frac.values()) + list(m_right_frac.values()))
    if not integral:
        raise AssertionError(f"{label}: orbit multiplicities are not integral")
    q = len(left.orbits)
    if q != len(right.orbits):
        raise AssertionError(f"{label}: Q_L != Q_R")
    triples = sorted(itertools.product(range(q), repeat=3))
    m_left = np.zeros((q, q, q), np.int64)
    m_right = np.zeros((q, q, q), np.int64)
    for t in triples:
        m_left[t] = int(m_left_frac[t])
        m_right[t] = int(m_right_frac[t])
    theta = derive_theta(left, right, right_nk)
    if not np.array_equal(m_left, m_right[np.ix_(theta, theta, theta)]):
        raise AssertionError(f"{label}: theta does not intertwine the semantic tensor")
    return {
        "label": label, "left_nk": tuple(left_nk), "right_nk": tuple(right_nk),
        "Q": q, "triples": triples,
        "M_left": m_left, "M_right": m_right,
        "M_left_exact": m_left_frac, "M_right_exact": m_right_frac,
        "theta": theta,
        "left_theory": left, "right_theory": right,
        "local_primaries_left": len(left.parts), "local_primaries_right": len(right.parts),
        "orbit_sizes_left": sorted(len(o) for o in left.orbits),
        "orbit_sizes_right": sorted(len(o) for o in right.orbits),
        "simple_current_free_left": len({len(o) for o in left.orbits}) == 1,
        "simple_current_free_right": len({len(o) for o in right.orbits}) == 1,
        "max_rounding_residual": resid,
        "all_coefficients_integral": integral,
    }
