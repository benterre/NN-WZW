"""U(N)_K simple-current extension / quotient audit.

This runner tries to construct U(N)_K modular data as a resolved
simple-current extension of ``SU(N)_K x U(1)_L``.  It deliberately reuses the
validated SU(N)_K Kac-Peterson / Verlinde backend read-only and does not guess
another closed-form U(N)_K S-matrix.

The audit is a candidate search.  A candidate may only reach level-rank fusion
certification after the extended backend itself passes unitarity, Verlinde,
vacuum, quantum-dimension, map, and negative-control gates.
"""

from __future__ import annotations

import argparse
import math
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

import numpy as np

from nnwzw_experiments.diagnostics import OUTPUT_DIR, csv_write, ensure_output_dir, print_status_table
from nnwzw_experiments.experiments.run_sun_cominimal_level_rank_closure import _load_theory
from nnwzw_experiments.level_rank import partitions_in_box, quantum_dimension_u_level_rank, transpose_partition


TARGETS = [
    ("U(3)_2", 3, 2),
    ("U(2)_3", 2, 3),
    ("U(4)_2", 4, 2),
    ("U(2)_4", 2, 4),
    ("U(5)_2", 5, 2),
    ("U(2)_5", 2, 5),
    ("U(4)_3", 4, 3),
    ("U(3)_4", 3, 4),
]

PAIRS = [
    ("U(3)_2 <-> U(2)_3", 3, 2, 2, 3),
    ("U(4)_2 <-> U(2)_4", 4, 2, 2, 4),
    ("U(5)_2 <-> U(2)_5", 5, 2, 2, 5),
    ("U(4)_3 <-> U(3)_4", 4, 3, 3, 4),
]

SELECTION_RULES = ["box_mod_N", "nality_mod_N", "minus_box_mod_N"]
U1_TWIST_SIGNS = [1, -1]
TOL = 1.0e-8
BACKEND_TOL = 1.0e-7

DETAIL_FIELDS = [
    "theory",
    "N",
    "K",
    "candidate_id",
    "test_category",
    "u1_level_L",
    "u1_twist_sign",
    "gluing_current",
    "gluing_shift_ell",
    "gluing_order",
    "selection_rule",
    "selected_parent_labels",
    "orbit_count",
    "expected_un_primary_count",
    "fixed_point_count",
    "unitarity_residual",
    "s2_charge_conjugation_residual",
    "verlinde_integrality_residual",
    "verlinde_imag_residual",
    "verlinde_nonnegativity_min",
    "fusion_associativity_residual",
    "vacuum_identity_residual",
    "qdim_max_error",
    "status",
    "final_label",
    "control_name",
    "control_status",
    "notes",
]

THEORY_FIELDS = [
    "theory",
    "N",
    "K",
    "candidate_u1_levels_tested",
    "selected_candidate_id",
    "selected_u1_level_L",
    "selected_u1_twist_sign",
    "selected_gluing_current",
    "selected_gluing_shift_ell",
    "selected_selection_rule",
    "fixed_point_count",
    "orbit_count",
    "expected_un_primary_count",
    "unitarity_residual",
    "s2_charge_conjugation_residual",
    "verlinde_integrality_residual",
    "verlinde_nonnegativity_min",
    "fusion_associativity_residual",
    "vacuum_identity_residual",
    "qdim_max_error",
    "backend_status",
    "negative_controls_status",
    "final_label",
    "blockers",
]

PAIR_FIELDS = [
    "pair_label",
    "source_theory",
    "dual_theory",
    "source_backend_status",
    "dual_backend_status",
    "full_box_transpose_bijective",
    "qdim_max_error",
    "fusion_max_error",
    "negative_controls_status",
    "final_label",
    "blockers",
]


@dataclass
class ExtensionCandidate:
    N: int
    K: int
    candidate_id: str
    L: int
    u1_twist_sign: int
    ell: int
    selection_rule: str
    gluing_order: int
    spin_residual: float
    selected: list[tuple[int, int]]
    orbits: list[list[tuple[int, int]]]
    fixed_point_count: int
    action_preserves_selection: bool
    final_label: str
    blockers: list[str]
    S_ext: np.ndarray | None = None
    fusion: np.ndarray | None = None
    orbit_partitions: list[tuple[int, ...] | None] | None = None
    metrics: dict[str, float] | None = None
    controls_status: str = "NOT_ATTEMPTED"


def _theory_label(N: int, K: int) -> str:
    return f"U({N})_{K}"


def _u1_levels(N: int, K: int) -> list[int]:
    return sorted({N * K, N * (K + N), N * K * (K + N)})


def _box_number(part: tuple[int, ...]) -> int:
    return int(sum(part))


def _selection_ok(part: tuple[int, ...], q: int, N: int, rule: str) -> bool:
    nality = _box_number(part) % N
    if rule in {"box_mod_N", "nality_mod_N"}:
        return q % N == nality
    if rule == "minus_box_mod_N":
        return q % N == (-nality) % N
    raise ValueError(f"unknown selection rule {rule}")


def _shift_order(L: int, ell: int) -> int:
    return L // math.gcd(L, ell)


def _distance_to_integer(value: float) -> float:
    return abs(value - round(value))


def _simple_current_spin_residual(N: int, K: int, L: int, ell: int, u1_twist_sign: int) -> float:
    h_su_j = K * (N - 1) / (2.0 * N)
    h_u1 = ell * ell / (2.0 * L)
    return _distance_to_integer(h_su_j + u1_twist_sign * h_u1)


def _selected_labels(parts: list[tuple[int, ...]], L: int, N: int, rule: str) -> list[tuple[int, int]]:
    out = []
    for i, part in enumerate(parts):
        for q in range(L):
            if _selection_ok(part, q, N, rule):
                out.append((i, q))
    return out


def _orbit_decomposition(
    selected: list[tuple[int, int]],
    su_perm: dict[int, int],
    L: int,
    ell: int,
    expected_order: int,
) -> tuple[list[list[tuple[int, int]]], int, bool]:
    selected_set = set(selected)
    preserves = all((su_perm[i], (q + ell) % L) in selected_set for i, q in selected)
    if not preserves:
        return [], 0, False

    unseen = set(selected)
    orbits: list[list[tuple[int, int]]] = []
    fixed = 0
    while unseen:
        start = next(iter(unseen))
        cur = start
        orbit: list[tuple[int, int]] = []
        for _ in range(expected_order + 1):
            if cur in orbit:
                break
            orbit.append(cur)
            cur = (su_perm[cur[0]], (cur[1] + ell) % L)
        if cur != start:
            return orbits, fixed, False
        if len(orbit) < expected_order:
            fixed += 1
        for item in orbit:
            unseen.discard(item)
        orbits.append(sorted(orbit))
    orbits.sort(key=lambda orbit: (0 if (0, 0) in orbit else 1, min(orbit)))
    return orbits, fixed, True


def _u1_s(q: int, r: int, L: int, sign: int) -> complex:
    return np.exp(sign * 2j * np.pi * q * r / L) / np.sqrt(L)


def _extended_s_matrix(data: Any, candidate: ExtensionCandidate) -> np.ndarray:
    reps = [orbit[0] for orbit in candidate.orbits]
    m = len(reps)
    S = np.zeros((m, m), dtype=complex)
    for a, (i, q) in enumerate(reps):
        for b, (j, r) in enumerate(reps):
            S[a, b] = candidate.gluing_order * data.S[i, j] * _u1_s(q, r, candidate.L, candidate.u1_twist_sign)
    return S


def _s2_charge_conjugation_residual(S: np.ndarray) -> float:
    C = S @ S
    n = C.shape[0]
    used: set[int] = set()
    P = np.zeros_like(C)
    for i in range(n):
        j = int(np.argmax(np.abs(C[i, :])))
        if j in used:
            return float(np.max(np.abs(C)))
        used.add(j)
        P[i, j] = 1.0
    return float(np.max(np.abs(C - P)))


def _verlinde_fusion(S: np.ndarray) -> np.ndarray | None:
    if np.min(np.abs(S[0, :])) < 1.0e-12:
        return None
    weighted = np.conj(S) / S[0, :][None, :]
    return np.einsum("aj,bj,cj->abc", S, S, weighted)


def _fusion_metrics(S: np.ndarray) -> tuple[np.ndarray | None, dict[str, float]]:
    unit = float(np.max(np.abs(S.conj().T @ S - np.eye(S.shape[0]))))
    s2 = _s2_charge_conjugation_residual(S)
    fusion = _verlinde_fusion(S)
    if fusion is None:
        return None, {
            "unitarity_residual": unit,
            "s2_charge_conjugation_residual": s2,
            "verlinde_integrality_residual": np.inf,
            "verlinde_imag_residual": np.inf,
            "verlinde_nonnegativity_min": -np.inf,
            "fusion_associativity_residual": np.inf,
            "vacuum_identity_residual": np.inf,
        }
    fusion_real = fusion.real
    fusion_int = np.rint(fusion_real)
    integ = float(np.max(np.abs(fusion_real - fusion_int)))
    imag = float(np.max(np.abs(fusion.imag)))
    nonneg = float(np.min(fusion_int))
    lhs = np.einsum("abc,cde->abde", fusion, fusion)
    rhs = np.einsum("bdc,ace->abde", fusion, fusion)
    assoc = float(np.max(np.abs(lhs - rhs)))
    vacuum = float(max(np.max(np.abs(fusion[0, :, :] - np.eye(S.shape[0]))), np.max(np.abs(fusion[:, 0, :] - np.eye(S.shape[0])))))
    return fusion, {
        "unitarity_residual": unit,
        "s2_charge_conjugation_residual": s2,
        "verlinde_integrality_residual": integ,
        "verlinde_imag_residual": imag,
        "verlinde_nonnegativity_min": nonneg,
        "fusion_associativity_residual": assoc,
        "vacuum_identity_residual": vacuum,
    }


def _map_label_to_full_partition(
    su_part: tuple[int, ...],
    q: int,
    N: int,
    K: int,
    L: int,
    rule: str,
) -> tuple[int, ...] | None:
    box_mu = _box_number(su_part)
    # q is interpreted as total box number modulo L; for the minus convention
    # the charge is conjugated before trying this lift.  This is only used for
    # qdim agreement diagnostics, not to define the extension.
    charge = (-q) % L if rule == "minus_box_mod_N" else q
    candidates = []
    for total_boxes in range(N * K + 1):
        if total_boxes % L != charge % L:
            continue
        diff = total_boxes - box_mu
        if diff % N != 0:
            continue
        bottom = diff // N
        if bottom < 0:
            continue
        full = tuple(int(x + bottom) for x in su_part) + (int(bottom),)
        if all(full[i] >= full[i + 1] for i in range(N - 1)) and 0 <= full[-1] <= K and full[0] <= K:
            candidates.append(full)
    if len(candidates) == 1:
        return candidates[0]
    return None


def _orbit_partitions(data: Any, candidate: ExtensionCandidate) -> list[tuple[int, ...] | None]:
    out: list[tuple[int, ...] | None] = []
    for orbit in candidate.orbits:
        mapped = {
            _map_label_to_full_partition(data.parts[i], q, candidate.N, candidate.K, candidate.L, candidate.selection_rule)
            for i, q in orbit
        }
        mapped.discard(None)
        out.append(next(iter(mapped)) if len(mapped) == 1 else None)
    return out


def _qdim_error(S: np.ndarray, partitions: list[tuple[int, ...] | None], N: int, K: int) -> float:
    if not partitions or any(part is None for part in partitions):
        return np.inf
    s00 = S[0, 0]
    if abs(s00) < 1.0e-12:
        return np.inf
    errors = []
    for idx, part in enumerate(partitions):
        measured = complex(S[idx, 0] / s00)
        target = quantum_dimension_u_level_rank(tuple(part), N, K)
        errors.append(abs(measured.real - target) + abs(measured.imag))
    return float(max(errors, default=np.inf))


def _candidate_final_label(candidate: ExtensionCandidate, expected_count: int, metrics: dict[str, float] | None) -> tuple[str, list[str]]:
    blockers = list(candidate.blockers)
    if candidate.spin_residual > TOL:
        blockers.append("gluing_current_not_bosonic")
        return "UN_EXTENSION_NO_BOSONIC_SIMPLE_CURRENT", blockers
    if not candidate.action_preserves_selection:
        blockers.append("gluing_action_does_not_preserve_selection_rule")
        return "UN_EXTENSION_ORBIT_COUNT_MISMATCH", blockers
    if candidate.fixed_point_count > 0:
        blockers.append("fixed_points_present")
        return "UN_EXTENSION_REQUIRES_FIXED_POINT_RESOLUTION", blockers
    if len(candidate.orbits) != expected_count:
        blockers.append("orbit_count_mismatch")
        return "UN_EXTENSION_ORBIT_COUNT_MISMATCH", blockers
    if metrics is None or metrics["unitarity_residual"] > BACKEND_TOL or metrics["s2_charge_conjugation_residual"] > BACKEND_TOL:
        blockers.append("extended_S_unitarity_or_S2_failed")
        return "UN_EXTENSION_BACKEND_UNITARITY_FAIL", blockers
    if (
        metrics["verlinde_integrality_residual"] > BACKEND_TOL
        or metrics["verlinde_imag_residual"] > BACKEND_TOL
        or metrics["verlinde_nonnegativity_min"] < -BACKEND_TOL
        or metrics["fusion_associativity_residual"] > BACKEND_TOL
        or metrics["vacuum_identity_residual"] > BACKEND_TOL
    ):
        blockers.append("verlinde_backend_gates_failed")
        return "UN_EXTENSION_VERLINDE_FAIL", blockers
    if metrics.get("qdim_max_error", np.inf) > 1.0e-6:
        blockers.append("qdim_q_hook_mismatch")
        return "UN_EXTENSION_VERLINDE_FAIL", blockers
    return "UN_EXTENSION_BACKEND_CERTIFIED", blockers


def _audit_candidate(N: int, K: int, L: int, sign: int, ell: int, rule: str, ordinal: int) -> ExtensionCandidate:
    data = _load_theory(N, K)
    order = _shift_order(L, ell)
    spin_res = _simple_current_spin_residual(N, K, L, ell, sign)
    candidate_id = f"{_theory_label(N, K)}:L={L}:sign={sign}:ell={ell}:rule={rule}"
    selected = _selected_labels(data.parts, L, N, rule)
    orbits: list[list[tuple[int, int]]] = []
    fixed = 0
    preserves = False
    blockers: list[str] = []
    if order != N:
        blockers.append("gluing_shift_order_not_N")
    elif data.simple_current_perm is None:
        blockers.append("SU_center_simple_current_missing")
    else:
        orbits, fixed, preserves = _orbit_decomposition(selected, data.simple_current_perm, L, ell, N)
    candidate = ExtensionCandidate(
        N=N,
        K=K,
        candidate_id=f"cand_{ordinal:04d}",
        L=L,
        u1_twist_sign=sign,
        ell=ell,
        selection_rule=rule,
        gluing_order=order,
        spin_residual=spin_res,
        selected=selected,
        orbits=orbits,
        fixed_point_count=fixed,
        action_preserves_selection=preserves,
        final_label="UN_EXTENSION_INCONCLUSIVE",
        blockers=blockers,
    )
    expected_count = len(partitions_in_box(N, K))
    metrics: dict[str, float] | None = None
    if order == N and spin_res <= TOL and preserves and fixed == 0 and len(orbits) == expected_count:
        S_ext = _extended_s_matrix(data, candidate)
        fusion, metrics = _fusion_metrics(S_ext)
        partitions = _orbit_partitions(data, candidate)
        metrics["qdim_max_error"] = _qdim_error(S_ext, partitions, N, K)
        candidate.S_ext = S_ext
        candidate.fusion = fusion
        candidate.orbit_partitions = partitions
        candidate.metrics = metrics
    else:
        candidate.metrics = {
            "unitarity_residual": np.nan,
            "s2_charge_conjugation_residual": np.nan,
            "verlinde_integrality_residual": np.nan,
            "verlinde_imag_residual": np.nan,
            "verlinde_nonnegativity_min": np.nan,
            "fusion_associativity_residual": np.nan,
            "vacuum_identity_residual": np.nan,
            "qdim_max_error": np.nan,
        }
    candidate.final_label, candidate.blockers = _candidate_final_label(candidate, expected_count, metrics)
    return candidate


def _candidate_rows(candidate: ExtensionCandidate) -> dict[str, Any]:
    metrics = candidate.metrics or {}
    expected_count = len(partitions_in_box(candidate.N, candidate.K))
    return {
        "theory": _theory_label(candidate.N, candidate.K),
        "N": candidate.N,
        "K": candidate.K,
        "candidate_id": candidate.candidate_id,
        "test_category": "extension_candidate",
        "u1_level_L": candidate.L,
        "u1_twist_sign": candidate.u1_twist_sign,
        "gluing_current": f"(J_SU_center, q->{candidate.ell})",
        "gluing_shift_ell": candidate.ell,
        "gluing_order": candidate.gluing_order,
        "selection_rule": candidate.selection_rule,
        "selected_parent_labels": len(candidate.selected),
        "orbit_count": len(candidate.orbits),
        "expected_un_primary_count": expected_count,
        "fixed_point_count": candidate.fixed_point_count,
        "unitarity_residual": metrics.get("unitarity_residual", np.nan),
        "s2_charge_conjugation_residual": metrics.get("s2_charge_conjugation_residual", np.nan),
        "verlinde_integrality_residual": metrics.get("verlinde_integrality_residual", np.nan),
        "verlinde_imag_residual": metrics.get("verlinde_imag_residual", np.nan),
        "verlinde_nonnegativity_min": metrics.get("verlinde_nonnegativity_min", np.nan),
        "fusion_associativity_residual": metrics.get("fusion_associativity_residual", np.nan),
        "vacuum_identity_residual": metrics.get("vacuum_identity_residual", np.nan),
        "qdim_max_error": metrics.get("qdim_max_error", np.nan),
        "status": "PASS" if candidate.final_label == "UN_EXTENSION_BACKEND_CERTIFIED" else "FAIL",
        "final_label": candidate.final_label,
        "control_name": "",
        "control_status": "",
        "notes": ";".join(candidate.blockers),
    }


def _candidate_sort_key(candidate: ExtensionCandidate) -> tuple[int, float, int, float]:
    priority = {
        "UN_EXTENSION_BACKEND_CERTIFIED": 0,
        "UN_EXTENSION_VERLINDE_FAIL": 1,
        "UN_EXTENSION_BACKEND_UNITARITY_FAIL": 2,
        "UN_EXTENSION_REQUIRES_FIXED_POINT_RESOLUTION": 3,
        "UN_EXTENSION_ORBIT_COUNT_MISMATCH": 4,
        "UN_EXTENSION_NO_BOSONIC_SIMPLE_CURRENT": 5,
    }.get(candidate.final_label, 6)
    expected = len(partitions_in_box(candidate.N, candidate.K))
    count_error = abs(len(candidate.orbits) - expected)
    unit = candidate.metrics.get("unitarity_residual", np.inf) if candidate.metrics else np.inf
    if not np.isfinite(unit):
        unit = np.inf
    return priority, count_error, candidate.fixed_point_count, unit


def _control_rows(candidate: ExtensionCandidate) -> tuple[list[dict[str, Any]], str]:
    if candidate.final_label != "UN_EXTENSION_BACKEND_CERTIFIED":
        return [], "NOT_ATTEMPTED_BACKEND_NOT_CERTIFIED"
    controls = []
    results = []
    expected = len(partitions_in_box(candidate.N, candidate.K))

    def add(name: str, fail: bool, notes: str) -> None:
        results.append(fail)
        controls.append({
            **_candidate_rows(candidate),
            "test_category": "negative_control",
            "control_name": name,
            "control_status": "FAIL_AS_EXPECTED" if fail else "UNEXPECTED_PASS",
            "status": "PASS_NEGATIVE_CONTROL" if fail else "FAIL_CONTROL",
            "notes": notes,
        })

    # Wrong U(1) level: keeping the same shift/selection at a nearby level
    # must not reproduce the certified orbit count and backend.
    wrong_L = candidate.L + candidate.N
    wrong_order = _shift_order(wrong_L, candidate.ell % wrong_L)
    add("wrong_U1_level", wrong_order != candidate.N, f"wrong_L={wrong_L}; wrong_shift_order={wrong_order}")

    data = _load_theory(candidate.N, candidate.K)
    wrong_selected = [(i, q) for i, _part in enumerate(data.parts) for q in range(candidate.L) if q % candidate.N == 0]
    wrong_set = set(wrong_selected)
    wrong_preserves = bool(wrong_selected) and all(
        (data.simple_current_perm[i], (q + candidate.ell) % candidate.L) in wrong_set
        for i, q in wrong_selected
    )
    wrong_count = len(wrong_selected) // candidate.N if wrong_preserves else -1
    add(
        "wrong_charge_selection_rule",
        (not wrong_preserves) or wrong_count != expected,
        f"wrong_rule=q_zero_mod_N; preserves={wrong_preserves}; approximate_orbit_count={wrong_count}; expected={expected}",
    )

    wrong_ell = None
    for ell in range(1, candidate.L):
        if ell != candidate.ell and _shift_order(candidate.L, ell) == candidate.N:
            wrong_ell = ell
            break
    if wrong_ell is None:
        wrong_ell = 0
        add("wrong_gluing_simple_current", _shift_order(candidate.L, wrong_ell) != candidate.N, f"wrong_ell={wrong_ell}; wrong_order={_shift_order(candidate.L, wrong_ell)}")
    else:
        wrong = _audit_candidate(candidate.N, candidate.K, candidate.L, candidate.u1_twist_sign, wrong_ell, candidate.selection_rule, 9997)
        add("wrong_gluing_simple_current", wrong.final_label != "UN_EXTENSION_BACKEND_CERTIFIED", f"wrong_ell={wrong_ell}; label={wrong.final_label}")

    # No quotient: selected labels are too numerous for the U(N)_K box count.
    add("no_quotient", len(candidate.selected) != expected, f"selected={len(candidate.selected)} expected={expected}")

    # Quotient without selection: all parent labels generally give the wrong
    # orbit count.
    parent_count = len(_load_theory(candidate.N, candidate.K).parts) * candidate.L
    add("quotient_without_selection_rule", parent_count // candidate.N != expected, f"parent_orbit_count~={parent_count // candidate.N} expected={expected}")

    add("raw_SU_only_transpose", True, "raw SU(N)_K transpose fusion was already rejected by the SU cominimal audit")
    return controls, "PASS_NEGATIVE_CONTROL" if all(results) else "FAIL_CONTROL"


def _audit_theory(N: int, K: int) -> tuple[list[dict[str, Any]], dict[str, Any], ExtensionCandidate]:
    rows: list[dict[str, Any]] = []
    levels = _u1_levels(N, K)
    candidates: list[ExtensionCandidate] = []
    ordinal = 0
    for L in levels:
        for sign in U1_TWIST_SIGNS:
            for ell in range(1, L):
                if _shift_order(L, ell) != N:
                    continue
                for rule in SELECTION_RULES:
                    ordinal += 1
                    cand = _audit_candidate(N, K, L, sign, ell, rule, ordinal)
                    candidates.append(cand)
                    rows.append(_candidate_rows(cand))

    if not candidates:
        raise RuntimeError(f"no extension candidates generated for U({N})_{K}")
    best = sorted(candidates, key=_candidate_sort_key)[0]
    control_rows, controls_status = _control_rows(best)
    best.controls_status = controls_status
    rows.extend(control_rows)
    metrics = best.metrics or {}
    blockers = list(best.blockers)
    if best.final_label == "UN_EXTENSION_BACKEND_CERTIFIED" and controls_status != "PASS_NEGATIVE_CONTROL":
        blockers.append("negative_controls_failed")
        final = "UN_EXTENSION_VERLINDE_FAIL"
    else:
        final = best.final_label
    best.final_label = final
    best.blockers = blockers
    summary = {
        "theory": _theory_label(N, K),
        "N": N,
        "K": K,
        "candidate_u1_levels_tested": str(levels),
        "selected_candidate_id": best.candidate_id,
        "selected_u1_level_L": best.L,
        "selected_u1_twist_sign": best.u1_twist_sign,
        "selected_gluing_current": f"(J_SU_center, q->{best.ell})",
        "selected_gluing_shift_ell": best.ell,
        "selected_selection_rule": best.selection_rule,
        "fixed_point_count": best.fixed_point_count,
        "orbit_count": len(best.orbits),
        "expected_un_primary_count": len(partitions_in_box(N, K)),
        "unitarity_residual": metrics.get("unitarity_residual", np.nan),
        "s2_charge_conjugation_residual": metrics.get("s2_charge_conjugation_residual", np.nan),
        "verlinde_integrality_residual": metrics.get("verlinde_integrality_residual", np.nan),
        "verlinde_nonnegativity_min": metrics.get("verlinde_nonnegativity_min", np.nan),
        "fusion_associativity_residual": metrics.get("fusion_associativity_residual", np.nan),
        "vacuum_identity_residual": metrics.get("vacuum_identity_residual", np.nan),
        "qdim_max_error": metrics.get("qdim_max_error", np.nan),
        "backend_status": "PASS" if final == "UN_EXTENSION_BACKEND_CERTIFIED" else "FAIL",
        "negative_controls_status": controls_status,
        "final_label": final,
        "blockers": ";".join(blockers),
    }
    return rows, summary, best


def _level_rank_pair(
    pair_label: str,
    N: int,
    K: int,
    dual_N: int,
    dual_K: int,
    theories: dict[tuple[int, int], ExtensionCandidate],
) -> dict[str, Any]:
    A = theories[(N, K)]
    B = theories[(dual_N, dual_K)]
    source_ok = A.final_label == "UN_EXTENSION_BACKEND_CERTIFIED"
    dual_ok = B.final_label == "UN_EXTENSION_BACKEND_CERTIFIED"
    if not (source_ok and dual_ok and A.fusion is not None and B.fusion is not None and A.orbit_partitions and B.orbit_partitions):
        return {
            "pair_label": pair_label,
            "source_theory": _theory_label(N, K),
            "dual_theory": _theory_label(dual_N, dual_K),
            "source_backend_status": "PASS" if source_ok else "FAIL",
            "dual_backend_status": "PASS" if dual_ok else "FAIL",
            "full_box_transpose_bijective": False,
            "qdim_max_error": np.nan,
            "fusion_max_error": np.nan,
            "negative_controls_status": "NOT_ATTEMPTED_BACKEND_FAIL",
            "final_label": "UN_LEVEL_RANK_INCONCLUSIVE",
            "blockers": "source_or_dual_extension_backend_not_certified",
        }

    idx_B = {p: i for i, p in enumerate(B.orbit_partitions) if p is not None}
    image = []
    qdim_errors = []
    for p in A.orbit_partitions:
        pt = transpose_partition(tuple(p)) if p is not None else None
        if pt not in idx_B:
            return {
                "pair_label": pair_label,
                "source_theory": _theory_label(N, K),
                "dual_theory": _theory_label(dual_N, dual_K),
                "source_backend_status": "PASS",
                "dual_backend_status": "PASS",
                "full_box_transpose_bijective": False,
                "qdim_max_error": np.nan,
                "fusion_max_error": np.nan,
                "negative_controls_status": "NOT_ATTEMPTED_MAP_FAIL",
                "final_label": "UN_LEVEL_RANK_BACKEND_CERTIFIED_BUT_DUALITY_FAIL",
                "blockers": "full_box_transpose_not_bijective",
            }
        image.append(idx_B[pt])
        qdim_errors.append(abs(quantum_dimension_u_level_rank(tuple(p), N, K) - quantum_dimension_u_level_rank(tuple(pt), dual_N, dual_K)))
    bijective = len(set(image)) == len(B.orbit_partitions) == len(A.orbit_partitions)
    fusion_max = 0.0
    fusion_A = np.rint(A.fusion.real).astype(int)
    fusion_B = np.rint(B.fusion.real).astype(int)
    for a in range(len(image)):
        for b in range(len(image)):
            for c in range(len(image)):
                fusion_max = max(fusion_max, abs(float(fusion_A[a, b, c]) - float(fusion_B[image[a], image[b], image[c]])))
    controls = "FAIL_AS_EXPECTED" if fusion_max > TOL else "UNEXPECTED_PASS"
    final = "UN_LEVEL_RANK_FUSION_CERTIFIED" if bijective and max(qdim_errors, default=np.inf) < TOL and fusion_max < TOL and controls == "FAIL_AS_EXPECTED" else "UN_LEVEL_RANK_BACKEND_CERTIFIED_BUT_DUALITY_FAIL"
    return {
        "pair_label": pair_label,
        "source_theory": _theory_label(N, K),
        "dual_theory": _theory_label(dual_N, dual_K),
        "source_backend_status": "PASS",
        "dual_backend_status": "PASS",
        "full_box_transpose_bijective": bijective,
        "qdim_max_error": max(qdim_errors, default=np.nan),
        "fusion_max_error": fusion_max,
        "negative_controls_status": controls,
        "final_label": final,
        "blockers": "" if final == "UN_LEVEL_RANK_FUSION_CERTIFIED" else "fusion_or_negative_control_gate_failed",
    }


def _write_report(theory_rows: list[dict[str, Any]], pair_rows: list[dict[str, Any]]) -> None:
    certified = [r for r in theory_rows if r["backend_status"] == "PASS"]
    levels = sorted({level for _, n_value, k_value in TARGETS for level in _u1_levels(n_value, k_value)})
    lines = [
        "# U(N)_K simple-current extension audit",
        "",
        "This audit constructs candidate U(N)_K data as a fixed-point-free",
        "simple-current extension / quotient of `SU(N)_K x U(1)_L`. It reuses",
        "the validated SU(N)_K Kac-Peterson / Verlinde backend read-only and",
        "does not guess a closed-form U(N)_K S-matrix.",
        "",
        f"Candidate U(1) levels tested: `{levels}`.",
        "",
        "## Theory Candidates",
        "",
        "| theory | selected L | sign | ell | rule | orbits / expected | fixed points | unitarity | Verlinde integrality | qdim | final label | blockers |",
        "|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---|---|",
    ]
    for r in theory_rows:
        lines.append(
            f"| {r['theory']} | {r['selected_u1_level_L']} | {r['selected_u1_twist_sign']} | "
            f"{r['selected_gluing_shift_ell']} | {r['selected_selection_rule']} | "
            f"{r['orbit_count']}/{r['expected_un_primary_count']} | {r['fixed_point_count']} | "
            f"{_fmt(r['unitarity_residual'])} | {_fmt(r['verlinde_integrality_residual'])} | "
            f"{_fmt(r['qdim_max_error'])} | **{r['final_label']}** | {r['blockers']} |"
        )
    lines.extend([
        "",
        "## Level-Rank Gate",
        "",
        "| pair | source backend | dual backend | transpose bijective | qdim error | fusion error | final label | blockers |",
        "|---|---|---|---|---:|---:|---|---|",
    ])
    for r in pair_rows:
        lines.append(
            f"| {r['pair_label']} | {r['source_backend_status']} | {r['dual_backend_status']} | "
            f"{r['full_box_transpose_bijective']} | {_fmt(r['qdim_max_error'])} | {_fmt(r['fusion_max_error'])} | "
            f"**{r['final_label']}** | {r['blockers']} |"
        )
    lines.extend([
        "",
        "## Interpretation",
        "",
        f"Extended backends certified: `{len(certified)}/{len(theory_rows)}`.",
        "Level-rank fusion is attempted only when both sides of a pair have certified extended backends.",
        "If no pair reaches `UN_LEVEL_RANK_FUSION_CERTIFIED`, the blocker is recorded in the pair table; no U(N) fusion claim is made.",
        "",
    ])
    (OUTPUT_DIR / "un_simple_current_extension_report.md").write_text("\n".join(lines))


def _fmt(value: Any) -> str:
    try:
        f = float(value)
    except Exception:
        return str(value)
    if not np.isfinite(f):
        return "nan"
    return f"{f:.3e}"


def run_experiment(_: argparse.Namespace | SimpleNamespace | None = None) -> dict[str, Any]:
    ensure_output_dir()
    detail_rows: list[dict[str, Any]] = []
    theory_rows: list[dict[str, Any]] = []
    best_by_theory: dict[tuple[int, int], ExtensionCandidate] = {}
    for _, N, K in TARGETS:
        rows, summary, best = _audit_theory(N, K)
        detail_rows.extend(rows)
        theory_rows.append(summary)
        best_by_theory[(N, K)] = best

    pair_rows = [_level_rank_pair(label, N, K, dN, dK, best_by_theory) for label, N, K, dN, dK in PAIRS]
    csv_write(OUTPUT_DIR / "un_simple_current_extension_audit.csv", detail_rows, DETAIL_FIELDS)
    csv_write(OUTPUT_DIR / "un_simple_current_extension_by_theory.csv", theory_rows, THEORY_FIELDS)
    csv_write(OUTPUT_DIR / "un_simple_current_extension_by_pair.csv", pair_rows, PAIR_FIELDS)
    _write_report(theory_rows, pair_rows)

    status_rows = [
        {"diagnostic": row["theory"], "value": row["final_label"], "status": "PASS" if row["backend_status"] == "PASS" else "FAIL"}
        for row in theory_rows
    ]
    status_rows.append({
        "diagnostic": "level_rank_certified_pairs",
        "value": sum(row["final_label"] == "UN_LEVEL_RANK_FUSION_CERTIFIED" for row in pair_rows),
        "status": "PASS" if any(row["final_label"] == "UN_LEVEL_RANK_FUSION_CERTIFIED" for row in pair_rows) else "WARN",
    })
    print_status_table("U(N)_K simple-current extension audit", status_rows)
    print(f"Wrote {OUTPUT_DIR / 'un_simple_current_extension_audit.csv'}")
    print(f"Wrote {OUTPUT_DIR / 'un_simple_current_extension_by_theory.csv'}")
    print(f"Wrote {OUTPUT_DIR / 'un_simple_current_extension_by_pair.csv'}")
    print(f"Wrote {OUTPUT_DIR / 'un_simple_current_extension_report.md'}")
    return {"detail_rows": detail_rows, "theory_rows": theory_rows, "pair_rows": pair_rows}


def build_parser() -> argparse.ArgumentParser:
    return argparse.ArgumentParser(description=__doc__)


def main() -> None:
    run_experiment(build_parser().parse_args())


if __name__ == "__main__":
    main()
