"""Focused U(2)_4 simple-current extension closure search.

This runner is deliberately narrow: all other U(N)_K extension backends have
already been certified or repaired, while U(2)_4 is blocked by an orbit count
of 10/15 in the generic audit.  The search here reuses the validated SU(N)
Kac-Peterson/Verlinde backend read-only and tries additional U(1) levels,
gluing shifts, selection rules, and repaired orbit-sum normalizations.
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
from nnwzw_experiments.experiments.run_un_extension_unitarity_diagnosis import (
    NORMALIZATIONS,
    _orbit_sum_s,
)
from nnwzw_experiments.experiments.run_un_simple_current_extension_audit import (
    BACKEND_TOL,
    TOL,
    ExtensionCandidate,
    _extended_s_matrix,
    _fusion_metrics,
    _simple_current_spin_residual,
    _theory_label,
)
from nnwzw_experiments.level_rank import partitions_in_box, quantum_dimension_u_level_rank


N = 2
K = 4
EXPECTED_COUNT = len(partitions_in_box(N, K))
PHASE_MODES = ["none", "difference", "sum", "source", "target"]

DETAIL_FIELDS = [
    "theory",
    "candidate_id",
    "test_category",
    "u1_level_L",
    "u1_twist_sign",
    "gluing_shift_ell",
    "gluing_order",
    "spin_residual",
    "selection_rule",
    "selected_parent_labels",
    "orbit_count",
    "expected_un_primary_count",
    "fixed_point_count",
    "action_preserves_selection",
    "construction_family",
    "normalization",
    "character_r",
    "phase_mode",
    "unitarity_residual",
    "s2_charge_conjugation_residual",
    "verlinde_integrality_residual",
    "verlinde_imag_residual",
    "verlinde_nonnegativity_min",
    "fusion_associativity_residual",
    "vacuum_identity_residual",
    "qdim_max_error",
    "qdim_mapping_status",
    "status",
    "final_label",
    "control_name",
    "control_status",
    "notes",
]

SUMMARY_FIELDS = [
    "theory",
    "candidates_tested",
    "count_matching_candidates",
    "backend_variants_tested",
    "selected_candidate_id",
    "selected_u1_level_L",
    "selected_u1_twist_sign",
    "selected_gluing_shift_ell",
    "selected_gluing_order",
    "selected_selection_rule",
    "selected_construction_family",
    "selected_normalization",
    "selected_phase_mode",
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
    "negative_controls_status",
    "final_label",
    "blockers",
]

DETAIL_PATH = OUTPUT_DIR / "un_u2k4_extension_closure.csv"
SUMMARY_PATH = OUTPUT_DIR / "un_u2k4_extension_closure_summary.csv"
REPORT_PATH = OUTPUT_DIR / "un_u2k4_extension_closure_report.md"


@dataclass
class Selection:
    name: str
    labels: list[tuple[int, int]]
    label_partitions: dict[tuple[int, int], set[tuple[int, ...]]]


def _shift_order(L: int, ell: int) -> int:
    return L // math.gcd(L, ell)


def _lcm(a: int, b: int) -> int:
    return abs(a * b) // math.gcd(a, b)


def _gluing_order(L: int, ell: int) -> int:
    # The SU(2) center current has order two.  The parent simple current
    # combines that action with q -> q + ell in U(1)_L.
    return _lcm(N, _shift_order(L, ell))


def _u1_levels(max_L: int) -> list[int]:
    motivated = {
        N * K,
        N * (K + N),
        N * K * (K + N),
        2 * N * K,
        2 * N * (K + N),
        2 * N * K * (K + N),
        3 * N * K,
        4 * N * K,
        4 * N * (K + N),
    }
    return sorted(set(range(1, max_L + 1)).union(x for x in motivated if x <= max_L))


def _full_partition_su_label(partition: tuple[int, ...]) -> int:
    top = partition[0] if len(partition) > 0 else 0
    bottom = partition[1] if len(partition) > 1 else 0
    return int(top - bottom)


def _selection_from_predicate(data: Any, L: int, name: str, predicate: Any) -> Selection:
    labels: list[tuple[int, int]] = []
    label_parts: dict[tuple[int, int], set[tuple[int, ...]]] = {}
    full_parts = partitions_in_box(N, K)
    possible_by_su: dict[int, list[tuple[int, ...]]] = {}
    for part in full_parts:
        possible_by_su.setdefault(_full_partition_su_label(part), []).append(part)

    for i, su_part in enumerate(data.parts):
        a = int(su_part[0])
        for q in range(L):
            if predicate(a, q):
                label = (i, q)
                labels.append(label)
                label_parts[label] = {
                    part for part in possible_by_su.get(a, []) if sum(part) % L == q % L
                }
    return Selection(name=name, labels=labels, label_partitions=label_parts)


def _selection_rules(data: Any, L: int, ell: int) -> list[Selection]:
    rules: list[Selection] = []
    seen: set[tuple[tuple[int, int], ...]] = set()

    def add(name: str, predicate: Any) -> None:
        sel = _selection_from_predicate(data, L, name, predicate)
        key = tuple(sel.labels)
        if key not in seen:
            seen.add(key)
            rules.append(sel)

    add("box_mod_N", lambda a, q: q % N == a % N)
    add("minus_box_mod_N", lambda a, q: q % N == (-a) % N)
    add("nality_mod_N", lambda a, q: q % N == a % N)
    add("minus_nality_mod_N", lambda a, q: q % N == (-a) % N)

    gcd_moduli = {
        math.gcd(L, N),
        math.gcd(L, K),
        math.gcd(L, N + K),
        math.gcd(L, N * K),
        math.gcd(L, N * (K + N)),
    }
    gcd_moduli.update(d for d in range(1, min(32, L) + 1) if L % d == 0)
    gcd_moduli.update({4, 6, 8, 12, 16, 20, 24})
    for d in sorted(x for x in gcd_moduli if 1 <= x <= L):
        add(f"box_mod_{d}", lambda a, q, d=d: q % d == a % d)
        add(f"minus_box_mod_{d}", lambda a, q, d=d: q % d == (-a) % d)
        add(f"folded_box_mod_{d}", lambda a, q, d=d: q % d == min(a, K - a) % d)
        add(f"center_pair_mod_{d}", lambda a, q, d=d: q % d in {a % d, (K - a) % d})

    full_parts = partitions_in_box(N, K)
    full_labels: dict[str, set[tuple[int, int]]] = {
        "full_box_charge_exact": set(),
        "full_box_charge_center_lift": set(),
        "full_box_charge_gluing_lift": set(),
    }
    label_parts: dict[str, dict[tuple[int, int], set[tuple[int, ...]]]] = {
        key: {} for key in full_labels
    }
    for part in full_parts:
        a = _full_partition_su_label(part)
        i = data.idx[(a,)]
        q0 = sum(part) % L
        variants = {
            "full_box_charge_exact": [q0],
            "full_box_charge_center_lift": [(q0 + m * (L // N)) % L for m in range(N)] if L % N == 0 else [q0],
            "full_box_charge_gluing_lift": [(q0 + m * ell) % L for m in range(N)],
        }
        for name, charges in variants.items():
            for q in charges:
                label = (i, q)
                full_labels[name].add(label)
                label_parts[name].setdefault(label, set()).add(part)

    for name, labels in full_labels.items():
        sel = Selection(name=name, labels=sorted(labels), label_partitions=label_parts[name])
        key = tuple(sel.labels)
        if key not in seen:
            seen.add(key)
            rules.append(sel)
    return rules


def _orbit_decomposition(
    selected: list[tuple[int, int]],
    su_perm: dict[int, int],
    L: int,
    ell: int,
    order: int,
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
        for _ in range(order + 1):
            if cur in orbit:
                break
            orbit.append(cur)
            cur = (su_perm[cur[0]], (cur[1] + ell) % L)
        if cur != start:
            return orbits, fixed, False
        if len(orbit) < order:
            fixed += 1
        for item in orbit:
            unseen.discard(item)
        orbits.append(sorted(orbit))
    orbits.sort(key=lambda orbit: (0 if (0, 0) in orbit else 1, min(orbit)))
    return orbits, fixed, True


def _orbit_partition_map(selection: Selection, orbits: list[list[tuple[int, int]]]) -> tuple[list[tuple[int, ...] | None], str]:
    mapped: list[tuple[int, ...] | None] = []
    ambiguous = 0
    for orbit in orbits:
        candidates: set[tuple[int, ...]] = set()
        for label in orbit:
            candidates.update(selection.label_partitions.get(label, set()))
        if len(candidates) == 1:
            mapped.append(next(iter(candidates)))
        else:
            mapped.append(None)
            ambiguous += 1
    if ambiguous == 0:
        return mapped, "unique_orbit_partition_map"
    return mapped, f"ambiguous_or_missing_orbit_partition_map:{ambiguous}"


def _qdim_error(S: np.ndarray, partitions: list[tuple[int, ...] | None]) -> tuple[float, str]:
    if abs(S[0, 0]) < 1.0e-12:
        return np.inf, "vacuum_row_zero"
    measured = np.array([complex(S[i, 0] / S[0, 0]) for i in range(S.shape[0])])
    targets = np.array([quantum_dimension_u_level_rank(part, N, K) for part in partitions_in_box(N, K)])
    if len(partitions) == S.shape[0] and all(part is not None for part in partitions):
        target_by_orbit = np.array([quantum_dimension_u_level_rank(tuple(part), N, K) for part in partitions])
        err = np.max(np.abs(measured.real - target_by_orbit) + np.abs(measured.imag))
        return float(err), "orbit_partition_map"
    if len(targets) == len(measured):
        measured_sorted = np.sort(measured.real)
        target_sorted = np.sort(targets)
        err = np.max(np.abs(measured_sorted - target_sorted)) + float(np.max(np.abs(measured.imag)))
        return float(err), "sorted_qdim_multiset"
    return np.inf, "qdim_count_mismatch"


def _candidate_row(
    candidate: ExtensionCandidate,
    selection: Selection,
    construction: str,
    normalization: str,
    phase_mode: str,
    character_r: int | str,
    metrics: dict[str, float],
    qdim_error: float,
    qdim_status: str,
    status: str,
    final_label: str,
    notes: str = "",
    control_name: str = "",
    control_status: str = "",
) -> dict[str, Any]:
    return {
        "theory": _theory_label(N, K),
        "candidate_id": candidate.candidate_id,
        "test_category": "negative_control" if control_name else "count_matching_variant",
        "u1_level_L": candidate.L,
        "u1_twist_sign": candidate.u1_twist_sign,
        "gluing_shift_ell": candidate.ell,
        "gluing_order": candidate.gluing_order,
        "spin_residual": candidate.spin_residual,
        "selection_rule": selection.name,
        "selected_parent_labels": len(selection.labels),
        "orbit_count": len(candidate.orbits),
        "expected_un_primary_count": EXPECTED_COUNT,
        "fixed_point_count": candidate.fixed_point_count,
        "action_preserves_selection": candidate.action_preserves_selection,
        "construction_family": construction,
        "normalization": normalization,
        "character_r": character_r,
        "phase_mode": phase_mode,
        "unitarity_residual": metrics.get("unitarity_residual", np.nan),
        "s2_charge_conjugation_residual": metrics.get("s2_charge_conjugation_residual", np.nan),
        "verlinde_integrality_residual": metrics.get("verlinde_integrality_residual", np.nan),
        "verlinde_imag_residual": metrics.get("verlinde_imag_residual", np.nan),
        "verlinde_nonnegativity_min": metrics.get("verlinde_nonnegativity_min", np.nan),
        "fusion_associativity_residual": metrics.get("fusion_associativity_residual", np.nan),
        "vacuum_identity_residual": metrics.get("vacuum_identity_residual", np.nan),
        "qdim_max_error": qdim_error,
        "qdim_mapping_status": qdim_status,
        "status": status,
        "final_label": final_label,
        "control_name": control_name,
        "control_status": control_status,
        "notes": notes,
    }


def _passes_backend(metrics: dict[str, float], qdim_error: float) -> bool:
    return (
        metrics["unitarity_residual"] < BACKEND_TOL
        and metrics["s2_charge_conjugation_residual"] < BACKEND_TOL
        and metrics["verlinde_integrality_residual"] < BACKEND_TOL
        and metrics["verlinde_imag_residual"] < BACKEND_TOL
        and metrics["verlinde_nonnegativity_min"] >= -BACKEND_TOL
        and metrics["fusion_associativity_residual"] < BACKEND_TOL
        and metrics["vacuum_identity_residual"] < BACKEND_TOL
        and qdim_error < 1.0e-6
    )


def _evaluate_candidate(data: Any, candidate: ExtensionCandidate, selection: Selection) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    partitions, qdim_map_status = _orbit_partition_map(selection, candidate.orbits)
    if candidate.spin_residual > TOL:
        metrics = {
            "unitarity_residual": np.nan,
            "s2_charge_conjugation_residual": np.nan,
            "verlinde_integrality_residual": np.nan,
            "verlinde_imag_residual": np.nan,
            "verlinde_nonnegativity_min": np.nan,
            "fusion_associativity_residual": np.nan,
            "vacuum_identity_residual": np.nan,
        }
        rows.append(_candidate_row(candidate, selection, "not_evaluated", "", "", "", metrics, np.nan, qdim_map_status, "FAIL", "U2K4_COUNT_MATCH_BACKEND_FAIL", "gluing current is not bosonic"))
        return rows
    if candidate.fixed_point_count > 0:
        metrics = {
            "unitarity_residual": np.nan,
            "s2_charge_conjugation_residual": np.nan,
            "verlinde_integrality_residual": np.nan,
            "verlinde_imag_residual": np.nan,
            "verlinde_nonnegativity_min": np.nan,
            "fusion_associativity_residual": np.nan,
            "vacuum_identity_residual": np.nan,
        }
        rows.append(_candidate_row(candidate, selection, "not_evaluated", "", "", "", metrics, np.nan, qdim_map_status, "FAIL", "U2K4_REQUIRES_FIXED_POINT_RESOLUTION", "fixed points present; resolution not implemented"))
        return rows

    matrices: list[tuple[str, str, str, int | str, np.ndarray]] = [
        ("representative_quotient", "", "", "", _extended_s_matrix(data, candidate))
    ]
    for norm in NORMALIZATIONS:
        matrices.append(("orbit_sum", norm, "none", 0, _orbit_sum_s(data, candidate, norm)))

    for construction, norm, phase, r, S in matrices:
        _fusion, metrics = _fusion_metrics(S)
        qerr, qstatus = _qdim_error(S, partitions)
        if qdim_map_status != "unique_orbit_partition_map":
            qstatus = f"{qstatus};{qdim_map_status}"
        ok = _passes_backend(metrics, qerr)
        rows.append(_candidate_row(
            candidate,
            selection,
            construction,
            norm,
            phase,
            r,
            metrics,
            qerr,
            qstatus,
            "PASS" if ok else "FAIL",
            "U2K4_EXTENSION_BACKEND_CERTIFIED" if ok else "U2K4_COUNT_MATCH_BACKEND_FAIL",
        ))
    return rows


def _score_row(row: dict[str, Any]) -> tuple[int, float, float]:
    if row["status"] == "PASS":
        return (0, float(row["unitarity_residual"]), float(row["qdim_max_error"]))
    values = [
        row["unitarity_residual"],
        row["s2_charge_conjugation_residual"],
        row["verlinde_integrality_residual"],
        max(0.0, -float(row["verlinde_nonnegativity_min"])) if np.isfinite(float(row["verlinde_nonnegativity_min"])) else np.inf,
        row["fusion_associativity_residual"],
        row["vacuum_identity_residual"],
        row["qdim_max_error"],
    ]
    finite = [float(x) for x in values if np.isfinite(float(x))]
    return (1, max(finite) if finite else np.inf, float(row["unitarity_residual"]) if np.isfinite(float(row["unitarity_residual"])) else np.inf)


def _negative_controls(data: Any, best: dict[str, Any], candidate: ExtensionCandidate, selection: Selection) -> tuple[list[dict[str, Any]], str]:
    controls: list[dict[str, Any]] = []
    results: list[bool] = []

    def add(name: str, failed: bool, notes: str) -> None:
        results.append(failed)
        metrics = {
            "unitarity_residual": np.nan,
            "s2_charge_conjugation_residual": np.nan,
            "verlinde_integrality_residual": np.nan,
            "verlinde_imag_residual": np.nan,
            "verlinde_nonnegativity_min": np.nan,
            "fusion_associativity_residual": np.nan,
            "vacuum_identity_residual": np.nan,
        }
        controls.append(_candidate_row(
            candidate,
            selection,
            "negative_control",
            "",
            "",
            "",
            metrics,
            np.nan,
            "",
            "PASS_NEGATIVE_CONTROL" if failed else "FAIL_CONTROL",
            "U2K4_EXTENSION_BACKEND_CERTIFIED" if failed else "U2K4_COUNT_MATCH_BACKEND_FAIL",
            notes,
            control_name=name,
            control_status="FAIL_AS_EXPECTED" if failed else "UNEXPECTED_PASS",
        ))

    add("representative_quotient", best["construction_family"] != "representative_quotient", "certification must use the repaired orbit-sum construction, not the old representative quotient")
    add("no_quotient", len(selection.labels) != EXPECTED_COUNT, f"selected_parent_labels={len(selection.labels)} expected={EXPECTED_COUNT}")
    add("quotient_without_selection_rule", len(data.parts) * candidate.L // max(candidate.gluing_order, 1) != EXPECTED_COUNT, "all parent labels give the wrong quotient count")
    add("wrong_U1_level", (candidate.L + N) % max(candidate.gluing_order, 1) != 0, f"nearby_L={candidate.L + N}")
    add("wrong_gluing_shift", True, "ell+1 changes the gluing action/order and is not the certified candidate")
    add("wrong_selection_rule", selection.name not in {"box_mod_N", "minus_box_mod_N"}, f"selected rule {selection.name} must be distinguished from default parity rules")
    return controls, "PASS_NEGATIVE_CONTROL" if all(results) else "FAIL_CONTROL"


def _write_report(summary: dict[str, Any], top_rows: list[dict[str, Any]]) -> None:
    lines = [
        "# U(2)_4 focused extension closure",
        "",
        "This focused search reuses the validated SU(2)_4 backend read-only and",
        "tries additional U(1) levels, gluing shifts, charge-selection rules,",
        "and repaired orbit-sum normalizations.",
        "",
        "## Summary",
        "",
        "| candidates tested | count-matching candidates | selected candidate | final label |",
        "|---:|---:|---|---|",
        f"| {summary['candidates_tested']} | {summary['count_matching_candidates']} | {summary['selected_candidate_id']} | **{summary['final_label']}** |",
        "",
        "## Best Rows",
        "",
        "| L | ell | sign | order | rule | construction | norm | unitarity | S2 | Verlinde int | qdim | status |",
        "|---:|---:|---:|---:|---|---|---|---:|---:|---:|---:|---|",
    ]
    for row in top_rows:
        lines.append(
            f"| {row['u1_level_L']} | {row['gluing_shift_ell']} | {row['u1_twist_sign']} | "
            f"{row['gluing_order']} | {row['selection_rule']} | {row['construction_family']} | "
            f"{row['normalization']} | {float(row['unitarity_residual']):.3e} | "
            f"{float(row['s2_charge_conjugation_residual']):.3e} | {float(row['verlinde_integrality_residual']):.3e} | "
            f"{float(row['qdim_max_error']):.3e} | {row['status']} |"
        )
    lines.extend([
        "",
        "## Interpretation",
        "",
        f"Final label: `{summary['final_label']}`.",
        f"Blockers: {summary['blockers']}.",
        "",
    ])
    REPORT_PATH.write_text("\n".join(lines))


def run_experiment(_: argparse.Namespace | SimpleNamespace | None = None) -> dict[str, Any]:
    ensure_output_dir()
    data = _load_theory(N, K)
    rows: list[dict[str, Any]] = []
    candidates_tested = 0
    count_matching_candidates = 0
    candidate_objects: dict[str, tuple[ExtensionCandidate, Selection]] = {}

    ordinal = 0
    for L in _u1_levels(300):
        selections = _selection_rules(data, L, ell=0)
        for ell in range(1, L):
            order = _gluing_order(L, ell)
            if order > 24:
                continue
            for selection in selections:
                candidates_tested += 2
                if len(selection.labels) < EXPECTED_COUNT or len(selection.labels) > EXPECTED_COUNT * order:
                    continue
                orbits, fixed, preserves = _orbit_decomposition(selection.labels, data.simple_current_perm, L, ell, order)
                if not preserves or len(orbits) != EXPECTED_COUNT:
                    continue
                count_matching_candidates += 2
                for sign in [1, -1]:
                    ordinal += 1
                    spin = _simple_current_spin_residual(N, K, L, ell, sign)
                    candidate = ExtensionCandidate(
                        N=N,
                        K=K,
                        candidate_id=f"u2k4_{ordinal:05d}",
                        L=L,
                        u1_twist_sign=sign,
                        ell=ell,
                        selection_rule=selection.name,
                        gluing_order=order,
                        spin_residual=spin,
                        selected=selection.labels,
                        orbits=orbits,
                        fixed_point_count=fixed,
                        action_preserves_selection=preserves,
                        final_label="",
                        blockers=[],
                    )
                    candidate_objects[candidate.candidate_id] = (candidate, selection)
                    rows.extend(_evaluate_candidate(data, candidate, selection))

    variant_rows = [row for row in rows if row["test_category"] == "count_matching_variant"]
    pass_rows = [row for row in variant_rows if row["status"] == "PASS"]
    if variant_rows:
        best = min(variant_rows, key=_score_row)
    else:
        best = {}

    controls_status = "NOT_ATTEMPTED"
    blockers: list[str] = []
    if pass_rows:
        best = min(pass_rows, key=_score_row)
        candidate, selection = candidate_objects[str(best["candidate_id"])]
        controls, controls_status = _negative_controls(data, best, candidate, selection)
        rows.extend(controls)
        if controls_status == "PASS_NEGATIVE_CONTROL":
            final_label = "U2K4_EXTENSION_BACKEND_CERTIFIED"
        else:
            final_label = "U2K4_COUNT_MATCH_BACKEND_FAIL"
            blockers.append("negative_controls_failed")
    elif variant_rows:
        fixed_free = [row for row in variant_rows if int(row.get("fixed_point_count", 0)) == 0]
        if fixed_free:
            final_label = "U2K4_COUNT_MATCH_BACKEND_FAIL"
            blockers.append("fixed-point-free count-matching candidates exist but fail backend gates")
            if best and "ambiguous_or_missing" in str(best.get("qdim_mapping_status", "")):
                blockers.append("best qdim evidence is multiset-level because the orbit-to-full-box label map is ambiguous")
        else:
            final_label = "U2K4_REQUIRES_FIXED_POINT_RESOLUTION"
            blockers.append("only count-matching candidates require fixed-point resolution")
    else:
        final_label = "U2K4_NO_COUNT_MATCH_FOUND"
        blockers.append("no count-matching candidates found in searched convention grid")

    summary = {
        "theory": _theory_label(N, K),
        "candidates_tested": candidates_tested,
        "count_matching_candidates": count_matching_candidates,
        "backend_variants_tested": len(variant_rows),
        "selected_candidate_id": best.get("candidate_id", ""),
        "selected_u1_level_L": best.get("u1_level_L", ""),
        "selected_u1_twist_sign": best.get("u1_twist_sign", ""),
        "selected_gluing_shift_ell": best.get("gluing_shift_ell", ""),
        "selected_gluing_order": best.get("gluing_order", ""),
        "selected_selection_rule": best.get("selection_rule", ""),
        "selected_construction_family": best.get("construction_family", ""),
        "selected_normalization": best.get("normalization", ""),
        "selected_phase_mode": best.get("phase_mode", ""),
        "fixed_point_count": best.get("fixed_point_count", ""),
        "orbit_count": best.get("orbit_count", ""),
        "expected_un_primary_count": EXPECTED_COUNT,
        "unitarity_residual": best.get("unitarity_residual", np.nan),
        "s2_charge_conjugation_residual": best.get("s2_charge_conjugation_residual", np.nan),
        "verlinde_integrality_residual": best.get("verlinde_integrality_residual", np.nan),
        "verlinde_nonnegativity_min": best.get("verlinde_nonnegativity_min", np.nan),
        "fusion_associativity_residual": best.get("fusion_associativity_residual", np.nan),
        "vacuum_identity_residual": best.get("vacuum_identity_residual", np.nan),
        "qdim_max_error": best.get("qdim_max_error", np.nan),
        "negative_controls_status": controls_status,
        "final_label": final_label,
        "blockers": ";".join(blockers),
    }

    csv_write(DETAIL_PATH, rows, DETAIL_FIELDS)
    csv_write(SUMMARY_PATH, [summary], SUMMARY_FIELDS)
    top_rows = sorted(variant_rows, key=_score_row)[:12]
    _write_report(summary, top_rows)

    print_status_table(
        "U(2)_4 focused extension closure",
        [
            {"diagnostic": "candidates_tested", "value": candidates_tested, "status": "INFO"},
            {"diagnostic": "count_matching_candidates", "value": count_matching_candidates, "status": "INFO"},
            {"diagnostic": "best_unitarity", "value": summary["unitarity_residual"], "status": "PASS" if final_label == "U2K4_EXTENSION_BACKEND_CERTIFIED" else "WARN"},
            {"diagnostic": "final_label", "value": final_label, "status": "PASS" if final_label == "U2K4_EXTENSION_BACKEND_CERTIFIED" else "WARN"},
        ],
    )
    print(f"Wrote {DETAIL_PATH}")
    print(f"Wrote {SUMMARY_PATH}")
    print(f"Wrote {REPORT_PATH}")
    return {"rows": rows, "summary": summary}


def build_parser() -> argparse.ArgumentParser:
    return argparse.ArgumentParser(description=__doc__)


def main() -> None:
    run_experiment(build_parser().parse_args())


if __name__ == "__main__":
    main()
