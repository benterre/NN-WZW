"""Diagnose U(N)_K simple-current extension unitarity failures.

This runner investigates candidate U(N)_K extension cases where the prior
simple-current extension audit found the expected orbit count and q-hook
quantum dimensions, but the constructed extended S matrix was not unitary.

It varies orbit-sum normalizations, simple-current character phases,
representative choices, and quotient-vs-extension assembly.  It does not
modify any certified SU(N), level-rank, screening, TT, or KZ result.
"""

from __future__ import annotations

import argparse
import itertools
import math
from types import SimpleNamespace
from typing import Any

import numpy as np

from nnwzw_experiments.diagnostics import OUTPUT_DIR, csv_write, ensure_output_dir, print_status_table
from nnwzw_experiments.experiments.run_sun_cominimal_level_rank_closure import _load_theory
from nnwzw_experiments.experiments.run_un_simple_current_extension_audit import (
    BACKEND_TOL,
    SELECTION_RULES,
    TOL,
    U1_TWIST_SIGNS,
    ExtensionCandidate,
    _audit_candidate,
    _box_number,
    _candidate_sort_key,
    _extended_s_matrix,
    _fusion_metrics,
    _orbit_partitions,
    _qdim_error,
    _shift_order,
    _theory_label,
    _u1_levels,
    _u1_s,
)
from nnwzw_experiments.level_rank import partitions_in_box


TARGETS = [
    (3, 2),
    (5, 2),
    (4, 3),
    (3, 4),
]

NORMALIZATIONS = [
    "one_over_sqrt_G",
    "one_over_G",
    "sqrt_orbit_product_over_G",
    "one_over_sqrt_orbit_product",
    "no_orbit_normalization",
]

DETAIL_FIELDS = [
    "theory",
    "N",
    "K",
    "candidate_id",
    "diagnostic_family",
    "variant_name",
    "construction_family",
    "normalization",
    "character_r",
    "phase_mode",
    "representative_mode",
    "u1_level_L",
    "u1_twist_sign",
    "gluing_shift_ell",
    "selection_rule",
    "orbit_count",
    "expected_un_primary_count",
    "fixed_point_count",
    "unitarity_residual",
    "unitarity_improvement_factor",
    "max_offdiag_sdag_s",
    "max_diag_deviation_sdag_s",
    "rank",
    "singular_values",
    "s2_residual",
    "verlinde_integrality_residual",
    "verlinde_imag_residual",
    "verlinde_nonnegativity_min",
    "fusion_associativity_residual",
    "vacuum_identity_residual",
    "qdim_max_error",
    "block_charge_residual",
    "block_orbit_length_residual",
    "block_nality_residual",
    "block_box_residual",
    "status",
    "control_name",
    "control_status",
    "notes",
]

SUMMARY_FIELDS = [
    "theory",
    "N",
    "K",
    "selected_candidate_id",
    "selected_u1_level_L",
    "selected_u1_twist_sign",
    "selected_gluing_shift_ell",
    "selected_selection_rule",
    "best_variant",
    "best_construction_family",
    "best_normalization",
    "best_character_r",
    "unitarity_before",
    "unitarity_after",
    "s2_residual",
    "verlinde_integrality_residual",
    "verlinde_nonnegativity_min",
    "fusion_associativity_residual",
    "vacuum_identity_residual",
    "qdim_residual",
    "rank",
    "singular_values",
    "failure_structure",
    "representative_dependence_summary",
    "negative_controls_status",
    "negative_controls",
    "final_label",
]

REPORT_PATH = OUTPUT_DIR / "un_extension_unitarity_diagnosis_report.md"


def _parent_s(data: Any, candidate: ExtensionCandidate, x: tuple[int, int], y: tuple[int, int]) -> complex:
    i, q = x
    j, r = y
    return data.S[i, j] * _u1_s(q, r, candidate.L, candidate.u1_twist_sign)


def _cycle_orbit(data: Any, candidate: ExtensionCandidate, orbit: list[tuple[int, int]], start: tuple[int, int] | None = None) -> list[tuple[int, int]]:
    start = orbit[0] if start is None else start
    out = []
    cur = start
    for _ in range(candidate.gluing_order + 1):
        if cur in out:
            break
        out.append(cur)
        cur = (data.simple_current_perm[cur[0]], (cur[1] + candidate.ell) % candidate.L)
    return out


def _normalization_factor(name: str, candidate: ExtensionCandidate, orbit_a: list[tuple[int, int]], orbit_b: list[tuple[int, int]]) -> float:
    G = float(candidate.gluing_order)
    la = float(len(orbit_a))
    lb = float(len(orbit_b))
    if name == "one_over_sqrt_G":
        return 1.0 / math.sqrt(G)
    if name == "one_over_G":
        return 1.0 / G
    if name == "sqrt_orbit_product_over_G":
        return math.sqrt(la * lb) / G
    if name == "one_over_sqrt_orbit_product":
        return 1.0 / math.sqrt(la * lb)
    if name == "no_orbit_normalization":
        return 1.0
    raise ValueError(f"unknown normalization {name}")


def _orbit_sum_s(
    data: Any,
    candidate: ExtensionCandidate,
    normalization: str,
    character_r: int = 0,
    phase_mode: str = "none",
) -> np.ndarray:
    m = len(candidate.orbits)
    S = np.zeros((m, m), dtype=complex)
    G = candidate.gluing_order
    for a, orbit_a in enumerate(candidate.orbits):
        cyc_a = _cycle_orbit(data, candidate, orbit_a)
        for b, orbit_b in enumerate(candidate.orbits):
            cyc_b = _cycle_orbit(data, candidate, orbit_b)
            total = 0.0j
            for ia, x in enumerate(cyc_a):
                for ib, y in enumerate(cyc_b):
                    phase = 1.0 + 0.0j
                    if phase_mode == "difference":
                        phase = np.exp(2j * np.pi * character_r * (ia - ib) / G)
                    elif phase_mode == "sum":
                        phase = np.exp(2j * np.pi * character_r * (ia + ib) / G)
                    elif phase_mode == "source":
                        phase = np.exp(2j * np.pi * character_r * ia / G)
                    elif phase_mode == "target":
                        phase = np.exp(-2j * np.pi * character_r * ib / G)
                    elif phase_mode != "none":
                        raise ValueError(f"unknown phase mode {phase_mode}")
                    total += phase * _parent_s(data, candidate, x, y)
            S[a, b] = _normalization_factor(normalization, candidate, orbit_a, orbit_b) * total
    return S


def _representative_s(data: Any, candidate: ExtensionCandidate, rep_indices: list[int] | None = None, factor: float | None = None) -> np.ndarray:
    factor = float(candidate.gluing_order) if factor is None else factor
    reps = []
    for idx, orbit in enumerate(candidate.orbits):
        rep_idx = 0 if rep_indices is None else rep_indices[idx] % len(orbit)
        reps.append(orbit[rep_idx])
    m = len(reps)
    S = np.zeros((m, m), dtype=complex)
    for a, x in enumerate(reps):
        for b, y in enumerate(reps):
            S[a, b] = factor * _parent_s(data, candidate, x, y)
    return S


def _matrix_structure(S: np.ndarray) -> dict[str, Any]:
    gram = S.conj().T @ S
    off = gram - np.diag(np.diag(gram))
    singular = np.linalg.svd(S, compute_uv=False)
    return {
        "max_offdiag_sdag_s": float(np.max(np.abs(off))) if off.size else 0.0,
        "max_diag_deviation_sdag_s": float(np.max(np.abs(np.diag(gram) - 1.0))) if gram.size else 0.0,
        "rank": int(np.linalg.matrix_rank(S, tol=BACKEND_TOL)),
        "singular_values": "[" + ",".join(f"{x:.12g}" for x in singular) + "]",
    }


def _block_residual(S: np.ndarray, labels: list[Any]) -> float:
    gram = S.conj().T @ S
    max_cross = 0.0
    for i in range(len(labels)):
        for j in range(len(labels)):
            if i != j and labels[i] != labels[j]:
                max_cross = max(max_cross, abs(gram[i, j]))
    return float(max_cross)


def _block_labels(data: Any, candidate: ExtensionCandidate, partitions: list[tuple[int, ...] | None]) -> dict[str, list[Any]]:
    reps = [orbit[0] for orbit in candidate.orbits]
    return {
        "charge": [q % candidate.N for _, q in reps],
        "orbit_length": [len(orbit) for orbit in candidate.orbits],
        "nality": [_box_number(data.parts[i]) % candidate.N for i, _ in reps],
        "box": [sum(part) if part is not None else None for part in partitions],
    }


def _variant_metrics(
    data: Any,
    candidate: ExtensionCandidate,
    S: np.ndarray,
    baseline_unitarity: float,
    family: str,
    variant_name: str,
    normalization: str = "",
    character_r: int | str = "",
    phase_mode: str = "",
    representative_mode: str = "",
) -> dict[str, Any]:
    fusion, metrics = _fusion_metrics(S)
    partitions = _orbit_partitions(data, candidate)
    qdim = _qdim_error(S, partitions, candidate.N, candidate.K)
    structure = _matrix_structure(S)
    blocks = _block_labels(data, candidate, partitions)
    unit = metrics["unitarity_residual"]
    hard_pass = (
        unit < BACKEND_TOL
        and metrics["s2_charge_conjugation_residual"] < BACKEND_TOL
        and metrics["verlinde_integrality_residual"] < BACKEND_TOL
        and metrics["verlinde_imag_residual"] < BACKEND_TOL
        and metrics["verlinde_nonnegativity_min"] >= -BACKEND_TOL
        and metrics["fusion_associativity_residual"] < BACKEND_TOL
        and metrics["vacuum_identity_residual"] < BACKEND_TOL
        and qdim < 1.0e-6
    )
    return {
        "theory": _theory_label(candidate.N, candidate.K),
        "N": candidate.N,
        "K": candidate.K,
        "candidate_id": candidate.candidate_id,
        "diagnostic_family": family,
        "variant_name": variant_name,
        "construction_family": family,
        "normalization": normalization,
        "character_r": character_r,
        "phase_mode": phase_mode,
        "representative_mode": representative_mode,
        "u1_level_L": candidate.L,
        "u1_twist_sign": candidate.u1_twist_sign,
        "gluing_shift_ell": candidate.ell,
        "selection_rule": candidate.selection_rule,
        "orbit_count": len(candidate.orbits),
        "expected_un_primary_count": len(partitions_in_box(candidate.N, candidate.K)),
        "fixed_point_count": candidate.fixed_point_count,
        "unitarity_residual": unit,
        "unitarity_improvement_factor": baseline_unitarity / unit if unit > 0 and np.isfinite(unit) else np.inf,
        **structure,
        "s2_residual": metrics["s2_charge_conjugation_residual"],
        "verlinde_integrality_residual": metrics["verlinde_integrality_residual"],
        "verlinde_imag_residual": metrics["verlinde_imag_residual"],
        "verlinde_nonnegativity_min": metrics["verlinde_nonnegativity_min"],
        "fusion_associativity_residual": metrics["fusion_associativity_residual"],
        "vacuum_identity_residual": metrics["vacuum_identity_residual"],
        "qdim_max_error": qdim,
        "block_charge_residual": _block_residual(S, blocks["charge"]),
        "block_orbit_length_residual": _block_residual(S, blocks["orbit_length"]),
        "block_nality_residual": _block_residual(S, blocks["nality"]),
        "block_box_residual": _block_residual(S, blocks["box"]),
        "status": "PASS" if hard_pass else "FAIL",
        "control_name": "",
        "control_status": "",
        "notes": "",
    }


def _blank_control_row(candidate: ExtensionCandidate, control_name: str, failed_as_expected: bool, notes: str) -> dict[str, Any]:
    expected = len(partitions_in_box(candidate.N, candidate.K))
    return {
        "theory": _theory_label(candidate.N, candidate.K),
        "N": candidate.N,
        "K": candidate.K,
        "candidate_id": candidate.candidate_id,
        "diagnostic_family": "negative_control",
        "variant_name": control_name,
        "construction_family": "negative_control",
        "normalization": "",
        "character_r": "",
        "phase_mode": "",
        "representative_mode": "",
        "u1_level_L": candidate.L,
        "u1_twist_sign": candidate.u1_twist_sign,
        "gluing_shift_ell": candidate.ell,
        "selection_rule": candidate.selection_rule,
        "orbit_count": len(candidate.orbits),
        "expected_un_primary_count": expected,
        "fixed_point_count": candidate.fixed_point_count,
        "unitarity_residual": np.nan,
        "unitarity_improvement_factor": np.nan,
        "max_offdiag_sdag_s": np.nan,
        "max_diag_deviation_sdag_s": np.nan,
        "rank": "",
        "singular_values": "",
        "s2_residual": np.nan,
        "verlinde_integrality_residual": np.nan,
        "verlinde_imag_residual": np.nan,
        "verlinde_nonnegativity_min": np.nan,
        "fusion_associativity_residual": np.nan,
        "vacuum_identity_residual": np.nan,
        "qdim_max_error": np.nan,
        "block_charge_residual": np.nan,
        "block_orbit_length_residual": np.nan,
        "block_nality_residual": np.nan,
        "block_box_residual": np.nan,
        "status": "PASS_NEGATIVE_CONTROL" if failed_as_expected else "FAIL_CONTROL",
        "control_name": control_name,
        "control_status": "FAIL_AS_EXPECTED" if failed_as_expected else "UNEXPECTED_PASS",
        "notes": notes,
    }


def _candidate_repaired_by_orbit_sum(data: Any, candidate: ExtensionCandidate) -> bool:
    expected = len(partitions_in_box(candidate.N, candidate.K))
    if (
        candidate.gluing_order != candidate.N
        or candidate.spin_residual > TOL
        or not candidate.action_preserves_selection
        or candidate.fixed_point_count != 0
        or len(candidate.orbits) != expected
    ):
        return False
    for norm in NORMALIZATIONS:
        row = _variant_metrics(
            data,
            candidate,
            _orbit_sum_s(data, candidate, norm),
            1.0,
            "control_probe",
            f"control_probe_{norm}",
            normalization=norm,
        )
        if row["status"] == "PASS":
            return True
    return False


def _negative_control_rows(
    data: Any,
    candidate: ExtensionCandidate,
    baseline_unitarity: float,
    best_normalization: str,
) -> tuple[list[dict[str, Any]], str, str]:
    rows: list[dict[str, Any]] = []
    results: list[bool] = []

    def add(name: str, failed_as_expected: bool, notes: str) -> None:
        results.append(failed_as_expected)
        rows.append(_blank_control_row(candidate, name, failed_as_expected, notes))

    add(
        "baseline_representative_quotient",
        baseline_unitarity > BACKEND_TOL,
        f"baseline_unitarity={baseline_unitarity:.6g}; repaired construction must not be confused with representative quotient",
    )

    bad_norm = "one_over_G" if best_normalization == "one_over_sqrt_G" else "one_over_sqrt_G"
    bad_row = _variant_metrics(
        data,
        candidate,
        _orbit_sum_s(data, candidate, bad_norm),
        baseline_unitarity,
        "negative_control_probe",
        f"bad_normalization_{bad_norm}",
        normalization=bad_norm,
    )
    add(
        f"bad_normalization_{bad_norm}",
        bad_row["status"] != "PASS",
        f"unitarity={bad_row['unitarity_residual']:.6g}; qdim={bad_row['qdim_max_error']:.6g}",
    )

    wrong_L = candidate.L + candidate.N
    wrong_order = _shift_order(wrong_L, candidate.ell % wrong_L)
    add(
        "wrong_U1_level",
        wrong_order != candidate.N,
        f"wrong_L={wrong_L}; wrong_shift_order={wrong_order}",
    )

    expected = len(partitions_in_box(candidate.N, candidate.K))
    wrong_selected = [
        (i, q)
        for i, _part in enumerate(data.parts)
        for q in range(candidate.L)
        if q % candidate.N == 0
    ]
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
        add("wrong_gluing_simple_current", True, "no alternate order-N gluing shift exists")
    else:
        wrong = _audit_candidate(candidate.N, candidate.K, candidate.L, candidate.u1_twist_sign, wrong_ell, candidate.selection_rule, 9997)
        wrong_repaired = _candidate_repaired_by_orbit_sum(data, wrong)
        add(
            "wrong_gluing_simple_current",
            not wrong_repaired,
            f"wrong_ell={wrong_ell}; baseline_label={wrong.final_label}; repaired_by_orbit_sum={wrong_repaired}",
        )

    add("no_quotient", len(candidate.selected) != expected, f"selected_parent_labels={len(candidate.selected)}; expected={expected}")
    parent_count = len(data.parts) * candidate.L
    add(
        "quotient_without_selection_rule",
        parent_count // candidate.N != expected,
        f"parent_orbit_count~={parent_count // candidate.N}; expected={expected}",
    )

    status = "PASS_NEGATIVE_CONTROL" if all(results) else "FAIL_CONTROL"
    compact = "; ".join(f"{row['control_name']}={row['control_status']}" for row in rows)
    return rows, status, compact


def _best_variant_row(rows: list[dict[str, Any]]) -> dict[str, Any]:
    family_priority = {
        "orbit_sum_normalization": 0,
        "character_phase": 1,
        "extension_vs_quotient": 2,
        "representative_dependence": 3,
        "representative_quotient": 4,
    }
    pass_rows = [row for row in rows if row["status"] == "PASS" and row["diagnostic_family"] != "negative_control"]
    pool = pass_rows if pass_rows else [row for row in rows if row["diagnostic_family"] != "negative_control"]
    return min(
        pool,
        key=lambda r: (
            family_priority.get(str(r["diagnostic_family"]), 9),
            float(r["unitarity_residual"]) if np.isfinite(float(r["unitarity_residual"])) else np.inf,
            float(r["qdim_max_error"]) if np.isfinite(float(r["qdim_max_error"])) else np.inf,
        ),
    )


def _candidate_for_theory(N: int, K: int) -> ExtensionCandidate | None:
    expected = len(partitions_in_box(N, K))
    candidates: list[ExtensionCandidate] = []
    ordinal = 0
    for L in _u1_levels(N, K):
        for sign in U1_TWIST_SIGNS:
            for ell in range(1, L):
                if _shift_order(L, ell) != N:
                    continue
                for rule in SELECTION_RULES:
                    ordinal += 1
                    cand = _audit_candidate(N, K, L, sign, ell, rule, ordinal)
                    if cand.spin_residual <= TOL and cand.action_preserves_selection and cand.fixed_point_count == 0 and len(cand.orbits) == expected:
                        candidates.append(cand)
    if not candidates:
        return None
    return sorted(candidates, key=_candidate_sort_key)[0]


def _representative_assignments(candidate: ExtensionCandidate, max_exact: int = 100_000, samples: int = 256) -> tuple[list[list[int]], str]:
    sizes = [len(orbit) for orbit in candidate.orbits]
    total = 1
    for size in sizes:
        total *= size
        if total > max_exact:
            break
    if total <= max_exact:
        return [list(choice) for choice in itertools.product(*[range(size) for size in sizes])], f"exhaustive_{total}"
    rng = np.random.default_rng(4100 + candidate.N * 101 + candidate.K)
    assignments = [[0 for _ in sizes]]
    for _ in range(samples - 1):
        assignments.append([int(rng.integers(0, size)) for size in sizes])
    return assignments, f"sampled_{len(assignments)}_of_{total}_plus"


def _diagnose_theory(N: int, K: int) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    data = _load_theory(N, K)
    candidate = _candidate_for_theory(N, K)
    if candidate is None:
        return [], {
            "theory": _theory_label(N, K),
            "N": N,
            "K": K,
            "selected_candidate_id": "",
            "selected_u1_level_L": "",
            "selected_u1_twist_sign": "",
            "selected_gluing_shift_ell": "",
            "selected_selection_rule": "",
            "best_variant": "",
            "best_construction_family": "",
            "best_normalization": "",
            "best_character_r": "",
            "unitarity_before": np.nan,
            "unitarity_after": np.nan,
            "s2_residual": np.nan,
            "verlinde_integrality_residual": np.nan,
            "verlinde_nonnegativity_min": np.nan,
            "fusion_associativity_residual": np.nan,
            "vacuum_identity_residual": np.nan,
            "qdim_residual": np.nan,
            "rank": 0,
            "singular_values": "",
            "failure_structure": "no_count_correct_candidate",
            "representative_dependence_summary": "not_applicable",
            "negative_controls_status": "NOT_ATTEMPTED",
            "negative_controls": "not_applicable",
            "final_label": "UN_UNITARITY_INCONCLUSIVE",
        }

    baseline_S = _extended_s_matrix(data, candidate)
    baseline = _variant_metrics(data, candidate, baseline_S, 1.0, "representative_quotient", "baseline_representative_times_G", representative_mode="canonical")
    baseline_unit = float(baseline["unitarity_residual"])
    baseline["unitarity_improvement_factor"] = 1.0
    rows = [baseline]

    for norm in NORMALIZATIONS:
        S = _orbit_sum_s(data, candidate, norm)
        rows.append(_variant_metrics(data, candidate, S, baseline_unit, "orbit_sum_normalization", f"orbit_sum_{norm}", normalization=norm, phase_mode="none"))

    for r in range(candidate.gluing_order):
        for phase_mode in ["difference", "sum", "source", "target"]:
            S = _orbit_sum_s(data, candidate, "one_over_G", character_r=r, phase_mode=phase_mode)
            rows.append(_variant_metrics(data, candidate, S, baseline_unit, "character_phase", f"character_r_{r}_{phase_mode}", normalization="one_over_G", character_r=r, phase_mode=phase_mode))

    # Extension vs quotient distinction.
    rows.append(_variant_metrics(data, candidate, _orbit_sum_s(data, candidate, "one_over_sqrt_orbit_product"), baseline_unit, "extension_vs_quotient", "invariant_orbit_quotient", normalization="one_over_sqrt_orbit_product"))
    rows.append(_variant_metrics(data, candidate, baseline_S, baseline_unit, "extension_vs_quotient", "extended_character_representative", representative_mode="canonical"))

    assignments, rep_mode = _representative_assignments(candidate)
    rep_units = []
    rep_qdims = []
    best_rep_row = None
    for n, assignment in enumerate(assignments):
        S = _representative_s(data, candidate, assignment)
        row = _variant_metrics(data, candidate, S, baseline_unit, "representative_dependence", f"representative_choice_{n}", representative_mode=rep_mode)
        rep_units.append(float(row["unitarity_residual"]))
        rep_qdims.append(float(row["qdim_max_error"]))
        if best_rep_row is None or float(row["unitarity_residual"]) < float(best_rep_row["unitarity_residual"]):
            best_rep_row = row
    if best_rep_row is not None:
        best_rep_row["notes"] = f"representative scan mode={rep_mode}; unitary range=[{min(rep_units):.3e},{max(rep_units):.3e}], qdim range=[{min(rep_qdims):.3e},{max(rep_qdims):.3e}]"
        rows.append(best_rep_row)

    pass_rows = [r for r in rows if r["status"] == "PASS"]
    best = _best_variant_row(rows)
    best_unit = float(best["unitarity_residual"])
    normalization_best = min((r for r in rows if r["diagnostic_family"] == "orbit_sum_normalization"), key=lambda r: float(r["unitarity_residual"]))
    character_best = min((r for r in rows if r["diagnostic_family"] == "character_phase"), key=lambda r: float(r["unitarity_residual"]))
    rep_variation = (max(rep_units) - min(rep_units)) if rep_units else 0.0
    control_rows, negative_controls_status, negative_controls = _negative_control_rows(
        data,
        candidate,
        baseline_unit,
        str(best.get("normalization") or ""),
    )
    rows.extend(control_rows)

    if pass_rows and negative_controls_status == "PASS_NEGATIVE_CONTROL":
        final_label = "UN_UNITARITY_REPAIRED"
    elif pass_rows:
        final_label = "UN_UNITARITY_INCONCLUSIVE"
    elif float(normalization_best["unitarity_improvement_factor"]) > 10.0:
        final_label = "UN_UNITARITY_FAIL_BY_NORMALIZATION"
    elif float(character_best["unitarity_improvement_factor"]) > 10.0:
        final_label = "UN_UNITARITY_FAIL_BY_MISSING_CHARACTER_PHASES"
    elif rep_variation > 0.1:
        final_label = "UN_UNITARITY_FAIL_BY_REPRESENTATIVE_GAUGE"
    elif float(best["qdim_max_error"]) < 1.0e-6 and best_unit > BACKEND_TOL:
        final_label = "UN_UNITARITY_REQUIRES_FIXED_POINT_OR_EXTENDED_CHARACTER_THEORY"
    else:
        final_label = "UN_UNITARITY_INCONCLUSIVE"

    failure_structure = (
        f"offdiag={best['max_offdiag_sdag_s']:.3e}; "
        f"diag_dev={best['max_diag_deviation_sdag_s']:.3e}; "
        f"block_charge={best['block_charge_residual']:.3e}; "
        f"block_nality={best['block_nality_residual']:.3e}; "
        f"block_box={best['block_box_residual']:.3e}"
    )
    summary = {
        "theory": _theory_label(N, K),
        "N": N,
        "K": K,
        "selected_candidate_id": candidate.candidate_id,
        "selected_u1_level_L": candidate.L,
        "selected_u1_twist_sign": candidate.u1_twist_sign,
        "selected_gluing_shift_ell": candidate.ell,
        "selected_selection_rule": candidate.selection_rule,
        "best_variant": best["variant_name"],
        "best_construction_family": best["construction_family"],
        "best_normalization": best["normalization"],
        "best_character_r": best["character_r"],
        "unitarity_before": baseline_unit,
        "unitarity_after": best_unit,
        "s2_residual": best["s2_residual"],
        "verlinde_integrality_residual": best["verlinde_integrality_residual"],
        "verlinde_nonnegativity_min": best["verlinde_nonnegativity_min"],
        "fusion_associativity_residual": best["fusion_associativity_residual"],
        "vacuum_identity_residual": best["vacuum_identity_residual"],
        "qdim_residual": best["qdim_max_error"],
        "rank": best["rank"],
        "singular_values": best["singular_values"],
        "failure_structure": failure_structure,
        "representative_dependence_summary": best_rep_row["notes"] if best_rep_row is not None else "not_scanned",
        "negative_controls_status": negative_controls_status,
        "negative_controls": negative_controls,
        "final_label": final_label,
    }
    return rows, summary


def _write_report(summary_rows: list[dict[str, Any]]) -> None:
    lines = [
        "# U(N)_K extension unitarity diagnosis",
        "",
        "This audit diagnoses U(N)_K simple-current extension candidates with",
        "correct orbit count and q-hook qdims but failed S-matrix unitarity.",
        "It does not alter any certified SU(N), level-rank, screening, TT, or KZ result.",
        "",
        "| theory | best variant | unitarity before | unitarity after | S2 | Verlinde int | qdim | controls | final label |",
        "|---|---|---:|---:|---:|---:|---:|---|---|",
    ]
    for row in summary_rows:
        lines.append(
            f"| {row['theory']} | {row['best_variant']} | {float(row['unitarity_before']):.3e} | "
            f"{float(row['unitarity_after']):.3e} | {float(row['s2_residual']):.3e} | "
            f"{float(row['verlinde_integrality_residual']):.3e} | {float(row['qdim_residual']):.3e} | "
            f"{row['negative_controls_status']} | **{row['final_label']}** |"
        )
    lines.extend([
        "",
        "## Failure Structure",
        "",
        "| theory | rank | failure structure | representative scan |",
        "|---|---:|---|---|",
    ])
    for row in summary_rows:
        lines.append(
            f"| {row['theory']} | {row['rank']} | {row['failure_structure']} | "
            f"{row['representative_dependence_summary']} |"
        )
    lines.extend([
        "",
        "## Negative Controls",
        "",
        "| theory | controls |",
        "|---|---|",
    ])
    for row in summary_rows:
        lines.append(f"| {row['theory']} | {row['negative_controls']} |")
    lines.extend([
        "",
        "## Interpretation",
        "",
        "A `UN_UNITARITY_REPAIRED` label is emitted only if a variant is unitary, has S^2=C, passes Verlinde integrality/nonnegativity/associativity and vacuum identity, preserves q-hook qdims, and the negative-control suite fails as expected.",
        "The controls test representative-quotient confusion, bad orbit normalization, wrong U(1) level, wrong charge selection, wrong gluing current, no quotient, and quotient without selection.",
        "If qdims remain correct but unitarity does not repair under normalizations, character phases, or representative choices, the remaining blocker is classified as requiring fixed-point or extended-character theory.",
        "",
    ])
    REPORT_PATH.write_text("\n".join(lines))


REPORT_PATH = OUTPUT_DIR / "un_extension_unitarity_diagnosis_report.md"


def run_experiment(_: argparse.Namespace | SimpleNamespace | None = None) -> dict[str, Any]:
    ensure_output_dir()
    detail_rows: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []
    for N, K in TARGETS:
        rows, summary = _diagnose_theory(N, K)
        detail_rows.extend(rows)
        summary_rows.append(summary)
    csv_write(OUTPUT_DIR / "un_extension_unitarity_diagnosis.csv", detail_rows, DETAIL_FIELDS)
    csv_write(OUTPUT_DIR / "un_extension_unitarity_diagnosis_by_theory.csv", summary_rows, SUMMARY_FIELDS)
    _write_report(summary_rows)
    status_rows = [
        {"diagnostic": row["theory"], "value": row["unitarity_after"], "status": "PASS" if row["final_label"] == "UN_UNITARITY_REPAIRED" else "WARN"}
        for row in summary_rows
    ]
    print_status_table("U(N)_K extension unitarity diagnosis", status_rows)
    print(f"Wrote {OUTPUT_DIR / 'un_extension_unitarity_diagnosis.csv'}")
    print(f"Wrote {OUTPUT_DIR / 'un_extension_unitarity_diagnosis_by_theory.csv'}")
    print(f"Wrote {REPORT_PATH}")
    return {"detail_rows": detail_rows, "summary_rows": summary_rows}


def build_parser() -> argparse.ArgumentParser:
    return argparse.ArgumentParser(description=__doc__)


def main() -> None:
    run_experiment(build_parser().parse_args())


if __name__ == "__main__":
    main()
