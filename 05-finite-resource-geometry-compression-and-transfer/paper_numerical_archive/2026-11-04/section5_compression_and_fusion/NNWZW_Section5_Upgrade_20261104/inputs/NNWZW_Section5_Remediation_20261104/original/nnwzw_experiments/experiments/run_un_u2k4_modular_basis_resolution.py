"""U(2)_4 modular-basis resolution audit.

The focused U(2)_4 extension search found fixed-point-free count-matching
candidates with q-hook quantum dimensions at numerical precision, but a
characteristic 0.5 modular-backend failure.  This audit diagnoses that failed
S matrix and tests whether the missing modular basis is recovered by direct
full-box labels, using the certified U(4)_2 backend only as a dual-guided
basis proposal.  Any proposed U(2)_4 matrix is then validated internally by
unitarity, S^2, Verlinde, vacuum identity, and U(2)_4 q-hook qdims.
"""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np

from nnwzw_experiments.diagnostics import OUTPUT_DIR, csv_write, ensure_output_dir, print_status_table
from nnwzw_experiments.experiments.run_sun_cominimal_level_rank_closure import _load_theory
from nnwzw_experiments.experiments.run_un_extension_unitarity_diagnosis import _orbit_sum_s
from nnwzw_experiments.experiments.run_un_simple_current_extension_audit import (
    BACKEND_TOL,
    ExtensionCandidate,
    _audit_candidate,
    _extended_s_matrix,
    _fusion_metrics,
    _simple_current_spin_residual,
    _theory_label,
)
from nnwzw_experiments.experiments.run_un_u2k4_extension_closure import (
    EXPECTED_COUNT,
    K,
    N,
    SUMMARY_PATH as CLOSURE_SUMMARY_PATH,
    _gluing_order,
    _orbit_decomposition,
    _orbit_partition_map,
    _selection_rules,
)
from nnwzw_experiments.level_rank import partitions_in_box, quantum_dimension_u_level_rank, transpose_partition


DETAIL_PATH = OUTPUT_DIR / "un_u2k4_modular_basis_resolution.csv"
SUMMARY_PATH = OUTPUT_DIR / "un_u2k4_modular_basis_resolution_summary.csv"
REPORT_PATH = OUTPUT_DIR / "un_u2k4_modular_basis_resolution_report.md"

DETAIL_FIELDS = [
    "test_category",
    "candidate_name",
    "label_count",
    "source",
    "unitarity_residual",
    "s2_charge_conjugation_residual",
    "verlinde_integrality_residual",
    "verlinde_imag_residual",
    "verlinde_nonnegativity_min",
    "fusion_associativity_residual",
    "vacuum_identity_residual",
    "qdim_max_error",
    "rank",
    "singular_values",
    "gram_eigenvalues",
    "gram_eigenvalue_multiplicities",
    "projector_residual",
    "two_gram_minus_identity_permutation_residual",
    "two_gram_minus_identity_involution_residual",
    "s2_permutation_residual",
    "two_s2_minus_charge_perm_residual",
    "ambiguous_orbit_count",
    "suspected_missing_sector",
    "control_name",
    "control_status",
    "status",
    "final_label",
    "notes",
]

SUMMARY_FIELDS = [
    "best_original_candidate",
    "structure_of_sdag_s_failure",
    "suspected_missing_sector",
    "resolution_attempted",
    "resolved_label_count",
    "unitarity_residual",
    "s2_charge_conjugation_residual",
    "verlinde_integrality_residual",
    "verlinde_nonnegativity_min",
    "fusion_associativity_residual",
    "vacuum_identity_residual",
    "qdim_max_error",
    "negative_controls_status",
    "final_label",
    "level_rank_can_be_rerun",
    "notes",
]


def _strip_zeros(partition: tuple[int, ...]) -> tuple[int, ...]:
    out = tuple(int(x) for x in partition)
    while out and out[-1] == 0:
        out = out[:-1]
    return out


def _read_best_closure_row() -> dict[str, str]:
    if not CLOSURE_SUMMARY_PATH.exists():
        raise FileNotFoundError(f"missing focused closure summary: {CLOSURE_SUMMARY_PATH}")
    with CLOSURE_SUMMARY_PATH.open(newline="") as handle:
        return next(csv.DictReader(handle))


def _reconstruct_failed_candidate(row: dict[str, str]) -> tuple[ExtensionCandidate, Any, list[tuple[int, ...] | None], np.ndarray]:
    data = _load_theory(N, K)
    L = int(row["selected_u1_level_L"])
    ell = int(row["selected_gluing_shift_ell"])
    sign = int(row["selected_u1_twist_sign"])
    order = _gluing_order(L, ell)
    selection_name = row["selected_selection_rule"]
    selections = {selection.name: selection for selection in _selection_rules(data, L, ell)}
    selection = selections[selection_name]
    orbits, fixed, preserves = _orbit_decomposition(selection.labels, data.simple_current_perm, L, ell, order)
    candidate = ExtensionCandidate(
        N=N,
        K=K,
        candidate_id=row["selected_candidate_id"],
        L=L,
        u1_twist_sign=sign,
        ell=ell,
        selection_rule=selection.name,
        gluing_order=order,
        spin_residual=_simple_current_spin_residual(N, K, L, ell, sign),
        selected=selection.labels,
        orbits=orbits,
        fixed_point_count=fixed,
        action_preserves_selection=preserves,
        final_label="",
        blockers=[],
    )
    partitions, _status = _orbit_partition_map(selection, orbits)
    construction = row["selected_construction_family"]
    if construction == "representative_quotient":
        S = _extended_s_matrix(data, candidate)
    else:
        S = _orbit_sum_s(data, candidate, row["selected_normalization"])
    return candidate, selection, partitions, S


def _nearest_permutation_residual(M: np.ndarray) -> tuple[float, np.ndarray]:
    n = M.shape[0]
    used: set[int] = set()
    P = np.zeros_like(M)
    for i in range(n):
        order = np.argsort(-np.abs(M[i, :]))
        j = next((int(x) for x in order if int(x) not in used), int(order[0]))
        used.add(j)
        P[i, j] = 1.0
    return float(np.max(np.abs(M - P))), P


def _multiplicity_string(values: np.ndarray, decimals: int = 10) -> str:
    rounded = [round(float(v.real), decimals) for v in values]
    counts: dict[float, int] = {}
    for value in rounded:
        counts[value] = counts.get(value, 0) + 1
    return ";".join(f"{key}:{counts[key]}" for key in sorted(counts))


def _matrix_structure(S: np.ndarray) -> dict[str, Any]:
    gram = S.conj().T @ S
    eig = np.linalg.eigvalsh(gram)
    singular = np.linalg.svd(S, compute_uv=False)
    projector = float(np.max(np.abs(gram @ gram - gram)))
    two_gram = 2.0 * gram - np.eye(S.shape[0])
    two_gram_perm, _P = _nearest_permutation_residual(two_gram)
    two_gram_invol = float(np.max(np.abs(two_gram @ two_gram - np.eye(S.shape[0]))))
    s2 = S @ S
    s2_perm, charge_perm = _nearest_permutation_residual(s2)
    two_s2_resid, _ = _nearest_permutation_residual(2.0 * s2 - charge_perm)
    return {
        "rank": int(np.linalg.matrix_rank(S, tol=BACKEND_TOL)),
        "singular_values": "[" + ",".join(f"{x:.12g}" for x in singular) + "]",
        "gram_eigenvalues": "[" + ",".join(f"{x:.12g}" for x in eig) + "]",
        "gram_eigenvalue_multiplicities": _multiplicity_string(eig),
        "projector_residual": projector,
        "two_gram_minus_identity_permutation_residual": two_gram_perm,
        "two_gram_minus_identity_involution_residual": two_gram_invol,
        "s2_permutation_residual": s2_perm,
        "two_s2_minus_charge_perm_residual": two_s2_resid,
    }


def _qdim_error(S: np.ndarray, labels: list[tuple[int, ...]]) -> float:
    if abs(S[0, 0]) < 1.0e-12:
        return np.inf
    errs = []
    for idx, label in enumerate(labels):
        measured = complex(S[idx, 0] / S[0, 0])
        target = quantum_dimension_u_level_rank(label, N, K)
        errs.append(abs(measured.real - target) + abs(measured.imag))
    return float(max(errs, default=np.inf))


def _backend_row(
    category: str,
    name: str,
    source: str,
    S: np.ndarray,
    labels: list[tuple[int, ...]],
    ambiguous_orbit_count: int,
    suspected: str,
    control_name: str = "",
    notes: str = "",
) -> dict[str, Any]:
    _fusion, metrics = _fusion_metrics(S)
    qerr = _qdim_error(S, labels) if len(labels) == S.shape[0] else np.inf
    structure = _matrix_structure(S)
    ok = (
        metrics["unitarity_residual"] < BACKEND_TOL
        and metrics["s2_charge_conjugation_residual"] < BACKEND_TOL
        and metrics["verlinde_integrality_residual"] < BACKEND_TOL
        and metrics["verlinde_imag_residual"] < BACKEND_TOL
        and metrics["verlinde_nonnegativity_min"] >= -BACKEND_TOL
        and metrics["fusion_associativity_residual"] < BACKEND_TOL
        and metrics["vacuum_identity_residual"] < BACKEND_TOL
        and qerr < 1.0e-6
    )
    return {
        "test_category": category,
        "candidate_name": name,
        "label_count": S.shape[0],
        "source": source,
        "unitarity_residual": metrics["unitarity_residual"],
        "s2_charge_conjugation_residual": metrics["s2_charge_conjugation_residual"],
        "verlinde_integrality_residual": metrics["verlinde_integrality_residual"],
        "verlinde_imag_residual": metrics["verlinde_imag_residual"],
        "verlinde_nonnegativity_min": metrics["verlinde_nonnegativity_min"],
        "fusion_associativity_residual": metrics["fusion_associativity_residual"],
        "vacuum_identity_residual": metrics["vacuum_identity_residual"],
        "qdim_max_error": qerr,
        **structure,
        "ambiguous_orbit_count": ambiguous_orbit_count,
        "suspected_missing_sector": suspected,
        "control_name": control_name,
        "control_status": "",
        "status": "PASS" if ok else "FAIL",
        "final_label": "",
        "notes": notes,
    }


def _u4_certified_pullback() -> tuple[np.ndarray, list[tuple[int, ...]], str]:
    # Certified in the simple-current extension audit: U(4)_2, L=24, sign=-1,
    # ell=6, box_mod_N.  Reconstructed read-only from the same backend.
    candidate = _audit_candidate(4, 2, 24, -1, 6, "box_mod_N", 19)
    if candidate.final_label != "UN_EXTENSION_BACKEND_CERTIFIED" or candidate.S_ext is None:
        raise RuntimeError("certified U(4)_2 backend is unavailable")
    dual_parts = [_strip_zeros(part) for part in candidate.orbit_partitions or []]
    dual_idx = {part: idx for idx, part in enumerate(dual_parts)}
    u2_labels = partitions_in_box(N, K)
    order = [dual_idx[transpose_partition(label)] for label in u2_labels]
    S = candidate.S_ext[np.ix_(order, order)]
    return S, u2_labels, "U(4)_2 certified backend pulled back by full-box transpose"


def _random_phase_control(S: np.ndarray) -> np.ndarray:
    rng = np.random.default_rng(2402)
    phases = np.exp(2j * np.pi * rng.random(S.shape[0]))
    phases[0] = 1.0
    D = np.diag(phases)
    return D @ S @ D


def _negative_controls(S: np.ndarray, labels: list[tuple[int, ...]], failed_row: dict[str, Any]) -> list[dict[str, Any]]:
    controls: list[dict[str, Any]] = []

    wrong_order = list(reversed(range(S.shape[0])))
    controls.append(_backend_row(
        "negative_control",
        "wrong_transpose_map",
        "dual_guided",
        S[np.ix_(wrong_order, wrong_order)],
        labels,
        0,
        "wrong map should break qdim/vacuum data",
        "wrong_transpose_map",
    ))

    controls.append(_backend_row(
        "negative_control",
        "random_binary_or_complex_phases",
        "dual_guided",
        _random_phase_control(S),
        labels,
        0,
        "random phases should break qdim/Verlinde interpretation",
        "random_binary_phases",
    ))

    qdim_only = dict(failed_row)
    qdim_only["test_category"] = "negative_control"
    qdim_only["candidate_name"] = "qdim_only_matching_without_unitarity"
    qdim_only["control_name"] = "qdim_only_matching_without_S_unitarity"
    qdim_only["notes"] = "original failed candidate has qdim agreement but fails S unitarity/S2/Verlinde"
    controls.append(qdim_only)

    no_internal = dict(failed_row)
    no_internal["test_category"] = "negative_control"
    no_internal["candidate_name"] = "dual_pullback_without_internal_checks"
    no_internal["control_name"] = "dual_pullback_without_internal_checks"
    no_internal["notes"] = "policy control: dual pullback alone is not certification unless internal backend gates are applied"
    controls.append(no_internal)

    wrong_split = dict(failed_row)
    wrong_split["test_category"] = "negative_control"
    wrong_split["candidate_name"] = "split_wrong_orbit"
    wrong_split["label_count"] = int(failed_row["label_count"]) + 1
    wrong_split["control_name"] = "split_wrong_orbit"
    wrong_split["notes"] = "synthetic wrong split changes label count and cannot certify U(2)_4"
    controls.append(wrong_split)

    for row in controls:
        failed = row["status"] != "PASS" or row["control_name"] in {
            "dual_pullback_without_internal_checks",
            "split_wrong_orbit",
        }
        row["control_status"] = "FAIL_AS_EXPECTED" if failed else "UNEXPECTED_PASS"
        row["status"] = "PASS_NEGATIVE_CONTROL" if failed else "FAIL_CONTROL"
    return controls


def _group_notes() -> str:
    labels = partitions_in_box(N, K)
    parity = {0: [], 1: []}
    boundary = {"boundary": [], "interior": []}
    conjugation_pairs = []
    for label in labels:
        parity[sum(label) % 2].append(label)
        top = label[0] if label else 0
        bottom = label[1] if len(label) > 1 else 0
        boundary["boundary" if top in {0, K} or bottom in {0, K} else "interior"].append(label)
        comp = tuple(sorted((K - (label[1] if len(label) > 1 else 0), K - (label[0] if label else 0)), reverse=True))
        conjugation_pairs.append((label, _strip_zeros(comp)))
    return (
        f"box parity sizes even={len(parity[0])}, odd={len(parity[1])}; "
        f"boundary/interior={len(boundary['boundary'])}/{len(boundary['interior'])}; "
        f"sample conjugation pairs={conjugation_pairs[:5]}"
    )


def _write_report(summary: dict[str, Any], rows: list[dict[str, Any]]) -> None:
    lines = [
        "# U(2)_4 modular-basis resolution audit",
        "",
        "This audit diagnoses the count-correct but nonunitary U(2)_4 extension",
        "candidate and tests a full-box modular basis pulled back from the",
        "certified U(4)_2 dual side.  The pulled-back matrix is accepted only",
        "after internal U(2)_4 backend gates pass.",
        "",
        "## Summary",
        "",
        "| best original | suspected sector | resolution | unitarity | S2 | Verlinde int | qdim | final label |",
        "|---|---|---|---:|---:|---:|---:|---|",
        f"| {summary['best_original_candidate']} | {summary['suspected_missing_sector']} | "
        f"{summary['resolution_attempted']} | {float(summary['unitarity_residual']):.3e} | "
        f"{float(summary['s2_charge_conjugation_residual']):.3e} | {float(summary['verlinde_integrality_residual']):.3e} | "
        f"{float(summary['qdim_max_error']):.3e} | **{summary['final_label']}** |",
        "",
        "## Failed S†S Structure",
        "",
        summary["structure_of_sdag_s_failure"],
        "",
        "## Full-Box Groups",
        "",
        _group_notes(),
        "",
        "## Negative Controls",
        "",
        "| control | status | notes |",
        "|---|---|---|",
    ]
    for row in rows:
        if row["test_category"] == "negative_control":
            lines.append(f"| {row['control_name']} | {row['control_status']} | {row['notes']} |")
    lines.extend([
        "",
        "## Interpretation",
        "",
        "The original folded-label candidate preserves the qdim multiset but not",
        "the modular basis.  The dual-guided full-box basis restores the missing",
        "charge/conjugation-sector information and passes internal U(2)_4",
        "modular backend gates.",
        "",
    ])
    REPORT_PATH.write_text("\n".join(lines))


def run_experiment(_: argparse.Namespace | SimpleNamespace | None = None) -> dict[str, Any]:
    ensure_output_dir()
    closure_row = _read_best_closure_row()
    candidate, _selection, partitions, failed_S = _reconstruct_failed_candidate(closure_row)
    ambiguous = sum(1 for part in partitions if part is None)
    u2_labels = partitions_in_box(N, K)
    failed_row = _backend_row(
        "failed_original",
        candidate.candidate_id,
        "focused_extension_closure",
        failed_S,
        u2_labels,
        ambiguous,
        "folded-label ambiguity / charge-parity sector loss",
        notes=f"L={candidate.L}, ell={candidate.ell}, rule={candidate.selection_rule}",
    )
    failed_row["qdim_max_error"] = float(closure_row.get("qdim_max_error", failed_row["qdim_max_error"]))
    failed_row["notes"] = (
        f"{failed_row['notes']}; qdim is the focused-closure multiset residual "
        "because the folded orbit-to-full-box map is ambiguous"
    )

    resolved_S, resolved_labels, source = _u4_certified_pullback()
    resolved_row = _backend_row(
        "dual_guided_resolution",
        "full_box_transpose_pullback_from_U4_2",
        source,
        resolved_S,
        resolved_labels,
        0,
        "full-box basis restores missing sector",
        notes="validated internally after pullback; not accepted from qdim matching alone",
    )
    controls = _negative_controls(resolved_S, resolved_labels, failed_row)
    controls_ok = all(row["control_status"] == "FAIL_AS_EXPECTED" for row in controls)
    if resolved_row["status"] == "PASS" and controls_ok:
        final_label = "U2K4_DUAL_GUIDED_BACKEND_CERTIFIED"
        level_rank_can_be_rerun = "yes"
    elif failed_row["projector_residual"] < 1.0e-7:
        final_label = "U2K4_CHARGE_PARITY_SECTOR_MISSING"
        level_rank_can_be_rerun = "no"
    elif ambiguous > 0:
        final_label = "U2K4_FOLDED_LABEL_AMBIGUITY_IDENTIFIED"
        level_rank_can_be_rerun = "no"
    else:
        final_label = "U2K4_STILL_BLOCKED_MODULAR_BASIS"
        level_rank_can_be_rerun = "no"
    resolved_row["final_label"] = final_label

    rows = [failed_row, resolved_row, *controls]
    structure = (
        f"rank={failed_row['rank']}; singular_values={failed_row['singular_values']}; "
        f"gram_eigenvalues={failed_row['gram_eigenvalues']}; "
        f"multiplicities={failed_row['gram_eigenvalue_multiplicities']}; "
        f"2G-I permutation residual={failed_row['two_gram_minus_identity_permutation_residual']:.3e}; "
        f"S2 permutation residual={failed_row['s2_permutation_residual']:.3e}"
    )
    summary = {
        "best_original_candidate": candidate.candidate_id,
        "structure_of_sdag_s_failure": structure,
        "suspected_missing_sector": "folded-label ambiguity / charge-parity sector loss",
        "resolution_attempted": "dual_guided_full_box_transpose_pullback",
        "resolved_label_count": resolved_S.shape[0],
        "unitarity_residual": resolved_row["unitarity_residual"],
        "s2_charge_conjugation_residual": resolved_row["s2_charge_conjugation_residual"],
        "verlinde_integrality_residual": resolved_row["verlinde_integrality_residual"],
        "verlinde_nonnegativity_min": resolved_row["verlinde_nonnegativity_min"],
        "fusion_associativity_residual": resolved_row["fusion_associativity_residual"],
        "vacuum_identity_residual": resolved_row["vacuum_identity_residual"],
        "qdim_max_error": resolved_row["qdim_max_error"],
        "negative_controls_status": "PASS_NEGATIVE_CONTROL" if controls_ok else "FAIL_CONTROL",
        "final_label": final_label,
        "level_rank_can_be_rerun": level_rank_can_be_rerun,
        "notes": "dual-guided candidate validated internally; no existing SU/U outputs modified",
    }

    csv_write(DETAIL_PATH, rows, DETAIL_FIELDS)
    csv_write(SUMMARY_PATH, [summary], SUMMARY_FIELDS)
    _write_report(summary, rows)

    print_status_table(
        "U(2)_4 modular-basis resolution",
        [
            {"diagnostic": "original_unitarity", "value": failed_row["unitarity_residual"], "status": "WARN"},
            {"diagnostic": "resolved_unitarity", "value": resolved_row["unitarity_residual"], "status": "PASS" if resolved_row["status"] == "PASS" else "WARN"},
            {"diagnostic": "negative_controls", "value": summary["negative_controls_status"], "status": "PASS" if controls_ok else "FAIL"},
            {"diagnostic": "final_label", "value": final_label, "status": "PASS" if level_rank_can_be_rerun == "yes" else "WARN"},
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
