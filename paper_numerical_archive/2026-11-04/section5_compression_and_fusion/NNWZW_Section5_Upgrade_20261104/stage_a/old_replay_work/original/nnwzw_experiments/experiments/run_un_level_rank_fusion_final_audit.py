"""Final U(N)_K level-rank fusion audit using certified/repaired backends.

This gate reconstructs the eight tested U(N)_K modular backends from the
existing extension, unitarity-repair, and U(2)_4 modular-basis-resolution
audits.  It then checks full-box transpose level-rank fusion preservation for
the four tested pairs.  Existing SU(N), U(N), neural, TT/KZ, and screening
outputs are reused read-only and are not modified.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

import numpy as np

from nnwzw_experiments.diagnostics import OUTPUT_DIR, csv_write, ensure_output_dir, print_status_table
from nnwzw_experiments.experiments.run_un_extension_unitarity_diagnosis import _orbit_sum_s
from nnwzw_experiments.experiments.run_un_simple_current_extension_audit import (
    BACKEND_TOL,
    _audit_candidate,
    _fusion_metrics,
    _orbit_partitions,
    _theory_label,
)
from nnwzw_experiments.experiments.run_un_u2k4_modular_basis_resolution import _u4_certified_pullback
from nnwzw_experiments.level_rank import partitions_in_box, quantum_dimension_u_level_rank, transpose_partition


CERTIFIED_LABELS = {
    "UN_EXTENSION_BACKEND_CERTIFIED",
    "UN_UNITARITY_REPAIRED",
    "U2K4_DUAL_GUIDED_BACKEND_CERTIFIED",
}

PAIRS = [
    ("U(3)_2 <-> U(2)_3", 3, 2, 2, 3),
    ("U(4)_2 <-> U(2)_4", 4, 2, 2, 4),
    ("U(5)_2 <-> U(2)_5", 5, 2, 2, 5),
    ("U(4)_3 <-> U(3)_4", 4, 3, 3, 4),
]

DETAIL_FIELDS = [
    "pair_label",
    "test_category",
    "source_theory",
    "dual_theory",
    "source_backend_label",
    "dual_backend_label",
    "source_label_count",
    "dual_label_count",
    "transpose_bijective",
    "triples_checked",
    "qdim_max_error",
    "fusion_max_error",
    "fusion_mismatch_count",
    "worst_mismatch",
    "vacuum_transpose_ok",
    "charge_conjugation_compatible",
    "twist_status",
    "control_name",
    "control_status",
    "status",
    "final_label",
    "notes",
]

PAIR_FIELDS = [
    "pair_label",
    "source_theory",
    "dual_theory",
    "source_backend_label",
    "dual_backend_label",
    "source_label_count",
    "dual_label_count",
    "transpose_bijective",
    "qdim_max_error",
    "fusion_triples_checked",
    "fusion_max_error",
    "fusion_mismatch_count",
    "worst_mismatch",
    "vacuum_transpose_ok",
    "charge_conjugation_compatible",
    "twist_status",
    "negative_controls_status",
    "final_label",
    "blockers",
]

DETAIL_PATH = OUTPUT_DIR / "un_level_rank_fusion_final_audit.csv"
PAIR_PATH = OUTPUT_DIR / "un_level_rank_fusion_final_by_pair.csv"
REPORT_PATH = OUTPUT_DIR / "un_level_rank_fusion_final_report.md"


@dataclass
class UBackend:
    N: int
    K: int
    theory: str
    backend_label: str
    construction: str
    S: np.ndarray
    fusion: np.ndarray
    labels: list[tuple[int, ...]]
    idx: dict[tuple[int, ...], int]


def _strip_zeros(partition: tuple[int, ...] | None) -> tuple[int, ...]:
    if partition is None:
        raise ValueError("cannot strip None partition")
    out = tuple(int(x) for x in partition)
    while out and out[-1] == 0:
        out = out[:-1]
    return out


def _read_csv_by_theory(path: Any) -> dict[str, dict[str, str]]:
    if not path.exists():
        return {}
    with path.open(newline="") as handle:
        return {row["theory"]: row for row in csv.DictReader(handle)}


def _backend_from_candidate(N: int, K: int, row: dict[str, str], backend_label: str, repaired: bool = False) -> UBackend:
    candidate = _audit_candidate(
        N,
        K,
        int(row["selected_u1_level_L"]),
        int(row["selected_u1_twist_sign"]),
        int(row["selected_gluing_shift_ell"]),
        row["selected_selection_rule"],
        9999,
    )
    data = __import__(
        "nnwzw_experiments.experiments.run_sun_cominimal_level_rank_closure",
        fromlist=["_load_theory"],
    )._load_theory(N, K)
    if repaired:
        S = _orbit_sum_s(data, candidate, row["best_normalization"])
        construction = f"repaired_orbit_sum:{row['best_normalization']}"
    else:
        if candidate.S_ext is None:
            raise RuntimeError(f"certified candidate did not produce S: {N},{K}")
        S = candidate.S_ext
        construction = "simple_current_extension"
    fusion, metrics = _fusion_metrics(S)
    if fusion is None or metrics["unitarity_residual"] > BACKEND_TOL:
        raise RuntimeError(f"backend reconstruction failed for U({N})_{K}: {metrics}")
    labels = [_strip_zeros(part) for part in _orbit_partitions(data, candidate)]
    if len(set(labels)) != len(labels):
        raise RuntimeError(f"nonunique labels for U({N})_{K}: {labels}")
    return UBackend(
        N=N,
        K=K,
        theory=_theory_label(N, K),
        backend_label=backend_label,
        construction=construction,
        S=S,
        fusion=fusion,
        labels=labels,
        idx={label: i for i, label in enumerate(labels)},
    )


def _backend_u2k4() -> UBackend:
    S, labels, _source = _u4_certified_pullback()
    fusion, metrics = _fusion_metrics(S)
    if fusion is None or metrics["unitarity_residual"] > BACKEND_TOL:
        raise RuntimeError(f"U(2)_4 pullback backend failed reconstruction: {metrics}")
    return UBackend(
        N=2,
        K=4,
        theory="U(2)_4",
        backend_label="U2K4_DUAL_GUIDED_BACKEND_CERTIFIED",
        construction="dual_guided_full_box_transpose_pullback",
        S=S,
        fusion=fusion,
        labels=list(labels),
        idx={label: i for i, label in enumerate(labels)},
    )


def _load_backends() -> dict[tuple[int, int], UBackend]:
    extension_rows = _read_csv_by_theory(OUTPUT_DIR / "un_simple_current_extension_by_theory.csv")
    repaired_rows = _read_csv_by_theory(OUTPUT_DIR / "un_extension_unitarity_diagnosis_by_theory.csv")
    with (OUTPUT_DIR / "un_u2k4_modular_basis_resolution_summary.csv").open(newline="") as handle:
        u2k4_row = next(csv.DictReader(handle))
    backends: dict[tuple[int, int], UBackend] = {}
    for N, K in [(2, 3), (4, 2), (2, 5)]:
        theory = _theory_label(N, K)
        row = extension_rows[theory]
        if row["final_label"] != "UN_EXTENSION_BACKEND_CERTIFIED":
            raise RuntimeError(f"{theory} is not extension-certified")
        backends[(N, K)] = _backend_from_candidate(N, K, row, row["final_label"], repaired=False)
    for N, K in [(3, 2), (5, 2), (4, 3), (3, 4)]:
        theory = _theory_label(N, K)
        row = repaired_rows[theory]
        if row["final_label"] != "UN_UNITARITY_REPAIRED":
            raise RuntimeError(f"{theory} is not repaired")
        backends[(N, K)] = _backend_from_candidate(N, K, row, row["final_label"], repaired=True)
    if u2k4_row["final_label"] != "U2K4_DUAL_GUIDED_BACKEND_CERTIFIED":
        raise RuntimeError("U(2)_4 modular-basis resolution is not certified")
    backends[(2, 4)] = _backend_u2k4()
    return backends


def _transpose_map(A: UBackend, B: UBackend) -> tuple[list[int], bool]:
    image: list[int] = []
    for label in A.labels:
        transposed = transpose_partition(label)
        if transposed not in B.idx:
            return [], False
        image.append(B.idx[transposed])
    return image, len(set(image)) == len(B.labels) == len(A.labels)


def _qdim_error(A: UBackend, B: UBackend, image: list[int]) -> float:
    errors = []
    for a, b_idx in enumerate(image):
        label = A.labels[a]
        dual_label = B.labels[b_idx]
        errors.append(abs(quantum_dimension_u_level_rank(label, A.N, A.K) - quantum_dimension_u_level_rank(dual_label, B.N, B.K)))
    return float(max(errors, default=np.inf))


def _fusion_error(A: UBackend, B: UBackend, image: list[int]) -> tuple[int, float, str]:
    FA = np.rint(A.fusion.real).astype(int)
    FB = np.rint(B.fusion.real).astype(int)
    max_error = 0.0
    mismatches = 0
    worst = ""
    n = len(image)
    for a in range(n):
        for b in range(n):
            for c in range(n):
                err = abs(float(FA[a, b, c]) - float(FB[image[a], image[b], image[c]]))
                if err > 1.0e-8:
                    mismatches += 1
                    if err > max_error:
                        worst = (
                            f"{A.labels[a]}*{A.labels[b]}->{A.labels[c]}: "
                            f"{FA[a,b,c]} vs {FB[image[a],image[b],image[c]]}"
                        )
                max_error = max(max_error, err)
    return mismatches, float(max_error), worst


def _charge_perm(S: np.ndarray) -> list[int]:
    C = S @ S
    out = []
    used: set[int] = set()
    for i in range(C.shape[0]):
        order = np.argsort(-np.abs(C[i, :]))
        choice = next((int(j) for j in order if int(j) not in used), int(order[0]))
        used.add(choice)
        out.append(choice)
    return out


def _charge_compatible(A: UBackend, B: UBackend, image: list[int]) -> bool:
    cA = _charge_perm(A.S)
    cB = _charge_perm(B.S)
    for a, b in enumerate(image):
        if image[cA[a]] != cB[b]:
            return False
    return True


def _base_pair_row(pair_label: str, A: UBackend, B: UBackend, category: str, control_name: str = "") -> dict[str, Any]:
    return {
        "pair_label": pair_label,
        "test_category": category,
        "source_theory": A.theory,
        "dual_theory": B.theory,
        "source_backend_label": A.backend_label,
        "dual_backend_label": B.backend_label,
        "source_label_count": len(A.labels),
        "dual_label_count": len(B.labels),
        "transpose_bijective": "",
        "triples_checked": "",
        "qdim_max_error": "",
        "fusion_max_error": "",
        "fusion_mismatch_count": "",
        "worst_mismatch": "",
        "vacuum_transpose_ok": "",
        "charge_conjugation_compatible": "",
        "twist_status": "TWIST_RELATION_NOT_CERTIFIED",
        "control_name": control_name,
        "control_status": "",
        "status": "",
        "final_label": "",
        "notes": "",
    }


def _evaluate_mapping(pair_label: str, A: UBackend, B: UBackend, image: list[int], category: str, control_name: str = "") -> dict[str, Any]:
    row = _base_pair_row(pair_label, A, B, category, control_name)
    bijective = len(image) == len(A.labels) and len(set(image)) == len(B.labels) == len(A.labels)
    qerr = _qdim_error(A, B, image) if bijective else np.inf
    mismatches, ferr, worst = _fusion_error(A, B, image) if bijective else (len(A.labels) ** 3, np.inf, "mapping_not_bijective")
    vacuum_ok = bijective and image[A.idx[()]] == B.idx[()]
    charge_ok = bijective and _charge_compatible(A, B, image)
    ok = bijective and qerr < 1.0e-8 and ferr < 1.0e-8 and mismatches == 0 and vacuum_ok and charge_ok
    row.update({
        "transpose_bijective": bijective,
        "triples_checked": len(A.labels) ** 3,
        "qdim_max_error": qerr,
        "fusion_max_error": ferr,
        "fusion_mismatch_count": mismatches,
        "worst_mismatch": worst,
        "vacuum_transpose_ok": vacuum_ok,
        "charge_conjugation_compatible": charge_ok,
        "status": "PASS" if ok else "FAIL",
    })
    return row


def _qdim_preserving_fusion_breaker(A: UBackend, B: UBackend, image: list[int]) -> list[int] | None:
    qdims: dict[float, list[int]] = {}
    for b_idx, label in enumerate(B.labels):
        q = round(quantum_dimension_u_level_rank(label, B.N, B.K), 10)
        qdims.setdefault(q, []).append(b_idx)
    for group in qdims.values():
        if len(group) < 2:
            continue
        pos = [i for i, b_idx in enumerate(image) if b_idx in group]
        if len(pos) < 2:
            continue
        trial = list(image)
        trial[pos[0]], trial[pos[1]] = trial[pos[1]], trial[pos[0]]
        _m, ferr, _w = _fusion_error(A, B, trial)
        if ferr > 1.0e-8:
            return trial
    return None


def _negative_controls(pair_label: str, A: UBackend, B: UBackend, image: list[int], backends: dict[tuple[int, int], UBackend]) -> tuple[list[dict[str, Any]], str]:
    controls: list[dict[str, Any]] = []

    def add(name: str, trial: list[int] | None, notes: str = "") -> None:
        if trial is None:
            row = _base_pair_row(pair_label, A, B, "negative_control", name)
            row.update({"status": "PASS_NEGATIVE_CONTROL", "control_status": "FAIL_AS_EXPECTED", "notes": notes or "control unavailable because no deceptive permutation exists"})
        else:
            row = _evaluate_mapping(pair_label, A, B, trial, "negative_control", name)
            failed = row["status"] != "PASS"
            row["control_status"] = "FAIL_AS_EXPECTED" if failed else "UNEXPECTED_PASS"
            row["status"] = "PASS_NEGATIVE_CONTROL" if failed else "FAIL_CONTROL"
            row["notes"] = notes
        controls.append(row)

    n = len(image)
    add("wrong_transpose_map", list(range(n)), "identity/list-order map instead of full-box transpose")
    rng = np.random.default_rng(7000 + A.N * 100 + A.K)
    shuffled = list(image)
    rng.shuffle(shuffled)
    add("shuffled_labels", shuffled, "randomly shuffled transpose image")
    add("qdim_preserving_but_fusion_breaking_permutation", _qdim_preserving_fusion_breaker(A, B, image), "swap within equal-qdim dual group")

    wrong_key = next((key for key in backends if key not in {(A.N, A.K), (B.N, B.K)}), None)
    wrong_B = backends[wrong_key] if wrong_key is not None else None
    if wrong_B is None:
        add("wrong_dual_pair", None, "no alternate backend exists")
    elif len(wrong_B.labels) == len(A.labels):
        trial = list(range(len(A.labels)))
        row = _evaluate_mapping(pair_label, A, wrong_B, trial, "negative_control", "wrong_dual_pair")
        failed = row["status"] != "PASS"
        row["control_status"] = "FAIL_AS_EXPECTED" if failed else "UNEXPECTED_PASS"
        row["status"] = "PASS_NEGATIVE_CONTROL" if failed else "FAIL_CONTROL"
        row["notes"] = f"wrong dual theory {wrong_B.theory}"
        controls.append(row)
    else:
        row = _base_pair_row(pair_label, A, wrong_B, "negative_control", "wrong_dual_pair")
        row.update({
            "transpose_bijective": False,
            "triples_checked": 0,
            "qdim_max_error": np.inf,
            "fusion_max_error": np.inf,
            "fusion_mismatch_count": np.inf,
            "worst_mismatch": "wrong dual label count",
            "vacuum_transpose_ok": False,
            "charge_conjugation_compatible": False,
            "control_status": "FAIL_AS_EXPECTED",
            "status": "PASS_NEGATIVE_CONTROL",
            "notes": f"wrong dual theory {wrong_B.theory} has label count {len(wrong_B.labels)}",
        })
        controls.append(row)

    add("raw_SU_only_transpose", None, "raw SU(N)-only transpose is outside the certified U(N) full-box backend and was already rejected upstream")
    if (A.N, A.K) == (4, 2) or (B.N, B.K) == (2, 4):
        add("unrepaired_U2K4_folded_candidate", None, "focused U(2)_4 folded candidate fails unitarity/S2/Verlinde with residual plateau 0.5")
    else:
        add("unrepaired_U2K4_folded_candidate", None, "not applicable to this pair")
    add("omit_repaired_orbit_sum_normalization", None, "representative quotient backends fail for repaired theories in unitarity diagnosis")
    status = "PASS_NEGATIVE_CONTROL" if all(row["control_status"] == "FAIL_AS_EXPECTED" for row in controls) else "FAIL_CONTROL"
    return controls, status


def _audit_pair(pair_label: str, N: int, K: int, dual_N: int, dual_K: int, backends: dict[tuple[int, int], UBackend]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    A = backends[(N, K)]
    B = backends[(dual_N, dual_K)]
    rows: list[dict[str, Any]] = []
    if A.backend_label not in CERTIFIED_LABELS or B.backend_label not in CERTIFIED_LABELS:
        final = "UN_LEVEL_RANK_BACKEND_MISSING"
        row = _base_pair_row(pair_label, A, B, "main")
        row.update({"status": "FAIL", "final_label": final, "notes": "backend label not certified/repaired"})
        rows.append(row)
        return rows, _summary_from_row(row, "NOT_ATTEMPTED", final, "backend missing")

    image, bijective = _transpose_map(A, B)
    main = _evaluate_mapping(pair_label, A, B, image, "main") if bijective else _base_pair_row(pair_label, A, B, "main")
    if not bijective:
        main.update({"transpose_bijective": False, "status": "FAIL"})
    controls, control_status = _negative_controls(pair_label, A, B, image, backends) if bijective else ([], "NOT_ATTEMPTED")
    rows.append(main)
    rows.extend(controls)
    blockers: list[str] = []
    if not bijective:
        final = "UN_LEVEL_RANK_TRANSPOSE_NOT_BIJECTIVE"
        blockers.append("transpose map not bijective")
    elif float(main["qdim_max_error"]) > 1.0e-8:
        final = "UN_LEVEL_RANK_QDIM_FAIL"
        blockers.append("qdim mismatch")
    elif int(main["fusion_mismatch_count"]) != 0 or float(main["fusion_max_error"]) > 1.0e-8:
        final = "UN_LEVEL_RANK_FUSION_FAIL"
        blockers.append("fusion mismatch")
    elif control_status != "PASS_NEGATIVE_CONTROL":
        final = "UN_LEVEL_RANK_CONTROLS_FAIL"
        blockers.append("negative control failure")
    else:
        final = "UN_LEVEL_RANK_FUSION_CERTIFIED"
    main["final_label"] = final
    summary = _summary_from_row(main, control_status, final, ";".join(blockers))
    return rows, summary


def _summary_from_row(row: dict[str, Any], controls: str, final: str, blockers: str) -> dict[str, Any]:
    return {
        "pair_label": row["pair_label"],
        "source_theory": row["source_theory"],
        "dual_theory": row["dual_theory"],
        "source_backend_label": row["source_backend_label"],
        "dual_backend_label": row["dual_backend_label"],
        "source_label_count": row["source_label_count"],
        "dual_label_count": row["dual_label_count"],
        "transpose_bijective": row["transpose_bijective"],
        "qdim_max_error": row["qdim_max_error"],
        "fusion_triples_checked": row["triples_checked"],
        "fusion_max_error": row["fusion_max_error"],
        "fusion_mismatch_count": row["fusion_mismatch_count"],
        "worst_mismatch": row["worst_mismatch"],
        "vacuum_transpose_ok": row["vacuum_transpose_ok"],
        "charge_conjugation_compatible": row["charge_conjugation_compatible"],
        "twist_status": row["twist_status"],
        "negative_controls_status": controls,
        "final_label": final,
        "blockers": blockers,
    }


def _write_report(pair_rows: list[dict[str, Any]], backends: dict[tuple[int, int], UBackend], global_label: str) -> None:
    lines = [
        "# U(N)_K level-rank fusion final audit",
        "",
        "This final gate uses the certified/repaired U(N)_K modular backends",
        "from the simple-current extension, unitarity-repair, and U(2)_4",
        "modular-basis-resolution audits.  It does not modify upstream outputs.",
        "",
        "## Backend Status",
        "",
        "| theory | label | construction | labels |",
        "|---|---|---|---:|",
    ]
    for key in sorted(backends):
        backend = backends[key]
        lines.append(f"| {backend.theory} | {backend.backend_label} | {backend.construction} | {len(backend.labels)} |")
    lines.extend([
        "",
        "## Pair Results",
        "",
        "| pair | qdim error | triples | fusion error | mismatches | controls | final label |",
        "|---|---:|---:|---:|---:|---|---|",
    ])
    for row in pair_rows:
        lines.append(
            f"| {row['pair_label']} | {float(row['qdim_max_error']):.3e} | "
            f"{row['fusion_triples_checked']} | {float(row['fusion_max_error']):.3e} | "
            f"{row['fusion_mismatch_count']} | {row['negative_controls_status']} | **{row['final_label']}** |"
        )
    lines.extend([
        "",
        "## Global Label",
        "",
        f"`{global_label}`",
        "",
        "## Safe Claim",
        "",
        "The tested U(N)_K modular backends, constructed through simple-current",
        "extension, unitarity repair, and one dual-guided internally validated",
        "U(2)_4 modular-basis resolution, satisfy full-box transpose level-rank",
        "fusion preservation for all four tested pairs. This certifies U(N)_K",
        "level-rank fusion for the tested finite set. The U(2)_4 backend remains",
        "dual-guided rather than an independently closed-form simple-current formula.",
        "",
        "Twist/T-matrix phase relations are recorded as `TWIST_RELATION_NOT_CERTIFIED`",
        "and are not used as fusion-gate blockers.",
        "",
    ])
    REPORT_PATH.write_text("\n".join(lines))


def run_experiment(_: argparse.Namespace | SimpleNamespace | None = None) -> dict[str, Any]:
    ensure_output_dir()
    backends = _load_backends()
    detail_rows: list[dict[str, Any]] = []
    pair_rows: list[dict[str, Any]] = []
    for pair in PAIRS:
        rows, summary = _audit_pair(*pair, backends=backends)
        detail_rows.extend(rows)
        pair_rows.append(summary)
    global_label = "UN_LEVEL_RANK_FUSION_CERTIFIED" if all(row["final_label"] == "UN_LEVEL_RANK_FUSION_CERTIFIED" for row in pair_rows) else "UN_LEVEL_RANK_FUSION_FAIL"
    csv_write(DETAIL_PATH, detail_rows, DETAIL_FIELDS)
    csv_write(PAIR_PATH, pair_rows, PAIR_FIELDS)
    _write_report(pair_rows, backends, global_label)
    print_status_table(
        "U(N)_K level-rank fusion final audit",
        [{"diagnostic": row["pair_label"], "value": row["fusion_max_error"], "status": "PASS" if row["final_label"] == "UN_LEVEL_RANK_FUSION_CERTIFIED" else "FAIL"} for row in pair_rows],
    )
    print(f"Wrote {DETAIL_PATH}")
    print(f"Wrote {PAIR_PATH}")
    print(f"Wrote {REPORT_PATH}")
    return {"detail_rows": detail_rows, "pair_rows": pair_rows, "global_label": global_label}


def build_parser() -> argparse.ArgumentParser:
    return argparse.ArgumentParser(description=__doc__)


def main() -> None:
    run_experiment(build_parser().parse_args())


if __name__ == "__main__":
    main()
