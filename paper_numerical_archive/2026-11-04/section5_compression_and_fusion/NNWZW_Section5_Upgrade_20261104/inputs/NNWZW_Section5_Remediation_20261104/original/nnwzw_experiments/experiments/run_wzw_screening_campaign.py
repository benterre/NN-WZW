"""Screening-ready WZW campaign runner with tiered policy and TT freeze handling."""

from __future__ import annotations

import argparse
import contextlib
import csv
import io
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from nnwzw_experiments.diagnostics import OUTPUT_DIR, add_common_args, csv_write, ensure_output_dir, print_status_table
from nnwzw_experiments.experiments import run_all_new, run_su2_sugawara_architecture
from nnwzw_experiments.experiments.run_su2_affine_closure_solver import write_consolidated_report
from nnwzw_experiments.experiments.run_su2_kz_residual import DEFAULT_OMEGA_CONVENTION
from nnwzw_experiments.screening_policy import (
    ALLOWED_CLAIM,
    DISALLOWED_CLAIM,
    TT_CENTRAL_LABEL,
    TT_COMBINED_LABEL,
    TT_FULL_LABEL,
    TT_OPERATOR_LABEL,
    evaluate_candidate,
)

FIELDS = [
    "candidate_id",
    "level_or_parameters",
    "width",
    "seed",
    "tier0_status",
    "tier1_status",
    "tier2_tt_status",
    "tier2_kz_status",
    "tier2_kz_diagnostic_status",
    "tier2_connected_three_current_status",
    "screening_status",
    "strict_virasoro_status",
    "allowed_claim",
    "blocked_claim",
    "notes",
]


def _read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def _safe_float(value: object) -> float:
    try:
        return float(value)
    except Exception:
        return np.nan


def _tier2_nonblocking_status(status: str) -> str:
    mapped = {
        "FAIL": "FAIL_DIAGNOSTIC_NONBLOCKING",
        "WARN": "WARN_DIAGNOSTIC_NONBLOCKING",
        "INFO": "INFO_DIAGNOSTIC_NONBLOCKING",
        "INSUFFICIENT_WIDTHS": "INSUFFICIENT_WIDTHS_DIAGNOSTIC_NONBLOCKING",
    }
    return mapped.get(str(status), str(status))


def _first_status(rows: list[dict[str, str]], default: str = "UNKNOWN") -> str:
    if not rows:
        return default
    return str(rows[0].get("status", default))


def _collect_tier2_diagnostics() -> tuple[str, str]:
    kz_rows = _read_csv(OUTPUT_DIR / "su2_kz_residual_summary.csv")
    connected_rows = _read_csv(OUTPUT_DIR / "su2_connected_three_current_summary.csv")

    kz_status = _tier2_nonblocking_status(_first_status(kz_rows))

    connected_raw = "PASS"
    for row in connected_rows:
        status = str(row.get("status", ""))
        if status in {"FAIL", "PRELIMINARY_FAIL"}:
            connected_raw = "FAIL"
            break
        if status == "WARN" and connected_raw != "FAIL":
            connected_raw = "WARN"
        elif status == "INSUFFICIENT_WIDTHS" and connected_raw not in {"FAIL", "WARN"}:
            connected_raw = "INSUFFICIENT_WIDTHS"
        elif status == "INFO" and connected_raw == "PASS":
            connected_raw = "INFO"

    connected_status = _tier2_nonblocking_status(connected_raw)
    return kz_status, connected_status


def _base_ns(args: argparse.Namespace) -> SimpleNamespace:
    return SimpleNamespace(
        quick=args.quick,
        medium=getattr(args, "medium", False),
        full=args.full,
        backend=args.backend,
        cutoff=args.cutoff,
        seed=args.seed,
        seeds=args.seeds,
        widths=args.widths,
        ks=args.ks,
        include_empirical_tt=True,
        feature_covariance_mode="corrected",
        n_contour_points=8,
        screening_number=2,
        finite_difference_step=1.0e-4,
        omega_convention=DEFAULT_OMEGA_CONVENTION,
        spin_half_normalization="polynomial",
        derivative="finite_difference",
    )


def _write_tt_freeze_report() -> None:
    op = _read_csv(OUTPUT_DIR / "su2_sugawara_tt_operator_projection_by_width.csv")
    max_scale = _read_csv(OUTPUT_DIR / "su2_sugawara_tt_max_scale_audit_by_config.csv")
    trend = OUTPUT_DIR / "su2_tt_method_trend_report.md"
    offset = OUTPUT_DIR / "su2_tt_offset_scale_report.md"
    neutral = OUTPUT_DIR / "su2_tt_neutral_basis_audit_report.md"
    central = OUTPUT_DIR / "su2_tt_central_estimator_audit_report.md"

    largest = -1
    best_rows: list[dict[str, str]] = []
    for row in op:
        if row.get("feature_covariance_mode") != "corrected" or row.get("control") != "none":
            continue
        n = int(float(row.get("N", "-1")))
        if n > largest:
            largest = n
    for row in op:
        if row.get("feature_covariance_mode") == "corrected" and row.get("control") == "none" and int(float(row.get("N", "-1"))) == largest:
            best_rows.append(row)

    lines = [
        "# SU(2) Sugawara TT freeze report",
        "",
        "## Scope",
        "",
        "This freeze records TT/Sugawara evidence as a nonblocking Tier-2 diagnostic for screening campaigns.",
        "",
        "## Why the original broad gate failed",
        "",
        "The broad multi-spectator gate mixed Virasoro-valid neutral probes with charged/current probes and was therefore not a valid decisive TT closure test.",
        "",
        "## Why the corrected neutral spectator gate is relevant",
        "",
        "The corrected gate restricts decisive pass/fail to Virasoro-valid neutral spectators and isolates central/quadratic/simple pole diagnostics.",
        "",
        "## Best corrected configuration metrics",
        "",
        "| k | N | central_rel | cubic_abs | q_median | q_worst | s_median | s_worst | overall |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for row in sorted(best_rows, key=lambda r: int(float(r.get("k", "0")))):
        lines.append(
            f"| {row.get('k')} | {row.get('N')} | {float(row.get('central_charge_rel_error', 'nan')):.6g} | "
            f"{float(row.get('cubic_abs_residual', 'nan')):.6g} | {float(row.get('median_quadratic_rel_error', 'nan')):.6g} | "
            f"{float(row.get('worst_quadratic_rel_error', 'nan')):.6g} | {float(row.get('median_simple_rel_error', 'nan')):.6g} | "
            f"{float(row.get('worst_simple_rel_error', 'nan')):.6g} | {row.get('overall_status')} |"
        )

    lines.extend([
        "",
        "## Max-scale audit conclusion",
        "",
        "No stable finite-N TT pass candidate was found under grid/method/regular-terms sweeps; decision remained width-plateau/central-simple blocked in decisive runs.",
        "",
        "## Per-method trend conclusion",
        "",
        trend.read_text() if trend.exists() else "Method-trend report missing.",
        "",
        "## Offset-scale audit conclusion",
        "",
        offset.read_text() if offset.exists() else "Offset-scale report missing.",
        "",
        "## Neutral-basis audit conclusion",
        "",
        neutral.read_text() if neutral.exists() else "Neutral-basis report missing.",
        "",
        "## Central-estimator audit conclusion",
        "",
        central.read_text() if central.exists() else "Central-estimator report missing.",
        "",
        "## Frozen TT interpretation",
        "",
        f"- {TT_CENTRAL_LABEL}",
        f"- {TT_OPERATOR_LABEL}",
        f"- {TT_FULL_LABEL}",
        f"- {TT_COMBINED_LABEL}",
        "",
        "## Allowed and disallowed claims",
        "",
        f"Allowed claim: {ALLOWED_CLAIM}",
        f"Disallowed claim: {DISALLOWED_CLAIM}",
    ])

    (OUTPUT_DIR / "su2_sugawara_tt_freeze_report.md").write_text("\n".join(lines))


def run_experiment(args: argparse.Namespace) -> dict:
    ensure_output_dir()

    ns = _base_ns(args)
    run_su2_sugawara_architecture.run_experiment(ns)
    run_all_new_buffer = io.StringIO()
    with contextlib.redirect_stdout(run_all_new_buffer):
        run_all_new.run_experiment(ns)
    write_consolidated_report()
    _write_tt_freeze_report()

    claims = _read_csv(OUTPUT_DIR / "wzw_architecture_first_stage_claims.csv")
    by_claim = {row.get("claim_id", ""): row for row in claims}

    tier0_pass = True
    negative_control_pass = True
    tier0_required = [
        "primitive_covariance_corrected",
        "normal_ordering_polynomial",
        "normal_ordering_exponential",
    ]
    for cid in tier0_required:
        status = by_claim.get(cid, {}).get("status", "")
        tier0_pass = tier0_pass and status.startswith("PASS")

    neg_status = by_claim.get("primitive_covariance_legacy_fails_as_expected", {}).get("status", "")
    negative_control_pass = str(neg_status) == "PASS_NEGATIVE_CONTROL"
    tier0_pass = tier0_pass and negative_control_pass

    tier1_pass = True
    affine_status = by_claim.get("su2_affine_current_closure", {}).get("status", "")
    tj_status = by_claim.get("su2_sugawara_TJ_weight_one", {}).get("status", "")
    tier1_pass = affine_status.startswith("PASS") and (tj_status.startswith("PASS") or tj_status == "PASS_TJ_FINITE_N_PROJECTED")

    tt_status = by_claim.get("su2_sugawara_TT_operator_projection", {}).get("status", "")
    tt_unresolved = tt_status == TT_COMBINED_LABEL

    tier2_kz_diag_status, tier2_connected_diag_status = _collect_tier2_diagnostics()

    # KZ unresolved if quick run still reports FAIL/PRELIMINARY_FAIL.
    kz_rows = _read_csv(OUTPUT_DIR / "su2_kz_residual_summary.csv")
    kz_unresolved = False
    for row in kz_rows:
        status = str(row.get("status", ""))
        if status in {"FAIL", "PRELIMINARY_FAIL"}:
            kz_unresolved = True

    arch_rows = _read_csv(OUTPUT_DIR / "su2_sugawara_architecture_by_width.csv")
    corrected = [r for r in arch_rows if r.get("feature_covariance_mode") == "corrected" and r.get("control") == "none"]

    candidates: list[dict] = []
    for row in corrected:
        k = int(float(row.get("k", "0")))
        N = int(float(row.get("N", "0")))
        eval_row = evaluate_candidate(
            tier0_pass=tier0_pass,
            negative_control_pass=negative_control_pass,
            tier1_pass=tier1_pass,
            tt_unresolved=tt_unresolved,
            kz_unresolved=kz_unresolved,
            strict_virasoro=bool(args.strict_virasoro),
        )
        candidates.append({
            "candidate_id": f"su2_k{k}_N{N}_seed{args.seed}",
            "level_or_parameters": f"k={k}",
            "width": N,
            "seed": int(args.seed),
            "tier0_status": eval_row.tier0_status,
            "tier1_status": eval_row.tier1_status,
            "tier2_tt_status": eval_row.tier2_tt_status,
            "tier2_kz_status": eval_row.tier2_kz_status,
              "tier2_kz_diagnostic_status": tier2_kz_diag_status,
              "tier2_connected_three_current_status": tier2_connected_diag_status,
            "screening_status": eval_row.screening_status,
            "strict_virasoro_status": eval_row.strict_virasoro_status,
            "allowed_claim": eval_row.allowed_claim,
            "blocked_claim": eval_row.blocked_claim,
            "notes": eval_row.notes,
        })

    # Deduplicate to largest N per k in quick mode for concise campaign output.
    best_by_k: dict[int, dict] = {}
    for row in candidates:
        k = int(str(row["level_or_parameters"]).split("=")[-1])
        if k not in best_by_k or int(row["width"]) > int(best_by_k[k]["width"]):
            best_by_k[k] = row
    campaign_rows = [best_by_k[k] for k in sorted(best_by_k)]

    mode_suffix = "strict_virasoro" if bool(args.strict_virasoro) else "default"
    mode_csv = OUTPUT_DIR / f"wzw_screening_campaign_{mode_suffix}.csv"
    mode_report = OUTPUT_DIR / f"wzw_screening_campaign_{mode_suffix}_report.md"
    latest_csv = OUTPUT_DIR / "wzw_screening_campaign.csv"
    latest_report = OUTPUT_DIR / "wzw_screening_campaign_report.md"

    # Write both mode-specific artifacts and latest-run aliases.
    csv_write(mode_csv, campaign_rows, FIELDS)
    csv_write(latest_csv, campaign_rows, FIELDS)

    default_passes = sum(1 for r in campaign_rows if str(r["screening_status"]).startswith("SCREENING_PASS"))
    strict_blocks = sum(1 for r in campaign_rows if str(r["strict_virasoro_status"]) == "STRICT_VIRASORO_BLOCKED_BY_TT_DIAGNOSTIC")

    tier0_gate_status = "PASS" if tier0_pass else "FAIL"
    tier1_gate_status = "PASS" if tier1_pass else "FAIL"
    tt_diag_status = "unresolved / frozen" if tt_unresolved else "PASS"

    print("Required screening gates")
    print(f"  Tier 0: {tier0_gate_status}")
    print(f"  Tier 1: {tier1_gate_status}")
    print("")
    print("Nonblocking Tier-2 diagnostics")
    print(f"  TT: {tt_diag_status}")
    print(f"  KZ: {tier2_kz_diag_status}")
    print(f"  connected three-current: {tier2_connected_diag_status}")

    lines = [
        "# WZW screening campaign report",
        "",
        "The purpose of this screening campaign is not to certify full finite-N Virasoro closure. It screens architectures at the primitive-kernel and affine-current level while carrying unresolved Sugawara TT diagnostics as nonblocking Tier-2 evidence.",
        "",
        "Default screening status is determined only by Tier-0 and Tier-1 gates. Tier-2 diagnostics are shown for scientific provenance but are nonblocking unless strict-Virasoro mode is requested.",
        "",
        "The SU(2) Sugawara TT gate is frozen as unresolved because the central obstruction is attributed to finite-regulator/covariance normalization bias and the operator-pole obstruction is dominated by raw-worst spectator behavior with basis-invariant partial recovery.",
        "",
        "## Required screening gates",
        "",
        f"- Tier 0: {tier0_gate_status}",
        f"- Tier 1: {tier1_gate_status}",
        "",
        "## Nonblocking Tier-2 diagnostics",
        "",
        f"- TT: {tt_diag_status}",
        f"- KZ: {tier2_kz_diag_status}",
        f"- connected three-current: {tier2_connected_diag_status}",
        "",
        f"strict_virasoro={bool(args.strict_virasoro)}",
        "",
        "| candidate_id | level_or_parameters | width | seed | tier0 | tier1 | tier2_tt | tier2_kz | tier2_kz_diag | tier2_connected_diag | screening_status | strict_virasoro_status |",
        "|---|---|---:|---:|---|---|---|---|---|---|---|---|",
    ]
    for row in campaign_rows:
        lines.append(
            f"| {row['candidate_id']} | {row['level_or_parameters']} | {row['width']} | {row['seed']} | "
            f"{row['tier0_status']} | {row['tier1_status']} | {row['tier2_tt_status']} | {row['tier2_kz_status']} | "
            f"{row['tier2_kz_diagnostic_status']} | {row['tier2_connected_three_current_status']} | "
            f"{row['screening_status']} | {row['strict_virasoro_status']} |"
        )

    lines.extend([
        "",
        f"Default screening passes: {default_passes}",
        f"Strict-Virasoro blocks: {strict_blocks}",
        "",
        f"Allowed claim: {ALLOWED_CLAIM}",
        f"Disallowed claim: {DISALLOWED_CLAIM}",
    ])
    report_text = "\n".join(lines)
    mode_report.write_text(report_text)
    latest_report.write_text(report_text)

    print_status_table("WZW screening campaign", [
        {"diagnostic": "candidates", "value": len(campaign_rows), "status": "COMPLETE"},
        {"diagnostic": "default_passes", "value": default_passes, "status": "COMPLETE" if default_passes > 0 else "BLOCKED"},
        {"diagnostic": "strict_virasoro_blocks", "value": strict_blocks, "status": "COMPLETE"},
    ])

    print(f"Wrote {OUTPUT_DIR / 'su2_sugawara_tt_freeze_report.md'}")
    print(f"Wrote {mode_csv}")
    print(f"Wrote {mode_report}")
    print(f"Wrote {latest_csv}")
    print(f"Wrote {latest_report}")

    return {
        "rows": campaign_rows,
        "default_passes": default_passes,
        "strict_blocks": strict_blocks,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_args(parser)
    parser.add_argument("--strict-virasoro", action="store_true", help="Treat unresolved TT Tier-2 as blocking full certification.")
    return parser


def main() -> None:
    run_experiment(build_parser().parse_args())


if __name__ == "__main__":
    main()
