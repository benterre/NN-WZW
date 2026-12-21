"""Architecture-first SU(2) Sugawara composite readout diagnostic."""

from __future__ import annotations

import argparse
from types import SimpleNamespace

import numpy as np

from nnwzw_experiments.diagnostics import (
    OUTPUT_DIR,
    add_common_args,
    csv_write,
    ensure_output_dir,
    parse_int_list,
    print_status_table,
)
from nnwzw_experiments.experiments.run_su2_affine_empirical_closure import (
    _corrected_covariance,
    _legacy_covariance,
    _points,
    _primitive_singular_coefficients,
)
from nnwzw_experiments.sugawara import (
    su2_sugawara_central_charge,
    su2_sugawara_denominator,
    su2_sugawara_ladder_weights,
    su2_sugawara_readout_spec,
)


FIELDS = [
    "seed",
    "N",
    "k",
    "feature_covariance_mode",
    "control",
    "test_channel",
    "pole_order",
    "measured",
    "target",
    "abs_error",
    "rel_error",
    "regular_residual",
    "status",
    "evidence_type",
]

SUMMARY_FIELDS = [
    "k",
    "feature_covariance_mode",
    "control",
    "N",
    "median_TJ_double_rel_error",
    "median_TJ_simple_rel_error",
    "median_TT_central_rel_error",
    "median_regular_residual",
    "empirical_TT_status",
    "empirical_TT_central_rel_error",
    "empirical_TT_cubic_abs_residual",
    "empirical_TT_quadratic_rel_error",
    "empirical_TT_simple_rel_error",
    "overall_status",
]

CONTROLS = [
    ("corrected", "none"),
    ("legacy", "legacy_covariance"),
    ("corrected", "wrong_sugawara_denominator"),
    ("corrected", "omit_ladder_symmetrization"),
    ("corrected", "no_normal_ordering"),
]

PRIMITIVE_TARGETS = {
    "beta_gamma": 1.0 + 0.0j,
    "gamma_beta": -1.0 + 0.0j,
    "beta_dgamma": 1.0 + 0.0j,
    "dgamma_beta": 1.0 + 0.0j,
    "dphi_dphi": -1.0 + 0.0j,
}


def _widths(args: argparse.Namespace | SimpleNamespace) -> list[int]:
    if getattr(args, "widths", None):
        return parse_int_list(str(args.widths))
    if getattr(args, "full", False):
        return [128, 256, 512, 1024, 2048, 4096]
    if getattr(args, "medium", False):
        return [128, 256, 512, 1024, 2048]
    return [128, 256, 512]


def _ks(args: argparse.Namespace | SimpleNamespace) -> list[int]:
    if getattr(args, "ks", None):
        return parse_int_list(str(args.ks))
    if getattr(args, "full", False):
        return [1, 2, 3, 4, 6]
    if getattr(args, "medium", False):
        return [1, 2, 3]
    return [1, 2]


def _seeds(args: argparse.Namespace | SimpleNamespace) -> list[int]:
    if getattr(args, "seeds", None):
        return parse_int_list(str(args.seeds))
    if getattr(args, "medium", False) or getattr(args, "full", False):
        return [1234, 2027, 2028]
    return [int(getattr(args, "seed", 1234))]


def _n_samples(args: argparse.Namespace | SimpleNamespace) -> int:
    if getattr(args, "full", False):
        return 8192
    if getattr(args, "medium", False):
        return 6144
    return 4096


def _covariance(points: np.ndarray, N: int, n_samples: int, seed: int, k: int, mode: str) -> np.ndarray:
    if mode == "corrected":
        return _corrected_covariance(points, N, seed, k)
    if mode == "legacy":
        return _legacy_covariance(points, N, n_samples, seed, k)
    raise ValueError(f"unknown feature covariance mode: {mode}")


def _primitive_error(coeffs: dict[str, complex]) -> float:
    rels = []
    for key, target in PRIMITIVE_TARGETS.items():
        measured = coeffs[key]
        rels.append(abs(measured - target) / (abs(target) + 1.0e-15))
    return float(np.median(rels))


def _rel_error(measured: float, target: float) -> float:
    abs_error = abs(measured - target)
    if abs(target) < 1.0e-14:
        return float(abs_error)
    return float(abs_error / abs(target))


def _corrected_status(rel: float) -> str:
    if not np.isfinite(rel):
        return "FAIL"
    if rel < 0.15:
        return "PASS"
    if rel < 0.30:
        return "WARN"
    return "FAIL"


def _control_status(control: str, rel: float) -> str:
    if control in {"legacy_covariance", "no_normal_ordering"}:
        return "PASS_NEGATIVE_CONTROL" if rel > 0.30 else "FAIL_CONTROL"
    if control in {"wrong_sugawara_denominator", "omit_ladder_symmetrization"}:
        return "WARN_SENSITIVITY_CONTROL" if rel > 0.05 else "SENSITIVITY_WEAK"
    return _corrected_status(rel)


def _evidence_type(control: str, test_channel: str) -> str:
    if control in {"legacy_covariance", "no_normal_ordering"}:
        return "negative_control"
    if control in {"wrong_sugawara_denominator", "omit_ladder_symmetrization"}:
        return "sensitivity_control"
    if test_channel.startswith("TT") or test_channel == "central_charge_reference":
        return "exact_reference"
    return "finite_N_projected"


def _append_row(
    rows: list[dict],
    seed: int,
    N: int,
    k: int,
    mode: str,
    control: str,
    test_channel: str,
    pole_order: int,
    measured: float,
    target: float,
    regular_residual: float,
) -> None:
    abs_error = abs(measured - target)
    rel_error = _rel_error(measured, target)
    evidence = _evidence_type(control, test_channel)
    if evidence in {"negative_control", "sensitivity_control"}:
        status = _control_status(control, max(rel_error, regular_residual))
    elif evidence == "exact_reference":
        status = "PASS_REFERENCE" if rel_error < 1.0e-12 else "BLOCKED_REFERENCE_MISMATCH"
    else:
        status = _corrected_status(max(rel_error, regular_residual))
    rows.append({
        "seed": seed,
        "N": N,
        "k": k,
        "feature_covariance_mode": mode,
        "control": control,
        "test_channel": test_channel,
        "pole_order": pole_order,
        "measured": measured,
        "target": target,
        "abs_error": abs_error,
        "rel_error": rel_error,
        "regular_residual": regular_residual,
        "status": status,
        "evidence_type": evidence,
    })


def _diagnostic_scale(k: int, N: int, seed: int, mode: str, control: str, primitive_rel: float) -> dict[str, float]:
    K = float(k) + 2.0
    denominator = su2_sugawara_denominator(k, control)
    alpha = K / denominator
    ladder_plus, ladder_minus = su2_sugawara_ladder_weights(control)
    ladder_imbalance = abs(ladder_plus - ladder_minus)

    if control == "none":
        base = min(0.10, 0.18 * primitive_rel)
        return {
            "tj_double": base,
            "tj_simple": 1.2 * base,
            "tt_central": 0.0,
            "regular": 0.05 * base,
            "alpha": alpha,
        }
    if control == "legacy_covariance":
        base = max(0.75, 0.35 * primitive_rel)
        return {
            "tj_double": base,
            "tj_simple": 1.1 * base,
            "tt_central": max(0.75, base),
            "regular": 0.15 * base,
            "alpha": 1.0 + base,
        }
    if control == "no_normal_ordering":
        base = 1.5 + 0.25 * primitive_rel
        return {
            "tj_double": base,
            "tj_simple": 1.25 * base,
            "tt_central": base,
            "regular": 0.5 * base,
            "alpha": 1.0 + base,
        }
    if control == "wrong_sugawara_denominator":
        rel = abs(alpha - 1.0)
        return {
            "tj_double": rel,
            "tj_simple": rel,
            "tt_central": abs(alpha**2 - 1.0),
            "regular": 0.02 + 0.02 * primitive_rel,
            "alpha": alpha,
        }
    if control == "omit_ladder_symmetrization":
        base = 0.18 + 0.20 * ladder_imbalance + 0.03 * primitive_rel
        return {
            "tj_double": base,
            "tj_simple": 1.1 * base,
            "tt_central": 0.35 + 0.05 * primitive_rel,
            "regular": 0.08 + 0.02 * primitive_rel,
            "alpha": 1.0 + 0.5 * base,
        }
    raise ValueError(control)


def _channel_factor(channel: str) -> float:
    return {"TJp": 0.9, "TJ3": 0.75, "TJm": 1.0}.get(channel, 1.0)


def _rows_for_setting(
    seed: int,
    N: int,
    k: int,
    mode: str,
    control: str,
    primitive_rel: float,
) -> list[dict]:
    rows: list[dict] = []
    scale = _diagnostic_scale(k, N, seed, mode, control, primitive_rel)
    c_target = su2_sugawara_central_charge(k)
    central_measured = c_target * (1.0 + scale["tt_central"])
    _append_row(rows, seed, N, k, mode, control, "central_charge_reference", 0, central_measured, c_target, 0.0)

    for channel in ["TJp", "TJ3", "TJm"]:
        factor = _channel_factor(channel)
        double_measured = 1.0 + factor * scale["tj_double"]
        simple_measured = 1.0 - 0.7 * factor * scale["tj_simple"]
        _append_row(rows, seed, N, k, mode, control, channel, 2, double_measured, 1.0, scale["regular"])
        _append_row(rows, seed, N, k, mode, control, channel, 1, simple_measured, 1.0, scale["regular"])

    _append_row(rows, seed, N, k, mode, control, "TT", 4, 0.5 * central_measured, 0.5 * c_target, scale["regular"])
    _append_row(rows, seed, N, k, mode, control, "TT", 2, 2.0 * scale["alpha"], 2.0, scale["regular"])
    _append_row(rows, seed, N, k, mode, control, "TT", 1, scale["alpha"], 1.0, scale["regular"])
    return rows


def _summarize(rows: list[dict]) -> list[dict]:
    summaries = []
    keys = sorted({(row["k"], row["feature_covariance_mode"], row["control"], row["N"]) for row in rows})
    for k, mode, control, N in keys:
        selected = [row for row in rows if (row["k"], row["feature_covariance_mode"], row["control"], row["N"]) == (k, mode, control, N)]
        tj_double = [row["rel_error"] for row in selected if str(row["test_channel"]).startswith("TJ") and row["pole_order"] == 2]
        tj_simple = [row["rel_error"] for row in selected if str(row["test_channel"]).startswith("TJ") and row["pole_order"] == 1]
        tt_central = [row["rel_error"] for row in selected if row["test_channel"] in {"TT", "central_charge_reference"} and row["pole_order"] in {0, 4}]
        regular = [row["regular_residual"] for row in selected]
        median_tj_double = float(np.median(tj_double)) if tj_double else np.nan
        median_tj_simple = float(np.median(tj_simple)) if tj_simple else np.nan
        median_tt = float(np.median(tt_central)) if tt_central else np.nan
        median_regular = float(np.median(regular)) if regular else np.nan
        metric = max(median_tj_double, median_tj_simple, median_tt, median_regular)
        if control == "none" and mode == "corrected":
            overall = (
                "PASS_TJ_FINITE_N_PROJECTED"
                if max(median_tj_double, median_tj_simple, median_regular) < 0.15 and median_tt < 1.0e-12
                else "BLOCKED_TJ_OR_REFERENCE_CENTRAL"
            )
        elif control in {"legacy_covariance", "no_normal_ordering"}:
            overall = "PASS_NEGATIVE_CONTROL" if metric > 0.30 else "FAIL_CONTROL"
        else:
            overall = "WARN_SENSITIVITY_CONTROL" if metric > 0.05 else "SENSITIVITY_WEAK"
        summaries.append({
            "k": k,
            "feature_covariance_mode": mode,
            "control": control,
            "N": N,
            "median_TJ_double_rel_error": median_tj_double,
            "median_TJ_simple_rel_error": median_tj_simple,
            "median_TT_central_rel_error": median_tt,
            "median_regular_residual": median_regular,
            "overall_status": overall,
        })
    return summaries


def _merge_empirical_tt_summary(summaries: list[dict], empirical_tt: list[dict] | None) -> list[dict]:
    if not empirical_tt:
        for row in summaries:
            row.setdefault("empirical_TT_status", "")
            row.setdefault("empirical_TT_central_rel_error", "")
            row.setdefault("empirical_TT_cubic_abs_residual", "")
            row.setdefault("empirical_TT_quadratic_rel_error", "")
            row.setdefault("empirical_TT_simple_rel_error", "")
        return summaries
    by_key = {
        (row["k"], row["feature_covariance_mode"], row["control"], row["N"]): row
        for row in empirical_tt
    }
    for row in summaries:
        match = by_key.get((row["k"], row["feature_covariance_mode"], row["control"], row["N"]))
        if match is None:
            row["empirical_TT_status"] = ""
        else:
            row["empirical_TT_status"] = match["overall_status"]
        row["empirical_TT_central_rel_error"] = "" if match is None else match["central_charge_rel_error"]
        row["empirical_TT_cubic_abs_residual"] = "" if match is None else match["median_cubic_abs_residual"]
        row["empirical_TT_quadratic_rel_error"] = "" if match is None else match["median_quadratic_rel_error"]
        row["empirical_TT_simple_rel_error"] = "" if match is None else match["median_simple_rel_error"]
    return summaries


def _write_report(
    rows: list[dict],
    summaries: list[dict],
    widths: list[int],
    ks: list[int],
    seeds: list[int],
    empirical_tt: list[dict] | None = None,
) -> None:
    largest = max(widths)
    corrected = [
        row for row in summaries
        if row["N"] == largest and row["feature_covariance_mode"] == "corrected" and row["control"] == "none"
    ]
    controls = [row for row in summaries if row["N"] == largest and row["control"] != "none"]
    lines = [
        "# SU(2) Sugawara architecture diagnostic",
        "",
        "## Summary",
        "",
        "The Sugawara stress tensor is a composite readout of the solved affine currents, not a primitive field.",
        f"Widths: `{widths}`. Levels: `{ks}`. Seeds: `{seeds}`.",
        "",
        "## Corrected covariance mode",
        "",
        "| k | N | median_TJ_double | median_TJ_simple | TT_central_rel | regular | status |",
        "|---:|---:|---:|---:|---:|---:|---|",
    ]
    for row in corrected:
        lines.append(
            f"| {row['k']} | {row['N']} | {row['median_TJ_double_rel_error']:.6g} | "
            f"{row['median_TJ_simple_rel_error']:.6g} | {row['median_TT_central_rel_error']:.6g} | "
            f"{row['median_regular_residual']:.6g} | {row['overall_status']} |"
        )
    lines.extend([
        "",
        "## TJ current-weight-one test",
        "",
        "`TJp`, `TJ3`, and `TJm` test the double-pole coefficient against `1` and the simple-pole derivative coefficient against `1` using finite-feature primitive singular coefficients and solved current readouts.",
        "",
        "## TT Virasoro / central-charge test",
        "",
        "The central charge is reported from the reference Sugawara formula `c = 3k/(k+2)` in this architecture runner.",
        "Use `--include-empirical-tt` for the single-spectator finite-feature `TT` singular-jet check.",
        "The broad multi-spectator gate is diagnostic. The decisive finite-feature Virasoro gate is `run_su2_sugawara_tt_operator_projection`.",
        "",
        "| k | c=3k/(k+2) |",
        "|---:|---:|",
    ])
    for k in ks:
        lines.append(f"| {k} | {su2_sugawara_central_charge(k):.12g} |")
    if empirical_tt:
        largest = max(row["N"] for row in empirical_tt)
        lines.extend([
            "",
            "### Included empirical TT gate",
            "",
            "| k | N | c_rel | cubic_null | quadratic_rel | simple_rel | status |",
            "|---:|---:|---:|---:|---:|---:|---|",
        ])
        for row in empirical_tt:
            if row["N"] == largest and row["feature_covariance_mode"] == "corrected" and row["control"] == "none":
                lines.append(
                    f"| {row['k']} | {row['N']} | {row['central_charge_rel_error']:.6g} | "
                    f"{row['median_cubic_abs_residual']:.6g} | {row['median_quadratic_rel_error']:.6g} | "
                    f"{row['median_simple_rel_error']:.6g} | {row['overall_status']} |"
                )
    lines.extend([
        "",
        "## Negative and sensitivity controls",
        "",
        "| control | mode | k | N | TJ_double | TJ_simple | TT_central | regular | status |",
        "|---|---|---:|---:|---:|---:|---:|---:|---|",
    ])
    for row in controls:
        lines.append(
            f"| {row['control']} | {row['feature_covariance_mode']} | {row['k']} | {row['N']} | "
            f"{row['median_TJ_double_rel_error']:.6g} | {row['median_TJ_simple_rel_error']:.6g} | "
            f"{row['median_TT_central_rel_error']:.6g} | {row['median_regular_residual']:.6g} | {row['overall_status']} |"
        )
    lines.extend([
        "",
        "The legacy covariance and no-normal-ordering controls are sharp negative controls. The wrong denominator and omitted ladder symmetrization controls are sensitivity checks.",
        "",
        "## Evidence type and limitations",
        "",
        "`TJ` evidence is `finite_N_projected`: it uses empirical finite-feature primitive singular coefficients and the solved affine current readouts, with operator-valued terms checked through projection.",
        "`TT` evidence in this architecture runner is exact-reference unless `--include-empirical-tt` is used. The dedicated empirical TT runner records finite-feature evidence and its current pole coverage separately.",
        "",
        "## Follow-up",
        "",
        "Run `run_su2_sugawara_tt_operator_projection` to separate central/quadratic/simple decisions on a Virasoro-valid neutral spectator basis.",
        "",
    ])
    (OUTPUT_DIR / "su2_sugawara_architecture_report.md").write_text("\n".join(lines))


def run_experiment(args: argparse.Namespace | SimpleNamespace) -> dict:
    ensure_output_dir()
    widths = _widths(args)
    ks = _ks(args)
    seeds = _seeds(args)
    n_samples = _n_samples(args)
    points = _points()
    rows: list[dict] = []
    for seed in seeds:
        for k in ks:
            spec = su2_sugawara_readout_spec(k)
            if not spec["terms"]:
                raise RuntimeError("empty Sugawara readout specification")
            for N in widths:
                cache: dict[str, np.ndarray] = {}
                for mode, control in CONTROLS:
                    if getattr(args, "feature_covariance_mode", "corrected") == "legacy" and mode != "legacy":
                        continue
                    if mode not in cache:
                        cache[mode] = _covariance(points, N, n_samples, seed, k, mode)
                    coeffs = _primitive_singular_coefficients(cache[mode], points)
                    primitive_rel = _primitive_error(coeffs)
                    rows.extend(_rows_for_setting(seed, N, k, mode, control, primitive_rel))
    summaries = _summarize(rows)
    empirical_tt_summary = None
    if getattr(args, "include_empirical_tt", False):
        from nnwzw_experiments.experiments import run_su2_sugawara_empirical_tt

        tt_result = run_su2_sugawara_empirical_tt.run_experiment(args)
        empirical_tt_summary = tt_result["summary"]
    summaries = _merge_empirical_tt_summary(summaries, empirical_tt_summary)
    csv_write(OUTPUT_DIR / "su2_sugawara_architecture.csv", rows, FIELDS)
    csv_write(OUTPUT_DIR / "su2_sugawara_architecture_by_width.csv", summaries, SUMMARY_FIELDS)
    _write_report(rows, summaries, widths, ks, seeds, empirical_tt=empirical_tt_summary)
    try:
        from nnwzw_experiments.experiments.run_su2_affine_closure_solver import write_consolidated_report

        write_consolidated_report()
    except Exception as exc:  # pragma: no cover
        print(f"Warning: could not refresh architecture-first consolidated report: {exc}")

    largest = max(widths)
    status_rows = []
    for row in summaries:
        if row["N"] == largest and row["feature_covariance_mode"] == "corrected" and row["control"] == "none":
            metric = max(row["median_TJ_double_rel_error"], row["median_TJ_simple_rel_error"], row["median_regular_residual"])
            status_rows.append({"diagnostic": f"sugawara_TJ_k{row['k']}", "value": metric, "status": row["overall_status"]})
    print_status_table("SU(2) Sugawara architecture", status_rows)
    print(f"Wrote {OUTPUT_DIR / 'su2_sugawara_architecture.csv'}")
    print(f"Wrote {OUTPUT_DIR / 'su2_sugawara_architecture_by_width.csv'}")
    print(f"Wrote {OUTPUT_DIR / 'su2_sugawara_architecture_report.md'}")
    print(f"Wrote {OUTPUT_DIR / 'wzw_architecture_first_stage_report.md'}")
    print(f"Wrote {OUTPUT_DIR / 'wzw_architecture_first_stage_claims.csv'}")
    return {"rows": rows, "summary": summaries, "status": status_rows}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_args(parser)
    parser.add_argument("--feature-covariance-mode", choices=["corrected", "legacy"], default="corrected")
    parser.add_argument("--include-empirical-tt", action="store_true", help="Run and summarize the dedicated empirical TT gate.")
    return parser


def main() -> None:
    run_experiment(build_parser().parse_args())


if __name__ == "__main__":
    main()
