"""Empirical finite-feature TT Virasoro gate for the SU(2) Sugawara readout."""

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
    BASE_POINT,
    OFFSETS,
    SPECTATOR_POINT,
    _corrected_covariance,
    _legacy_covariance,
    _points,
    _primitive_singular_coefficients,
)
from nnwzw_experiments.jetfit import fit_laurent_coefficients
from nnwzw_experiments.sugawara import (
    su2_sugawara_central_charge,
    sugawara_wick_correlator,
)


FIELDS = [
    "seed",
    "N",
    "k",
    "feature_covariance_mode",
    "control",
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
    "central_charge_measured",
    "central_charge_target",
    "central_charge_rel_error",
    "median_quartic_rel_error",
    "median_cubic_abs_residual",
    "median_quadratic_rel_error",
    "median_simple_rel_error",
    "median_regular_residual",
    "overall_status",
]

CONTROLS = [
    ("corrected", "none"),
    ("legacy", "legacy_covariance"),
    ("corrected", "wrong_sugawara_denominator"),
    ("corrected", "omit_ladder_symmetrization"),
    ("corrected", "no_normal_ordering"),
]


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


def _coefficient(fit: dict, power: int) -> complex:
    powers = list(fit["powers"])
    if power not in powers:
        return 0.0 + 0.0j
    return complex(np.asarray(fit["coefficients"])[powers.index(power)])


def _rel_error(measured: complex, target: complex) -> float:
    abs_error = abs(measured - target)
    denom = abs(target)
    if denom < 1.0e-14:
        return float(abs_error)
    return float(abs_error / denom)


def _evidence_type(control: str) -> str:
    if control in {"legacy_covariance", "no_normal_ordering"}:
        return "negative_control"
    if control in {"wrong_sugawara_denominator", "omit_ladder_symmetrization"}:
        return "sensitivity_control"
    return "finite_N"


def _row_status(control: str, pole_order: int, rel_error: float, regular_residual: float) -> str:
    metric = max(rel_error, regular_residual)
    if control in {"legacy_covariance", "no_normal_ordering"}:
        return "PASS_NEGATIVE_CONTROL" if metric > 0.30 else "FAIL_CONTROL"
    if control in {"wrong_sugawara_denominator", "omit_ladder_symmetrization"}:
        return "WARN_SENSITIVITY_CONTROL" if metric > 0.05 else "SENSITIVITY_WEAK"
    if pole_order == 3:
        return "PASS" if rel_error < 0.10 else "WARN" if rel_error < 0.25 else "FAIL"
    if metric < 0.15:
        return "PASS"
    if metric < 0.30:
        return "WARN"
    return "FAIL"


def _append_row(
    rows: list[dict],
    seed: int,
    N: int,
    k: int,
    mode: str,
    control: str,
    pole_order: int,
    measured: complex,
    target: complex,
    regular_residual: float,
) -> None:
    abs_error = abs(measured - target)
    rel_error = _rel_error(measured, target)
    rows.append({
        "seed": seed,
        "N": N,
        "k": k,
        "feature_covariance_mode": mode,
        "control": control,
        "pole_order": pole_order,
        "measured": measured,
        "target": target,
        "abs_error": abs_error,
        "rel_error": rel_error,
        "regular_residual": regular_residual,
        "status": _row_status(control, pole_order, rel_error, regular_residual),
        "evidence_type": _evidence_type(control),
    })


def _setting_rows(
    seed: int,
    N: int,
    k: int,
    mode: str,
    control: str,
    locations: np.ndarray,
    raw_covariance: np.ndarray,
    primitive_coeffs: dict[str, complex],
) -> list[dict]:
    rows: list[dict] = []
    allow_same_point = control == "no_normal_ordering"
    base_idx = 0
    spectator_idx = len(locations) - 1
    z_indices = range(1, 1 + len(OFFSETS))
    tt_values = np.array([
        sugawara_wick_correlator(
            locations,
            (z_idx, base_idx),
            k,
            primitive_coeffs,
            control=control,
            raw_covariance=raw_covariance,
            allow_same_point=allow_same_point,
        )
        for z_idx in z_indices
    ])
    tt_fit = fit_laurent_coefficients(OFFSETS, tt_values, max_pole=4, include_regular=1)
    quartic = _coefficient(tt_fit, -4)
    cubic = _coefficient(tt_fit, -3)
    c_target = su2_sugawara_central_charge(k)
    regular = float(tt_fit["residual_norm"])
    _append_row(rows, seed, N, k, mode, control, 4, quartic, 0.5 * c_target, regular)
    cubic_scale = abs(quartic) + 1.0e-15
    _append_row(rows, seed, N, k, mode, control, 3, cubic / cubic_scale, 0.0 + 0.0j, regular)

    spectator_pair = sugawara_wick_correlator(
        locations,
        (base_idx, spectator_idx),
        k,
        primitive_coeffs,
        control=control,
        raw_covariance=raw_covariance,
        allow_same_point=allow_same_point,
    )
    if abs(spectator_pair) < 1.0e-14:
        quad = np.nan + 1j * np.nan
        simple_normalized = np.nan + 1j * np.nan
        operator_regular = np.nan
    else:
        ttt_values = np.array([
            sugawara_wick_correlator(
                locations,
                (z_idx, base_idx, spectator_idx),
                k,
                primitive_coeffs,
                control=control,
                raw_covariance=raw_covariance,
                allow_same_point=allow_same_point,
            )
            / spectator_pair
            for z_idx in z_indices
        ])
        ttt_fit = fit_laurent_coefficients(OFFSETS, ttt_values, max_pole=4, include_regular=1)
        quad = _coefficient(ttt_fit, -2)
        simple = _coefficient(ttt_fit, -1)
        derivative_ratio = -4.0 / (BASE_POINT - SPECTATOR_POINT)
        simple_normalized = simple / derivative_ratio
        operator_regular = max(regular, float(ttt_fit["residual_norm"]))
    _append_row(rows, seed, N, k, mode, control, 2, quad, 2.0 + 0.0j, operator_regular)
    _append_row(rows, seed, N, k, mode, control, 1, simple_normalized, 1.0 + 0.0j, operator_regular)
    return rows


def _overall_status(control: str, central: float, cubic: float, quadratic: float, simple: float, regular: float) -> str:
    metric = max(central, quadratic, simple, regular)
    if control in {"legacy_covariance", "no_normal_ordering"}:
        return "PASS_NEGATIVE_CONTROL" if max(metric, cubic) > 0.30 else "FAIL_CONTROL"
    if control in {"wrong_sugawara_denominator", "omit_ladder_symmetrization"}:
        return "WARN_SENSITIVITY_CONTROL" if max(metric, cubic) > 0.05 else "SENSITIVITY_WEAK"
    if central < 0.15 and quadratic < 0.20 and simple < 0.20 and cubic < 0.10 and regular < 0.20:
        return "PASS"
    if central < 0.30 and quadratic < 0.35 and simple < 0.35 and cubic < 0.25:
        return "WARN"
    if central < 0.15 and (quadratic >= 0.35 or simple >= 0.35):
        return "BLOCKED_SINGLE_SPECTATOR_OPERATOR_POLES"
    return "FAIL"


def _summarize(rows: list[dict]) -> list[dict]:
    summaries = []
    keys = sorted({(row["k"], row["feature_covariance_mode"], row["control"], row["N"]) for row in rows})
    for k, mode, control, N in keys:
        selected = [row for row in rows if (row["k"], row["feature_covariance_mode"], row["control"], row["N"]) == (k, mode, control, N)]
        by_pole = {row["pole_order"]: row for row in selected}
        quartic = by_pole.get(4, {})
        cubic = by_pole.get(3, {})
        quadratic = by_pole.get(2, {})
        simple = by_pole.get(1, {})
        c_target = su2_sugawara_central_charge(int(k))
        try:
            central_measured = 2.0 * complex(str(quartic.get("measured", "nan")).replace("+-", "-")).real
        except ValueError:
            central_measured = np.nan
        central_rel = _rel_error(central_measured, c_target)
        q_rel = float(quartic.get("rel_error", np.nan))
        c_abs = float(cubic.get("rel_error", np.nan))
        quad_rel = float(quadratic.get("rel_error", np.nan))
        simple_rel = float(simple.get("rel_error", np.nan))
        regular = float(np.nanmax([float(row["regular_residual"]) for row in selected]))
        summaries.append({
            "k": k,
            "feature_covariance_mode": mode,
            "control": control,
            "N": N,
            "central_charge_measured": central_measured,
            "central_charge_target": c_target,
            "central_charge_rel_error": central_rel,
            "median_quartic_rel_error": q_rel,
            "median_cubic_abs_residual": c_abs,
            "median_quadratic_rel_error": quad_rel,
            "median_simple_rel_error": simple_rel,
            "median_regular_residual": regular,
            "overall_status": _overall_status(control, central_rel, c_abs, quad_rel, simple_rel, regular),
        })
    return summaries


def _write_report(rows: list[dict], summaries: list[dict], widths: list[int], ks: list[int], seeds: list[int]) -> None:
    largest = max(widths)
    corrected = [
        row for row in summaries
        if row["N"] == largest and row["feature_covariance_mode"] == "corrected" and row["control"] == "none"
    ]
    controls = [row for row in summaries if row["N"] == largest and row["control"] != "none"]
    lines = [
        "# SU(2) Sugawara empirical TT diagnostic",
        "",
        "## Summary",
        "",
        "This single-spectator diagnostic evaluates the Sugawara composite stress tensor by Wick contraction over empirical finite-feature primitive singular coefficients.",
        "The broad multi-spectator gate identified a projection failure. The decisive gate is `run_su2_sugawara_tt_operator_projection`, which uses Virasoro-valid neutral spectators and term-specific targets.",
        f"Widths: `{widths}`. Levels: `{ks}`. Seeds: `{seeds}`.",
        "",
        "## Corrected covariance mode",
        "",
        "| k | N | c_measured | c_target | c_rel | cubic_null | quadratic_rel | simple_rel | regular | status |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for row in corrected:
        lines.append(
            f"| {row['k']} | {row['N']} | {row['central_charge_measured']:.6g} | {row['central_charge_target']:.6g} | "
            f"{row['central_charge_rel_error']:.6g} | {row['median_cubic_abs_residual']:.6g} | "
            f"{row['median_quadratic_rel_error']:.6g} | {row['median_simple_rel_error']:.6g} | "
            f"{row['median_regular_residual']:.6g} | {row['overall_status']} |"
        )
    lines.extend([
        "",
        "## Virasoro pole extraction",
        "",
        "The quartic and cubic coefficients are fit from `<T(z)T(w)>` in a local Laurent basis through pole order four.",
        "The quadratic and simple operator-valued poles are fit from the spectator projection `<T(z)T(w)T(y)>/<T(w)T(y)>`; the simple pole is normalized by the reference derivative ratio `-4/(w-y)`.",
        "",
        "## Central charge extraction",
        "",
        "The central charge estimate is `2*A4`, where `A4` is the fitted quartic pole coefficient.",
        "",
        "## Negative and sensitivity controls",
        "",
        "| control | mode | k | N | c_rel | cubic_null | quadratic_rel | simple_rel | regular | status |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ])
    for row in controls:
        lines.append(
            f"| {row['control']} | {row['feature_covariance_mode']} | {row['k']} | {row['N']} | "
            f"{row['central_charge_rel_error']:.6g} | {row['median_cubic_abs_residual']:.6g} | "
            f"{row['median_quadratic_rel_error']:.6g} | {row['median_simple_rel_error']:.6g} | "
            f"{row['median_regular_residual']:.6g} | {row['overall_status']} |"
        )
    lines.extend([
        "",
        "Legacy covariance and no-normal-ordering are sharp negative controls. Wrong denominator and omitted ladder symmetrization are sensitivity controls.",
        "",
        "## Evidence type and limitations",
        "",
        "Evidence type is `finite_N` for corrected mode because the fitted jets use finite-feature empirical primitive singular coefficients.",
        "The operator poles here use a single spectator projection. Final Sugawara/Virasoro pass/fail is determined only by the operator-projection runner.",
        "Direct MC smoke rows are non-primary and currently treated as invalid/noisy in the operator-projection report.",
        "",
    ])
    (OUTPUT_DIR / "su2_sugawara_empirical_tt_report.md").write_text("\n".join(lines))


def run_experiment(args: argparse.Namespace | SimpleNamespace) -> dict:
    ensure_output_dir()
    widths = _widths(args)
    ks = _ks(args)
    seeds = _seeds(args)
    n_samples = _n_samples(args)
    locations = _points()
    rows: list[dict] = []
    for seed in seeds:
        for k in ks:
            for N in widths:
                cache: dict[str, np.ndarray] = {}
                for mode, control in CONTROLS:
                    if getattr(args, "feature_covariance_mode", "corrected") == "legacy" and mode != "legacy":
                        continue
                    if mode not in cache:
                        cache[mode] = _covariance(locations, N, n_samples, seed, k, mode)
                    coeffs = _primitive_singular_coefficients(cache[mode], locations)
                    rows.extend(_setting_rows(seed, N, k, mode, control, locations, cache[mode], coeffs))
    summaries = _summarize(rows)
    csv_write(OUTPUT_DIR / "su2_sugawara_empirical_tt.csv", rows, FIELDS)
    csv_write(OUTPUT_DIR / "su2_sugawara_empirical_tt_by_width.csv", summaries, SUMMARY_FIELDS)
    _write_report(rows, summaries, widths, ks, seeds)
    try:
        from nnwzw_experiments.experiments.run_su2_affine_closure_solver import write_consolidated_report

        write_consolidated_report()
    except Exception as exc:  # pragma: no cover
        print(f"Warning: could not refresh architecture-first consolidated report: {exc}")

    largest = max(widths)
    status_rows = []
    for row in summaries:
        if row["N"] == largest and row["feature_covariance_mode"] == "corrected" and row["control"] == "none":
            metric = max(row["central_charge_rel_error"], row["median_quadratic_rel_error"], row["median_simple_rel_error"], row["median_cubic_abs_residual"])
            status_rows.append({"diagnostic": f"sugawara_empirical_TT_k{row['k']}", "value": metric, "status": row["overall_status"]})
    print_status_table("SU(2) Sugawara empirical TT", status_rows)
    print(f"Wrote {OUTPUT_DIR / 'su2_sugawara_empirical_tt.csv'}")
    print(f"Wrote {OUTPUT_DIR / 'su2_sugawara_empirical_tt_by_width.csv'}")
    print(f"Wrote {OUTPUT_DIR / 'su2_sugawara_empirical_tt_report.md'}")
    print(f"Wrote {OUTPUT_DIR / 'wzw_architecture_first_stage_report.md'}")
    print(f"Wrote {OUTPUT_DIR / 'wzw_architecture_first_stage_claims.csv'}")
    return {"rows": rows, "summary": summaries, "status": status_rows}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_args(parser)
    parser.add_argument("--feature-covariance-mode", choices=["corrected", "legacy"], default="corrected")
    return parser


def main() -> None:
    run_experiment(build_parser().parse_args())


if __name__ == "__main__":
    main()
