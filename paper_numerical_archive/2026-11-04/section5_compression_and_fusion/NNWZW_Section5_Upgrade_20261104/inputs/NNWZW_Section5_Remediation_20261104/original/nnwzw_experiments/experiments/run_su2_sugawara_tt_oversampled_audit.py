"""Oversampled and constrained SU(2) Sugawara TT audit.

Compares offset-grid oversampling and Virasoro-constrained Laurent extraction
for the decisive TT operator-projection gate.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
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
    _primitive_singular_coefficients,
)
from nnwzw_experiments.experiments.run_su2_sugawara_tt_operator_projection import (
    _local_locations,
    _locations,
    _rows_for_setting,
    _summarize,
)
from nnwzw_experiments.tt_offsets import get_tt_offsets

OFFSET_GRIDS = [
    "six_default",
    "ten_balanced",
    "twelve_balanced",
    "sixteen_balanced",
]
JETFIT_METHODS = ["ordinary_lstsq", "virasoro_constrained"]
REGULAR_TERMS = [0, 1, 2]

FIELDS = [
    "seed",
    "N",
    "k",
    "offset_grid",
    "n_offsets",
    "jetfit_method",
    "regular_terms",
    "n_coefficients",
    "degrees_of_freedom",
    "condition_number",
    "central_charge_measured",
    "central_charge_target",
    "central_charge_rel_error",
    "cubic_abs_residual",
    "median_quadratic_rel_error",
    "worst_quadratic_rel_error",
    "median_simple_rel_error",
    "worst_simple_rel_error",
    "overall_status",
]

SUMMARY_FIELDS = [
    "offset_grid",
    "jetfit_method",
    "regular_terms",
    "n_offsets",
    "n_coefficients",
    "degrees_of_freedom",
    "median_condition_number",
    "max_condition_number",
    "median_central_rel",
    "max_central_rel",
    "median_cubic_abs",
    "max_cubic_abs",
    "median_quadratic_rel",
    "max_quadratic_rel",
    "median_simple_rel",
    "max_simple_rel",
    "max_worst_simple_rel",
    "stable_with_width",
    "pass_candidate",
]


def _widths(args: argparse.Namespace | SimpleNamespace) -> list[int]:
    if getattr(args, "widths", None):
        return parse_int_list(str(args.widths))
    return [128, 256, 512, 1024]


def _ks(args: argparse.Namespace | SimpleNamespace) -> list[int]:
    if getattr(args, "ks", None):
        return parse_int_list(str(args.ks))
    return [1, 2]


def _seeds(args: argparse.Namespace | SimpleNamespace) -> list[int]:
    if getattr(args, "seeds", None):
        return parse_int_list(str(args.seeds))
    return [int(getattr(args, "seed", 1234))]


def _is_small_cubic(cubic: float) -> bool:
    return np.isfinite(cubic) and cubic < 0.10


def _stable_with_width(rows: list[dict]) -> bool:
    """Check no-growth condition between N=512 and N=1024 for each k."""
    per_k: dict[int, dict[int, dict]] = defaultdict(dict)
    for row in rows:
        per_k[int(row["k"])][int(row["N"])] = row

    for k in sorted(per_k):
        at_512 = per_k[k].get(512)
        at_1024 = per_k[k].get(1024)
        if at_512 is None or at_1024 is None:
            return False
        if float(at_1024["central_charge_rel_error"]) > float(at_512["central_charge_rel_error"]) + 1.0e-9:
            return False
        if float(at_1024["worst_simple_rel_error"]) > float(at_512["worst_simple_rel_error"]) + 1.0e-9:
            return False
    return True


def _pass_candidate(rows: list[dict]) -> bool:
    """Strict acceptance rule for a stable finite-N Virasoro candidate."""
    # Require all rows to satisfy hard thresholds.
    for row in rows:
        if not (
            float(row["central_charge_rel_error"]) < 0.10
            and float(row["median_quadratic_rel_error"]) < 0.20
            and float(row["median_simple_rel_error"]) < 0.20
            and float(row["worst_simple_rel_error"]) < 0.50
            and _is_small_cubic(float(row["cubic_abs_residual"]))
        ):
            return False

    # Also require width stability.
    return _stable_with_width(rows)


def _summarize_config(rows: list[dict]) -> dict:
    cond = [float(row["condition_number"]) for row in rows if np.isfinite(float(row["condition_number"]))]
    central = [float(row["central_charge_rel_error"]) for row in rows]
    cubic = [float(row["cubic_abs_residual"]) for row in rows]
    quad = [float(row["median_quadratic_rel_error"]) for row in rows]
    simp = [float(row["median_simple_rel_error"]) for row in rows]
    simp_worst = [float(row["worst_simple_rel_error"]) for row in rows]

    stable = _stable_with_width(rows)
    candidate = _pass_candidate(rows)

    exemplar = rows[0]
    return {
        "offset_grid": exemplar["offset_grid"],
        "jetfit_method": exemplar["jetfit_method"],
        "regular_terms": exemplar["regular_terms"],
        "n_offsets": exemplar["n_offsets"],
        "n_coefficients": exemplar["n_coefficients"],
        "degrees_of_freedom": exemplar["degrees_of_freedom"],
        "median_condition_number": float(np.median(cond)) if cond else np.nan,
        "max_condition_number": float(np.max(cond)) if cond else np.nan,
        "median_central_rel": float(np.median(central)),
        "max_central_rel": float(np.max(central)),
        "median_cubic_abs": float(np.median(cubic)),
        "max_cubic_abs": float(np.max(cubic)),
        "median_quadratic_rel": float(np.median(quad)),
        "max_quadratic_rel": float(np.max(quad)),
        "median_simple_rel": float(np.median(simp)),
        "max_simple_rel": float(np.max(simp)),
        "max_worst_simple_rel": float(np.max(simp_worst)),
        "stable_with_width": "YES" if stable else "NO",
        "pass_candidate": "YES" if candidate else "NO",
    }


def _write_report(rows: list[dict], by_config: list[dict], ks: list[int], widths: list[int], seeds: list[int]) -> None:
    lines = [
        "# SU(2) Sugawara TT oversampled audit",
        "",
        "## Scope",
        "",
        "This audit compares oversampled TT offset grids and constrained/unconstrained jet extraction:",
        f"- Offset grids: {OFFSET_GRIDS}",
        f"- Jetfit methods: {JETFIT_METHODS}",
        f"- Regular terms: {REGULAR_TERMS}",
        f"- Widths: {widths}",
        f"- Levels: {ks}",
        f"- Seeds: {seeds}",
        "",
        "## Aggregated configuration table",
        "",
        "| offset_grid | method | m | n_offsets | n_coeff | dof | max central_rel | max median_simple | max worst_simple | max cubic | max cond | width-stable | pass-candidate |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|",
    ]

    ordered = sorted(
        by_config,
        key=lambda row: (
            row["pass_candidate"] != "YES",
            int(row["degrees_of_freedom"]) < 0,
            row["max_central_rel"],
            row["max_worst_simple_rel"],
            row["max_condition_number"],
        ),
    )
    for row in ordered:
        lines.append(
            f"| {row['offset_grid']} | {row['jetfit_method']} | {row['regular_terms']} | "
            f"{row['n_offsets']} | {row['n_coefficients']} | {row['degrees_of_freedom']} | "
            f"{row['max_central_rel']:.6g} | {row['max_simple_rel']:.6g} | {row['max_worst_simple_rel']:.6g} | "
            f"{row['max_cubic_abs']:.6g} | {row['max_condition_number']:.3e} | {row['stable_with_width']} | {row['pass_candidate']} |"
        )

    candidates = [row for row in ordered if row["pass_candidate"] == "YES"]
    lines.extend([
        "",
        "## Decision",
        "",
    ])
    if candidates:
        best = candidates[0]
        lines.extend([
            "A stable finite-N Virasoro candidate was found.",
            "",
            f"- best_offset_grid: {best['offset_grid']}",
            f"- best_jetfit_method: {best['jetfit_method']}",
            f"- best_regular_terms: {best['regular_terms']}",
            f"- max_central_rel: {best['max_central_rel']:.6g}",
            f"- max_median_quadratic_rel: {best['max_quadratic_rel']:.6g}",
            f"- max_median_simple_rel: {best['max_simple_rel']:.6g}",
            f"- max_worst_simple_rel: {best['max_worst_simple_rel']:.6g}",
            f"- max_cubic_abs_residual: {best['max_cubic_abs']:.6g}",
            "",
            "Classification: PASS_FINITE_N_VIRASORO",
        ])
    else:
        # Select best non-passing configuration by central/simple profile.
        best = ordered[0] if ordered else None
        if best is None:
            lines.append("No configurations were produced.")
            lines.append("Classification: BLOCKED_BY_OFFSET_GRID_AND_WIDTH_LIMITATION")
        else:
            lines.extend([
                "No configuration satisfies all gate thresholds across widths and both levels.",
                "",
                f"- best_offset_grid: {best['offset_grid']}",
                f"- best_jetfit_method: {best['jetfit_method']}",
                f"- best_regular_terms: {best['regular_terms']}",
                f"- max_central_rel: {best['max_central_rel']:.6g}",
                f"- max_median_simple_rel: {best['max_simple_rel']:.6g}",
                f"- max_worst_simple_rel: {best['max_worst_simple_rel']:.6g}",
                "",
                "Classification: BLOCKED_BY_OFFSET_GRID_AND_WIDTH_LIMITATION",
            ])

    (OUTPUT_DIR / "su2_sugawara_tt_oversampled_audit_report.md").write_text("\n".join(lines))


def run_experiment(args: argparse.Namespace | SimpleNamespace) -> dict:
    ensure_output_dir()
    widths = _widths(args)
    ks = _ks(args)
    seeds = _seeds(args)

    rows: list[dict] = []

    print("Running SU(2) Sugawara TT oversampled audit...")

    for grid in OFFSET_GRIDS:
        offsets = get_tt_offsets(grid)
        locations = _locations(offsets)
        local_locations = _local_locations(offsets)

        for method in JETFIT_METHODS:
            for regular_terms in REGULAR_TERMS:
                for seed in seeds:
                    for k in ks:
                        for N in widths:
                            cov = _corrected_covariance(locations, N, seed, k)
                            # Primitive coefficients are estimated on the local z/w-offset geometry.
                            coeffs = _primitive_singular_coefficients(_corrected_covariance(local_locations, N, seed, k), local_locations)

                            setting_rows = _rows_for_setting(
                                seed,
                                N,
                                k,
                                "corrected",
                                "none",
                                offsets,
                                grid,
                                method,
                                regular_terms,
                                locations,
                                cov,
                                coeffs,
                                "finite_difference",
                            )
                            summary = _summarize(setting_rows)[0]
                            main_row = setting_rows[0]

                            rows.append({
                                "seed": seed,
                                "N": N,
                                "k": k,
                                "offset_grid": grid,
                                "n_offsets": int(main_row["n_offsets"]),
                                "jetfit_method": method,
                                "regular_terms": int(regular_terms),
                                "n_coefficients": int(main_row["tt_n_coefficients"]),
                                "degrees_of_freedom": int(main_row["tt_degrees_of_freedom"]),
                                "condition_number": float(main_row["tt_condition_number"]),
                                "central_charge_measured": float(np.real(main_row["central_charge_measured"])),
                                "central_charge_target": float(main_row["central_charge_target"]),
                                "central_charge_rel_error": float(summary["central_charge_rel_error"]),
                                "cubic_abs_residual": float(summary["cubic_abs_residual"]),
                                "median_quadratic_rel_error": float(summary["median_quadratic_rel_error"]),
                                "worst_quadratic_rel_error": float(summary["worst_quadratic_rel_error"]),
                                "median_simple_rel_error": float(summary["median_simple_rel_error"]),
                                "worst_simple_rel_error": float(summary["worst_simple_rel_error"]),
                                "overall_status": str(summary["overall_status"]),
                            })

    # Group by configuration (grid/method/m)
    grouped: dict[tuple[str, str, int], list[dict]] = defaultdict(list)
    for row in rows:
        grouped[(row["offset_grid"], row["jetfit_method"], int(row["regular_terms"]))].append(row)
    by_config = [_summarize_config(cfg_rows) for cfg_rows in grouped.values()]

    csv_write(OUTPUT_DIR / "su2_sugawara_tt_oversampled_audit.csv", rows, FIELDS)
    csv_write(OUTPUT_DIR / "su2_sugawara_tt_oversampled_audit_by_config.csv", by_config, SUMMARY_FIELDS)
    _write_report(rows, by_config, ks, widths, seeds)

    n_candidates = sum(1 for row in by_config if row["pass_candidate"] == "YES")
    print_status_table("SU(2) Sugawara TT oversampled audit", [
        {"diagnostic": "configurations_tested", "value": len(by_config), "status": "COMPLETE"},
        {"diagnostic": "pass_candidates", "value": n_candidates, "status": "COMPLETE" if n_candidates > 0 else "BLOCKED"},
    ])
    print(f"Wrote {OUTPUT_DIR / 'su2_sugawara_tt_oversampled_audit.csv'}")
    print(f"Wrote {OUTPUT_DIR / 'su2_sugawara_tt_oversampled_audit_by_config.csv'}")
    print(f"Wrote {OUTPUT_DIR / 'su2_sugawara_tt_oversampled_audit_report.md'}")

    return {
        "rows": rows,
        "by_config": by_config,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_args(parser)
    return parser


def main() -> None:
    run_experiment(build_parser().parse_args())


if __name__ == "__main__":
    main()
