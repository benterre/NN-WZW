"""Quick contour-resolution sweep for the screened SU(2) KZ diagnostic."""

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
    resolve_sweep,
)
from nnwzw_experiments.experiments.run_su2_kz_residual import (
    DEFAULT_OMEGA_CONVENTION,
    DETAIL_FIELDS as KZ_DETAIL_FIELDS,
    OMEGA_CONVENTIONS,
    _single_run,
    canonical_omega_convention,
)


SUMMARY_FIELDS = [
    "seed",
    "k",
    "N",
    "n_samples",
    "n_points",
    "backend",
    "cutoff_scheme",
    "omega_convention",
    "omega_convention_canonical",
    "spin_half_normalization",
    "screening_number",
    "finite_difference_step",
    "contour_center_real",
    "contour_center_imag",
    "contour_radius",
    "n_contour_points_values",
    "kz_residual_rel_first",
    "kz_residual_rel_last",
    "kz_residual_rel_min",
    "kz_residual_rel_max",
    "kz_residual_rel_change",
    "kz_residual_abs_first",
    "kz_residual_abs_last",
    "correlator_norm_mean",
    "correlator_norm_min",
    "correlator_norm_max",
    "k_dF_norm_mean",
    "omega_F_norm_mean",
    "kz_denominator_norm_mean",
    "kz_lhs_norm_mean",
    "kz_rhs_norm_mean",
    "kz_difference_norm_mean",
    "kz_lhs_rhs_ratio_mean",
    "small_correlator_flag",
    "charge_neutrality_residual",
    "charge_neutrality_ok",
    "branch_phase_jump_raw",
    "branch_winding_number",
    "branch_consistency_residual_mod_2pi",
    "residual_decreases_first_to_last",
    "residual_monotone_nonincreasing",
    "notes",
]


def _sweep_args(base_args: argparse.Namespace | SimpleNamespace, q: int) -> SimpleNamespace:
    return SimpleNamespace(
        quick=getattr(base_args, "quick", False),
        full=getattr(base_args, "full", False),
        backend=base_args.backend,
        cutoff=base_args.cutoff,
        seed=base_args.seed,
        widths=base_args.widths,
        ks=base_args.ks,
        n_contour_points=q,
        screening_number=base_args.screening_number,
        finite_difference_step=base_args.finite_difference_step,
        derivative=getattr(base_args, "derivative", "finite_difference"),
        omega_convention=getattr(base_args, "omega_convention", DEFAULT_OMEGA_CONVENTION),
        spin_half_normalization=getattr(base_args, "spin_half_normalization", "polynomial"),
    )


def _summary_rows(rows: list[dict], q_values: list[int], seeds: list[int], n_samples: int, n_points: int, args: argparse.Namespace | SimpleNamespace) -> list[dict]:
    summaries = []
    keys = sorted({(row["k"], row["N"]) for row in rows})
    for k, width in keys:
        group = sorted([row for row in rows if row["k"] == k and row["N"] == width], key=lambda r: int(r["n_contour_points"]))
        rels = [float(row["kz_residual_rel"]) for row in group]
        abss = [float(row["kz_residual_abs"]) for row in group]
        monotone = all(rels[i + 1] <= rels[i] for i in range(len(rels) - 1))
        summaries.append({
            "seed": ",".join(str(s) for s in seeds),
            "k": k,
            "N": width,
            "n_samples": n_samples,
            "n_points": n_points,
            "backend": args.backend,
            "cutoff_scheme": args.cutoff,
            "omega_convention": getattr(args, "omega_convention", DEFAULT_OMEGA_CONVENTION),
            "omega_convention_canonical": canonical_omega_convention(getattr(args, "omega_convention", DEFAULT_OMEGA_CONVENTION)),
            "spin_half_normalization": getattr(args, "spin_half_normalization", "polynomial"),
            "screening_number": args.screening_number,
            "finite_difference_step": args.finite_difference_step,
            "contour_center_real": group[0]["contour_center_real"],
            "contour_center_imag": group[0]["contour_center_imag"],
            "contour_radius": group[0]["contour_radius"],
            "n_contour_points_values": ",".join(str(q) for q in q_values),
            "kz_residual_rel_first": rels[0],
            "kz_residual_rel_last": rels[-1],
            "kz_residual_rel_min": float(np.min(rels)),
            "kz_residual_rel_max": float(np.max(rels)),
            "kz_residual_rel_change": rels[-1] - rels[0],
            "kz_residual_abs_first": abss[0],
            "kz_residual_abs_last": abss[-1],
            "correlator_norm_mean": float(np.mean([row["correlator_norm_mean"] for row in group])),
            "correlator_norm_min": float(np.min([row["correlator_norm_min"] for row in group])),
            "correlator_norm_max": float(np.max([row["correlator_norm_max"] for row in group])),
            "k_dF_norm_mean": float(np.mean([row["k_dF_norm_mean"] for row in group])),
            "omega_F_norm_mean": float(np.mean([row["omega_F_norm_mean"] for row in group])),
            "kz_denominator_norm_mean": float(np.mean([row["kz_denominator_norm_mean"] for row in group])),
            "kz_lhs_norm_mean": float(np.mean([row["kz_lhs_norm_mean"] for row in group])),
            "kz_rhs_norm_mean": float(np.mean([row["kz_rhs_norm_mean"] for row in group])),
            "kz_difference_norm_mean": float(np.mean([row["kz_difference_norm_mean"] for row in group])),
            "kz_lhs_rhs_ratio_mean": float(np.mean([row["kz_lhs_rhs_ratio_mean"] for row in group])),
            "small_correlator_flag": any(bool(row["small_correlator_flag"]) for row in group),
            "charge_neutrality_residual": float(np.mean([row["charge_neutrality_residual"] for row in group])),
            "charge_neutrality_ok": all(bool(row["charge_neutrality_ok"]) for row in group),
            "branch_phase_jump_raw": float(np.mean([row["branch_phase_jump_raw"] for row in group])),
            "branch_winding_number": ",".join(str(row["branch_winding_number"]) for row in group),
            "branch_consistency_residual_mod_2pi": float(np.mean([row["branch_consistency_residual_mod_2pi"] for row in group])),
            "residual_decreases_first_to_last": rels[-1] < rels[0],
            "residual_monotone_nonincreasing": monotone,
            "notes": "contour-resolution sweep; definitions fixed; radius/center unchanged",
        })
    return summaries


def _write_report(summary_rows: list[dict], q_values: list[int]) -> None:
    lines = [
        "# SU(2) KZ contour sweep report",
        "",
        "This quick sweep varies only the contour discretization. The contour center, radius, finite-difference step, residual definition, and thresholds are unchanged.",
        "",
        f"Contour point values: `{','.join(str(q) for q in q_values)}`.",
        "",
        "| k | N | rel first | rel last | change | decreases first-to-last | monotone nonincreasing |",
        "|---:|---:|---:|---:|---:|---|---|",
    ]
    for row in summary_rows:
        lines.append(
            f"| {row['k']} | {row['N']} | {row['kz_residual_rel_first']:.6g} | "
            f"{row['kz_residual_rel_last']:.6g} | {row['kz_residual_rel_change']:.6g} | "
            f"{row['residual_decreases_first_to_last']} | {row['residual_monotone_nonincreasing']} |"
        )
    any_decrease = any(bool(row["residual_decreases_first_to_last"]) for row in summary_rows)
    all_decrease = all(bool(row["residual_decreases_first_to_last"]) for row in summary_rows)
    lines.extend([
        "",
        f"Any first-to-last decrease: `{any_decrease}`.",
        f"All first-to-last decrease: `{all_decrease}`.",
        "",
        "Interpretation: if residuals do not decrease consistently as `n_contour_points` grows, quick-mode failure should not be attributed solely to trapezoid resolution. Branch/cycle choices, normalization conventions, and screened-block construction remain diagnostic suspects.",
        "",
    ])
    (OUTPUT_DIR / "su2_kz_contour_sweep_report.md").write_text("\n".join(lines))


def run_experiment(args: argparse.Namespace | SimpleNamespace) -> dict:
    ensure_output_dir()
    widths, ks, seeds, n_samples, base_n_points = resolve_sweep(args)
    n_points = min(base_n_points, 6 if getattr(args, "full", False) else 3)
    q_values = parse_int_list(args.contour_points_list)

    rows = []
    for q in q_values:
        q_args = _sweep_args(args, q)
        for seed in seeds:
            for k in ks:
                for width in widths:
                    rows.append(_single_run(q_args, k, width, n_samples, n_points))

    summary_rows = _summary_rows(rows, q_values, seeds, n_samples, n_points, args)
    csv_write(OUTPUT_DIR / "su2_kz_contour_sweep.csv", rows, KZ_DETAIL_FIELDS)
    csv_write(OUTPUT_DIR / "su2_kz_contour_sweep_summary.csv", summary_rows, SUMMARY_FIELDS)
    _write_report(summary_rows, q_values)

    status = [
        {
            "diagnostic": "any_contour_first_to_last_decrease",
            "value": float(any(bool(row["residual_decreases_first_to_last"]) for row in summary_rows)),
            "status": "INFO",
        }
    ]
    print_status_table("SU(2) KZ contour sweep diagnostics", status)
    print(f"Wrote {OUTPUT_DIR / 'su2_kz_contour_sweep.csv'}")
    print(f"Wrote {OUTPUT_DIR / 'su2_kz_contour_sweep_summary.csv'}")
    print(f"Wrote {OUTPUT_DIR / 'su2_kz_contour_sweep_report.md'}")
    return {"rows": rows, "summary": summary_rows, "status": status}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_args(parser)
    parser.add_argument("--contour-points-list", type=str, default="8,16,32,64")
    parser.add_argument("--screening-number", type=int, default=2)
    parser.add_argument("--finite-difference-step", type=float, default=1.0e-4)
    parser.add_argument("--derivative", choices=["finite_difference", "analytic"], default="finite_difference")
    parser.add_argument("--omega-convention", choices=OMEGA_CONVENTIONS, default=DEFAULT_OMEGA_CONVENTION)
    parser.add_argument("--spin-half-normalization", choices=["polynomial", "unitary"], default="polynomial")
    return parser


def main() -> None:
    run_experiment(build_parser().parse_args())


if __name__ == "__main__":
    main()
