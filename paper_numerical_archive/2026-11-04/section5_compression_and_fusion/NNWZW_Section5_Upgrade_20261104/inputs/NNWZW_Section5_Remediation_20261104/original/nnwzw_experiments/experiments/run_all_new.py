"""Run all new Neural WZW / NNFT experiment-layer diagnostics."""

from __future__ import annotations

import argparse
from types import SimpleNamespace

from nnwzw_experiments.diagnostics import add_common_args, print_status_table
from nnwzw_experiments.experiments import (
    run_su2_connected_three_current,
    run_su2_kz_residual,
    run_su2_screening,
    run_su3_positive_sector,
)
from nnwzw_experiments.experiments.run_su2_kz_residual import DEFAULT_OMEGA_CONVENTION, OMEGA_CONVENTIONS


def _namespace_from_args(args: argparse.Namespace) -> SimpleNamespace:
    return SimpleNamespace(
        quick=args.quick,
        medium=getattr(args, "medium", False),
        full=args.full,
        backend=args.backend,
        cutoff=args.cutoff,
        seed=args.seed,
        widths=args.widths,
        ks=args.ks,
        n_contour_points=args.n_contour_points,
        screening_number=args.screening_number,
        finite_difference_step=args.finite_difference_step,
        omega_convention=getattr(args, "omega_convention", DEFAULT_OMEGA_CONVENTION),
        spin_half_normalization=getattr(args, "spin_half_normalization", "polynomial"),
        derivative=getattr(args, "derivative", "finite_difference"),
    )


def run_experiment(args: argparse.Namespace | SimpleNamespace) -> dict:
    ns = _namespace_from_args(args) if isinstance(args, argparse.Namespace) else args
    all_status = []

    print("\n=== SU(2) screening OPE validation ===")
    screening = run_su2_screening.run_experiment(ns)
    all_status.extend({"diagnostic": "screening/" + row["diagnostic"], "value": row["value"], "status": row["status"]} for row in screening["status"])

    print("\n=== SU(2) screened KZ residual ===")
    kz = run_su2_kz_residual.run_experiment(ns)
    for row in kz["status"]:
        status = row["status"]
        if getattr(ns, "medium", False) and status == "FAIL":
            status = "PRELIMINARY_FAIL"
        all_status.append({"diagnostic": "kz/" + row["diagnostic"], "value": row["value"], "status": status})

    print("\n=== SU(2) connected three-current diagnostic ===")
    connected = run_su2_connected_three_current.run_experiment(ns)
    all_status.extend({"diagnostic": "connected/" + row["diagnostic"], "value": row["value"], "status": row["status"]} for row in connected["status"])

    print("\n=== SU(3) positive-sector architecture test ===")
    su3 = run_su3_positive_sector.run_experiment(ns)
    all_status.extend({"diagnostic": "su3/" + row["diagnostic"], "value": row["value"], "status": row["status"]} for row in su3["status"])

    print_status_table("Combined new-experiment status", all_status)
    return {
        "screening": screening,
        "kz": kz,
        "connected": connected,
        "su3": su3,
        "status": all_status,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_args(parser)
    parser.add_argument("--n-contour-points", type=int, default=8)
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
