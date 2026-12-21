"""Normal-ordering smoke test for the Wakimoto beta-gamma composites.

Verifies that in the exact-covariance Gaussian reference the normal-ordered
one-point functions vanish within Monte-Carlo error:

    E[:gamma beta:(z)]   ~ 0,
    E[:gamma^2 beta:(z)] ~ 0.

The raw equal-point contraction ``C_{gamma beta}(z,z) = E[gamma beta]`` is also
reported. With the minimal/Hadamard equal-point convention the contraction is
zero, so the raw and normal-ordered means coincide up to noise; the test
confirms the composite-current estimator is unbiased.
"""

from __future__ import annotations

import argparse
from types import SimpleNamespace

import numpy as np

from nnwzw_experiments.diagnostics import (
    OUTPUT_DIR,
    add_common_args,
    csv_write,
    ensure_output_dir,
    print_status_table,
)
from nnwzw_experiments.gaussian_reference import (
    EQUAL_POINT_BETA_GAMMA,
    sample_exact_covariance_free_fields,
)
from nnwzw_experiments.normal_order import (
    equal_point_contraction,
    wick_normal_order_gamma2_beta,
    wick_normal_order_gamma_beta,
)

DETAIL_FIELDS = [
    "seed",
    "k",
    "n_samples",
    "point",
    "raw_gamma_beta_mean",
    "equal_point_contraction_value",
    "normal_ordered_gamma_beta_mean",
    "normal_ordered_gamma_beta_stderr",
    "normal_ordered_gamma2_beta_mean",
    "normal_ordered_gamma2_beta_stderr",
    "gamma_beta_within_error",
    "gamma2_beta_within_error",
    "status",
]

POINT_SET = 1.2 * np.exp(1j * np.array([0.3, 1.9, 3.0, 4.6]))

# A normal-ordered one-point mean passes if it is within this many standard
# errors of zero, or below a small absolute floor.
SIGMA_TOL = 4.0
ABS_FLOOR = 1.0e-3


def _stderr(values: np.ndarray) -> float:
    n = len(values)
    if n < 2:
        return float("inf")
    return float(np.std(values, ddof=1) / np.sqrt(n))


def run_experiment(args: argparse.Namespace | SimpleNamespace) -> dict:
    ensure_output_dir()
    seed = getattr(args, "seed", 1234)
    if getattr(args, "ks", None):
        ks = [int(part) for part in str(args.ks).split(",") if part.strip()]
    else:
        ks = [1, 2]
    if getattr(args, "medium", False) or getattr(args, "full", False):
        n_samples = 65536
    elif getattr(args, "quick", False):
        n_samples = 16384
    else:
        n_samples = 32768

    rows = []
    for k in ks:
        fields = sample_exact_covariance_free_fields(POINT_SET, n_samples, seed + 17 * k)
        gamma = fields["gamma"]
        beta = fields["beta"]
        C_gb = equal_point_contraction(gamma, beta)
        C_gg = equal_point_contraction(gamma, gamma)
        # Subtract the analytic minimal-subtraction contraction so the reported
        # means are genuine Monte-Carlo quantities (not exactly-centered data).
        C_analytic = np.full(len(POINT_SET), EQUAL_POINT_BETA_GAMMA, dtype=complex)
        gb_no = wick_normal_order_gamma_beta(gamma, beta, C_analytic)
        g2b_no = wick_normal_order_gamma2_beta(gamma, beta, C_analytic, C_gg * 0.0)

        for p in range(len(POINT_SET)):
            gb_vals = gb_no[:, p]
            g2b_vals = g2b_no[:, p]
            gb_mean = complex(np.mean(gb_vals))
            g2b_mean = complex(np.mean(g2b_vals))
            gb_se = max(_stderr(gb_vals.real), _stderr(gb_vals.imag))
            g2b_se = max(_stderr(g2b_vals.real), _stderr(g2b_vals.imag))
            gb_ok = abs(gb_mean) <= max(SIGMA_TOL * gb_se, ABS_FLOOR)
            g2b_ok = abs(g2b_mean) <= max(SIGMA_TOL * g2b_se, ABS_FLOOR)
            rows.append({
                "seed": seed,
                "k": k,
                "n_samples": n_samples,
                "point": f"{POINT_SET[p].real:+.3f}{POINT_SET[p].imag:+.3f}j",
                "raw_gamma_beta_mean": complex(C_gb[p]),
                "equal_point_contraction_value": complex(EQUAL_POINT_BETA_GAMMA),
                "normal_ordered_gamma_beta_mean": gb_mean,
                "normal_ordered_gamma_beta_stderr": gb_se,
                "normal_ordered_gamma2_beta_mean": g2b_mean,
                "normal_ordered_gamma2_beta_stderr": g2b_se,
                "gamma_beta_within_error": gb_ok,
                "gamma2_beta_within_error": g2b_ok,
                "status": "PASS" if (gb_ok and g2b_ok) else "FAIL",
            })

    csv_path = OUTPUT_DIR / "su2_normal_ordering_smoke.csv"
    csv_write(csv_path, rows, DETAIL_FIELDS)

    all_ok = all(r["status"] == "PASS" for r in rows)
    overall = "PASS" if all_ok else "FAIL"
    max_gb = max(abs(r["normal_ordered_gamma_beta_mean"]) for r in rows)
    max_g2b = max(abs(r["normal_ordered_gamma2_beta_mean"]) for r in rows)
    _write_report(rows, n_samples, ks, overall, max_gb, max_g2b)

    status = [
        {"diagnostic": "max|E[:gamma beta:]|", "value": max_gb, "status": overall},
        {"diagnostic": "max|E[:gamma^2 beta:]|", "value": max_g2b, "status": overall},
    ]
    print_status_table("SU(2) normal-ordering smoke test", status)
    print(f"max|E[:gamma beta:]| = {max_gb:.3e}; max|E[:gamma^2 beta:]| = {max_g2b:.3e}")
    print(f"Wrote {csv_path}")
    print(f"Wrote {OUTPUT_DIR / 'su2_normal_ordering_smoke_report.md'}")
    return {"rows": rows, "status": status, "overall": overall, "max_gb": max_gb, "max_g2b": max_g2b}


def _write_report(rows, n_samples, ks, overall, max_gb, max_g2b) -> None:
    lines = [
        "# SU(2) normal-ordering smoke test report",
        "",
        "Verifies the normal-ordered one-point functions vanish within",
        "Monte-Carlo error in the exact-covariance Gaussian reference:",
        "",
        "```text",
        "E[:gamma beta:(z)]   ~ 0",
        "E[:gamma^2 beta:(z)] ~ 0",
        "```",
        "",
        f"Samples: `{n_samples}`. Levels: `{ks}`.",
        f"Pass rule: |mean| <= max({SIGMA_TOL} * stderr, {ABS_FLOOR}).",
        "",
        f"Overall: **{overall}** "
        f"(max|E[:gamma beta:]| = {max_gb:.3e}, max|E[:gamma^2 beta:]| = {max_g2b:.3e}).",
        "",
        "| k | point | E[:gamma beta:] | stderr | E[:gamma^2 beta:] | stderr | status |",
        "|---:|---|---|---:|---|---:|---|",
    ]
    for r in rows:
        gb = r["normal_ordered_gamma_beta_mean"]
        g2b = r["normal_ordered_gamma2_beta_mean"]
        lines.append(
            f"| {r['k']} | `{r['point']}` | `{gb.real:+.2e}{gb.imag:+.2e}j` | "
            f"{r['normal_ordered_gamma_beta_stderr']:.2e} | "
            f"`{g2b.real:+.2e}{g2b.imag:+.2e}j` | "
            f"{r['normal_ordered_gamma2_beta_stderr']:.2e} | {r['status']} |"
        )
    lines += [
        "",
        "Equal-point contraction convention: minimal/Hadamard "
        "(`C_{gamma beta}(z,z) = 0`). The raw `E[gamma beta]` is itself zero up to",
        "Monte-Carlo error because the sampler is built at the normal-ordering point.",
        "",
    ]
    (OUTPUT_DIR / "su2_normal_ordering_smoke_report.md").write_text("\n".join(lines))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_args(parser)
    return parser


def main() -> None:
    run_experiment(build_parser().parse_args())


if __name__ == "__main__":
    main()
