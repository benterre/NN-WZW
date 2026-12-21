"""Stage KZ-2: deterministic analytic Coulomb-gas block.

Builds the deterministic Coulomb-gas screened block for four spin-1/2 fields
with two screenings (no finite neural samples) using explicit free-field
contraction rules:

- Cartan exponential contractions from the bosonic vertex charges,
- beta-gamma contractions from the polynomial factors of the spin components
  and screenings,
- closed contour quadrature for the screening variables.

It then evaluates the KZ residual

    K d_i F_cg - sum_{j != i} Omega_ij / (z_i - z_j) F_cg

across a contour-resolution sweep ``n_contour_points = 32,64,128,256,512`` and
classifies convergence. The KZ residual should decrease with contour
resolution; a plateau at large residual means the branch/cycle/block
construction is wrong, and Stage KZ-3 must not proceed.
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
from nnwzw_experiments.experiments.run_su2_kz_residual import (
    DEFAULT_OMEGA_CONVENTION,
    OMEGA_CONVENTIONS,
    compute_kz_diagnostic_terms,
)
from nnwzw_experiments.readouts_su2 import screened_spin_half_correlator

DETAIL_FIELDS = [
    "k",
    "point_set",
    "n_contour_points",
    "contour_family",
    "omega_convention",
    "branch_scheme",
    "block_norm",
    "kz_residual_abs",
    "kz_residual_rel",
    "best_scalar_lambda",
    "best_scalar_lambda_residual_rel",
    "status",
]

CONTOUR_SWEEP = [32, 64, 128, 256, 512]
SCREENING_NUMBER = 2

POINT_SETS: dict[str, np.ndarray] = {
    "asymmetric_line": np.array([-0.72 - 0.18j, -0.24 + 0.21j, 0.31 - 0.08j, 0.83 + 0.17j], dtype=complex),
    "compact_cluster": np.array([-0.35 - 0.05j, -0.1 + 0.12j, 0.18 - 0.07j, 0.42 + 0.09j], dtype=complex),
}

PASS_REL = 0.1
WARN_REL = 0.5


def _row_status(rel: float) -> str:
    if not np.isfinite(rel):
        return "FAIL"
    if rel <= PASS_REL:
        return "PASS"
    if rel <= WARN_REL:
        return "WARN"
    return "FAIL"


def _classify_sequence(n_values: list[int], rels: list[float]) -> str:
    """Convergence class of the residual versus contour resolution."""

    finite = [(n, r) for n, r in zip(n_values, rels) if np.isfinite(r)]
    if len(finite) < 2:
        return "insufficient"
    rels_sorted = [r for _, r in sorted(finite)]
    first, last = rels_sorted[0], rels_sorted[-1]
    monotone = all(rels_sorted[i + 1] <= rels_sorted[i] + 1e-12 for i in range(len(rels_sorted) - 1))
    if monotone and last <= PASS_REL:
        return "converges_small"
    if monotone and last < first * 0.9:
        return "monotone_decrease"
    if last <= first * 0.9:
        return "decreases_not_monotone"
    if abs(last - first) <= 0.05 * max(abs(first), 1e-12):
        return "plateau"
    return "unstable"


def run_experiment(args: argparse.Namespace | SimpleNamespace) -> dict:
    ensure_output_dir()
    omega_convention = getattr(args, "omega_convention", DEFAULT_OMEGA_CONVENTION)
    if getattr(args, "ks", None):
        ks = [int(part) for part in str(args.ks).split(",") if part.strip()]
    elif getattr(args, "full", False):
        ks = [1, 2, 4]
    else:
        ks = [1, 2]
    if getattr(args, "quick", False) and not getattr(args, "medium", False) and not getattr(args, "full", False):
        contour_sweep = [32, 64, 128]
    else:
        contour_sweep = CONTOUR_SWEEP

    rows = []
    sequences: dict[tuple[int, str], list[tuple[int, float]]] = {}
    for k in ks:
        for point_set_name, z in POINT_SETS.items():
            for n_contour in contour_sweep:
                # The deterministic block uses the fast vectorized correlator;
                # its z-derivative is taken by finite differences (the analytic
                # derivative path is O(Q^2) in pure Python and intractable at
                # Q=512, while giving the same residual).
                terms = compute_kz_diagnostic_terms(
                    z,
                    k,
                    n_contour,
                    SCREENING_NUMBER,
                    fd_step=1.0e-4,
                    deformation=0.0,
                    derivative_method="finite_difference",
                    omega_convention=omega_convention,
                    spin_half_normalization="polynomial",
                )
                block = screened_spin_half_correlator(z, k, n_contour, SCREENING_NUMBER, 0.0)
                rel = terms["kz_residual_rel"]
                sequences.setdefault((k, point_set_name), []).append((n_contour, rel))
                rows.append({
                    "k": k,
                    "point_set": point_set_name,
                    "n_contour_points": n_contour,
                    "contour_family": "single_circle",
                    "omega_convention": omega_convention,
                    "branch_scheme": "principal_log",
                    "block_norm": float(np.linalg.norm(block)),
                    "kz_residual_abs": terms["kz_residual_abs"],
                    "kz_residual_rel": rel,
                    "best_scalar_lambda": terms["best_scalar_lambda"],
                    "best_scalar_lambda_residual_rel": terms["best_scalar_lambda_residual_rel"],
                    "status": _row_status(rel),
                })

    csv_path = OUTPUT_DIR / "su2_kz_analytic_block.csv"
    csv_write(csv_path, rows, DETAIL_FIELDS)

    classes = {}
    for key, seq in sequences.items():
        n_vals = [n for n, _ in seq]
        rels = [r for _, r in seq]
        classes[key] = _classify_sequence(n_vals, rels)
    overall = _overall_status(classes, sequences, contour_sweep)
    _write_report(rows, sequences, classes, contour_sweep, overall)

    best_rel = min((r["kz_residual_rel"] for r in rows if np.isfinite(r["kz_residual_rel"])), default=np.nan)
    status = [{
        "diagnostic": "kz_analytic_block_best_residual_rel",
        "value": best_rel,
        "status": overall,
    }]
    print_status_table("SU(2) KZ analytic Coulomb-gas block (Stage KZ-2)", status)
    if overall != "PASS":
        print("NOTE: deterministic Coulomb-gas block does not satisfy KZ to small residual; KZ-3 must stay blocked.")
    print(f"Wrote {csv_path}")
    print(f"Wrote {OUTPUT_DIR / 'su2_kz_analytic_block_report.md'}")
    return {"rows": rows, "status": status, "overall": overall, "classes": classes}


def _overall_status(classes, sequences, contour_sweep) -> str:
    class_values = list(classes.values())
    if not class_values:
        return "FAIL"
    if all(c == "converges_small" for c in class_values):
        return "PASS"
    if any(c in ("converges_small", "monotone_decrease", "decreases_not_monotone") for c in class_values):
        # Decreasing but not yet small: a real but incomplete block.
        finest = max(contour_sweep)
        finest_rels = [
            rel for (k, ps), seq in sequences.items() for n, rel in seq
            if n == finest and np.isfinite(rel)
        ]
        if finest_rels and min(finest_rels) <= WARN_REL:
            return "WARN"
        return "WARN"
    return "FAIL"


def _write_report(rows, sequences, classes, contour_sweep, overall) -> None:
    lines = [
        "# SU(2) KZ analytic Coulomb-gas block report (Stage KZ-2)",
        "",
        "Deterministic screened block for four spin-1/2 fields with two screenings",
        "(no finite neural samples). KZ residual evaluated with finite-difference",
        "z-derivatives of the same Coulomb-gas quadrature.",
        "",
        "```text",
        "K d_i F_cg - sum_{j != i} Omega_ij / (z_i - z_j) F_cg",
        "```",
        "",
        f"Contour sweep: `{contour_sweep}`. Screenings: `{SCREENING_NUMBER}`.",
        f"Pass/warn relative-residual thresholds: `{PASS_REL}` / `{WARN_REL}`.",
        "",
        "## KZ relative residual vs contour resolution",
        "",
        "| k | point_set | " + " | ".join(f"Q={n}" for n in contour_sweep) + " | convergence_class |",
        "|---:|---|" + "|".join(["---:"] * (len(contour_sweep) + 1)) + "|",
    ]
    for (k, ps), seq in sorted(sequences.items()):
        seq_map = dict(seq)
        cells = []
        for n in contour_sweep:
            val = seq_map.get(n, np.nan)
            cells.append(f"{val:.4g}" if np.isfinite(val) else "nan")
        lines.append(f"| {k} | {ps} | " + " | ".join(cells) + f" | {classes[(k, ps)]} |")
    lines.extend([
        "",
        f"Overall Stage KZ-2 status: **{overall}**.",
        "",
        "Interpretation: the KZ residual should decrease toward zero as contour",
        "resolution increases. A `plateau` or `unstable` class at large residual",
        "means the branch/cycle/block construction is wrong; Stage KZ-3 (neural vs",
        "analytic block) must not be interpreted until this block converges.",
        "",
    ])
    (OUTPUT_DIR / "su2_kz_analytic_block_report.md").write_text("\n".join(lines))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_args(parser)
    parser.add_argument("--omega-convention", choices=OMEGA_CONVENTIONS, default=DEFAULT_OMEGA_CONVENTION)
    return parser


def main() -> None:
    run_experiment(build_parser().parse_args())


if __name__ == "__main__":
    main()
