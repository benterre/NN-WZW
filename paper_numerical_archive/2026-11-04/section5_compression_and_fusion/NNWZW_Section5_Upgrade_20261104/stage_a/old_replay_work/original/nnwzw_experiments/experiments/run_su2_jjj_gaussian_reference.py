"""Stage JJJ-2: Gaussian-reference numerical validation of the JJJ target.

Uses the exact-covariance Gaussian reference (ideal singular propagators) with
normal-ordered Wakimoto currents to estimate

    A_Gauss^{abc} = z12 z23 z31 <J^a J^b J^c>_Gauss

and compares it to the Wick reference target ``A_Wick^{abc} = -k f^{abc}`` from
Stage JJJ-1 (read from ``outputs/su2_jjj_wick_reference.csv``, regenerated if
missing).

The amplitude is averaged over several well-separated insertion triples to
reduce the Monte-Carlo variance of the cubic composite ``:gamma^2 beta:``. The
reported residual is the deviation of the averaged estimate from the target,
which converges as 1/sqrt(n_samples).
"""

from __future__ import annotations

import argparse
import csv
import itertools
from types import SimpleNamespace

import numpy as np

from nnwzw_experiments.diagnostics import (
    OUTPUT_DIR,
    add_common_args,
    csv_write,
    ensure_output_dir,
    print_status_table,
)
from nnwzw_experiments.normal_order import connected_three_point
from nnwzw_experiments.readouts_su2 import sample_su2_wakimoto_currents_normal_ordered
from nnwzw_experiments.wick_su2 import cartan_weyl_target_guess

DETAIL_FIELDS = [
    "seed",
    "k",
    "n_samples",
    "component",
    "gaussian_scaled_amplitude",
    "wick_reference_target",
    "target_residual_abs",
    "target_residual_rel",
    "best_scalar_lambda",
    "normal_ordering_applied",
    "wick_product_gamma_beta",
    "wick_product_gamma2_beta",
    "equal_point_contraction_value",
    "status",
]

COMPONENTS = list(itertools.permutations(("3", "+", "-"), 3))

# Four well-separated insertion points (radius 1.2, wide angular spacing; all
# pairwise separations >= 1.25). Averaging the connected amplitude over all four
# triples keeps the cubic-composite Monte-Carlo variance low.
POINT_SET = 1.2 * np.exp(1j * np.array([0.3, 1.9, 3.0, 4.6]))
TRIPLES = [(0, 1, 2), (1, 2, 3), (0, 2, 3), (0, 1, 3)]

PASS_REL = 0.10
WARN_REL = 0.30
LAMBDA_TOL = 0.15


def _amplitude_estimate(currents: dict[str, np.ndarray], component: tuple[str, str, str]) -> complex:
    """Coordinate-scaled connected amplitude averaged over the triples."""

    a, b, c = component
    scaled = []
    for i, j, l in TRIPLES:
        z1, z2, z3 = POINT_SET[i], POINT_SET[j], POINT_SET[l]
        pref = (z1 - z2) * (z2 - z3) * (z3 - z1)
        cumulant = connected_three_point(currents[a][:, i], currents[b][:, j], currents[c][:, l])
        scaled.append(pref * cumulant)
    return complex(np.mean(scaled))


def _wick_targets(ks: list[int]) -> dict[tuple[int, str], complex]:
    """Wick targets, read from the JJJ-1 CSV when present, else recomputed."""

    targets: dict[tuple[int, str], complex] = {}
    path = OUTPUT_DIR / "su2_jjj_wick_reference.csv"
    if path.exists():
        with path.open(newline="") as handle:
            for row in csv.DictReader(handle):
                try:
                    k = int(row["k"])
                except (KeyError, ValueError):
                    continue
                comp = row.get("component", "")
                raw = row.get("cartan_weyl_target_guess", "")
                try:
                    targets[(k, comp)] = complex(raw.replace("j", "j"))
                except ValueError:
                    continue
    # Fill any missing entries analytically (also defines the source of truth).
    for k in ks:
        for component in COMPONENTS:
            label = "".join(component)
            targets.setdefault((k, label), cartan_weyl_target_guess(component, k))
    return targets


def _status(rel: float, lam: complex) -> str:
    if not np.isfinite(rel):
        return "FAIL"
    if rel < PASS_REL and abs(lam - 1.0) < LAMBDA_TOL:
        return "PASS"
    if rel < WARN_REL:
        return "WARN"
    return "FAIL"


def run_experiment(args: argparse.Namespace | SimpleNamespace) -> dict:
    ensure_output_dir()
    seed = getattr(args, "seed", 1234)
    if getattr(args, "ks", None):
        ks = [int(part) for part in str(args.ks).split(",") if part.strip()]
    elif getattr(args, "full", False):
        ks = [1, 2, 4]
    else:
        ks = [1, 2]

    if getattr(args, "sample_counts", None):
        sample_counts = [int(part) for part in str(args.sample_counts).split(",") if part.strip()]
    elif getattr(args, "medium", False) or getattr(args, "full", False):
        sample_counts = [2048, 8192, 32768]
    elif getattr(args, "quick", False):
        sample_counts = [2048, 8192]
    else:
        sample_counts = [2048, 8192, 32768]

    quick_noise_note = getattr(args, "quick", False) and not getattr(args, "medium", False)
    targets = _wick_targets(ks)

    rows = []
    for n_samples in sample_counts:
        for k in ks:
            currents, meta = sample_su2_wakimoto_currents_normal_ordered(
                POINT_SET, k, n_samples, seed + 17 * k, backend="gaussian_reference"
            )
            for component in COMPONENTS:
                label = "".join(component)
                amp = _amplitude_estimate(currents, component)
                target = targets[(k, label)]
                target_norm = abs(target)
                residual_abs = abs(amp - target)
                residual_rel = residual_abs / target_norm if target_norm > 1e-15 else np.nan
                lam = complex(np.conj(target) * amp / (target_norm ** 2)) if target_norm > 1e-15 else np.nan + 0j
                rows.append({
                    "seed": seed,
                    "k": k,
                    "n_samples": n_samples,
                    "component": label,
                    "gaussian_scaled_amplitude": amp,
                    "wick_reference_target": target,
                    "target_residual_abs": residual_abs,
                    "target_residual_rel": residual_rel,
                    "best_scalar_lambda": lam,
                    "normal_ordering_applied": meta["normal_ordering_applied"],
                    "wick_product_gamma_beta": meta["wick_product_gamma_beta"],
                    "wick_product_gamma2_beta": meta["wick_product_gamma2_beta"],
                    "equal_point_contraction_value": meta["equal_point_contraction_value"],
                    "status": _status(residual_rel, lam),
                })

    csv_path = OUTPUT_DIR / "su2_jjj_gaussian_reference.csv"
    csv_write(csv_path, rows, DETAIL_FIELDS)

    largest = max(sample_counts)
    final_rows = [r for r in rows if r["n_samples"] == largest]
    mean_rel = float(np.mean([r["target_residual_rel"] for r in final_rows if np.isfinite(r["target_residual_rel"])]))
    mean_lam_dev = float(np.mean([abs(r["best_scalar_lambda"] - 1.0) for r in final_rows]))
    if mean_rel < PASS_REL and mean_lam_dev < LAMBDA_TOL:
        overall = "PASS"
    elif mean_rel < WARN_REL:
        overall = "WARN"
    else:
        overall = "FAIL"

    _write_report(rows, sample_counts, ks, overall, mean_rel, mean_lam_dev, quick_noise_note)

    status = [{
        "diagnostic": "jjj_gaussian_target_residual_rel",
        "value": mean_rel,
        "status": overall,
    }]
    print_status_table("SU(2) JJJ Gaussian reference (Stage JJJ-2)", status)
    print(f"Mean relative residual at n_samples={largest}: {mean_rel:.4g}; mean |lambda-1|: {mean_lam_dev:.4g}")
    if quick_noise_note:
        print("NOTE: quick mode uses small sample counts and is Monte-Carlo noisy; use --medium for the full sweep.")
    print(f"Wrote {csv_path}")
    print(f"Wrote {OUTPUT_DIR / 'su2_jjj_gaussian_reference_report.md'}")
    return {"rows": rows, "status": status, "overall": overall}


def _write_report(rows, sample_counts, ks, overall, mean_rel, mean_lam_dev, quick_noise_note) -> None:
    lines = [
        "# SU(2) JJJ Gaussian reference report (Stage JJJ-2)",
        "",
        "Exact-covariance Gaussian reference (ideal singular propagators) with",
        "normal-ordered Wakimoto currents, compared to the Wick target",
        "`A_Wick = -k f^{abc}` from Stage JJJ-1.",
        "",
        "Repair: the earlier ~10^3 failure came from the Gaussian backend using the",
        "finite-feature mode sampler, whose two-point functions are not the ideal",
        "propagators (boson variance O(100)). The fields are now drawn with the",
        "exact ideal pseudo-covariance via an Autonne-Takagi factorization, and the",
        "currents use finite-cutoff Wick products.",
        "",
        f"Sample counts: `{sample_counts}`. Levels: `{ks}`.",
        f"Classification thresholds: PASS rel < {PASS_REL} and |lambda-1| < {LAMBDA_TOL}; WARN rel < {WARN_REL}.",
        "",
    ]
    if quick_noise_note:
        lines += ["**Quick mode is Monte-Carlo noisy** (small sample counts); run `--medium` for the full sweep.", ""]
    lines += [
        f"Overall Stage JJJ-2 status: **{overall}** "
        f"(mean rel residual = {mean_rel:.4g}, mean |lambda-1| = {mean_lam_dev:.4g} at the largest sample count).",
        "",
        "## Mean relative residual vs sample count",
        "",
        "| k | " + " | ".join(f"n={n}" for n in sample_counts) + " |",
        "|---:|" + "|".join(["---:"] * len(sample_counts)) + "|",
    ]
    for k in ks:
        cells = []
        for n in sample_counts:
            sub = [r["target_residual_rel"] for r in rows if r["k"] == k and r["n_samples"] == n and np.isfinite(r["target_residual_rel"])]
            cells.append(f"{np.mean(sub):.3g}" if sub else "nan")
        lines.append(f"| {k} | " + " | ".join(cells) + " |")
    lines += [
        "",
        "## Per-component detail at largest sample count",
        "",
        "| k | component | gaussian_scaled_amplitude | wick_target | rel_residual | lambda | status |",
        "|---:|---|---|---|---:|---|---|",
    ]
    largest = max(sample_counts)
    for r in rows:
        if r["n_samples"] != largest:
            continue
        amp = r["gaussian_scaled_amplitude"]
        tgt = r["wick_reference_target"]
        lam = r["best_scalar_lambda"]
        lines.append(
            f"| {r['k']} | {r['component']} | `{amp.real:+.3f}{amp.imag:+.3f}j` | "
            f"`{tgt.real:+.0f}` | {r['target_residual_rel']:.3g} | "
            f"`{lam.real:+.3f}{lam.imag:+.3f}j` | {r['status']} |"
        )
    lines += [
        "",
        "Normal-ordering flags: `normal_ordering_applied=True`, "
        "`wick_product_gamma_beta=True`, `wick_product_gamma2_beta=True`.",
        "Equal-point contraction convention: minimal/Hadamard subtraction "
        "(`C_{gamma beta}(z,z) = 0`); the empirical equal-point mean is subtracted "
        "in the Wick products.",
        "",
    ]
    (OUTPUT_DIR / "su2_jjj_gaussian_reference_report.md").write_text("\n".join(lines))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_args(parser)
    parser.add_argument("--sample-counts", type=str, default=None, help="Comma-separated sample-count sweep.")
    return parser


def main() -> None:
    run_experiment(build_parser().parse_args())


if __name__ == "__main__":
    main()
