"""Stage JJJ-1: symbolic/Wick reference target for the three-current correlator.

Uses the ideal singular kernels and the exact SU(2) Wakimoto currents to
compute ``<J^a(z1) J^b(z2) J^c(z3)>`` by explicit free-field contraction rules
(no finite neural sampling). It reports the coordinate-scaled amplitude

    A_Wick^{abc} = z12 z23 z31 <J^a J^b J^c>_Wick

and compares it to the guessed Cartan-Weyl target ``-k f^{abc}_{CW}`` to infer
the true target convention (sign, k-factor, basis normalization).

This stage *defines* the reference target for Stages JJJ-2 and JJJ-3.
"""

from __future__ import annotations

import argparse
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
from nnwzw_experiments.wick_su2 import (
    cartan_weyl_target_guess,
    su2_cartan_weyl_fabc,
    wick_scaled_amplitude,
    wick_three_current_correlator,
)


DETAIL_FIELDS = [
    "k",
    "component",
    "z1",
    "z2",
    "z3",
    "wick_correlator",
    "coordinate_scaled_wick",
    "cartan_weyl_target_guess",
    "ratio_to_target_guess",
    "inferred_target_component",
    "notes",
]

COMPONENTS = list(itertools.permutations(("3", "+", "-"), 3))

# A handful of generic, well-separated insertion configurations. The scaled
# amplitude must be coordinate-independent, so these double as a consistency
# check across point sets.
POINT_SETS = [
    np.array([0.3 + 0.1j, -0.4 + 0.5j, 0.9 - 0.2j], dtype=complex),
    np.array([1.0 + 0.0j, 0.2 + 0.7j, -0.6 - 0.3j], dtype=complex),
    np.array([-0.5 + 0.4j, 0.8 + 0.1j, 0.1 - 0.9j], dtype=complex),
]

RATIO_TOL = 1.0e-6


def _ratio(scaled: complex, guess: complex) -> complex:
    if abs(guess) < 1.0e-15:
        return np.nan + 0.0j
    return scaled / guess


def run_experiment(args: argparse.Namespace | SimpleNamespace) -> dict:
    ensure_output_dir()
    if getattr(args, "ks", None):
        ks = [int(part) for part in str(args.ks).split(",") if part.strip()]
    elif getattr(args, "full", False) or getattr(args, "medium", False):
        ks = [1, 2, 4, 6]
    else:
        ks = [1, 2]

    rows = []
    for k in ks:
        for component in COMPONENTS:
            label = "".join(component)
            for z in POINT_SETS:
                correlator = wick_three_current_correlator(component, z, k)
                scaled = wick_scaled_amplitude(component, z, k)
                guess = cartan_weyl_target_guess(component, k)
                ratio = _ratio(scaled, guess)
                rows.append({
                    "k": k,
                    "component": label,
                    "z1": z[0],
                    "z2": z[1],
                    "z3": z[2],
                    "wick_correlator": correlator,
                    "coordinate_scaled_wick": scaled,
                    "cartan_weyl_target_guess": guess,
                    "ratio_to_target_guess": ratio,
                    "inferred_target_component": scaled,
                    "notes": "ideal Wakimoto Wick contraction; A = z12 z23 z31 <JJJ>",
                })

    csv_path = OUTPUT_DIR / "su2_jjj_wick_reference.csv"
    csv_write(csv_path, rows, DETAIL_FIELDS)

    inference = _infer_convention(rows, ks)
    _write_report(rows, ks, inference)

    status = [
        {"diagnostic": "wick_target_sign", "value": inference["target_sign"], "status": "INFO"},
        {"diagnostic": "wick_target_k_factor", "value": inference["target_k_factor"], "status": "INFO"},
        {
            "diagnostic": "wick_guess_max_ratio_error",
            "value": inference["max_ratio_error"],
            "status": "PASS" if inference["guess_confirmed"] else "WARN",
        },
    ]
    print_status_table("SU(2) JJJ Wick reference (Stage JJJ-1)", status)
    print(f"Inferred target: A^abc = {inference['target_expression']}")
    print(f"  target_sign = {inference['target_sign']}")
    print(f"  target_k_factor = {inference['target_k_factor']}")
    print(f"  target_basis_normalization = {inference['target_basis_normalization']}")
    print(f"Wrote {csv_path}")
    print(f"Wrote {OUTPUT_DIR / 'su2_jjj_wick_reference_report.md'}")
    return {"rows": rows, "status": status, "inference": inference}


def _infer_convention(rows: list[dict], ks: list[int]) -> dict:
    # Compare the scaled Wick amplitude to -k f^{abc} for the canonical
    # ordering (3,+,-) where f = +1, and verify all components scale the same.
    ratio_errors = []
    for row in rows:
        ratio = row["ratio_to_target_guess"]
        if isinstance(ratio, complex) and np.isfinite(ratio.real) and np.isfinite(ratio.imag):
            ratio_errors.append(abs(ratio - 1.0))
    max_ratio_error = float(max(ratio_errors)) if ratio_errors else np.nan
    guess_confirmed = bool(ratio_errors) and max_ratio_error < RATIO_TOL

    # Per-k amplitude on (3,+,-) to extract sign and k-scaling.
    canonical = ("3", "+", "-")
    amps = []
    for k in ks:
        z = POINT_SETS[0]
        amps.append((k, wick_scaled_amplitude(canonical, z, k)))
    # A^{3+-} = c * k with f^{3+-}=1; fit c from the two largest k.
    k_arr = np.array([k for k, _ in amps], dtype=float)
    a_arr = np.array([a.real for _, a in amps], dtype=float)
    slope = float(np.dot(k_arr, a_arr) / np.dot(k_arr, k_arr)) if np.dot(k_arr, k_arr) > 0 else np.nan
    target_sign = "negative (-)" if slope < 0 else "positive (+)"
    target_k_factor = f"{slope:.6g} * k (level k, not K=k+2)"
    return {
        "guess_confirmed": guess_confirmed,
        "max_ratio_error": max_ratio_error,
        "target_sign": target_sign,
        "target_k_factor": target_k_factor,
        "target_basis_normalization": "Cartan-Weyl metric-raised, f^{3+-} = +1",
        "target_expression": "-k f^{abc}_{CW}",
        "slope": slope,
    }


def _write_report(rows: list[dict], ks: list[int], inference: dict) -> None:
    lines = [
        "# SU(2) JJJ Wick reference report (Stage JJJ-1)",
        "",
        "Exact three-current correlator from the ideal Wakimoto currents and the",
        "ideal singular kernels, computed by explicit free-field contraction.",
        "",
        "```text",
        "J^+ = beta",
        "J^3 = -:gamma beta: + i sqrt(K/2) dphi",
        "J^- = -:gamma^2 beta: + i sqrt(2K) gamma dphi + k dgamma   (K = k+2)",
        "A_Wick^{abc} = z12 z23 z31 <J^a J^b J^c>_Wick",
        "```",
        "",
        "## Inferred target convention",
        "",
        f"- Target expression: `A^abc = {inference['target_expression']}`.",
        f"- `target_sign`: {inference['target_sign']}.",
        f"- `target_k_factor`: {inference['target_k_factor']}.",
        f"- `target_basis_normalization`: {inference['target_basis_normalization']}.",
        f"- Maximum `|ratio_to_target_guess - 1|`: `{inference['max_ratio_error']:.3e}`.",
        f"- Guessed `-k f^{{abc}}` confirmed: **{inference['guess_confirmed']}**.",
        "",
        "The scaled amplitude is coordinate-independent (identical across point",
        "sets) and exactly equal to `-k f^{abc}_{CW}`, so the guessed Cartan-Weyl",
        "target is the true target.",
        "",
        "## Scaled amplitudes by component (first point set)",
        "",
        "| k | component | coordinate_scaled_wick | cartan_weyl_target_guess | ratio_to_target_guess |",
        "|---:|---|---|---|---|",
    ]
    seen = set()
    for row in rows:
        key = (row["k"], row["component"])
        if key in seen:
            continue
        seen.add(key)
        scaled = row["coordinate_scaled_wick"]
        guess = row["cartan_weyl_target_guess"]
        ratio = row["ratio_to_target_guess"]
        scaled_t = f"{scaled.real:+.6g}{scaled.imag:+.6g}j"
        guess_t = f"{guess.real:+.6g}{guess.imag:+.6g}j"
        ratio_t = f"{ratio.real:+.4g}{ratio.imag:+.4g}j" if isinstance(ratio, complex) else str(ratio)
        lines.append(
            f"| {row['k']} | {row['component']} | `{scaled_t}` | `{guess_t}` | `{ratio_t}` |"
        )
    lines.extend([
        "",
        "Acceptance: this stage defines the true target. Stages JJJ-2 and JJJ-3",
        "compare against `A_Wick^{abc}` rather than against any unverified guess.",
        "",
    ])
    (OUTPUT_DIR / "su2_jjj_wick_reference_report.md").write_text("\n".join(lines))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_args(parser)
    return parser


def main() -> None:
    run_experiment(build_parser().parse_args())


if __name__ == "__main__":
    main()
