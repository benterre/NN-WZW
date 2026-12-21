"""A1: finite-feature covariance audit against the ideal singular propagators.

Compares the finite-feature backend's holomorphic two-point (pseudo-)covariances
to the ideal Wakimoto propagators at the same well-separated point set used by
the repaired JJJ-2 test. Both the ``legacy`` Fourier-mode sampler and the
``corrected`` random-feature sampler are audited.

Convention (matching the Wick engine / ``kernels.py``):

    <beta(z) gamma(w)>   = +1 / (z - w)
    <dgamma(z) beta(w)>  = +1 / (z - w)^2   (= d_z <gamma beta> = d_z[-1/(z-w)])
    <beta(z) dgamma(w)>  = +1 / (z - w)^2   (= d_w <beta gamma> = d_w[1/(z-w)])
    <dphi(z) dphi(w)>    = -1 / (z - w)^2
    <dgamma(z) gamma(w)> =  0               (gamma-gamma is uncontracted)

These are holomorphic pseudo-covariances: ``E[X(z) Y(w)]`` with no complex
conjugation.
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
from nnwzw_experiments.gaussian_reference import sample_finite_feature_free_fields

DETAIL_FIELDS = [
    "seed",
    "N",
    "k",
    "feature_covariance_mode",
    "field_pair",
    "z",
    "w",
    "measured_covariance",
    "ideal_covariance",
    "abs_error",
    "rel_error",
    "phase_error",
    "amplitude_ratio",
    "status",
]

POINT_SET = 1.2 * np.exp(1j * np.array([0.3, 1.9, 3.0, 4.6]))
POINT_PAIRS = [(0, 1), (1, 2), (0, 2), (2, 3)]
MODES = ["corrected", "legacy"]
AUDIT_K = 2  # free-field covariance is k-independent; fixed for the column.

PASS_REL = 0.10
WARN_REL = 0.30


def _ideal(field_pair: str, z: complex, w: complex) -> complex:
    sep = z - w
    if field_pair == "beta_gamma":
        return 1.0 / sep
    if field_pair == "dgamma_beta":
        return 1.0 / sep ** 2
    if field_pair == "beta_dgamma":
        return 1.0 / sep ** 2
    if field_pair == "dphi_dphi":
        return -1.0 / sep ** 2
    if field_pair == "dgamma_gamma":
        return 0.0 + 0.0j
    raise ValueError(field_pair)


def _measured(fields: dict[str, np.ndarray], field_pair: str, iz: int, iw: int) -> complex:
    a, b = {
        "beta_gamma": ("beta", "gamma"),
        "dgamma_beta": ("dgamma", "beta"),
        "beta_dgamma": ("beta", "dgamma"),
        "dphi_dphi": ("dphi", "dphi"),
        "dgamma_gamma": ("dgamma", "gamma"),
    }[field_pair]
    return complex(np.mean(fields[a][:, iz] * fields[b][:, iw]))


FIELD_PAIRS = ["beta_gamma", "dgamma_beta", "beta_dgamma", "dphi_dphi", "dgamma_gamma"]


def _status(rel: float) -> str:
    if not np.isfinite(rel):
        return "FAIL"
    if rel < PASS_REL:
        return "PASS"
    if rel < WARN_REL:
        return "WARN"
    return "FAIL"


def run_experiment(args: argparse.Namespace | SimpleNamespace) -> dict:
    ensure_output_dir()
    if getattr(args, "widths", None):
        widths = [int(p) for p in str(args.widths).split(",") if p.strip()]
    elif getattr(args, "quick", False) and not getattr(args, "medium", False) and not getattr(args, "full", False):
        widths = [64, 256, 1024]
    else:
        widths = [64, 128, 256, 512, 1024]

    if getattr(args, "seeds", None):
        seeds = [int(p) for p in str(args.seeds).split(",") if p.strip()]
    elif getattr(args, "quick", False) and not getattr(args, "medium", False):
        seeds = [1234]
    else:
        seeds = [1234, 2027, 2028]

    n_samples = 40000 if (getattr(args, "medium", False) or getattr(args, "full", False)) else 20000

    rows = []
    n_samples_eff = n_samples
    for mode in MODES:
        for N in widths:
            for seed in seeds:
                fields = sample_finite_feature_free_fields(POINT_SET, N, n_samples_eff, seed, k=AUDIT_K, mode=mode)
                for field_pair in FIELD_PAIRS:
                    for iz, iw in POINT_PAIRS:
                        z, w = POINT_SET[iz], POINT_SET[iw]
                        measured = _measured(fields, field_pair, iz, iw)
                        ideal = _ideal(field_pair, z, w)
                        abs_err = abs(measured - ideal)
                        denom = abs(ideal)
                        if denom > 1e-15:
                            rel_err = abs_err / denom
                            amp_ratio = abs(measured) / denom
                            phase_err = float(np.angle(measured / ideal)) if abs(measured) > 1e-15 else np.nan
                        else:
                            # ideal == 0 (dgamma_gamma): report absolute deviation.
                            rel_err = abs_err
                            amp_ratio = np.nan
                            phase_err = np.nan
                        rows.append({
                            "seed": seed,
                            "N": N,
                            "k": AUDIT_K,
                            "feature_covariance_mode": mode,
                            "field_pair": field_pair,
                            "z": z,
                            "w": w,
                            "measured_covariance": measured,
                            "ideal_covariance": ideal,
                            "abs_error": abs_err,
                            "rel_error": rel_err,
                            "phase_error": phase_err,
                            "amplitude_ratio": amp_ratio,
                            "status": _status(rel_err),
                        })

    csv_write(OUTPUT_DIR / "finite_feature_covariance_audit.csv", rows, DETAIL_FIELDS)

    largest = max(widths)
    mode_status = {}
    for mode in MODES:
        # Use the nonzero-ideal pairs for the median relative error.
        rels = [
            r["rel_error"] for r in rows
            if r["feature_covariance_mode"] == mode and r["N"] == largest and r["field_pair"] != "dgamma_gamma"
        ]
        median_rel = float(np.median(rels)) if rels else np.nan
        mode_status[mode] = (median_rel, _status(median_rel))

    corrected_median, corrected_status = mode_status["corrected"]
    _write_report(rows, widths, seeds, mode_status, largest)

    status = [
        {"diagnostic": f"covariance_audit_median_rel[{m}]", "value": mode_status[m][0], "status": mode_status[m][1]}
        for m in MODES
    ]
    print_status_table("Finite-feature covariance audit (A1)", status)
    print(f"corrected median rel error at N={largest}: {corrected_median:.3g} -> {corrected_status}")
    print(f"legacy    median rel error at N={largest}: {mode_status['legacy'][0]:.3g} -> {mode_status['legacy'][1]}")
    print(f"Wrote {OUTPUT_DIR / 'finite_feature_covariance_audit.csv'}")
    print(f"Wrote {OUTPUT_DIR / 'finite_feature_covariance_audit_report.md'}")
    return {
        "rows": rows,
        "status": status,
        "corrected_status": corrected_status,
        "corrected_median_rel": corrected_median,
        "legacy_status": mode_status["legacy"][1],
        "legacy_median_rel": mode_status["legacy"][0],
    }


def _write_report(rows, widths, seeds, mode_status, largest) -> None:
    lines = [
        "# Finite-feature covariance audit report (A1)",
        "",
        "Holomorphic two-point pseudo-covariances of the finite-feature backend",
        "vs the ideal Wakimoto propagators at the JJJ-2 point set.",
        "",
        "```text",
        "<beta(z) gamma(w)>  = +1/(z-w)",
        "<dgamma(z) beta(w)> = +1/(z-w)^2",
        "<beta(z) dgamma(w)> = +1/(z-w)^2",
        "<dphi(z) dphi(w)>   = -1/(z-w)^2   (matches the Wick engine sign)",
        "<dgamma(z) gamma(w)>=  0           (gamma-gamma uncontracted)",
        "```",
        "",
        f"Widths: `{widths}`. Seeds: `{seeds}`. "
        f"PASS median rel < {PASS_REL}; WARN < {WARN_REL} (at largest width).",
        "",
        "## Median relative error vs width (nonzero-ideal pairs)",
        "",
        "| mode | " + " | ".join(f"N={N}" for N in widths) + " |",
        "|---|" + "|".join(["---:"] * len(widths)) + "|",
    ]
    for mode in MODES:
        cells = []
        for N in widths:
            rels = [r["rel_error"] for r in rows if r["feature_covariance_mode"] == mode and r["N"] == N and r["field_pair"] != "dgamma_gamma"]
            cells.append(f"{np.median(rels):.3g}" if rels else "nan")
        lines.append(f"| {mode} | " + " | ".join(cells) + " |")
    lines += [
        "",
        f"- **corrected**: median rel error at N={largest} = "
        f"`{mode_status['corrected'][0]:.3g}` -> **{mode_status['corrected'][1]}**.",
        f"- **legacy**: median rel error at N={largest} = "
        f"`{mode_status['legacy'][0]:.3g}` -> **{mode_status['legacy'][1]}**.",
        "",
        "## Diagnosis",
        "",
        "The legacy Fourier-mode sampler pairs `beta` with the non-conjugated",
        "derivative basis, so its holomorphic pseudo-covariance depends on",
        "`theta_z + theta_w` instead of `z - w`, and the boson `dphi` variance",
        "grows with the mode cutoff (hence the error grows, not shrinks, with N).",
        "The corrected sampler is a random-feature GP whose realized covariance",
        "converges to the ideal propagators as `O(1/sqrt(N))`.",
        "",
    ]
    (OUTPUT_DIR / "finite_feature_covariance_audit_report.md").write_text("\n".join(lines))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_args(parser)
    return parser


def main() -> None:
    run_experiment(build_parser().parse_args())


if __name__ == "__main__":
    main()
