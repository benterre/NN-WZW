"""WZW primitive finite-feature covariance audit."""

from __future__ import annotations

import argparse
from types import SimpleNamespace

import numpy as np

from nnwzw_experiments.diagnostics import OUTPUT_DIR, add_common_args, csv_write, ensure_output_dir, print_status_table
from nnwzw_experiments.ensembles import EnsembleSpec, make_ensemble
from nnwzw_experiments.gaussian_reference import ideal_field_covariance, takagi_factor


FIELDS = [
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
    "amplitude_ratio",
    "phase_error",
    "status",
]

WIDTHS = [64, 128, 256, 512, 1024]
SEEDS = [1234, 2027, 2028]
KS = [1, 2, 3]
MODES = ["corrected", "legacy"]
POINTS = np.array([1.22 + 0.21j, 0.58 - 0.34j, -0.31 + 0.72j, -0.84 - 0.19j], dtype=complex)
POINT_PAIRS = [(0, 1), (1, 2), (0, 2), (2, 3)]
FIELD_PAIRS = ["beta_gamma", "dgamma_beta", "beta_dgamma", "dphi_dphi"]


def _status(rel: float) -> str:
    if not np.isfinite(rel):
        return "FAIL"
    if rel < 0.10:
        return "PASS"
    if rel < 0.30:
        return "WARN"
    return "FAIL"


def _widths(args: argparse.Namespace | SimpleNamespace) -> list[int]:
    if getattr(args, "widths", None):
        return [int(p) for p in str(args.widths).split(",") if p.strip()]
    return WIDTHS


def _seeds(args: argparse.Namespace | SimpleNamespace) -> list[int]:
    if getattr(args, "seeds", None):
        return [int(p) for p in str(args.seeds).split(",") if p.strip()]
    return SEEDS


def _ks(args: argparse.Namespace | SimpleNamespace) -> list[int]:
    if getattr(args, "ks", None):
        return [int(p) for p in str(args.ks).split(",") if p.strip()]
    return KS


def _idx(field: str, point: int, n_points: int) -> int:
    offset = {"beta": 0, "gamma": 1, "dgamma": 2, "dphi": 3}[field]
    return offset * n_points + point


def _ideal(field_pair: str, z: complex, w: complex) -> complex:
    sep = z - w
    if field_pair == "beta_gamma":
        return 1.0 / sep
    if field_pair == "dgamma_beta":
        # Code convention: derivative of gamma(z) beta(w) as implemented by
        # the existing Wick engine / Takagi covariance.
        return 1.0 / sep**2
    if field_pair == "beta_dgamma":
        return 1.0 / sep**2
    if field_pair == "dphi_dphi":
        return -1.0 / sep**2
    raise ValueError(field_pair)


def _field_names(field_pair: str) -> tuple[str, str]:
    return {
        "beta_gamma": ("beta", "gamma"),
        "dgamma_beta": ("dgamma", "beta"),
        "beta_dgamma": ("beta", "dgamma"),
        "dphi_dphi": ("dphi", "dphi"),
    }[field_pair]


def _corrected_covariance(z: np.ndarray, N: int, seed: int) -> np.ndarray:
    sigma = ideal_field_covariance(z)
    factor = takagi_factor(sigma)
    rng = np.random.default_rng(seed + 571 * N)
    q = rng.standard_normal((factor.shape[1], N)) / np.sqrt(N)
    feature_map = factor @ q
    return feature_map @ feature_map.T


def _legacy_covariance(z: np.ndarray, N: int, seed: int, k: int, n_samples: int) -> np.ndarray:
    spec = EnsembleSpec(backend="finite_features", N=N, n_samples=n_samples, seed=seed)
    fields = make_ensemble(spec).sample_su2_free_fields(z, k)
    names = ("beta", "gamma", "dgamma", "dphi")
    blocks = []
    for a in names:
        row = []
        for b in names:
            row.append(fields[a].T @ fields[b] / n_samples)
        blocks.append(row)
    return np.block(blocks)


def _cov_entry(cov: np.ndarray, field_pair: str, iz: int, iw: int) -> complex:
    a, b = _field_names(field_pair)
    n = len(POINTS)
    return complex(cov[_idx(a, iz, n), _idx(b, iw, n)])


def run_experiment(args: argparse.Namespace | SimpleNamespace) -> dict:
    ensure_output_dir()
    widths = _widths(args)
    seeds = _seeds(args)
    ks = _ks(args)
    n_samples = 4096 if getattr(args, "quick", False) else 8192
    rows = []
    for mode in MODES:
        for seed in seeds:
            for N in widths:
                corrected_cov = _corrected_covariance(POINTS, N, seed) if mode == "corrected" else None
                for k in ks:
                    cov = corrected_cov if mode == "corrected" else _legacy_covariance(POINTS, N, seed, k, n_samples)
                    assert cov is not None
                    for field_pair in FIELD_PAIRS:
                        for iz, iw in POINT_PAIRS:
                            z, w = POINTS[iz], POINTS[iw]
                            measured = _cov_entry(cov, field_pair, iz, iw)
                            ideal = _ideal(field_pair, z, w)
                            abs_error = abs(measured - ideal)
                            rel_error = abs_error / (abs(ideal) + 1.0e-15)
                            amplitude_ratio = abs(measured) / (abs(ideal) + 1.0e-15)
                            phase_error = float(np.angle(measured / ideal)) if abs(measured) > 1.0e-15 else np.nan
                            rows.append({
                                "seed": seed,
                                "N": N,
                                "k": k,
                                "feature_covariance_mode": mode,
                                "field_pair": field_pair,
                                "z": z,
                                "w": w,
                                "measured_covariance": measured,
                                "ideal_covariance": ideal,
                                "abs_error": abs_error,
                                "rel_error": rel_error,
                                "amplitude_ratio": amplitude_ratio,
                                "phase_error": phase_error,
                                "status": _status(rel_error),
                            })

    csv_write(OUTPUT_DIR / "wzw_primitive_covariance_audit.csv", rows, FIELDS)
    largest = max(widths)
    status_rows = []
    mode_medians = {}
    for mode in MODES:
        rels = [row["rel_error"] for row in rows if row["feature_covariance_mode"] == mode and row["N"] == largest]
        median_rel = float(np.median(rels))
        mode_medians[mode] = median_rel
        status_rows.append({"diagnostic": f"primitive_covariance_{mode}_median_rel", "value": median_rel, "status": _status(median_rel)})
    _write_report(widths, seeds, ks, mode_medians, largest)
    print_status_table("WZW primitive covariance audit", status_rows)
    print(f"Wrote {OUTPUT_DIR / 'wzw_primitive_covariance_audit.csv'}")
    print(f"Wrote {OUTPUT_DIR / 'wzw_primitive_covariance_audit_report.md'}")
    return {"rows": rows, "status": status_rows}


def _write_report(widths: list[int], seeds: list[int], ks: list[int], mode_medians: dict[str, float], largest: int) -> None:
    lines = [
        "# WZW primitive covariance audit",
        "",
        "Sign convention audited here:",
        "",
        "```text",
        "<beta(z) gamma(w)>   = +1/(z-w)",
        "<dgamma(z) beta(w)>  = +1/(z-w)^2   (code/Wick-engine convention)",
        "<beta(z) dgamma(w)>  = +1/(z-w)^2",
        "<dphi(z) dphi(w)>    = -1/(z-w)^2",
        "```",
        "",
        f"Widths: `{widths}`. Seeds: `{seeds}`. k values: `{ks}`.",
        "",
        "| feature_covariance_mode | largest_N_median_rel_error | status | interpretation |",
        "|---|---:|---|---|",
    ]
    for mode in MODES:
        status = _status(mode_medians[mode])
        interp = "corrected Takagi finite-feature covariance" if mode == "corrected" else "legacy negative control"
        lines.append(f"| {mode} | {mode_medians[mode]:.6g} | {status} | {interp} |")
    lines.extend([
        "",
        f"Corrected mode at N={largest} is `{_status(mode_medians['corrected'])}`.",
        f"Legacy mode at N={largest} is `{_status(mode_medians['legacy'])}` and is reported as a negative control.",
        "",
    ])
    (OUTPUT_DIR / "wzw_primitive_covariance_audit_report.md").write_text("\n".join(lines))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_args(parser)
    return parser


def main() -> None:
    run_experiment(build_parser().parse_args())


if __name__ == "__main__":
    main()
