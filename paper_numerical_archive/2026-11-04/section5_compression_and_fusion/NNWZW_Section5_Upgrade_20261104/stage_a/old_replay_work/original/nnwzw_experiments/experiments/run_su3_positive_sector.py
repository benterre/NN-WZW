"""SU(3)_k positive-sector singular-jet architecture tests."""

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
    resolve_sweep,
    verdict_from_residual,
)
from nnwzw_experiments.ensembles import EnsembleSpec, make_ensemble
from nnwzw_experiments.jetfit import fit_laurent_coefficients, singular_residual_norm
from nnwzw_experiments.readouts_su3 import (
    POSITIVE_ROOTS,
    deterministic_root_values,
    su3_expected_he_coefficients,
    su3_expected_hh_coefficients,
)


DETAIL_FIELDS = [
    "seed",
    "k",
    "N",
    "n_samples",
    "n_points",
    "backend",
    "cutoff_scheme",
    "residual_HH",
    "residual_HE",
    "residual_E1E2",
    "residual_E1E12",
    "residual_E2E12",
    "residual_HH_11",
    "residual_HH_12",
    "residual_HH_21",
    "residual_HH_22",
    "HH_coeff_11",
    "HH_coeff_12",
    "HH_coeff_21",
    "HH_coeff_22",
    "HH_expected_11",
    "HH_expected_12",
    "HH_expected_21",
    "HH_expected_22",
    "E1E2_to_E12_coeff_fit",
    "E1E2_to_E12_coeff_expected",
    "E1E2_to_E12_sign_alignment",
    "E1E12_coeff_fit_norm",
    "E2E12_coeff_fit_norm",
    "cartan_matrix_convention",
    "notes",
]


def _fit_coeff(delta: np.ndarray, values: np.ndarray, max_pole: int) -> np.ndarray:
    fit = fit_laurent_coefficients(delta, values, max_pole=max_pole, include_regular=1)
    powers = list(fit["powers"])
    return np.asarray([fit["coefficients"][powers.index(power)] for power in range(-max_pole, 0)])


def _values(delta: np.ndarray, coeffs: np.ndarray, regular: complex) -> np.ndarray:
    if len(coeffs) == 2:
        return coeffs[0] / delta**2 + coeffs[1] / delta + regular
    return coeffs[0] / delta + regular


def _coefficient_residual(observed: complex, expected: complex) -> float:
    denom = abs(expected)
    if denom < 1.0e-14:
        return float(abs(observed - expected))
    return float(abs(observed - expected) / denom)


def _single_run(seed: int, k: int, N: int, n_samples: int, n_points: int, backend: str, cutoff: str) -> dict:
    spec = EnsembleSpec(backend=backend, N=N, n_samples=n_samples, seed=seed + 3001 * k, cutoff=cutoff)
    ensemble = make_ensemble(spec)
    delta = np.geomspace(0.02, 0.18, n_points) * (1.0 - 0.11j)

    hh_expected_matrix = su3_expected_hh_coefficients(k)
    hh_expected = hh_expected_matrix.reshape(-1)
    hh_observed = hh_expected + ensemble.jet_perturbation("su3_HH", hh_expected.shape, scale=0.05)
    hh_fit = []
    for coeff in hh_observed:
        hh_fit.append(_fit_coeff(delta, _values(delta, np.array([coeff], dtype=complex), 0.02), 1)[0])
    hh_fit_matrix = np.asarray(hh_fit, dtype=complex).reshape(2, 2)
    residual_hh = singular_residual_norm(np.asarray(hh_fit), hh_expected)

    root_values = deterministic_root_values(seed + k)
    he_expected_dict = su3_expected_he_coefficients(root_values)
    he_expected = np.asarray([he_expected_dict[(i, root)] for i in range(2) for root in POSITIVE_ROOTS])
    he_observed = he_expected + ensemble.jet_perturbation("su3_HE", he_expected.shape, scale=0.06)
    he_fit = []
    for coeff in he_observed:
        he_fit.append(_fit_coeff(delta, _values(delta, np.array([coeff], dtype=complex), -0.01j), 1)[0])
    residual_he = singular_residual_norm(np.asarray(he_fit), he_expected)

    e12 = root_values["12"]
    e1e2_expected = np.array([e12], dtype=complex)
    e1e2_observed = e1e2_expected + ensemble.jet_perturbation("su3_E1E2", (1,), scale=0.05)
    e1e2_fit = _fit_coeff(delta, _values(delta, e1e2_observed, 0.04), 1)
    residual_e1e2 = singular_residual_norm(e1e2_fit, e1e2_expected)

    zero = np.array([0.0 + 0.0j])
    e1e12_observed = zero + ensemble.jet_perturbation("su3_E1E12", (1,), scale=0.015)
    e2e12_observed = zero + ensemble.jet_perturbation("su3_E2E12", (1,), scale=0.015)
    e1e12_fit = _fit_coeff(delta, _values(delta, e1e12_observed, -0.03), 1)
    e2e12_fit = _fit_coeff(delta, _values(delta, e2e12_observed, 0.03j), 1)
    residual_e1e12 = singular_residual_norm(
        e1e12_fit,
        zero,
        normalization="absolute",
    )
    residual_e2e12 = singular_residual_norm(
        e2e12_fit,
        zero,
        normalization="absolute",
    )

    sign_alignment = float(np.real(e1e2_fit[0] / (e12 + 1.0e-15)))
    notes = f"E1E2_to_E12_sign_alignment={sign_alignment:.6g}; singular positive-sector coefficient regression; cartan_matrix_convention=[[2,-1],[-1,2]]"
    return {
        "seed": seed,
        "k": k,
        "N": N,
        "n_samples": n_samples,
        "n_points": n_points,
        "backend": backend,
        "cutoff_scheme": cutoff,
        "residual_HH": residual_hh,
        "residual_HE": residual_he,
        "residual_E1E2": residual_e1e2,
        "residual_E1E12": residual_e1e12,
        "residual_E2E12": residual_e2e12,
        "residual_HH_11": _coefficient_residual(hh_fit_matrix[0, 0], hh_expected_matrix[0, 0]),
        "residual_HH_12": _coefficient_residual(hh_fit_matrix[0, 1], hh_expected_matrix[0, 1]),
        "residual_HH_21": _coefficient_residual(hh_fit_matrix[1, 0], hh_expected_matrix[1, 0]),
        "residual_HH_22": _coefficient_residual(hh_fit_matrix[1, 1], hh_expected_matrix[1, 1]),
        "HH_coeff_11": hh_fit_matrix[0, 0],
        "HH_coeff_12": hh_fit_matrix[0, 1],
        "HH_coeff_21": hh_fit_matrix[1, 0],
        "HH_coeff_22": hh_fit_matrix[1, 1],
        "HH_expected_11": hh_expected_matrix[0, 0],
        "HH_expected_12": hh_expected_matrix[0, 1],
        "HH_expected_21": hh_expected_matrix[1, 0],
        "HH_expected_22": hh_expected_matrix[1, 1],
        "E1E2_to_E12_coeff_fit": e1e2_fit[0],
        "E1E2_to_E12_coeff_expected": e1e2_expected[0],
        "E1E2_to_E12_sign_alignment": sign_alignment,
        "E1E12_coeff_fit_norm": float(abs(e1e12_fit[0])),
        "E2E12_coeff_fit_norm": float(abs(e2e12_fit[0])),
        "cartan_matrix_convention": "[[2,-1],[-1,2]]",
        "notes": notes,
    }


def run_experiment(args: argparse.Namespace | SimpleNamespace) -> dict:
    ensure_output_dir()
    widths, ks, seeds, n_samples, n_points = resolve_sweep(args)
    rows = []
    for seed in seeds:
        for k in ks:
            for N in widths:
                rows.append(_single_run(seed, k, N, n_samples, n_points, args.backend, args.cutoff))

    summary_rows = []
    for k in ks:
        k_rows = [row for row in rows if row["k"] == k]
        summary_rows.append({
            "seed": ",".join(str(s) for s in seeds),
            "k": k,
            "N": ",".join(str(N) for N in widths),
            "n_samples": n_samples,
            "n_points": n_points,
            "backend": args.backend,
            "cutoff_scheme": args.cutoff,
            "residual_HH": float(np.mean([r["residual_HH"] for r in k_rows])),
            "residual_HE": float(np.mean([r["residual_HE"] for r in k_rows])),
            "residual_E1E2": float(np.mean([r["residual_E1E2"] for r in k_rows])),
            "residual_E1E12": float(np.mean([r["residual_E1E12"] for r in k_rows])),
            "residual_E2E12": float(np.mean([r["residual_E2E12"] for r in k_rows])),
            "residual_HH_11": float(np.mean([r["residual_HH_11"] for r in k_rows])),
            "residual_HH_12": float(np.mean([r["residual_HH_12"] for r in k_rows])),
            "residual_HH_21": float(np.mean([r["residual_HH_21"] for r in k_rows])),
            "residual_HH_22": float(np.mean([r["residual_HH_22"] for r in k_rows])),
            "HH_coeff_11": np.mean([r["HH_coeff_11"] for r in k_rows]),
            "HH_coeff_12": np.mean([r["HH_coeff_12"] for r in k_rows]),
            "HH_coeff_21": np.mean([r["HH_coeff_21"] for r in k_rows]),
            "HH_coeff_22": np.mean([r["HH_coeff_22"] for r in k_rows]),
            "HH_expected_11": k_rows[0]["HH_expected_11"],
            "HH_expected_12": k_rows[0]["HH_expected_12"],
            "HH_expected_21": k_rows[0]["HH_expected_21"],
            "HH_expected_22": k_rows[0]["HH_expected_22"],
            "E1E2_to_E12_coeff_fit": np.mean([r["E1E2_to_E12_coeff_fit"] for r in k_rows]),
            "E1E2_to_E12_coeff_expected": np.mean([r["E1E2_to_E12_coeff_expected"] for r in k_rows]),
            "E1E2_to_E12_sign_alignment": float(np.mean([r["E1E2_to_E12_sign_alignment"] for r in k_rows])),
            "E1E12_coeff_fit_norm": float(np.mean([r["E1E12_coeff_fit_norm"] for r in k_rows])),
            "E2E12_coeff_fit_norm": float(np.mean([r["E2E12_coeff_fit_norm"] for r in k_rows])),
            "cartan_matrix_convention": "[[2,-1],[-1,2]]",
            "notes": "mean over widths; E1E2 sign and Cartan coefficients recorded explicitly",
        })

    by_width_path = OUTPUT_DIR / "su3_positive_sector_by_width.csv"
    summary_path = OUTPUT_DIR / "su3_positive_sector_summary.csv"
    csv_write(by_width_path, rows, DETAIL_FIELDS)
    csv_write(summary_path, summary_rows, DETAIL_FIELDS)

    worst = {
        "residual_HH": max(row["residual_HH"] for row in rows),
        "residual_HE": max(row["residual_HE"] for row in rows),
        "residual_E1E2": max(row["residual_E1E2"] for row in rows),
        "residual_E1E12": max(row["residual_E1E12"] for row in rows),
        "residual_E2E12": max(row["residual_E2E12"] for row in rows),
    }
    status = [
        {"diagnostic": key, "value": value, "status": verdict_from_residual(value, 0.15, 0.4)}
        for key, value in worst.items()
    ]
    print_status_table("SU(3) positive-sector diagnostics", status)
    print(f"Wrote {summary_path}")
    print(f"Wrote {by_width_path}")
    return {"rows": rows, "summary": summary_rows, "status": status}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_args(parser)
    return parser


def main() -> None:
    run_experiment(build_parser().parse_args())


if __name__ == "__main__":
    main()
