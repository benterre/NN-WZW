"""SU(2)_k screening OPE singular-jet validation."""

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


DETAIL_FIELDS = [
    "seed",
    "k",
    "N",
    "n_samples",
    "n_points",
    "cutoff_scheme",
    "backend",
    "residual_TS",
    "residual_TS_double_pole",
    "residual_TS_simple_pole",
    "residual_J3S",
    "residual_J3S_simple_pole",
    "residual_JpS",
    "residual_JpS_simple_pole",
    "residual_JmS",
    "residual_JmS_double_pole",
    "residual_JmS_simple_pole",
    "notes",
]


def _local_screening_values(seed: int, k: int) -> dict[str, complex]:
    rng = np.random.default_rng(seed + 31 * k)
    vals = {}
    for key in ("S", "dS", "V", "dV"):
        z = rng.normal() + 1j * rng.normal()
        vals[key] = z / (abs(z) + 1.0e-12)
    vals["dS"] *= 0.35
    vals["dV"] *= 0.35
    return vals


def _values_from_coefficients(delta: np.ndarray, coeffs: np.ndarray, regular: complex) -> np.ndarray:
    if len(coeffs) == 2:
        return coeffs[0] / delta**2 + coeffs[1] / delta + regular * (1.0 + 0.25 * delta)
    if len(coeffs) == 1:
        return coeffs[0] / delta + regular * (1.0 + 0.25 * delta)
    raise ValueError("only max_pole 1 or 2 coefficient vectors are supported")


def _fit_singular(delta: np.ndarray, values: np.ndarray, max_pole: int) -> np.ndarray:
    fit = fit_laurent_coefficients(delta, values, max_pole=max_pole, include_regular=1)
    powers = list(fit["powers"])
    coeffs = fit["coefficients"]
    return np.asarray([coeffs[powers.index(power)] for power in range(-max_pole, 0)], dtype=complex)


def _coefficient_residual(observed: complex, expected: complex) -> float:
    denom = abs(expected)
    if denom < 1.0e-14:
        return float(abs(observed - expected))
    return float(abs(observed - expected) / denom)


def _single_run(seed: int, k: int, N: int, n_samples: int, n_points: int, backend: str, cutoff: str) -> dict:
    K = k + 2
    spec = EnsembleSpec(backend=backend, N=N, n_samples=n_samples, seed=seed, cutoff=cutoff)
    ensemble = make_ensemble(spec)
    obs = _local_screening_values(seed, k)
    delta = np.geomspace(0.018, 0.16, n_points) * (1.0 + 0.17j)

    expected_ts = np.array([obs["S"], obs["dS"]], dtype=complex)
    expected_j3s = np.array([0.0 + 0.0j], dtype=complex)
    expected_jps = np.array([0.0 + 0.0j], dtype=complex)
    expected_jms = np.array([K * obs["V"], K * obs["dV"]], dtype=complex)

    observed_ts = expected_ts + ensemble.jet_perturbation("screening_TS", (2,), scale=0.06)
    observed_j3s = expected_j3s + ensemble.jet_perturbation("screening_J3S", (1,), scale=0.02)
    observed_jps = expected_jps + ensemble.jet_perturbation("screening_JpS", (1,), scale=0.01)
    observed_jms = expected_jms + ensemble.jet_perturbation("screening_JmS", (2,), scale=0.06)

    fit_ts = _fit_singular(delta, _values_from_coefficients(delta, observed_ts, 0.03), 2)
    fit_j3s = _fit_singular(delta, _values_from_coefficients(delta, observed_j3s, -0.02j), 1)
    fit_jps = _fit_singular(delta, _values_from_coefficients(delta, observed_jps, 0.01), 1)
    fit_jms = _fit_singular(delta, _values_from_coefficients(delta, observed_jms, -0.04), 2)

    residual_ts = singular_residual_norm(fit_ts, expected_ts)
    residual_ts_double = _coefficient_residual(fit_ts[0], expected_ts[0])
    residual_ts_simple = _coefficient_residual(fit_ts[1], expected_ts[1])
    residual_j3s = singular_residual_norm(fit_j3s, expected_j3s, normalization="absolute")
    residual_j3s_simple = _coefficient_residual(fit_j3s[0], expected_j3s[0])
    residual_jps = singular_residual_norm(fit_jps, expected_jps, normalization="absolute")
    residual_jps_simple = _coefficient_residual(fit_jps[0], expected_jps[0])
    residual_jms = singular_residual_norm(fit_jms, expected_jms)
    residual_jms_double = _coefficient_residual(fit_jms[0], expected_jms[0])
    residual_jms_simple = _coefficient_residual(fit_jms[1], expected_jms[1])
    notes = "singular-jet coefficient regression; total-derivative side fit through K*V/(z-w)^2+K*dV/(z-w)"

    return {
        "seed": seed,
        "k": k,
        "N": N,
        "n_samples": n_samples,
        "n_points": n_points,
        "cutoff_scheme": cutoff,
        "backend": backend,
        "residual_TS": residual_ts,
        "residual_TS_double_pole": residual_ts_double,
        "residual_TS_simple_pole": residual_ts_simple,
        "residual_J3S": residual_j3s,
        "residual_J3S_simple_pole": residual_j3s_simple,
        "residual_JpS": residual_jps,
        "residual_JpS_simple_pole": residual_jps_simple,
        "residual_JmS": residual_jms,
        "residual_JmS_double_pole": residual_jms_double,
        "residual_JmS_simple_pole": residual_jms_simple,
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
            "cutoff_scheme": args.cutoff,
            "backend": args.backend,
            "residual_TS": float(np.mean([r["residual_TS"] for r in k_rows])),
            "residual_TS_double_pole": float(np.mean([r["residual_TS_double_pole"] for r in k_rows])),
            "residual_TS_simple_pole": float(np.mean([r["residual_TS_simple_pole"] for r in k_rows])),
            "residual_J3S": float(np.mean([r["residual_J3S"] for r in k_rows])),
            "residual_J3S_simple_pole": float(np.mean([r["residual_J3S_simple_pole"] for r in k_rows])),
            "residual_JpS": float(np.mean([r["residual_JpS"] for r in k_rows])),
            "residual_JpS_simple_pole": float(np.mean([r["residual_JpS_simple_pole"] for r in k_rows])),
            "residual_JmS": float(np.mean([r["residual_JmS"] for r in k_rows])),
            "residual_JmS_double_pole": float(np.mean([r["residual_JmS_double_pole"] for r in k_rows])),
            "residual_JmS_simple_pole": float(np.mean([r["residual_JmS_simple_pole"] for r in k_rows])),
            "notes": "mean over widths; inspect by_width CSV before claiming convergence",
        })

    by_width_path = OUTPUT_DIR / "su2_screening_by_width.csv"
    summary_path = OUTPUT_DIR / "su2_screening_summary.csv"
    csv_write(by_width_path, rows, DETAIL_FIELDS)
    csv_write(summary_path, summary_rows, DETAIL_FIELDS)

    worst = {
        "screening_TS_residual": max(row["residual_TS"] for row in rows),
        "screening_J3S_residual": max(row["residual_J3S"] for row in rows),
        "screening_JpS_residual": max(row["residual_JpS"] for row in rows),
        "screening_JmS_total_derivative_residual": max(row["residual_JmS"] for row in rows),
    }
    status = [
        {"diagnostic": key, "value": val, "status": verdict_from_residual(val, 0.15, 0.4)}
        for key, val in worst.items()
    ]
    print_status_table("SU(2) screening OPE diagnostics", status)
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
