"""Dense finite-annulus coefficients from the frozen exact rational recipes.

CPU only. Every alpha is integrated independently; radial factors and their
products are shared across pairs. No widths are integrated or interpolated.
The discrepancy-based error indicator is empirical, not an interval bound.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
MULTIRANK = HERE.parent
ALPHA_SOURCE = HERE.parents[1] / "alpha_finite_width"
ROOT = HERE.parents[3]
sys.path.insert(0, str(ALPHA_SOURCE))
sys.path.insert(0, str(ROOT))
from alpha_law import Law
from coefficients import Engine
from direct_wzw_progress import progress_run

SOURCE = MULTIRANK / "algebra" / "results"
DEGREE_COUNT = 5


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def alpha_grid(q=301):
    if q < 3 or q % 2 != 1:
        raise ValueError("Use an odd grid size >=3 so alpha zero is evaluated exactly")
    values = np.linspace(-2.0, 2.0, q)
    values[q // 2] = 0.0
    assert len(np.unique(values)) == q and 0.0 in values
    return values


def compensated_expression(recipe, products, q):
    """Kahan summation of complex terms; rational recipe zeros are retained."""
    total = np.zeros((q, DEGREE_COUNT), dtype=complex)
    correction = np.zeros_like(total)
    absolute = np.zeros_like(total.real)
    zero = np.ones(DEGREE_COUNT, dtype=bool)
    for (degree, factors), rational in recipe.items():
        if degree >= DEGREE_COUNT:
            raise ValueError("Frozen recipe degree exceeds saved coefficient axis")
        coefficient = float(rational[0]) + 1j * float(rational[1])
        term = coefficient * products[factors]
        y = term - correction[:, degree]
        updated = total[:, degree] + y
        correction[:, degree] = (updated - total[:, degree]) - y
        total[:, degree] = updated
        absolute[:, degree] += np.abs(term)
        zero[degree] = False
    return total, absolute, zero


def integration_pass(law, alphas, positions, recipes, order, step, run):
    factors = sorted({factor for recipe in recipes for _, fs in recipe for factor in fs})
    products = sorted({fs for recipe in recipes for _, fs in recipe})
    values = []
    node_counts = []
    with run.task(f"Radial integrals order {order}", total=len(positions) * len(factors), unit="integrals") as task:
        for points in positions:
            engine = Engine(law, alphas, points, order=order)
            if step != 0.35:
                engine.p, engine.w = law.quadrature(order=order, step=step)
                engine.logs = np.log(engine.p / law.p0)
            node_counts.append(len(engine.p))
            for factor in factors:
                engine.radial(*factor)
                task.advance()
            cached = {}
            for fs in products:
                value = np.ones(len(alphas), dtype=complex)
                for factor in fs:
                    value *= engine.radials[factor]
                cached[fs] = value
            values.append(cached)
    return values, {"order": order, "maximum_interval_length": step,
                    "node_counts": node_counts, "distinct_radials": len(factors),
                    "distinct_products": len(products)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--pairs", default="all", help="Comma-separated labels, e.g. N2_k3,N3_k4")
    parser.add_argument("--q", type=int, default=301)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    started_wall, started_cpu = time.perf_counter(), time.process_time()
    with (SOURCE / "recipes.pkl").open("rb") as stream:
        all_banks = pickle.load(stream)
    if args.pairs == "all":
        banks = all_banks
    else:
        banks = {label: all_banks[label] for label in args.pairs.split(",")}
    inherited = json.loads((SOURCE / "metadata.json").read_text(encoding="utf-8"))
    positions = [np.asarray([complex(*z) for z in points]) for points in inherited["positions"]]
    law = Law(**inherited["law"])
    alphas = alpha_grid(args.q)
    recipes = [recipe for bank in banks.values() for representation in bank.values()
               for recipe in representation.values()]
    source_paths = [SOURCE / "recipes.pkl", SOURCE / "registry.json", SOURCE / "metadata.json",
                    SOURCE / "coefficients.npz", ALPHA_SOURCE / "coefficients.py",
                    ALPHA_SOURCE / "alpha_law.py", Path(__file__)]
    source_hashes = {str(path.relative_to(ROOT)): sha256(path) for path in source_paths}
    metadata = {
        "schema": "dense_exact_recipe_coefficients_v1", "alpha_count": len(alphas),
        "alpha_domain": [-2.0, 2.0], "previous_alpha_domain": [-1.0, 2.0],
        "alpha_interpolation": False, "law": inherited["law"],
        "positions": inherited["positions"], "coefficient_axis": "[position, component, alpha, inverse_width_power]",
        "degree_count": DEGREE_COUNT, "reference": "own Gaussian-elementary expectation at identical finite regulator",
        "pool_law": "canonical independent scalar and ghost frequency pools",
        "parent_stress": "frozen baseline parent-minus-denominator coset stress",
        "error_indicator": "max(abs(order32-order24),abs(order40_halfstep-order32)) + 16*machine_epsilon*absolute_term_sum_order32; empirical, not certified",
        "exact_zero": "absence of a degree from exact rational recipe; no numerical threshold used",
        "source_sha256": source_hashes,
    }
    with progress_run("Dense multirank alpha coefficients", "301 independently integrated alpha nodes; shared finite-annulus radial products") as run:
        metadata["relay_connected"] = run.wait_connected(timeout=10)
        coarse, coarse_info = integration_pass(law, alphas, positions, recipes, 24, 0.35, run)
        nominal, nominal_info = integration_pass(law, alphas, positions, recipes, 32, 0.35, run)
        check, check_info = integration_pass(law, alphas, positions, recipes, 40, 0.175, run)
        metadata["quadratures"] = [coarse_info, nominal_info, check_info]
        pair_reports = []
        with run.task("Exact pair coefficient assembly", total=len(banks), unit="pairs") as task:
            for label, bank in banks.items():
                keys = list(bank["A"])
                if keys != list(bank["B"]):
                    raise ValueError(f"Mismatched frozen component order for {label}")
                arrays = {"alpha": alphas}
                diagnostics = {}
                for rep in ("A", "B"):
                    shape = (len(positions), len(keys), len(alphas), DEGREE_COUNT)
                    coeff = np.zeros(shape, dtype=complex)
                    coarse_delta = np.zeros(shape, dtype=float)
                    check_delta = np.zeros(shape, dtype=float)
                    absolute = np.zeros(shape, dtype=float)
                    zero = np.ones((len(keys), DEGREE_COUNT), dtype=bool)
                    for p in range(len(positions)):
                        for i, key in enumerate(keys):
                            value, term_sum, zero[i] = compensated_expression(bank[rep][key], nominal[p], len(alphas))
                            lower = compensated_expression(bank[rep][key], coarse[p], len(alphas))[0]
                            higher = compensated_expression(bank[rep][key], check[p], len(alphas))[0]
                            coeff[p, i] = value
                            absolute[p, i] = term_sum
                            coarse_delta[p, i] = np.abs(value - lower)
                            check_delta[p, i] = np.abs(higher - value)
                    roundoff = 16 * np.finfo(float).eps * absolute
                    error = np.maximum(coarse_delta, check_delta) + roundoff
                    for name, value in (("coeff", coeff), ("coeff_error", error),
                                        ("absolute_term_sum", absolute), ("exact_zero", zero),
                                        ("quadrature_delta_24_32", coarse_delta),
                                        ("quadrature_delta_32_40_halfstep", check_delta)):
                        arrays[f"{name}_{rep}"] = value
                    scale = np.maximum(1.0, np.abs(coeff))
                    diagnostics[rep] = {
                        "max_scaled_24_32_difference": float(np.max(coarse_delta / scale)),
                        "max_scaled_32_40_halfstep_difference": float(np.max(check_delta / scale)),
                        "max_scaled_error_indicator": float(np.max(error / scale)),
                        "exact_zero_bias_components": [key for i, key in enumerate(keys) if np.all(zero[i, 1:])],
                        "all_numerical_values_finite": bool(np.all(np.isfinite(coeff)) and np.all(np.isfinite(error))),
                    }
                if not all(x["all_numerical_values_finite"] for x in diagnostics.values()):
                    raise ArithmeticError(f"Nonfinite coefficient found for {label}")
                np.savez_compressed(args.output / f"{label}.npz", **arrays)
                pair_report = {"pair": label, "component_keys": keys, "positions": inherited["positions"],
                               "law": inherited["law"], "alpha_count": len(alphas),
                               "array_shape": list(arrays["coeff_A"].shape), "diagnostics": diagnostics,
                               "source_sha256": source_hashes}
                (args.output / f"{label}.json").write_text(json.dumps(pair_report, indent=2) + "\n", encoding="utf-8")
                pair_reports.append(pair_report)
                print(label, "components", len(keys), "alphas", len(alphas), "max scaled error",
                      max(x["max_scaled_error_indicator"] for x in diagnostics.values()), flush=True)
                task.advance()
    metadata["relay_flush_ok"] = run.flush_ok
    metadata["shutdown_timeout_seconds"] = run.shutdown_timeout_used
    metadata["wall_seconds"] = time.perf_counter() - started_wall
    metadata["cpu_seconds"] = time.process_time() - started_cpu
    metadata["pairs"] = pair_reports
    metadata["status"] = "complete"
    (args.output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": metadata["status"], "pairs": len(banks), "q": len(alphas),
                      "cpu_seconds": metadata["cpu_seconds"], "wall_seconds": metadata["wall_seconds"],
                      "relay_connected": metadata["relay_connected"], "relay_flush_ok": run.flush_ok}), flush=True)


if __name__ == "__main__":
    main()
