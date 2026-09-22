"""Independent coefficient checks, including selected 60-digit finite integrals."""
from __future__ import annotations
import argparse
import hashlib
import json
import pickle
import time
from functools import lru_cache
from pathlib import Path

import mpmath as mp
import numpy as np

from coefficient_engine import HERE, SOURCE, DEGREE_COUNT, sha256
from direct_wzw_progress import progress_run


def record_location(pair, rep, key, position, alpha_index, degree, alpha, value):
    return {"pair": pair, "representation": rep, "component": key,
            "position_index": int(position), "alpha_index": int(alpha_index),
            "alpha": float(alpha), "degree": int(degree), "value": float(value)}


def high_precision_coefficient(recipe, degree, alpha, positions, law, digits=60):
    """Independent adaptive mpmath quadrature; exact rational recipe weights."""
    mp.mp.dps = digits
    a = mp.mpf(float(alpha))
    ir, uv, eps, p0 = (mp.mpf(float(law[k])) for k in ("ir", "uv", "eps", "p0"))
    normalization = eps ** (-2 * a) * mp.gammainc(2 * a, eps * ir, eps * uv) / p0 ** (2 * a)
    # More intervals are supplied than needed to resolve the inherited largest
    # Bessel frequency. mpmath adapts its Gauss rule independently inside each.
    breaks = [ir] + [mp.mpf(x) for x in (.1, .3, 1, 2, 4, 6, 8, 12, 16, 20) if ir < x < uv] + [uv]

    @lru_cache(None)
    def radial(r, n, wave):
        # Match the frozen binary coordinates and its complex linear form;
        # all subsequent radius, phase, powers and integrals use 60 digits.
        z = sum(w * complex(*point) for w, point in zip(wave, positions))
        zz = mp.mpc(z.real, z.imag)
        radius, angle = abs(zz), mp.arg(zz)
        exponent = mp.mpf(n) - 2 * a * (r - 1)
        if radius == 0 and n > 0:
            return mp.mpc(0)
        prefactor = normalization ** (r - 1) * p0 ** (2 * a * (r - 1)) * mp.exp(-1j * n * angle)
        if radius == 0:
            integral = eps ** (-exponent) * mp.gammainc(exponent, eps * ir, eps * uv)
        else:
            def integrand(p):
                return mp.exp(-eps * p) * p ** (exponent - 1) * mp.besselj(n, 2 * radius * p)
            integral = mp.quad(integrand, breaks, method="gauss-legendre")
        return prefactor * integral

    terms = []
    for (j, factors), (real, imag) in recipe.items():
        if j != degree:
            continue
        coefficient = mp.mpc(mp.mpf(real.numerator) / real.denominator,
                             mp.mpf(imag.numerator) / imag.denominator)
        terms.append(coefficient * mp.fprod(radial(*factor) for factor in factors))
    answer = mp.fsum(terms)
    return answer, radial.cache_info().currsize


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--coefficients", type=Path, default=HERE / "coefficients")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    started, cpu = time.perf_counter(), time.process_time()
    metadata = json.loads((args.coefficients / "metadata.json").read_text(encoding="utf-8"))
    with (SOURCE / "recipes.pkl").open("rb") as stream:
        recipes = pickle.load(stream)
    saved = np.load(SOURCE / "coefficients.npz")
    result = {"nominal_grid": 301, "coefficient_folder": str(args.coefficients.relative_to(HERE)),
              "precision_digits": 60, "error_indicator_is_rigorous": False,
              "degree_statistics": [], "source_sha256": {"precision_checks.py": sha256(__file__),
                    "coefficients/metadata.json": sha256(args.coefficients / "metadata.json")}}
    statistics = [{name: {"value": -1.0} for name in ("absolute_24_32", "scaled_24_32", "absolute_32_40", "scaled_32_40", "condition_ratio")}
                  for _ in range(DEGREE_COUNT)]
    saved_overlap = {"value": -1.0}
    candidates = []
    checks = {"all_shapes_correct": True, "all_exact_recipe_zeros_are_bitwise_zero": True,
              "all_coordinates_unique_and_zero_included": True, "identity_coefficients_bitwise_equal": True}
    with progress_run("Dense coefficient precision checks", "Saved-node overlap, exact zeros and selected independent 60-digit finite-annulus integrals") as run:
        result["relay_connected"] = run.wait_connected(timeout=10)
        with run.task("Coefficient comparisons", total=len(metadata["pairs"]), unit="pairs") as task:
            for pair in metadata["pairs"]:
                label, keys = pair["pair"], pair["component_keys"]
                data = np.load(args.coefficients / f"{label}.npz")
                alpha = data["alpha"]
                checks["all_coordinates_unique_and_zero_included"] &= len(np.unique(alpha)) == 301 and 0 in alpha
                old_index, new_index = [], []
                for old, value in enumerate(saved["alpha"]):
                    matches = np.flatnonzero(np.isclose(alpha, value, rtol=0, atol=2e-14))
                    if len(matches):
                        old_index.append(old); new_index.append(int(matches[0]))
                result["saved_overlap_alpha_count"] = len(new_index)
                for rep in ("A", "B"):
                    c, absolute = data[f"coeff_{rep}"], data[f"absolute_term_sum_{rep}"]
                    checks["all_shapes_correct"] &= c.shape == (2, len(keys), 301, 5)
                    zero = data[f"exact_zero_{rep}"]
                    for i, key in enumerate(keys):
                        expected = np.asarray([not any(j == degree for j, _ in recipes[label][rep][key]) for degree in range(5)])
                        checks["all_exact_recipe_zeros_are_bitwise_zero"] &= np.array_equal(zero[i], expected) and bool(np.all(c[:, i, :, expected] == 0))
                    cond = np.divide(absolute, np.abs(c), out=np.zeros_like(absolute), where=np.abs(c) > 0)
                    delta24 = data[f"quadrature_delta_24_32_{rep}"]
                    delta40 = data[f"quadrature_delta_32_40_halfstep_{rep}"]
                    normalized = np.maximum(1.0, np.abs(c))
                    quantities = {"absolute_24_32": delta24, "scaled_24_32": delta24 / normalized,
                                  "absolute_32_40": delta40, "scaled_32_40": delta40 / normalized,
                                  "condition_ratio": cond}
                    for degree in range(5):
                        for name, values in quantities.items():
                            p, i, al = np.unravel_index(np.argmax(values[..., degree]), values[..., degree].shape)
                            value = values[p, i, al, degree]
                            record = record_location(label, rep, keys[i], p, al, degree, alpha[al], value)
                            if value > statistics[degree][name]["value"]:
                                statistics[degree][name] = record
                    old = saved[f"{label}_{rep}"][:, :, old_index, :]
                    new = c[:, :, new_index, :]
                    difference = np.abs(new - old) / np.maximum(1.0, np.abs(new))
                    p, i, al, degree = np.unravel_index(np.argmax(difference), difference.shape)
                    if difference[p, i, al, degree] > saved_overlap["value"]:
                        saved_overlap = record_location(label, rep, keys[i], p, new_index[al], degree, alpha[new_index[al]], difference[p, i, al, degree])
                    if label == "N3_k4" and rep == "B":
                        for component, degree, alpha_index in (("TEF", 1, 0), ("connected_HHHH_5", 1, 150)):
                            i = keys.index(component)
                            candidates.append(record_location(label, rep, component, 0, alpha_index, degree,
                                                              alpha[alpha_index], cond[0, i, alpha_index, degree]))
                if label.endswith("_k1"):
                    checks["identity_coefficients_bitwise_equal"] &= np.array_equal(data["coeff_A"], data["coeff_B"])
                task.advance()
        candidates = [statistics[1]["condition_ratio"], statistics[2]["condition_ratio"], statistics[3]["condition_ratio"]] + candidates
        result["degree_statistics"] = statistics
        result["saved61_overlap_max_scaled_difference"] = saved_overlap
        result["checks"] = {key: bool(value) for key, value in checks.items()}
        if not all(checks.values()):
            raise AssertionError(checks)
        result["high_precision_checks"] = []
        with run.task("Independent 60-digit coefficients", total=len(candidates), unit="coefficients") as task:
            for candidate in candidates:
                begin = time.perf_counter()
                pair = next(p for p in metadata["pairs"] if p["pair"] == candidate["pair"])
                data = np.load(args.coefficients / f"{candidate['pair']}.npz")
                index = (candidate["position_index"], pair["component_keys"].index(candidate["component"]), candidate["alpha_index"], candidate["degree"])
                value, radial_count = high_precision_coefficient(recipes[candidate["pair"]][candidate["representation"]][candidate["component"]], candidate["degree"], candidate["alpha"],
                                  metadata["positions"][candidate["position_index"]], metadata["law"])
                nominal = complex(data[f"coeff_{candidate['representation']}"][index])
                error = float(data[f"coeff_error_{candidate['representation']}"][index])
                difference = float(abs(value - nominal))
                row = {**candidate, "nominal_real": nominal.real, "nominal_imag": nominal.imag,
                       "mp_real": mp.nstr(value.real, 60), "mp_imag": mp.nstr(value.imag, 60),
                       "absolute_difference": difference, "scaled_difference": float(abs(value - nominal) / max(mp.mpf(1), abs(value))),
                       "stored_error_indicator": error, "within_error_indicator": difference <= error,
                       "distinct_radial_integrals": radial_count, "wall_seconds": time.perf_counter() - begin}
                result["high_precision_checks"].append(row)
                print(candidate["pair"], candidate["representation"], candidate["component"], "degree", candidate["degree"], "alpha", candidate["alpha"], "scaled error", row["scaled_difference"], "within indicator", row["within_error_indicator"], flush=True)
                task.advance()
    result["relay_flush_ok"] = run.flush_ok
    result["cpu_seconds"] = time.process_time() - cpu
    result["wall_seconds"] = time.perf_counter() - started
    result["all_selected_high_precision_checks_within_stored_indicator"] = all(row["within_error_indicator"] for row in result["high_precision_checks"])
    result["status"] = "passed" if result["all_selected_high_precision_checks_within_stored_indicator"] else "precision_indicator_needs_review"
    (args.output / "results.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    manifest = {str(path.relative_to(HERE)): sha256(path) for path in sorted(args.coefficients.iterdir()) if path.is_file()}
    manifest.update({"coefficient_engine.py": sha256(HERE / "coefficient_engine.py"), "precision_checks.py": sha256(__file__)})
    (args.output / "coefficient_sha256.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": result["status"], "wall_seconds": result["wall_seconds"], "relay_connected": result["relay_connected"], "relay_flush_ok": run.flush_ok}), flush=True)


if __name__ == "__main__":
    main()
