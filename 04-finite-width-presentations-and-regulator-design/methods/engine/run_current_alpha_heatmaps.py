"""Complete only the JJ/TJ maps missing at the fixed TT-selected regulators.

The existing compiled fields, exact finite-index DAG and radial quadrature
are reused. Each worker shares one radial cache across all readouts at a
position. All inverse-width powers and same-parent coset terms are retained.
Only compressed population-error aggregates survive; position arrays are RAM.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
import gzip
import hashlib
import json
from pathlib import Path
import pickle
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parents[1]))
from wzw_progress import progress_run
from dag_engine import compile_dag, evaluate_dag
from figure_studio.tt_biphase import configuration, REGULATORS, sha
from radial_cache import CachedRadialEvaluator
from render_manuscript_tt_heatmaps import optimal_sets, compare
from run_tt_coset_pool_comparison import horner, log_rms
from run_tt_gaussian_relative_table import json_write

OUTPUT = ROOT/"current_alpha_heatmaps_20261021_v2"
TT = ROOT/"tt_manuscript_heatmaps_20261021_v1"
OBSERVABLES = ("J1J1", "J2J2", "J3J3", "TJ1", "TJ2", "TJ3")
MODELS = ("A23", "B23")
EPSILON_SOURCE = ROOT/"tt_gaussian_relative_optimum_20261020/results.json"


@lru_cache(maxsize=1)
def readouts():
    result = {}
    for model in MODELS:
        for observable in OBSERVABLES:
            spec = next(s for s in configuration()[0]["compiled"] if
                s["model"] == model and s["observable"] == observable and s["sharing"] == "shared")
            if sha(spec["path"]) != spec["sha256"]:
                raise ValueError("Frozen current/stress readout hash changed")
            compiled, factor = pickle.loads(Path(spec["path"]).read_bytes())
            if (compiled.sharing, compiled.ghost_convention, compiled.scalar_phases) != ("shared", "draft", "shared"):
                raise ValueError("Wrong joint neural law")
            result[model, observable] = (compile_dag(compiled), factor, not bool(compiled.expression))
    return result


def integrate_pair(job):
    regulator, epsilon, index, alpha = job
    pair = configuration()[1]["disk_primary"][index]
    values, arithmetic = {}, {}
    for oi, order in enumerate((24, 40)):
        radial = CachedRadialEvaluator(alpha, pair, ir=.01, uv=1000., epsilon=epsilon,
            regulator=regulator, order=order, max_cache_bytes=96*1024**2)
        for key, (graph, factor, zero) in readouts().items():
            if oi == 0:
                values[key] = np.zeros((2, len(graph.outputs), len(alpha)), complex)
                arithmetic[key] = np.zeros_like(values[key].real)
            if not zero:
                coefficient, detail = evaluate_dag(graph, radial)
                values[key][oi] = coefficient*factor
                arithmetic[key][oi] = detail["roundoff_indicator"]*abs(factor)
    if any(not np.isfinite(value).all() for value in values.values()):
        raise ArithmeticError("Nonfinite finite-width coefficient integral")
    return index, values, arithmetic


def summarize(values, arithmetic, observable, positions, alpha, widths):
    """The error metric uses the full complex correlator before averaging."""
    d = positions[:, 0]-positions[:, 1]
    scale = d**3 if observable.startswith("TJ") else d**2/1.5
    target = 0. if observable.startswith("TJ") else 1.
    low, high = values[0]*scale, values[1]*scale
    uncertainty = abs(high-low)+(arithmetic[0]+arithmetic[1])*abs(scale)
    error = np.zeros((len(alpha), len(widths)))
    sensitivity = np.zeros_like(error)
    for start in range(0, len(widths), 24):
        chosen = widths[start:start+24]
        mean = horner(high, chosen)
        indicator = abs(horner(uncertainty, chosen))
        with np.errstate(under="ignore"):
            error[:, start:start+24] = 10.**log_rms(mean-target)
            sensitivity[:, start:start+24] = 10.**log_rms(indicator)
    # Keep exact structural zeros exact, rather than inventing a plotting floor.
    structural_zero = not np.any(values)
    if not structural_zero:
        sensitivity += 128*np.finfo(float).eps*np.maximum(1., error)
    result = dict(E=error, numerical_sensitivity=sensitivity,
        valid=(sensitivity < .01*error) | ((error == 0.) & (sensitivity == 0.)),
        alpha=alpha, L=widths, **optimal_sets(error, sensitivity, alpha))
    gaussian_error = np.sqrt(np.mean(abs(high[0]-target)**2, axis=-1))
    report = dict(structural_zero=structural_zero, inverse_width_degree=len(high)-1,
        Gaussian_error_range=[float(gaussian_error.min()), float(gaussian_error.max())],
        Gaussian_alpha_spread=float(np.max(abs(high[0]-high[0, :1]))),
        maximum_scaled_coefficient_order_change=float(np.max(abs(high-low)/np.maximum(1., abs(high)))),
        maximum_relative_error_sensitivity=float(np.max(np.divide(sensitivity, error,
            out=np.zeros_like(error), where=error > 0.))),
        alpha_star_nominal_range=[float(alpha[np.where(result["exact_minimizer_mask"])[0]].min()),
                                  float(alpha[np.where(result["exact_minimizer_mask"])[0]].max())],
        resolved_unique_widths=int(result["unique_resolved"].sum()),
        exact_tie_widths=int((result["exact_minimizer_mask"].sum(axis=0) > 1).sum()),
        unresolved_widths=int(((result["unresolved_candidate_mask"].sum(axis=0) > 1)
            & (result["exact_minimizer_mask"].sum(axis=0) == 1)).sum()),
        boundary_minimum_widths=0 if structural_zero else int(result["exact_minimizer_mask"][[0, -1]].any(axis=0).sum()),
        minimum_error_first_last=result["minimum_error"][[0, -1]].tolist())
    return result, report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    with np.load(TT/"grids.npz") as archive:
        alpha, widths, positions = archive["alpha"], archive["L"], archive["positions"]
    if not np.array_equal(positions, configuration()[1]["disk_primary"]):
        raise ValueError("The exact 64-pair position bank changed")
    if args.smoke:
        alpha, widths, positions = np.array([-.5, 0., .5, 1.]), np.array([1, 16, 256]), positions[:2]
    eps = json.loads(EPSILON_SOURCE.read_text())
    protocol = dict(version=1, observables=list(OBSERVABLES), models=list(MODELS),
        visible_presentations={"A23": "W", "B23": "C"}, regulators=list(REGULATORS),
        epsilons={r: eps[r]["epsilon_B"] for r in REGULATORS}, epsilon_policy="Fixed TT matched minima; no retuning",
        momentum_bounds=[.01, 1000.], alpha=alpha.tolist(), L=widths.tolist(), positions=len(positions),
        position_source=str(TT/"grids.npz"), position_source_sha256=sha(TT/"grids.npz"),
        law="shared W and scalar phases; draft asymmetric ghosts; unchanged actual same-parent coset stress",
        metric_JJ="sqrt(mean(abs((z-w)^2*mu_JaJa/1.5-1)^2))",
        metric_TJ="sqrt(mean(abs((z-w)^3*mu_TJa)^2)); absolute dimensionless since continuum target=0",
        quadrature_orders=[24, 40], smoke_only=args.smoke,
        compiled=[s for s in configuration()[0]["compiled"] if s["observable"] in OBSERVABLES and s["sharing"] == "shared"],
        numerical_source_hashes={str(p): sha(p) for p in [Path(__file__), ROOT/"dag_engine.py",
            ROOT/"shared_coefficients.py", ROOT/"radial_cache.py", ROOT.parent/"spectral.py",
            ROOT/"render_manuscript_tt_heatmaps.py"]})
    protocol_hash = hashlib.sha256(json.dumps(protocol, sort_keys=True).encode()).hexdigest()
    protocol["protocol_sha256"] = protocol_hash
    previous = output/"protocol.json"
    if previous.exists() and json.loads(previous.read_text())["protocol_sha256"] != protocol_hash:
        raise ValueError("Output protocol differs: choose a new output directory")
    json_write(previous, protocol)
    (output/"source_at_compute.py").write_bytes(Path(__file__).read_bytes())
    np.savez_compressed(output/"grids.npz", alpha=alpha, L=widths, positions=positions)
    started = time.perf_counter()
    summaries = {}
    with progress_run("JJ/TJ alpha optimum heatmaps", "Only missing matched-epsilon finite correlators; original 64-pair bank") as progress:
        for regulator in REGULATORS:
            report_path = output/f"summary_{regulator}.json"
            if report_path.exists():
                summaries[regulator] = json.loads(report_path.read_text())
                continue
            value_bank, arithmetic_bank = {}, {}
            for key, (graph, _, _) in readouts().items():
                shape = (2, len(graph.outputs), len(alpha), len(positions))
                value_bank[key] = np.zeros(shape, complex)
                arithmetic_bank[key] = np.zeros(shape, float)
            jobs = [(regulator, eps[regulator]["epsilon_B"], i, alpha) for i in range(len(positions))]
            with progress.task("Integrate missing JJ/TJ: "+regulator, total=len(jobs), unit="positions") as task:
                with ProcessPoolExecutor(max_workers=args.workers) as pool:
                    futures = [pool.submit(integrate_pair, job) for job in jobs]
                    for future in as_completed(futures):
                        index, values, arithmetic = future.result()
                        for key in values:
                            value_bank[key][..., index] = values[key]
                            arithmetic_bank[key][..., index] = arithmetic[key]
                        task.advance()
            report = dict(panels={}, comparisons={}, aliases={}, protocol_sha256=protocol_hash)
            aggregated = {}
            with progress.task("Aggregate correct complex RMS: "+regulator, total=12, unit="panels") as task:
                for mi, model in enumerate(MODELS):
                    for observable in OBSERVABLES:
                        key = model, observable
                        result, detail = summarize(value_bank[key], arithmetic_bank[key], observable, positions, alpha, widths)
                        name = ("W" if mi == 0 else "C")+"_"+observable
                        detail["file"] = name+"_"+regulator+".npz"
                        # Deduplicate only after independently evaluating both
                        # current components and checking every coefficient.
                        first = model, "J1J1"
                        if observable == "J2J2" and np.array_equal(value_bank[key], value_bank[first]) and np.array_equal(arithmetic_bank[key], arithmetic_bank[first]):
                            source_name = ("W" if mi == 0 else "C")+"_J1J1"
                            detail["file"] = report["panels"][source_name]["file"]
                            report["aliases"][name] = dict(source=source_name, reason="Both independently evaluated coefficient and sensitivity arrays agree bitwise")
                        else:
                            np.savez_compressed(output/detail["file"], **result)
                        report["panels"][name] = detail
                        aggregated[key] = result
                        task.advance()
                for observable in OBSERVABLES:
                    _, _, comparison = compare(aggregated["A23", observable], aggregated["B23", observable])
                    report["comparisons"][observable] = comparison
            if not args.smoke:
                with gzip.open(ROOT/"current_gaussian_epsilon_optimum_20261021/results.json.gz", "rt") as stream:
                    gaussian = json.load(stream)[regulator]["errors_at_previous_TT_epsilon"]["rms"]
                checks = []
                for mi, model in enumerate(MODELS):
                    for oi, observable in enumerate(OBSERVABLES):
                        panel = report["panels"][("W" if mi == 0 else "C")+"_"+observable]
                        change = max(abs(x-gaussian[mi][oi]) for x in panel["Gaussian_error_range"])
                        checks.append(change)
                report["maximum_Gaussian_RMS_regression_change"] = max(checks)
                if max(checks) > 1e-6:
                    raise ArithmeticError("Gaussian current-table regression failed")
            json_write(report_path, report)
            summaries[regulator] = report
        json_write(output/"results.json", summaries)
    json_write(output/"status.json", dict(completed=True, seconds=time.perf_counter()-started,
        smoke_only=args.smoke, per_position_arrays_retained=False))
    print(json.dumps(dict(output=str(output), seconds=time.perf_counter()-started)))


if __name__ == "__main__":
    main()
