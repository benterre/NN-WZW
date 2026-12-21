"""Finite-width TT of the two direct models, at the saved optimal regulators.

Reuses the existing field readouts, finite-index graphs and radial integrator.
Only position-averaged coefficient summaries are stored, compressed. The 64
per-position arrays are temporary. No epsilon is retuned at finite width.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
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
from dag_engine import evaluate_dag
from figure_studio.tt_biphase import configuration, REGULATORS, sha
from full_rank_moments import frequency_graph
from grid_tools import alpha_grid, width_grid
from radial_cache import CachedRadialEvaluator
from run_tt_gaussian_relative_table import json_write

OUTPUT = ROOT / "tt_pool_comparison_A23_A24_20261020"
MODELS = ("A23", "A24")
MODES = ("shared", "independent-pairs")
EPSILON_FILES = {
    "A23": ROOT / "tt_gaussian_relative_optimum_20261020/results.json",
    "A24": ROOT / "tt_gaussian_relative_optimum_P24_20261020/results.json",
}
TT_KEY = hashlib.sha256(repr(("T", "T")).encode()).hexdigest()


@lru_cache(maxsize=4)
def readout(model, mode):
    directory = ROOT / "full_rank_compiled_direct_v1"
    path = directory / model / mode / (TT_KEY + ".pkl")
    metadata = json.loads(path.with_suffix(".json").read_text())
    if sha(path) != metadata["sha256"]:
        raise ValueError("Frozen TT readout has changed")
    record = pickle.loads(path.read_bytes())
    if (record["model"], record["mode"], tuple(record["pattern"])) != (model, mode, ("T", "T")):
        raise ValueError("Wrong compiled observable")
    graph = frequency_graph(record["observable"])
    return graph, record["factor"]


def epsilon_for(model, regulator):
    return json.loads(EPSILON_FILES[model].read_text())[regulator]["epsilon_B"]


def target(model, pairs):
    z, w = np.asarray(pairs).T
    return (.9 if model == "A23" else 1.) / (z-w)**4


def integrate_pair(job):
    """All exact inverse-width powers; phase-only terms follow existing pruning."""
    model, regulator, index, alpha, orders = job
    pair = configuration()[1]["disk_primary"][index]
    coefficients = np.zeros((2, 2, 2, len(alpha)), dtype=complex)
    arithmetic = np.zeros_like(coefficients.real)
    for oi, order in enumerate(orders):
        evaluator = CachedRadialEvaluator(alpha, pair, ir=.01, uv=1000.,
            epsilon=epsilon_for(model, regulator), regulator=regulator, order=order,
            max_cache_bytes=96*1024**2)
        for mi, mode in enumerate(MODES):
            graph, factor = readout(model, mode)
            values, detail = evaluate_dag(graph, evaluator)
            if len(values) != 2:
                raise ValueError("Existing direct TT polynomial no longer has degree one")
            coefficients[oi, mi] = values * factor
            arithmetic[oi, mi] = detail["roundoff_indicator"] * abs(factor)
    if not np.isfinite(coefficients).all():
        raise FloatingPointError("Nonfinite finite-width TT integral")
    return model, regulator, index, coefficients, arithmetic


def summarize(coefficients, arithmetic, model, regulator, alpha, widths, count):
    """Average complex values first; RMS uses full per-position residuals.

    Store only degree-first coefficients of the averaged Q and mean-square
    error polynomials. All pixels are actually evaluated before reduction.
    Integration sensitivity combines the two orders and propagated arithmetic.
    """
    reference = target(model, configuration()[1]["disk_primary"][:count])
    low, high = coefficients[0] / reference, coefficients[1] / reference
    uncertainty = abs(high-low) + (arithmetic[0]+arithmetic[1])/abs(reference)
    mean_c = np.mean(high, axis=-1)
    delta = high.copy()
    delta[:, 0] -= 1
    mse_c = np.empty((2, 3, len(alpha)))
    mse_c[:, 0] = np.mean(abs(delta[:, 0])**2, axis=-1)
    mse_c[:, 1] = 2*np.mean((delta[:, 0]*delta[:, 1].conjugate()).real, axis=-1)
    mse_c[:, 2] = np.mean(abs(delta[:, 1])**2, axis=-1)

    # Preserve cross terms. Never replace the complex population average by
    # a real projection in the comparison of the two sharing laws.
    means, errors, floors = [], [], []
    for mi in range(2):
        q = high[mi, 0, :, None, :] + high[mi, 1, :, None, :] / widths[None, :, None]
        means.append(np.mean(q, axis=-1))
        errors.append(np.sqrt(np.mean(abs(q-1)**2, axis=-1)))
        sensitivity = uncertainty[mi, 0, :, None, :] + uncertainty[mi, 1, :, None, :] / widths[None, :, None]
        floors.append(np.sqrt(np.mean(sensitivity**2, axis=-1)))
    means, errors, floors = np.asarray(means), np.asarray(errors), np.asarray(floors)
    # Extra summation sensitivity only; no arbitrary percentage is called a CI.
    tolerance = floors.sum(axis=0) + 64*np.finfo(float).eps*np.maximum(1., errors.max(axis=0))
    difference = errors[0]-errors[1]
    winner = np.full(difference.shape, 2, dtype=np.uint8)
    winner[difference < -tolerance] = 0
    winner[difference > tolerance] = 1
    absolute_difference = abs(high[0]-high[1])
    scale = np.maximum(1., np.maximum(abs(high[0]), abs(high[1])))
    gaussian = mean_c[:, 0]
    report = dict(model=model, regulator=regulator, epsilon_B=epsilon_for(model, regulator),
        grid_shape=list(difference.shape), positions=count,
        winner_pixels={mode:int(np.sum(winner==mi)) for mi,mode in enumerate((*MODES,"unresolved-or-tied"))},
        maximum_scaled_shared_independent_coefficient_difference=float(np.max(absolute_difference/scale)),
        maximum_scaled_order_refinement=float(np.max(abs(high-low)/np.maximum(1.,abs(high)))),
        maximum_normalized_mean_imaginary=float(np.max(abs(means.imag))),
        normalized_mean_real_range=[float(means.real.min()),float(means.real.max())],
        normalized_mean_imag_range=[float(means.imag.min()),float(means.imag.max())],
        gaussian_mean=[[float(v[0].real),float(v[0].imag)] for v in gaussian],
        gaussian_alpha_spread=float(np.max(abs(gaussian-gaussian[:,:1]))),
        uncertainty="order24/40 sensitivity plus propagated arithmetic; not MC confidence intervals")
    compact = dict(mean_coefficients=mean_c, mse_coefficients=mse_c,
        mean_sensitivity_coefficients=np.mean(uncertainty,axis=-1),
        winner=winner, alpha=alpha, widths=widths)
    return compact, report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("workers must be positive")
    args.output.mkdir(parents=True, exist_ok=True)
    alpha = np.array([-1.,0.,1.]) if args.smoke else alpha_grid(-5.,5.,301)
    widths = np.array([4,16,256,4096,65536]) if args.smoke else width_grid(301,2**18)
    count = 2 if args.smoke else 64
    sources = [Path(__file__), ROOT/"dag_engine.py", ROOT/"pair_block_graph.py",
        ROOT/"shared_coefficients.py", ROOT/"radial_cache.py", ROOT/"full_rank_moments.py"]
    protocol = dict(models=list(MODELS), modes=list(MODES), regulators=list(REGULATORS),
        scope="ordinary ensemble TT; actual finite-index polynomial; no connected subtraction",
        epsilon_sources={m:dict(path=str(p),sha256=sha(p)) for m,p in EPSILON_FILES.items()},
        epsilons={m:{r:epsilon_for(m,r) for r in REGULATORS} for m in MODELS},
        epsilon_policy="reuse own direct/coset matched infinite-width relative-minimax optimum; no finite-width retuning",
        momentum_bounds=[.01,1000.], quadrature_orders=[24,40],
        alpha=alpha.tolist(), widths=widths.tolist(), primary_pairs=count,
        positions=[[[z.real,z.imag] for z in p] for p in configuration()[1]["disk_primary"][:count]],
        averaging="Qbar=mean(mu/target); E=sqrt(mean(abs(mu/target-1)^2))",
        source_sha256={str(p):sha(p) for p in sources}, smoke_only=args.smoke)
    json_write(args.output/"protocol.json",protocol)
    (args.output/"source_at_compute.py").write_bytes(Path(__file__).read_bytes())
    shape=(2,2,2,len(alpha),count)
    records={(m,r):np.zeros(shape,complex) for m in MODELS for r in REGULATORS}
    floors={key:np.zeros(shape,float) for key in records}
    jobs=[(m,r,i,alpha,(24,40)) for m,r in records for i in range(count)]
    started=time.perf_counter()
    with progress_run("Direct SU(2)3/4 TT pool comparison",
                      "Finite-width shared/independent means at saved epsilon optima") as progress:
        with progress.task("Integrate direct TT at saved positions",total=len(jobs),unit="pairs") as task:
            with ProcessPoolExecutor(max_workers=args.workers) as pool:
                for future in as_completed([pool.submit(integrate_pair,j) for j in jobs]):
                    m,r,i,value,error=future.result()
                    records[m,r][...,i]=value
                    floors[m,r][...,i]=error
                    task.advance()
        reports={}
        with progress.task("Evaluate complete grids and compact averages",total=6,unit="maps") as task:
            for m,r in records:
                arrays,report=summarize(records[m,r],floors[m,r],m,r,alpha,widths,count)
                np.savez_compressed(args.output/f"{m}_{r}_summary.npz",**arrays)
                reports[m+"_"+r]=report
                task.advance()
        json_write(args.output/"results.json",reports)
    json_write(args.output/"status.json",dict(completed=True,seconds=time.perf_counter()-started,
        per_position_arrays_retained=False,smoke_only=args.smoke))
    print(json.dumps(dict(output=str(args.output),seconds=time.perf_counter()-started,
        reports=reports)))


if __name__ == "__main__":
    main()
