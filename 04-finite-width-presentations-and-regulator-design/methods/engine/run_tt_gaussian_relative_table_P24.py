"""Produce the A24/B24 infinite-width TT table using the existing evaluators.

The epsilon selection, position bank and diagnostics match the A23/B23 table.
No physical field, affine normal product, regulator or integrator is changed.
Only scalar summaries and the small input recipe survive; numerical position
arrays exist only in RAM. Run this file from the project's .venv, on CPU.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
from functools import lru_cache
import gzip
import hashlib
import json
from pathlib import Path
import pickle
import sys
import time

import numpy as np
from scipy.optimize import brentq, minimize_scalar

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parents[1]))
from wzw_progress import progress_run
from figure_studio.tt_biphase import CAMPAIGN, REGULATORS, configuration, sha
from gaussian_paths import GaussianReadoutEvaluator
from run_tt_gaussian_relative_table import (
    json_write, mean_text, number, statistics,
)

OUTPUT = ROOT / "tt_gaussian_relative_optimum_P24_20261020"
MODELS = ("A24", "B24")
MODES = ("shared", "independent-pairs")
COMPILED = {"A24": ROOT / "full_rank_compiled_direct_v1",
            "B24": ROOT / "full_rank_compiled_medium_native_v1"}
READOUTS = ROOT / "full_rank_circuits_v2"
TT_KEY = hashlib.sha256(repr(("T", "T")).encode()).hexdigest()


@lru_cache(maxsize=2)
def compiled_tt(mode):
    """Load the actual frozen amplitude-reduced TT readouts, checking hashes.

    Shared caches store conditional covariance pairs. Independent-pair caches
    store species moments. GaussianReadoutEvaluator Wick-contracts each group
    separately, which applies to both representations after width removal.
    No finite-width coefficient evaluator is invoked by this command.
    """
    result = []
    for model in MODELS:
        directory = COMPILED[model]
        protocol = json.loads((directory / "protocol.json").read_text())
        if sha(READOUTS / "manifest.json") != protocol["readout_manifest_sha256"]:
            raise ValueError("Readout manifest differs from compiled provenance")
        path = directory / model / mode / (TT_KEY + ".pkl")
        sidecar = json.loads(path.with_suffix(".json").read_text())
        if sha(path) != sidecar["sha256"]:
            raise ValueError("Frozen compiled TT readout changed")
        record = pickle.loads(path.read_bytes())
        if (record["model"], record["mode"], tuple(record["pattern"])) != (model, mode, ("T", "T")):
            raise ValueError("Wrong model, sharing mode or observable in cache")
        result.append((record["observable"], record["factor"]))
    return result


def continuum_tt(positions):
    """Reference only: c=2 gives TT=1/(z-w)^4 for the physical SU(2)_4 sector."""
    z, w = np.asarray(positions).T
    return 1. / (z - w)**4


def gaussian_bank(regulator, epsilon, positions, order=40, mode="shared"):
    """Integrate the fixed bosonic Gaussian readouts; no target enters here."""
    expressions = compiled_tt(mode)
    values = np.empty((2, len(positions)), dtype=complex)
    for i, pair in enumerate(positions):
        evaluator = GaussianReadoutEvaluator(pair, ir=.01, uv=1000.,
            epsilon=epsilon, regulator=regulator, order=order)
        for mi, (expression, scale) in enumerate(expressions):
            values[mi, i] = evaluator.evaluate(expression) * scale
    return values


def preflight():
    """Check cached continuum normalization at fresh complex insertion pairs."""
    from full_rank_moments import gaussian_continuum
    pairs = np.array([(.4+.2j, -.1+.3j), (-.61+.04j, .17-.33j),
                      (.025+.031j, -.043-.08j)])
    largest = 0.
    for mode in MODES:
        for expression, scale in compiled_tt(mode):
            for pair, target in zip(pairs, continuum_tt(pairs)):
                ratio = gaussian_continuum(expression, pair) * scale / target
                largest = max(largest, float(abs(ratio - 1)))
    if largest > 1e-10:
        raise ArithmeticError("Actual cached TT polynomial has the wrong continuum limit")
    return {"fresh_pairs": [[[z.real, z.imag] for z in p] for p in pairs],
            "maximum_complex_continuum_relative_residual": largest,
            "modes_checked": list(MODES)}


def optimize_regulator(job):
    """Same relative minimax epsilon search as the preceding A23/B23 table."""
    regulator, count, nodes = job
    grid = configuration()[1]
    positions = grid["disk_primary"][:count]
    target = continuum_tt(positions)
    cache = {}

    def objective(epsilon):
        epsilon = float(epsilon)
        if epsilon not in cache:
            values = gaussian_bank(regulator, epsilon, positions, order=40)
            errors = np.sqrt(np.mean(abs(values / target - 1)**2, axis=-1))
            cache[epsilon] = float(np.max(errors))
        return cache[epsilon]

    axis = np.linspace(np.log(1e-7), np.log(2.), nodes)
    scores = np.array([objective(np.exp(x)) for x in axis])
    candidates = [(objective(0.), 0.)]
    candidates.extend((float(y), float(np.exp(x))) for x, y in zip(axis, scores))
    basins = [i for i in range(1, len(axis)-1)
              if scores[i] <= scores[i-1] and scores[i] <= scores[i+1]]
    for i in basins:
        fit = minimize_scalar(lambda x: objective(np.exp(x)), method="bounded",
            bounds=(axis[i-1], axis[i+1]), options={"xatol": 2e-8, "maxiter": 80})
        if not fit.success:
            raise RuntimeError("Epsilon minimization failed")
        candidates.append((float(fit.fun), float(np.exp(fit.x))))
    best, epsilon = min(candidates)
    if epsilon == 0. or epsilon <= np.exp(axis[0]) or epsilon >= np.exp(axis[-1]):
        raise RuntimeError("Boundary minimum: expand and audit the search before reporting")

    # Record the connected interval within five percent of the optimum.
    centre = np.log(epsilon)
    def band_edge(direction):
        points = axis[axis < centre][::-1] if direction < 0 else axis[axis > centre]
        inside = centre
        for outside in points:
            if objective(np.exp(outside)) > 1.05 * best:
                lo, hi = sorted((inside, outside))
                return float(np.exp(brentq(lambda x: objective(np.exp(x))-1.05*best,
                                           lo, hi, xtol=1e-9)))
            inside = outside
        return float(np.exp(inside))
    band = [band_edge(-1), band_edge(1)]

    fine = gaussian_bank(regulator, epsilon, positions, order=56)
    refined = gaussian_bank(regulator, epsilon, positions, order=80)
    independent = gaussian_bank(regulator, epsilon, positions, order=56,
                                mode="independent-pairs")
    validation = grid["disk_validation"]
    held = gaussian_bank(regulator, epsilon, validation, order=80)
    summary, high_summary = statistics(fine, target), statistics(refined, target)
    refinement = float(np.max(abs((fine - refined) / target)))
    mode_change = float(np.max(abs((fine - independent) / target)))
    if refinement > 1e-8 or mode_change > 1e-10:
        raise ArithmeticError("Gaussian integration or sharing-invariance check failed")
    return dict(regulator=regulator, epsilon_B=epsilon, objective=best,
        objective_name="max of A24 and B24 complex relative RMS at infinite width",
        search_interval=[1e-7, 2.], zero_boundary_objective=objective(0.),
        nodes=nodes, local_basins_refined=len(basins), objective_calls=len(cache),
        near_optimal_5percent_connected_interval=band,
        primary={model: summary[i] for i, model in enumerate(MODELS)},
        validation=dict(zip(MODELS, statistics(held, continuum_tt(validation)))),
        maximum_relative_order56_80_change=refinement,
        rms_order56_80_change={model: abs(summary[i]["relative_rms"]-high_summary[i]["relative_rms"])
                              for i, model in enumerate(MODELS)},
        maximum_relative_shared_independent_change=mode_change,
        search_trace=[dict(epsilon_B=key, relative_minimax=value)
                      for key, value in sorted(cache.items())])


def winners(record):
    floor = max(1e-12, record["maximum_relative_order56_80_change"])
    minimum = min(record["primary"][m]["relative_rms"] for m in MODELS)
    return [m for m in MODELS if record["primary"][m]["relative_rms"] <= minimum+floor]


def write_tables(output, records):
    """Retain only a three-row TeX table and six compressed scalar CSV records."""
    lines = [r"\begin{table}[htbp]\centering\small", r"\setlength{\tabcolsep}{5pt}",
        r"\begin{tabular}{lrcccc}\toprule",
        r"Regulator & $\epsilon_B^\star$ & $\overline Q_{A24}$ & $E_{A24}$ & $\overline Q_{B24}$ & $E_{B24}$ \\",
        r"\midrule"]
    for ri, regulator in enumerate(REGULATORS, 1):
        record = records[regulator]
        entries = []
        for model in MODELS:
            row = record["primary"][model]
            for value in (mean_text(row), number(row["relative_rms"])):
                entries.append(r"\best{"+value+"}" if model in winners(record) else "$"+value+"$")
        lines.append(f"$R_{ri}$ & ${record['epsilon_B']:.9g}$ & "+" & ".join(entries)+r" \\")
    lines.extend([r"\bottomrule\end{tabular}",
        r"\caption{Infinite-width TT for direct $\mathrm{SU}(2)_4$ (A24) and "
        r"$\mathrm{SU}(8)_1/\mathrm{SU}(4)_2$ (B24), at one matched relative-minimax "
        r"epsilon per regulator. The momentum interval is $[0.01,1000]$. "
        r"The same 64 fixed unit-disk pairs are used as in the A23/B23 table. "
        r"Continuum: $\overline Q=1$, $E=0$. Colored bold entries identify the "
        r"presentation with the smaller full complex relative RMS in that row.}",
        r"\label{tab:tt-relative-gaussian-P24}\end{table}"])
    (output / "table_compact.tex").write_text("\n".join(lines)+"\n", encoding="utf-8")
    summary = r"""Let A24 denote direct $\mathrm{SU}(2)_4$ and B24 denote
$\mathrm{SU}(8)_1/\mathrm{SU}(4)_2$. We reuse their frozen bosonic stress
readouts; B24 retains the full affine-normal, same-parent denominator subtraction.
The common continuum reference is $\langle T(z)T(w)\rangle=(z-w)^{-4}$,
with central charge $c=2$. This normalization is checked by contracting the
actual cached readouts at fresh complex insertion points.

Width is removed analytically, $L=\infty$. At $p_-=0.01$ and $p_+=1000$,
we use the same 64 saved ordered area-uniform unit-disk pairs as before,
with no separation cut, and define
\[
Q_{X,s}=(z_s-w_s)^4\mu_{\infty,X}^{TT}(z_s,w_s),\quad
\overline Q_X=\frac1{64}\sum_s Q_{X,s},\quad
E_X=\left[\frac1{64}\sum_s |Q_{X,s}-1|^2\right]^{1/2}.
\]
The normalized continuum diagnostic is $(\overline Q,E)=(1,0)$.
The mean is an average of normalized complex correlators, not an inferred
central charge or a position-independent raw correlator.
For each regulator we choose one matched value
\[
\epsilon_B^\star=\operatorname*{arg\,min}_{\epsilon_B}\max(E_{A24},E_{B24}).
\]
This is exactly the relative-error minimax prescription used for A23/B23,
applied afresh to the new pair. We scan 81 logarithmic nodes on
$[10^{-7},2]$, refine every detected local basin and test the zero boundary.
It is a numerical searched-range optimum, not a proof of global optimality.
The regulators are
\[
R_1=e^{-\epsilon_Bp},\qquad
R_2=(1-e^{-p/\epsilon_B})e^{-\epsilon_Bp},\qquad
R_3=e^{-\epsilon_B(p+1/p)}.
\]
\input{table_compact.tex}

Alpha and frequency-sharing choices disappear at infinite width and are omitted.
Both compiled sharing readouts are explicitly checked on all 64 pairs.
Sixteen independent saved pairs validate the selected values without retuning.
Orders 56 and 80 check deterministic quadrature sensitivity, not Monte Carlo
uncertainty. This finite-bank result is not a uniform accuracy statement on the
disk. Per-position numerical arrays are discarded after aggregation; unrounded
complex scalar means, validation errors and search traces are retained.
"""
    (output / "summary.tex").write_text(summary, encoding="utf-8")
    with gzip.open(output / "table_values.csv.gz", "wt", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["regulator", "epsilon_B", "model", "normalized_mean_real",
            "normalized_mean_imag", "relative_rms", "mean_absolute_relative_error",
            "relative_error_p95", "relative_error_max", "absolute_rms", "highlighted"])
        for regulator in REGULATORS:
            record = records[regulator]
            for model in MODELS:
                row = record["primary"][model]
                writer.writerow([regulator, record["epsilon_B"], model, *row["normalized_mean"],
                    row["relative_rms"], row["mean_absolute_relative_error"],
                    row["relative_error_p95"], row["relative_error_max"], row["absolute_rms"],
                    model in winners(record)])


def frozen_protocol(count, smoke):
    """Freeze all source, parent, compiled-readout and exact position inputs."""
    manifest = json.loads((READOUTS / "manifest.json").read_text())
    compiled = []
    for model in MODELS:
        for mode in MODES:
            path = COMPILED[model] / model / mode / (TT_KEY + ".pkl")
            compiled.append(dict(model=model, mode=mode, path=str(path), sha256=sha(path)))
    bundles = []
    for model in MODELS:
        spec = manifest["models"][model]
        path = READOUTS / spec["file"]
        expected = spec.get("sha256")
        if expected is None:
            expected = next(p["sha256"] for p in manifest["parents"] if p["product"] == spec["parent"])
        if sha(path) != expected:
            raise ValueError("Frozen physical readout bundle changed")
        bundles.append(dict(model=model, path=str(path), sha256=expected))
    sources = [Path(__file__), ROOT / "run_tt_gaussian_relative_table.py",
        ROOT / "gaussian_paths.py", ROOT / "full_rank_moments.py",
        ROOT / "shared_coefficients.py", ROOT.parent / "spectral.py",
        ROOT / "figure_studio/tt_biphase.py", READOUTS / "manifest.json"]
    protocol = dict(version=1, models=list(MODELS), width="infinity",
        physical_target="SU(2)_4; TT continuum 1/(z-w)^4",
        direct="bosonic SU(2)_4", coset="bosonic SU(8)_1/SU(4)_2",
        stress_policy="full same-parent affine-normal denominator subtraction",
        joint_law="draft asymmetric; main common W and shared scalar phases",
        modes_checked=list(MODES), alpha="not applicable after Gaussian width removal",
        momentum_bounds=[.01, 1000.], regulators=list(REGULATORS), primary_count=count,
        objective="min epsilon max(E_A24,E_B24); E=sqrt(mean(abs(mu_infinity/continuum-1)^2))",
        position_law="same saved iid area-uniform ordered unit-disk pairs; no separation cut",
        primary_positions=[[[z.real, z.imag] for z in p] for p in configuration()[1]["disk_primary"][:count]],
        validation_positions=[[[z.real, z.imag] for z in p] for p in configuration()[1]["disk_validation"]],
        input_position_sha256=hashlib.sha256(
            np.asarray(configuration()[1]["disk_primary"][:count], dtype="<c16").tobytes()
        ).hexdigest(),
        source_sha256={str(p): sha(p) for p in sources}, readout_bundles=bundles,
        compiled=compiled, smoke_only=smoke)
    protocol["protocol_sha256"] = hashlib.sha256(json.dumps(protocol, sort_keys=True).encode()).hexdigest()
    return protocol


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--render-only", action="store_true")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    args.output.mkdir(parents=True, exist_ok=True)
    count, nodes = (2, 13) if args.smoke else (64, 81)
    started = time.perf_counter()
    if not args.render_only:
        protocol = frozen_protocol(count, args.smoke)
        json_write(args.output / "protocol.json", protocol)
        (args.output / "source_at_compute.py").write_bytes(Path(__file__).read_bytes())
    with progress_run("SU(2)4 direct/coset Gaussian TT", "Matched relative-error epsilon; compact TT table") as progress:
        if args.render_only:
            records = json.loads((args.output / "results.json").read_text())
        else:
            with progress.task("Verify cached continuum stress contractions", total=1, unit="checks") as task:
                json_write(args.output / "continuum_audit.json", preflight())
                task.advance()
            records = {}
            with progress.task("Optimize relative Gaussian TT error", total=3, unit="regulators") as task:
                with ProcessPoolExecutor(max_workers=min(3, args.workers)) as pool:
                    futures = [pool.submit(optimize_regulator, (r, count, nodes)) for r in REGULATORS]
                    for future in as_completed(futures):
                        record = future.result()
                        records[record["regulator"]] = record
                        json_write(args.output / "results.json", records)
                        task.advance()
        if not args.smoke:
            with progress.task("Write compact TT table", total=1, unit="tables") as task:
                write_tables(args.output, records)
                task.advance()
    json_write(args.output / "status.json", dict(completed=True, smoke_only=args.smoke,
        seconds=time.perf_counter()-started, per_position_numeric_arrays_retained=False))
    print(json.dumps(dict(output=str(args.output), seconds=time.perf_counter()-started,
        epsilon={r: records[r]["epsilon_B"] for r in REGULATORS})))


if __name__ == "__main__":
    main()
