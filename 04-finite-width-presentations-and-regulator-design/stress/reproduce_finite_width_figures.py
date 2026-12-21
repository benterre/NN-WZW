"""Regenerate two-point heatmaps while retaining compact compiled readouts.

This driver calls the existing readout circuits, amplitude compiler, exact
finite-index graphs, radial integrator and publication renderer. It adds only
the requested target selection, matched-epsilon search and file installation.
Run from the WZW-numerics directory with its .venv Python interpreter.
"""
from __future__ import annotations

import os
for _variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_variable] = "1"

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from fractions import Fraction
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import pickle
import shutil
import sys
import time

import numpy as np
from scipy.optimize import minimize_scalar

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
CORE = BASE / "methods/engine"
sys.path.insert(0, str(CORE))
from wzw_progress import progress_run
from build_rank_circuits import currents
from readout_circuit import Circuit
from full_rank_moments import compile_moment, frequency_graph, gaussian_continuum
from rational_backend import select
from dag_engine import evaluate_dag
from radial_cache import CachedRadialEvaluator
from gaussian_paths import GaussianReadoutEvaluator
from figure_studio.tt_biphase import configuration, REGULATORS
from grid_tools import alpha_grid, width_grid
from render_manuscript_tt_heatmaps import optimal_sets
from render_current_alpha_heatmaps import (windowed_panel, display_for, describe,
    optimum_label, restrict_alpha, shared_scale, preamble, compile_tex, LABELS)
from run_tt_coset_pool_comparison import horner, log_rms

OUTPUT = BASE.parent / "tmp/finite-width-maps"
MATCHED_DAMPING = HERE / "inputs/matched-damping.json"
HEATMAP_GRID = HERE / "inputs/heatmap-grid.json"
DESTINATION = BASE.parents[1] / "WZW-project-notes/figures/finite_width"
PATTERNS = {"TJ1": ("T", "J1"), "TJ2": ("T", "J2"), "TJ3": ("T", "J3"),
    "J1J1": ("J1", "J1"), "J2J2": ("J2", "J2"), "J3J3": ("J3", "J3"), "TT": ("T", "T")}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False)+"\n", encoding="utf-8")


def target_coefficient(pair, observable):
    n, k = map(int, pair)
    if observable == "TT":
        return k*(n*n-1)/(2*(k+n))
    return k/2 if observable.startswith("J") else 0.


def construct_models(pair):
    """Use the existing general-rank recipe, preserving the full coset stress."""
    n, k = map(int, pair)
    direct = Circuit()
    matrix, stress = direct.parent(n, k)
    js, basis = currents(direct, matrix, n)
    w = dict(n=n, k=k, currents=js, stress=stress, generators=basis)
    parent = Circuit()
    matrix, stress = parent.parent(n*k, 1)
    physical = parent.embed(matrix, n, k)
    denominator = parent.embed(matrix, n, k, True)
    denominator_stress = parent.affine_stress(denominator, n)
    coset = parent.linear(((stress, 1), (denominator_stress, -1)))
    js, basis = currents(parent, physical, n)
    c = dict(n=n, k=k, currents=js, stress=coset, generators=basis)
    return {"W": (direct, w), "C": (parent, c)}


def compile_target(pair, output, progress, observables=tuple(PATTERNS)):
    """Rebuild deleted structural caches using unchanged exact arithmetic."""
    path = output / "compiled_readouts" / ("readouts_"+pair+".pkl")
    if path.exists():
        return
    select("gmpy2")
    models = construct_models(pair)
    compiled, checks = {}, {}
    probes = np.array([[.4+.2j, -.1+.3j], [-.61+.04j, .17-.33j], [.025+.031j, -.043-.08j]])
    with progress.task("Compile actual SU("+pair[0]+")_"+pair[1]+" readouts", total=len(models)*len(observables), unit="moments") as task:
        for side, (engine, model) in models.items():
            for name in observables:
                pattern = PATTERNS[name]
                expression, factor = compile_moment(engine, model, pattern, "shared",
                    max_nodes=2000000, elimination_order="outer")
                graph = frequency_graph(expression)
                residuals = []
                for z, w in probes:
                    actual = gaussian_continuum(expression, (z, w))*factor
                    coefficient = target_coefficient(pair, name)
                    degree = 4 if name == "TT" else 3 if name.startswith("TJ") else 2
                    target = coefficient/(z-w)**degree
                    residuals.append(abs(actual-target)/max(1., abs(target)))
                residual = float(max(residuals))
                if residual > 1e-8:
                    raise ArithmeticError(f"Continuum check failed for {pair} {side} {name}: {residual:g}")
                compiled[side, name] = expression, factor, graph
                checks[side+"_"+name] = dict(conditional_terms=len(expression.expression),
                    degree=len(graph.outputs)-1, continuum_residual=residual)
                task.advance()
            engine.partial.cache_clear(); engine.derivative.cache_clear(); engine.expand.cache_clear()
    with path.open("wb") as stream:
        pickle.dump(compiled, stream, protocol=5)
    write_json(output/("readout_checks_"+pair+".json"), checks)


@lru_cache(maxsize=3)
def readouts(output, pair):
    path = Path(output)/"compiled_readouts"/("readouts_"+pair+".pkl")
    if not path.exists():
        path = Path(output)/"temporary"/path.name
    with path.open("rb") as stream:
        return pickle.load(stream)


def gaussian_values(output, pair, regulator, epsilon, positions, order):
    """Existing regulated Gaussian evaluator; no continuum value in this map."""
    source = readouts(str(output), pair)
    result = np.zeros((2, len(positions)), complex)
    for i, positions_i in enumerate(positions):
        evaluator = GaussianReadoutEvaluator(positions_i, ir=.01, uv=1000.,
            epsilon=epsilon, regulator=regulator, order=order)
        for j, side in enumerate(("W", "C")):
            expression, factor, _ = source[side, "TT"]
            result[j, i] = evaluator.evaluate(expression)*factor
    return result


def optimize(job):
    """Historical 81-node relative-minimax search, with every basin refined.

    This is the procedure in run_tt_gaussian_relative_table_P24.py and the
    supplied draft.before_final_pass.tex, applied to the selected physical pair.
    """
    output, pair, regulator, count, nodes = job
    positions = configuration()[1]["disk_primary"][:count]
    reference = target_coefficient(pair, "TT")/(positions[:, 0]-positions[:, 1])**4
    cache = {}
    def objective(epsilon):
        key = float(epsilon)
        if key not in cache:
            value = gaussian_values(output, pair, regulator, key, positions, 40)
            cache[key] = float(np.max(np.sqrt(np.mean(abs(value/reference-1)**2, axis=-1))))
        return cache[key]
    axis = np.linspace(np.log(1e-7), np.log(2.), nodes)
    scores = np.array([objective(np.exp(x)) for x in axis])
    candidates = [(objective(0.), 0.)]+[(float(y), float(np.exp(x))) for x, y in zip(axis, scores)]
    basins = [i for i in range(1, len(axis)-1) if scores[i] <= scores[i-1] and scores[i] <= scores[i+1]]
    for i in basins:
        result = minimize_scalar(lambda x: objective(np.exp(x)), method="bounded",
            bounds=(axis[i-1], axis[i+1]), options={"xatol": 2e-8, "maxiter": 80})
        if not result.success:
            raise ArithmeticError("Matched damping search failed")
        candidates.append((float(result.fun), float(np.exp(result.x))))
    best, epsilon = min(candidates)
    if not 1e-7 < epsilon < 2.:
        raise ArithmeticError("Boundary damping optimum requires a wider search")
    fine = gaussian_values(output, pair, regulator, epsilon, positions, 56)
    refined = gaussian_values(output, pair, regulator, epsilon, positions, 80)
    sensitivity = float(np.max(abs((fine-refined)/reference)))
    if sensitivity > 1e-8:
        raise ArithmeticError("Selected epsilon failed Gaussian quadrature refinement")
    return dict(pair=pair, regulator=regulator, epsilon_B=epsilon, objective=best,
        primary_RMS=np.sqrt(np.mean(abs(refined/reference-1)**2, axis=-1)).tolist(),
        search_bounds=[1e-7, 2.], log_nodes=nodes, objective_calls=len(cache), basins=basins,
        zero_boundary_error=cache[0.], maximum_relative_order56_80_change=sensitivity,
        position_count=count, search_trace=[[x, y] for x, y in sorted(cache.items())])


def integrate_position(job):
    output, pairs, regulator, epsilons, index, alpha = job
    position = configuration()[1]["disk_primary"][index]
    answer = {}
    for pair in pairs:
        source = readouts(output, pair)
        for order_index, order in enumerate((24, 40)):
            radial = CachedRadialEvaluator(alpha, position, ir=.01, uv=1000.,
                epsilon=epsilons[pair][regulator]["epsilon_B"], regulator=regulator,
                order=order, max_cache_bytes=96*1024**2)
            for key, (expression, factor, graph) in source.items():
                identity = pair, *key
                if order_index == 0:
                    answer[identity] = (np.zeros((2, len(graph.outputs), len(alpha)), complex),
                        np.zeros((2, len(graph.outputs), len(alpha)), float))
                value, detail = evaluate_dag(graph, radial)
                answer[identity][0][order_index] = value*factor
                answer[identity][1][order_index] = detail["roundoff_indicator"]*abs(factor)
    return index, answer


def aggregate(values, arithmetic, pair, observable, alpha, widths, positions):
    """Normalize the full complex residual first, then RMS over the saved bank."""
    d = positions[:, 0]-positions[:, 1]
    coefficient = target_coefficient(pair, observable)
    power = 4 if observable == "TT" else 3 if observable.startswith("TJ") else 2
    scale = d**power/(coefficient if coefficient else 1.)
    target = 1. if coefficient else 0.
    low, high = values[0]*scale, values[1]*scale
    indicator = abs(high-low)+(arithmetic[0]+arithmetic[1])*abs(scale)
    error, sensitivity = np.zeros((len(alpha), len(widths))), np.zeros((len(alpha), len(widths)))
    for start in range(0, len(widths), 24):
        selected = widths[start:start+24]
        with np.errstate(under="ignore"):
            error[:, start:start+24] = 10.**log_rms(horner(high, selected)-target)
            sensitivity[:, start:start+24] = 10.**log_rms(abs(horner(indicator, selected)))
    if np.any(values):
        sensitivity += 128*np.finfo(float).eps*np.maximum(1., error)
    valid = (sensitivity < .01*error) | ((error == 0.) & (sensitivity == 0.))
    if not np.isfinite(error).all() or not valid.all():
        raise ArithmeticError(f"Nonfinite or unresolved integration cells: {pair} {observable}")
    return dict(E=error, numerical_sensitivity=sensitivity, valid=valid, alpha=alpha, L=widths,
        **optimal_sets(error, sensitivity, alpha))


def caption_fragment(pair, observable, bank, display, epsilons):
    n, k = pair
    name = "su"+n+"_k"+k+"_"+observable
    lines = [r"\begin{figure}[p]\centering"]
    for ri in (1, 2, 3):
        for side in ("W", "C"):
            lines += [r"\begin{subfigure}[t]{.48\textwidth}\centering",
                r"\includegraphics[width=\linewidth]{panels/"+f"{name}_{side}_R{ri}.pdf"+"}",
                r"\caption{$\mathrm "+side+f"$, $R^{ri}$: "+optimum_label(describe(bank[side, ri]))+".}",
                r"\end{subfigure}"]
            if side == "W": lines.append(r"\hfill")
        lines.append(r"\par\medskip")
    lines.append(r"\input{scale_"+name+".tex}")
    eps = ", ".join(f"{epsilons[r]['epsilon_B']:.12g}" for r in REGULATORS)
    metric = (r"Relative population RMS $E=[64^{-1}\sum_s|\mu_s/[C/(z_s-w_s)^h]-1|^2]^{1/2}$, "
        +("$C="+f"{target_coefficient(pair, observable):.10g}"+"$, $h="+("4" if observable == "TT" else "2")+"$.")) if not observable.startswith("TJ") else r"Absolute dimensionless population RMS $E=[64^{-1}\sum_s|(z_s-w_s)^3\mu_s|^2]^{1/2}$; the continuum target is zero."
    text = (r"$\langle "+LABELS[observable]+r"\rangle$ for $\mathrm W=SU("+n+")_"+k
        +r"$ and $\mathrm C=SU("+str(int(n)*int(k))+r")_1/SU("+k+")_"+n+"$. "+metric
        +r" Common frequencies and scalar phases; draft asymmetric ghost normalization; full same-parent affine denominator subtraction. "
        +r"$p_-=.01$, $p_+=1000$, the original 64 ordered unit-disk pairs, 91 alpha nodes in $[-1.5,1.5]$, and 301 distinct integer widths $L\in[1,2^{18}]$. "
        +r"Matched damping values for $R^1,R^2,R^3$ are "+eps+r", selected by the infinite-width TT relative-minimax criterion, then fixed for all channels. "
        +r"White curves mark resolved unique sampled optima; hatching marks the strict 5\%-RMS region. One unclipped global viridis scale serves all six panels. Exact zeros have no logarithmic scale. Numerical quadrature sensitivity is not full-network sampling uncertainty.")
    lines += [r"\caption{"+text+"}", r"\end{figure}\clearpage"]
    return "\n".join(lines)+"\n"


def render_target(output, pair, banks, epsilons, progress, smoke=False, paper_tt=False, panel_only=False, appendix_tt=False):
    directory = output/"figures"
    (directory/"panels").mkdir(parents=True, exist_ok=True)
    style = DESTINATION.parents[1] / "jheppub.sty"
    if not panel_only:
        shutil.copy2(style, directory/"jheppub.sty")
    fragments, manifest = [], []
    observables = ("TT",) if set(banks) == {"TT"} else [name for name in PATTERNS if name != "TT" or pair != "23"]
    for observable in observables:
        name = "su"+pair[0]+"_k"+pair[1]+"_"+observable
        bank = banks[observable]
        if (paper_tt or appendix_tt):
            for (side, ri), data in bank.items():
                np.savez_compressed(directory/f"{name}_{side}_R{ri}_data.npz", **data)
        plot_bank = {key: restrict_alpha(data, (-1.5, 1.5))
                     for key, data in bank.items()} if paper_tt else bank
        display = display_for(plot_bank)
        if appendix_tt:
            reference_scales = json.loads((HERE / "inputs/appendix-color-scales.json").read_text())
            display = reference_scales[name]
        # Reuse the old scale writer, transporting only its filename/label.
        shared_scale(directory, observable, display)
        scale = (directory/f"scale_{observable}.tex").read_text()
        (directory/f"scale_{name}.tex").write_text(scale, encoding="utf-8")
        details = {}
        for (side, ri), data in plot_bank.items():
            path = directory/"panels"/f"{name}_{side}_R{ri}.pdf"
            windowed_panel(data, path, display, (-1.5, 1.5))
            details[side+f"_R{ri}"] = describe(data)
            manifest.append(dict(pair=pair, observable=observable, presentation=side, regulator="R"+str(ri),
                source=str(path), filename=f"{observable.lower()}_{side}_su{pair[0]}_k{pair[1]}_R{ri}.pdf", sha256=sha(path)))
        if not panel_only:
            fragment = caption_fragment(pair, observable, bank, display, epsilons)
            (directory/(name+".tex")).write_text(preamble()+fragment+r"\end{document}", encoding="utf-8")
            compile_tex(directory, name)
            fragments.append(fragment)
        write_json(output/(name+"_summary.json"), dict(pair=pair, observable=observable, display=display,
            panels=details, shape=[len(next(iter(bank.values()))["alpha"]), len(next(iter(bank.values()))["L"])],
            epsilon_policy="TT Gaussian matched relative minimax, fixed across observables"))
    return fragments, manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--destination", type=Path, default=DESTINATION)
    parser.add_argument("--pairs", nargs="+", choices=("23", "24", "34"))
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--stage", choices=("all", "compile", "optimize", "render"), default="all")
    parser.add_argument("--smoke", action="store_true")
    figure = parser.add_mutually_exclusive_group()
    figure.add_argument("--paper-tt", action="store_true",
        help="Recompute Figure 1 on its published grid and save six standalone panels")
    figure.add_argument("--appendix-tt", action="store_true",
        help="Recompute the two higher-rank R1 comparisons in Figure 6")
    parser.add_argument("--no-install", action="store_true")
    parser.add_argument("--keep-data", action="store_true", default=True,
        help="Compatibility flag: compact compiled readouts are now retained by default")
    args = parser.parse_args()
    paper_selection = args.paper_tt or args.appendix_tt
    output = args.output.resolve()
    if paper_selection and output == OUTPUT.resolve():
        parser.error("The paper figure modes require a separate --output directory")
    default_pairs = ["23", "24", "34"]
    if args.paper_tt:
        default_pairs = ["23"]
    elif args.appendix_tt:
        default_pairs = ["24", "34"]
    if paper_selection and args.pairs and not set(args.pairs).issubset(default_pairs):
        parser.error("Choose target pairs corresponding to the requested paper figure")
    args.pairs = args.pairs or default_pairs
    observables = ("TT",) if paper_selection else tuple(PATTERNS)
    regulators = REGULATORS[:1] if args.appendix_tt else REGULATORS
    install = not (args.no_install or args.smoke or paper_selection)
    with_tex = not (args.smoke or paper_selection) and (DESTINATION.parents[1]/"jheppub.sty").exists()
    if install and not with_tex:
        parser.error("Use --no-install to export panels without the sibling manuscript")
    output.mkdir(parents=True, exist_ok=True)
    if args.stage == "render":
        if not args.paper_tt:
            parser.error("--stage render currently expects the saved Figure 1 grids")
        bank = {}
        for ri in range(1, 4):
            for side in ("W", "C"):
                grid = output/"figures"/f"su2_k3_TT_{side}_R{ri}_data.npz"
                if not grid.exists():
                    grid = output/"figures"/f"tt_{side}_R{ri}_data.npz"
                with np.load(grid, allow_pickle=False) as saved:
                    bank[side, ri] = dict(saved)
        with progress_run("Render Figure 1", "Published spectral window and common color scale") as progress:
            with progress.task("Render the published TT panels", total=1, unit="figure") as task:
                _, manifest = render_target(output, "23", {"TT": bank}, {}, progress,
                                            paper_tt=True, panel_only=True)
                write_json(output/"figure_manifest.json", manifest)
                task.advance()
        return
    if args.smoke and output == OUTPUT.resolve():
        parser.error("Use a separate --output directory for a smoke test")
    (output/"temporary").mkdir(exist_ok=True)
    (output/"compiled_readouts").mkdir(exist_ok=True)
    if not (output/"README.txt").exists() and (OUTPUT/"README.txt").exists():
        shutil.copy2(OUTPUT/"README.txt", output/"README.txt")
    select("gmpy2")
    historical_axes = json.loads(HEATMAP_GRID.read_text())
    alpha_all = np.asarray(historical_axes["alpha"])
    alpha = alpha_all[(alpha_all >= -1.5-1e-12) & (alpha_all <= 1.5+1e-12)]
    widths = np.asarray(historical_axes["L"], dtype=np.int64)
    positions = configuration()[1]["disk_primary"]
    if args.paper_tt:
        alpha, widths = alpha_grid(-5., 5., 301), width_grid(301, 2**18)
    if args.smoke:
        alpha, widths, positions = np.array([-.5, 0., .5, 1.]), np.array([1, 16, 256]), positions[:2]
    protocol = dict(pairs=args.pairs, alpha=alpha.tolist(), L=widths.tolist(), positions=[[[float(z.real), float(z.imag)] for z in p] for p in positions],
        shared_frequencies=True, shared_scalar_phases=True, ghost_convention="draft asymmetric", momentum_bounds=[.01, 1000.],
        quadrature_orders=[24, 40], epsilon_selection="min over epsilon of max(W,C) of complex relative Gaussian TT RMS, 81 log nodes [1e-7,2], zero boundary, all local basins", smoke_only=args.smoke, observables=observables, regulators=regulators,
        source_sha256={str(p): sha(p) for p in (Path(__file__), CORE/"readout_circuit.py", CORE/"full_rank_moments.py", CORE/"shared_coefficients.py", CORE/"dag_engine.py", CORE/"radial_cache.py", CORE/"build_rank_circuits.py", CORE/"full_rank_bank.py", CORE/"circuit_moments.py", CORE/"moment_circuit.py", CORE/"pair_block_graph.py", CORE/"gaussian_paths.py", CORE.parent/"spectral.py")})
    existing = output/"protocol.json"
    if existing.exists():
        previous = json.loads(existing.read_text())
        for key in ("pairs", "alpha", "L", "positions", "smoke_only", "observables", "regulators"):
            legacy_defaults = {"observables": list(PATTERNS), "regulators": list(REGULATORS)}
            if previous.get(key, legacy_defaults.get(key)) != json.loads(json.dumps(protocol[key])):
                parser.error("Use a new --output directory for a changed target set or grid")
    write_json(output/"protocol.json", protocol)
    shutil.copy2(Path(__file__), output/"source_at_run.py")
    start = time.perf_counter()
    with progress_run("Manuscript finite-width figure export", "Current bosonic W/C readouts; verify and install figures; retain compact readouts") as progress:
        for pair in args.pairs:
            compile_target(pair, output, progress, observables)
        retained = []
        for pair in args.pairs:
            path = output/"compiled_readouts"/("readouts_"+pair+".pkl")
            retained.append(dict(pair=pair, file=path.name, bytes=path.stat().st_size, sha256=sha(path)))
        write_json(output/"compiled_readouts/manifest.json", dict(retained_at_user_request=True,
            records=retained, total_bytes=sum(row["bytes"] for row in retained)))
        if args.stage == "compile":
            progress.close(status="completed")
            write_json(output/"compile_status.json", dict(completed=True, seconds=time.perf_counter()-start))
            return
        epsilon_file = output/"epsilons.json"
        epsilons = json.loads(epsilon_file.read_text()) if epsilon_file.exists() else {pair: {} for pair in args.pairs}
        # Existing manuscript SU(2)3 panels must retain their frozen damping.
        # The newly requested targets are optimized afresh by the same rule.
        if "23" in args.pairs and not args.smoke:
            original = json.loads((BASE/"methods/current/protocol.json").read_text())
            epsilons["23"] = {r: dict(epsilon_B=e, source="Frozen manuscript TT matched minimax")
                for r, e in original["epsilons"].items()}
        jobs = [(str(output), pair, regulator, len(positions), 13 if args.smoke else 81) for pair in args.pairs for regulator in regulators if regulator not in epsilons.get(pair, {})]
        if jobs:
            with progress.task("Recompute matched Gaussian TT damping", total=len(jobs), unit="searches") as task:
                with ProcessPoolExecutor(max_workers=min(args.workers, len(jobs))) as pool:
                    futures = [pool.submit(optimize, job) for job in jobs]
                    for future in as_completed(futures):
                        record = future.result(); epsilons.setdefault(record["pair"], {})[record["regulator"]] = record
                        write_json(epsilon_file, epsilons); task.advance()
        if args.stage == "optimize":
            return
        all_banks = {pair: {name: {} for name in observables} for pair in args.pairs}
        for ri, regulator in enumerate(regulators, 1):
            collected = {}
            jobs = [(str(output), args.pairs, regulator, epsilons, i, alpha) for i in range(len(positions))]
            with progress.task("Integrate finite readouts: "+regulator, total=len(jobs), unit="positions") as task:
                with ProcessPoolExecutor(max_workers=args.workers) as pool:
                    for index, answer in (future.result() for future in as_completed([pool.submit(integrate_position, j) for j in jobs])):
                        for key, (values, arithmetic) in answer.items():
                            if key not in collected:
                                collected[key] = np.zeros(values.shape+(len(positions),), complex), np.zeros(arithmetic.shape+(len(positions),), float)
                            collected[key][0][..., index] = values
                            collected[key][1][..., index] = arithmetic
                        task.advance()
            for (pair, side, observable), (values, arithmetic) in collected.items():
                all_banks[pair][observable][side, ri] = aggregate(values, arithmetic, pair, observable, alpha, widths, positions)
            del collected
        fragments, manifest = [], []
        with progress.task("Render and assemble physical target families", total=len(args.pairs), unit="targets") as task:
            for pair in args.pairs:
                part, files = render_target(output, pair, all_banks[pair], epsilons[pair], progress, args.smoke, args.paper_tt, panel_only=not with_tex, appendix_tt=args.appendix_tt)
                fragments.extend(part); manifest.extend(files); task.advance()
        if with_tex:
            directory = output/"figures"
            (directory/"atlas.tex").write_text(preamble()+"\n".join(fragments)+r"\end{document}", encoding="utf-8")
            compile_tex(directory, "atlas", preview=False)
        if install:
            destination = args.destination.resolve(); destination.mkdir(parents=True, exist_ok=True)
            with progress.task("Install verified manuscript panel PDFs", total=len(manifest), unit="files") as task:
                for record in manifest:
                    target = destination/record["filename"]
                    shutil.copy2(record["source"], target)
                    if sha(target) != record["sha256"]:
                        raise IOError("Installed figure checksum mismatch")
                    record["installed"] = str(target); task.advance()
            shutil.copy2(output/"figures/atlas.pdf", destination/"finite_width_additional_correlators_atlas.pdf")
        write_json(output/"figure_manifest.json", manifest)
        if install:
            from finalize_finite_width_figures import finalize
            finalize(output, args.destination, progress)
        # The user requested retention of the small exact readouts. Position
        # coefficient arrays and full grids remain RAM-only and are released.
        write_json(output/"data_policy.json", dict(compiled_readouts="retained at user request",
            per_position_arrays="RAM only", aggregate_grids="RAM only"))
    write_json(output/"status.json", dict(completed=True, seconds=time.perf_counter()-start, installed=install, panels=len(manifest), data_kept=args.keep_data))
    print(json.dumps(dict(output=str(output), panels=len(manifest), seconds=time.perf_counter()-start)))


if __name__ == "__main__":
    main()
