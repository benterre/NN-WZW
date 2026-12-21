"""Evaluate and publish the complete nonzero two-/three-point channel catalogue.

This production adapter reuses frozen readouts, radial quadrature, native graph
arithmetic and publication rendering. It does not introduce a field formula or
fit a new model. Compiled readouts are retained; disposable numerical checkpoints
are removed only after successful figure installation.
"""
from __future__ import annotations

import argparse
from collections import OrderedDict
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
import gzip
import hashlib
import html
import json
from pathlib import Path
import pickle
import shutil
import time

import numpy as np
from scipy.special import jv

import higher_correlators as h
import reproduce_finite_width_figures as r
import render_current_alpha_heatmaps as pub
import native_graph
from native_graph import evaluate_dag_native, prepare_graph

# The scientific backend is frozen for a worker's lifetime. Avoid repeatedly
# hashing GCC and launching `gcc --version` for every graph at every position.
# The first call still performs the complete existing provenance verification.
native_graph._build_library = lru_cache(maxsize=1)(native_graph._build_library)


class ReusedBesselRadial(r.CachedRadialEvaluator):
    """Cache unchanged Bessel vectors across leaves of different half-degree.

    The nodes, weights, integrands, reduction order and precision are identical
    to CachedRadialEvaluator. Only a previously computed special-function vector
    is reused. Memory limits are per worker, not unbounded disk caches.
    """
    def __init__(self, *args, bessel_cache_bytes=192*1024**2, **kwargs):
        super().__init__(*args, **kwargs)
        self.bessel_cache = OrderedDict()
        self.bessel_bytes = 0
        self.bessel_cache_limit = bessel_cache_bytes
        self.base_weights = OrderedDict()
        self.base_weight_bytes = 0

    def factorized_weights(self, half_degree, radius):
        """Reuse the alpha-dependent part across powers on the same nodes.

        This is the identical Gauss--Legendre rule and integrand, evaluated as
        exp(A+B)=exp(A)*exp(B). It is separately checked against the unchanged
        reference, including cancellation-sensitive complete moments.
        """
        panels = max(1, int(np.ceil((self.uv-self.ir)*radius/np.pi)))
        key = half_degree, panels
        p, weight = self.quadrature(radius)
        if key in self.base_weights:
            base = self.base_weights.pop(key)
            self.base_weights[key] = base
            return p, base
        exponent = (np.log(weight)[None, :]+self.log_regulator(p)[None, :]
            +(half_degree-1)*self.log_L[:, None]
            -2*(half_degree-1)*self.alphas[:, None]*np.log(p[None, :]/self.p0))
        base = np.exp(exponent)
        if base.nbytes <= self.max_cache_bytes:
            while self.base_weights and self.base_weight_bytes+base.nbytes > self.max_cache_bytes:
                _, old = self.base_weights.popitem(last=False)
                self.base_weight_bytes -= old.nbytes
            self.base_weights[key] = base
            self.base_weight_bytes += base.nbytes
        return p, base

    def radial(self, symbol):
        if symbol not in self.radials:
            half_degree, power, wave = symbol
            z = sum(value*point for value, point in zip(wave, self.positions))
            radius = abs(z)
            if radius == 0 and power:
                answer = np.zeros(len(self.alphas), dtype=np.clongdouble)
                absolute = np.zeros(len(self.alphas), dtype=np.longdouble)
            else:
                p, weight = self.factorized_weights(half_degree, radius)
                key = power, radius
                bessel = self.bessel_cache.pop(key, None)
                if bessel is None:
                    bessel = jv(power, np.asarray(2*radius*p, dtype=float)).astype(np.longdouble)
                else:
                    self.bessel_bytes -= bessel.nbytes
                if bessel.nbytes <= self.bessel_cache_limit:
                    while self.bessel_cache and self.bessel_bytes+bessel.nbytes > self.bessel_cache_limit:
                        _, discarded = self.bessel_cache.popitem(last=False)
                        self.bessel_bytes -= discarded.nbytes
                    self.bessel_cache[key] = bessel
                    self.bessel_bytes += bessel.nbytes
                angle = np.clongdouble(np.exp(-1j*power*np.angle(z))) if radius else np.clongdouble(1)
                spectral_vector = np.exp((power-1)*np.log(p))*bessel
                integrand = weight*spectral_vector[None, :]
                answer = np.sum(integrand, axis=1)*angle
                absolute = np.sum(abs(integrand), axis=1)
            self.radials[symbol] = answer
            self.radial_absolute[symbol] = absolute
        return self.radials[symbol]


class OrderedRadialReduction:
    """Use the published running reduction bound over cached radial values."""

    def __init__(self, radial, preceding_waves):
        self._radial = radial
        self.positions = radial.positions
        self.alphas = radial.alphas
        self.order = radial.order
        self.radials = radial.radials
        self.radial_absolute = radial.radial_absolute
        self._wave_terms = {}
        self.maximum_reduction_terms = max(
            self._terms(wave) for wave in ((0, 0, 0), *preceding_waves)
        )

    def _terms(self, wave):
        if wave not in self._wave_terms:
            radius = abs(sum(value*point for value, point in zip(wave, self.positions)))
            nodes, _ = self._radial.quadrature(radius)
            self._wave_terms[wave] = len(nodes)
        return self._wave_terms[wave]

    def radial(self, symbol):
        self.maximum_reduction_terms = max(self.maximum_reduction_terms, self._terms(symbol[2]))
        return self._radial.radial(symbol)


@lru_cache(maxsize=1)
def paper_r1_reduction_order():
    path = Path(__file__).with_name("figure5_r1_reduction_order.json")
    raw = path.read_bytes()
    waves = json.loads(raw)["predecessor_waves"]
    return {key: tuple(map(tuple, items)) for key, items in waves.items()}, hashlib.sha256(raw).hexdigest()


@lru_cache(maxsize=1)
def numerical_records(output, pair):
    """One target's nonzero exact graphs, shared across this worker's jobs."""
    registry = json.loads((Path(output)/"channel_registry.json").read_text())
    result = {}
    for key, metadata in registry.items():
        if metadata["pair"] != pair or metadata["exact_zero"]:
            continue
        # Original seven channels were already rendered. Mixed currents and all
        # additional SU(3) components, as well as every triple, are new here.
        if len(metadata["pattern"]) == 2 and metadata["name"] in r.PATTERNS:
            continue
        with gzip.open(metadata["path"], "rb") as stream:
            record = pickle.load(stream)
        result[key] = (record, prepare_graph(record["graph"]))
    return result


def integrate_position(job, reduction_order=None):
    """Integrate all new channels using one shared radial cache per order."""
    output, pair, regulator, epsilon, alpha, position, index, orders = job
    signature = (pair, regulator, epsilon, tuple(alpha), tuple(position), orders,
                 "factored-weights-v2-identical-node-rule")
    if reduction_order is not None:
        signature += ("ordered-r1-arithmetic", reduction_order[1])
    identity = hashlib.sha256(repr(signature).encode()).hexdigest()[:20]
    cache_directory=Path(output)/"temporary_positions";cache_directory.mkdir(exist_ok=True)
    cache_path=cache_directory/f"{pair}_{regulator}_{index}_{identity}.npz"
    if cache_path.exists():
        with np.load(cache_path) as archive:
            keys=[key.removesuffix("__values") for key in archive.files if key.endswith("__values")]
            return index,{key:(archive[key+"__values"],archive[key+"__arithmetic"]) for key in keys}
    source = numerical_records(output, pair)
    answer = {}
    for oi, order in enumerate(orders):
        radial = ReusedBesselRadial(alpha, position, ir=.01, uv=1000.,
            epsilon=epsilon, regulator=regulator, order=order,
            max_cache_bytes=384*1024**2)
        # Consecutive powers share one expensive alpha-dependent weight matrix.
        # Sorting changes neither the independent integral nor graph arithmetic.
        symbols = {symbol for _, plan in source.values() for symbol in plan.radial_symbols}
        def cache_order(symbol):
            degree, power, wave = symbol
            radius = abs(sum(v*z for v,z in zip(wave, position)))
            panels = max(1, int(np.ceil((radial.uv-radial.ir)*radius/np.pi)))
            return panels, degree, power, wave
        for symbol in sorted(symbols, key=cache_order): radial.radial(symbol)
        for key, (record, prepared) in source.items():
            evaluator = radial
            if reduction_order is not None:
                evaluator = OrderedRadialReduction(radial, reduction_order[0][key])
            value, detail = evaluate_dag_native(record["graph"], evaluator, prepared=prepared)
            if oi == 0:
                answer[key] = (np.zeros((2, len(record["graph"].outputs), len(alpha)), complex),
                    np.zeros((2, len(record["graph"].outputs), len(alpha)), float))
            factor = record["factor"]
            answer[key][0][oi] = value*factor
            answer[key][1][oi] = detail["roundoff_indicator"]*abs(factor)
    packed={key+suffix:values[i] for key,values in answer.items()
        for i,suffix in enumerate(("__values","__arithmetic"))}
    np.savez_compressed(cache_path,**packed)
    return index, answer


def normalize_and_aggregate(values, arithmetic, metadata, alpha, widths, positions):
    """Complex conformal scaling followed by the same finite-bank RMS as before.

    Nonzero constant reference: relative RMS. Zero reference: engineering-scaled
    absolute RMS. In particular a zero CFT reference does not discard a nonzero
    finite-regulator channel. No connected subtraction is performed.
    """
    constant = complex(*metadata["reference_constant"])
    factor = h.scale(metadata["pattern"], positions)
    if abs(constant) > 1e-12:
        factor = factor/constant
        target = 1.
        metric = "relative population RMS after complex conformal scaling"
    else:
        target = 0.
        metric = "dimensionless absolute population RMS; zero continuum reference"
    low, high = values[0]*factor, values[1]*factor
    indicator = abs(high-low)+(arithmetic[0]+arithmetic[1])*abs(factor)
    error = np.empty((len(alpha), len(widths)))
    sensitivity = np.empty_like(error)
    for start in range(0, len(widths), 24):
        selected = widths[start:start+24]
        with np.errstate(under="ignore"):
            error[:, start:start+24] = 10.**r.log_rms(r.horner(high, selected)-target)
            sensitivity[:, start:start+24] = 10.**r.log_rms(r.horner(indicator, selected))
    sensitivity += 128*np.finfo(float).eps*np.maximum(1., error)
    valid = (sensitivity < .01*error) | ((error == 0) & (sensitivity == 0))
    if not np.isfinite(error).all() or not np.isfinite(sensitivity).all():
        raise ArithmeticError("Nonfinite integration: "+metadata["name"])
    data = dict(E=error, numerical_sensitivity=sensitivity, valid=valid,
        alpha=alpha, L=widths, **r.optimal_sets(error, sensitivity, alpha))
    # Tiny, reproducible evidence for the alpha drift survives data cleanup.
    # E^2 coefficients include signed cross terms, unlike separate bias norms.
    residual = high.copy(); residual[0] -= target
    common_scale = np.max(abs(residual), axis=(0, 2))
    common_scale = np.maximum(common_scale, np.finfo(float).tiny)
    residual /= common_scale[None, :, None]
    polynomial = np.zeros((2*len(residual)-1, len(alpha)))
    for i in range(len(residual)):
        for j in range(len(residual)):
            polynomial[i+j] += np.mean((residual[i]*residual[j].conjugate()).real, axis=-1)
    return data, (polynomial, 2*np.log10(common_scale)), metric


def exact_zero_data(alpha, widths):
    zero = np.zeros((len(alpha), len(widths)))
    return dict(E=zero, numerical_sensitivity=zero.copy(), valid=np.ones_like(zero, bool),
        alpha=alpha, L=widths, **r.optimal_sets(zero, zero, alpha))


def evaluate_target(output, pair, workers, progress, smoke=False):
    protocol = json.loads((output/"higher_protocol.json").read_text())
    registry = json.loads((output/"channel_registry.json").read_text())
    expected = 2*len(h.campaign_patterns(pair, protocol))
    if sum(x["pair"] == pair for x in registry.values()) != expected:
        raise RuntimeError("Compilation is incomplete for target "+pair)
    alpha = np.asarray(protocol["alpha"])
    widths = np.asarray(protocol["L"], dtype=np.int64)
    positions = np.asarray([[complex(*z) for z in p] for p in protocol["positions"]])
    if smoke:
        alpha, widths, positions = alpha[[30, 54, 70]], np.array([1, 256, 262144]), positions[:2]
    epsilons = h.campaign_epsilons(protocol)[pair]
    kept = {key: x for key, x in registry.items() if x["pair"] == pair and not x["exact_zero"]
        and (len(x["pattern"]) == 3 or x["name"] not in r.PATTERNS)}
    checkpoint = output/("smoke_grids" if smoke else "temporary_grids")
    checkpoint.mkdir(exist_ok=True)
    recomputed = False
    for ri, regulator in enumerate(r.REGULATORS, 1):
        reduction_order = None
        if pair == "23" and ri == 1 and protocol.get("paper_ttt"):
            reduction_order = paper_r1_reduction_order()
        stamp = checkpoint/f"{pair}_R{ri}_complete.json"
        expected_grids = [checkpoint/f"{key}_R{ri}.npz" for key in kept]
        if stamp.exists() and all(path.exists() for path in expected_grids):
            previous_order = json.loads(stamp.read_text()).get("ordered_reduction_sha256")
            requested_order = reduction_order[1] if reduction_order is not None else None
            if previous_order == requested_order:
                continue
        recomputed = True
        collected = {}
        jobs = [(str(output), pair, regulator, epsilons[regulator]["epsilon_B"],
            alpha, p, i, (24, 40)) for i, p in enumerate(positions)]
        with progress.task(f"Integrate SU({pair[0]})_{pair[1]} R{ri}: all new channels", total=len(jobs), unit="position triples") as task:
            with ProcessPoolExecutor(max_workers=workers) as pool:
                futures = [pool.submit(integrate_position, job, reduction_order) for job in jobs]
                for future in as_completed(futures):
                    index, result = future.result()
                    for key, (values, arithmetic) in result.items():
                        if key not in collected:
                            collected[key] = (np.zeros(values.shape+(len(positions),), complex),
                                np.zeros(arithmetic.shape+(len(positions),), float))
                        collected[key][0][..., index] = values
                        collected[key][1][..., index] = arithmetic
                    task.advance()
        polynomials, diagnostics = {}, {}
        for key, metadata in kept.items():
            data, polynomial, metric = normalize_and_aggregate(*collected[key], metadata,
                alpha, widths, positions)
            np.savez_compressed(checkpoint/f"{key}_R{ri}.npz", **data)
            polynomials[key] = polynomial[0]
            polynomials[key+"_log10_scale"] = polynomial[1]
            diagnostics[key] = dict(metric=metric, max_relative_sensitivity=float(np.max(
                np.divide(data["numerical_sensitivity"], data["E"], out=np.zeros_like(data["E"]), where=data["E"] > 0))),
                invalid_cells=int((~data["valid"]).sum()), summary=pub.describe(data))
        np.savez_compressed(output/f"{pair}_R{ri}_error_polynomials{'_smoke' if smoke else ''}.npz",
            alpha=alpha, L=widths, **polynomials)
        r.write_json(stamp, dict(completed=True, pair=pair, regulator=regulator,
            epsilon=epsilons[regulator]["epsilon_B"], orders=[24, 40], positions=len(positions),
            shape=[len(alpha), len(widths)], channels=diagnostics,
            backend="existing native ordered binary64 DAG; same radial nodes with factored exponential weights",
            ordered_reduction_sha256=reduction_order[1] if reduction_order is not None else None,
            numerical_source_sha256=r.sha(Path(__file__))))
        # The aggregate checkpoint now replaces these resumable transient files.
        for path in (output/"temporary_positions").glob(f"{pair}_{regulator}_*.npz"):
            path.unlink()
    return recomputed


def wait_for_compilation(output, pair, progress):
    """Wait for the already-running compiler without starting duplicate jobs."""
    expected = 2*len(h.patterns(pair))
    with progress.task("Await certified SU("+pair[0]+")_"+pair[1]+" readouts", total=None, unit="new certificates") as task:
        last_count = 0
        while True:
            try:
                registry = json.loads((output/"channel_registry.json").read_text())
                count = sum(x["pair"] == pair for x in registry.values())
            except (FileNotFoundError, json.JSONDecodeError):
                time.sleep(2)
                continue
            if count > last_count:
                task.advance(count-last_count); last_count=count
            if count == expected: return
            time.sleep(15)


def latex_operator(pattern):
    return "".join("T" if op == "T" else "J^{"+op[1:]+"}" for op in pattern)


def caption(pair, pattern, bank, epsilons):
    observable = h.name(pattern); stem = f"su{pair[0]}_k{pair[1]}_{observable}"
    lines = [r"\begin{figure}[p]\centering"]
    for ri in (1, 2, 3):
        for side in ("W", "C"):
            lines += [r"\begin{subfigure}[t]{.48\textwidth}\centering",
                r"\includegraphics[width=\linewidth]{panels/"+f"{stem}_{side}_R{ri}.pdf"+"}",
                r"\caption{$\mathrm "+side+f"$, $R^{ri}$: "+pub.optimum_label(pub.describe(bank[side, ri]))+".}",
                r"\label{fig:higher-"+stem+f"-{side}-R{ri}"+"}", r"\end{subfigure}"]
            if side == "W": lines.append(r"\hfill")
        # Leave room for the full protocol caption at the paper's text height.
        lines.append(r"\par\smallskip")
    lines.append(r"\input{scale_"+stem+".tex}")
    n, k = map(int, pair)
    c = h.reference(pair, pattern, (.4+.2j, -.1+.3j, .21-.43j))*h.scale(pattern, np.array([.4+.2j, -.1+.3j, .21-.43j]))
    metric = (r"Relative population RMS $E=\operatorname{RMS}_s|S_h\mu_s/\mathcal C_O-1|$" if abs(c)>1e-12 else
        r"Dimensionless absolute population RMS $E=\operatorname{RMS}_s|S_h\mu_s|$ (zero continuum reference)")
    text = (r"$\langle "+latex_operator(pattern)+r"\rangle$: $\mathrm W=SU("+str(n)+")_"+str(k)
        +r"$ versus $\mathrm C=SU("+str(n*k)+r")_1/SU("+str(k)+")_"+str(n)+"$. "+metric+". "
        +r"For two points $S_h=z_{12}^{h_1+h_2}$; for three points $S_h=z_{12}^{h_1+h_2-h_3}z_{13}^{h_1+h_3-h_2}z_{23}^{h_2+h_3-h_1}$, with $h_T=2$, $h_J=1$ and $\mathcal C_O=S_h\mu_{\rm CFT}$. "
        +r"Original 64 ordered unit-disk pairs, augmented by fixed independent third points; no separation cut. "
        +r"Shared frequencies and scalar phases; asymmetric draft ghosts; full same-parent affine stress subtraction. "
        +r"$p_-=.01$, $p_+=1000$; fixed TT-selected damping for $R^1,R^2,R^3$: "
        +", ".join(f"{epsilons[x]['epsilon_B']:.12g}" for x in r.REGULATORS)+". "
        +r"91 sampled $\alpha\in[-1.5,1.5]$, 301 distinct integer $L\in[1,2^{18}]$. "
        +r"Viridis shows $\log_{10}E$ on one unclipped scale across all six panels; white denotes resolved unique sampled minima and hatching the strict 5\%-RMS region. "
        +r"Stippling flags a numerical-sensitivity indicator exceeding 1\% of $E$. "
        +r"Subcaption intervals describe the optimum's range across widths, not its uncertainty; $\dagger$ marks omitted unresolved widths. Exact zeros are gray and all $\alpha$ are tied. "
        +r"Ordinary population moments, not connected moments or network-sample variances.")
    lines += [r"\caption{"+text+"}",r"\label{fig:higher-"+stem+"}",r"\end{figure}\clearpage"]
    return "\n".join(lines)+"\n"


def render_target(output, pair, progress, force=False):
    registry = json.loads((output/"channel_registry.json").read_text())
    protocol = json.loads((output/"higher_protocol.json").read_text())
    alpha, widths = np.asarray(protocol["alpha"]), np.asarray(protocol["L"])
    epsilons = h.campaign_epsilons(protocol)[pair]
    patterns = [pattern for pattern in h.campaign_patterns(pair, protocol) if
        (len(pattern) == 3 or h.name(pattern) not in r.PATTERNS)
        and any(not registry[pair+"_"+side+"_"+h.name(pattern)]["exact_zero"] for side in ("W", "C"))]
    directory = output/"figures"; (directory/"panels").mkdir(parents=True, exist_ok=True)
    style = r.DESTINATION.parents[1] / "jheppub.sty"
    if style.exists():
        shutil.copy2(style, directory / "jheppub.sty")
    manifest_path = output/"extended_figure_manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else []
    if force:
        backup=manifest_path.with_name("extended_figure_manifest.before_rerender.json")
        if manifest_path.exists() and not backup.exists(): shutil.copy2(manifest_path,backup)
        manifest=[row for row in manifest if row["pair"]!=pair]
    with progress.task(f"Render SU({pair[0]})_{pair[1]} nonzero channel families", total=len(patterns), unit="six-panel figures") as task:
        for pattern in patterns:
            observable = h.name(pattern); stem = f"su{pair[0]}_k{pair[1]}_{observable}"
            if any(row["stem"] == stem for row in manifest):
                task.advance(); continue
            bank = {}
            for side in ("W", "C"):
                record = registry[pair+"_"+side+"_"+observable]
                for ri in (1, 2, 3):
                    if record["exact_zero"]:
                        bank[side, ri] = exact_zero_data(alpha, widths)
                    else:
                        with np.load(output/"temporary_grids"/f"{pair}_{side}_{observable}_R{ri}.npz") as archive:
                            bank[side, ri] = {key: archive[key] for key in archive.files}
            display = pub.display_for(bank)
            pub.LABELS[observable] = latex_operator(pattern)
            pub.shared_scale(directory, observable, display)
            (directory/f"scale_{stem}.tex").write_text((directory/f"scale_{observable}.tex").read_text(), encoding="utf-8")
            panels = []
            for (side, ri), data in bank.items():
                path = directory/"panels"/f"{stem}_{side}_R{ri}.pdf"
                pub.windowed_panel(data, path, display, (-1.5, 1.5))
                panels.append(dict(side=side, regulator=ri, source=str(path), sha256=r.sha(path),
                    filename=f"{observable.lower()}_{side}_su{pair[0]}_k{pair[1]}_R{ri}.pdf",
                    summary=pub.describe(data), invalid_cells=int((~data["valid"]).sum())))
            fragment = caption(pair, pattern, bank, epsilons)
            (directory/(stem+".tex")).write_text(pub.preamble()+fragment+r"\end{document}", encoding="utf-8")
            if style.exists():
                pub.compile_tex(directory, stem)
            record = dict(pair=pair, pattern=pattern, observable=observable, stem=stem,
                filename=f"{observable.lower()}_su{pair[0]}_k{pair[1]}.pdf", panels=panels, display=display)
            manifest.append(record); r.write_json(manifest_path, manifest)
            task.advance()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=h.OUTPUT)
    parser.add_argument("--pairs", nargs="+", choices=("23", "24", "34"))
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--stage", choices=("all", "evaluate", "render"), default="all")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--wait-compiled", action="store_true")
    args = parser.parse_args(); output = args.output.resolve()
    protocol = json.loads((output / "higher_protocol.json").read_text())
    args.pairs = args.pairs or protocol["targets"]
    started = time.perf_counter()
    with r.progress_run("Complete current/stress publication extension", "Fixed law and damping; full nonzero two-/three-point catalogue") as progress:
        for pair in args.pairs:
            if args.wait_compiled: wait_for_compilation(output, pair, progress)
            recomputed = args.stage != "render" and evaluate_target(output, pair, args.workers, progress, args.smoke)
            if args.stage != "evaluate" and not args.smoke:
                render_target(output, pair, progress, force=recomputed)
    r.write_json(output/("smoke_status.json" if args.smoke else "extended_status.json"),
        dict(completed=True, stage=args.stage, pairs=args.pairs, seconds=time.perf_counter()-started))


if __name__ == "__main__":
    main()
