"""Complete independent two-/three-point channels with the existing NN engine.

Canonical operator multisets cover ordered correlators by permuting insertion
arguments. Exact zero certificates, not a small numerical observation, decide
which channels are omitted. The selected TT damping values are never retuned.
"""
from __future__ import annotations
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
from itertools import combinations_with_replacement
import gzip
import hashlib
import json
from pathlib import Path
import pickle
import os
import time
import traceback
import numpy as np
import reproduce_finite_width_figures as r
from full_rank_bank import reference_metadata
from continuum_checks import continuum_moment

OUTPUT = r.BASE.parent/"tmp/higher-correlators"


def name(pattern):
    return "".join(pattern)


def labels(pair):
    return ("T",)+tuple("J"+str(i) for i in range(1, int(pair[0])**2))


def patterns(pair):
    return tuple(pattern for length in (2, 3)
        for pattern in combinations_with_replacement(labels(pair), length))


def campaign_patterns(pair, protocol):
    return (("T", "T", "T"),) if protocol.get("paper_ttt") else patterns(pair)


def campaign_epsilons(protocol):
    source = Path(protocol["epsilon_source"])
    if not source.exists():
        source = r.MATCHED_DAMPING
    if r.sha(source) != protocol["epsilon_sha256"]:
        raise ValueError("TT-selected regulator inputs differ from the frozen protocol")
    return json.loads(source.read_text())


def scale(pattern, positions):
    """Dimensionless three-point tensor factor, retaining all complex phases."""
    positions = np.asarray(positions)
    weights = [2 if label == "T" else 1 for label in pattern]
    if len(pattern) == 2:
        return (positions[..., 0]-positions[..., 1])**sum(weights)
    h1, h2, h3 = weights
    return ((positions[..., 0]-positions[..., 1])**(h1+h2-h3)
        *(positions[..., 0]-positions[..., 2])**(h1+h3-h2)
        *(positions[..., 1]-positions[..., 2])**(h2+h3-h1))


def reference(pair, pattern, positions):
    return continuum_moment(reference_metadata(*map(int, pair)), pattern, positions[:len(pattern)])


def cache_path(output, pair, side, pattern):
    return Path(output)/"compiled_readouts"/f"{pair}_{side}_{name(pattern)}.pkl.gz"


@lru_cache(maxsize=3)
def models(pair):
    return r.construct_models(pair)


def init_worker():
    r.select("gmpy2")


class ChannelLog:
    """Worker stage records; the parent retains the sole remote reporter."""
    def __init__(self, path, pair, side, pattern):
        self.path=path;self.started=time.time()
        self.metadata=dict(pair=pair,side=side,pattern=pattern,pid=os.getpid())

    def write(self,phase,**detail):
        r.write_json(self.path,dict(**self.metadata,phase=phase,elapsed_seconds=time.time()-self.started,**detail))

    def tqdm(self,iterable,desc,unit):
        total=len(iterable) if hasattr(iterable,"__len__") else None
        self.write(desc,completed=0,total=total,unit=unit)
        for count,item in enumerate(iterable,1):
            yield item
            self.write(desc,completed=count,total=total,unit=unit)


def _compile_one(job, log):
    pair, side, pattern = job
    started = time.perf_counter()
    # Reuse the exact first-stage compiled expressions and graphs when present.
    previous_path = r.OUTPUT / "compiled_readouts" / f"readouts_{pair}.pkl"
    previous = r.readouts(str(r.OUTPUT), pair) if len(pattern) == 2 and previous_path.exists() else {}
    if (side, name(pattern)) in previous:
        observable, factor, graph = previous[side, name(pattern)]
        reused = True
    else:
        log.write("Build actual readout circuit")
        engine, model = models(pair)[side]
        override_path=log.path.parent.parent/"compilation_resource_overrides.json"
        overrides=json.loads(override_path.read_text()) if override_path.exists() else {}
        max_nodes=overrides.get(pair+"_"+side+"_"+name(pattern),{}).get("max_nodes",2000000)
        observable, factor = r.compile_moment(engine, model, pattern, "shared",
            max_nodes=max_nodes, elimination_order="minimum-overlap",reporter=log)
        log.write("Compile exact frequency graph",conditional_terms=len(observable.expression))
        graph = r.frequency_graph(observable)
        reused = False
    exact_zero = all(graph.nodes[root][0] == "zero" for root in graph.outputs)
    zero_reason = ("conditional amplitude polynomial identically zero" if not observable.expression else
        "all exact finite-index graph outputs identically zero") if exact_zero else None
    points = ((.4+.2j, -.1+.3j, .21-.43j), (-.61+.04j, .17-.33j, .34+.19j))
    log.write("Check actual field polynomial against fresh affine references")
    residual = 0.
    constants = []
    for positions in points:
        actual = r.gaussian_continuum(observable, positions)*factor
        expected = reference(pair, pattern, positions)
        residual = max(residual, abs(actual-expected)/max(1., abs(expected)))
        constants.append(expected*scale(pattern, np.asarray(positions[:len(pattern)])))
    if residual > 1e-8:
        raise ArithmeticError(f"Actual field/reference mismatch: {pair} {side} {pattern}: {residual:g}")
    if abs(constants[0]-constants[1]) > 1e-8:
        raise ArithmeticError("Three-point kinematic reference is not constant")
    return dict(pair=pair, side=side, pattern=pattern, name=name(pattern),
        observable=observable, factor=factor, graph=graph, exact_zero=exact_zero,
        zero_reason=zero_reason, reused_previous=reused, reference_constant=complex(constants[0]),
        continuum_residual=float(residual), seconds=time.perf_counter()-started)


def compile_one(job):
    pair,side,pattern=job[:3]
    output=Path(job[3]) if len(job)>3 else OUTPUT
    directory=output/"compilation_jobs";directory.mkdir(exist_ok=True)
    log=ChannelLog(directory/f"{pair}_{side}_{name(pattern)}.json",pair,side,pattern)
    try:
        result=_compile_one((pair,side,pattern),log)
        log.write("completed",exact_zero=result["exact_zero"])
        return result
    except BaseException as error:
        log.write("failed",error_type=type(error).__name__,error=str(error),traceback=traceback.format_exc())
        raise


def record_metadata(record,target):
    metadata={key:value for key,value in record.items() if key not in ("observable","factor","graph","reference_constant")}
    metadata.update(path=str(target),sha256=r.sha(target),bytes=target.stat().st_size,
        factor=[record["factor"].real,record["factor"].imag],
        reference_constant=[record["reference_constant"].real,record["reference_constant"].imag],
        graph_nodes=len(record["graph"].nodes),inverse_width_degree=len(record["graph"].outputs)-1,
        conditional_terms=len(record["observable"].expression))
    return metadata


def compile_all(output, workers, progress):
    directory = output/"compiled_readouts"; directory.mkdir(exist_ok=True)
    index_path = output/"channel_registry.json"
    registry = json.loads(index_path.read_text()) if index_path.exists() else {}
    protocol = json.loads((output / "higher_protocol.json").read_text())
    jobs = [(pair, side, pattern, str(output)) for pair in protocol["targets"]
            for side in ("W", "C") for pattern in campaign_patterns(pair, protocol)]
    for pair,side,pattern,_ in jobs:
        key=pair+"_"+side+"_"+name(pattern);path=cache_path(output,pair,side,pattern)
        if key not in registry and path.exists():
            with gzip.open(path,"rb") as stream:record=pickle.load(stream)
            registry[key]=record_metadata(record,path)
    r.write_json(index_path,registry)
    missing = [job for job in jobs if not cache_path(output, *job[:3]).exists()]
    if missing:
        failures={}
        with progress.task("Compile and certify all independent current/stress channels", total=len(missing), unit="moments") as task:
            with ProcessPoolExecutor(max_workers=workers, initializer=init_worker) as pool:
                futures = {pool.submit(compile_one, job):job for job in missing}
                for future in as_completed(futures):
                    try:record = future.result()
                    except BaseException as error:
                        job=futures[future];key=job[0]+"_"+job[1]+"_"+name(job[2])
                        failures[key]=dict(error_type=type(error).__name__,error=str(error))
                        r.write_json(output/"compilation_failures.json",failures)
                        continue
                    pair, side, pattern = record["pair"], record["side"], record["pattern"]
                    target = cache_path(output, pair, side, pattern)
                    with gzip.open(target, "wb", compresslevel=6) as stream:
                        pickle.dump(record, stream, protocol=5)
                    metadata = record_metadata(record,target)
                    registry[pair+"_"+side+"_"+name(pattern)] = metadata
                    r.write_json(index_path, registry)
                    task.advance()
            if failures:raise RuntimeError("Readout failures recorded in compilation_failures.json")
    return registry


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--stage", choices=("compile",), default="compile")
    parser.add_argument("--paper-ttt", action="store_true", help="Compile only the two readouts for Figure 5")
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    protocol_path = output/"higher_protocol.json"
    old_protocol = json.loads(r.HEATMAP_GRID.read_text())
    pairs = r.configuration()[1]["disk_primary"]
    rng = np.random.default_rng(2026102803)
    third = np.sqrt(rng.random(64))*np.exp(2j*np.pi*rng.random(64))
    positions = np.column_stack((pairs, third))
    protocol = dict(targets=["23", "24", "34"], current_counts={"23": 3, "24": 3, "34": 8},
        operators="T plus all currents", independent_patterns="combinations with replacement; ordered cases by joint operator/position permutation",
        alpha=old_protocol["alpha"], L=old_protocol["L"],
        positions=[[[z.real, z.imag] for z in p] for p in positions], third_position_seed=2026102803,
        position_rule="original 64 ordered unit-disk pairs plus independent area-uniform third point; no separation cut",
        epsilon_source=str(r.MATCHED_DAMPING), epsilon_sha256=r.sha(r.MATCHED_DAMPING),
        readout_law="unchanged shared W/shared phases/draft asymmetric; actual same-parent coset stress",
        zero_policy="omit only exact conditional-polynomial or finite-index graph zeros", compile_order="minimum-overlap",
        core_hashes={str(p): r.sha(p) for p in (r.CORE/"full_rank_moments.py", r.CORE/"readout_circuit.py", r.CORE/"shared_coefficients.py", r.CORE/"pair_block_graph.py", r.CORE/"radial_cache.py")})
    if args.paper_ttt:
        protocol.update(targets=["23"], current_counts={"23": 3}, paper_ttt=True)
    if protocol_path.exists() and json.loads(protocol_path.read_text()) != protocol:
        raise ValueError("Protocol changed; select a new output directory")
    r.write_json(protocol_path, protocol)
    started = time.perf_counter()
    with r.progress_run("Full current/stress channel extension", "All currents; exact zero certificates and retained compiled readouts") as progress:
        registry = compile_all(output, args.workers, progress)
    counts = {pair: {arity: sum(record["pair"] == pair and len(record["pattern"]) == int(arity) and not record["exact_zero"] for record in registry.values()) for arity in ("2", "3")} for pair in ("23", "24", "34")}
    r.write_json(output/"compilation_status.json", dict(completed=True, seconds=time.perf_counter()-started,
        total_moments=len(registry), nonzero_per_target_arity=counts))
    print(json.dumps(counts, indent=2))


if __name__ == "__main__":
    main()
