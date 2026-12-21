"""Produce TTTT and TTTTT with the existing bosonic finite-width machinery.

Readouts, amplitudes, sharing, regulators and same-parent affine subtraction
come from the retained project implementation. Only the observable order,
additional insertion coordinates, benchmark and publication adapter are new.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
from fractions import Fraction
import gzip
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import pickle
import time
import traceback
from types import SimpleNamespace

import numpy as np
import higher_correlators as h
import reproduce_finite_width_figures as r
from cached_moment_engine import CachedCheckpointReducer
from circuit_moments import MomentReducer
from full_rank_bank import operator
from shared_coefficients import CompiledObservable
from stress_highpoint_reference import target, reference_checks
from streamed_moment_reducer import StreamedCheckpointReducer

HERE = Path(__file__).resolve().parent
OUTPUT = HERE/"finite-width-stress-four-five-20261029-v1"
PAIRS = ("23", "24", "34")


class KernelBudgetReducer(CachedCheckpointReducer):
    """Preserve a chosen exact kernel-normalization budget across compaction."""
    def __init__(self,*args,kernel_expansion_limit=4096,**kwargs):
        self.kernel_expansion_limit=kernel_expansion_limit
        super().__init__(*args,**kwargs)
        self.engine.kernel_product_limit=kernel_expansion_limit

    def compact(self,root):
        result=super().compact(root)
        self.engine.kernel_product_limit=self.kernel_expansion_limit
        return result

    def restore(self):
        result=super().restore()
        self.engine.kernel_product_limit=self.kernel_expansion_limit
        return result


class ExpandedCheckpointReducer(KernelBudgetReducer):
    """Select the already implemented expanded species-elimination method."""
    def integrate_species(self,root,species):
        return MomentReducer.integrate_species_expanded(self,root,species)


def write_atomic(path, record):
    building=path.with_suffix(path.suffix+f".{os.getpid()}.building")
    r.write_json(building,record)
    # Windows readers/antivirus may briefly hold the destination without delete
    # sharing. Retry the rename; do not change or rerun the scientific work.
    for attempt in range(12):
        try:
            building.replace(path)
            return
        except PermissionError:
            if attempt==11:raise
            time.sleep(min(.025*2**attempt,.25))


class WorkerTask:
    """Local stage journal; all remote reporting stays in the parent process."""
    def __init__(self, journal, description, total, unit):
        self.journal,self.description,self.total,self.unit=journal,description,total,unit
        self.completed=0
        self.update()

    def update(self, completed=None, **ignored):
        if completed is not None:self.completed=completed
        self.journal.write(self.description,completed=self.completed,total=self.total,unit=self.unit)

    def advance(self, amount=1):
        self.completed+=amount;self.update()

    def complete(self):self.journal.write(self.description,completed=self.completed,total=self.total,status="completed")
    def fail(self):self.journal.write(self.description,completed=self.completed,total=self.total,status="failed")
    def cancel(self):self.journal.write(self.description,completed=self.completed,total=self.total,status="cancelled")


class WorkerJournal(h.ChannelLog):
    def write(self, phase, **detail):
        try:
            write_atomic(self.path,dict(**self.metadata,phase=phase,
                                       elapsed_seconds=time.time()-self.started,**detail))
        except PermissionError:
            # An observation journal must not invalidate an exact computation.
            # The successful readout is still returned to the parent for its
            # authoritative registry and progress update.
            pass

    def task(self, description, total=None, unit="items"):
        return WorkerTask(self,description,total,unit)

    def tqdm(self, iterable, desc, unit):
        total=len(iterable) if hasattr(iterable,"__len__") else None
        last=0.
        for count,item in enumerate(iterable,1):
            yield item
            now=time.monotonic()
            if now-last>1. or count==total:
                self.write(desc,completed=count,total=total,unit=unit);last=now


def protocol(output):
    """Extend the saved triples with fixed independent disk points; no new cut."""
    prior=json.loads((h.OUTPUT/"higher_protocol.json").read_text())
    triples=np.array([[complex(*z) for z in row] for row in prior["positions"]])
    extra=[]
    for seed in (2026102904,2026102905):
        rng=np.random.default_rng(seed)
        extra.append(np.sqrt(rng.random(64))*np.exp(2j*np.pi*rng.random(64)))
    positions=np.column_stack((triples,*extra))
    record=dict(scope="Bosonic Wakimoto reference/presentation extension only",
        pairs=list(PAIRS),patterns=[list("TTTT"),list("TTTTT")],
        alpha=prior["alpha"],L=prior["L"],positions=[[[z.real,z.imag] for z in row] for row in positions],
        position_rule="Original 64 pairs and saved third points; independent area-uniform fourth/fifth points; no cut",
        additional_position_seeds=[2026102904,2026102905],
        prior_protocol_sha256=r.sha(h.OUTPUT/"higher_protocol.json"),
        epsilon_source=prior["epsilon_source"],epsilon_sha256=prior["epsilon_sha256"],
        ir=.01,uv=1000.,orders=[24,40],sharing=prior["readout_law"],
        metric="RMS_s |mu_neural(L,alpha;positions_s)/mu_CFT(positions_s)-1|, complex ordinary moments",
        numerical_intercept="Existing endpoint-controlled GaussianReadoutEvaluator for the identical regulated c0; all j>=1 native graph coefficients retained",
        connected_subtraction=False,core_hashes=prior["core_hashes"])
    assert len(record["alpha"])==91 and len(set(record["L"]))==301
    assert all(r.sha(r.CORE / Path(path).name) == digest for path, digest in record["core_hashes"].items())
    path=output/"stress_protocol.json"
    if path.exists() and json.loads(path.read_text())!=record:
        previous=json.loads(path.read_text())
        extended=dict(previous,numerical_intercept=record["numerical_intercept"])
        if extended!=record:
            raise ValueError("The frozen stress protocol differs; use a new output directory")
        # Only the small preflight has run. Record this numerical stabilization
        # before the production sweep; none of the finite-law definitions change.
        backup=output/"stress_protocol.before_precision_preflight.json"
        if not backup.exists():r.write_json(backup,previous)
        r.write_json(output/"precision_preflight_protocol_change.json",dict(
            change="Stable evaluation route for the identical regulated degree-zero coefficient",
            finite_readout_changed=False,finite_inverse_width_terms_removed=False,
            prior_protocol_sha256=r.sha(backup)))
    r.write_json(path,record)
    return record


def recover_registry(output):
    """Recover completed worker receipts without unpickling large graphs."""
    index=output/"channel_registry.json"
    try:registry=json.loads(index.read_text()) if index.exists() else {}
    except json.JSONDecodeError:registry={}
    for path in (output/"compilation_jobs").glob("*.json"):
        try:record=json.loads(path.read_text())
        except json.JSONDecodeError:continue
        if record.get("phase")!="completed" or not Path(record.get("path","")).is_file():continue
        key=record["pair"]+"_"+record["side"]+"_"+record["name"]
        if r.sha(record["path"])!=record["sha256"]:raise IOError("Completed readout hash changed: "+key)
        registry[key]={k:v for k,v in record.items() if k not in ("phase","pid","elapsed_seconds")}
    return registry


def guarded_frequency_graph(observable,maximum,log,checkpoint_directory=None,source_sha256=None):
    """The same pair partitions with exact live-root compaction and restart."""
    from compact_pair_frequency import compile_pairs
    return compile_pairs(observable.expression,observable.insertions,reporter=log,
        max_nodes=maximum,checkpoint_directory=checkpoint_directory,
        context=dict(conditional_readout_sha256=source_sha256))


def job_journal(output,pair,side,number,order,method,kernel_limit,streaming_threshold,charged,flatten=False):
    """Keep concurrent, mathematically equivalent execution trials distinct."""
    suffix=f"_{order}_{method}_k{kernel_limit}"
    if method=="streamed":suffix+=f"_v{4 if flatten else 3}_s{streaming_threshold}"
    if charged:suffix+="_charged"
    return Path(output)/"compilation_jobs"/(f"{pair}_{side}_{'T'*number}"+suffix+".json")


def compile_one(job):
    output,pair,side,number,order,max_nodes,*selection=job
    method=selection[0] if selection else "demand"
    kernel_limit=selection[1] if len(selection)>1 else 4096
    streaming_threshold=selection[2] if len(selection)>2 else 500000
    charged=selection[3] if len(selection)>3 else False
    max_local_terms=selection[4] if len(selection)>4 else 50000
    flatten=selection[5] if len(selection)>5 else False
    output=Path(output);pattern=tuple("T"*number);key=f"{pair}_{side}_{''.join(pattern)}"
    log=WorkerJournal(job_journal(output,pair,side,number,order,method,kernel_limit,streaming_threshold,charged,flatten),pair,side,pattern)
    started=time.perf_counter();r.select("gmpy2")
    try:
        directory=output/"rolling_checkpoints"/(key+"_"+order+("_expanded" if method=="expanded" else "")
            +(f"_streamed-v{4 if flatten else 3}-{streaming_threshold}" if method=="streamed" else "")
            +(f"_kernel{kernel_limit}" if kernel_limit!=4096 else ""))
        if charged:directory=directory.with_name(directory.name+"_charged")
        directory.mkdir(parents=True,exist_ok=True)
        bundle=directory/"readout_bundle.pkl.gz"
        if not bundle.exists():
            log.write("Build unchanged source readout")
            engine,model=h.models(pair)[side]
            roots,scales=zip(*(operator(engine,model,name) for name in pattern))
            with gzip.open(bundle,"wb",compresslevel=6) as stream:
                pickle.dump(dict(nodes=engine.nodes,lambdas=engine.lambdas,roots=roots,scales=scales),stream,protocol=5)
        with gzip.open(bundle,"rb") as stream:frozen=pickle.load(stream)
        source=SimpleNamespace(nodes=frozen["nodes"],lambdas=frozen["lambdas"])
        context=dict(pair=pair,side=side,pattern=list(pattern),sharing="shared",order=order,
            scalar_phases="shared",ghost_convention="draft",readout_sha256=r.sha(bundle),
            core_hashes={name:r.sha(r.CORE/name) for name in ("cached_moment_engine.py","checkpoint_moments.py","circuit_moments.py","moment_circuit.py","pair_block_graph.py")})
        if method=="expanded":context["amplitude_method"]="existing integrate_species_expanded"
        if method=="streamed":
            context["amplitude_method"]=("existing recurrence with exact flattened-summand accumulation and remapping v4" if flatten
                else "existing recurrence with exact pending-root accumulation and remapping v3")
        if kernel_limit!=4096:context["kernel_expansion_limit"]=kernel_limit
        if charged:context["arithmetic_coordinates"]="existing exact u=p+q; v=q-p"
        # Larger single-worker guards need correspondingly bounded restart
        # files. Avoid repeatedly compressing a state that cannot fit the old
        # 64 MiB cap; all files remain losslessly compressed and byte-limited.
        checkpoint_budget=max(64*1024**2,8*max_nodes)
        partial_checkpoint_interval=600. if max_nodes>8000000 else 120.
        r.write_json(directory/"execution.json",dict(context=context,moment_node_guard=max_nodes,
            frequency_graph_node_guard=max_nodes,checkpoint_budget=checkpoint_budget,
            partial_checkpoint_interval_seconds=partial_checkpoint_interval,
            checkpoint_every_species=1,
            local_support_term_guard=max_local_terms,
            coefficient_memoization="Support before cache; trivial leaves bypassed; one-million-entry admission budget",
            compaction="Literal increasing relabeling of live nodes; unchanged exact operations and weights" if method=="streamed" else "Existing reducer compaction",
            execution_implementation_sha256={name:r.sha(HERE/name) for name in
                ("stress_highpoints.py","streamed_moment_reducer.py","partial_moment_checkpoint.py",
                 "compact_pair_frequency.py","packed_pair_recipes.py")},
            scientific_readout_changed=False))
        candidates=[]
        for path in directory.glob("amplitude_*.pkl.xz.json"):
            info=json.loads(path.read_text())
            if info["context"]==context and (directory/info["file"]).exists():
                candidates.append((info["completed_species"],directory/info["file"]))
        conditional=directory/"conditional_readout.pkl.gz"
        context_path=directory/"conditional_context.json"
        previous_context=(json.loads(context_path.read_text())["context"] if context_path.exists() else
                          json.loads((directory/"latest_attempt.json").read_text())["context"] if (directory/"latest_attempt.json").exists() else None)
        if conditional.exists() and previous_context==context:
            if context_path.exists() and r.sha(conditional)!=json.loads(context_path.read_text())["sha256"]:
                raise IOError("Conditional readout checkpoint hash changed")
            log.write("Reuse complete exact conditional polynomial")
            with gzip.open(conditional,"rb") as stream:compiled=pickle.load(stream)
            observable,factor=compiled["observable"],compiled["factor"]
        else:
            reducer_class=(StreamedCheckpointReducer if method=="streamed" else ExpandedCheckpointReducer if method=="expanded" else KernelBudgetReducer)
            extra=dict(streaming_threshold=streaming_threshold,maximum_overlap=order=="maximum-overlap",
                       flatten_summands=flatten,
                       partial_checkpoint_interval=partial_checkpoint_interval) if method=="streamed" else {}
            if order=="maximum-overlap" and method!="streamed":
                raise ValueError("Maximum-overlap scheduling requires the bounded streamed adapter")
            reducer=reducer_class(source,tuple(range(number)),mode="shared",
                elimination_order=order,max_nodes=max_nodes,polynomial_cache_terms=250000,
                max_local_terms=max_local_terms,
                charged=charged,
                kernel_expansion_limit=kernel_limit,
                checkpoint_directory=directory,context=context,checkpoint_every=1,
                checkpoint_budget=checkpoint_budget,resume_checkpoint=max(candidates,default=(0,None))[1],**extra)
            root=reducer.reduce(frozen["roots"],reporter=log)
            log.write("Expand exact conditional covariance polynomial")
            expression=defaultdict(Fraction)
            for monomial,weight in reducer.expand_kernels(root).items():
                groups=tuple(sorted(reducer.kernel_patterns[node][0] for node in monomial))
                expression[groups]+=weight
            observable=CompiledObservable({groups:(Fraction(weight),Fraction(0)) for groups,weight in expression.items() if weight},
                number,"shared","draft","shared",dict(conditional_terms=len(expression),species=reducer.diagnostics,
                remaining_nodes=len(reducer.engine.nodes),
                export_cache=getattr(reducer,"export_cache_info",None)))
            factor=math.prod(frozen["scales"])
            building=conditional.with_suffix(conditional.suffix+".building")
            with gzip.open(building,"wb",compresslevel=6) as stream:
                pickle.dump(dict(observable=observable,factor=factor),stream,protocol=5)
            building.replace(conditional)
            # The exported exact covariance polynomial is self-contained.
            # Release the much larger Gaussian-elimination workspace before
            # constructing the separate frequency-index graph.
            del reducer
            gc.collect()
        r.write_json(context_path,dict(context=context,sha256=r.sha(conditional)))
        log.write("Compile exact finite-index frequency graph",conditional_terms=len(observable.expression))
        graph=guarded_frequency_graph(observable,max_nodes,log,
            checkpoint_directory=directory/"frequency_checkpoint_v2",source_sha256=r.sha(conditional))
        log.write("Check full field moment against independent Virasoro reference",graph_nodes=len(graph.nodes))
        probes=[(.4+.2j,-.1+.3j,.21-.43j,-.55-.27j,.63-.16j),
                (-.61+.04j,.17-.33j,.34+.19j,-.11+.69j,.57+.48j)]
        residual=0.
        for points in probes:
            expected=complex(target(pair,points[:number]))
            if charged:
                from charged_stress_adapter import continuum_moment
                actual=continuum_moment(observable,points[:number])*factor
            else:actual=r.gaussian_continuum(observable,points[:number])*factor
            residual=max(residual,abs(actual-expected)/max(1.,abs(expected)))
        if residual>1e-8:
            raise ArithmeticError(f"Field/Virasoro mismatch: {key}: {residual:g}")
        record=dict(pair=pair,side=side,pattern=pattern,name="".join(pattern),
            observable=observable,factor=factor,graph=graph,exact_zero=False,
            continuum_residual=float(residual),seconds=time.perf_counter()-started,
            compiler_backend="existing CachedCheckpointReducer",elimination_order=order,
            amplitude_method=method,
            flattened_summand_accumulation=flatten,
            charged_coordinates=charged,
            kernel_expansion_limit=kernel_limit,
            local_support_term_guard=max_local_terms,
            within_species_compactions=(sum(d.get("within_species_compactions",0) for d in observable.diagnostics["species"])),
            resumed_monomials=(sum(d.get("resumed_monomials",0) for d in observable.diagnostics["species"])),
            readout_bundle_sha256=r.sha(bundle))
        path=h.cache_path(output,pair,side,pattern);path.parent.mkdir(exist_ok=True)
        building=path.with_suffix(path.suffix+".building")
        with gzip.open(building,"wb",compresslevel=6) as stream:pickle.dump(record,stream,protocol=5)
        building.replace(path)
        metadata={k:v for k,v in record.items() if k not in ("observable","factor","graph")}
        metadata.update(path=str(path),sha256=r.sha(path),bytes=path.stat().st_size,
            factor=[factor.real,factor.imag],graph_nodes=len(graph.nodes),conditional_terms=len(observable.expression),
            inverse_width_degree=len(graph.outputs)-1,
            reference_kind="Position-dependent ordinary Virasoro correlator; no constant reference assumed")
        log.write("completed",**{k:v for k,v in metadata.items() if k not in log.metadata})
        return key,metadata
    except BaseException as error:
        log.write("failed",error_type=type(error).__name__,error=str(error),traceback=traceback.format_exc())
        raise


def compile_all(output,pairs,numbers,sides,workers,order,max_nodes,progress,method="demand",kernel_limit=4096,streaming_threshold=500000,charged=False,max_local_terms=50000,flatten=False):
    (output/"compilation_jobs").mkdir(exist_ok=True)
    index=output/"channel_registry.json"
    registry=recover_registry(output)
    write_atomic(index,registry)
    jobs=[]
    for side in sides:
        for pair in pairs:
            for number in numbers:
                key=f"{pair}_{side}_{'T'*number}"
                if key in registry and Path(registry[key]["path"]).exists():
                    if r.sha(registry[key]["path"])!=registry[key]["sha256"]:raise IOError("Readout cache hash changed: "+key)
                else:jobs.append((str(output),pair,side,number,order,max_nodes,method,kernel_limit,streaming_threshold,charged,max_local_terms,flatten))
    # Complete the four-point catalogue before the more expensive fifth order,
    # so finished families can be integrated and inspected while later jobs run.
    jobs.sort(key=lambda job:(job[3],job[1],job[2]))
    failures={}
    if jobs:
        with progress.task("Compile full T4/T5 readouts",total=len(jobs),unit="readouts") as task:
            # Failed large circuits can remain referenced by Python memoization
            # caches. A fresh process per readout releases that execution state.
            with ProcessPoolExecutor(max_workers=workers,initializer=h.init_worker,max_tasks_per_child=1) as pool:
                pending={pool.submit(compile_one,job):job for job in jobs}
                description=None
                while pending:
                    done,_=wait(pending,timeout=1,return_when=FIRST_COMPLETED)
                    for future in done:
                        job=pending.pop(future);key=f"{job[1]}_{job[2]}_{'T'*job[3]}"
                        try:key,metadata=future.result()
                        except BaseException as error:
                            failures[key]=dict(error_type=type(error).__name__,error=str(error))
                            r.write_json(output/"compilation_failures.json",failures)
                            continue
                        registry.update(recover_registry(output))
                        registry[key]=metadata;write_atomic(index,registry);task.advance()
                        failure_path=output/"compilation_failures.json"
                        if failure_path.exists():
                            try:old_failures=json.loads(failure_path.read_text())
                            except json.JSONDecodeError:old_failures={}
                            write_atomic(failure_path,{key:value for key,value in old_failures.items() if key not in registry})
                    stages=[]
                    for job in list(pending.values()):
                        key=f"{job[1]}_{job[2]}_{'T'*job[3]}"
                        journal=job_journal(output,job[1],job[2],job[3],job[4],job[6],job[7],job[8],job[9],job[11])
                        try:info=json.loads(journal.read_text())
                        except (FileNotFoundError,json.JSONDecodeError):continue
                        if info["phase"] not in ("completed","failed"):
                            stages.append(key+": "+info["phase"]+f" {info.get('completed','')}/{info.get('total','')}")
                    current="Compile T4/T5 | "+"; ".join(stages)
                    if stages and current!=description:task.update(description=current);description=current
            if failures:raise RuntimeError("Compilation incomplete; typed failures saved in compilation_failures.json")
    registry.update(recover_registry(output));write_atomic(index,registry)
    return registry


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=OUTPUT)
    parser.add_argument("--pairs",nargs="+",choices=PAIRS,default=list(PAIRS))
    parser.add_argument("--orders",nargs="+",type=int,choices=(4,5),default=[4,5])
    parser.add_argument("--sides",nargs="+",choices=("W","C"),default=["W","C"])
    parser.add_argument("--stage",choices=("all","compile","evaluate","render","publish","preview-direct"),default="all")
    parser.add_argument("--compile-workers",type=int,default=2)
    parser.add_argument("--workers",type=int,default=8)
    parser.add_argument("--smoke",action="store_true",help="Only two configurations, three alpha nodes and three widths")
    parser.add_argument("--cleanup",action="store_true",help="Remove disposable plot grids after all six matched families publish; retain exact readouts")
    parser.add_argument("--publish-available",action="store_true",help="Install completed matched families with explicit partial-coverage labels; cleanup waits for all six")
    parser.add_argument("--coset-deferred",action="store_true",help="Label direct-only exports as the completed delivery, with coset calculations deferred")
    parser.add_argument("--elimination-order",choices=("inner","outer","scalar-first","minimum-overlap","maximum-overlap"),default="inner")
    parser.add_argument("--amplitude-method",choices=("demand","expanded","streamed"),default="demand")
    parser.add_argument("--flatten-summands",action="store_true",help="Merge exact linear summands sparsely to expose cancellation during species elimination")
    parser.add_argument("--streaming-threshold",type=int,default=500000)
    parser.add_argument("--kernel-expansion-limit",type=int,default=4096)
    parser.add_argument("--charged-coordinates",action="store_true",help="Use the existing exact u=p+q,v=q-p arithmetic transport")
    parser.add_argument("--method-smoke",action="store_true",help="Compare the selected exact storage policy against retained C23 TTT")
    parser.add_argument("--max-nodes",type=int,default=8000000)
    parser.add_argument("--max-local-terms",type=int,default=50000,help="Fail-fast bound on exact monomial support; never a truncation")
    args=parser.parse_args();output=args.output.resolve();output.mkdir(parents=True,exist_ok=True)
    protocol(output)
    with r.progress_run("Four-/five-point stress extension","Fixed law and damping; actual full coset stress") as progress:
        checks=reference_checks();r.write_json(output/"reference_checks.json",checks)
        if args.method_smoke:
            from retry_checkpoint_readout import canonical_pair_polynomial
            trial=output/"method_checks"/(args.elimination_order+"_"+args.amplitude_method+f"_kernel{args.kernel_expansion_limit}"
                +(f"_v{4 if args.flatten_summands else 3}_threshold{args.streaming_threshold}" if args.amplitude_method=="streamed" else ""))
            if args.charged_coordinates:trial=trial.with_name(trial.name+"_charged")
            (trial/"compilation_jobs").mkdir(parents=True,exist_ok=True)
            with progress.task("Check exact coset TTT algebra equivalence",total=1,unit="readout") as task:
                _,metadata=compile_one((str(trial),"23","C",3,args.elimination_order,args.max_nodes,
                                       args.amplitude_method,args.kernel_expansion_limit,args.streaming_threshold,args.charged_coordinates,args.max_local_terms,args.flatten_summands))
                with gzip.open(metadata["path"],"rb") as stream:actual=pickle.load(stream)
                with gzip.open(h.cache_path(h.OUTPUT,"23","C",tuple("TTT")),"rb") as stream:expected=pickle.load(stream)
                actual_observable=actual["observable"]
                if args.charged_coordinates:
                    from charged_stress_adapter import untransport_pair_polynomial
                    actual_observable=untransport_pair_polynomial(actual_observable)
                equal=canonical_pair_polynomial(actual_observable)==canonical_pair_polynomial(expected["observable"])
                assert equal and actual["factor"]==expected["factor"]
                r.write_json(trial/"equivalence.json",dict(passed=True,canonical_Fourier_polynomials_equal=equal,
                    actual_nodes=len(actual["graph"].nodes),canonical_nodes=len(expected["graph"].nodes),
                    seconds=metadata["seconds"],continuum_residual=metadata["continuum_residual"]))
                task.advance()
        if args.stage in ("all","compile") and not args.method_smoke:
            registry=compile_all(output,args.pairs,args.orders,args.sides,args.compile_workers,
                args.elimination_order,args.max_nodes,progress,args.amplitude_method,args.kernel_expansion_limit,args.streaming_threshold,args.charged_coordinates,args.max_local_terms,args.flatten_summands)
            r.write_json(output/"compilation_status.json",dict(completed=True,readouts=len(registry),
                selected_pairs=args.pairs,selected_orders=args.orders,selected_sides=args.sides))
        if args.stage in ("all","evaluate","render","publish","preview-direct") and not args.method_smoke:
            import stress_highpoint_figures as figures
            if args.stage in ("all","evaluate"):
                figures.evaluate(output,args.pairs,args.orders,args.workers,progress,args.smoke,args.sides)
            if args.stage in ("all","render") and not args.smoke:
                figures.render(output,args.pairs,args.orders,progress)
            if args.stage in ("all","publish") and not args.smoke:
                figures.publish(output,r.DESTINATION,progress,args.cleanup,args.publish_available)
            if args.stage=="preview-direct":
                figures.preview_direct(output,r.DESTINATION,args.pairs,args.orders,progress,coset_deferred=args.coset_deferred)
    r.write_json(output/("expanded_method_smoke_lifecycle.json" if args.method_smoke else "smoke_status.json" if args.smoke else "stress_status.json"),
        dict(completed=True,stage=args.stage,pairs=args.pairs,orders=args.orders,
             publication_complete=(json.loads((output/"publication_verification.json").read_text()).get("completed",False)
                 if args.stage in ("all","publish") and not args.smoke and not args.method_smoke else None)))


if __name__=="__main__":main()
