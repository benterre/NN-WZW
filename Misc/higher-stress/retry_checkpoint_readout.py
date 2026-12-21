"""Use the existing cached/checkpointed compiler for a resource-heavy readout.

Only the exact Gaussian elimination order/cache policy changes. The source
circuit, joint law, finite index expansion, affine corrections and numerical
integrator are unchanged. Two compressed rolling checkpoints are byte bounded.
"""
from __future__ import annotations
import argparse
from collections import defaultdict
from fractions import Fraction
import gzip
import hashlib
import json
import math
from pathlib import Path
import pickle
import shutil
import time
from types import SimpleNamespace

import numpy as np
import higher_correlators as h
import reproduce_finite_width_figures as r
from cached_moment_engine import CachedCheckpointReducer
from full_rank_bank import operator
from shared_coefficients import CompiledObservable
from shared_coefficients import _group_fourier


def canonical_pair_polynomial(observable):
    """Compare covariance templates in the compiler's exact Fourier normal form.

    Different elimination orders can choose different proportional p/q kernel
    representatives. Raw template dictionaries then differ while the complete
    conditional polynomial is identical. This uses the existing covariance
    signature, retaining phase charges, waves, powers and same-insertion terms.
    """
    cache={};out=defaultdict(lambda:[Fraction(0),Fraction(0)])
    for groups,weight in observable.expression.items():
        monomial=[];multiple=Fraction(1)
        for group in groups:
            if group not in cache:
                if len(group)!=2:raise ValueError("Expected conditional covariance pairs")
                rows=sorted(_group_fourier(group,observable.insertions,"draft","shared").items())
                if not rows:cache[group]=(None,Fraction(0))
                else:
                    head=rows[0][1];leading=Fraction(head[0] if head[0] else head[1])
                    power=sum(atom[1] for atom in group)+(2 if group[0][0]=="s" else 1)
                    signature=power,tuple((wave,(Fraction(c[0])/leading,Fraction(c[1])/leading)) for wave,c in rows)
                    cache[group]=signature,leading
            signature,leading=cache[group]
            multiple*=leading
            if signature is not None:monomial.append(signature)
        if multiple:
            value=out[tuple(sorted(monomial))]
            value[0]+=Fraction(weight[0])*multiple;value[1]+=Fraction(weight[1])*multiple
    return {key:tuple(v) for key,v in out.items() if any(v)}


def compile_record(output,pair,pattern,progress,*,max_nodes=8000000,order="inner",budget=64*1024**2,compare=False):
    started=time.perf_counter();r.select("gmpy2")
    directory=output/"rolling_checkpoints"/(pair+"_C_"+h.name(pattern)+"_"+order)
    directory.mkdir(parents=True,exist_ok=True)
    # Replay the SAME node bundle, not a rebuilt circuit whose otherwise
    # equivalent node numbering can depend on Python's randomized hash seed.
    bundle=directory/"readout_bundle.pkl.gz"
    if not bundle.exists():
        engine,model=h.models(pair)["C"]
        roots,scales=zip(*(operator(engine,model,name) for name in pattern))
        with gzip.open(bundle,"wb",compresslevel=6) as stream:
            pickle.dump(dict(nodes=engine.nodes,lambdas=engine.lambdas,roots=roots,scales=scales),stream,protocol=5)
    with gzip.open(bundle,"rb") as stream:frozen=pickle.load(stream)
    engine=SimpleNamespace(nodes=frozen["nodes"],lambdas=frozen["lambdas"])
    roots,scales=frozen["roots"],frozen["scales"]
    context=dict(pair=pair,side="C",pattern=pattern,mode="shared",order=order,
        scalar_phases="shared",ghost_convention="draft",
        readout_sha256=r.sha(bundle),
        source_sha256={name:r.sha(r.CORE/name) for name in ("checkpoint_moments.py","cached_moment_engine.py",
            "circuit_moments.py","moment_circuit.py","readout_circuit.py","pair_block_graph.py")})
    context=json.loads(json.dumps(context))
    candidates=[]
    for path in directory.glob("amplitude_*.pkl.xz.json"):
        record=json.loads(path.read_text())
        if record["context"]==context and (directory/record["file"]).exists():
            candidates.append((record["completed_species"],directory/record["file"]))
    resume=max(candidates,default=(0,None))[1]
    r.write_json(directory/"execution.json",dict(context=context,max_nodes=max_nodes,checkpoint_budget=budget,
        resume=str(resume) if resume else None,backend="existing CachedCheckpointReducer",scientific_readout_changed=False))
    reducer=CachedCheckpointReducer(engine,tuple(range(len(pattern))),mode="shared",
        elimination_order=order,max_nodes=max_nodes,polynomial_cache_terms=250000,
        checkpoint_directory=directory,context=context,checkpoint_every=4,
        checkpoint_budget=budget,resume_checkpoint=resume)
    root=reducer.reduce(roots,reporter=progress)
    with progress.task("Export exact conditional covariance polynomial",total=1,unit="readouts") as task:
        polynomial=reducer.expand_kernels(root)
        expression=defaultdict(Fraction)
        for monomial,coefficient in polynomial.items():
            groups=tuple(sorted(reducer.kernel_patterns[node][0] for node in monomial))
            expression[groups]+=coefficient
        observable=CompiledObservable({key:(Fraction(weight),Fraction(0)) for key,weight in expression.items() if weight},
            len(pattern),"shared","draft","shared",dict(conditional_terms=len(expression),
                species=reducer.diagnostics,remaining_nodes=len(reducer.engine.nodes)))
        factor=math.prod(scales);task.advance()
    with progress.task("Freeze complete finite-index frequency graph",total=1,unit="graphs") as task:
        graph=r.frequency_graph(observable);task.advance()
    residual=0.;constants=[]
    for positions in ((.4+.2j,-.1+.3j,.21-.43j),(-.61+.04j,.17-.33j,.34+.19j)):
        actual=r.gaussian_continuum(observable,positions)*factor
        expected=h.reference(pair,pattern,positions)
        residual=max(residual,abs(actual-expected)/max(1,abs(expected)))
        constants.append(expected*h.scale(pattern,np.asarray(positions)))
    if residual>1e-8:raise ArithmeticError("Actual field/reference mismatch: "+str(residual))
    if abs(constants[0]-constants[1])>1e-8:raise ArithmeticError("Reference geometry mismatch")
    raw_equal=None;canonical_equal=None
    if compare:
        with gzip.open(h.cache_path(h.OUTPUT,pair,"C",pattern),"rb") as stream:canonical=pickle.load(stream)
        raw_equal=canonical["observable"].expression==observable.expression
        canonical_equal=canonical_pair_polynomial(canonical["observable"])==canonical_pair_polynomial(observable)
        if not canonical_equal or canonical["factor"]!=factor:
            raise ArithmeticError("Reordered conditional Fourier polynomial differs from retained canonical expression")
    record=dict(pair=pair,side="C",pattern=pattern,name=h.name(pattern),observable=observable,factor=factor,
        graph=graph,exact_zero=all(graph.nodes[root][0]=="zero" for root in graph.outputs),zero_reason=None,
        reused_previous=False,reference_constant=complex(constants[0]),continuum_residual=float(residual),
        seconds=time.perf_counter()-started,compiler_backend="existing CachedCheckpointReducer",elimination_order=order,
        max_nodes=max_nodes,context=context,compared_canonical_exactly=compare,
        raw_pair_templates_equal=raw_equal,canonical_fourier_polynomial_equal=canonical_equal)
    target=h.cache_path(output,pair,"C",pattern);target.parent.mkdir(exist_ok=True)
    building=target.with_suffix(target.suffix+".building")
    with gzip.open(building,"wb",compresslevel=6) as stream:pickle.dump(record,stream,protocol=5)
    building.replace(target)
    r.write_json(directory/"compiled.json",h.record_metadata(record,target))
    return record


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=h.OUTPUT)
    parser.add_argument("--pair",choices=("23","24","34"),default="34")
    parser.add_argument("--pattern",nargs="+",default=["T","T","T"])
    parser.add_argument("--order",choices=("inner","outer","scalar-first","minimum-overlap"),default="inner")
    parser.add_argument("--max-nodes",type=int,default=8000000)
    parser.add_argument("--checkpoint-budget-mib",type=int,default=64)
    parser.add_argument("--compare-canonical",action="store_true")
    args=parser.parse_args();output=args.output.resolve();output.mkdir(parents=True,exist_ok=True)
    with r.progress_run("Checkpointed exact coset readout", "Unchanged source and law; bounded rolling restart state",local=False) as progress:
        record=compile_record(output,args.pair,tuple(args.pattern),progress,max_nodes=args.max_nodes,
            order=args.order,budget=args.checkpoint_budget_mib*1024**2,compare=args.compare_canonical)
        if output==h.OUTPUT.resolve():
            # The earlier collector has finished. Recover its successful caches
            # and this sole resource retry, without rerunning any expression.
            registry=h.compile_all(output,1,progress)
            if len(registry)!=540:raise RuntimeError("Incomplete final registry")
            failure=output/"compilation_failures.json"
            if failure.exists():
                shutil.copy2(failure,output/"compilation_failures.before_recovery.json")
                remaining={key:value for key,value in json.loads(failure.read_text()).items() if key not in registry}
                r.write_json(failure,remaining)
            r.write_json(output/"compilation_status.json",dict(completed=True,total_moments=540,
                sole_resource_override="34_C_TTT: existing cached/checkpointed inner elimination",scientific_readout_changed=False))
    r.write_json(output/"checkpoint_retry_status.json",dict(completed=True,pair=args.pair,pattern=args.pattern,
        seconds=record["seconds"]))


if __name__=="__main__":main()
