"""Audit the existing kernel normalizer on an immutable exact checkpoint.

This is a storage diagnostic, not another correlator estimator. It calls the
project's existing exact CachedMomentReducer.compact, compares exact rational
evaluations on independent formal variables, and optionally saves a smaller
candidate checkpoint. It never modifies the running worker's input files.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import time
from types import SimpleNamespace

import gmpy2
import reproduce_finite_width_figures as r
from cached_moment_engine import CachedMomentReducer
from stress_highpoints import KernelBudgetReducer


def exact_value(engine, root, seed):
    """Evaluate the formal polynomial exactly, without any CFT covariance."""
    values=[]
    for item in engine.nodes:
        kind=item[0]
        if kind=="constant":value=gmpy2.mpq(item[1])
        elif kind in ("field","kernel"):
            label=repr((seed,item)).encode("utf-8")
            integer=int.from_bytes(hashlib.blake2b(label,digest_size=4).digest(),"little")
            value=gmpy2.mpq(integer%7-3)
        elif kind=="linear":
            value=sum((values[child]*weight for child,weight in item[1]),gmpy2.mpq(0))
        elif kind=="product":value=values[item[1]]*values[item[2]]
        else:raise ValueError("Unexpected exact circuit node: "+kind)
        values.append(value)
    return values[root]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint",type=Path)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--max-nodes",type=int,default=16000000)
    parser.add_argument("--save-normalized",action="store_true")
    args=parser.parse_args()
    source=args.checkpoint.resolve();output=args.output.resolve()
    output.mkdir(parents=True,exist_ok=True);inputs=output/"immutable_input";inputs.mkdir(exist_ok=True)
    metadata_path=Path(str(source)+".json")
    metadata=json.loads(metadata_path.read_text())
    if "completed_species" not in metadata:
        raise ValueError("Choose a completed-species checkpoint, not a partial sum")
    copied=inputs/source.name
    shutil.copy2(source,copied);shutil.copy2(metadata_path,Path(str(copied)+".json"))
    if r.sha(copied)!=metadata["sha256"]:
        raise IOError("Checkpoint changed while copying; no source was modified")
    r.select("gmpy2")
    context=metadata["context"];seeds=(2026103001,2026103002,2026103003)
    started=time.perf_counter()
    with r.progress_run("Exact checkpoint normalization audit",
                        "Existing kernel normalizer; independent formal rational probes") as progress:
        with progress.task("Restore immutable completed-species checkpoint",total=1,unit="checkpoint") as task:
            reducer=KernelBudgetReducer(SimpleNamespace(nodes=[],lambdas={}),
                tuple(range(len(context["pattern"]))),mode="shared",max_nodes=args.max_nodes,
                checkpoint_directory=output/"candidate",context=context,
                checkpoint_every=1,checkpoint_budget=64*1024**2,resume_checkpoint=copied,
                kernel_expansion_limit=4096)
            root,species,remaining,completed=reducer.restore()
            reducer.engine.max_dependency_bytes=max(reducer.engine.max_dependency_bytes,64*args.max_nodes)
            before=len(reducer.engine.nodes);task.advance()
        expected=[]
        with progress.task("Evaluate original formal polynomial exactly",total=len(seeds),unit="probes") as task:
            for seed in seeds:expected.append(exact_value(reducer.engine,root,seed));task.advance()
        with progress.task("Apply existing exact kernel normalization",total=1,unit="graph") as task:
            root=CachedMomentReducer.compact(reducer,root)
            after=len(reducer.engine.nodes);task.advance()
        with progress.task("Check independent formal rational values",total=len(seeds),unit="probes") as task:
            for seed,value in zip(seeds,expected):
                if exact_value(reducer.engine,root,seed)!=value:
                    raise ArithmeticError("Existing normalizer changed an exact formal value")
                task.advance()
        candidate=None
        if args.save_normalized and after<before:
            with progress.task("Save smaller candidate; original remains untouched",total=1,unit="checkpoint") as task:
                reducer.checkpoint_budget=128*1024**2
                candidate=reducer.save_checkpoint(root,species,remaining,completed);task.advance()
        result=dict(passed=True,source=str(source),source_sha256=metadata["sha256"],
            completed_species=completed,nodes_before=before,nodes_after=after,
            kernel_expansion_limit=4096,exact_formal_probe_seeds=seeds,
            formal_probe_values=[str(value) for value in expected],
            proof_scope="Existing exact algebraic rewrite; three formal evaluations are independent execution checks, not a standalone polynomial identity proof",
            source_unchanged=r.sha(source)==metadata["sha256"],
            candidate=str(candidate) if candidate else None,seconds=time.perf_counter()-started)
    r.write_json(output/"normalization_audit.json",result)
    print(json.dumps({key:result[key] for key in ("passed","nodes_before","nodes_after","candidate")}))


if __name__=="__main__":main()
