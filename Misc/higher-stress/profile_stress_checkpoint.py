"""Profile one real coefficient from a read-only copy of a saved first species.

The scientific worker is untouched. This executes its existing recurrence in a
separate process and stops immediately after one nonzero coefficient has been
assembled. It is an execution diagnostic, not a correlator dataset.
"""
import argparse
import cProfile
import gzip
import json
import pickle
from pathlib import Path
import pstats
import shutil
import time
import threading
import faulthandler
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import reproduce_finite_width_figures as r
from streamed_moment_reducer import StreamedCheckpointReducer
from cached_moment_engine import CachedMomentCircuit


class CoefficientProfileComplete(Exception):pass
class ProfileWindowComplete(Exception):pass


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint",type=Path)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--seconds",type=float,default=60.,help="Desired bounded profiling window")
    args=parser.parse_args();source=args.checkpoint.resolve();output=args.output.resolve()
    output.mkdir(parents=True,exist_ok=True);inputs=output/"read_only_inputs";inputs.mkdir(exist_ok=True)
    record=json.loads((source/"partial_species.pkl.xz.json").read_text())
    assert record["completed_before"]==0,"This bounded diagnostic is for the first species only"
    for name in ("partial_species.pkl.xz","partial_species.pkl.xz.json","readout_bundle.pkl.gz"):
        shutil.copy2(source/name,inputs/name)
    if r.sha(inputs/"partial_species.pkl.xz")!=record["sha256"]:
        raise IOError("The worker checkpoint changed while copying; retry the diagnostic")
    with gzip.open(inputs/"readout_bundle.pkl.gz","rb") as stream:bundle=pickle.load(stream)
    model=SimpleNamespace(nodes=bundle["nodes"],lambdas=bundle["lambdas"])
    r.select("gmpy2")
    reducer=StreamedCheckpointReducer(model,tuple(range(len(record["context"]["pattern"]))),
        mode="shared",max_nodes=2000000,elimination_order="minimum-overlap",
        checkpoint_directory=inputs,context=record["context"],checkpoint_every=1,
        checkpoint_budget=64*1024**2,streaming_threshold=500000)
    root=1
    for slot,node in enumerate(bundle["roots"]):root=reducer.engine.mul(root,reducer.positioned(node,slot))
    original=CachedMomentCircuit.linear
    deadline=float("inf")

    def measured_linear(self,terms):
        value=original(self,terms)
        # Only the accumulated output is assembled directly in this frame;
        # coefficient recursion and Wick calls have different caller frames.
        import sys
        if sys._getframe(1).f_code.co_name=="integrate_species":
            raise CoefficientProfileComplete
        if time.monotonic()>=deadline:raise ProfileWindowComplete
        return value

    profiler=cProfile.Profile();finished=False;failure=None
    def live_snapshot():
        rows=[]
        for item in profiler.getstats():
            code=item.code
            rows.append(dict(function=code if isinstance(code,str) else code.co_name,
                file=None if isinstance(code,str) else code.co_filename,
                calls=item.callcount,own_seconds=item.inlinetime,cumulative_seconds=item.totaltime))
        rows.sort(key=lambda row:row["own_seconds"],reverse=True)
        r.write_json(output/"live_snapshot.json",dict(top_functions=rows[:20],
            wick_cache=reducer.wick.cache_info()._asdict(),nodes=len(reducer.engine.nodes)))

    stop=threading.Event()
    def observe():
        while not stop.wait(10):live_snapshot()

    with r.progress_run("Read-only stress coefficient profile","One exact work item from a copied checkpoint") as progress:
        with progress.task("Measure a bounded exact-coefficient profile",total=1,unit="profile window") as task:
            CachedMomentCircuit.linear=measured_linear
            deadline=time.monotonic()+args.seconds
            with ThreadPoolExecutor(max_workers=1) as observers:
                future=observers.submit(observe)
                with (output/"slow_window_stack.txt").open("w",encoding="utf-8") as trace:
                    faulthandler.dump_traceback_later(max(15.,args.seconds),file=trace)
                    try:profiler.runcall(reducer.integrate_species,root,record["species"])
                    except CoefficientProfileComplete:finished=True
                    except ProfileWindowComplete:pass
                    except MemoryError as error:failure=str(error)
                    finally:
                        faulthandler.cancel_dump_traceback_later()
                        stop.set();future.result(timeout=5)
                        CachedMomentCircuit.linear=original
            if failure:task.fail()
            else:task.advance()
        if failure:progress.close(status="failed")
    profiler.dump_stats(output/"coefficient.pstats")
    statistics=pstats.Stats(profiler)
    rows=[]
    for (file,line,name),(primitive,calls,own,cumulative,_) in statistics.stats.items():
        rows.append(dict(file=file,line=line,function=name,primitive_calls=primitive,calls=calls,
                         own_seconds=own,cumulative_seconds=cumulative))
    rows.sort(key=lambda row:row["own_seconds"],reverse=True)
    result=dict(scientific_worker_unchanged=True,first_nonzero_coefficient_assembled=finished,
        source_checkpoint_sha256=record["sha256"],next_monomial=record["completed_monomials"],
        total_profile_seconds=statistics.total_tt,requested_seconds=args.seconds,guard_failure=failure,
        wick_cache=reducer.wick.cache_info()._asdict(),top_functions=rows[:30])
    r.write_json(output/"profile_summary.json",result)
    print(json.dumps(dict(seconds=statistics.total_tt,finished=finished,top_functions=rows[:5])))


if __name__=="__main__":main()
