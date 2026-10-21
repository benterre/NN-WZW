"""Collect existing gain programs into the CURRENT conditional-pair backend.

Gaussian amplitudes are integrated first, exactly as in conditional_curves.py.
Species gain labels remain outside that integration; shared-frequency moment
integration then uses the unmodified PairGraphBuilder and radial evaluator.
"""
from collections import defaultdict
from fractions import Fraction as F
import time
import numpy as np
from scipy.sparse import csr_matrix
from ensemble_adapter import GainProgram,core,sha
from conditional_polynomial_audit import group_wick
from pair_block_graph import PairGraphBuilder,counts_key
from dag_engine import ArithmeticGraph,_prune


def collect_group(groups):
    poly={():1}
    for group in groups:
        updated=defaultdict(int)
        for left,a in poly.items():
            for right,b in group_wick(group).items():
                updated[tuple(sorted(left+right))]+=a*b
        poly={m:c for m,c in updated.items() if c}
    answer={}
    for mon,c in poly.items():
        pairs=[]
        for key in mon:
            kind,left,right=key
            k1,k2={"S":("s","s"),"G":("q","q"),"H":("p","q")}[kind]
            pairs.append(tuple(sorted(((k1,*left),(k2,*right)))))
        groups=tuple(sorted(pairs))
        answer[groups]=answer.get(groups,0)+c
    return {g:c for g,c in answer.items() if c}


def pair_program(program):
    started=time.perf_counter()
    transformed=[collect_group(g) for g in program.groups]
    groups=tuple(sorted(set().union(*(set(p) for p in transformed))))
    if not groups:groups=((),)
    gi={g:i for i,g in enumerate(groups)}
    # Integer Gaussian pairing identities are accumulated before floating
    # conversion. Binary-exact Fraction inputs preserve the stored weights.
    tagged=defaultdict(lambda:(F(0),F(0)))
    w=program.weights.tocoo()
    for row,col,c in zip(w.row,w.col,w.data):
        real,imag=F(float(c.real)),F(float(c.imag))
        for g,multiplicity in transformed[col].items():
            old=tagged[row,gi[g]]
            tagged[row,gi[g]]=(old[0]+multiplicity*real,old[1]+multiplicity*imag)
    ri=[];ci=[];values=[]
    for (r,c),(real,imag) in tagged.items():
        if real or imag:ri.append(r);ci.append(c);values.append(complex(float(real),float(imag)))
    weight=csr_matrix((values,(ri,ci)),shape=(len(program.exponents),len(groups)))
    builder=PairGraphBuilder(program.observable.insertions)
    degree=max(1,max(map(len,groups)));outputs=[]
    for group in groups:
        moment=builder.pair_moment(counts_key(group))
        outputs.extend(moment+(0,)*(degree-len(moment)))
    nodes,outputs,refs=_prune(builder.nodes,outputs)
    expr={}
    totals=np.asarray(weight.sum(axis=0)).ravel()
    for g,c in zip(groups,totals):
        if c:expr[g]=(F(float(c.real)),F(float(c.imag)))
    obs=core.CompiledObservable(expr,program.observable.insertions,"shared","draft","shared",{})
    metadata={**program.metadata,"compiler":"CURRENT conditional Gaussian collection + CURRENT PairGraphBuilder; gain tags retained",
        "parent_gain_program_metadata":program.metadata,"pair_adapter_sha256":sha(__file__),
        "canonical_groups":len(groups),"nodes":len(nodes),"collection_seconds":time.perf_counter()-started,
        "weight_scope":"exact binary-rational collection of the saved gain weights; no threshold pruning",
        "exact_zero_degrees":[]}
    graph=ArithmeticGraph(nodes,outputs,refs,metadata)
    return GainProgram(program.labels,program.fields,groups,program.exponents,weight,graph,obs,degree,metadata)


def main():
    import gc
    from pathlib import Path
    from run_study import DATA,jwrite,freeze
    from ensemble_adapter import load_program,save_program
    from direct_wzw_progress import progress_run
    freeze();target=DATA/"compiled_pairs_v1";target.mkdir(exist_ok=True)
    paths=list((DATA/"compiled").glob("*.pkl"));rows=[]
    with progress_run("Current W/C: reuse conditional-pair backend",
        "Species gains retained; unchanged finite-law expectation",close_timeout=5) as reporter:
        connected=reporter.wait_connected(timeout=10)
        with reporter.task("Collect completed gain programs",total=len(paths),unit="patterns") as task:
            for path in paths:
                dest=target/path.name
                if not dest.exists():
                    program=pair_program(load_program(path));save_program(program,dest)
                    rows.append(dict(name=path.name,source_sha256=sha(path),**program.metadata))
                    jwrite(target/"manifest.json",rows);del program;gc.collect()
                task.advance()
    jwrite(target/"lifecycle.json",dict(relay_connected=connected,relay_flush_ok=reporter.flush_ok))


if __name__=="__main__":main()
