"""Use CURRENT Gaussian-species elimination for large excluded quartics.

Only a species label is added to each existing conditional covariance key.
The unchanged pair-block graph then integrates its shared frequency moments.
This avoids expanding the Cartesian product of four 128-term currents.
"""
from collections import defaultdict
from fractions import Fraction as F
import math
import time
import numpy as np
from scipy.sparse import csr_matrix
from ensemble_adapter import (GainProgram, operator, sha, core)
from readout_circuit import Circuit
from circuit_moments import MomentReducer
from pair_block_graph import PairGraphBuilder, counts_key
from dag_engine import ArithmeticGraph, _prune


class SpeciesGainReducer(MomentReducer):
    def covariance(self, first, second):
        k,species,d,slot=first
        other,sid,e,second_slot=second
        if sid!=species:return 0
        pattern=tuple(sorted(((k,d,slot),(other,e,second_slot))))
        recipe=core._group_fourier(pattern,len(self.positions),"draft","shared")
        if not recipe:return 0
        power=d+e+(2 if k=="s" else 1)
        rows=sorted(recipe.items());head=rows[0][1];leading=head[0] if head[0] else head[1]
        signature=(species,power,tuple((wave,(c[0]/leading,c[1]/leading)) for wave,c in rows))
        if signature not in self.kernels:
            self.kernels[signature]=self.engine.intern(("kernel",self.kernel_serial),())
            self.kernel_serial+=1
            self.kernel_patterns[self.kernels[signature]]=pattern,leading
        node=self.kernels[signature]
        coefficient=leading/self.kernel_patterns[node][1]
        if k=="s":coefficient*=self.source.lambdas[species]
        return self.engine.linear(((node,coefficient),))


def compile_conditional_gains(model,labels):
    started=time.perf_counter()
    circuit=Circuit(max_nodes=500000,max_memberships=5000000)
    circuit.lambdas=model["lambdas"].copy()
    roots=[];outside=1+0j
    for label in labels:
        p=operator(model,label)
        real=all(c[1]==0 for c in p.values())
        imaginary=all(c[0]==0 for c in p.values())
        if not (real or imaginary):
            raise ValueError("Expected the real/imaginary Cartesian current convention")
        outside*=1 if real else 1j
        terms=[]
        for mon,c in p.items():
            root=1
            for atom in mon:root=circuit.mul(root,circuit.field(*atom))
            terms.append((root,c[0] if real else c[1]))
        roots.append(circuit.linear(terms))
    reducer=SpeciesGainReducer(circuit,tuple(range(len(labels))),mode="shared",
        elimination_order="minimum-overlap",max_nodes=600000,max_local_terms=50000)
    root=reducer.reduce(roots)
    reduced=reducer.expand_kernels(root,max_terms=500000)
    fields=tuple(model["fields"]);fi={sid:i for i,(_,sid) in enumerate(fields)}
    species_for_node={node:sig[0] for sig,node in reducer.kernels.items()}
    tagged=defaultdict(F)
    for mon,c in reduced.items():
        exponent=[0]*len(fields)
        for node in mon:exponent[fi[species_for_node[node]]]+=1
        groups=tuple(sorted(reducer.kernel_patterns[node][0] for node in mon))
        tagged[tuple(exponent),groups]+=c
    tagged={k:c for k,c in tagged.items() if c}
    groups=tuple(sorted({g for e,g in tagged}));exponents=tuple(sorted({e for e,g in tagged}))
    if not groups:groups,exponents=((),),((0,)*len(fields),)
    gi={g:i for i,g in enumerate(groups)};ei={e:i for i,e in enumerate(exponents)}
    rows=[];cols=[];values=[]
    expression=defaultdict(F)
    for (e,g),c in tagged.items():
        rows.append(ei[e]);cols.append(gi[g]);values.append(outside*float(c));expression[g]+=c
    weight=csr_matrix((values,(rows,cols)),shape=(len(exponents),len(groups)))
    observable=core.CompiledObservable({g:(c*F(outside.real),c*F(outside.imag)) for g,c in expression.items() if c},
        len(labels),"shared","draft","shared",{})
    builder=PairGraphBuilder(len(labels));degree=max(1,max(map(len,groups)))
    outputs=[]
    for group in groups:
        m=builder.pair_moment(counts_key(group));outputs.extend(m+(0,)*(degree-len(m)))
    nodes,outputs,refs=_prune(builder.nodes,outputs)
    from ensemble_adapter import __file__ as basefile
    metadata=dict(insertions=len(labels),exact_zero_degrees=[],labels=labels,model=model["id"],
        readout_hash=model["readout_hash"],compiler="CURRENT MomentReducer plus species-keyed gains and CURRENT PairGraphBuilder",
        tagged_terms=len(tagged),canonical_groups=len(groups),gain_signatures=len(exponents),nodes=len(nodes),
        build_seconds=time.perf_counter()-started,adapter_sha256=sha(basefile),current_core_sha256=sha(core.__file__),
        conditional_adapter_sha256=sha(__file__),conditional_elimination_diagnostics=reducer.diagnostics,
        raw_products=math.prod(len(operator(model,p)) for p in labels),
        ensemble_subtractions="unchanged ensemble Wick; all conditional contractions retained")
    graph=ArithmeticGraph(nodes,outputs,refs,metadata)
    reducer.wick.cache_clear();reducer.positioned.cache_clear()
    return GainProgram(tuple(labels),fields,groups,np.array(exponents,float),weight,graph,observable,degree,metadata)


def main():
    import gc
    from pathlib import Path
    from ensemble_adapter import models,save_program,compile_gains,HERE
    from run_study import PATTERNS,EXCLUDED,jwrite,pattern_key,freeze
    from direct_wzw_progress import progress_run
    freeze();models_=models();records=[]
    todo=[(n,p) for n in ("W","C") for p in PATTERNS+EXCLUDED
          if not (HERE/"results/compiled"/f"{n}_{pattern_key(p)}.pkl").exists()]
    with progress_run("Current W/C: bounded quartic compilation",
        "Existing species-elimination backend; retained gain labels",close_timeout=5) as reporter:
        connected=reporter.wait_connected(timeout=10)
        with reporter.task("Compile missing validation patterns",total=len(todo) or None,unit="patterns") as task:
            for name,p in todo:
                begin=time.perf_counter()
                program=(compile_conditional_gains(models_[name],p)
                         if name=="C" and len(p)==4 else compile_gains(models_[name],p))
                path=HERE/"results/compiled"/f"{name}_{pattern_key(p)}.pkl"
                save_program(program,path)
                row=dict(name=name,pattern=p,seconds=time.perf_counter()-begin,sha256=sha(path),
                    **program.metadata);records.append(row)
                jwrite(HERE/"results/compiled/conditional_completion.json",records)
                print({k:row[k] for k in ("name","pattern","seconds","tagged_terms","gain_signatures","nodes")},flush=True)
                del program;gc.collect();task.advance()
    jwrite(HERE/"results/conditional_compile_lifecycle.json",
        dict(relay_connected=connected,relay_flush_ok=reporter.flush_ok,records=len(records)))


if __name__=="__main__":main()
