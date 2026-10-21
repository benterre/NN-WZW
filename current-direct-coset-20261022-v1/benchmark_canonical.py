"""Canonical-only population bank, distinct from the gain-dependent fit task."""
import os
for _k in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):os.environ[_k]="1"
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time
import numpy as np
import psutil
from benchmark_study import single_model
from ensemble_adapter import operator,engineering_factor,sha
from shared_coefficients import compile_observable
from dag_engine import compile_dag,evaluate_dag
from radial_cache import CachedRadialEvaluator
from population import PopulationBank
from run_study import DATA,freeze,jwrite,PATTERNS,POSITIONS,FRESH


def integrate(graphs,positions,p):
    pieces=[]
    for z in positions:
        ev=CachedRadialEvaluator([0.],z,ir=.01,uv=1000.,epsilon=p['epsilons']['symmetric'],
            regulator='symmetric',order=40,max_cache_bytes=32*1024**2)
        for pattern,graph in zip(PATTERNS,graphs):
            c=evaluate_dag(graph,ev)[0][:,0]*engineering_factor(pattern,z);pieces.append(c)
    degree=max(map(len,pieces));co=np.zeros((degree,52),complex)
    # Position-major numerical work, exported in the common pattern-major order.
    for zi in range(4):
        for pi in range(13):
            value=pieces[zi*13+pi];co[:len(value),pi*4+zi]=value
    return co


def worker(n,p):
    reference=PopulationBank(n,'symmetric',0.,256).reference
    bank=PopulationBank(n,'symmetric',0.,256);expected=bank.evaluate()
    freshbank=PopulationBank(n,'symmetric',0.,256,bank='fresh');fref=freshbank.reference;fexpected=freshbank.evaluate()
    del bank,freshbank
    phases={};start=time.perf_counter();m=single_model(n,phases)
    mark=time.perf_counter();graphs=[]
    for pattern in PATTERNS:
        expression=compile_observable([operator(m,k) for k in pattern],m['lambdas'],
            sharing='shared',ghost_convention='draft',scalar_phases='shared')
        graphs.append(compile_dag(expression))
    phases['canonical_finite_moment_compilation']=time.perf_counter()-mark
    mark=time.perf_counter();coefficients=integrate(graphs,POSITIONS,p)
    phases['canonical_radial_setup_and_evaluation']=time.perf_counter()-mark
    value=np.polynomial.polynomial.polyval(1/256,coefficients);y=np.r_[value.real,value.imag]
    agreement=float(np.linalg.norm(y-expected)/max(1,np.linalg.norm(expected)))
    assert agreement<1e-8,('Canonical versus gain-dependent current evaluators',n,agreement)
    mark=time.perf_counter()
    for _ in range(1000):np.polynomial.polynomial.polyval(1/256,coefficients)
    phases['1000_warm_canonical_banks']=time.perf_counter()-mark
    mark=time.perf_counter();fco=integrate(graphs,FRESH,p)
    fv=np.polynomial.polynomial.polyval(1/256,fco);fy=np.r_[fv.real,fv.imag]
    phases['canonical_fresh_position_evaluation']=time.perf_counter()-mark
    fresh_agreement=float(np.linalg.norm(fy-fexpected)/max(1,np.linalg.norm(fexpected)))
    assert fresh_agreement<1e-8
    memory=psutil.Process().memory_info()
    return dict(name=n,L=256,alpha=0.,regulator='symmetric',phase_seconds=phases,
        total_excluding_startup_seconds=time.perf_counter()-start,
        production_task_seconds=sum(v for k,v in phases.items() if not k.startswith('1000_')),
        finite_mean_crosscheck_relative_error=agreement,fresh_mean_crosscheck_relative_error=fresh_agreement,
        continuum_relative_error=float(np.linalg.norm(y-reference)/np.linalg.norm(reference)),
        fresh_continuum_relative_error=float(np.linalg.norm(fy-fref)/np.linalg.norm(fref)),
        physical_gate_pass=bool(np.linalg.norm(fy-fref)/np.linalg.norm(fref)<=p['timing']['gate_relative_bank']),
        no_time_to_accuracy_when_gate_fails=True,coefficient_cache_bytes=coefficients.nbytes,
        graph_nodes=sum(len(g.nodes) for g in graphs),RSS_bytes=memory.rss,peak_working_set_bytes=getattr(memory,'peak_wset',None),
        cache_policy='fresh process; canonical current compiler; no covariance-gain cache; one radial setup, 1000 cached width contractions, fresh positions integrate again; OS cache not flushed',
        target='unchanged canonical finite-law expectation; continuum used only for the accuracy gate',source_sha256=sha(__file__))


def run(p,reporter):
    out=DATA/'canonical_benchmark';out.mkdir(exist_ok=True);rows=[]
    jwrite(out/'stage_protocol.json',dict(protocol_sha256=p['protocol_sha256'],source_sha256=sha(__file__),
        task='canonical-only deterministic population bank, no gain response or calibration',repeats=3,L=256,alpha=0.,regulator='symmetric',threads=1,
        cache='fresh interpreter for each worker; OS cache not flushed',accuracy_gate=p['timing']['gate_relative_bank']))
    with reporter.task('Fresh canonical-only population workers',total=6,unit='workers') as task:
        for rep in range(3):
            for n in ('W','C'):
                mark=time.perf_counter();child=subprocess.run([sys.executable,str(Path(__file__).resolve()),'--worker',n,'--rep',str(rep)],capture_output=True,text=True)
                if child.returncode:raise RuntimeError(child.stderr[-5000:])
                row=json.loads((out/f'{n}_rep{rep}.json').read_text());row['including_startup_and_check_label_load_seconds']=time.perf_counter()-mark
                rows.append(row);jwrite(out/'results.json',rows);task.advance()


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--worker',choices=['W','C'],required=True);parser.add_argument('--rep',type=int,default=0)
    args=parser.parse_args();p=freeze();jwrite(DATA/'canonical_benchmark'/f'{args.worker}_rep{args.rep}.json',worker(args.worker,p))
