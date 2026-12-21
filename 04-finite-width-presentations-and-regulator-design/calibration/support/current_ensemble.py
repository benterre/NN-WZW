"""The fixed current ensemble and integration bank used by the width-grid fits."""
import gc
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
from pathlib import Path
import sys
import time

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CURRENT = ROOT / "methods/current"
sys.path.insert(0, str(CURRENT))
import ensemble_adapter as adapter
from ensemble_adapter import models, compile_gains, save_program, load_program, CachedRadialEvaluator
from pair_gain_adapter import pair_program
import population
from population import PopulationBank
from run_study import PATTERNS, POSITIONS, FRESH, pattern_key, jwrite
from continuum_checks import continuum_moment
from calibration_study import bounded_fit

P = json.loads((CURRENT / "protocol.json").read_text())
R = "symmetric"
EPS = P["epsilons"][R]
RAW = HERE / "raw"


def compile_one(job):
    name,pattern=job;path=RAW/'compiled'/f'{name}_{pattern_key(pattern)}.pkl'
    if path.exists():return dict(name=name,pattern=pattern,cache=True)
    start=time.perf_counter();program=compile_gains(models()[name],pattern)
    collected=pair_program(program);save_program(collected,path)
    return dict(name=name,pattern=pattern,seconds=time.perf_counter()-start,**collected.metadata)

@lru_cache(None)
def program(name,pattern):return load_program(RAW/'compiled'/f'{name}_{pattern_key(pattern)}.pkl')

def integrate_one(job):
    bank,pi,zi=job;pattern=tuple(PATTERNS[pi]);z=(FRESH if bank=='fresh' else POSITIONS)[zi][:len(pattern)]
    dest=RAW/'integrals'/bank/f'{R}_{pi:02d}_g{zi}.npz'
    dest.parent.mkdir(parents=True,exist_ok=True)
    if dest.exists():return dict(bank=bank,pi=pi,zi=zi,cache=True)
    arrays={'alpha':np.array([0.]),'positions':np.array(z)};start=time.perf_counter()
    for order in (24,40):
        ev=CachedRadialEvaluator([0.],z,ir=.01,uv=1000.,epsilon=EPS,regulator=R,order=order,max_cache_bytes=64*1024**2)
        for name in ('W','C'):
            c,ind,detail=program(name,pattern).integrate(ev)
            arrays[f'{name}_q{order}']=c;arrays[f'{name}_indicator_q{order}']=ind
        del ev;gc.collect()
    for name in ('W','C'):
        c=program(name,pattern).holomorphic_components(z)
        ref=continuum_moment(models()[name],pattern,z)
        assert abs(c.sum()-ref)<1e-8*max(1,abs(ref))
        arrays[name+'_continuum']=c;arrays[name+'_reference']=np.asarray(ref)
    np.savez_compressed(dest,**arrays)
    return dict(bank=bank,pi=pi,zi=zi,seconds=time.perf_counter()-start)

def integrals(run,workers):
    jobs=[(n,tuple(p)) for n in ('W','C') for p in PATTERNS]
    with run.task('Compile unchanged gain-dependent readouts',total=len(jobs),unit='patterns') as task:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for f in as_completed([pool.submit(compile_one,j) for j in jobs]):
                row=f.result();jwrite(RAW/'compile_record'/f'{row["name"]}_{pattern_key(row["pattern"])}.json',row);task.advance()
    jobs=[(b,pi,zi) for b in ('historical','fresh') for pi in range(13) for zi in range(4)]
    with run.task('Frozen training and validation population integrals',total=len(jobs),unit='configurations') as task:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            records=[]
            for f in as_completed([pool.submit(integrate_one,j) for j in jobs]):
                records.append(f.result());jwrite(RAW/'integration_records.json',records);task.advance()

def bank(n,L=256,where='historical',order=40):return PopulationBank(n,R,0.,L,bank=where,order=order)
def subset_error(b,y,indices):return float(np.linalg.norm((y-b.reference)[indices])/np.sqrt(len(indices)))
