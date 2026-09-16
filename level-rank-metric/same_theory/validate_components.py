"""Untouched current components evaluated from newly compiled Wakimoto fields."""
from pathlib import Path
import argparse, hashlib, json, sys
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from direct_wzw_progress import progress_run
from build_probes import models_with_stress, PATTERNS
from diagrams import compile_diagrams, Program
from physical import probe_scale
from final_validation import NEW

COMPONENTS = [(1,2),(2,0),(0,2,1),(2,1,0),(0,0,0,0),
              (0,0,1,1),(0,1,1,0),('T',1,1),('T',2,2)]

def main():
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);args=p.parse_args()
    out=Path(args.output);out.mkdir(parents=True,exist_ok=False)
    root=Path(__file__).resolve().parent/'results'
    fits=json.loads((root/'refined_training/results.json').read_text())['rows']
    assert not set(COMPONENTS).intersection(PATTERNS)
    protocol={'patterns':COMPONENTS,'positions':'final_validation.NEW',
              'fit_input':'refined_training/results.json; no new fit or selection',
              'epsilon':.000125,'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              'metric':'fixed engineering scales; realified RMS; relative norm within nonzero sectors'}
    (out/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n')
    result={'rows':[]};arrays={};programs={}
    with progress_run('Same theory: untouched components','CPU independent current components after freezing all trained parameters') as run:
        result['relay_connected']=run.wait_connected(timeout=10)
        with run.task('Compile new current and stress components',total=18,unit='patterns') as task:
            for name,model in models_with_stress().items():
                operators={i:x for i,x in enumerate(model['currents'])};operators['T']=model['stress'];programs[name]=[]
                for pattern in COMPONENTS:
                    ds,_=compile_diagrams([operators[x] for x in pattern])
                    programs[name].extend(Program(ds,z[:len(pattern)],model['fields']) for z in NEW)
                    task.advance()
        scales=np.asarray([probe_scale(p,z) for p in COMPONENTS for z in NEW])
        def evaluate(name,eta=None,epsilon=0.,extrapolated=False):
            if extrapolated:
                values=np.asarray([2*p.evaluate(eta,epsilon/2)-p.evaluate(eta,epsilon) for p in programs[name]])
            else:values=np.asarray([p.evaluate(eta,epsilon) for p in programs[name]])
            values*=scales
            return np.r_[values.real,values.imag]
        target=evaluate('A');arrays['target']=target
        result['ideal_pair_distance']=float(np.linalg.norm(evaluate('B')-target)/np.sqrt(len(target)))
        with run.task('Frozen fits on excluded components',total=len(fits),unit='fits') as task:
            for row in fits:
                value=evaluate(row['model'],row['final_eta'],protocol['epsilon'],row['method']=='extrapolated')
                arrays[f"{row['model']}_{row['method']}_{row['seed']}"]=value
                record={k:row[k] for k in ['model','method','seed']}
                record['relative_error']=float(np.linalg.norm(value-target)/np.linalg.norm(target))
                for sector,patterns in [('zero_two',[0,1]),('three',[2,3]),('four',[4,5,6]),('TJJ',[7,8])]:
                    ix=np.asarray([j for i in patterns for j in range(i*4,(i+1)*4)])
                    ix=np.r_[ix,ix+len(scales)];error=np.linalg.norm((value-target)[ix])
                    record[sector+('_absolute_rms' if sector=='zero_two' else '_relative_error')]=float(error/np.sqrt(len(ix)) if sector=='zero_two' else error/np.linalg.norm(target[ix]))
                result['rows'].append(record);task.advance()
    result['relay_flush_ok']=run.flush_ok
    np.savez_compressed(out/'arrays.npz',**arrays)
    (out/'results.json').write_text(json.dumps(result,indent=2)+'\n')
    for name in ['A','B']:
        for method in ['raw','extrapolated']:
            rows=[r for r in result['rows'] if r['model']==name and r['method']==method]
            print(name,method,{k:max(r[k] for r in rows) for k in rows[0] if k.endswith(('error','rms'))})

if __name__=='__main__':main()
