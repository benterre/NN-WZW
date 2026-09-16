"""CPU distance controls and current-word physical quotient verification."""
from pathlib import Path
import argparse,json,sys,time
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from direct_wzw_progress import progress_run
from freefields import *
from build_probes import models_with_stress,PATTERNS,POSITIONS
from physical import PhysicalModel,probe_scale
from diagrams import compile_diagrams,Program
from descendants import DerivedModes,words_at_grade,null_checks

def values(model,scales=None):
    w=Wick(scales);ops={i:p for i,p in enumerate(model['currents'])};ops['T']=model['stress']
    result=np.asarray([w.moment([ops[a] for a in pattern],z[:len(pattern)])*probe_scale(pattern,z) for pattern in PATTERNS for z in POSITIONS])
    return np.r_[result.real,result.imag]

def changed(model,kind,delta):
    from copy import deepcopy
    out=deepcopy(model)
    if kind=='derivative':
        out['currents']=[{m:c*(1+delta if any(k=='q' and d>0 for k,s,d in m) else 1) for m,c in p.items()} for p in out['currents']]
    elif kind=='boson_coefficient':
        out['currents']=[{m:c*(1+delta if any(k=='s' for k,s,d in m) else 1) for m,c in p.items()} for p in out['currents']]
    elif kind=='wrong_composite':
        sid=next(s for k,s in model['fields'] if k=='g')
        out['currents'][0]=add(out['currents'][0],scale(mul(field('p',sid),field('q',sid)),delta))
    elif kind=='background':
        out['stress']={m:c*(1+delta if len(m)==1 and m[0][0]=='s' and m[0][2]==1 else 1) for m,c in out['stress'].items()}
    elif kind=='orientation':out['currents']=[scale(p,-1) for p in out['currents']]
    else:raise ValueError(kind)
    return out

def main():
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);args=p.parse_args();out=Path(args.output);out.mkdir(parents=True,exist_ok=False)
    results={};arrays={}
    with progress_run('Same WZW theory: distance tests','CPU wrong-current controls and grade-four quotient') as run:
        results['relay_connected']=run.wait_connected(timeout=10);models=models_with_stress();base=values(models['A']);arrays['base']=base
        distance=lambda v:float(np.linalg.norm(v-base)/np.sqrt(len(base)))
        results['equivalent_distance']=distance(values(models['B']));results['negative_controls']=[]
        deltas=[1e-6,1e-4,.001,.01,.1]
        with run.task('Perturb actual current constructions',total=5*len(deltas)+2,unit='controls') as task:
            for kind in ['derivative','boson_coefficient','wrong_composite','background','ghost_contraction']:
                for delta in deltas:
                    v=values(models['A'],{('g','g0_1'):1+delta}) if kind=='ghost_contraction' else values(changed(models['A'],kind,delta))
                    arrays[f'{kind}_{delta}']=v;results['negative_controls'].append({'kind':kind,'delta':delta,'distance':distance(v)});task.advance()
            wrong=values(changed(models['A'],'orientation',1));n=len(base)//2
            ix=np.r_[np.arange(20),np.arange(20)+n]
            results['covariance_matched_wrong']={'two_point_distance':float(np.linalg.norm((wrong-base)[ix])),'full_distance':distance(wrong)};arrays['wrong_orientation']=wrong;task.advance()
            v=values(changed(models['B'],'derivative',.01));results['parent_derivative_distance']=distance(v);task.advance()
        # Auxiliary coordinate change: s'=2s, p'=3p, q'=.4q, together
        # with transported covariance and inverse readout. Species independent.
        rescale={'s':2.,'p':3.,'q':.4};aux={**models['A']}
        transform=lambda p:{m:c/np.prod([rescale[k] for k,s,d in m]) for m,c in p.items()}
        aux['currents']=[transform(p) for p in aux['currents']];aux['stress']=transform(aux['stress'])
        results['auxiliary_coordinate_distance']=distance(values(aux,{('s','b0'):4.,('g','g0_1'):1.2}))
        results['descendants']={}
        with run.task('Common current-word Gram and null quotient',total=2,unit='models') as task:
            for name,model in models.items():
                begin=time.perf_counter();modes=DerivedModes(model['currents']);data={}
                for grade in [1,2,3,4]:
                    words=words_at_grade(grade);gram=modes.gram(words);arrays[f'{name}_gram_grade{grade}']=gram
                    eigen=np.linalg.eigvalsh((gram+gram.conj().T)/2)
                    data[str(grade)]={'dimension':len(words),'rank':int(np.sum(eigen>1e-8)),'smallest_eigenvalue':float(eigen[0]),'hermiticity_error':float(np.linalg.norm(gram-gram.conj().T))}
                    if grade==4:data['null']=null_checks(modes,words)
                data['closure_residual']=modes.closure_residual;data['seconds']=time.perf_counter()-begin;results['descendants'][name]=data;task.advance()
                print(name,data,flush=True)
        results['gram_entry_discrepancies']={str(g):float(np.max(abs(arrays[f'A_gram_grade{g}']-arrays[f'B_gram_grade{g}']))) for g in [1,2,3,4]}
    results['relay_flush_ok']=run.flush_ok;np.savez_compressed(out/'arrays.npz',**arrays);(out/'results.json').write_text(json.dumps(results,indent=2)+'\n');print(json.dumps(results,indent=2))

if __name__=='__main__':main()
