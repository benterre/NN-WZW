"""A genuinely non-affine, covariance-matched construction using the same fields.

Unlike reversing current orientation, this control cannot be repaired by a
constant change of physical current basis: its actual OPE does not close.
"""
from pathlib import Path
import argparse,json,sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from direct_wzw_progress import progress_run
from freefields import *
from build_probes import models_with_stress,PATTERNS,POSITIONS
from check_distance import values
from descendants import DerivedModes

def make_wrong(model,angle):
    bosons=[sid for kind,sid in model['fields'] if kind=='s']
    b={sid:model['currents'][2].get((('s',sid,0),),0.) for sid in bosons}
    unused=[sid for sid in bosons if abs(b[sid])<1e-12];used=[sid for sid in bosons if abs(b[sid])>1e-12]
    assert len(unused)==2 and len(used)==3
    x,y=used[:2];normal=np.sqrt(abs(b[x])**2+abs(b[y])**2)
    gaussian=[scale(field('s',unused[0]),np.sqrt(1.5)),scale(field('s',unused[1]),np.sqrt(1.5)),
        scale(add(scale(field('s',x),b[y]),scale(field('s',y),-b[x])),np.sqrt(1.5)/normal)]
    result={**model};result['currents']=[add(scale(j,np.cos(angle)),scale(g,np.sin(angle))) for j,g in zip(model['currents'],gaussian)]
    return result

def main():
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);args=p.parse_args();out=Path(args.output);out.mkdir(parents=True,exist_ok=False);result={'rows':[]};arrays={}
    with progress_run('Same theory: matched-covariance control','CPU non-affine mixtures within the existing parent bosons and ghosts') as run:
        result['relay_connected']=run.wait_connected(timeout=10);model=models_with_stress()['B'];reference=values(model);n=len(reference)//2
        indices={kind:np.r_[np.asarray([i for i in range(n) if len(PATTERNS[i//4])==order and 'T' not in PATTERNS[i//4]]),np.asarray([i for i in range(n) if len(PATTERNS[i//4])==order and 'T' not in PATTERNS[i//4]])+n] for kind,order in [('two',2),('three',3),('four',4)]}
        with run.task('Analytically covariance-matched wrong currents',total=3,unit='mixtures') as task:
            for angle in [.01,.1,.3]:
                wrong=make_wrong(model,angle);measured=values(wrong);arrays[str(angle)]=measured
                try:DerivedModes(wrong['currents']);affine=True
                except ValueError:affine=False
                row={'angle':angle,'affine_closure':affine,'full_distance':float(np.linalg.norm(measured-reference)/np.sqrt(len(reference)))}
                for kind,ix in indices.items():row[kind+'_distance']=float(np.linalg.norm((measured-reference)[ix])/np.sqrt(len(ix)))
                # All nine two-point entries, not just the selected bank.
                w=Wick();row['all_two_point_entries_max_error']=max(abs((1.2-.3)**2*w.moment([wrong['currents'][a],wrong['currents'][b]],[1.2,.3])-(1.5 if a==b else 0)) for a in range(3) for b in range(3))
                result['rows'].append(row);task.advance();print(row,flush=True)
    result['relay_flush_ok']=run.flush_ok;arrays['reference']=reference;np.savez_compressed(out/'arrays.npz',**arrays);(out/'results.json').write_text(json.dumps(result,indent=2)+'\n')

if __name__=='__main__':main()
