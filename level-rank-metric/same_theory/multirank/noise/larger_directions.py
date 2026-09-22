"""Multiple normalized Cartan directions in every requested ordered pair."""
import argparse,json,sys
from pathlib import Path
from fractions import Fraction as F
import numpy as np
from hermitian import Law,HermitianEngine,CartanMoments
from larger_cartan import PAIRS
from coefficients import POSITIONS
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'algebra'))
from atlas import cartan_vectors,cartan_components
sys.path.insert(0,str(Path(__file__).resolve().parents[4]))
from direct_wzw_progress import progress_run


def exact_sums(r,k,h):
    s,g=cartan_components(r,k,h)
    return [sum(w*w*l for w,l in s),sum(w**4*l*l for w,l in s),sum(x*x for x in g),sum(x**4 for x in g)]


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--output',required=True);args=ap.parse_args();out=Path(args.output);out.mkdir(parents=True,exist_ok=False)
    z,w=POSITIONS[0][:2];law=Law();alphas=[0.,.48,1.04,2.];widths=[256.,8192.,np.inf];e=HermitianEngine(law,alphas,(z,w),widths)
    arrays={};rows=[]
    with progress_run('WZW multiple Cartan direction noise','Exact coefficient sums with physically normalized selected directions') as run:
        connected=run.wait_connected(timeout=10)
        with run.task('Same-theory Cartan direction banks',total=len(PAIRS),unit='pairs') as task:
            for N,k in PAIRS:
                for i,h in enumerate(cartan_vectors(N)):
                    norm=2*sum(x*x for x in h);row={'N':N,'k':k,'generator':f'H{i}','normalization_2trh2_before':str(norm)}
                    sa=exact_sums(N,k,h);sb=exact_sums(N*k,1,tuple(x for x in h for j in range(k)))
                    assert sb[2]==k*k*sa[2] and sb[3]==k*k*sa[3]
                    for name,sums in [('A',sa),('B',sb)]:
                        sums=[sums[0]/norm,sums[1]/norm**2,sums[2]/norm,sums[3]/norm**2]
                        c=CartanMoments(e,*map(float,sums))
                        mu=c.two(((0,False),(1,False)))*(z-w)**2
                        v=c.four(((0,False),(1,False),(0,True),(1,True))).real*abs(z-w)**4-abs(mu)**2
                        row[name]={'exact_coefficient_sums':[str(x) for x in sums],'raw_variance':v.tolist()}
                        arrays[f'{N}_{k}_H{i}_{name}_variance']=v
                    rows.append(row)
                task.advance()
    np.savez_compressed(out/'direction_variances.npz',alphas=alphas,widths=widths,**arrays)
    (out/'results.json').write_text(json.dumps({'rows':rows,'direction_count':len(rows),'relay_connected':connected,'relay_flush_ok':run.flush_ok},indent=2)+'\n',encoding='utf-8')


if __name__=='__main__':main()
