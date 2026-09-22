"""Exact conjugated principal variances for the simple-root Cartan of every pair.

This is a selected sector of SU(N), never a whole-bank SU(N) covariance.
"""
import argparse,json,sys
from pathlib import Path
import numpy as np
from hermitian import Law,HermitianEngine,CartanMoments
from coefficients import POSITIONS
sys.path.insert(0,str(Path(__file__).resolve().parents[4]))
from direct_wzw_progress import progress_run

PAIRS=[(2,1),(3,1),(2,2),(2,3),(3,2),(2,4),(4,2),(2,5),(5,2),(3,3),
       (2,6),(6,2),(3,4),(4,3),(2,7),(7,2),(2,8),(8,2),(4,4),(3,5),(5,3),
       (3,6),(6,3),(2,9),(9,2),(4,6),(6,4),(3,8),(8,3)]


def sums(N,k,parent=False):
    h=np.zeros(N);h[:2]=[.5,-.5]
    if parent:h=np.repeat(h,k);level=1
    else:level=k
    rank=len(h);tail=0.;square=[];ghost=[]
    for i in range(rank-1):
        r=rank-i
        square.append((rank+level)/(r*(r-1))*((r-1)*h[i]-sum(h[i+1:]))**2)
        ghost.extend(h[j]-h[i] for j in range(i+1,rank))
    return {'scalar_square_sum':sum(square),'scalar_fourth_sum':sum(x*x for x in square),
            'ghost_square_sum':sum(x*x for x in ghost),'ghost_fourth_sum':sum(x**4 for x in ghost)}


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--output',required=True);args=ap.parse_args();out=Path(args.output);out.mkdir(parents=True,exist_ok=False)
    law=Law();alphas=[0.,.48,1.04,2.];widths=[256.,8192.,np.inf];z,w=POSITIONS[0][:2]
    e=HermitianEngine(law,alphas,(z,w),widths);rows=[];arrays={}
    with progress_run('WZW larger-parent raw Cartan noise','Exact selected simple-root Cartan sector for 29 same-theory pairs') as run:
        connected=run.wait_connected(timeout=10)
        with run.task('Same-theory Cartan pairs',total=len(PAIRS),unit='pairs') as task:
            for N,k in PAIRS:
                row={'N':N,'k':k,'parent_rank':N*k,'sector':'one normalized simple-root Cartan, first frozen position pair'}
                for name,parent in [('A',False),('B',True)]:
                    s=sums(N,k,parent)
                    c=CartanMoments(e,s['scalar_square_sum'],s['scalar_fourth_sum'],s['ghost_square_sum'],s['ghost_fourth_sum'])
                    mu=c.two(((0,False),(1,False)))*(z-w)**2
                    var=c.four(((0,False),(1,False),(0,True),(1,True))).real*abs(z-w)**4-abs(mu)**2
                    row[name]={'coefficient_sums':s,'raw_complex_variance':var.tolist()}
                    arrays[f'{N}_{k}_{name}_variance']=var;arrays[f'{N}_{k}_{name}_mean']=mu
                assert np.isclose(row['B']['coefficient_sums']['ghost_square_sum'],k*k*row['A']['coefficient_sums']['ghost_square_sum'])
                assert np.isclose(row['B']['coefficient_sums']['ghost_fourth_sum'],k*k*row['A']['coefficient_sums']['ghost_fourth_sum'])
                if k==1:assert np.array_equal(arrays[f'{N}_{k}_A_variance'],arrays[f'{N}_{k}_B_variance'])
                rows.append(row);task.advance()
    np.savez_compressed(out/'principal_variances.npz',alphas=alphas,widths=widths,**arrays)
    (out/'results.json').write_text(json.dumps({'law':law.__dict__,'alphas':alphas,'widths':[256,8192,'infinite'],
        'rows':rows,'relay_connected':connected,'relay_flush_ok':run.flush_ok},indent=2)+'\n',encoding='utf-8')


if __name__=='__main__':main()
