"""Numerical raw-Cartan MSE design on a predeclared finite design grid.

The restriction of the original metric is retained. This is neither a
whole-bank optimum nor a global alpha certificate. Features, not width,
are the resource constraint.
"""
import argparse,json,sys
from pathlib import Path
import numpy as np
from hermitian import Law,HermitianEngine,CartanMoments
from coefficients import POSITIONS
sys.path.insert(0,str(Path(__file__).resolve().parents[4]))
from direct_wzw_progress import progress_run


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--output',required=True);args=ap.parse_args();out=Path(args.output);out.mkdir(parents=True,exist_ok=False)
    law=Law();alphas=np.linspace(-.5,1.5,101);widths=2.**np.arange(3,17);budgets=[1e8,1e10,1e12];records=[];arrays={}
    with progress_run('WZW raw Cartan MSE designs','Exact bias and Hermitian variance under counted full feature budgets') as run:
        connected=run.wait_connected(timeout=10)
        with run.task('Exact position contributions',total=4,unit='positions') as task:
            accum={name:dict(bias2=np.zeros((len(alphas),len(widths))),variance=np.zeros((len(alphas),len(widths)))) for name in ['A','B']}
            for z,w,*rest in POSITIONS:
                e=HermitianEngine(law,alphas,(z,w),np.r_[widths,np.inf])
                for name,s2,s4,ng in [('A',2.5,6.25,1),('B',10.5,41.895,9)]:
                    c=CartanMoments(e,s2,s4,ng);mu=c.two(((0,False),(1,False)))*(z-w)**2
                    variance=c.four(((0,False),(1,False),(0,True),(1,True))).real*abs(z-w)**4-abs(mu)**2
                    accum[name]['bias2']+=abs(mu[:,:-1]-mu[:,-1:])**2/104
                    accum[name]['variance']+=variance[:,:-1]/104
                task.advance()
        for name,pools in [('A',2),('B',20)]:
            arrays[name+'_bias2']=accum[name]['bias2'];arrays[name+'_variance']=accum[name]['variance']
            for work in budgets:
                S=np.floor(work/(pools*widths));mse=accum[name]['bias2']+accum[name]['variance']/S
                ia,im=np.unravel_index(np.argmin(mse),mse.shape)
                records.append({'model':name,'total_feature_budget':work,'alpha_grid_minimum':float(alphas[ia]),
                    'width':int(widths[im]),'independent_networks':int(S[im]),'MSE':float(mse[ia,im]),
                    'width_bias_squared':float(accum[name]['bias2'][ia,im]),'sampling_MSE':float(accum[name]['variance'][ia,im]/S[im]),
                    'boundary_width':bool(im in [0,len(widths)-1]),'full_bank_optimum':False})
                arrays[f'{name}_MSE_{work:g}']=mse
    np.savez_compressed(out/'designs.npz',alphas=alphas,widths=widths,**arrays)
    (out/'results.json').write_text(json.dumps({'alpha_interval':[-.5,1.5],'alpha_step':.02,
       'metric':'restriction of I104 to four complex Cartan entries','records':records,
       'relay_connected':connected,'relay_flush_ok':run.flush_ok},indent=2)+'\n',encoding='utf-8')


if __name__=='__main__':main()
