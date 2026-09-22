"""All integer widths through 65536; exact cubic raw variance in inverse width."""
import argparse,json,sys
from pathlib import Path
import numpy as np
from scipy.optimize import minimize_scalar
from hermitian import Law,HermitianEngine,CartanMoments
from coefficients import POSITIONS
sys.path.insert(0,str(Path(__file__).resolve().parents[4]))
from direct_wzw_progress import progress_run


def coefficients(alphas):
    alphas=np.atleast_1d(alphas);law=Law();out={n:np.zeros((len(alphas),5)) for n in ['A','B']}
    nodes=np.array([1.,.5,.25]);matrix=nodes[:,None]**np.arange(1,4)[None,:]
    for z,w,*rest in POSITIONS:
        e=HermitianEngine(law,alphas,(z,w),[1.,2.,4.,np.inf])
        for name,s2,s4,ng in [('A',2.5,6.25,1),('B',10.5,41.895,9)]:
            c=CartanMoments(e,s2,s4,ng);mu=c.two(((0,False),(1,False)))*(z-w)**2
            v=c.four(((0,False),(1,False),(0,True),(1,True))).real*abs(z-w)**4-abs(mu)**2
            coeff=np.linalg.solve(matrix,(v[:,:3]-v[:,-1:]).T).T
            out[name][:,0]+=abs(mu[:,0]-mu[:,-1])**2/104
            out[name][:,1]+=v[:,-1]/104;out[name][:,2:]+=coeff/104
    return out


def design(c,pools,work,widths):
    b,v0,v1,v2,v3=c;m=widths.astype(float);S=np.floor(work/(pools*m))
    variance=v0+v1/m+v2/m**2+v3/m**3;mse=b/m**2+variance/S
    ix=int(np.argmin(mse));return float(mse[ix]),int(widths[ix]),int(S[ix]),float(b/m[ix]**2),float(variance[ix]/S[ix])


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--output',required=True);args=ap.parse_args();out=Path(args.output);out.mkdir(parents=True,exist_ok=False)
    alphas=np.linspace(-.5,1.5,401);widths=np.arange(1,65537);budgets=[1e8,1e10,1e12];rows=[];arrays={}
    with progress_run('WZW exact raw design refinement','Cubic variance reconstruction and all integer widths through65536') as run:
        connected=run.wait_connected(timeout=10)
        with run.task('Raw designs and refinements',total=7,unit='calculations') as task:
            coeff=coefficients(alphas);task.advance()
            for name,pools in [('A',2),('B',20)]:
                arrays[name+'_bias_and_variance_coefficients']=coeff[name]
                for work in budgets:
                    solutions=np.array([design(c,pools,work,widths) for c in coeff[name]])
                    ix=int(np.argmin(solutions[:,0]));a=alphas[ix]
                    def objective(alpha):return design(coefficients([alpha])[name][0],pools,work,widths)[0]
                    lower=alphas[max(0,ix-1)];upper=alphas[min(len(alphas)-1,ix+1)]
                    opt=minimize_scalar(objective,bounds=(lower,upper),method='bounded',options={'xatol':2e-6})
                    c=coefficients([opt.x])[name][0];mse,m,S,bias,noise=design(c,pools,work,widths)
                    # For any m>=65536, Var>=v0-sum|vj|/65536^j.
                    low=coeff[name][:,1]-abs(coeff[name][:,2])/65536-abs(coeff[name][:,3])/65536**2-abs(coeff[name][:,4])/65536**3
                    tail_lower=float(pools*65536/work*np.min(low))
                    row={'model':name,'total_features':work,'alpha_numerical':float(opt.x),'width':m,'draws':S,
                        'MSE':mse,'bias_squared':bias,'sampling_MSE':noise,'grid_alpha':float(a),
                        'grid_MSE':float(solutions[ix,0]),'integer_widths_searched':65536,
                        'alpha_grid_tail_width_MSE_lower_bound':tail_lower,
                        'all_larger_widths_excluded_for_401_alpha_grid':bool(tail_lower>solutions[ix,0]),
                        'continuous_alpha_global_certificate':False,'neural_draws_executed':False}
                    rows.append(row);arrays[f'{name}_work{work:g}_grid_designs']=solutions;task.advance()
    np.savez_compressed(out/'designs.npz',alphas=alphas,**arrays)
    (out/'results.json').write_text(json.dumps({'metric':'I104 restricted to four complex Cartan outputs',
        'records':rows,'relay_connected':connected,'relay_flush_ok':run.flush_ok},indent=2)+'\n',encoding='utf-8')


if __name__=='__main__':main()
