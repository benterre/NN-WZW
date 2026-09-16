"""Calibrate the refined physical estimator and validate tighter Ward probes."""
from pathlib import Path
import argparse,json,sys,time
import numpy as np
from scipy.optimize import brentq,lsq_linear
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from direct_wzw_progress import progress_run
from physical import PhysicalModel
from extrapolate_regulator import Extrapolated
from final_validation import NEW,vector,ward

class FixedParameters:
    def __init__(self,model,eta):self.model,self.eta=model,eta
    def correlator(self,pattern,positions,eta=None,epsilon=0.,jacobian=False):
        return self.model.correlator(pattern,positions,self.eta,epsilon,jacobian)

def fit(model,target,eta,epsilon,indices,penalty=1e-6):
    start=time.perf_counter();trajectory=[];n=len(eta);calls=0
    for step in range(161):
        value,d=model.evaluate(eta,epsilon,True);calls+=1;a=d[indices]/np.sqrt(len(indices));r=(value-target)[indices]/np.sqrt(len(indices));loss=r@r+penalty*(eta@eta)
        trajectory.append([step,float(np.linalg.norm(r)),float(np.linalg.norm(eta)),float(loss)])
        gradient=a.T@r+penalty*eta
        if step==160 or np.linalg.norm(gradient)<1e-11:break
        local=lsq_linear(np.vstack([a,np.sqrt(penalty)*np.eye(n)]),np.r_[-r,-np.sqrt(penalty)*eta],
            bounds=(np.maximum(-.02,-.3-eta),np.minimum(.02,.3-eta)),method='bvls',tol=1e-12,max_iter=200)
        if not local.success:raise RuntimeError('Constrained physical fit did not solve its local step')
        accepted=False;fraction=1.
        for _ in range(25):
            candidate=eta+fraction*local.x;rr=(model.evaluate(candidate,epsilon)-target)[indices]/np.sqrt(len(indices));calls+=1
            if rr@rr+penalty*(candidate@candidate)<=loss+1e-14*max(loss,1e-12):accepted=True;break
            fraction*=.5
        if not accepted:break
        eta=candidate
    return eta,np.asarray(trajectory),{'seconds':time.perf_counter()-start,'forward_calls':calls,'iterations':step}

def main():
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);args=p.parse_args();out=Path(args.output);out.mkdir(parents=True,exist_ok=False);root=Path(__file__).resolve().parent/'results'
    protocol={'epsilon':.000125,'seeds':[62003,64007,66013,68023],'current_formulas_fixed':True,
        'estimators':['raw','extrapolated'],'max_steps':160,'log_covariance_bound':.3,'max_step':.02,
        'loss_prior_penalty':1e-6,'training':'original discovery plus calibration; all NEW positions excluded',
        'tighter_Ward_separations':[.075,.027,.012],'start_error':'0.05*Uniform(.9,1.1), same per paired model',
        'extrapolation':'fixed 2 m(epsilon/2)-m(epsilon); signed estimator, not positive law',
        'parameter_penalty':'Euclidean log covariance coordinates; transport its metric under coordinate changes'}
    (out/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n');base={n:PhysicalModel.load(root/'probes_main',n) for n in ['A','B']};target=base['A'].evaluate();test_target=vector(base['A'],NEW);result={'rows':[]};arrays={}
    with progress_run('Same theory: refined estimator training','CPU physical covariance calibration and untouched tighter Ward probes') as run:
        result['relay_connected']=run.wait_connected(timeout=10)
        with run.task('Raw and bias-corrected physical calibration',total=16,unit='fits') as task:
            for seed in protocol['seeds']:
                desired=.05*np.random.default_rng(seed).uniform(.9,1.1)
                for name in ['A','B']:
                    for method,model in [('raw',base[name]),('extrapolated',Extrapolated(base[name]))]:
                        indices=np.union1d(model.train,model.cal);epsilon=protocol['epsilon']
                        objective=lambda x:model.distance(model.evaluate(np.full(len(model.fields),x),epsilon),target,indices)-desired
                        grid=np.linspace(-.2,.2,161);vals=[objective(x) for x in grid];roots=[brentq(objective,grid[j],grid[j+1]) for j in range(len(grid)-1) if vals[j]*vals[j+1]<0]
                        initial=np.full(len(model.fields),min(roots,key=abs));eta,trace,stats=fit(model,target,initial,epsilon,indices)
                        prediction=vector(model,NEW,eta,epsilon);fixed=FixedParameters(model,eta);checks=[ward(fixed,epsilon,d) for d in protocol['tighter_Ward_separations']]
                        stats.update(model=name,method=method,seed=seed,final_eta=eta.tolist(),relative_fresh_error=float(np.linalg.norm(prediction-test_target)/np.linalg.norm(test_target)),
                            **{kind+'_max_relative_residual':max(c[kind] for c in checks) for kind in ['three','four','TJJ']})
                        result['rows'].append(stats);arrays[f'{name}_{method}_{seed}']=trace;task.advance()
    result['relay_flush_ok']=run.flush_ok;np.savez_compressed(out/'arrays.npz',**arrays);(out/'results.json').write_text(json.dumps(result,indent=2)+'\n')
    for name in ['A','B']:
        for method in ['raw','extrapolated']:
            rows=[r for r in result['rows'] if r['model']==name and r['method']==method]
            print(name,method,{k:max(r[k] for r in rows) for k in ['relative_fresh_error','three_max_relative_residual','four_max_relative_residual','TJJ_max_relative_residual','seconds']})

if __name__=='__main__':main()
