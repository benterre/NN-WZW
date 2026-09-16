"""CPU expectation-law calibration, physical response, and coordinate controls."""
from pathlib import Path
import argparse,hashlib,json,sys,time
import numpy as np
from scipy.linalg import subspace_angles
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from direct_wzw_progress import progress_run
from physical import PhysicalModel,geometry

def train(model,target,eta0,epsilon,steps,mode):
    eta=eta0.copy();values,d=model.evaluate(eta,epsilon,True);ix=model.train
    residual=(values-target)[ix]/np.sqrt(len(ix));d0=d[ix]/np.sqrt(len(ix))
    if mode=='ordinary':metric=np.eye(len(eta))
    else:metric=d0.T@d0+np.eye(len(eta))*1e-4
    h=d0@np.linalg.solve(metric,d0.T);rate=.7/max(np.linalg.eigvalsh(h).max(),1e-20)
    predicted=residual.copy();trajectory=[];begin=time.perf_counter();backtracks=0;accepted_rates=[];status="step_budget"
    for it in range(steps+1):
        values,d=model.evaluate(eta,epsilon,True)
        dd=d[ix]/np.sqrt(len(ix));r=(values-target)[ix]/np.sqrt(len(ix))
        trajectory.append([it,float(np.linalg.norm(r)),model.distance(values,target,model.test),float(np.linalg.norm(predicted)),float(np.linalg.norm(dd@np.linalg.solve(metric,dd.T)-h)/max(np.linalg.norm(h),1e-20))])
        if it==steps:break
        direction=np.linalg.solve(metric,dd.T@r)
        trial_rate=rate
        for attempt in range(30):
            candidate=np.clip(eta-trial_rate*direction,-.3,.3)
            candidate_r=(model.evaluate(candidate,epsilon)-target)[ix]/np.sqrt(len(ix))
            if candidate_r@candidate_r <= r@r+1e-14*max(r@r,1e-12):break
            trial_rate*=.5;backtracks+=1
        else:
            status='roundoff_or_constrained_stall';break
        eta=candidate;accepted_rates.append(trial_rate)
        predicted=predicted-trial_rate*h@predicted
    return {'status':status,'mode':mode,'epsilon':epsilon,'steps':steps,'eta_initial':eta0.tolist(),'eta_final':eta.tolist(),'rate':float(rate),'backtracks':backtracks,'accepted_rates':accepted_rates,'seconds':time.perf_counter()-begin,'trajectory':trajectory}

def main():
    p=argparse.ArgumentParser();p.add_argument('--programs',required=True);p.add_argument('--output',required=True);p.add_argument('--steps',type=int,default=180);p.add_argument('--seeds',type=int,default=4);args=p.parse_args()
    out=Path(args.output);out.mkdir(parents=True,exist_ok=False)
    protocol={'seeds':list(range(202609180,202609180+args.seeds)),'epsilons':[0.,.01,.04],
              'steps':args.steps,'eta_bound':.3,'starting_error_above_max_untrained':.04,
              'metric_ridge':1e-4,'step_fraction':.7,'step_acceptance':'backtrack both methods until actual loss does not increase, max 30 halvings','physical_weights':'fixed identity / real output count',
              'train':'configuration 0 except patterns 1,6,8','calibration':'configuration 1',
              'heldout':'configurations 2,3 plus withheld patterns','frozen_before_results':True}
    raw=(json.dumps(protocol,indent=2)+'\n').encode();(out/'protocol.json').write_bytes(raw)
    result={'protocol_sha256':hashlib.sha256(raw).hexdigest()};arrays={};models={name:PhysicalModel.load(args.programs,name) for name in ['A','B']}
    with progress_run('Same WZW theory: learning','CPU covariance-law response and actual gradient trajectories') as run:
        result['relay_connected']=run.wait_connected(timeout=10)
        target=models['A'].evaluate();arrays['target']=target
        result['exact_physical_distance']=models['A'].distance(target,models['B'].evaluate())
        bases={};result['geometry']={};result['timings']={}
        with run.task('Response geometry and coordinate equivalence',total=2,unit='models') as task:
            for name,model in models.items():
                value,d=model.evaluate(jacobian=True);arrays[name+'_D']=d;arrays[name+'_m']=value
                g,u,s,v=geometry(d/np.sqrt(len(value)),np.zeros_like(value));result['geometry'][name]=g;bases[name]=u
                begin=time.perf_counter()
                for _ in range(50):model.evaluate()
                forward=(time.perf_counter()-begin)/50
                begin=time.perf_counter()
                for _ in range(50):model.evaluate(jacobian=True)
                backward=(time.perf_counter()-begin)/50
                result['timings'][name]={'forward_seconds':forward,'value_jacobian_seconds':backward,'program_bytes':sum(p.bytes for p in model.programs),'diagrams':sum(len(p.coefficients) for p in model.programs),'parameters':len(model.fields)}
                change=np.diag(np.geomspace(.2,5,len(model.fields)))
                dd=d@change;h=d@d.T;euclidean=dd@dd.T;transported=dd@np.linalg.solve(change.T@change,dd.T)
                result['geometry'][name]['coordinate_euclidean_kernel_relative_change']=float(np.linalg.norm(h-euclidean)/np.linalg.norm(h))
                result['geometry'][name]['coordinate_transported_kernel_relative_error']=float(np.linalg.norm(h-transported)/np.linalg.norm(h))
                step=2e-6;fd=np.column_stack([(model.evaluate(np.eye(len(model.fields))[j]*step)-model.evaluate(-np.eye(len(model.fields))[j]*step))/(2*step) for j in range(len(model.fields))])
                result['geometry'][name]['jacobian_fd_relative_error']=float(np.linalg.norm(fd-d)/np.linalg.norm(d));task.advance()
        result['principal_angles_degrees']=np.degrees(subspace_angles(bases['A'],bases['B'])).tolist()
        result['regulator_curve']=[{'epsilon':e,**{name:model.distance(model.evaluate(epsilon=e),target,model.test) for name,model in models.items()},'pair_distance':models['A'].distance(models['A'].evaluate(epsilon=e),models['B'].evaluate(epsilon=e))} for e in [.08,.04,.02,.01,.005,.0025,0.]]
        result['training']=[]
        with run.task('Matched calibration tasks',total=2*len(protocol['epsilons'])*args.seeds*2,unit='runs') as task:
            for eps in protocol['epsilons']:
                for seed in protocol['seeds']:
                    # Same common physical starting discrepancy: a shared scalar
                    # covariance deformation is matched by a one-dimensional
                    # calibration (no output adapter). Only initial states use it.
                    rng=np.random.default_rng(seed)
                    desired=max(m.distance(m.evaluate(epsilon=eps),target,m.train) for m in models.values())+.04*rng.uniform(.8,1.2)
                    for name,model in models.items():
                        from scipy.optimize import brentq
                        objective=lambda x:model.distance(model.evaluate(np.full(len(model.fields),x),eps),target,model.train)-desired
                        grid=np.linspace(-.2,.2,161)
                        vals=[objective(x) for x in grid];roots=[]
                        for j in range(len(grid)-1):
                            if vals[j]*vals[j+1]<0:roots.append(brentq(objective,grid[j],grid[j+1],xtol=1e-13))
                        if not roots:raise RuntimeError('No starting error match in declared covariance family')
                        eta=np.full(len(model.fields),min(roots,key=abs))
                        values,d=model.evaluate(eta,eps,True);ix=model.train
                        g,_,_,_=geometry(d[ix]/np.sqrt(len(ix)),(target-values)[ix]/np.sqrt(len(ix)))
                        for mode in ['ordinary','fixed_geometry']:
                            row=train(model,target,eta,eps,args.steps,mode);row.update(model=name,seed=seed,initial_error_match=abs(model.distance(values,target,ix)-desired),local_geometry=g)
                            result['training'].append(row);task.advance()
                            (out/'results.json').write_text(json.dumps(result,indent=2)+'\n')
    result['relay_flush_ok']=run.flush_ok
    np.savez_compressed(out/'arrays.npz',**arrays);(out/'results.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k not in ['training','geometry']},indent=2))

if __name__=='__main__':main()
