"""Trust-region repair and exact coordinate-transport trajectory control."""
from pathlib import Path
import argparse,json,sys,time,hashlib
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from direct_wzw_progress import progress_run
from physical import PhysicalModel,geometry

def descent(model,target,initial,epsilon,steps,indices,change=None,transport=True,method='trust_geometry'):
    n=len(initial);change=np.eye(n) if change is None else change
    theta=np.linalg.solve(change,initial);trace=[];forward_calls=0;begin=time.perf_counter()
    for it in range(steps+1):
        eta=change@theta;value,d=model.evaluate(eta,epsilon,True);forward_calls+=1
        a=d[indices]@change/np.sqrt(len(indices));r=(value-target)[indices]/np.sqrt(len(indices))
        trace.append([it,float(np.linalg.norm(r)),model.distance(value,target,model.test)])
        if it==steps:break
        if method=='bounded_quadratic':
            from scipy.optimize import lsq_linear
            base=d[indices]/np.sqrt(len(indices))
            lower=np.maximum(-.02,-.3-eta);upper=np.minimum(.02,.3-eta)
            # Solve in physical covariance coordinates, transporting the result
            # to theta. Active coordinates can stay fixed while others move.
            solution=lsq_linear(np.vstack([base,np.sqrt(1e-5)*np.eye(n)]),
                np.r_[-r,np.zeros(n)],bounds=(lower,upper),method='bvls',tol=1e-12,max_iter=200)
            if not solution.success:raise RuntimeError('Bounded local least-squares solve failed')
            direction=-np.linalg.solve(change,solution.x);rate=1.
        elif method=='ordinary':
            metric=change.T@change if transport else np.eye(n)
            direction=np.linalg.solve(metric,a.T@r)
            # Fixed step in physical eta coordinates, same for transported pair.
            base=d[indices]/np.sqrt(len(indices));rate=.5/max(np.linalg.eigvalsh(base.T@base).max(),1e-20)
        else:
            metric=a.T@a+1e-5*(change.T@change if transport else np.eye(n))
            direction=np.linalg.solve(metric,a.T@r);rate=.8
        maxstep=np.max(abs(change@direction))
        rate=min(rate,.02/max(maxstep,1e-30))
        accepted=False
        for _ in range(25):
            candidate=theta-rate*direction;physical=change@candidate
            if np.max(abs(physical))>.3:rate*=.5;continue
            trial=(model.evaluate(physical,epsilon)-target)[indices]/np.sqrt(len(indices));forward_calls+=1
            if trial@trial<=r@r+1e-13*max(r@r,1e-12):accepted=True;break
            rate*=.5
        if not accepted:break
        theta=candidate
    return np.asarray(trace),change@theta,{'seconds':time.perf_counter()-begin,'forward_calls':forward_calls,'last_iteration':int(trace[-1][0]),'accepted_final_step':bool(accepted if steps else True)}

def main():
    p=argparse.ArgumentParser();p.add_argument('--programs',required=True);p.add_argument('--output',required=True);p.add_argument('--steps',type=int,default=160);p.add_argument('--method',choices=['trust_geometry','bounded_quadratic'],default='trust_geometry');p.add_argument('--seed-offset',type=int,default=0);p.add_argument('--epsilons',default='0,.01,.04');args=p.parse_args();out=Path(args.output);out.mkdir(parents=True,exist_ok=False)
    protocol={'seeds':[x+args.seed_offset for x in [8117,9029,10037,11047]],'method':args.method,'steps':args.steps,'epsilons':[float(x) for x in args.epsilons.split(',')],
        'max_parameter_step':.02,'eta_bound':.3,'metric_ridge':1e-5,'training_information':['original discovery','discovery plus calibration'],
        'heldout_unchanged':True,'initial_conditions':'scalar law changes, matched discovery error above max zero-eta error plus 0.04*U(.8,1.2)',
        'frozen_before_results':True}
    raw=(json.dumps(protocol,indent=2)+'\n').encode();(out/'protocol.json').write_bytes(raw);results={'protocol_sha256':hashlib.sha256(raw).hexdigest(),'runs':[]};arrays={}
    models={n:PhysicalModel.load(args.programs,n) for n in ['A','B']};target=models['A'].evaluate()
    with progress_run('Same theory: learning repair','CPU bounded physical steps and transported-coordinate check') as run:
        results['relay_connected']=run.wait_connected(timeout=10)
        results['coordinate_controls']={}
        for name,model in models.items():
            initial=np.full(len(model.fields),.0001);c=np.diag(np.geomspace(.2,5,len(initial)))
            t0,e0,_=descent(model,target,initial,0.,60,model.train,method='ordinary')
            t1,e1,_=descent(model,target,initial,0.,60,model.train,c,True,'ordinary')
            t2,e2,_=descent(model,target,initial,0.,60,model.train,c,False,'ordinary')
            arrays[name+'_coordinate_original']=t0;arrays[name+'_coordinate_transported']=t1;arrays[name+'_coordinate_euclidean']=t2
            results['coordinate_controls'][name]={'transported_final_parameter_discrepancy':float(np.linalg.norm(e0-e1)),'untransported_final_parameter_discrepancy':float(np.linalg.norm(e0-e2)),'transported_trajectory_discrepancy':float(np.max(abs(t0-t1)))}
        with run.task('Independent-seed bounded learning repairs',total=2*2*len(protocol['epsilons'])*4,unit='runs') as task:
            for epsilon in protocol['epsilons']:
                for seed in protocol['seeds']:
                    from scipy.optimize import brentq
                    rng=np.random.default_rng(seed);desired=max(m.distance(m.evaluate(epsilon=epsilon),target,m.train) for m in models.values())+.04*rng.uniform(.8,1.2)
                    for name,model in models.items():
                        objective=lambda x:model.distance(model.evaluate(np.full(len(model.fields),x),epsilon),target,model.train)-desired
                        grid=np.linspace(-.2,.2,161);vals=[objective(x) for x in grid];roots=[brentq(objective,grid[j],grid[j+1]) for j in range(len(grid)-1) if vals[j]*vals[j+1]<0]
                        eta=np.full(len(model.fields),min(roots,key=abs))
                        for information in ['discovery','discovery_calibration']:
                            indices=model.train if information=='discovery' else np.union1d(model.train,model.cal)
                            trace,final,stats=descent(model,target,eta,epsilon,args.steps,indices,method=args.method)
                            stats.update(model=name,seed=seed,epsilon=epsilon,information=information,final_eta=final.tolist(),initial_discovery_error_match=abs(objective(eta[0])))
                            key=f'{name}_{epsilon}_{seed}_{information}';arrays[key]=trace;stats['array_key']=key
                            value,d=model.evaluate(final,epsilon,True);geo,_,_,_=geometry(d[indices]/np.sqrt(len(indices)),(target-value)[indices]/np.sqrt(len(indices)))
                            stats['final_geometry']=geo;results['runs'].append(stats);task.advance()
                            (out/'results.json').write_text(json.dumps(results,indent=2)+'\n')
    results['relay_flush_ok']=run.flush_ok;np.savez_compressed(out/'arrays.npz',**arrays);(out/'results.json').write_text(json.dumps(results,indent=2)+'\n')

if __name__=='__main__':main()
