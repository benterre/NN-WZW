"""Check measured local kernel rates against actual expectation-gradient steps."""
from pathlib import Path
import argparse,json,sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from direct_wzw_progress import progress_run
from physical import PhysicalModel,geometry

def main():
    p=argparse.ArgumentParser();p.add_argument('--programs',required=True);p.add_argument('--output',required=True);args=p.parse_args();out=Path(args.output);out.mkdir(parents=True,exist_ok=False)
    models={n:PhysicalModel.load(args.programs,n) for n in ['A','B']};target=models['A'].evaluate();result={'rows':[]};arrays={}
    with progress_run('Same theory: local rate check','CPU measured linear response versus finite gradient trajectories') as run:
        result['relay_connected']=run.wait_connected(timeout=10)
        with run.task('Shrinking physical perturbations',total=6,unit='trajectories') as task:
            for name,model in models.items():
                for amplitude in [1e-2,1e-3,1e-4]:
                    eta=np.full(len(model.fields),amplitude);value,d=model.evaluate(eta,jacobian=True);ix=model.train
                    a=d[ix]/np.sqrt(len(ix));h=a@a.T;rate=.5/np.linalg.eigvalsh(h).max();r=(value-target)[ix]/np.sqrt(len(ix));prediction=r.copy();initial_norm=np.linalg.norm(r)
                    test_prediction=(value-target)[model.test]/np.sqrt(len(model.test));cross=d[model.test]@a.T/np.sqrt(len(model.test));trajectory=[]
                    for it in range(41):
                        actual,derivative=model.evaluate(eta,jacobian=True);aa=derivative[ix]/np.sqrt(len(ix));rr=(actual-target)[ix]/np.sqrt(len(ix))
                        held=(actual-target)[model.test]/np.sqrt(len(model.test))
                        trajectory.append([it,np.linalg.norm(rr),np.linalg.norm(prediction),np.linalg.norm(rr-prediction)/initial_norm,np.linalg.norm(aa@aa.T-h)/np.linalg.norm(h),np.linalg.norm(held-test_prediction)/initial_norm])
                        if it==40:break
                        eta-=rate*aa.T@rr
                        test_prediction-=rate*cross@prediction
                        prediction-=rate*h@prediction
                    key=f'{name}_{amplitude}';arrays[key]=np.asarray(trajectory)
                    result['rows'].append({'model':name,'amplitude':amplitude,'relative_linearization_error':float(max(row[3] for row in trajectory)),'kernel_drift':float(max(row[4] for row in trajectory)),'heldout_linearization_error':float(max(row[5] for row in trajectory)),'step_size':float(rate)});task.advance()
        da=models['A'].evaluate(jacobian=True)[1];db=models['B'].evaluate(jacobian=True)[1]
        ga,ua,sa,va=geometry(da,np.zeros(len(target)));gb,ub,sb,vb=geometry(db,np.zeros(len(target)))
        extra=ub-ua@(ua.T@ub);u,s,v=np.linalg.svd(extra,full_matrices=False);direction=u[:,0]
        result['additional_parent_direction']={'unit_norm':float(np.linalg.norm(direction)),'A_inaccessible_fraction':float(np.linalg.norm(direction-ua@(ua.T@direction))**2),'B_inaccessible_fraction':float(np.linalg.norm(direction-ub@(ub.T@direction))**2)}
        arrays['additional_parent_direction']=direction
    result['relay_flush_ok']=run.flush_ok;np.savez_compressed(out/'arrays.npz',**arrays);(out/'results.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))

if __name__=='__main__':main()
