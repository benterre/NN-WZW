"""Complete finite-field trajectories under transported parameter coordinates."""
import argparse,json,sys
from pathlib import Path
import numpy as np
from finite_fields import models_with_stress,generate,forward,Law
from run_learning import matrix,TEACHER
sys.path.insert(0,str(Path(__file__).resolve().parents[4]))
from direct_wzw_progress import progress_run


def trajectory(model,jets,alg,mode,task):
    C=np.diag([1,10,.1,2]) if mode!='original' else np.eye(4);u=np.zeros(4)
    target,_=forward(model,jets,TEACHER);_,j=forward(model,jets,C@u);J=matrix(j);eta=.3/np.linalg.eigvalsh(J.T@J/len(J))[-1];history=[]
    for step in range(12):
        theta=C@u;y,j=forward(model,jets,theta);J=matrix(j);v=np.r_[(y-target).real.ravel(),(y-target).imag.ravel()]
        g=J.T@v/len(v);H=J.T@J/len(v);gu=C.T@g
        if alg=='ordinary':du=eta*(np.linalg.solve(C.T@C,gu) if mode!='untransported' else gu)
        else:
            damp=1e-9*np.trace(H);metric=C.T@(H+damp*np.eye(4))@C if mode!='untransported' else (J@C).T@(J@C)/len(v)+damp*np.eye(4)
            du=np.linalg.solve(metric,gu)
        # Physical constraint and step norm transported exactly to u coordinates.
        delta=C@du
        if np.linalg.norm(delta)>.08:delta*=.08/np.linalg.norm(delta)
        theta=np.clip(theta-delta,-.15,.15);u=np.linalg.solve(C,theta);history.append(theta.tolist());task.advance()
    return np.array(history)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--output',required=True);a=ap.parse_args();out=Path(a.output);out.mkdir(parents=True,exist_ok=False);rows=[]
    with progress_run('WZW optimizer coordinate control','Transport step metric, damping and constraints on unchanged finite neural functions') as run:
        connected=run.wait_connected(10)
        with run.task('Coordinate training steps',total=144,unit='steps') as task:
            for name,model in models_with_stress().items():
                jets=generate(model,Law(),(.35,.7),8,16,[1+.13j,.44-.09j],np.random.default_rng(9288))
                for alg in ['ordinary','preconditioned']:
                    h={mode:trajectory(model,jets,alg,mode,task) for mode in ['original','transported','untransported']}
                    diff=float(abs(h['original']-h['transported']).max());assert diff<1e-10
                    rows.append({'model':name,'algorithm':alg,'transported_max_parameter_difference':diff,
                      'untransported_max_parameter_difference':float(abs(h['original']-h['untransported']).max()),'histories':{k:v.tolist() for k,v in h.items()}})
    (out/'results.json').write_text(json.dumps({'rows':rows,'connected':connected,'flush':run.flush_ok},indent=2)+'\n',encoding='utf-8')


if __name__=='__main__':main()
