"""Independent finite-neural trainings on a specified coupled current-response task."""
import argparse,json,hashlib,sys,time
from pathlib import Path
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.stats import beta,binomtest
from finite_fields import Law,models_with_stress,generate,forward,amplitude_basis
ROOT=Path(__file__).resolve().parents[4];sys.path.insert(0,str(ROOT))
from direct_wzw_progress import progress_run

TRAIN=[1.2+.1j,.6-.15j,.1+.2j]
FRESH=[1.17+.21j,.73-.13j,.27+.08j,-.18-.11j]
TEACHER=np.array([.06,-.03,.05,.02])

def rms(y):return float(np.mean(abs(y)**2))
def matrix(j):return np.concatenate([j.real.reshape(-1,4),j.imag.reshape(-1,4)])
def fit(model,jets,steps,algorithm,task):
    teacher,_=forward(model,jets,TEACHER);theta=np.zeros(4)
    initial,j0=forward(model,jets,theta);J0=matrix(j0);H0=J0.T@J0/len(J0)
    eig=np.linalg.eigvalsh(H0);eta=.3/eig[-1];history=[];start=time.process_time()
    r0=np.r_[((initial-teacher).real).ravel(),((initial-teacher).imag).ravel()]
    accessibility=float((J0.T@r0)@np.linalg.pinv(J0.T@J0)@(J0.T@r0)/(r0@r0))
    for iteration in range(steps):
        y,j=forward(model,jets,theta);res=y-teacher;J=matrix(j)
        rv=np.r_[res.real.ravel(),res.imag.ravel()];gradient=J.T@rv/len(rv)
        H=J.T@J/len(rv)
        direction=eta*gradient if algorithm=='ordinary' else np.linalg.solve(H+1e-9*np.eye(4)*np.trace(H),gradient)
        if np.linalg.norm(direction)>.08:direction*=.08/np.linalg.norm(direction)
        theta=np.clip(theta-direction,-.15,.15)
        history.append([iteration,rms(res),*theta]);task.advance()
    cpu=time.process_time()-start;y,j=forward(model,jets,theta);J=matrix(j);H=J.T@J/len(J)
    # Independent-example gradient contributions quantify stochastic optimization noise.
    per=np.real(np.einsum('szoa,szo->sa',np.conj(j0),initial-teacher))/(2*initial.shape[1]*initial.shape[2])
    return theta,np.asarray(history),{'CPU_training':cpu,'initial_eigenvalues':eig.tolist(),
      'response_condition':float(eig[-1]/eig[0]),'target_accessibility':accessibility,
      'parameter_Gram_relative_drift':float(np.linalg.norm(H-H0)/np.linalg.norm(H0)),
      'response_kernel_relative_drift':float(np.sqrt(max(0.,np.linalg.norm(J.T@J)**2+np.linalg.norm(J0.T@J0)**2-2*np.linalg.norm(J.T@J0)**2))/np.linalg.norm(J0.T@J0)),
      'initial_gradient_covariance':np.cov(per,rowvar=False).tolist(),'initial_step':float(eta)}

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--output',required=True);ap.add_argument('--smoke',action='store_true');ap.add_argument('--resume-from',type=Path);a=ap.parse_args()
    out=Path(a.output);out.mkdir(parents=True,exist_ok=False);law=Law();models=models_with_stress()
    laws=[law,Law(.015,36,.22)]
    robust=lambda x:max(np.exp(l.logL(x)+l.logL(2*d-x)-2*l.logL(d)) for l in laws for d in (0,1))
    rr=minimize_scalar(robust,bounds=(0,1),method='bounded',options={'xatol':1e-10});ar=float(rr.x)
    repetitions=1 if a.smoke else 12;trainS=16 if a.smoke else 128;freshS=32 if a.smoke else 512;steps=2 if a.smoke else 40
    protocol={'task':'supervised current/stress response to a shared random input; not a quantum expectation loss',
      'teacher':TEACHER.tolist(),'trainable':'four shared normalized odd-amplitude shape parameters; elementary covariances fixed exactly',
      'initial':[0]*4,'bounds':[-.15,.15],'law':law.__dict__,'width_per_pool':16,'training_networks':trainS,'fresh_networks':freshS,
      'repetitions':repetitions,'ordinary_steps':steps,'preconditioned_steps':2 if a.smoke else 6,
      'train_positions':[[z.real,z.imag] for z in TRAIN],'fresh_positions':[[z.real,z.imag] for z in FRESH],
      'metric':'unwhitened equally weighted real/imag three current plus full stress outputs; no cross-A/B loss comparison',
      'robust_alpha':ar,'robust_objective':'minimax normalized positive fourth feature moments for real scalar derivative d=0,1 at two frozen finite laws',
      'improvement_gate':'fresh squared loss <=0.8 initial fresh squared loss; independent-run exact binomial success interval',
      'alpha_comparison_gate':'at least 20 percent fresh-loss reduction; paired exact sign test, Holm correction across candidate comparisons',
      'algorithms':['ordinary','Gauss-Newton preconditioned'],'selection':'no validation or teacher loss tunes steps, step rule, bounds, or alphas',
      'inference':'fresh base Gaussian amplitudes, phases and exact radial draws pushed through fitted amplitude transform and fixed physical polynomials',
      'scope':'within-representation law-response learning only; alpha candidates give distinct finite targets, limiting elementary covariance is common',
      'cost':'feature generation, polynomial evaluation, training, and validation timed separately; four trained parameters plus random network parameters',
      'seed':2026092201,'smoke':a.smoke}
    raw=json.dumps(protocol,indent=2).encode();(out/'protocol.json').write_bytes(raw);result={'protocol_sha256':hashlib.sha256(raw).hexdigest(),'runs':[],
      'diagnostic_schema':'v2_optimizer_gradient_and_output_kernel',
      'source_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path(__file__),Path(__file__).with_name('finite_fields.py')]}}
    if a.resume_from:
        previous=json.loads((a.resume_from/'checkpoint.json').read_text(encoding='utf-8'))
        if previous['protocol_sha256']!=result['protocol_sha256']:raise ValueError('Frozen protocol differs')
        if previous.get('diagnostic_schema')!=result['diagnostic_schema']:raise ValueError('Cannot combine historical and corrected diagnostic schemas; analyze historical results separately')
        result['runs']=previous['runs'];result['resumed_from']=str(a.resume_from);result['retained_runs']=len(previous['runs'])
    completed={(r['model'],r['arm'],r['repetition'],r['algorithm']) for r in result['runs']}
    arms=lambda name:{'zero':(0.,0.),'bank_bias':(1.046 if name=='A' else 1.04,)*2,'conditional_MSE':(.48,.48),'derivative_robust':(ar,ar),'species_positive':(1.,.5)}
    with progress_run('WZW finite-field parameter learning','Sampled neural outputs, fixed physical readouts, four amplitude-shape parameters') as run:
        result['relay_connected']=run.wait_connected(10)
        count=(1 if a.smoke else 2)*(1 if a.smoke else 5)*repetitions*(steps+(2 if a.smoke else 6))-sum(steps if r['algorithm']=='ordinary' else (2 if a.smoke else 6) for r in result['runs'])
        with run.task('Neural training steps',total=count,unit='steps') as task:
            for name in (['A'] if a.smoke else ['A','B']):
                model=models[name]
                for label,alphas in list(arms(name).items())[:1 if a.smoke else 5]:
                    for rep in range(repetitions):
                        if all((name,label,rep,alg) in completed for alg in ['ordinary','preconditioned']):continue
                        seed=protocol['seed']+rep*100+10000*(name=='B');rng=np.random.default_rng(seed)
                        start=time.process_time();jets=generate(model,law,alphas,16,trainS,TRAIN,rng);gen=time.process_time()-start
                        start=time.process_time();fresh=generate(model,law,alphas,16,freshS,FRESH,np.random.default_rng(seed+500000));freshgen=time.process_time()-start
                        yteacher,_=forward(model,fresh,TEACHER);yinitial,_=forward(model,fresh,np.zeros(4))
                        for algorithm in ['ordinary','preconditioned']:
                            if (name,label,rep,algorithm) in completed:continue
                            nsteps=steps if algorithm=='ordinary' else (2 if a.smoke else 6)
                            theta,hist,stats=fit(model,jets,nsteps,algorithm,task)
                            start=time.process_time();pred,_=forward(model,fresh,theta);elapsed=time.process_time()-start
                            residual=pred-yteacher;initial=yinitial-yteacher;final=rms(residual);initialloss=rms(initial)
                            row={'model':name,'arm':label,'alpha_scalar':alphas[0],'alpha_ghost':alphas[1],'repetition':rep,
                                 'algorithm':algorithm,'parameters':theta.tolist(),'initial_fresh_loss':initialloss,'final_fresh_loss':final,
                                 'loss_ratio':final/initialloss,'improved':final<=.8*initialloss,'fresh_sector_losses':np.mean(abs(residual)**2,axis=(0,1)).tolist(),
                                 'fresh_ensemble_mean_residual_RMS':float(np.sqrt(np.mean(abs(residual.mean(axis=0))**2))),
                                 'fresh_residual_mean_variance_trace_over_S':float(np.mean(np.var(residual,axis=0,ddof=1))/freshS),
                                 'CPU_generation':gen,'CPU_fresh_generation':freshgen,'CPU_validation':elapsed,**stats}
                            result['runs'].append(row)
                            np.savez_compressed(out/f'{name}_{label}_{rep}_{algorithm}.npz',history=hist,theta=theta,
                                                fresh_residual=residual,initial_fresh_residual=initial)
                        (out/'checkpoint.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    result['relay_flush_ok']=run.flush_ok;result['groups']=[]
    for name in ['A','B']:
        for label in arms(name):
            for alg in ['ordinary','preconditioned']:
                rows=[r for r in result['runs'] if (r['model'],r['arm'],r['algorithm'])==(name,label,alg)]
                if not rows:continue
                n=len(rows);s=sum(r['improved'] for r in rows)
                result['groups'].append({'model':name,'arm':label,'algorithm':alg,'runs':n,'successes':s,
                    'success_probability_one_sided95_lower':float(beta.ppf(.05,s,n-s+1)) if s else 0.,
                    'median_loss_ratio':float(np.median([r['loss_ratio'] for r in rows])),
                    'mean_training_CPU':float(np.mean([r['CPU_training'] for r in rows]))})
    (out/'results.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({'runs':len(result['runs']),'flush':run.flush_ok,'robust_alpha':ar}))

if __name__=='__main__':main()
