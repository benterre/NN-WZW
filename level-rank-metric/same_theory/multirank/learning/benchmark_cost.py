"""Post-repair cost measurement; no hyperparameter or outcome selection."""
import argparse,json,sys,time
from pathlib import Path
import numpy as np
from finite_fields import Law,models_with_stress,generate,forward
from run_learning import TRAIN,TEACHER,fit
sys.path.insert(0,str(Path(__file__).resolve().parents[4]))
from direct_wzw_progress import progress_run


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--output',required=True);ap.add_argument('--smoke',action='store_true');a=ap.parse_args()
    out=Path(a.output);out.mkdir(parents=True,exist_ok=False);rows=[];start=time.process_time();models=models_with_stress();compile_cpu=time.process_time()-start
    reps=1 if a.smoke else 3;S=16 if a.smoke else 128;arms=['zero','bank_bias','conditional_MSE','derivative_robust','species_positive']
    with progress_run('WZW response cost measurement','Repeated feature generation and physical polynomial training after memory repair') as run:
        connected=run.wait_connected(10)
        with run.task('Measured optimization steps',total=2*len(arms)*reps*(4 if a.smoke else 46),unit='steps') as task:
            for model in ['A','B']:
                alphas=[(0,0),((1.046 if model=='A' else 1.04),)*2,(.48,.48),(.3443316610793023,)*2,(1.,.5)]
                for arm,alpha in zip(arms,alphas):
                    for rep in range(reps):
                        c0=time.process_time();w0=time.perf_counter();jets=generate(models[model],Law(),alpha,16,S,TRAIN,np.random.default_rng(90201+rep));gcpu=time.process_time()-c0;gwall=time.perf_counter()-w0
                        # Repeat fast forwards until clock resolution is adequate, with bounded work.
                        c0=time.process_time();w0=time.perf_counter();count=0
                        while count<256 and (count==0 or time.process_time()-c0<.12):forward(models[model],jets,TEACHER);count+=1
                        evalcpu=(time.process_time()-c0)/count;evalwall=(time.perf_counter()-w0)/count
                        for alg in ['ordinary','preconditioned']:
                            steps=2 if a.smoke else (40 if alg=='ordinary' else 6);w0=time.perf_counter();c0=time.process_time();theta,h,stats=fit(models[model],jets,steps,alg,task)
                            rows.append({'model':model,'arm':arm,'rep':rep,'algorithm':alg,'S':S,'width':16,'CPU_generation':gcpu,'wall_generation':gwall,
                              'CPU_forward_per_call':evalcpu,'wall_forward_per_call':evalwall,'forward_repeats':count,'CPU_training_loop':stats['CPU_training'],'CPU_training_all_phases':time.process_time()-c0,'wall_training_all_phases':time.perf_counter()-w0,
                              'trained_theta':theta.tolist(),'random_parameters_per_network':(8 if model=='A' else 80)*16})
    result={'rows':rows,'CPU_readout_load':compile_cpu,'relay_connected':connected,'relay_flush_ok':run.flush_ok,
      'scope':'Within-representation response task cost, no common physical target or cross-A/B stochastic speedup. CPU time excludes waiting on other processes; wall time is machine/load-specific. Feature generation and all readout/Jacobian evaluations included, construction timed once.'}
    (out/'results.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({'rows':len(rows),'flush':run.flush_ok}))


if __name__=='__main__':main()
