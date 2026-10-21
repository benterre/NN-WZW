"""Fresh sequential workers for the separate current Cartan estimation task."""
import os
for _k in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):os.environ[_k]="1"
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time
import numpy as np
from benchmark_study import single_model,active_scientific_workers
from ensemble_adapter import sha
from run_study import freeze,DATA,jwrite
from sampling_study import stats
from raw_forward_audit import ReadoutProgram,draw_fields,cartan_conditional
from conditional_curves import draw_bank,conditional_kernels
from spectral import SpectralLaw
from shared_coefficients import compile_observable
from dag_engine import compile_dag,evaluate_dag
from radial_cache import CachedRadialEvaluator
from direct_wzw_progress import progress_run
from radial_cartan import kernels as radial_kernels,estimate as radial_estimate,study as radial_study
from conditional_noise import coefficients as cartan_coefficients,anchored_means
from benchmark_canonical import run as canonical_benchmark

POSITION=np.array([1.3+.1j,.3+.05j]);SCALE=(POSITION[0]-POSITION[1])**2
KEYS=[(k,(0,0),(0,1)) for k in ('S','G','H')]


def worker(n,L,rep,p):
    started=time.perf_counter();phases={};model=single_model(n,phases)
    selected={**model,'currents':[model['currents'][2]],'current_scales':[1.],
        'current_labels':['J3'],'stress':{}}
    mark=time.perf_counter();program=ReadoutProgram([selected]);phases['Cartan_readout_setup']=time.perf_counter()-mark
    mark=time.perf_counter();law=SpectralLaw(.5,p['epsilons']['symmetric'],.01,1000.,'symmetric',40)
    _=law.L;law.draw_radii(np.random.default_rng(19),(1,1))
    phases['spectral_CDF_and_normalizer_setup']=time.perf_counter()-mark
    # Same mean, obtained without importing a continuum current correlator.
    mark=time.perf_counter();graph=compile_dag(compile_observable([model['currents'][2]]*2,model['lambdas'],
        sharing='shared',ghost_convention='draft',scalar_phases='shared'))
    ev=CachedRadialEvaluator([.5],POSITION,ir=.01,uv=1000.,epsilon=law.epsilon,
        regulator='symmetric',order=56,max_cache_bytes=16*1024**2)
    coefficients,_=evaluate_dag(graph,ev);target=complex(np.polynomial.polynomial.polyval(1/L,coefficients[:,0])*SCALE)
    phases['deterministic_population_alternative']=time.perf_counter()-mark
    mark=time.perf_counter();control=anchored_means(law);a,b=cartan_coefficients(model)
    phases['radial_scalar_control_setup']=time.perf_counter()-mark
    outputs={};time_est={}
    for estimator in ('literal','conditional','radius-conditional','residual radial'):
        values=[];mark=time.perf_counter()
        for batch in range(64):
            seed=2026102311+10000*rep+197*batch
            if estimator=='literal':
                jets,_,_=draw_fields(model,program.needed,law,L,16,POSITION,np.random.default_rng(seed),conditional=False)
                currents=program.evaluate(jets)[:,:,0];values.extend(currents[:,0]*currents[:,1]*SCALE)
            elif estimator=='conditional':
                kernels=conditional_kernels(draw_bank(law,L,16,np.random.default_rng(seed)),law,POSITION,KEYS)
                values.extend(cartan_conditional(model,kernels[KEYS[0]],-kernels[KEYS[1]]**2-kernels[KEYS[2]]**2)*SCALE)
            else:
                kernels=radial_kernels(law.draw_radii(np.random.default_rng(seed),(16,L)),law)
                values.extend(radial_estimate(kernels,a,b,L,control[0] if estimator=='residual radial' else None))
        time_est[estimator]=time.perf_counter()-mark;outputs[estimator]=np.array(values)
    record=dict(name=n,L=L,alpha=.5,regulator='symmetric',replicate=rep,samples=1024,batch=16,
        phases=phases,estimator_seconds=time_est,
        estimates={k:stats(v,target,1.5) for k,v in outputs.items()},
        within_worker_seconds=time.perf_counter()-started,
        Gaussian_output_amplitudes=(3 if n=='W' else 35)*L,shared_frequency_phase_coordinates=3*L,
        calibration_parameters=2 if n=='W' else 20,
        cache_policy='fresh process; CDF/normalizer setup separated; readout compiled once; no within-estimator warmup; two estimators share only common setup',
        target=[target.real,target.imag],continuum_target_use='benchmark label only, not estimator input',source_sha256=sha(__file__))
    return record,outputs


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--worker',choices=['W','C']);parser.add_argument('--L',type=int);parser.add_argument('--rep',type=int,default=0)
    args=parser.parse_args();p=freeze();out=DATA/'sampling_benchmark';out.mkdir(exist_ok=True)
    if args.worker:
        record,arrays=worker(args.worker,args.L,args.rep,p)
        jwrite(out/f'{args.worker}_L{args.L}_rep{args.rep}.json',record)
        np.savez_compressed(out/f'{args.worker}_L{args.L}_rep{args.rep}.npz',**arrays);return
    if active_scientific_workers():raise RuntimeError('Other study/heatmap workers active; sampled timing deferred')
    jobs=[(n,L) for n in ('W','C') for L in (256,4096)]+[('W',4480),('C',384)]
    jwrite(out/'stage_protocol.json',dict(protocol_sha256=p['protocol_sha256'],source_sha256=sha(__file__),
        jobs=jobs,alpha=.5,profile='symmetric',fresh_worker_repeats=3,seeds='2026102311+10000*replicate+197*batch',
        sampling_uncertainty_gate=p['sampling']['se_gate'],total_error_gate=p['sampling']['total_error_gate'],
        estimators=['literal complete networks','amplitude-conditional shared bank','radius-conditional shared bank','residual radial scalar control'],CPU_threads=1,
        sample_requirements='projections only when executed gate fails; no claimed executed matched precision'))
    rows=[]
    with progress_run('Current W/C: fresh sampled-estimation timings',
        'Sequential single-thread workers; identical mean, independent repeats and separately declared gates',close_timeout=5) as reporter:
        connected=reporter.wait_connected(timeout=10)
        canonical_benchmark(p,reporter)
        radial_study(p,reporter)
        with reporter.task('Fresh Cartan sampling workers',total=18,unit='workers') as task:
            for rep in range(3):
                for n,L in jobs:
                    mark=time.perf_counter()
                    result=subprocess.run([sys.executable,str(Path(__file__).resolve()),'--worker',n,'--L',str(L),'--rep',str(rep)],capture_output=True,text=True)
                    if result.returncode:raise RuntimeError(result.stderr[-5000:])
                    row=json.loads((out/f'{n}_L{L}_rep{rep}.json').read_text());row['including_startup_seconds']=time.perf_counter()-mark
                    rows.append(row);jwrite(out/'results.json',rows);task.advance()
    jwrite(out/'lifecycle.json',dict(relay_connected=connected,relay_flush_ok=reporter.flush_ok))


if __name__=='__main__':main()
