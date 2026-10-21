"""Narrow current Cartan raw/conditional estimation study, with shared banks."""
import os
for _k in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):os.environ[_k]="1"
from pathlib import Path
import gc
import math
import json
import time
import numpy as np
from scipy.integrate import quad
from ensemble_adapter import models,HERE,CURRENT,sha
from run_study import freeze,DATA,jwrite,REGULATORS
from direct_wzw_progress import progress_run
from raw_forward_audit import ReadoutProgram,draw_fields,cartan_conditional
from conditional_curves import draw_bank,conditional_kernels
from spectral import SpectralLaw
from figure_studio.tt_biphase import compiled_tt
from shared_coefficients import compile_observable
from dag_engine import compile_dag,evaluate_dag
from radial_cache import CachedRadialEvaluator


def stats(values,target,continuum):
    values=np.asarray(values);x=np.c_[values.real,values.imag];n=len(x)
    cov=np.cov(x,rowvar=False,ddof=1);mean=values.mean()
    se=np.sqrt(np.diag(cov)/n)
    error=x-x.mean(axis=0);energy=np.sum(error*error,axis=1)
    order=np.sort(energy)
    return dict(samples=n,mean=[mean.real,mean.imag],covariance=cov,se_real=se[0],se_imag=se[1],
        RMS_sampling_SE=float(np.sqrt(np.trace(cov)/(2*n))),
        finite_mean_RMS_error=float(abs(mean-target)/np.sqrt(2)),
        continuum_RMS_error=float(abs(mean-continuum)/np.sqrt(2)),
        finite_bias_RMS=float(abs(target-continuum)/np.sqrt(2)),
        observable_metric="I_2/2 on real and imaginary parts of (z-w)^2 J3J3",
        sampling_MSE_estimate=float(np.trace(cov)/(2*n)),
        continuum_MSE_bias_variance_estimate=float(abs(target-continuum)**2/2+np.trace(cov)/(2*n)),
        variance_status="empirical; independent repeats and full-annulus conditional-variance diagnostics reported separately",
        maximum_absolute_sample=float(np.max(abs(values))),
        top_one_percent_centered_second_moment_fraction=float(order[-max(1,int(np.ceil(.01*n))):].sum()/max(order.sum(),1e-300)),
        quarter_means=[[v.mean().real,v.mean().imag] for v in np.array_split(values,4)])


def tail(law,L,networks):
    upper=.02
    def integral(power,a,b):
        return quad(lambda p:float(np.exp(law.log_regulator(p)))*p**power,a,b,
                    epsabs=1e-10,epsrel=1e-9,limit=200)[0]
    probability=integral(2*law.alpha-1,law.ir,upper)/law.L
    contributions={}
    for label,d in (("scalar_derivative",1.),("ghost",.5)):
        for q in (4,8):
            power=2*law.alpha-1+q*(d-law.alpha)
            low=integral(power,law.ir,upper);full=integral(power,law.ir,law.uv)
            contributions[f"{label}_positive_feature_moment_{q}"]=low/full
    return dict(interval=[law.ir,upper],probability_per_neuron=probability,
        expected_low_radius_neurons=probability*L*networks,positive_moment_fractions=contributions,
        scope="positive elementary-feature moment fractions, not complete current-output variance")


def main():
    p=freeze();out=DATA/"sampling";out.mkdir(exist_ok=True)
    model=models();position=np.array([1.3+.1j,.3+.05j]);scale=(position[0]-position[1])**2
    target_reference=1.5+0j
    conditional_keys=[("S",(0,0),(0,1)),("G",(0,0),(0,1)),("H",(0,0),(0,1))]
    raw_programs={}
    for n,m in model.items():
        selected={**m,"currents":[m["currents"][2]],"current_scales":[1.],
                  "current_labels":["J3"],"stress":{}}
        raw_programs[n]=ReadoutProgram([selected])
    compiled={n:compile_dag(compile_observable([m["currents"][2]]*2,m["lambdas"],
        sharing="shared",ghost_convention="draft",scalar_phases="shared")) for n,m in model.items()}
    jwrite(out/"stage_protocol.json",dict(protocol_sha256=p["protocol_sha256"],source_sha256=sha(__file__),
        conditional_estimator="integrate amplitudes only; all common frequency/phase covariance retained",
        conditional_kernel_covariance_scope="covariances of conditional contributions, not raw-bank covariance",
        sampling_settings=p["sampling"],wall_times_exclude_relay=True,
        supplementary_amplitude_budget=dict(W_L=4480,C_L=384,Gaussian_amplitudes=13440,
            regulator="symmetric",alpha=0.,not_a_matched_accuracy_comparison=True),
        deterministic_competitor="fresh CURRENT finite radial integration, same unchanged readout expectation"))
    summary=json.loads((out/'results.json').read_text()) if (out/'results.json').exists() else []
    timing=json.loads((out/'timings.json').read_text()) if (out/'timings.json').exists() else []
    started=time.perf_counter()
    # Main settings and TT-selected points are identical between W/C.
    alphas=p["alpha_centres"]
    jobs=[(r,L,a) for r in REGULATORS for L in (256,4096) for a in alphas]
    jobs += [("symmetric",4480,0.),("symmetric",384,0.)]
    with progress_run("Current W/C: Cartan fluctuations",
        "Literal networks, unchanged-mean conditional integration and deterministic radial reference",close_timeout=5) as progress:
        connected=progress.wait_connected(timeout=10)
        from benchmark_study import active_scientific_workers
        with progress.task('Wait for quiet study/heatmap CPU workers',total=None,unit='phase'):
            deadline=time.monotonic()+1800
            while active_scientific_workers():
                if time.monotonic()>deadline:raise TimeoutError('Other numerical workers still active; sampling timing deferred')
                time.sleep(2)
        jwrite(out/'quiet_start.json',dict(other_study_or_heatmap_workers=[],policy='wait before timed sampling; unrelated services preserved'))
        with progress.task("Independent current sampling cells",total=len(jobs),unit="cells") as task:
            for ji,(r,L,a) in enumerate(jobs):
                path=out/f"{r}_L{L}_a{a:g}.npz"
                expected_names=[n for n in model if L in (256,4096) or L=={'W':4480,'C':384}[n]]
                complete=[row for row in summary if row['regulator']==r and row['L']==L and row['alpha']==a]
                if path.exists() and len(complete)==2*len(expected_names):task.advance();continue
                law=SpectralLaw(a,p["epsilons"][r],.01,1000.,r,40)
                means={};uncertainty={}
                for order in (40,56):
                    for n,g in compiled.items():
                        begin=time.perf_counter()
                        ev=CachedRadialEvaluator([a],position,ir=.01,uv=1000.,epsilon=law.epsilon,
                            regulator=r,order=order,max_cache_bytes=16*1024**2)
                        c,diag=evaluate_dag(g,ev)
                        v=np.polynomial.polynomial.polyval(1/L,c[:,0])*scale
                        means[order,n]=complex(v)
                        timing.append(dict(cell=ji,name=n,estimator="deterministic population radial",
                            order=order,seconds=time.perf_counter()-begin,
                            cache_policy="fresh radial evaluator for each presentation; compiled graph retained; in-process quadrature rule cache warm"))
                arrays={};cell_records=[]
                samples=p["sampling"]["samples_per_repeat"];batch=p["sampling"]["batch"]
                for n,m in model.items():
                    if L not in (256,4096) and L!={"W":4480,"C":384}[n]:continue
                    raw=[];cond=[];parts=[];ghost_streams=[];low_count=0
                    time_raw=time_cond=0.
                    for repeat,seed in enumerate(p["sampling"]["seeds"]):
                        vr=[];vc=[];vp=[];vg=[]
                        for bi,start in enumerate(range(0,samples,batch)):
                            count=min(batch,samples-start)
                            draw_seed=int(seed+ji*100003+bi*197)
                            # The same seed and draw layout pair raw and conditional
                            # observations on exactly the same frequency/phase bank.
                            begin=time.perf_counter()
                            jets,_,_=draw_fields(m,raw_programs[n].needed,law,L,count,position,
                                np.random.default_rng(draw_seed),conditional=False)
                            current=raw_programs[n].evaluate(jets)[:,:,0]
                            rv=current[:,0]*current[:,1]*scale
                            vr.extend(rv);time_raw+=time.perf_counter()-begin
                            streams=[]
                            for mon,c in m["currents"][2].items():
                                if len(mon)==2 and mon[0][0]=="p" and mon[1][0]=="q":
                                    coefficient=complex(float(c[0]),float(c[1]))
                                    f=coefficient*jets[mon[0]]*jets[mon[1]]
                                    streams.append(f[:,0]*f[:,1]*scale)
                            vg.extend(np.stack(streams,axis=1))
                            del jets,current
                            begin=time.perf_counter()
                            spectral=draw_bank(law,L,count,np.random.default_rng(draw_seed))
                            low_count+=int(np.sum(spectral[0]<.02))
                            kernels=conditional_kernels(spectral,law,position,conditional_keys)
                            s=kernels[conditional_keys[0]];g=kernels[conditional_keys[1]];h=kernels[conditional_keys[2]]
                            ghost=-g*g-h*h
                            cv=cartan_conditional(m,s,ghost)*scale
                            # Derive scalar/ghost contributions with actual coefficients.
                            sg=cartan_conditional(m,s,np.zeros_like(ghost))*scale
                            gg=cartan_conditional(m,np.zeros_like(s),ghost)*scale
                            vc.extend(cv);vp.extend(np.c_[sg,gg])
                            time_cond+=time.perf_counter()-begin
                        raw.extend(vr);cond.extend(vc);parts.extend(vp);ghost_streams.extend(vg)
                        arrays[f"{n}_raw_repeat{repeat}"]=np.asarray(vr)
                        arrays[f"{n}_conditional_repeat{repeat}"]=np.asarray(vc)
                        cell_records.append(dict(name=n,repeat=repeat,raw=stats(vr,means[56,n],target_reference),
                            conditional=stats(vc,means[56,n],target_reference)))
                    raw=np.asarray(raw);cond=np.asarray(cond);parts=np.asarray(parts);ghost_streams=np.asarray(ghost_streams)
                    arrays[n+"_conditional_scalar_ghost_parts"]=parts
                    arrays[n+"_raw_ghost_stream_products"]=ghost_streams
                    exact=means[56,n]
                    for estimator,values,seconds in (("literal network products",raw,time_raw),
                                                     ("amplitude-conditional shared-bank",cond,time_cond)):
                        row=stats(values,exact,target_reference)
                        se=row["RMS_sampling_SE"]
                        row.update(name=n,regulator=r,L=L,alpha=a,estimator=estimator,seconds=seconds,
                            finite_target=[float(exact.real),float(exact.imag)],
                            deterministic_order40_56_change=float(abs(exact-means[40,n])/np.sqrt(2)),
                            finite_law_uncertainty_gate_pass=bool(se<=p["sampling"]["se_gate"]),
                            total_error_gate_pass=bool(row["continuum_RMS_error"]+p["sampling"]["total_error_margin"]*se
                                                     <=p["sampling"]["total_error_gate"]),
                            estimated_samples_for_SE_gate=float(len(values)*(se/p["sampling"]["se_gate"])**2),
                            sample_requirement_scope="empirical independent-variance projection, not a tail-certified bound or executed budget",
                            tail=tail(law,L,len(values)),observed_low_radius_neurons=low_count,
                            Gaussian_output_amplitudes_per_network=(3 if n=="W" else 35)*L,
                            shared_frequency_phase_parameters=3*L)
                        summary.append(row)
                    part_real=np.c_[parts.real,parts.imag]
                    summary[-1]["conditional_scalar_ghost_covariance"]=np.cov(part_real,rowvar=False).tolist()
                    summary[-1]["conditional_parent_ghost_stream_covariance_rank"]=1
                    summary[-1]["conditional_ghost_stream_explanation"]="one shared spectral kernel repeated with fixed current coefficients; not independent streams"
                    summary[-2]["raw_ghost_product_real_covariance"]=np.cov(ghost_streams.real,rowvar=False).reshape((ghost_streams.shape[1],)*2).tolist()
                    arrays[n+"_deterministic_target"]=np.asarray(exact)
                np.savez_compressed(path,**arrays)
                jwrite(out/f"{path.stem}_repeats.json",cell_records)
                jwrite(out/"results.json",summary);jwrite(out/"timings.json",timing)
                print(dict(regulator=r,L=L,alpha=a,conditional_SEs=[z["RMS_sampling_SE"] for z in summary[-4:] if z["estimator"].startswith("amplitude")]),flush=True)
                gc.collect();task.advance()
    jwrite(out/"lifecycle.json",dict(seconds=time.perf_counter()-started,relay_connected=connected,relay_flush_ok=progress.flush_ok))


if __name__=="__main__":main()
