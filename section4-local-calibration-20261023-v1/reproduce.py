"""Bounded current-law Section 4 reproduction; no searches or new backend.

Reuses the completed campaign's compilers, integrator, population interface and
optimizer unchanged. Only their input/output roots are directed to this scoped
disposable directory. Never calls the old all-campaign entry points or freeze().
"""
from __future__ import annotations
import os
for _key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[_key]='1'
import argparse
from concurrent.futures import ProcessPoolExecutor,as_completed
from functools import lru_cache
import gc
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time
import numpy as np
from scipy.linalg import subspace_angles
HERE=Path(__file__).resolve().parent; ROOT=HERE.parent
OLD=ROOT/'current-direct-coset-20261022-v1'; RAW=HERE/'raw'
sys.path[:0]=[str(OLD),str(ROOT)]
import ensemble_adapter as adapter
from ensemble_adapter import models,compile_gains,save_program,load_program,geometry,realify,engineering_factor,sha,CachedRadialEvaluator
from pair_gain_adapter import pair_program
import population
population.DATA=RAW
from population import PopulationBank
from run_study import PATTERNS,POSITIONS,FRESH,pattern_key,jwrite
from continuum_checks import continuum_moment
from calibration_study import bounded_fit,ordinary
from direct_wzw_progress import progress_run
P=json.loads((OLD/'protocol.json').read_text())
R='symmetric'; EPS=P['epsilons'][R]

def freeze():
    numerical={p:sha(ROOT/p) for p in P['current_numerical_source_hashes']}
    assert numerical==P['current_numerical_source_hashes']
    selected=['ensemble_adapter.py','pair_gain_adapter.py','population.py','calibration_study.py',
        'conditional_noise.py','radial_cartan.py','run_study.py','symmetry_study.py',
        'benchmark_study.py','benchmark_canonical.py','benchmark_sampling.py']
    manifest={x['path']:x for x in json.loads((OLD/'SOURCE_MANIFEST.json').read_text())['files']}
    checks=[]
    for name in selected:
        rel=(OLD/ name).relative_to(ROOT).as_posix();content=(ROOT/rel).read_bytes()
        old=subprocess.check_output(['git','show','9c70ca0:'+rel],cwd=ROOT)
        checks.append(dict(path=rel,sha256=sha(ROOT/rel),manifest_match=sha(ROOT/rel)==manifest[rel]['sha256'],commit_match=content==old))
    assert all(x['manifest_match'] and x['commit_match'] for x in checks)
    protocol=dict(source_campaign_commit='9c70ca0',source_campaign_protocol_sha256=sha(OLD/'protocol.json'),
        numerical_sources=numerical,adapter_sources=checks,
        settings=dict(geometry=[R,256,0.],calibration=[[R,L,0.] for L in (256,4096)],
            estimation=[R,4096,.5,4096],timing='reused original R3 L256 alpha0 records, not rerun'),
        epsilon_B=EPS,endpoints=[.01,1000.],patterns=PATTERNS,
        positions=POSITIONS,validation_positions=FRESH,
        factors=[[engineering_factor(p,z) for z in POSITIONS] for p in PATTERNS],
        realification='pattern-major then position, all real then all imaginary',Omega='I_104/104',M='I',
        iterations=P['iterations'],theta_bound=P['theta_bound'],physical_step_cap=P['physical_step_cap'],
        penalty=P['penalty'],train_real=P['train_real'],held_real=P['held_real'],
        validation_status='same frozen four validation configurations; excluded from fit, repeated evaluation is not new independent evidence',
        ranks='unchanged max(1e-9,1e-9*smax,10*||D40-D24||_2/sqrt(104))',
        inventory=dict(retained_result_files=[str(p.relative_to(OLD)) for p in (OLD/'results').rglob('*') if p.is_file()],
            missing=['dense Jacobians','optimizer trajectories','compiled gain/moment programs','integrated covariance summaries','original study figure exports']),
        law=P['law'],normalizers=P['normalizers'],stress='unchanged same-parent affine P-D',
        preservation='Gaussian/grid work and its figure retained; no new grid, epsilon search or dense excluded quartics')
    path=HERE/'PROTOCOL.json'
    if path.exists():assert json.loads(path.read_text())==json.loads(json.dumps(protocol,default=lambda z:[z.real,z.imag] if isinstance(z,complex) else z))
    else:jwrite(path,protocol)
    (RAW/'compiled').mkdir(parents=True,exist_ok=True)
    return protocol

def compile_one(job):
    name,pattern=job;path=RAW/'compiled'/f'{name}_{pattern_key(pattern)}.pkl'
    if path.exists():return dict(name=name,pattern=pattern,cache=True)
    start=time.perf_counter();program=compile_gains(models()[name],pattern)
    collected=pair_program(program);save_program(collected,path)
    return dict(name=name,pattern=pattern,seconds=time.perf_counter()-start,**collected.metadata)

@lru_cache(None)
def program(name,pattern):return load_program(RAW/'compiled'/f'{name}_{pattern_key(pattern)}.pkl')

def integrate_one(job):
    bank,pi,zi=job;pattern=tuple(PATTERNS[pi]);z=(FRESH if bank=='fresh' else POSITIONS)[zi][:len(pattern)]
    dest=RAW/'integrals'/bank/f'{R}_{pi:02d}_g{zi}.npz'
    dest.parent.mkdir(parents=True,exist_ok=True)
    if dest.exists():return dict(bank=bank,pi=pi,zi=zi,cache=True)
    arrays={'alpha':np.array([0.]),'positions':np.array(z)};start=time.perf_counter()
    for order in (24,40):
        ev=CachedRadialEvaluator([0.],z,ir=.01,uv=1000.,epsilon=EPS,regulator=R,order=order,max_cache_bytes=64*1024**2)
        for name in ('W','C'):
            c,ind,detail=program(name,pattern).integrate(ev)
            arrays[f'{name}_q{order}']=c;arrays[f'{name}_indicator_q{order}']=ind
        del ev;gc.collect()
    for name in ('W','C'):
        c=program(name,pattern).holomorphic_components(z)
        ref=continuum_moment(models()[name],pattern,z)
        assert abs(c.sum()-ref)<1e-8*max(1,abs(ref))
        arrays[name+'_continuum']=c;arrays[name+'_reference']=np.asarray(ref)
    np.savez_compressed(dest,**arrays)
    return dict(bank=bank,pi=pi,zi=zi,seconds=time.perf_counter()-start)

def integrals(run,workers):
    jobs=[(n,tuple(p)) for n in ('W','C') for p in PATTERNS]
    with run.task('Compile unchanged gain-dependent readouts',total=len(jobs),unit='patterns') as task:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for f in as_completed([pool.submit(compile_one,j) for j in jobs]):
                row=f.result();jwrite(RAW/'compile_record'/f'{row["name"]}_{pattern_key(row["pattern"])}.json',row);task.advance()
    jobs=[(b,pi,zi) for b in ('historical','fresh') for pi in range(13) for zi in range(4)]
    with run.task('Frozen training and validation population integrals',total=len(jobs),unit='configurations') as task:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            records=[]
            for f in as_completed([pool.submit(integrate_one,j) for j in jobs]):
                records.append(f.result());jwrite(RAW/'integration_records.json',records);task.advance()

def bank(n,L=256,where='historical',order=40):return PopulationBank(n,R,0.,L,bank=where,order=order)
def norm(x):return float(np.linalg.norm(x)/np.sqrt(len(x)))
def subset_error(b,y,indices):return float(np.linalg.norm((y-b.reference)[indices])/np.sqrt(len(indices)))

def response(run):
    rows=[];data={};finite_bases={};continuum_bases={}
    with run.task('Response SVD, derivative and coordinate controls',total=4,unit='banks') as task:
        for label,order in (('continuum','continuum'),('finite',40)):
            bases={};decomp={};banks={};local={}
            for n in ('W','C'):
                b=bank(n,order=order);banks[n]=b;y,d=b.evaluate(jacobian=True)
                low=b if label=='continuum' else bank(n,order=24)
                _,dl=low.evaluate(jacobian=True)
                err=float(np.linalg.norm((d-dl)/np.sqrt(104),2))
                row,u,pr,perp,vt,s=geometry(d,b.reference-y,err)
                row.update(name=n,fields=b.fields,canonical_RMS=norm(y-b.reference))
                if label=='continuum' and row['canonical_RMS']<1e-10:
                    row.update(target_status='zero continuum residual to roundoff; normalized target alignment undefined',target_mass=[],inaccessible_fraction=None,accessible_projection_parameter_cost=0.,cost_attains_full_target=True)
                fd=[];columns=[0,len(b.fields)-1] if n=='C' else list(range(len(b.fields)))
                for h in P['finite_difference_theta_steps']:
                    diff=np.column_stack([(b.evaluate(np.eye(b.n_parameters)[j]*h)-b.evaluate(-np.eye(b.n_parameters)[j]*h))/(2*h) for j in columns])
                    fd.append(dict(h=h,columns=columns,relative_error=float(np.linalg.norm(diff-d[:,columns])/np.linalg.norm(d[:,columns]))))
                row['finite_difference']=fd
                S=np.diag(np.geomspace(.2,5,b.n_parameters));a=d/np.sqrt(104);H=a@a.T;az=a@S
                row['coordinate_control']=dict(S_diagonal=np.diag(S),transported_kernel_relative_error=float(np.linalg.norm(az@np.linalg.solve(S.T@S,az.T)-H)/np.linalg.norm(H)),identity_reset_relative_change=float(np.linalg.norm(az@az.T-H)/np.linalg.norm(H)))
                nearby=[]
                for j,dir in enumerate(P['frozen_unit_directions'][n]):
                    for amp in P['nearby_theta_amplitudes']:
                        theta=amp*np.array(dir);yy,dd=b.evaluate(theta,jacobian=True)
                        ee=float(np.linalg.norm((dd-low.evaluate(theta,jacobian=True)[1])/np.sqrt(104),2))
                        rr,*_=geometry(dd,b.reference-yy,ee);nearby.append(dict(direction=j,amplitude=amp,rank=rr['rank'],threshold=rr['rank_threshold']))
                row['nearby']=nearby
                data[label+'_'+n+'_D']=d;data[label+'_'+n+'_D24']=dl;data[label+'_'+n+'_y']=y
                data[label+'_'+n+'_reference']=b.reference;data[label+'_'+n+'_U']=u
                bases[n]=u;decomp[n]=(u,vt,s);local[n]=row;task.advance()
            uW,uC=bases['W'],bases['C'];angles=np.degrees(subspace_angles(uW,uC))
            pair=dict(case=label,models=local,principal_angles_degrees=angles,
                W_outside_C_Frobenius=float(np.linalg.norm(uW-uC@(uC.T@uW))),C_outside_W_Frobenius=float(np.linalg.norm(uC-uW@(uW.T@uC))))
            if label=='finite':
                away=uC-uW@(uW.T@uC);_,_,right=np.linalg.svd(away,full_matrices=False)
                coeff=right[0];direction=uC@coeff;u,vt,s=decomp['C'];preimage=vt.T@(coeff/s)
                direction_tests=[];b=banks['C'];y0=b.evaluate()
                for step in (.01,.001,.0001,1e-5,1e-6,1e-7):
                    theta=step*preimage/np.linalg.norm(preimage);prediction=(step/np.linalg.norm(preimage))*direction
                    actual=(b.evaluate(theta)-y0)/np.sqrt(104)
                    centered=(b.evaluate(theta)-b.evaluate(-theta))/(2*np.sqrt(104))
                    direction_tests.append(dict(theta_norm=step,forward_relative_error=float(np.linalg.norm(actual-prediction)/np.linalg.norm(prediction)),centered_relative_error=float(np.linalg.norm(centered-prediction)/np.linalg.norm(prediction)),actual_fraction_outside_W=float(np.linalg.norm(actual-uW@(uW.T@actual))**2/(actual@actual))))
                pair['extra_C']=dict(inaccessible_fraction_in_W=float(np.linalg.norm(direction-uW@(uW.T@direction))**2),preimage_norm=float(np.linalg.norm(preimage)),shrinking_tests=direction_tests)
                data['extra_C_unit_observable']=direction;data['extra_C_parameter_preimage']=preimage
                # Same frozen centered target and coordinate experiment as the source campaign.
                coordinate=[]
                for n,b in banks.items():
                    y,d=b.evaluate(jacobian=True);target=y-.001*d@np.array(P['frozen_unit_directions'][n][0]);zero=np.zeros(b.n_parameters)
                    S=np.diag(np.geomspace(.2,5,b.n_parameters))
                    tr0,t0,v0=ordinary(b,target,zero,40,penalty=P['penalty'])
                    tr1,t1,v1=ordinary(b,target,zero,40,S,True,penalty=P['penalty'])
                    tr2,t2,v2=ordinary(b,target,zero,40,S,False,penalty=P['penalty'])
                    for tag,tr,theta,values in [('baseline',tr0,t0,v0),('transport',tr1,t1,v1),('reset',tr2,t2,v2)]:
                        data[f'coordinate_{n}_{tag}_trace']=tr;data[f'coordinate_{n}_{tag}_theta']=theta;data[f'coordinate_{n}_{tag}_values']=values
                    coordinate.append(dict(name=n,transported_max_parameter_difference=float(np.max(abs(t0-t1))),transported_max_output_difference=float(np.max(abs(v0-v1))),identity_reset_final_parameter_difference=float(np.linalg.norm(t0[-1]-t2[-1])),identity_reset_final_output_RMS_difference=norm(v0[-1]-v2[-1]),
                        centered_control_kernel_max_relative_drift=float(tr0[:,4].max()),centered_control_final_linear_prediction_RMS_error=float(tr0[-1,3]),
                        frozen_prediction_scope='diagnostic H0 dynamics; actual trace uses penalty, physical caps and backtracking'))
                pair['physical_coordinate_control']=coordinate
            rows.append(pair)
    np.savez_compressed(RAW/'response_arrays.npz',**data);jwrite(HERE/'response_summary.json',rows)
    return rows

def calibrate(run):
    rows=[]
    with run.task('Four frozen canonical-start calibrations',total=4,unit='fits') as task:
        for L in (256,4096):
            for n in ('W','C'):
                b=bank(n,L);fresh=bank(n,L,'fresh');zero=np.zeros(b.n_parameters)
                theta,tr,ys,detail=bounded_fit(b,b.reference,zero,P['train_real'],P)
                v=b.evaluate(theta);initial=b.evaluate();vf=fresh.evaluate(theta);f0=fresh.evaluate()
                row=dict(name=n,L=L,alpha=0.,**detail,theta=theta,
                    initial_fit_RMS=subset_error(b,initial,P['train_real']),fit_RMS=subset_error(b,v,P['train_real']),
                    initial_held_RMS=subset_error(b,initial,P['held_real']),held_RMS=subset_error(b,v,P['held_real']),
                    initial_full_RMS=norm(initial-b.reference),full_RMS=norm(v-b.reference),
                    initial_validation_RMS=norm(f0-fresh.reference),validation_RMS=norm(vf-fresh.reference),
                    initial_families=b.sector_errors(initial),final_families=b.sector_errors(v),
                    initial_validation_families=fresh.sector_errors(f0),validation_families=fresh.sector_errors(vf),
                    validation_order_change_RMS=norm(vf-bank(n,L,'fresh',24).evaluate(theta)),
                    active_bound_coordinates=int(np.sum(abs(theta)>.3-1e-10)),
                    validation_status='repeated evaluation of the original frozen excluded-from-loss positions')
                row['fit_ratio']=row['fit_RMS']/row['initial_fit_RMS'];row['validation_ratio']=row['validation_RMS']/row['initial_validation_RMS']
                np.savez_compressed(RAW/f'{n}_L{L}_fit.npz',theta=theta,trajectory=tr,outputs=ys,validation_before=f0,validation_after=vf,reference=fresh.reference)
                rows.append(row);jwrite(HERE/'calibration_summary.json',rows);task.advance()
    return rows

def symmetry(run):
    import symmetry_study as sym
    sym.DATA=RAW
    folder=RAW/'symmetry';folder.mkdir(exist_ok=True)
    progs={}
    for n,m in models().items():
        progs[n,'JJ']=program(n,('J1','J1'));progs[n,'TJJ']=program(n,('T','J1','J1'))
        altered={**m,'currents':list(m['currents'])};altered['currents'][1]=sym.derivative(m['currents'][0])
        for kind,pat in (('dJJ',('J2','J1')),('JdJ',('J1','J2'))):progs[n,kind]=pair_program(compile_gains(altered,pat))
    with run.task('Original TJJ Ward and translation probes',total=12,unit='configurations') as task:
        for label,kind,pos in sym.descriptions():
            path=folder/f'{R}_eps1_{label}.npz';values={}
            for order in (24,40):
                ev=CachedRadialEvaluator([0.],pos,ir=.01,uv=1000.,epsilon=EPS,regulator=R,order=order,max_cache_bytes=32*1024**2)
                for n in ('W','C'):
                    c,_,_=progs[n,kind].integrate(ev);values[f'{n}_q{order}']=c[:,:,0];values[n+'_exponents']=progs[n,kind].exponents
            np.savez_compressed(path,**values);task.advance()
    rows=[]
    for fit in json.loads((HERE/'calibration_summary.json').read_text()):
        n,L=fit['name'],fit['L'];theta=np.array(fit['theta'])
        rows.append(dict(name=n,L=L,canonical=sym.metrics(n,R,np.zeros(len(theta)),L),calibrated=sym.metrics(n,R,theta,L)))
    jwrite(HERE/'symmetry_summary.json',rows)

def sampling(run,smoke=False):
    from conditional_noise import anchored_means,calculate,coefficients,POSITION,KEYS
    from conditional_curves import conditional_kernels
    from scipy.stats import qmc
    from spectral import SpectralLaw,_radial_rule
    import radial_cartan as rad
    from shared_coefficients import compile_observable
    from dag_engine import compile_dag,evaluate_dag
    law=SpectralLaw(.5,EPS,.01,1000.,R,40);anchor=anchored_means(law);m=models();rows=[]
    powers=(10,12) if smoke else (16,18)
    with run.task('Amplitude-conditional integrated covariance',total=8,unit='replicates') as task:
        for power in powers:
            for rep in range(4):
                seed=2026102281+rep+100*P['alpha_centres'].index(.5)+1000*P['regulators'].index(R)
                x=qmc.Sobol(3,scramble=True,seed=seed).random_base2(power)
                radius=law.ir*np.exp(np.log(law.uv/law.ir)*x[:,0])
                weights=np.exp(law.log_regulator(radius)+np.log(radius)-law.log_L)*np.log(law.uv/law.ir)
                k=conditional_kernels((radius[:,None],(2*np.pi*x[:,1])[:,None],(2*np.pi*x[:,2])[:,None]),law,POSITION,KEYS)
                kk=np.array([k[key] for key in KEYS])
                for n,model in m.items():
                    a,b=coefficients(model);v,_=calculate(kk,weights,a,b,4096,anchor)
                    rows.append(dict(name=n,estimator='amplitude conditional',power=power,replicate=rep,seed=seed,**v))
                task.advance()
    with run.task('Radius and residual integrated covariance',total=3,unit='orders') as task:
        for order in (24,40,56):
            radius,w,k=rad.moments(law,order)
            for n,model in m.items():
                a,b=coefficients(model)
                for est in ('radius conditional','residual radial'):
                    kk=k[:3].copy()
                    if est=='residual radial':kk[0]=anchor[0]
                    v,_=calculate(kk,w*len(w),a,b,4096,anchor,diagonal=k[3])
                    rows.append(dict(name=n,estimator=est,order=order,**v))
            task.advance()
    preflight=[]
    for n,model in m.items():
        graph=compile_dag(compile_observable([model['currents'][2]]*2,model['lambdas'],sharing='shared',ghost_convention='draft',scalar_phases='shared'))
        ev=CachedRadialEvaluator([.5],POSITION,ir=.01,uv=1000.,epsilon=EPS,regulator=R,order=56,max_cache_bytes=16*1024**2)
        c=evaluate_dag(graph,ev)[0][:,0]*(POSITION[0]-POSITION[1])**2
        finite=complex(np.polynomial.polynomial.polyval(1/4096,c));a,b=coefficients(model)
        target=a*anchor[0]+b*((1-1/4096)*(anchor[1]**2+anchor[2]**2)+anchor[3]/4096)
        assert abs(finite-target)<1e-8
        preflight.append(dict(name=n,target=[finite.real,finite.imag],target_check_absolute_difference=abs(finite-target),a=a,b=b,bias_RMS=abs(finite-1.5)/np.sqrt(2)))
    summary=[]
    for n in ('W','C'):
        for est in ('amplitude conditional','radius conditional','residual radial'):
            selected=[r for r in rows if r['name']==n and r['estimator']==est and (r.get('power')==powers[-1] if est=='amplitude conditional' else r.get('order')==56)]
            cov=np.mean([r['covariance'] for r in selected],axis=0);se=np.sqrt(np.trace(cov)/(2*4096))
            prior=[r for r in rows if r['name']==n and r['estimator']==est and (r.get('power')==powers[0] if est=='amplitude conditional' else r.get('order')==40)]
            c0=np.mean([r['covariance'] for r in prior],axis=0)
            mean=np.mean([complex(*r['mean']) for r in selected]);bias=abs(mean-1.5)/np.sqrt(2)
            summary.append(dict(name=n,estimator=est,mean=mean,covariance=cov,integrated_RMS_SE=float(se),bias_RMS=float(bias),SE_gate=bool(se<=.03),
                quadrature_or_resolution_covariance_change=float(np.linalg.norm(cov-c0)/np.linalg.norm(cov)),
                integration_replicate_SEs=[float(np.sqrt(np.trace(r['covariance'])/(2*4096))) for r in selected],
                population_error_plus_1p96_SE=float(bias+1.96*se),
                population_proxy_gate=bool(bias+1.96*se<=.1),
                gate_scope='population-bias proxy; observed sample gate is separately reused from the completed campaign, not claimed newly executed'))
    ratio=preflight[1]['b']/preflight[0]['b'];assert abs(ratio-9)<1e-12
    residual={r['name']:r for r in summary if r['estimator']=='residual radial'}
    variance_ratio=np.trace(residual['C']['covariance'])/np.trace(residual['W']['covariance'])
    assert abs(variance_ratio-81)<1e-8
    # Preserved appendix mixed-phase example, checked with the current radial law.
    cumulants=[]
    for order in (40,56):
        p,w=_radial_rule(.01,1000.,order,0.);prob=w*np.exp(law.log_regulator(p)-law.log_L)
        e1=np.sum(prob/p);e2=np.sum(prob/p**2);Z=law.L
        cumulants.append(dict(order=order,L=4096,alpha=.5,origin_shared_scalar_cross_cumulant=float((6*Z**2*e2-4*Z**2*e1**2)/4096),
            independent_phase_common_frequency_cumulant=float(4*Z**2*(e2-e1**2)/4096),shared_phase_extra=float(2*Z**2*e2/4096)))
    jwrite(RAW/'sampling_moment_records.json',rows)
    jwrite(HERE/('sampling_smoke.json' if smoke else 'sampling_summary.json'),dict(operating_point=[R,.5,4096,4096],preflight=preflight,estimators=summary,
        residual_centered_amplitude_ratio=ratio,residual_variance_ratio=variance_ratio,mixed_elementary_cumulant=cumulants,
        uncertainty='amplitude: four independent scrambled Sobol integrations at 2^16/2^18; radius/residual: deterministic orders24/40/56',
        observed_residual_gates_reused=dict(W=[True,True],C=[False,False],source='CURRENT_DIRECT_COSET_REANALYSIS.md R3 L4096 alpha0.5 executed repeats'),
        raw_network_or_full_bank_covariance_claimed=False))

def smoke(run):
    with run.task('Actual finite-law small CPU smoke',total=2,unit='presentations') as task:
        rows=[]
        for n in ('W','C'):
            p=pair_program(compile_gains(models()[n],('J3','J3')))
            ev=CachedRadialEvaluator([0.],POSITIONS[0][:2],ir=.01,uv=1000.,epsilon=EPS,regulator=R,order=24,max_cache_bytes=16*1024**2)
            c,_,_=p.integrate(ev);v,d=adapter.value_jacobian(p,c[:,:,0],np.zeros(len(p.fields)),256)
            rows.append(dict(name=n,mean=v,jacobian_norm=float(np.linalg.norm(d))));task.advance()
    jwrite(HERE/'SMOKE.json',rows)

def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('stage',choices=['freeze','smoke','integrals','response','analysis','sampling']);parser.add_argument('--workers',type=int,default=4);args=parser.parse_args()
    freeze();start=time.perf_counter()
    with progress_run('Section 4 local calibration: '+args.stage,'Frozen representative current-law reproduction',close_timeout=5) as run:
        connected=run.wait_connected(timeout=10)
        if args.stage=='integrals':integrals(run,args.workers)
        elif args.stage=='analysis':response(run);calibrate(run);symmetry(run)
        elif args.stage=='response':response(run)
        elif args.stage=='sampling':sampling(run)
        elif args.stage=='smoke':smoke(run)
    jwrite(HERE/f'{args.stage}_execution.json',dict(seconds=time.perf_counter()-start,relay_connected=connected,relay_flush_ok=run.flush_ok,
        source_sha256=sha(__file__),CPU_only=True,math_threads_per_worker=1,benchmark=False))
    print(json.dumps(dict(stage=args.stage,seconds=time.perf_counter()-start,connected=connected,flush=run.flush_ok)))

if __name__=='__main__':main()
