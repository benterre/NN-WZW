"""New finite-width Cartan means/covariances at R3, alpha0, all255 saved widths."""
from common import *
import argparse
import time
from scipy.stats import qmc
from conditional_noise import anchored_means,calculate,coefficients,POSITION,KEYS
from conditional_curves import conditional_kernels
import radial_cartan as rad
from spectral import SpectralLaw
from shared_coefficients import compile_observable
from dag_engine import compile_dag,evaluate_dag
from radial_cache import CachedRadialEvaluator

def covariance_polynomial(k,w,a,b,anchor,diagonal=None):
    """Hermitian and pseudo variance coefficients of1/L,1/L^2,1/L^3.

    This collects the unchanged exact Hoeffding formula rather than fitting
    widths. Diagonal/repeated-index terms are retained in B.
    """
    s,g,h=k;v=np.c_[g,h]-anchor[1:3]
    q=g*g+h*h if diagonal is None else diagonal
    avg=lambda value:np.einsum('n,n...->...',w,value)
    t=2*b*(v@anchor[1:3]);A=a*(s-anchor[0])+t;B=b*(q-anchor[3])-t
    C=avg(v[:,:,None]*v[:,None,:].conj());Ps=avg(v[:,:,None]*v[:,None,:])
    kh=2*abs(b)**2*np.sum(C*C).real;kp=2*b*b*np.sum(Ps*Ps)
    hc=np.array([avg(abs(A)**2),2*avg(A*B.conj()).real+kh,avg(abs(B)**2)-kh],float)
    pc=np.array([avg(A*A),2*avg(A*B)+kp,avg(B*B)-kp],complex)
    return dict(hermitian=hc,pseudo=pc,normalization=float(w.sum()))

def evaluate(poly,L):
    x=1/np.asarray(L,dtype=float)
    h=np.polynomial.polynomial.polyval(x,np.r_[0.,poly['hermitian']])
    p=np.polynomial.polynomial.polyval(x,np.r_[0j,poly['pseudo']])
    return np.array([[(h+p.real)/2,p.imag/2],[p.imag/2,(h-p.real)/2]]).transpose(2,0,1) if np.ndim(x) else np.array([[(h+p.real)/2,p.imag/2],[p.imag/2,(h-p.real)/2]])

def calculate_record(k,w,a,b,anchor,estimator,extra,diag=None):
    kk=k.copy()
    if estimator=='residual radial':kk[0]=anchor[0]
    poly=covariance_polynomial(kk,w,a,b,anchor,diag)
    checks=[]
    for L in (1,1000,1000000):
        original,_=calculate(kk,w*len(w),a,b,L,anchor,diagonal=diag)
        actual=evaluate(poly,L)
        error=float(np.linalg.norm(actual-original['covariance'])/max(np.linalg.norm(actual),1e-300))
        assert error<2e-12,(estimator,L,error)
        checks.append(error)
    return dict(estimator=estimator,**extra,polynomial=poly,max_formula_relative_check=max(checks))

def run(reporter,smoke=False):
    law=SpectralLaw(0.,EPS,.01,1000.,'symmetric',40)
    anchor=anchored_means(law);models=adapter.models();records=[];preflight=[]
    widths=WIDTHS if not smoke else [1,1000,1000000]
    powers=[10,12] if smoke else [16,18]
    with reporter.task('New amplitude-conditional joint moments',total=8,unit='scrambled integrations') as task:
        for power in powers:
            for rep in range(4):
                seed=2026110901+rep
                x=qmc.Sobol(3,scramble=True,seed=seed).random_base2(power)
                radius=law.ir*np.exp(np.log(law.uv/law.ir)*x[:,0])
                weights=np.exp(law.log_regulator(radius)+2*law.alpha*np.log(radius)-law.log_L)*np.log(law.uv/law.ir)/len(radius)
                # The current alpha0 law has no extra p factor here.
                bank=(radius[:,None],(2*np.pi*x[:,1])[:,None],(2*np.pi*x[:,2])[:,None])
                ks=conditional_kernels(bank,law,POSITION,KEYS);k=np.array([ks[key] for key in KEYS])
                for name,model in models.items():
                    a,b=coefficients(model)
                    records.append(dict(name=name,**calculate_record(k,weights,a,b,anchor,'amplitude conditional',dict(power=power,replicate=rep,seed=seed))))
                task.advance()
    with reporter.task('New radius-conditioned moments and current-compiler checks',total=3,unit='quadrature orders') as task:
        for order in (24,40,56):
            radius,w,k=rad.moments(law,order)
            anchor_error=float(np.max(abs(k@w-anchor)))
            assert anchor_error<1e-8*max(1,float(np.max(abs(anchor))))
            for name,model in models.items():
                a,b=coefficients(model)
                for estimator in ('radius conditional','residual radial'):
                    records.append(dict(name=name,**calculate_record(k[:3],w,a,b,anchor,estimator,dict(order=order,kernel_mean_absolute_error=anchor_error),diag=k[3])))
                if order==56:
                    graph=compile_dag(compile_observable([model['currents'][2]]*2,model['lambdas'],sharing='shared',ghost_convention='draft',scalar_phases='shared'))
                    ev=CachedRadialEvaluator([0.],POSITION,ir=.01,uv=1000.,epsilon=EPS,regulator='symmetric',order=56,max_cache_bytes=16*1024**2)
                    co=evaluate_dag(graph,ev)[0][:,0]*(POSITION[0]-POSITION[1])**2
                    actual=np.polynomial.polynomial.polyval(1/np.array(widths),co)
                    mean=a*anchor[0]+b*(anchor[1]**2+anchor[2]**2+(anchor[3]-anchor[1]**2-anchor[2]**2)/np.array(widths))
                    error=float(np.max(abs(actual-mean)/np.maximum(1,abs(actual))))
                    assert error<1e-8,(name,error)
                    preflight.append(dict(name=name,a=a,b=b,full_current_compiler_max_relative_mean_difference=error,anchor=anchor,mean_inverse_width_coefficients=[a*anchor[0]+b*(anchor[1]**2+anchor[2]**2),b*(anchor[3]-anchor[1]**2-anchor[2]**2)]))
            task.advance()
    # All widths use the same newly integrated one-neuron moments. No width fit.
    rows=[];resolution=[];maximum_cov_change=0.
    with reporter.task('Evaluate exact finite-width means and estimator covariances',total=2*len(widths),unit='model-widths') as task:
        for name,model in models.items():
            a,b=coefficients(model)
            for L in widths:
                mean=a*anchor[0]+b*((1-1/L)*(anchor[1]**2+anchor[2]**2)+anchor[3]/L)
                delta=mean-1.5;bias=abs(delta)/np.sqrt(2)
                for estimator in ESTIMATORS:
                    allrows=[r for r in records if r['name']==name and r['estimator']==estimator]
                    top=[r for r in allrows if r.get('power')==powers[-1]] if estimator=='amplitude conditional' else [r for r in allrows if r.get('order')==56]
                    prior=[r for r in allrows if r.get('power')==powers[0]] if estimator=='amplitude conditional' else [r for r in allrows if r.get('order')==40]
                    covariances=np.array([evaluate(r['polynomial'],L) for r in top]);cov=covariances.mean(axis=0)
                    old=np.mean([evaluate(r['polynomial'],L) for r in prior],axis=0)
                    change=float(np.linalg.norm(cov-old)/max(np.linalg.norm(cov),1e-300))
                    if estimator=='amplitude conditional':maximum_cov_change=max(maximum_cov_change,change)
                    assert np.linalg.eigvalsh(cov).min()>=-1e-10*max(1,np.trace(cov))
                    se=float(np.sqrt(np.trace(cov)/(2*NSAMP)));se_reps=np.sqrt(np.trace(covariances,axis1=1,axis2=2)/(2*NSAMP))
                    row=dict(name=name,L=L,estimator=estimator,N_samp=NSAMP,mean_real=mean.real,mean_imag=mean.imag,
                        delta_real=delta.real,delta_imag=delta.imag,difference_from_continuum_RMS=float(bias),
                        covariance_RR=float(cov[0,0]),covariance_RI=float(cov[0,1]),covariance_II=float(cov[1,1]),
                        SE_real=float(np.sqrt(max(0,cov[0,0])/NSAMP)),SE_imag=float(np.sqrt(max(0,cov[1,1])/NSAMP)),
                        sampling_uncertainty_RMS=se,total_RMSE=float(np.hypot(bias,se)),
                        integration_covariance_relative_change=change,integration_SE_min=float(se_reps.min()),integration_SE_max=float(se_reps.max()),
                        integration_order_or_high_power=top[0].get('order',top[0].get('power')),
                        finite_mean_SE_gate=bool(se<=.03),bias_plus_1p96_SE=float(bias+1.96*se),descriptive_continuum_gate=bool(bias+1.96*se<=.1))
                    rows.append(row)
                    for r in allrows:
                        cr=evaluate(r['polynomial'],L)
                        resolution.append(dict(name=name,L=L,estimator=estimator,order=r.get('order',''),power=r.get('power',''),replicate=r.get('replicate',''),seed=r.get('seed',''),
                            covariance_RR=float(cr[0,0]),covariance_RI=float(cr[0,1]),covariance_II=float(cr[1,1]),RMS_SE=float(np.sqrt(np.trace(cr)/(2*NSAMP)))))
                task.advance()
    ratio=coefficients(models['C'])[1]/coefficients(models['W'])[1]
    identity=max(np.linalg.norm(next(r for r in rows if r['name']=='C' and r['L']==L and r['estimator']=='residual radial')['covariance_RR']-81*next(r for r in rows if r['name']=='W' and r['L']==L and r['estimator']=='residual radial')['covariance_RR'])/max(1e-300,abs(next(r for r in rows if r['name']=='C' and r['L']==L and r['estimator']=='residual radial')['covariance_RR'])) for L in widths)
    assert abs(ratio-9)<1e-12 and identity<2e-12
    prefix='smoke_' if smoke else ''
    write(prefix+'sampling.json',rows);csvwrite(prefix+'sampling.csv',rows)
    write(prefix+'sampling_moments.json',records);csvwrite(prefix+'sampling_integration_checks.csv',resolution)
    write(prefix+'sampling_checks.json',dict(preflight=preflight,residual_centered_coefficient_ratio=ratio,
        residual_variance_ratio=81,residual_RR_variance_identity_max_relative_error=float(identity),
        maximum_formula_polynomial_check=max(r['max_formula_relative_check'] for r in records),
        amplitude_max_covariance_resolution_change=maximum_cov_change,
        amplitude_refinement_required=maximum_cov_change>.02,
        integration_interpretation='Four independent scrambled moment integrations, not4096 simulated networks; exact finite-width variance formula is evaluated at N_samp4096',
        all_estimator_means_identical_by_current_conditional_readout=True,raw_network_or_full_bank_covariance_claimed=False))
    if not smoke and maximum_cov_change>.02:
        raise RuntimeError('Amplitude covariance resolution exceeds frozen2% threshold; implement/run the declared power20 refinement before finalizing.')

def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--smoke',action='store_true');args=parser.parse_args()
    freeze();environment();started=time.perf_counter()
    with progress_run('R3 alpha0 Cartan uncertainty','Fresh moments and exact finite-width formulas; N_samp4096',close_timeout=None) as reporter:
        connected=reporter.wait_connected(timeout=10);run(reporter,args.smoke)
    write(('smoke_' if args.smoke else '')+'sampling_execution.json',dict(seconds=time.perf_counter()-started,
        relay_connected=connected,relay_flush_ok=reporter.flush_ok,shutdown_timeout=reporter.shutdown_timeout_used,
        source_sha256=sha(__file__),CPU_only=True,benchmark=False))
    print(json.dumps(dict(smoke=args.smoke,connected=connected,flush=reporter.flush_ok)))
if __name__=='__main__':main()
