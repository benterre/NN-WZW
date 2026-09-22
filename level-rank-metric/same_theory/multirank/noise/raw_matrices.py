"""Fresh literal 104-real bank covariance, with explicit moment-error bounds.

The saved sample covariance is empirical.  The rigorous bound uses positive
moments, and is deliberately never described as a resolved exact matrix.
"""
import argparse,json,sys,time
from pathlib import Path
import numpy as np
from scipy.special import logsumexp
from hermitian import Law,BASE
from run_noise import bank_covariance
from bounds import Bounds
from coefficients import models_with_stress,PATTERNS,POSITIONS,probe_scale
from sampling import raw_bank
sys.path.insert(0,str(Path(__file__).resolve().parents[4]))
from direct_wzw_progress import progress_run


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--output',required=True);ap.add_argument('--samples',type=int,default=4096);args=ap.parse_args()
    out=Path(args.output);out.mkdir(parents=True,exist_ok=False);models=models_with_stress();law=Law()
    coeff=np.load(BASE/'results/maps_symbolic/coefficients.npz');records=[]
    with progress_run('WZW complete raw banks','Fresh unchanged finite-network draws; full empirical covariance with rigorous loose bounds') as run:
        connected=run.wait_connected(timeout=10)
        for name in ['A','B']:
            for alpha,m in [(.5,256),(2.,32)]:
                seed=2026092280+len(records);rng=np.random.default_rng(seed);chunks=[];times={};start=time.perf_counter();cpu=time.process_time()
                with run.task(f'{name} alpha {alpha}, width {m}',total=args.samples,unit='networks') as task:
                    for begin in range(0,args.samples,32):
                        count=min(32,args.samples-begin);v,t=raw_bank(models[name],law,alpha,m,count,rng)
                        chunks.append(v)
                        for k,x in t.items():times[k]=times.get(k,0.)+x
                        task.advance(count)
                duration=time.perf_counter()-start;cpu=time.process_time()-cpu
                Y=np.concatenate(chunks);yr=np.concatenate([Y.real,Y.imag],axis=1)
                ix=int(np.argmin(abs(coeff['alphas']-alpha)));assert abs(coeff['alphas'][ix]-alpha)<1e-12
                exact=(coeff['main_'+name][ix,:13]@(float(m)**-np.arange(8))).ravel()
                mu=np.r_[exact.real,exact.imag];centered=yr-mu
                covariance=(centered.T@centered)/args.samples
                sample_cov=np.cov(yr,rowvar=False);sample_mean=yr.mean(axis=0)
                eig=np.linalg.eigvalsh(covariance)
                full=Bounds(law,alpha,m)
                l4=full.bank_log_bounds(models[name],PATTERNS,POSITIONS,probe_scale,4)
                # Minkowski for ||Y-mu||_2 in L4, then matrix Markov/Chebyshev.
                log_l4_normY=.5*logsumexp(.5*l4)
                log_fourth_centered=4*np.logaddexp(log_l4_normY,np.log(np.linalg.norm(mu)))
                log_radius=.5*(log_fourth_centered-np.log(args.samples*.05))
                exact_cov,_=bank_covariance(law,[alpha],[m],POSITIONS)
                selected=np.r_[np.arange(8,12),np.arange(60,64)]
                principal=covariance[np.ix_(selected,selected)];truth=exact_cov[name]['cov'][0,0]
                empirical_trace=np.trace(principal);true_trace=np.trace(truth)
                record={'model':name,'alpha':alpha,'width':m,'samples':args.samples,'seed':seed,
                    'wall_seconds':duration,'CPU_seconds':cpu,'cost_components':times,
                    'full_empirical_covariance_trace':float(np.trace(covariance)),
                    'full_empirical_largest_eigenvalue':float(eig[-1]),
                    'full_covariance_Frobenius_95percent_error_bound_log10':float(log_radius/np.log(10)),
                    'Cartan_empirical_over_exact_trace':float(empirical_trace/true_trace),
                    'Cartan_exact_trace':float(true_trace),
                    'Cartan_mean_error_squared_over_exact_MSE':float(np.sum((sample_mean[selected]-mu[selected])**2)/(true_trace/args.samples)),
                    'covariance_exactly_resolved':False}
                records.append(record)
                np.savez_compressed(out/f'{name}_alpha{alpha}_m{m}.npz',raw_complex=Y,exact_mean=mu,
                    empirical_mean=sample_mean,covariance_about_exact_mean=covariance,unbiased_sample_covariance=sample_cov,
                    exact_Cartan_covariance=truth,realified_Cartan_indices=selected)
                (out/'results.json').write_text(json.dumps({'relay_connected':connected,'records':records},indent=2)+'\n',encoding='utf-8')
    (out/'results.json').write_text(json.dumps({'relay_connected':connected,'relay_flush_ok':run.flush_ok,'records':records},indent=2)+'\n',encoding='utf-8')


if __name__=='__main__':main()
