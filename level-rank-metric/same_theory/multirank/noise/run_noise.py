"""CPU exact conjugated principal covariance, full-bank bounds and tail checks."""
import argparse,json,time,sys
from pathlib import Path
from collections import Counter
import numpy as np
from scipy.special import logsumexp
from hermitian import Law,HermitianEngine,CartanMoments,real_covariance,BASE
from bounds import Bounds
from coefficients import models_with_stress,PATTERNS,POSITIONS,probe_scale,symmetry,combine,opposite
from sampling import cartan_noise,raw_bank,cartan_radial_arrays
sys.path.insert(0,str(Path(__file__).resolve().parents[4]))
from direct_wzw_progress import progress_run


def bank_covariance(law,alphas,widths,positions,order=28,run=None,engine=None):
    z=np.asarray(positions)[:,:2].ravel();n=len(positions)
    e=HermitianEngine(law,alphas,z,widths,order) if engine is None else engine
    out={}
    for name,s2,s4,ng in [('A',2.5,6.25,1),('B',10.5,41.895,9)]:
        c=CartanMoments(e,s2,s4,ng)
        mu=np.array([c.two(((2*i,False),(2*i+1,False)))*(z[2*i]-z[2*i+1])**2 for i in range(n)])
        H=np.empty((n,n,len(alphas),len(widths)),complex);P=np.empty_like(H)
        for i in range(n):
            for j in range(i,n):
                si=(z[2*i]-z[2*i+1])**2;sj=(z[2*j]-z[2*j+1])**2
                H[i,j]=c.four(((2*i,False),(2*i+1,False),(2*j,True),(2*j+1,True)))*si*sj.conjugate()-mu[i]*mu[j].conjugate()
                P[i,j]=c.four(((2*i,False),(2*i+1,False),(2*j,False),(2*j+1,False)))*si*sj-mu[i]*mu[j]
                H[j,i]=H[i,j].conjugate();P[j,i]=P[i,j]
        cov=np.array([[real_covariance(H[:,:,a,m],P[:,:,a,m]) for m in range(len(widths))] for a in range(len(alphas))])
        out[name]={'mean':mu.transpose(1,2,0),'H':H.transpose(2,3,0,1),'P':P.transpose(2,3,0,1),'cov':cov}
    return out,{'radial_integrals':len(e.radials),'single_pool_moments':len(e.moments)}


def conditional_covariance(law,alpha,m,positions):
    p,w=law.quadrature(28)
    prob=w*np.exp(2*alpha*np.log(p/law.p0)-law.logL(alpha))
    f=[];t=[];scales=[]
    for z,x,*rest in positions:
        fi,ti=cartan_radial_arrays(p,law,alpha,z,x)
        f.append(fi);t.append(ti);scales.append((z-x)**2)
    f=np.array(f);t=np.array(t);scales=np.array(scales)
    mf=f@prob;mt=t@prob;df=f-mf[:,None]
    h=(t-mt[:,None])/m-2*(1-1/m)*mf[:,None]*df
    H=(h*prob)@h.conj().T/m+2*(m-1)/m**3*((df*prob)@df.conj().T)**2 if np.isfinite(m) else np.zeros((len(positions),len(positions)),complex)
    P=(h*prob)@h.T/m+2*(m-1)/m**3*((df*prob)@df.T)**2 if np.isfinite(m) else np.zeros((len(positions),len(positions)),complex)
    H*=scales[:,None]*scales.conj()[None,:];P*=scales[:,None]*scales[None,:]
    return real_covariance(H,P)


def charge_attempt(model,cap=2000000):
    ops={i:op for i,op in enumerate(model['currents'])};ops['T']=model['stress']
    charges={k:Counter(symmetry(mon) for mon in op) for k,op in ops.items()};rows=[]
    for pattern in PATTERNS:
        states={():1};work=0;complete=True
        for k in pattern:
            projected=len(states)*len(charges[k]);work+=projected
            if projected>cap:complete=False;break
            new=Counter()
            for c,n in states.items():
                for d,m in charges[k].items():new[combine(c,d)]+=n*m
            states=new
        # E|Y|^2 pairs each charge with its conjugate, giving sum n_charge^2.
        rows.append({'pattern':list(pattern),'readout_product_terms':int(np.prod([len(ops[k]) for k in pattern])),
                     'charge_states':len(states),'charge_convolution_operations':work,'charge_count_complete':complete,
                     'surviving_Hermitian_term_pairs':sum(n*n for n in states.values()) if complete else None,
                     'exact_contraction_executed':False})
    return rows


def tails(law,widths):
    z,w=POSITIONS[0][:2];rows=[]
    for m in widths:
        e=HermitianEngine(law,[2.],(z,w),[m]);c=CartanMoments(e,10.5,41.895,9)
        mu=c.two(((0,False),(1,False)))[0,0]*(z-w)**2
        second=c.four(((0,False),(1,False),(0,True),(1,True)))[0,0].real*abs(z-w)**4
        variance=second-abs(mu)**2
        for hi in [.045,.06,.12,.24]:
            eo=HermitianEngine(law,[2.],(z,w),[m],integration_bounds=(hi,law.uv));co=CartanMoments(eo,10.5,41.895,9)
            mass=np.exp(Law(law.ir,hi,law.eps,law.p0).logL(2.)-law.logL(2.))
            mo=co.two(((0,False),(1,False)))[0,0]*(z-w)**2
            so=co.four(((0,False),(1,False),(0,True),(1,True)))[0,0].real*abs(z-w)**4
            no_event=np.exp(12*m*np.log1p(-mass))
            outside_centered=so-2*np.real(mu.conjugate()*mo)+abs(mu)**2
            rows.append({'width':m,'band':[law.ir,hi],'single_feature_probability':mass,
                         'active_independent_pools':12,'raw_variance':variance,
                         'at_least_one_band_feature_probability':-np.expm1(12*m*np.log1p(-mass)),
                         'centered_second_moment_fraction_on_band_event':1-no_event*outside_centered/variance,
                         'mean_band_contribution_real':float((mu-no_event*mo).real),
                         'mean_band_contribution_imag':float((mu-no_event*mo).imag),
                         'expected_band_features_S16384':12*m*16384*mass,
                         'miss_probability_S16384':float(np.exp(12*m*16384*np.log1p(-mass)))})
    return rows


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--output',required=True);ap.add_argument('--quick',action='store_true');args=ap.parse_args()
    out=Path(args.output);out.mkdir(parents=True,exist_ok=False);law=Law()
    alphas=[0.,.48,1.04,2.] if not args.quick else [0.,2.]
    widths=[64,256,2048,8192,np.inf] if not args.quick else [32,8192,np.inf]
    summary={'law':law.__dict__,'alphas':alphas,'widths':[m if np.isfinite(m) else 'infinite' for m in widths]}
    start=time.perf_counter()
    with progress_run('WZW raw covariance and tails','Exact conjugated Cartan block and whole-bank positive bounds') as run:
        summary['relay_connected']=run.wait_connected(timeout=10)
        with run.task('Exact Hermitian covariance',total=2,unit='orders') as task:
            cov,stats=bank_covariance(law,alphas,widths,POSITIONS,28);task.advance()
            cov2,stats2=bank_covariance(law,alphas,widths,POSITIONS,20);task.advance()
        arrays={};summary['principal_covariance']={}
        conditional=np.array([[conditional_covariance(law,a,m,POSITIONS) for m in widths] for a in alphas])
        for name,record in cov.items():
            for key,value in record.items():arrays[name+'_'+key]=value
            arrays[name+'_conditional_cov']=conditional*(1 if name=='A' else 9)
            arrays[name+'_omitted_cov']=record['cov']-arrays[name+'_conditional_cov']
            omitted_eig=np.linalg.eigvalsh(arrays[name+'_omitted_cov'])
            assert omitted_eig.min()>-1e-6*max(1.,omitted_eig.max())
            relative=max(float(np.max(abs(record[key]-cov2[name][key])/(1+abs(record[key])))) for key in record)
            min_eig=float(min(np.linalg.eigvalsh(v).min() for row in record['cov'] for v in row))
            trace=np.trace(record['cov'],axis1=2,axis2=3)
            summary['principal_covariance'][name]={'order20_vs28_max_relative':relative,'minimum_eigenvalue':min_eig,'minimum_omitted_covariance_eigenvalue':float(omitted_eig.min()),
                'trace_over_104':(trace/104).tolist(),
                'necessary_S_for_RMS_uncertainty_0.003':np.ceil(trace/104/.003**2).tolist(),
                'necessary_S_for_RMS_uncertainty_0.01':np.ceil(trace/104/.01**2).tolist()}
            assert relative<1e-7 and min_eig>-1e-6*max(1,trace.max())
        np.savez_compressed(out/'cartan_covariance.npz',alphas=alphas,widths=widths,**arrays)
        summary['engine_counts']=stats
        with run.task('Raw minus conditional variance',total=len(alphas)*2,unit='cells') as task:
            rows=[]
            for name,ng in [('A',1),('B',9)]:
                for a,alpha in enumerate(alphas):
                    m=8192;ix=widths.index(m);raw=cov[name]['H'][a,ix,0,0].real
                    conditional=ng*cartan_noise(law,alpha,m,*POSITIONS[0][:2])['variance_complex']
                    rows.append({'model':name,'alpha':alpha,'width':m,'raw_complex_variance':raw,
                                 'conditional_complex_variance':conditional,'omitted_conditional_variance_mean':raw-conditional,
                                 'conditional_fraction':conditional/raw})
                    assert raw>=conditional;task.advance()
            summary['total_covariance_decomposition']=rows
        with run.task('All original entries and covariance bounds',total=2,unit='models') as task:
            models=models_with_stress();bounds=[]
            for name,model in models.items():
                summary[name+'_compilation_attempt']=charge_attempt(model)
                for alpha in alphas:
                    b=Bounds(law,alpha,8192)
                    logs=b.bank_log_bounds(model,PATTERNS,POSITIONS,probe_scale,2)
                    logs4=b.bank_log_bounds(model,PATTERNS,POSITIONS,probe_scale,4)
                    log_trace=logsumexp(logs);log_fourth=2*logsumexp(.5*logs4)
                    bounds.append({'model':name,'alpha':alpha,'width':8192,'log10_full_raw_trace_upper':log_trace/np.log(10),
                                   'log10_E_normY_fourth_upper':log_fourth/np.log(10),
                                   'log10_sufficient_S_for_probability_0.95_RMS_error_0.003':(log_trace-np.log(104*.05*.003**2))/np.log(10)})
                    arrays[name+'_log_second_bound_'+str(alpha)]=logs
                    arrays[name+'_log_fourth_bound_'+str(alpha)]=logs4
                task.advance()
            summary['full_bank_bounds']=bounds
        with run.task('Exact rare-band event integrals',total=1,unit='analyses') as task:
            summary['alpha_two_tail']=tails(law,[2048,8192]);task.advance()
        np.savez_compressed(out/'covariance_and_bounds.npz',**arrays)
        summary['elapsed_seconds']=time.perf_counter()-start
        (out/'results.json').write_text(json.dumps(summary,indent=2)+'\n',encoding='utf-8')
    summary['relay_flush_ok']=run.flush_ok
    (out/'results.json').write_text(json.dumps(summary,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({'seconds':summary['elapsed_seconds'],'flush':run.flush_ok}),flush=True)


if __name__=='__main__':main()
