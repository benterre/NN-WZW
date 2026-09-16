"""Separate finite width bias from sampling noise using an independent integral."""
from pathlib import Path
import argparse,json,sys
import numpy as np
from scipy.integrate import quad
from scipy.special import jv
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from direct_wzw_progress import progress_run
from freefields import physical_models
from fourier_cost import Annulus,cartan_terms,quadrature

def diagonal_feature_term(annulus,z,w):
    total=0j;error=0.
    for point,sign in [(z+w,1),(z-w,-1)]:
        val,err=quad(lambda p:p*jv(2,4*abs(point)*p)*np.exp(-annulus.epsilon*p),annulus.ir,annulus.uv,epsabs=1e-11,limit=2000)
        total+=sign*2*annulus.lognorm*np.exp(-2j*np.angle(point))*val
        error+=2*annulus.lognorm*err
    return total,error

def independent_angular_check(annulus,z,w):
    from scipy.special import roots_legendre
    nodes,weights=roots_legendre(512);logp=np.log(annulus.ir)+(nodes+1)/2*np.log(annulus.uv/annulus.ir)
    p=np.exp(logp);weights=weights*np.log(annulus.uv/annulus.ir)/2*np.exp(-annulus.epsilon*p)/annulus.lognorm
    theta=np.arange(1024)*2*np.pi/1024;mom=p[:,None]*np.exp(1j*theta)
    cpp=-2j*annulus.lognorm*mom*np.cos(2*np.real(mom*(z+w)))
    cpq=-2*annulus.lognorm*mom*np.sin(2*np.real(mom*(z-w)))
    return weights@np.mean(cpp**2-cpq**2,axis=1)

def main():
    p=argparse.ArgumentParser();p.add_argument('--input',required=True);p.add_argument('--output',required=True);args=p.parse_args();out=Path(args.output);out.mkdir(parents=True,exist_ok=False)
    source=Path(args.input);r=json.loads((source/'results.json').read_text());samples=np.load(source/'arrays.npz');config=r['protocol'];annulus=Annulus(config['ir'],config['uv'],config['epsilon']);z,w=[complex(*v) for v in config['positions']];models=physical_models();result={'rows':[]}
    with progress_run('Same theory: sampling uncertainty','CPU exact finite-width bias and saved independent-ensemble uncertainty') as run:
        result['relay_connected']=run.wait_connected(timeout=10)
        diagonal,error=diagonal_feature_term(annulus,z,w);independent=independent_angular_check(annulus,z,w)
        result['single_feature_fourth_contraction']=[diagonal.real,diagonal.imag];result['independent_angular_quadrature_error']=abs(diagonal-independent)
        radius=abs(z-w);i1,_=quad(lambda p:2*radius*jv(1,2*radius*p)*np.exp(-annulus.epsilon*p),annulus.ir,annulus.uv,epsabs=1e-11,limit=2000)
        with run.task('Width bias and empirical precision',total=12,unit='configurations') as task:
            for name,model in models.items():
                b,g=cartan_terms(model);reference=complex(*r['quadrature'][name]['value'])
                correction=sum(c*c for sid,c in g)*((z-w)**2*diagonal+i1*i1)
                for method in ['literal_conditional','angular_u_statistic']:
                    for width in config['widths']:
                        data=np.concatenate([samples[f'{name}_{method}_{width}_{seed}'] for seed in config['seeds']]);rows=[row for row in r['rows'] if row['model']==name and row['method']==method and row['width']==width]
                        mean=np.mean(data);cov=np.cov(np.stack([data.real,data.imag]),ddof=1)/len(data)
                        expected=reference+correction/width if method=='literal_conditional' else reference
                        timing=sum(row['seconds'] for row in rows)
                        result['rows'].append({'model':name,'method':method,'width':width,'independent_feature_ensembles':len(data),
                            'estimate':[mean.real,mean.imag],'exact_finite_estimator_mean':[expected.real,expected.imag],
                            'gaussian_limit_mean':[reference.real,reference.imag],'finite_width_bias':[float((expected-reference).real),float((expected-reference).imag)],
                            'standard_error':[float(np.sqrt(cov[0,0])),float(np.sqrt(cov[1,1]))],
                            'mean_covariance':cov.tolist(),'seconds':timing,
                            'time_to_real_se_0_01_extrapolated':float(timing*cov[0,0]/.01**2),
                            'squared_mahalanobis_residual':float((np.asarray([mean.real-expected.real,mean.imag-expected.imag])@np.linalg.pinv(cov)@np.asarray([mean.real-expected.real,mean.imag-expected.imag])))});task.advance()
        result['quadrature_refinement']=[]
        for epsilon in [.1,.03,.01]:
            law=Annulus(1e-5,20/epsilon,epsilon)
            for name,model in models.items():
                value,seconds,error=quadrature(model,law,z,w)
                result['quadrature_refinement'].append({'model':name,'epsilon':epsilon,'ir':law.ir,'uv':law.uv,'value_real':value.real,'physical_error':float(abs(value-1.5)),'seconds':seconds,'quadrature_error_estimate':error})
    result['relay_flush_ok']=run.flush_ok;(out/'results.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({'independent_integral_error':result['independent_angular_quadrature_error'],'rows':result['rows']},indent=2))

if __name__=='__main__':main()
