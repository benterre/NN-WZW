"""Streaming conditional expectations of unchanged finite Cartan observables.

Gaussian amplitudes, the boson phase and every frequency angle are integrated.
The ghost diagonal is retained. This is NOT the Gaussian-target U statistic.
"""
from pathlib import Path
import argparse, hashlib, json, sys, time
from functools import lru_cache
import numpy as np
from scipy.special import jv,j0,j1
sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
from direct_wzw_progress import progress_run
from kernels import Law, cartan_reference,kernel


def bessel2(x):
    x=np.asarray(x);small=abs(x)<.1;result=np.empty_like(x)
    result[small]=jv(2,x[small]);v=x[~small]
    result[~small]=2*j1(v)/v-j0(v)
    return result


def radial_values(p, law, z, w):
    d,s = z-w,z+w
    f = 2*law.L*p*j1(2*abs(d)*p)*np.exp(-1j*np.angle(d))
    b = 2*law.L*p*p*bessel2(2*abs(d)*p)*np.exp(-2j*np.angle(d))
    diagonal = 2*law.L**2*p*p*(np.exp(-2j*np.angle(s))*bessel2(4*abs(s)*p)
                              -np.exp(-2j*np.angle(d))*bessel2(4*abs(d)*p))
    width = p.shape[-1]
    ghost = (-(f.sum(axis=-1)**2-(f*f).sum(axis=-1))+diagonal.sum(axis=-1))/width**2
    return b.mean(axis=-1),ghost


def literal_values(p, theta, law, z, w):
    m = p*np.exp(1j*theta)
    cb = -2*law.L*np.mean(m*m*np.cos(2*np.real(m*(z-w))),axis=-1)
    cc = -2j*law.L*np.mean(m*np.cos(2*np.real(m*(z+w))),axis=-1)
    cg = -2*law.L*np.mean(m*np.sin(2*np.real(m*(z-w))),axis=-1)
    return cb,cc*cc-cg*cg


@lru_cache(maxsize=2)
def boson_weights(name):
    from freefields import physical_models
    from fourier_cost import cartan_terms
    return tuple(float((c*c).real) for _,c in cartan_terms(physical_models()[name])[0])


def batch(name, law, width, draws, rng, z, w, method='radial', pools='independent'):
    weights_b = boson_weights(name)
    ng = 1 if name=='A' else 9
    value = np.zeros(draws,complex)
    common = law.sample(rng,(draws,width)) if pools=='shared' else None
    theta_common = rng.uniform(0,2*np.pi,(draws,width)) if method=='literal' and pools=='shared' else None
    entries=[('b',a) for a in weights_b]+[('g',1.)]*ng
    if method=='conditional_boson':
        if pools!='independent':raise ValueError('Cannot integrate a shared boson pool while conditioning on its ghosts')
        value += sum(weights_b)*kernel(2,abs(z-w),law.ir,law.uv,law.epsilon)[0]/(z-w)**2
        entries=[('g',1.)]*ng
    for kind, coefficient in entries:
        p = common if pools=='shared' else law.sample(rng,(draws,width))
        if method in ('radial','conditional_boson'):
            # Avoid computing the unused Bessel terms in production.
            d,s=z-w,z+w
            if kind=='b':
                term=2*law.L*np.mean(p*p*bessel2(2*abs(d)*p),axis=-1)*np.exp(-2j*np.angle(d))
            else:
                f=2*law.L*p*j1(2*abs(d)*p)*np.exp(-1j*np.angle(d))
                diag=2*law.L**2*p*p*(np.exp(-2j*np.angle(s))*bessel2(4*abs(s)*p)-np.exp(-2j*np.angle(d))*bessel2(4*abs(d)*p))
                term=(-(f.sum(axis=-1)**2-(f*f).sum(axis=-1))+diag.sum(axis=-1))/width**2
        elif method=='literal':
            theta=theta_common if pools=='shared' else rng.uniform(0,2*np.pi,p.shape)
            values=literal_values(p,theta,law,z,w);term=values[kind=='g']
        else:raise ValueError(method)
        value += coefficient*term
    return (z-w)**2*value


def summarize(data):
    x=np.stack([data.real,data.imag],axis=1)
    return {'mean':x.mean(axis=0).tolist(),'standard_error':(x.std(axis=0,ddof=1)/np.sqrt(len(x))).tolist(),
            'mean_covariance':(np.cov(x.T)/len(x)).tolist(),'draws':len(x),
            'batch_means':[np.mean(a,axis=0).tolist() for a in np.array_split(x,16)],
            'real_excess_kurtosis':float(np.mean((x[:,0]-x[:,0].mean())**4)/max(np.var(x[:,0])**2,1e-300)-3)}


def run_case(case, task):
    z,w=[complex(*x) for x in case['positions']]
    rng=np.random.default_rng(case['seed']);arrays=[];checkpoints=[];start=time.perf_counter()
    laws=[Law(case['ir'],case['uv'],case['epsilon']/2),Law(case['ir'],case['uv'],case['epsilon'])] if case['extrapolate'] else [Law(case['ir'],case['uv'],case['epsilon'])]
    # Both laws use independent draws. Timing includes exact feature generation,
    # both cutoff evaluations and every variance-reduction calculation.
    for offset in range(0,case['draws'],case['batch_size']):
        count=min(case['batch_size'],case['draws']-offset)
        estimates=[batch(case['model'],law,case['width'],count,rng,z,w,case['method'],case['pools']) for law in laws]
        arrays.append(2*estimates[0]-estimates[1] if case['extrapolate'] else estimates[0]);task.advance(count)
        if offset+count in case.get('checkpoint_draws',[]):
            checkpoints.append(dict(summarize(np.concatenate(arrays)),seconds=time.perf_counter()-start))
    elapsed=time.perf_counter()-start;data=np.concatenate(arrays)
    refs=[cartan_reference(case['model'],law,case['width'],z,w) for law in laws]
    reference={key:2*refs[0][key]-refs[1][key] if case['extrapolate'] else refs[0][key] for key in ['gaussian','width_bias','finite_mean']}
    row={**case,**summarize(data),'seconds':elapsed,'checkpoints':checkpoints,
         'features':case['draws']*case['width']*((1 if case['model']=='A' else 9) if case['method']=='conditional_boson' else (2 if case['model']=='A' else 12))*len(laws),
         'reference':{key:[val.real,val.imag] for key,val in reference.items()},
         'cutoff_bias':abs(reference['gaussian']-1.5),'width_bias_abs':abs(reference['width_bias'])}
    row['physical_error_upper_95_descriptive']=abs(data.mean()-1.5)+1.96*np.linalg.norm(row['standard_error'])
    row['mean_residual_standard_errors']=abs(data.mean()-reference['finite_mean'])/max(np.linalg.norm(row['standard_error']),1e-300)
    return row,data


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--protocol',required=True);parser.add_argument('--output',required=True);args=parser.parse_args()
    path=Path(args.protocol);protocol=json.loads(path.read_text());out=Path(args.output);out.mkdir(parents=True,exist_ok=False)
    digest=hashlib.sha256(path.read_bytes()).hexdigest()
    result={'protocol_sha256':digest,'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'rows':[]};arrays={}
    (out/'protocol.json').write_bytes(path.read_bytes())
    with progress_run('Finite annulus: independent neural ensembles','CPU streaming with the exact positive law and retained repeated-feature terms') as run:
        result['relay_connected']=run.wait_connected(timeout=10)
        for i,case in enumerate(protocol['cases']):
            with run.task(f"{case['model']} width {case['width']} {case['method']} {case['pools']}",total=case['draws'],unit='ensembles') as task:
                row,data=run_case(case,task)
            result['rows'].append(row);arrays[str(i)]=data
            np.savez_compressed(out/'arrays.npz',**arrays)
            (out/'results.json').write_text(json.dumps(result,indent=2)+'\n')
            print(json.dumps({k:row[k] for k in ['model','width','draws','method','mean','standard_error','seconds','mean_residual_standard_errors']}),flush=True)
    result['relay_flush_ok']=run.flush_ok
    (out/'results.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':main()
