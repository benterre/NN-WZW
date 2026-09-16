"""Literal finite-width Fourier law and variance-reduced current evaluation.

Only the Cartan two-point task is sampled here. This is new Wakimoto sampling,
not a rerun of the closed CAR higher-current campaign. Gaussian amplitudes and
the scalar phase are integrated conditionally, exactly as in the original code.
"""
from pathlib import Path
import argparse,json,sys,time
import numpy as np
from scipy.special import exp1,jv
from scipy.integrate import quad
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from direct_wzw_progress import progress_run
from freefields import physical_models

class Annulus:
    def __init__(self,ir,uv,epsilon):
        self.ir,self.uv,self.epsilon=ir,uv,epsilon
        self.lognorm=float(exp1(epsilon*ir)-exp1(epsilon*uv))
        self.logp=np.linspace(np.log(ir),np.log(uv),65537)
        density=np.exp(-epsilon*np.exp(self.logp));cdf=np.r_[0,np.cumsum((density[1:]+density[:-1])/2)]
        self.cdf=cdf/cdf[-1]
    def sample(self,rng,shape):return np.exp(np.interp(rng.random(shape),self.cdf,self.logp))

def cartan_terms(model):
    b=[];g=[]
    for mon,c in model['currents'][2].items():
        if len(mon)==1 and mon[0][0]=='s':b.append((mon[0][1],c))
        elif len(mon)==2 and {x[0] for x in mon}=={'p','q'}:g.append((mon[0][1],c))
        else:raise ValueError('Unexpected Cartan term')
    return b,g

def one_experiment(model,annulus,width,draws,seed,z,w,method):
    rng=np.random.default_rng(seed);b,g=cartan_terms(model);total=np.zeros(draws,complex);begin=time.perf_counter();L=annulus.lognorm;delta=z-w;r=abs(delta)
    for sid,coefficient in b+g:
        p=annulus.sample(rng,(draws,width))
        if method=='literal_conditional':
            theta=rng.uniform(0,2*np.pi,p.shape);mom=p*np.exp(1j*theta)
            difference=2*np.real(mom*delta)
            if (sid,coefficient) in b:value=-2*L*np.mean(mom**2*np.cos(difference),axis=1)
            else:
                summation=2*np.real(mom*(z+w))
                cpp=-2j*L*np.mean(mom*np.cos(summation),axis=1)
                cpq=-2*L*np.mean(mom*np.sin(difference),axis=1)
                value=cpp**2-cpq**2
        elif method=='angular_u_statistic':
            if (sid,coefficient) in b:value=2*L*np.mean(p**2*jv(2,2*r*p),axis=1)*np.exp(-2j*np.angle(delta))
            else:
                features=2*L*p*jv(1,2*r*p)*np.exp(-1j*np.angle(delta))
                value=-(np.sum(features,axis=1)**2-np.sum(features**2,axis=1))/(width*(width-1))
        else:raise ValueError(method)
        total+=coefficient**2*value
    return total*delta**2,time.perf_counter()-begin

def quadrature(model,annulus,z,w):
    begin=time.perf_counter();d=z-w;r=abs(d);b,g=cartan_terms(model)
    # All independent species have the same law. Sharing these deterministic
    # integrals is charged to both implementations, not just to the parent.
    i1,e1=quad(lambda p:2*r*jv(1,2*r*p)*np.exp(-annulus.epsilon*p),annulus.ir,annulus.uv,epsabs=1e-11,limit=2000)
    i2,e2=quad(lambda p:2*r*r*p*jv(2,2*r*p)*np.exp(-annulus.epsilon*p),annulus.ir,annulus.uv,epsabs=1e-11,limit=2000)
    val=sum(c*c for _,c in b)*i2-sum(c*c for _,c in g)*i1*i1
    err=sum(abs(c*c) for _,c in b)*e2+sum(abs(c*c) for _,c in g)*(2*abs(i1)*e1+e1*e1)
    return val,time.perf_counter()-begin,float(err)

def main():
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);p.add_argument('--draws',type=int,default=1024);args=p.parse_args();out=Path(args.output);out.mkdir(parents=True,exist_ok=False)
    protocol={'widths':[32,128,512],'draws':args.draws,'seeds':[1709,1907,2111,2309],
        'ir':.001,'uv':80.,'epsilon':.1,'positions':[[1.3,.1],[.3,.05]],'confidence':'mean +/- 1.96 standard errors; descriptive for heavy-tailed finite-width estimates',
        'law':'original exponential-cutoff log-uniform annulus; iid angles; Gaussian amplitudes integrated exactly; boson phase integrated for this two-point task'}
    (out/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n');results={'protocol':protocol,'rows':[]};arrays={};models=physical_models()
    annulus=Annulus(protocol['ir'],protocol['uv'],protocol['epsilon']);z,w=complex(*protocol['positions'][0]),complex(*protocol['positions'][1])
    with progress_run('Same theory: finite Fourier cost','CPU literal conditional neural law versus independent-feature and quadrature repairs') as run:
        results['relay_connected']=run.wait_connected(timeout=10)
        results['quadrature']={}
        for name,model in models.items():
            val,t,err=quadrature(model,annulus,z,w)
            results['quadrature'][name]={'value':[val.real,val.imag],'seconds':t,'estimated_absolute_error':err,'physical_error':abs(val-1.5),'terms':[len(x) for x in cartan_terms(model)]}
        with run.task('Independent finite neural ensembles',total=2*2*3*4,unit='batches') as task:
            for method in ['literal_conditional','angular_u_statistic']:
                for width in protocol['widths']:
                    for seed in protocol['seeds']:
                        for name,model in models.items():
                            draws,seconds=one_experiment(model,annulus,width,args.draws,seed,z,w,method)
                            key=f'{name}_{method}_{width}_{seed}';arrays[key]=draws
                            reference=complex(*results['quadrature'][name]['value']);mean=np.mean(draws);se=np.std(draws.real,ddof=1)/np.sqrt(len(draws));sei=np.std(draws.imag,ddof=1)/np.sqrt(len(draws))
                            results['rows'].append({'model':name,'method':method,'width':width,'seed':seed,'seconds':seconds,'mean_real':mean.real,'mean_imag':mean.imag,'se_real':se,'se_imag':sei,'error_from_gaussian_reference':abs(mean-reference),'time_variance_product':seconds*np.var(draws.real,ddof=1)/len(draws),'effective_feature_draws':args.draws*width*(len(cartan_terms(model)[0])+len(cartan_terms(model)[1]))})
                            task.advance()
                            (out/'results.json').write_text(json.dumps(results,indent=2)+'\n')
    results['relay_flush_ok']=run.flush_ok;np.savez_compressed(out/'arrays.npz',**arrays);(out/'results.json').write_text(json.dumps(results,indent=2)+'\n')

if __name__=='__main__':main()
