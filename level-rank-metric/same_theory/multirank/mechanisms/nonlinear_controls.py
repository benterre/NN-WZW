"""Nonlinear amplitude-law symmetry versus nonlinear spatial kernel change."""
import argparse,json,math
from pathlib import Path
import numpy as np
from run_mechanisms import progress_run


def rotate(x,lam):
    r2=np.sum(x*x,axis=-1);c=np.cos(lam*r2);s=np.sin(lam*r2)
    return np.stack([x[...,0]*c-x[...,1]*s,x[...,0]*s+x[...,1]*c],axis=-1)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--output',required=True);ap.add_argument('--samples',type=int,default=262144);args=ap.parse_args()
    out=Path(args.output);out.mkdir(parents=True,exist_ok=False);S=args.samples;seed=20260922097
    result={'samples':S,'seed':seed,'distinction':'Parameter-map depth preserves whole law; a spatial pointwise nonlinear activation generally changes the joint kernel.'};arrays={}
    with progress_run('WZW nonlinear depth controls','Gaussian law-preserving parameter maps and a failed spatial-kernel match',close_timeout=10) as run:
        result['relay_connected']=run.wait_connected(timeout=10);rng=np.random.default_rng(seed)
        with run.task('Nonlinear controls',total=4,unit='settings') as task:
            x=rng.normal(size=(S,2));y=rotate(rotate(x,.2),.3)
            arrays['amplitude_before']=x[:4096];arrays['amplitude_after']=y[:4096]
            result['amplitude_parameter_control']={'layers':[.2,.3],'variance':np.mean(y*y,axis=0).tolist(),'fourth':np.mean(y**4,axis=0).tolist(),'fourth_exact':3.,'fourth_exact_standard_error':math.sqrt(96/S),'fourth_Chebyshev95_halfwidth':math.sqrt(20*96/S),'radius_max_error':float(np.max(abs(np.sum(x*x,axis=1)-np.sum(y*y,axis=1)))),'samplewise_map_change_rms':float(np.sqrt(np.mean((y-x)**2))),'composition_vs_single_rotation_max_error':float(np.max(abs(y-rotate(x,.5)))),'proof':'Gaussian radius and uniform independent angle; map keeps radius and rotates angle by a radius-dependent shift; the full parameter density is unchanged.'};task.advance()
            rows=[]
            for rho in [.2,.5,.8]:
                lam=.2;x=rng.normal(size=(S,2));y=rho*x+np.sqrt(1-rho*rho)*rng.normal(size=(S,2));xx=rotate(x,lam);yy=rotate(y,lam)
                value=np.sum(xx*yy,axis=1)/2;target=rho/(1+4*lam*lam*(1-rho*rho))**2
                second=.5*(1+rho*rho)+rho*rho/(1+16*lam*lam*(1-rho*rho))**3
                se=math.sqrt((second-target*target)/S);half=math.sqrt(20)*se;mean=float(value.mean())
                rows.append({'rho_original':rho,'lambda':lam,'kernel_exact':target,'kernel_sample':mean,'exact_standard_error':se,'Chebyshev95_interval':[mean-half,mean+half],'original_excluded_by_Chebyshev95':not mean-half<=rho<=mean+half,'marginal_variances':[float(np.mean(xx*xx)),float(np.mean(yy*yy))]});task.advance()
            result['spatial_activation_counterexamples']=rows
    result['relay_flush_ok']=run.flush_ok
    np.savez_compressed(out/'arrays.npz',**arrays)
    (out/'results.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8');print(json.dumps({'output':str(out),'relay_connected':result['relay_connected'],'relay_flush_ok':run.flush_ok}))


if __name__=='__main__':main()
