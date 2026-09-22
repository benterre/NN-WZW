"""Deterministic quadrature reference; explicitly not neural training evidence."""
import argparse,json,time
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares
from population_learning import (Law,POSITIONS,FRESH,basis,scalar_and_target,
                                 exact_validation,cartan_radial_arrays,loss,progress_run)


class ExactForward:
    def __init__(self,law,name,alpha,m,positions,order=28):
        self.m=m;self.ng=1 if name=='A' else 9
        self.p,w=law.quadrature(order)
        self.prob=w*np.exp(2*alpha*np.log(self.p/law.p0)-law.logL(alpha))
        self.b=basis(self.p);self.scalar,self.target=scalar_and_target(law,name,positions,order)
        self.ft=[cartan_radial_arrays(self.p,law,alpha,z,x) for z,x,*rest in positions]
        self.d2=np.array([(z-x)**2 for z,x,*rest in positions])
    def evaluate(self,theta):
        h2=np.exp(2*theta@self.b);means=[];jac=[]
        for scalar,(f,t),d2 in zip(self.scalar,self.ft,self.d2):
            fh=f*h2;th=t*h2*h2;mf=self.prob@fh;mt=self.prob@th
            df=(2*self.b*fh)@self.prob;dt=(4*self.b*th)@self.prob
            means.append(scalar+self.ng*d2*(-(1-1/self.m)*mf**2+mt/self.m))
            jac.append(self.ng*d2*(-2*(1-1/self.m)*mf*df+dt/self.m))
        return np.array(means),np.array(jac)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--output',required=True);args=ap.parse_args()
    out=Path(args.output);out.mkdir(parents=True,exist_ok=False);start=time.perf_counter()
    law=Law();rows=[];max_gradient_error=0.;max_validation_error=0.
    with progress_run('WZW deterministic amplitude-family reference','Exact quadrature comparison; no finite-neural-forward claim') as run:
        connected=run.wait_connected(timeout=10)
        with run.task('Bounded deterministic reference fits',total=12,unit='fits') as task:
            for name in ['A','B']:
                for alpha in [0.,.48,1.04]:
                    forward=ExactForward(law,name,alpha,128,POSITIONS)
                    probe=np.array([.03,-.04,.02]);mu,jac=forward.evaluate(probe)
                    independent=exact_validation(law,name,alpha,128,probe,POSITIONS,order=36)[0]
                    max_validation_error=max(max_validation_error,float(np.max(abs(mu-independent))))
                    for i in range(3):
                        d=np.zeros(3);d[i]=1e-5
                        fd=(forward.evaluate(probe+d)[0]-forward.evaluate(probe-d)[0])/(2e-5)
                        max_gradient_error=max(max_gradient_error,float(np.max(abs(fd-jac[:,i]))))
                    for start_name,theta0 in [('canonical',[0.,0.,0.]),('perturbed',[.08,-.06,.04])]:
                        cache_theta=None;cache=None
                        def calculate(theta):
                            nonlocal cache_theta,cache
                            if cache_theta is None or not np.array_equal(theta,cache_theta):
                                mu,jac=forward.evaluate(theta);res=mu-forward.target
                                cache_theta=theta.copy();cache=(np.r_[res.real,res.imag]/np.sqrt(8),np.r_[jac.real,jac.imag]/np.sqrt(8))
                            return cache
                        initial,_=forward.evaluate(np.array(theta0))
                        fit=least_squares(lambda x:calculate(x)[0],theta0,jac=lambda x:calculate(x)[1],bounds=(-.15,.15),method='trf',
                                          max_nfev=100,ftol=1e-12,xtol=1e-12,gtol=1e-12)
                        mean,var,target=exact_validation(law,name,alpha,128,fit.x,FRESH,order=36)
                        initial_fresh=exact_validation(law,name,alpha,128,np.array(theta0),FRESH,order=36)[0]
                        rows.append({'model':name,'alpha':alpha,'start':start_name,'theta':fit.x.tolist(),
                            'initial_train_loss':loss(initial,forward.target),'final_train_loss':float(fit.fun@fit.fun),
                            'initial_fresh_loss':loss(initial_fresh,target),'final_fresh_loss':loss(mean,target),
                            'success':bool(fit.success),'status':fit.status,'nfev':fit.nfev,
                            'parameter_boundary':bool(np.any(abs(fit.x)>.149999))})
                        task.advance()
    result={'status':'deterministic finite-law quadrature reference, not sampled neural training',
        'law':law.__dict__,'width':128,'training_metric':'I8/8','training_positions':'same four as frozen population_learning_v2',
        'fresh_positions':'same four as frozen population_learning_v2','max_nfev':100,'tolerances':1e-12,
        'maximum_gradient_finite_difference_absolute_difference':max_gradient_error,
        'maximum_independent_quadrature36_mean_difference':max_validation_error,
        'records':rows,'relay_connected':connected,'relay_flush_ok':run.flush_ok,
        'elapsed_seconds':time.perf_counter()-start,'process_CPU_seconds_including_imports':time.process_time()}
    (out/'results.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')


if __name__=='__main__':main()
