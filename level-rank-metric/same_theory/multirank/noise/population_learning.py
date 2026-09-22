"""Three shared neural-amplitude parameters learned from finite radial ensembles.

Training forward means use sampled frequencies, retaining repeated-feature
terms. Exact integration is confined to labels, pilot uncertainty and final
independent validation. This is explicitly the conditional estimator, not raw
unintegrated neural Monte Carlo and not covariance-preserving parameterization.
"""
import argparse,hashlib,json,sys,time
from pathlib import Path
import numpy as np
from scipy.special import jv
from scipy.optimize import least_squares
from hermitian import Law
from coefficients import POSITIONS
from sampling import cartan_radial_arrays
sys.path.insert(0,str(Path(__file__).resolve().parents[4]))
from direct_wzw_progress import progress_run

FRESH=[(1.17+.21j,.73-.13j),(.97+.17j,.16-.08j),
       (POSITIONS[0][0]+.37-.22j,POSITIONS[0][1]+.37-.22j),
       (POSITIONS[1][0]*np.exp(.43j),POSITIONS[1][1]*np.exp(.43j))]


def basis(p):
    x=p/(1+p)
    return np.stack([x,x*x,np.exp(-.5*np.log(p)**2)])


def scalar_and_target(law,name,positions,order=28):
    ng,b=(1,2.5) if name=='A' else (9,10.5);p,w=law.quadrature(order);scalars=[];targets=[]
    for z,x,*rest in positions:
        d=z-x
        scalar=b*2*d*d*np.exp(-2j*np.angle(d))*np.sum(w*p*p*jv(2,2*abs(d)*p))
        f,t=cartan_radial_arrays(p,law,0.,z,x);mf=(w/law.L(0.))@f
        scalars.append(scalar);targets.append(scalar-ng*d*d*mf*mf)
    return np.array(scalars),np.array(targets)


class SampledForward:
    def __init__(self,law,name,alpha,m,S,positions,seed):
        self.law,self.name,self.alpha,self.m,self.S=law,name,alpha,m,S
        self.ng=1 if name=='A' else 9;self.positions=positions
        rng=np.random.default_rng(seed);start=time.perf_counter()
        self.p=law.sample(rng,alpha,(S,self.ng,m));self.b=basis(self.p)
        self.f=[];self.t=[];self.d2=[]
        for z,w,*rest in positions:
            f,t=cartan_radial_arrays(self.p,law,alpha,z,w)
            self.f.append(f);self.t.append(t);self.d2.append((z-w)**2)
        self.scalar,self.target=scalar_and_target(law,name,positions)
        self.setup_seconds=time.perf_counter()-start

    def evaluate(self,theta,gradient=True):
        h2=np.exp(2*np.einsum('i,isgm->sgm',theta,self.b,optimize=False));h4=h2*h2
        values=[];jac=[]
        for scalar,f,t,d2 in zip(self.scalar,self.f,self.t,self.d2):
            fh=f*h2;th=t*h4;sf=fh.sum(axis=2)
            y=scalar+d2/self.m**2*np.sum(-sf*sf+(fh*fh).sum(axis=2)+th.sum(axis=2),axis=1)
            values.append(y)
            if gradient:
                row=[]
                for b in self.b:
                    df=2*b*fh;dt=4*b*th
                    dy=d2/self.m**2*np.sum(-2*sf*df.sum(axis=2)+(2*fh*df).sum(axis=2)+dt.sum(axis=2),axis=1)
                    row.append(dy.mean())
                jac.append(row)
        values=np.array(values).T
        return values,np.array(jac) if gradient else None


def exact_validation(law,name,alpha,m,theta,positions,order=28):
    ng=1 if name=='A' else 9;p,w=law.quadrature(order);prob=w*np.exp(2*alpha*np.log(p/law.p0)-law.logL(alpha))
    scalars,targets=scalar_and_target(law,name,positions,order=order);h2=np.exp(2*theta@basis(p));means=[];variance=[]
    for scalar,(z,x,*rest) in zip(scalars,positions):
        d=z-x;f,t=cartan_radial_arrays(p,law,alpha,z,x);f=f*h2;t=t*h2*h2
        mf=prob@f;mt=prob@t;df=f-mf;hh=(t-mt)/m-2*(1-1/m)*mf*df
        mean=scalar+ng*d*d*(-(1-1/m)*mf*mf+mt/m)
        v=ng*abs(d)**4*(prob@abs(hh)**2/m+2*(m-1)/m**3*(prob@abs(df)**2)**2)
        means.append(mean);variance.append(v)
    return np.array(means),np.array(variance),targets


def loss(mean,target):return float(np.sum(abs(mean-target)**2)/(2*len(target)))


def train(sample,start,steps=12,optimizer='trust-region'):
    theta=np.array(start,dtype=float);history=[]
    if optimizer=='trust-region':
        cached_theta=None;cached_residual=None;cached_jac=None
        def compute(x):
            nonlocal cached_theta,cached_residual,cached_jac
            if cached_theta is None or not np.array_equal(x,cached_theta):
                values,jac=sample.evaluate(x);mean=values.mean(axis=0);residual=mean-sample.target
                cached_theta=x.copy();cached_residual=np.r_[residual.real,residual.imag]/np.sqrt(8)
                cached_jac=np.concatenate([jac.real,jac.imag],axis=0)/np.sqrt(8)
                history.append(float(cached_residual@cached_residual))
            return cached_residual,cached_jac
        initial_loss=float(compute(theta)[0]@compute(theta)[0])
        solution=least_squares(lambda x:compute(x)[0],theta,jac=lambda x:compute(x)[1],
            bounds=(-.15,.15),method='trf',max_nfev=25,ftol=1e-9,xtol=1e-9,gtol=1e-9)
        final=float(solution.fun@solution.fun)
        assert final<=initial_loss+1e-12
        return solution.x,history,final,{'optimizer':'bounded trust-region least squares','nfev':solution.nfev,
            'status':solution.status,'initial_sampled_loss':initial_loss,'final_sampled_loss':final,'converged':bool(solution.success)}

    for step in range(steps):
        values,jac=sample.evaluate(theta);mean=values.mean(axis=0);residual=mean-sample.target
        J=np.concatenate([jac.real,jac.imag],axis=0);r=np.r_[residual.real,residual.imag]
        # Fixed damped Gauss-Newton metric, not ordinary Euclidean descent.
        update=np.linalg.solve(J.T@J+1e-4*np.eye(3),J.T@r)
        theta=np.clip(theta-.7*update,-.15,.15)
        history.append(loss(mean,sample.target))
    values,_=sample.evaluate(theta,False);return theta,history,loss(values.mean(axis=0),sample.target),{'optimizer':'projected damped Gauss-Newton','nfev':steps+1,'status':'fixed_steps'}


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--output',required=True);ap.add_argument('--repeats',type=int,default=12);ap.add_argument('--pilot-only',action='store_true');ap.add_argument('--optimizer',choices=['projected-gn','trust-region'],default='trust-region');ap.add_argument('--seed-base',type=int,default=2026093000);ap.add_argument('--legacy-seeds',action='store_true');args=ap.parse_args()
    out=Path(args.output);out.mkdir(parents=True,exist_ok=False);law=Law();m=128;alphas=[0.,.48,1.04];train_positions=[x[:2] for x in POSITIONS]
    protocol={'law':law.__dict__,'models':['A','B'],'alphas':alphas,'width':m,'training_networks_initial':512,
        'training_networks_maximum':2048,'pilot_networks':256,'pilot_RMS_SE_goal':.05,'validation_networks':2048,
        'repeats':args.repeats,'starts':{'canonical':[0.,0.,0.],'perturbed':[.08,-.06,.04]},
        'theta_bounds':[-.15,.15],'optimizer':args.optimizer,'optimizer_settings':('bounded trust-region least squares, max25evaluations, ftol=xtol=gtol=1e-9' if args.optimizer=='trust-region' else '12fixedsteps, rate0.7 damping1e-4'),
        'basis':['p/(1+p)','[p/(1+p)]^2','exp(-log(p)^2/2)'],
        'train_positions':[[[z.real,z.imag] for z in pos] for pos in train_positions],
        'fresh_positions':[[[z.real,z.imag] for z in pos] for pos in FRESH],
        'target':'own-regulator canonical Gaussian Cartan mean; alpha independent within each representation',
        'estimator':'finite-width radial conditional estimator retaining repeated features',
        'metric':'eight-real Cartan RMS, I8/8; differs from fullbank I104 normalization',
        'protocol_is_not_covariance_preserving':True,'seed_base':args.seed_base}
    text=json.dumps(protocol,indent=2)+'\n';(out/'protocol.json').write_text(text,encoding='utf-8');protocol_hash=hashlib.sha256(text.encode()).hexdigest()
    pilots=[];records=[];starts=protocol['starts'];t0=time.perf_counter()
    with progress_run('WZW shared radial amplitude learning','Finite-frequency population-law fitting and independent new-ensemble validation') as run:
        connected=run.wait_connected(timeout=10)
        with run.task('Measured independent variance pilots',total=6,unit='cells') as task:
            for name in ['A','B']:
                for alpha in alphas:
                    pilot=SampledForward(law,name,alpha,m,256,train_positions,protocol['seed_base']+len(pilots))
                    values,_=pilot.evaluate(np.zeros(3),False);empirical=float(np.sum(np.var(values,axis=0,ddof=1))/8)
                    mean,v,target=exact_validation(law,name,alpha,m,np.zeros(3),train_positions);exact=float(np.sum(v)/8)
                    need=int(np.ceil(max(empirical,exact)/.05**2));S=min(2048,max(512,int(2**np.ceil(np.log2(max(1,need))))))
                    pilots.append({'model':name,'alpha':alpha,'empirical_variance_trace_over8':empirical,'exact_variance_trace_over8':exact,
                        'selected_training_S':S,'required_S_for_goal':need,'cap_hit':bool(need>2048),'setup_seconds':pilot.setup_seconds});task.advance()
        (out/'pilots.json').write_text(json.dumps(pilots,indent=2)+'\n',encoding='utf-8')
        if not args.pilot_only:
            total=2*len(alphas)*len(starts)*args.repeats
            with run.task('Independent trained populations',total=total,unit='fits') as task:
                for name in ['A','B']:
                    for ai,alpha in enumerate(alphas):
                        S=next(x['selected_training_S'] for x in pilots if x['model']==name and x['alpha']==alpha)
                        for repeat in range(args.repeats):
                            # The two starting states share the same training ensemble.
                            seed=args.seed_base+(110 if args.legacy_seeds else 100)+(0 if name=='A' else 10000)+ai*1000+repeat
                            sample=SampledForward(law,name,alpha,m,S,train_positions,seed)
                            for start_name,initial in starts.items():
                                begin=time.perf_counter();cpu=time.process_time()
                                theta,history,train_loss,optimizer_info=train(sample,initial,optimizer=args.optimizer)
                                exact_mean,v,target=exact_validation(law,name,alpha,m,theta,FRESH)
                                initial_mean,iv,it=exact_validation(law,name,alpha,m,np.array(initial),FRESH)
                                canonical_mean,cv,ct=exact_validation(law,name,alpha,m,np.zeros(3),FRESH)
                                fresh=SampledForward(law,name,alpha,m,2048,FRESH,seed+100000+(0 if start_name=='canonical' else 1000000))
                                values,_=fresh.evaluate(theta,False);fresh_mean=values.mean(axis=0)
                                exact_SE2=float(v.sum()/8/2048);error2=loss(fresh_mean,exact_mean)
                                row={'model':name,'alpha':alpha,'repeat':repeat,'start':start_name,'training_seed':seed,
                                    'training_S':S,'validation_S':2048,'theta':theta.tolist(),'train_loss':train_loss,'optimizer_info':optimizer_info,
                                    'exact_fresh_loss':loss(exact_mean,target),'exact_initial_fresh_loss':loss(initial_mean,it),
                                    'exact_canonical_fresh_loss':loss(canonical_mean,ct),'empirical_fresh_loss':loss(fresh_mean,target),
                                    'fresh_mean_error_squared':error2,'exact_fresh_sampling_MSE':exact_SE2,
                                    'fresh_simultaneous_Chebyshev_radius':float(np.sqrt(exact_SE2/(.05/total))),
                                    'fresh_simultaneous_bound_pass':bool(error2<=exact_SE2/(.05/total)),
                                    'training_setup_seconds':sample.setup_seconds,'training_setup_charged_seconds':sample.setup_seconds if start_name=='canonical' else 0.,'validation_setup_seconds':fresh.setup_seconds,
                                    'fit_and_validation_wall_seconds':time.perf_counter()-begin,'fit_and_validation_CPU_seconds':time.process_time()-cpu,
                                    'train_trace':history,'parameter_boundary':bool(np.any(abs(theta)>.149999))}
                                records.append(row)
                                np.savez_compressed(out/f'fit_{len(records)-1:03}.npz',theta=theta,exact_mean=exact_mean,
                                    exact_variance=v,target=target,fresh_sample_mean=fresh_mean,training_loss=history)
                                (out/'results.json').write_text(json.dumps({'protocol_sha256':protocol_hash,'pilots':pilots,'records':records,
                                    'relay_connected':connected},indent=2)+'\n',encoding='utf-8')
                                task.advance()
    result={'protocol_sha256':protocol_hash,'pilots':pilots,'records':records,'relay_connected':connected,'relay_flush_ok':run.flush_ok,
            'elapsed_seconds':time.perf_counter()-t0}
    (out/'results.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')


if __name__=='__main__':main()
