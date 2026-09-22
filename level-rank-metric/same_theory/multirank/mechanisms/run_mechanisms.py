"""CPU checks of spectral, width, depth and effective-interaction mechanisms.

Baseline readouts are read only. Exact formula checks, numerical integration,
literal random layers, and mathematical interval bounds are labelled separately.
"""
from __future__ import annotations
import argparse, hashlib, json, math, pickle, sys, time
from pathlib import Path
import numpy as np
from scipy.optimize import minimize_scalar, brentq
from scipy.special import jv

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[1] / 'alpha_finite_width'
ROOT = HERE.parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(BASE))
from direct_wzw_progress import progress_run
from alpha_law import Law
from coefficients import Engine, PATTERNS, POSITIONS
from physical import probe_scale


def dfact(n):
    return math.prod(range(1, n + 1, 2))


def scalar_moment(law, alpha, q, d=0):
    """One-feature moment E[(D^d phi)^(2q)], real unit direction."""
    angular = math.comb(2*q*d, q*d)/4**(q*d)
    phase = math.comb(2*q, q)/4**q
    c = 2**(2*q*(d+1))*dfact(2*q-1)*angular*phase*law.p0**(2*q*d)
    return c*np.exp((q-1)*law.logL(alpha)+law.logL(q*d-(q-1)*alpha))


def cumulants(moments):
    out = np.zeros(len(moments))
    for n in range(1, len(moments)):
        out[n] = moments[n]-sum(math.comb(n-1,j-1)*out[j]*moments[n-j] for j in range(1,n))
    return out


def spectral(law, out, run):
    rows=[]; p,w=law.quadrature(28); angles=2*np.pi*np.arange(1024)/1024
    with run.task('Positive spectral moments', total=12, unit='moment laws') as task:
        for d in range(4):
            for q in range(2,5):
                opt=minimize_scalar(lambda a:np.log(scalar_moment(law,a,q,d)),bounds=(d-2,d+2),method='bounded',options={'xatol':1e-12})
                checks=[]
                for a in [d-.7,d,d+.8]:
                    c=2**(2*q*(d+1))*dfact(2*q-1)*np.mean(np.cos(angles)**(2*q*d))*np.mean(np.cos(angles)**(2*q))
                    direct=c*np.exp((q-1)*law.logL(a))*np.sum(w*p**(2*q*d)*(p/law.p0)**(-2*a*(q-1)))
                    checks.append(abs(direct/scalar_moment(law,a,q,d)-1))
                rows.append(dict(d=d,q=q,numerical_minimum=float(opt.x),proved_global_minimum=d,max_integration_relative_error=max(checks)))
                task.advance()
    def k8(a):
        moments=np.array([1]+[0. if j%2 else scalar_moment(law,a,j//2) for j in range(1,9)])
        return cumulants(moments)[8]/law.L()**4
    roots=[]
    grid=np.linspace(-1,1,401)
    for a,b in zip(grid[:-1],grid[1:]):
        if k8(a)*k8(b)<0:roots.append(brentq(k8,a,b,xtol=1e-13))
    # A real projection of the complex ghost. Analytic Gaussian amplitude moments;
    # the radial and angular integrals are independent of the scalar phase proof.
    ghost=[]
    with run.task('Ghost position dependence',total=8,unit='observables') as task:
        for d in [0,1]:
            for z in [0j,.07+.02j,.4+.1j,1.1-.2j]:
                theta=angles[None,:]; u=2*p[:,None]*np.real(np.exp(1j*theta)*z)+d*np.pi/2
                phase=theta/2-np.pi/4
                v=2**(2*d+1)*p[:,None]**(2*d+1)*np.cos(theta)**(2*d)*(np.cos(phase)**2*np.cos(u)**2+np.sin(phase)**2*np.sin(u)**2)
                radial=np.mean(3*v**2,axis=1)
                def objective(a):return law.L(a)*np.sum(w*(p/law.p0)**(-2*a)*radial)
                opt=minimize_scalar(objective,bounds=(d-.8,d+1.5),method='bounded',options={'xatol':2e-10})
                ghost.append(dict(d=d,z=[z.real,z.imag],alpha=float(opt.x),fourth=float(opt.fun),half_power_prediction=d+.5))
                task.advance()
    return {'scalar':rows,'scalar_kappa8_at_alpha_zero_normalized':k8(0),'scalar_kappa8_zero_alphas':roots,'ghost_real_projection':ghost}


def designs(law, out, run):
    p,w=law.quadrature(36); A=1+(p/law.p0)**4
    def power(a):return law.L(a)*np.sum(w*A*(p/law.p0)**(-2*a))
    star=minimize_scalar(power,bounds=(-1,2),method='bounded',options={'xatol':1e-12})
    density0=np.ones_like(p)/law.L(0);density1=(p/law.p0)**2/law.L(1)
    def mixture(lam):return np.sum(w*A/((1-lam)*density0+lam*density1))
    mix=minimize_scalar(mixture,bounds=(0,1),method='bounded',options={'xatol':1e-12})
    lower=np.sum(w*np.sqrt(A))**2
    result=dict(task='E(phi_feature^4)/18 + E(D phi_feature^4)/108, p0=1',alpha=float(star.x),power_value=float(star.fun),mixture_lambda=float(mix.x),mixture_value=float(mix.fun),unrestricted_exact_variational_lower_bound=float(lower),power_gap=float(star.fun/lower-1),mixture_gap=float(mix.fun/lower-1))
    # Rigorous interval enclosure for the derivative of L_a integral A q^-2a.
    # mpmath interval transcendental arithmetic, not a floating quadrature error guess.
    import mpmath as mp
    mp.iv.dps=30
    lo=mp.iv.log(mp.iv.mpf(str(law.ir/law.p0)));hi=mp.iv.log(mp.iv.mpf(str(law.uv/law.p0)))
    eps=mp.iv.mpf(str(law.eps*law.p0))
    bracket=[math.floor((star.x-.002)*1000)/1000,math.ceil((star.x+.002)*1000)/1000]
    cert=[]; bins=8192
    with run.task('Interval derivative certificate',total=2,unit='endpoints') as task:
        for alpha in bracket:
            aa=mp.iv.mpf(str(alpha)); accum=[mp.iv.mpf(0) for _ in range(4)]
            for j in range(bins):
                left=lo+(hi-lo)*j/bins;right=lo+(hi-lo)*(j+1)/bins
                tt=mp.iv.mpf([left.a,right.b]);dt=(hi-lo)/bins
                e=mp.iv.exp(2*aa*tt-eps*mp.iv.exp(tt))
                f=(1+mp.iv.exp(4*tt))*mp.iv.exp(-2*aa*tt-eps*mp.iv.exp(tt))
                for i,value in enumerate([e,e*tt,f,f*tt]):accum[i]+=value*dt
            derivative=2*(accum[1]*accum[2]-accum[0]*accum[3])
            bounds=[float(derivative.a),float(derivative.b)]
            cert.append(dict(alpha=alpha,derivative_interval=bounds,bins=bins));task.advance()
    result['global_minimizer_interval_certificate']={'bracket':bracket,'endpoint_bounds':cert,'certified':cert[0]['derivative_interval'][1]<0<cert[1]['derivative_interval'][0],'proof':'Strict log convexity and opposite rigorously enclosed derivative signs; finite endpoint coercivity.'}
    alphas=np.linspace(-1,2,301);lams=np.linspace(0,1,301)
    np.savez_compressed(out/'design_arrays.npz',p=p,base_weight=w,optimal_density=np.sqrt(A)/np.sqrt(lower),power_density=(p/law.p0)**(2*star.x)/law.L(star.x),mixture_density=(1-mix.x)*density0+mix.x*density1,alphas=alphas,power_objective=[power(a) for a in alphas],lambdas=lams,mixture_objective=[mixture(x) for x in lams])
    return result


def width_drift(law,out,run,smoke=False):
    with (BASE/'results/exact_readout/radial_recipes.pkl').open('rb') as f:recipes=pickle.load(f)
    rows={};arrays={};positions=POSITIONS; basis={}
    with run.task('Withheld width predictions',total=2,unit='representations') as task:
        for name in ['A','B']:
            cache={}
            def jets(a,order=28):
                key=(float(a),order)
                if key not in cache:
                    p,w=law.quadrature(order);logs=np.log(p/law.p0)
                    tilted=w*np.exp(2*a*logs-law.logL(a))
                    first=2*np.sum(tilted*logs);second=4*(np.sum(tilted*logs**2)-np.sum(tilted*logs)**2)
                    result=[]
                    for z in positions:
                        radial={}
                        def one(signature):
                            if signature not in radial:
                                r,n,wave=signature;zz=sum(i*j for i,j in zip(wave,z));bkey=(order,tuple(z),n,wave)
                                if bkey not in basis:basis[bkey]=p**n*jv(n,2*p*abs(zz))*np.exp(-1j*n*np.angle(zz))
                                ww=w*np.exp((r-1)*(law.logL(a)-2*a*logs));d=(r-1)*(first-2*logs)
                                radial[signature]=np.array([np.sum(ww*basis[bkey]),np.sum(ww*basis[bkey]*d),np.sum(ww*basis[bkey]*(d*d+(r-1)*second))])
                            return radial[signature]
                        for pattern in PATTERNS:
                            value=np.zeros((3,8),complex)
                            for (power,factors),coef in recipes[name][pattern].items():
                                jet=np.array([float(coef[0])+1j*float(coef[1]),0j,0j])
                                for factor in factors:
                                    v=one(factor);jet=np.array([jet[0]*v[0],jet[1]*v[0]+jet[0]*v[1],jet[2]*v[0]+2*jet[1]*v[1]+jet[0]*v[2]])
                                value[:,power]+=jet
                            result.append(value*probe_scale(pattern,z[:len(pattern)]))
                    cache[key]=np.transpose(result,(1,0,2))
                return cache[key]
            def coefficients(a,order=28):return jets(a,order)[0]
            def leading_derivative(a):
                c,cp,cpp=jets(a);return 2*np.real(np.vdot(c[:,1],cp[:,1]))/104
            a0=brentq(leading_derivative,1.,1.09,xtol=2e-14)
            leading_value=float(np.sum(abs(coefficients(a0)[:,1])**2)/104)
            c,cp,cpp=jets(a0);curvature=2*np.real(np.vdot(cp[:,1],cp[:,1])+np.vdot(c[:,1],cpp[:,1]))/104
            cross_derivative=np.real(np.vdot(cp[:,1],c[:,2])+np.vdot(c[:,1],cp[:,2]))/104
            drift=-2*cross_derivative/curvature
            checks=[]
            for h in [.0005,.001]:
                vals=[coefficients(a0+j*h) for j in [-2,-1,0,1,2]]
                fd1=(vals[0]-8*vals[1]+8*vals[3]-vals[4])/(12*h)
                fd2=(-vals[0]+16*vals[1]-30*vals[2]+16*vals[3]-vals[4])/(12*h*h)
                cc=vals[2];curv=2*np.real(np.vdot(fd1[:,1],fd1[:,1])+np.vdot(cc[:,1],fd2[:,1]))/104
                cross=np.real(np.vdot(fd1[:,1],cc[:,2])+np.vdot(cc[:,1],fd1[:,2]))/104
                checks.append(dict(h=h,F0_second=curv,cross_derivative=cross,drift=-2*cross/curv))
            held=[]
            for m in ([512,8192] if smoke else [256,512,2048,8192,32768,131072]):
                powers=float(m)**(-np.arange(1,8))
                def loss(a):return float(np.sum(abs(coefficients(a)[:,1:]@powers)**2)/104)
                def derivative(a):
                    cc,cp,cpp=jets(a);return 2*np.real(np.vdot(cc[:,1:]@powers,cp[:,1:]@powers))/104
                actual=brentq(derivative,a0-.08,a0+.04,xtol=2e-14)
                predicted=a0+drift/m
                held.append(dict(width=m,predicted_alpha=predicted,reintegrated_alpha=float(actual),residual=float(actual-predicted),m2_residual=float(m*m*(actual-predicted)),error_at_optimum=float(np.sqrt(loss(actual)))))
            test_a=a0+.002;precision=float(np.max(abs(coefficients(test_a)-coefficients(test_a,36)))/max(1.,np.max(abs(coefficients(test_a,36)))))
            # Independent baseline Engine replay guards derivative-jet implementation.
            baseline=[]
            for z in positions:
                e=Engine(law,[test_a],z,28)
                for pattern in PATTERNS:
                    v,_=e.expression({'__radial__':recipes[name][pattern]})
                    baseline.append(np.pad(v[0],(0,8-v.shape[1]))*probe_scale(pattern,z[:len(pattern)]))
            replay=float(np.max(abs(coefficients(test_a)-np.asarray(baseline)))/max(1.,np.max(abs(np.asarray(baseline)))))
            rows[name]=dict(a0=a0,leading_norm=math.sqrt(leading_value),analytic_derivative_drift=drift,analytic_F0_second=curvature,derivative_checks=checks,withheld_widths=held,order28_vs36_relative_error=precision,independent_engine_relative_error=replay)
            arrays[name+'_alphas']=np.array([k[0] for k in cache if k[1]==28]);arrays[name+'_coefficients']=np.array([v[0] for k,v in cache.items() if k[1]==28]);arrays[name+'_derivative_jets']=np.array([v for k,v in cache.items() if k[1]==28]);task.advance()
    np.savez_compressed(out/'width_drift_arrays.npz',**arrays)
    return rows


def iid_sum_moments(law,alpha,m,maxn=8):
    raw=np.array([1.]+[0. if j%2 else scalar_moment(law,alpha,j//2) for j in range(1,maxn+1)])
    kap=cumulants(raw)
    for j in range(1,maxn+1):kap[j]*=m**(1-j/2)
    result=np.zeros(maxn+1);result[0]=1
    for n in range(1,maxn+1):result[n]=sum(math.comb(n-1,j-1)*kap[j]*result[n-j] for j in range(1,n+1))
    return result


def literal_pool(rng,law,alpha,m,batch,positions,hidden):
    """Actual Gaussian matrix layers replacing scalar and ghost amplitudes."""
    channels=[];refactor_error=0.
    for ghost in [False,True]:
        p=law.sample(rng,alpha,(batch,m));theta=rng.uniform(0,2*np.pi,(batch,m));W=p*np.exp(1j*theta)
        v=rng.uniform(0,2*np.pi,(batch,m));u=2*np.real(W[:,:,None]*np.asarray(positions)[None,None,:])
        dim=2*m if ghost else m
        if not hidden:amps=rng.normal(size=(batch,dim))
        else:
            amps=rng.normal(size=(batch,hidden[-1]))
            dims=[dim]+hidden
            for n in range(len(hidden)-1,-1,-1):
                mat=rng.normal(size=(batch,dims[n+1],dims[n]))
                amps=np.einsum('bij,bi->bj',mat,amps)/np.sqrt(dims[n+1])
        # A signed permutation plus its inverse is an exact graph-depth control.
        perm=np.arange(dim)[::-1];sign=np.where(np.arange(dim)%2,1.,-1.)
        middle=amps[:,perm]*sign;recovered=(middle*sign)[:,perm]
        refactor_error=max(refactor_error,float(np.max(abs(recovered-amps))))
        c=np.sqrt(law.L(alpha)/m)*(p/law.p0)**(-alpha)
        if not ghost:
            field=np.sum(2*c[:,:,None]*amps[:,:,None]*np.cos(u+v[:,:,None]),axis=1)
            derivative=np.sum(-2*c[:,:,None]*amps[:,:,None]*W[:,:,None]*np.sin(u+v[:,:,None]),axis=1)
            channels.extend([field,derivative])
        else:
            b=amps[:,:m];cc=amps[:,m:];scale=np.exp(-1j*np.pi/4)*c*np.sqrt(2*p)*np.exp(.5j*theta)
            gamma=np.sum(scale[:,:,None]*(b[:,:,None]*np.cos(u)+1j*cc[:,:,None]*np.sin(u)),axis=1)
            beta=np.sum(scale[:,:,None]*(cc[:,:,None]*np.cos(u)-1j*b[:,:,None]*np.sin(u)),axis=1)
            channels.extend([gamma,beta])
    return np.concatenate(channels,axis=1),refactor_error


def depth(law,out,run,smoke=False):
    seed=20260922071;S=2048 if smoke else 32768;m=16;positions=[0j,.19+.07j,.61-.11j]
    result=[];arrays={};batch=128
    with run.task('Literal random depth ensembles',total=3*S,unit='networks') as task:
        for D in [0,1,3]:
            rng=np.random.default_rng(seed+D);values=[];refactor=0.;start=time.process_time()
            for first in range(0,S,batch):
                x,error=literal_pool(rng,law,0.,m,min(batch,S-first),positions,[m]*D)
                values.append(x);refactor=max(refactor,error);task.advance(len(x))
            x=np.concatenate(values);arrays['depth_'+str(D)]=x
            chiral=x.T@x/S;hermitian=x.conj().T@x/S
            base=iid_sum_moments(law,0,m)
            factors={q:float(np.prod([1+2*j/m for j in range(q)]))**D for q in range(1,5)}
            v2=base[2];v4=base[4]*factors[2];v8=base[8]*factors[4]
            empirical=float(np.mean(x[:,0].real**4));se=math.sqrt((v8-v4*v4)/S)
            result.append(dict(D=D,m=m,hidden_widths=[m]*D,networks=S,scalar_second_exact=v2,scalar_fourth_exact=v4,scalar_fourth_measured=empirical,scalar_fourth_exact_standard_error=se,z=(empirical-v4)/se,added_scale_fourth=factors[2],function_refactorization_max_error=refactor,cpu_seconds=time.process_time()-start))
            arrays['chiral_'+str(D)]=chiral;arrays['hermitian_'+str(D)]=hermitian
    # Covariance differences get their own uncertainty, using independent runs.
    covchecks=[]
    for D in [1,3]:
        a=arrays['depth_0'];b=arrays['depth_'+str(D)]
        for conjugated in [False,True]:
            def products(x):return x[:,:,None]*(x[:,None,:].conj() if conjugated else x[:,None,:])
            aa=products(a);bb=products(b);delta=bb.mean(0)-aa.mean(0)
            var=aa.real.var(0,ddof=1)/S+bb.real.var(0,ddof=1)/S+aa.imag.var(0,ddof=1)/S+bb.imag.var(0,ddof=1)/S
            covchecks.append(dict(D=D,kind='Hermitian' if conjugated else 'chiral',normalized_rms_difference=float(np.sqrt(np.mean(abs(delta)**2/np.maximum(var,1e-30)))),max_component_standardized_difference=float(np.max(abs(delta)/np.sqrt(np.maximum(var,1e-30)))),statement='Descriptive standardization; exact covariance equality follows from E R=1, not a Gaussian simultaneous test.'))
    np.savez_compressed(out/'depth_arrays.npz',**arrays)
    return {'cells':result,'joint_covariance_checks':covchecks,'seed':seed,'sampling':'literal independent Gaussian matrix multiplications, not collapsed radius draws'}


def interactions(law,out,run):
    p,w=law.quadrature(36,step=.025);L=law.L();rows=[];arrays={}
    radii=np.r_[0,np.geomspace(.01,200,100)]
    for a in [0.,.5,1.04]:
        weight=law.L(a)*(p/law.p0)**(-2*a)
        kernel=2*np.array([np.sum(w*jv(0,2*p*r)) for r in radii])
        k4=np.array([12*law.L(a)*law.L(-a)+6*np.sum(w*weight*jv(0,4*p*r))-4*L*L-2*c*c for r,c in zip(radii,kernel)])
        arrays['scalar_cluster_'+str(a)]=k4
        rows.append(dict(alpha=a,cluster_limit_coefficient=12*law.L(a)*law.L(-a)-4*L*L,positive_lower_bound=8*L*L,last_integrated_coefficient=float(k4[-1]),integration_warning='Oscillatory endpoint uses order36 and momentum intervals at most0.025; analytic limit is the proved result.'))
    arrays['radii']=radii
    p,w=law.quadrature(36)
    def K(n,d):return 2*abs(d)**n/math.factorial(n-1)*np.sum(w*p**n*jv(n,2*abs(d)*p))
    def H(n,x,a):return law.L(a)*np.exp(-1j*n*np.angle(x))*np.sum(w*(p/law.p0)**(-2*a)*p**n*jv(n,2*abs(x)*p))
    def jj(z,t,a,m,parent=False):
        d=z-t;mult=9 if parent else 1;scalar=10.5 if parent else 2.5
        return (scalar*K(2,d)-mult*K(1,d)**2)/d**2+mult*(2*(H(2,2*(z+t),a)-H(2,2*d,a))+K(1,d)**2/d**2)/m
    translation=[];grams=[];inside=np.array([.17+.06j,.29-.12j,-.22+.19j,.41+.09j])
    with run.task('Unused positions and radial Gram conditions',total=6,unit='settings') as task:
        for a in [0.,.5,1.04]:
            for parent in [False,True]:
                m=256;z=.73+.18j;t=.21-.07j;shift=.38-.16j
                first=jj(z,t,a,m,parent);second=jj(z+shift,t+shift,a,m,parent)
                translation.append(dict(alpha=a,representation='B' if parent else 'A',width=m,complex_translation_defect=[(second-first).real,(second-first).imag]))
                gram=np.array([[jj(1/zi.conjugate(),zj,a,m,parent)/zi.conjugate()**2 for zj in inside] for zi in inside])
                continuum=np.array([[1.5/(1-zi.conjugate()*zj)**2 for zj in inside] for zi in inside])
                herm=(gram+gram.conj().T)/2
                grams.append(dict(alpha=a,representation='B' if parent else 'A',width=m,hermiticity_defect=float(np.linalg.norm(gram-gram.conj().T)),smallest_hermitian_part_eigenvalue=float(np.linalg.eigvalsh(herm)[0]),continuum_smallest_eigenvalue=float(np.linalg.eigvalsh(continuum)[0]),continuum_hermiticity_defect=float(np.linalg.norm(continuum-continuum.conj().T))))
                arrays['radial_gram_'+str(a)+('_B' if parent else '_A')]=gram;task.advance()
    # Auxiliary positivity is a different, direct squared-modulus identity.
    sample=np.load(out/'depth_arrays.npz')['depth_0'];aux=sample.conj().T@sample/len(sample)
    np.savez_compressed(out/'interaction_arrays.npz',**arrays)
    return {'scalar_cluster':rows,'ghost_composite_translation':translation,'canonical_physical_radial_gram':grams,'auxiliary_Hermitian_Gram_smallest_eigenvalue':float(np.linalg.eigvalsh(aux)[0])}


def plots(out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    result=json.loads((out/'results.json').read_text(encoding='utf-8'))
    fig,axes=plt.subplots(1,3,figsize=(14,4))
    for name,item in result['width_drift'].items():
        rows=item['withheld_widths'];m=np.array([r['width'] for r in rows]);a=np.array([r['reintegrated_alpha'] for r in rows]);pred=np.array([r['predicted_alpha'] for r in rows])
        axes[0].semilogx(m,a,'o-',label=name+' exact coefficient minimum');axes[0].semilogx(m,pred,'--',label=name+' predicted drift')
    axes[0].set(xlabel='Width m',ylabel='Selected alpha',title='Predicted finite-width drift');axes[0].legend(fontsize=7)
    a=np.load(out/'design_arrays.npz');axes[1].semilogx(a['p'],a['power_density'],label='best power');axes[1].semilogx(a['p'],a['mixture_density'],label='two-component mixture');axes[1].semilogx(a['p'],a['optimal_density'],'--',label='variational optimum');axes[1].set(xlabel='Momentum p',ylabel='Density relative to damped dp/p',title='Positive two-derivative task');axes[1].legend(fontsize=7)
    cells=result['depth']['cells'];axes[2].errorbar([r['D'] for r in cells],[r['scalar_fourth_measured'] for r in cells],yerr=[2*r['scalar_fourth_exact_standard_error'] for r in cells],fmt='o',label='literal matrix networks, 2 SE');axes[2].plot([r['D'] for r in cells],[r['scalar_fourth_exact'] for r in cells],'-',label='exact depth formula');axes[2].set(xlabel='Added random linear layers D',ylabel='Scalar fourth moment',title='Depth with fixed joint covariance');axes[2].legend(fontsize=7)
    fig.tight_layout();fig.savefig(out/'mechanisms.png',dpi=170);fig.savefig(out/'mechanisms.pdf');plt.close(fig)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output',required=True);parser.add_argument('--smoke',action='store_true');parser.add_argument('--sections',default='spectral,designs,width_drift,depth,interactions');args=parser.parse_args()
    out=Path(args.output);out.mkdir(parents=True,exist_ok=False)
    protocol={'law':Law().__dict__,'seed':20260922071,'smoke':args.smoke,'depth_width':16,'depth_ensembles':2048 if args.smoke else 32768,'depths':[0,1,3],'scope':'Mechanisms; literal baseline current readouts are unchanged. New positive density and random-depth families are separately labelled.','baseline_recipe_sha256':hashlib.sha256((BASE/'results/exact_readout/radial_recipes.pkl').read_bytes()).hexdigest()}
    (out/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n',encoding='utf-8')
    result={'protocol_sha256':hashlib.sha256((out/'protocol.json').read_bytes()).hexdigest()};law=Law()
    with progress_run('WZW architectural mechanisms','Exact spectral laws, held-out width drift, literal CPU depth and physical symmetry checks',close_timeout=10) as run:
        result['relay_connected']=run.wait_connected(timeout=10)
        for section in args.sections.split(','):
            started=time.perf_counter()
            result[section]=globals()[section](law,out,run,**({'smoke':args.smoke} if section in ['width_drift','depth'] else {}))
            result[section+'_seconds']=time.perf_counter()-started
            (out/'results.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    result['relay_flush_ok']=run.flush_ok
    (out/'results.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    if all(k in result for k in ['designs','width_drift','depth']):plots(out)
    print(json.dumps({'output':str(out),'sections':args.sections,'relay_connected':result['relay_connected'],'relay_flush_ok':run.flush_ok}))


if __name__=='__main__':main()
