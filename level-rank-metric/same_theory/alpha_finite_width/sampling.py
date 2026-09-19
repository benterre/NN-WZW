"""Actual finite neural draws and exact-expectation-preserving Cartan integration."""
from pathlib import Path
import sys,time
import numpy as np
from scipy.special import jv,j0,j1
from alpha_law import Law
from coefficients import models_with_stress, PATTERNS, POSITIONS, probe_scale


def raw_bank(model,law,alpha,m,S,rng,positions=POSITIONS):
    """Generate every active pool; evaluate full currents and full stress, including jets."""
    z=np.array(positions).ravel();jets={};t=time.perf_counter()
    ops=list(model['currents'])+[model['stress']]
    needed={f for op in ops for mon in op for f in mon}
    orders={sid:max(d for k,s,d in needed if s==sid) for kind,sid in model['fields']}
    for kind,sid in model['fields']:
        p=law.sample(rng,alpha,(S,m));theta=rng.uniform(0,2*np.pi,(S,m));W=p*np.exp(1j*theta)
        compensator=np.exp(.5*law.logL(alpha)-alpha*np.log(p/law.p0))/np.sqrt(m)
        if kind=='s':
            a=rng.normal(size=(S,m));phase=rng.uniform(0,2*np.pi,(S,m))
            for d in range(orders[sid]+1):
                arr=np.empty((S,len(z)),complex)
                for i,x in enumerate(z):arr[:,i]=np.sum(-2j*compensator*a*W**(d+1)*np.cos(2*np.real(W*x)+phase+(d+1)*np.pi/2),axis=1)
                jets[('s',sid,d)]=arr
        else:
            b=rng.normal(size=(S,m));c=rng.normal(size=(S,m));pref=-np.exp(-1j*np.pi/4)*compensator*np.sqrt(2*p)*np.exp(.5j*theta)
            for d in range(orders[sid]+1):
                pp=np.empty((S,len(z)),complex);qq=np.empty_like(pp)
                for i,x in enumerate(z):
                    phase=2*np.real(W*x)+d*np.pi/2;cos=np.cos(phase);sin=np.sin(phase);factor=pref*W**d
                    pp[:,i]=np.sum(factor*(c*cos-1j*b*sin),axis=1)
                    qq[:,i]=np.sum(factor*(b*cos+1j*c*sin),axis=1)
                jets[('p',sid,d)]=pp;jets[('q',sid,d)]=qq
    generation=time.perf_counter()-t;t=time.perf_counter();values=[]
    cache={():np.ones((S,len(z)),complex)}
    def monomial(mon):
        if mon not in cache:cache[mon]=monomial(mon[:-1])*jets[mon[-1]]
        return cache[mon]
    for op in ops:values.append(sum(c*monomial(mon) for mon,c in op.items()))
    values=np.array(values).reshape(4,S,len(positions),4);out=[]
    for pat in PATTERNS:
        for j,zz in enumerate(positions):
            out.append(np.prod([values[3 if k=='T' else k,:,j,i] for i,k in enumerate(pat)],axis=0)*probe_scale(pat,zz[:len(pat)]))
    return np.array(out).T,{'generation_and_derivatives':generation,'composite_and_observable':time.perf_counter()-t}


def bessel2(x):
    out=np.empty_like(x);small=abs(x)<.1
    out[small]=jv(2,x[small]);out[~small]=2*j1(x[~small])/x[~small]-j0(x[~small])
    return out


def cartan_radial_arrays(p,law,alpha,z,w):
    d=z-w;s=z+w;L=law.L(alpha);weight=(p/law.p0)**(-2*alpha)
    f=2*L*weight*p*j1(2*abs(d)*p)*np.exp(-1j*np.angle(d))
    t=2*L**2*weight**2*p**2*(bessel2(4*abs(s)*p)*np.exp(-2j*np.angle(s))-bessel2(4*abs(d)*p)*np.exp(-2j*np.angle(d)))
    return f,t


def conditional_cartan(name,law,alpha,m,S,rng,z,w):
    # Integrating the independent scalar pools exactly leaves the finite mean unchanged.
    count,b=(1,2.5) if name=='A' else (9,10.5);t0=time.perf_counter()
    p,wq=law.quadrature();d=z-w
    scalar=b*2*d*d*np.exp(-2j*np.angle(d))*np.sum(wq*p*p*jv(2,2*abs(d)*p))
    out=np.full(S,scalar,complex);generation=0.;evaluation=0.
    for _ in range(count):
        t0=time.perf_counter();p=law.sample(rng,alpha,(S,m));generation+=time.perf_counter()-t0
        t0=time.perf_counter();f,t=cartan_radial_arrays(p,law,alpha,z,w)
        out+=d*d*(-f.sum(axis=1)**2+(f*f).sum(axis=1)+t.sum(axis=1))/m**2
        evaluation+=time.perf_counter()-t0
    return out,{'generation':generation,'conditional_integration_and_composites':evaluation}


def cartan_noise(law,alpha,m,z,w):
    """Exact radial-estimator Hermitian variance via degree-two Hoeffding decomposition."""
    p,wq=law.quadrature(28);prob=wq*np.exp(2*alpha*np.log(p/law.p0)-law.logL(alpha))
    f,t=cartan_radial_arrays(p,law,alpha,z,w);mf=prob@f;mt=prob@t
    df=f-mf;h=(t-mt)/m-2*(1-1/m)*mf*df
    v=prob@abs(h)**2/m+2*(m-1)/m**3*(prob@abs(df)**2)**2
    pseudo=prob@(h*h)/m+2*(m-1)/m**3*(prob@(df*df))**2
    d2=(z-w)**2;v*=abs(d2)**2;pseudo*=d2*d2
    return {'mean_ghost':d2*(-(1-1/m)*mf*mf+mt/m),'variance_real':(v+pseudo.real)/2,
            'variance_imag':(v-pseudo.real)/2,'covariance_real_imag':pseudo.imag/2,'variance_complex':v}
