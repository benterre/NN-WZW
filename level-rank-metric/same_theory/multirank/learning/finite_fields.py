"""CPU finite Fourier fields with four covariance-preserving amplitude parameters.

All forward values are sums of sampled features followed by unchanged physical
polynomials. No exact correlator or Gaussian expectation enters the forward pass.
"""
from pathlib import Path
import sys
import numpy as np

BASE=Path(__file__).resolve().parents[2]/'alpha_finite_width'
sys.path.insert(0,str(BASE))
from alpha_law import Law
from coefficients import models_with_stress


def amplitude_basis(a):
    """An orthonormal odd basis under N(0,1), with at most linear growth."""
    c1=np.exp(-.5);c2=2*np.exp(-2.)
    v1=(1-np.exp(-2.))/2-c1*c1
    cov=(np.exp(-.5)-np.exp(-4.5))/2-c1*c2
    v2=(1-np.exp(-8.))/2-c2*c2-cov*cov/v1
    u1=np.sin(a)-c1*a
    u2=np.sin(2*a)-c2*a-cov/v1*u1
    return np.stack([a,u1/np.sqrt(v1),u2/np.sqrt(v2)])


def generate(model,law,alphas,m,S,z,rng):
    """Sample independent species and retain three amplitude feature channels."""
    z=np.asarray(z);needed={f for op in [*model['currents'],model['stress']] for mon in op for f in mon}
    jets={}
    for kind,sid in model['fields']:
        alpha=alphas[0 if kind=='s' else 1]
        p=law.sample(rng,alpha,(S,m));theta=rng.uniform(0,2*np.pi,(S,m));W=p*np.exp(1j*theta)
        compensation=np.exp(.5*law.logL(alpha)-alpha*np.log(p/law.p0))/np.sqrt(m)
        order=max(d for k,s,d in needed if s==sid)
        if kind=='s':
            aa=amplitude_basis(rng.normal(size=(S,m)));phase=rng.uniform(0,2*np.pi,(S,m))
            for d in range(order+1):
                jets[('s',sid,d)]=np.stack([np.sum(aa*(-2j*compensation*W**(d+1)*np.cos(2*np.real(W*x)+phase+(d+1)*np.pi/2))[None],axis=-1) for x in z],axis=-1)
        else:
            bb=amplitude_basis(rng.normal(size=(S,m)));cc=amplitude_basis(rng.normal(size=(S,m)))
            pref=-np.exp(-1j*np.pi/4)*compensation*np.sqrt(2*p)*np.exp(.5j*theta)
            for d in range(order+1):
                pp=[];qq=[]
                for x in z:
                    phase=2*np.real(W*x)+d*np.pi/2;cos=np.cos(phase);sin=np.sin(phase);factor=pref*W**d
                    pp.append(np.sum(factor[None]*(cc*cos[None]-1j*bb*sin[None]),axis=-1))
                    qq.append(np.sum(factor[None]*(bb*cos[None]+1j*cc*sin[None]),axis=-1))
                jets[('p',sid,d)]=np.stack(pp,axis=-1);jets[('q',sid,d)]=np.stack(qq,axis=-1)
    return jets


def fields(jets,parameters):
    values={};derivatives={};parameters=np.asarray(parameters)
    for key,basis in jets.items():
        offset=0 if key[0]=='s' else 2;theta=parameters[offset:offset+2];norm=np.sqrt(1+theta@theta)
        value=(basis[0]+np.einsum('a,asz->sz',theta,basis[1:]))/norm
        deriv=np.zeros((*value.shape,4),complex)
        for j in range(2):deriv[...,offset+j]=basis[j+1]/norm-value*theta[j]/norm**2
        values[key]=value;derivatives[key]=deriv
    return values,derivatives


def forward(model,jets,parameters):
    """Return all three current and full coset stress outputs and derivatives."""
    values,derivatives=fields(jets,parameters);shape=next(iter(values.values())).shape
    cache={(): (np.ones(shape,complex),np.zeros((*shape,4),complex))}
    def monomial(mon):
        if mon not in cache:
            val,der=monomial(mon[:-1]);f=mon[-1]
            cache[mon]=(val*values[f],der*values[f][...,None]+val[...,None]*derivatives[f])
        return cache[mon]
    output=[];jac=[]
    for op in [*model['currents'],model['stress']]:
        y=np.zeros(shape,complex);j=np.zeros((*shape,4),complex)
        for mon,c in op.items():
            v,d=monomial(mon);y+=c*v;j+=c*d
        output.append(y);jac.append(j)
    result=np.stack(output,axis=-1),np.stack(jac,axis=-2)
    cache.clear()  # Break the large recursive closure cache before cyclic GC.
    return result


def responses(model,jets,theta):
    """Fixed current/stress outputs; each coordinate keeps its absolute scale."""
    return forward(model,jets,theta)
