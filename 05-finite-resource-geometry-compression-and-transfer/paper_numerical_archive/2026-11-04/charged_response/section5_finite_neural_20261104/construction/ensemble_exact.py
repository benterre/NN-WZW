"""Finite-L frequency-averaged charge6 amplitudes without MC/mean-kernel Wick.

For six empirical kernel factors use all203setpartitions. Each distinct-feature
block has an exact angular Bessel moment; only smooth radial quadrature remains.
No KZ data, probe fitting, whitening or new random law is introduced.
"""
from pathlib import Path
import json,itertools,math,hashlib
import numpy as np
from scipy.special import jv
from numpy.polynomial.legendre import leggauss
import finite_probe as F

ROOT=Path(__file__).resolve().parent

def partitions(items):
    if not items:
        yield []
        return
    first=items[0]
    for tail in partitions(items[1:]):
        yield [(first,)]+tail
        for i,block in enumerate(tail):
            yield tail[:i]+[(first,)+block]+tail[i+1:]

PARTITIONS=list(partitions(tuple(range(6))))
assert len(PARTITIONS)==203

class ExactMoments:
    def __init__(self,zs,y0=F.FROZEN_Y0,y1=F.FROZEN_Y1,n_radial=64):
        self.delta=(np.array([y0,y1])[:,None]-np.asarray(zs)[None,:]).ravel()
        self.lo=.2;self.hi=3.;self.eps=.3
        self.Z=(np.exp(-self.eps*self.lo)-np.exp(-self.eps*self.hi))/self.eps
        x,w=leggauss(n_radial);self.p=(x+1)/2*(self.hi-self.lo)+self.lo
        self.weights=w/2*(self.hi-self.lo)*np.exp(-self.eps*self.p)
        self.cache={};self.products={}
    def moment(self,types):
        types=tuple(sorted(types))
        if types in self.cache:return self.cache[types]
        r=len(types);signs=np.array(list(itertools.product([-1.,1.],repeat=r)))
        ds=signs@self.delta[np.array(types)]
        radius=abs(ds);phase=np.zeros(len(ds),complex)
        keep=radius>1e-14;phase[keep]=(ds[keep].conjugate()/radius[keep])**r
        bessel=jv(r,2*radius[:,None]*self.p[None,:])
        value=self.Z**(r-1)*np.sum(np.prod(signs,axis=1)*phase*(bessel@self.weights))
        self.cache[types]=value
        return value
    def product(self,types,L):
        types=tuple(types);key=(tuple(sorted(types)),L)
        if key in self.products:return self.products[key]
        total=0j
        for parts in PARTITIONS:
            b=len(parts)
            if b>L:continue
            falling=math.prod(range(L-b+1,L+1))
            term=falling/(L**6)
            for block in parts:term*=self.moment(tuple(types[i] for i in block))
            total+=term
        self.products[key]=total
        return total
    def response(self,L):
        result=np.zeros((2,2),complex)
        for col,(u,v,p3,p4) in enumerate(F.FROZEN_EXTERNAL_INDICES):
            channels=(u,v)+F.PAIRS[p3]+F.PAIRS[p4]
            positions={c:i for i,c in enumerate(channels)};insertion=[0,1,2,2,3,3]
            for ai,A in enumerate(F.PAIRS):
                types=[4*(0 if c in A else 1)+insertion[positions[c]] for c in range(6)]
                product=self.product(types,L)
                for mu,P in enumerate([F.PPLUS,F.PMINUS]):
                    result[mu,col]-=F.permutation_sign(channels)*P[ai,ai]*product
        return result

def run():
    spec=json.loads((ROOT/'CONSTRUCTION_FREEZE.json').read_text())
    assert hashlib.sha256((ROOT/'finite_probe.py').read_bytes()).hexdigest()==spec['source_sha256']
    zs=np.array([complex(*a) for a in spec['external_z']]);rows=[]
    low=ExactMoments(zs,n_radial=48);high=ExactMoments(zs,n_radial=80)
    for L in [1,2,4,8,16,32,64,256]:
        a,b=low.response(L),high.response(L);sv=np.linalg.svd(b,compute_uv=False)
        error=float(abs(a-b).max())
        assert error<1e-10*max(1.,abs(b).max())
        rows.append(dict(L=L,exact_finite_width_mean_real=b.real.tolist(),exact_finite_width_mean_imag=b.imag.tolist(),
                         singular_values=sv.tolist(),condition=float(sv[0]/sv[-1]),ratio=float(sv[-1]/sv[0]),
                         radial48vs80_max=error))
    # Independent first-moment formula check against angular/radial quadrature.
    moment=high.moment((0,));p,w=leggauss(48);p=(p+1)/2*2.8+.2;w=w/2*2.8*np.exp(-.3*p)/high.Z
    angles=np.arange(1024)*2*np.pi/1024;W=p[:,None]*np.exp(1j*angles)[None,:]
    empirical=2*high.Z*np.exp(1j*angles)[None,:]*np.sin(2*np.real(W*high.delta[0]))
    direct=np.sum(w*empirical.mean(axis=1));first_error=float(abs(moment-direct));assert first_error<1e-11
    # Highest six-factor moment has a separate deterministic 2D quadrature check.
    typ=(0,1,2,5,6,7);product=np.ones_like(W,dtype=complex)
    for t in typ:product*=2*high.Z*np.exp(1j*angles)[None,:]*np.sin(2*np.real(W*high.delta[t]))
    direct6=np.sum(w*product.mean(axis=1));six_error=float(abs(high.moment(typ)-direct6));assert six_error<1e-8*max(1.,abs(direct6))
    result={'scope':'Exactfinite-Lexpectationbysetpartitions;analyticangularintegration+radialquadrature. NotconditionalGaussianmean-kernelreplacement.',
            'set_partitions':len(PARTITIONS),'moment_cache_entries':len(high.cache),
            'one_factor_angular_check':first_error,'six_factor_angular_check':six_error,'rows':rows}
    (ROOT/'EXACT_ENSEMBLE_RESULTS.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))

if __name__=='__main__':run()
