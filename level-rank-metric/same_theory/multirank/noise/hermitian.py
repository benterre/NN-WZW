"""Conjugated finite-feature moments; no continuum contraction is substituted.

Fields are (kind, derivative_order, position_index, conjugated).  Scalar
phase, ghost amplitude pairing, radial compensation and angular harmonics
are integrated independently.  All finite feature-index partitions remain.
"""
from pathlib import Path
import sys
from collections import defaultdict
from functools import lru_cache
from itertools import product
from math import prod
import numpy as np
from scipy.special import jv

BASE=Path(__file__).resolve().parents[2]/'alpha_finite_width'
sys.path.insert(0,str(BASE))
from alpha_law import Law
from coefficients import even_partitions, falling


@lru_cache(None)
def amplitude(vectors):
    if not vectors:return 1.
    return sum(sum(a*b for a,b in zip(vectors[0],vectors[j]))*
               amplitude(vectors[1:j]+vectors[j+1:]) for j in range(1,len(vectors)))


@lru_cache(None)
def fourier(block,npos):
    n=len(block)
    if n%2:return ()
    scalar=block[0][0]=='s'; terms=defaultdict(complex)
    power=sum(d+(1 if scalar else .5) for k,d,i,c in block)
    angular=sum((-1 if c else 1)*(d+(1 if scalar else .5)) for k,d,i,c in block)
    assert power==int(power) and angular==int(angular)
    power,angular=int(power),int(angular)
    for signs in product((-1,1),repeat=n):
        if scalar and sum(signs):continue
        if scalar:
            coefficient=prod(range(1,n,2))
            for (k,d,i,conj),s in zip(block,signs):
                c=-1j*(1j*(-s if conj else s))**(d+1)
                coefficient*=c.conjugate() if conj else c
        else:
            vectors=tuple(((-s if c else s)/2,-.5) if k=='p' else (-.5,-(-s if c else s)/2)
                          for (k,d,i,c),s in zip(block,signs))
            coefficient=amplitude(vectors)*2**(n//2)*(-1j)**(n//2-sum(c for k,d,i,c in block))
            if coefficient==0:continue
            for (k,d,i,conj),s in zip(block,signs):
                c=(1j*(-s if conj else s))**d
                coefficient*=c.conjugate() if conj else c
        wave=[0]*npos
        for (k,d,i,c),s in zip(block,signs):wave[i]+=s
        if next((x for x in wave if x),1)<0:
            wave=[-x for x in wave];coefficient*=(-1.)**angular
        terms[tuple(wave)]+=coefficient*(1j**angular)
    return tuple((power,angular,wave,c) for wave,c in terms.items() if c!=0)


class HermitianEngine:
    def __init__(self,law,alphas,positions,widths,order=28,integration_bounds=None):
        self.law=law;self.alphas=np.asarray(alphas);self.z=np.asarray(positions)
        self.widths=np.asarray(widths,dtype=float)
        integration_law=law if integration_bounds is None else Law(*integration_bounds,law.eps,law.p0)
        self.p,self.w=integration_law.quadrature(order);self.lp=np.log(self.p/law.p0)
        self.L=np.asarray([law.logL(a) for a in self.alphas])
        self.conditioning_probability=np.exp(np.asarray([integration_law.logL(a) for a in self.alphas])-self.L)
        self.radials={};self.blocks={};self.moments={}

    def radial(self,r,power,angular,wave):
        key=r,power,angular,wave
        if key not in self.radials:
            z=np.dot(wave,self.z)
            angular_part=jv(angular,2*abs(z)*self.p)*np.exp(-1j*angular*np.angle(z))
            if abs(z)==0 and angular!=0:value=np.zeros(len(self.alphas),complex)
            else:
                weights=self.w*self.p**power*np.exp((r-1)*self.L[:,None]-
                    2*(r-1)*self.alphas[:,None]*self.lp)
                value=(weights@angular_part)/self.conditioning_probability
            self.radials[key]=value
        return self.radials[key]

    def block(self,fields):
        fields=tuple(sorted(fields))
        if fields not in self.blocks:
            v=np.zeros(len(self.alphas),complex)
            for power,angular,wave,c in fourier(fields,len(self.z)):
                v+=c*self.radial(len(fields)//2,power,angular,wave)
            self.blocks[fields]=v
        return self.blocks[fields]

    def moment(self,fields):
        fields=tuple(sorted(fields))
        if fields not in self.moments:
            n=len(fields);out=np.zeros((len(self.alphas),len(self.widths)),complex)
            for partition in even_partitions(n):
                f=falling(n,len(partition))
                width_factor=np.polynomial.polynomial.polyval(1/self.widths,f)
                if not np.any(width_factor):continue
                value=np.ones(len(self.alphas),complex)
                for ix in partition:
                    value*=self.block(tuple(fields[i] for i in ix))
                    if not np.any(value):break
                out+=value[:,None]*width_factor
            self.moments[fields]=out
        return self.moments[fields]


class CartanMoments:
    """Exact four-current moments, exploiting independent Cartan summands."""
    def __init__(self,engine,scalar_square_sum,scalar_fourth_sum,ghost_count,ghost_fourth_sum=None):
        self.e=engine;self.s2=scalar_square_sum;self.s4=scalar_fourth_sum;self.ng=ghost_count
        self.g4=ghost_count if ghost_fourth_sum is None else ghost_fourth_sum
        self.cov={}

    def pool(self,items,kind):
        fs=[]
        for pos,conj in items:
            fs.extend([(k,0,pos,conj) for k in ('s',) if kind=='s'] if kind=='s'
                      else [(k,0,pos,conj) for k in ('p','q')])
        return self.e.moment(tuple(fs))

    def two(self,items):
        key=tuple(items)
        if key not in self.cov:self.cov[key]=self.s2*self.pool(key,'s')+self.ng*self.pool(key,'g')
        return self.cov[key]

    def four(self,items):
        pairs=[((0,1),(2,3)),((0,2),(1,3)),((0,3),(1,2))]
        result=self.s4*self.pool(items,'s')+self.g4*self.pool(items,'g')
        for a,b in pairs:
            ia=tuple(items[i] for i in a);ib=tuple(items[i] for i in b)
            result+=(self.two(ia)*self.two(ib)-self.s4*self.pool(ia,'s')*self.pool(ib,'s')-
                     self.g4*self.pool(ia,'g')*self.pool(ib,'g'))
        return result


def real_covariance(H,P):
    """H=E[(Z-mu)(Z-mu)^*], P=E[(Z-mu)(Z-mu)^T]."""
    return .5*np.block([[np.real(H+P),np.imag(P-H)],
                        [np.imag(P+H),np.real(H-P)]])
