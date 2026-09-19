"""Exact feature-index combinatorics of the actual transported polynomials.

All coefficient integrals retain the finite endpoints. Gaussian-limit charge
pruning is NOT used. The only pruning is scalar sign symmetry and the ghost
(p,q)->(i*p,-i*q) symmetry (charge modulo four).
"""
from collections import defaultdict
from functools import lru_cache
from itertools import product, combinations
from math import factorial, prod
from pathlib import Path
import sys
import numpy as np
from scipy.special import jv
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from build_probes import models_with_stress, PATTERNS, POSITIONS
from physical import probe_scale


def symmetry(mon):
    counts=defaultdict(int)
    for kind,sid,d in mon:
        counts[(kind=='s',sid)]+=1 if kind!='q' else -1
    return tuple(sorted((k,v%(2 if k[0] else 4)) for k,v in counts.items() if v%(2 if k[0] else 4)))


def combine(a,b):
    c=dict(a)
    for k,v in b:c[k]=c.get(k,0)+v
    return tuple(sorted((k,v%(2 if k[0] else 4)) for k,v in c.items() if v%(2 if k[0] else 4)))


def opposite(a):return tuple((k,(-v)%(2 if k[0] else 4)) for k,v in a)


def compile_expression(operators):
    """Species-label-free products of finite species moments, without tolerance pruning."""
    def halves(ops,offset):
        out=defaultdict(list)
        for choice in product(*(p.items() for p in ops)):
            fields=[];c=1.;ch=()
            for i,(mon,coef) in enumerate(choice):
                c*=coef;ch=combine(ch,symmetry(mon))
                fields.extend((sid,kind,d,offset+i) for kind,sid,d in mon)
            out[ch].append((fields,c))
        return out
    half=len(operators)//2;left=halves(operators[:half],0);right=halves(operators[half:],half)
    out=defaultdict(complex);count=0
    for charge,ls in left.items():
        for f,c in ls:
            for g,d in right.get(opposite(charge),()):
                pools=defaultdict(list)
                for sid,kind,der,pos in f+g:pools[(kind=='s',sid)].append((kind,der,pos))
                key=tuple(sorted(tuple(sorted(v)) for v in pools.values()))
                out[key]+=c*d;count+=1
    # Only bitwise exact zeros are removed; floating cancellation is measured later.
    return {k:v for k,v in out.items() if v!=0},count


@lru_cache(None)
def even_partitions(n):
    def visit(indices):
        if not indices:return ((),)
        first=indices[0];tail=indices[1:];out=[]
        for count in range(1,len(indices),2):
            for rest in combinations(tail,count):
                block=(first,)+rest;remaining=tuple(i for i in tail if i not in rest)
                out.extend((block,)+p for p in visit(remaining))
        return tuple(out)
    return visit(tuple(range(n)))


@lru_cache(None)
def falling(n,b):
    # (m)_b / m^(n/2) = t^(n/2-b) prod_(j=0)^(b-1)(1-j*t).
    c=np.array([1.])
    for j in range(b):c=np.polynomial.polynomial.polymul(c,[1.,-j])
    return np.r_[np.zeros(n//2-b),c]


@lru_cache(None)
def feature_fourier(block):
    """Return angular harmonics before radial integration, including amplitude Wick."""
    n=len(block);r=n//2;scalar=block[0][0]=='s';terms=defaultdict(complex)
    if n%2:return ()
    for signs in product((-1,1),repeat=n):
        if scalar and sum(signs):continue
        if scalar:
            amplitude=prod(range(1,n,2))
            coeff=amplitude*prod(-1j*(1j*s)**(d+1) for (k,d,i),s in zip(block,signs))
            power=sum(d+1 for k,d,i in block)
        else:
            vectors=tuple(((s/2,-.5) if k=='p' else (-.5,-s/2)) for (k,d,i),s in zip(block,signs))
            @lru_cache(None)
            def gaussian(indices):
                if not indices:return 1.
                i=indices[0]
                return sum(sum(a*b for a,b in zip(vectors[i],vectors[j]))*gaussian(tuple(k for k in indices[1:] if k!=j)) for j in indices[1:])
            amplitude=gaussian(tuple(range(n)))
            if amplitude==0:continue
            coeff=(-2j)**r*amplitude*prod((1j*s)**d for (k,d,i),s in zip(block,signs))
            power=r+sum(d for k,d,i in block)
        wave=[0]*4
        for (_,_,i),s in zip(block,signs):wave[i]+=s
        # +/- waves combined analytically, so symmetry zeros are exact.
        if next((v for v in wave if v),1)<0:
            wave=[-v for v in wave];coeff*=(-1)**power
        terms[(power,tuple(wave))]+=coeff*1j**power
    return tuple((power,wave,c) for (power,wave),c in terms.items() if c!=0)


class Engine:
    def __init__(self, law, alphas, positions, order=20):
        self.law=law;self.alphas=np.asarray(alphas);self.positions=np.asarray(positions)
        self.p,self.w=law.quadrature(order);self.logs=np.log(self.p/law.p0)
        self.logL=np.array([law.logL(a) for a in self.alphas])
        self.blocks={};self.moments={};self.radials={}

    def radial(self,r,power,wave):
        key=(r,power,wave)
        if key not in self.radials:
            z=sum(s*x for s,x in zip(wave,self.positions));radius=abs(z)
            bessel=jv(power,2*self.p*radius)*np.exp(-1j*power*np.angle(z))
            if radius==0 and power>0:value=np.zeros(len(self.alphas),complex)
            else:
                weights=np.exp((r-1)*self.logL[:,None]-2*(r-1)*self.alphas[:,None]*self.logs)*self.w*self.p**power
                value=weights@bessel
            self.radials[key]=value
        return self.radials[key]

    def block(self,block):
        if block not in self.blocks:
            value=np.zeros(len(self.alphas),complex)
            for power,wave,c in feature_fourier(block):value+=c*self.radial(len(block)//2,power,wave)
            self.blocks[block]=value
        return self.blocks[block]

    def moment(self,fields):
        if fields not in self.moments:
            n=len(fields);out=np.zeros((len(self.alphas),max(1,n//2)),complex)
            for partition in even_partitions(n):
                value=np.ones(len(self.alphas),complex)
                for block in partition:
                    value*=self.block(tuple(fields[i] for i in block))
                    if not np.any(value):break
                f=falling(n,len(partition));out[:,:len(f)]+=value[:,None]*f
            self.moments[fields]=out
        return self.moments[fields]

    @staticmethod
    def polymul(a,b):
        out=np.zeros((len(a),a.shape[1]+b.shape[1]-1),complex)
        for i in range(a.shape[1]):out[:,i:i+b.shape[1]]+=a[:,i,None]*b
        return out

    def expression(self,expression):
        if '__radial__' in expression:
            recipe=expression['__radial__'];degree=max((j for j,fs in recipe),default=0)
            out=np.zeros((len(self.alphas),degree+1),complex);absolute=np.zeros_like(out.real)
            for (j,factors),c in recipe.items():
                value=np.full(len(self.alphas),float(c[0])+1j*float(c[1]),complex)
                for r,n,wave in factors:value*=self.radial(r,n,wave)
                out[:,j]+=value;absolute[:,j]+=abs(value)
            return out,absolute
        out=np.zeros((len(self.alphas),1),complex);absolute=np.zeros_like(out.real)
        for pools,c in expression.items():
            value=np.ones((len(self.alphas),1),complex)
            for pool in pools:value=self.polymul(value,self.moment(pool))
            if value.shape[1]>out.shape[1]:
                out=np.pad(out,((0,0),(0,value.shape[1]-out.shape[1])))
                absolute=np.pad(absolute,((0,0),(0,value.shape[1]-absolute.shape[1])))
            out[:,:value.shape[1]]+=c*value;absolute[:,:value.shape[1]]+=abs(c*value)
        return out,absolute
