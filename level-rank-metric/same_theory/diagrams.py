"""Compile literal cross-Wick diagrams for non-holomorphic regulated kernels.

Compilation depends on current coefficients, not group labels. Charge pruning
uses only elementary Gaussian independence and p/q pairing. No OPE closure is
assumed; changing contractions can therefore violate the current algebra.
"""
from collections import defaultdict
from functools import lru_cache
from itertools import product
from math import factorial
import numpy as np
from scipy.special import hyp2f1, jv
from freefields import Wick

def charge(mon):
    d=defaultdict(int)
    for kind,sid,order in mon:
        d[(kind if kind=='s' else 'g',sid)]+=1 if kind in ('p','s') else -1
    return tuple(sorted((k,(v%2 if k[0]=='s' else v)) for k,v in d.items() if (v%2 if k[0]=='s' else v)))

def opposite(c):return tuple((k,v if k[0]=='s' else -v) for k,v in c)

def combine(a,b):
    d=dict(a)
    for k,v in b:d[k]=d.get(k,0)+v
    return tuple(sorted((k,(v%2 if k[0]=='s' else v)) for k,v in d.items() if (v%2 if k[0]=='s' else v)))

def compile_diagrams(operators):
    wick=Wick();diagrams=defaultdict(complex);half=len(operators)//2
    def halves(ops,start):
        table=defaultdict(list)
        for choice in product(*(list(p.items()) for p in ops)):
            c=1.;ch=();fields=[]
            for j,(mon,coef) in enumerate(choice):
                c*=coef;ch=combine(ch,charge(mon))
                fields.extend((start+j,)+f for f in mon)
            table[ch].append((tuple(sorted(fields)),c))
        return table
    left,right=halves(operators[:half],0),halves(operators[half:],half)

    @lru_cache(maxsize=100000)
    def match(fields):
        if not fields:return (((),1.),)
        if len(fields)%2:return ()
        first=fields[0];acc=defaultdict(complex)
        for j in range(1,len(fields)):
            other=fields[j]
            if first[0]==other[0]:continue
            c,p=wick.contraction(first[1:],other[1:])
            if not c:continue
            group='s' if first[1]=='s' else 'g'
            edge=(group,first[2],first[0],other[0],p)
            for edges,value in match(fields[1:j]+fields[j+1:]):acc[tuple(sorted((edge,)+edges))]+=c*value
        return tuple(acc.items())
    combinations=0
    for ch,rows in left.items():
        for fields,c in rows:
            for other,d in right.get(opposite(ch),()):
                combinations+=1
                for edges,value in match(tuple(sorted(fields+other))):diagrams[edges]+=c*d*value
    ans={d:c for d,c in diagrams.items() if abs(c)>2e-11}
    return ans,{'compatible_terms':combinations,'diagrams':len(ans),'matching_cache':match.cache_info().currsize}

def abel_factor(order,radius,epsilon):
    """I_n/(2^(n-1)(n-1)!), with p in (0,infinity), e^(-epsilon*p)."""
    if epsilon==0:return np.ones_like(np.asarray(radius,dtype=float))
    a=epsilon/(2*np.asarray(radius))
    return factorial(2*order-1)/(2**(2*order-1)*factorial(order)*factorial(order-1)) * hyp2f1(order,.5,order+1,1/(1+a*a))/(1+a*a)**order

class Program:
    def __init__(self,diagrams,positions,fields):
        self.positions=np.asarray(positions,complex);self.fields=list(fields)
        self.edges=sorted({e for d in diagrams for e in d});index={e:i for i,e in enumerate(self.edges)}
        self.coefficients=np.asarray(list(diagrams.values()),complex)
        maxlen=max(map(len,diagrams),default=0)
        self.indices=np.full((len(diagrams),maxlen),len(self.edges),int)
        self.powers=np.zeros((len(diagrams),len(fields)),int)
        fmap={f:i for i,f in enumerate(fields)}
        for j,d in enumerate(diagrams):
            for k,e in enumerate(d):
                self.indices[j,k]=index[e];self.powers[j,fmap[e[:2]]]+=1
        self.base=np.asarray([(self.positions[i]-self.positions[j])**(-n) for kind,s,i,j,n in self.edges],complex)
        self.radii=np.asarray([abs(self.positions[i]-self.positions[j]) for kind,s,i,j,n in self.edges])
        self.orders=np.asarray([n for kind,s,i,j,n in self.edges])
        self._terms_cache={}

    def terms(self,epsilon=0.,edge_factors=None):
        if not hasattr(self,"_terms_cache"):self._terms_cache={}
        if edge_factors is None and epsilon in self._terms_cache:return self._terms_cache[epsilon]
        factors=np.ones(len(self.edges),complex) if edge_factors is None else np.asarray(edge_factors)
        if epsilon:
            for n in np.unique(self.orders):
                ids=self.orders==n;factors[ids]*=abel_factor(int(n),self.radii[ids],epsilon)
        values=np.r_[self.base*factors,1.+0j]
        answer=self.coefficients*np.prod(values[self.indices],axis=1)
        if edge_factors is None:self._terms_cache[epsilon]=answer
        return answer

    def evaluate(self,eta=None,epsilon=0.,edge_factors=None,jacobian=False):
        eta=np.zeros(len(self.fields)) if eta is None else np.asarray(eta)
        terms=self.terms(epsilon,edge_factors)*np.exp(self.powers@eta)
        value=terms.sum()
        return (value,terms@self.powers) if jacobian else value

    @property
    def bytes(self):
        return sum(a.nbytes for a in [self.coefficients,self.indices,self.powers,self.base,self.radii,self.orders])

def radial_factors(program,width,seed,ir,uv,epsilon):
    """Independent log-uniform radial features for each elementary species.

    Angles and amplitudes have been integrated. Products of these sample-mean
    kernels are NOT unbiased finite-width current estimators; that distinction
    is explicit in the experiment and report.
    """
    rng=np.random.default_rng(seed);out=np.ones(len(program.edges))
    for f in program.fields:
        p=np.exp(rng.uniform(np.log(ir),np.log(uv),width))
        for i,e in enumerate(program.edges):
            if e[:2]!=f:continue
            n=e[-1];x=2*program.radii[i]*p
            out[i]=np.mean(np.log(uv/ir)*x**n*jv(n,x)*np.exp(-epsilon*p))/(2**(n-1)*factorial(n-1))
    return out
