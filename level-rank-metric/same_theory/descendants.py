"""Vacuum current-word Gram form derived from the measured free-field OPE.

The reduction to an affine recursion is allowed only after polynomial closure
has passed. A perturbed nonclosing construction is refused, not projected onto
the desired algebra. No level label enters this evaluator.
"""
from functools import lru_cache
import numpy as np
from freefields import Wick,add,scale

class DerivedModes:
    def __init__(self,currents):
        self.currents=currents;self.count=len(currents);w=Wick()
        monomials=sorted(set().union(*(p.keys() for p in currents)))
        design=np.asarray([[p.get(m,0) for p in currents] for m in monomials])
        self.central=np.zeros((self.count,self.count),complex)
        self.bracket=np.zeros((self.count,self.count,self.count),complex)
        self.closure_residual=0.
        for a in range(self.count):
            for b in range(self.count):
                op=w.ope(currents[a],currents[b])
                central=op.get(2,{})
                if any(m for m in central):raise ValueError('Nonconstant double pole: not an affine module')
                self.central[a,b]=central.get((),0.)
                simple=op.get(1,{})
                target=np.asarray([simple.get(m,0) for m in monomials])
                coefficients=np.linalg.lstsq(design,target,rcond=None)[0]
                difference=add(simple,*(scale(p,-c) for p,c in zip(currents,coefficients)))
                residual=max((abs(c) for c in difference.values()),default=0.)
                self.closure_residual=max(self.closure_residual,residual)
                if residual>1e-9 or any(p>2 for p in op):raise ValueError('Current OPE does not close')
                coefficients[abs(coefficients)<1e-12]=0
                self.bracket[a,b]=coefficients

    @lru_cache(maxsize=1000000)
    def vacuum(self,word):
        if not word:return 1.+0j
        # Total grading is a necessary condition. Right nonnegative modes kill
        # the vacuum; left nonpositive modes kill its contragredient vacuum.
        if sum(m for a,m in word)!=0 or word[0][1]<=0 or word[-1][1]>=0:return 0j
        a,m=word[0];rest=word[1:];value=0j
        for j,(b,n) in enumerate(rest):
            prefix,suffix=rest[:j],rest[j+1:]
            if m+n==0:value+=m*self.central[a,b]*self.vacuum(prefix+suffix)
            for c,coefficient in enumerate(self.bracket[a,b]):
                if coefficient:value+=coefficient*self.vacuum(prefix+((c,m+n),)+suffix)
        return value

    def inner(self,bra,ket):
        return self.vacuum(tuple((a,-m) for a,m in reversed(bra))+tuple(ket))

    def gram(self,words):return np.asarray([[self.inner(a,b) for b in words] for a in words])

def words_at_grade(grade,count=3):
    # Ordered PBW words. Ordering by (mode,colour) fixes a COMMON physical basis.
    modes=[(a,-n) for n in range(grade,0,-1) for a in range(count)]
    result=[]
    def build(start,remaining,word):
        if remaining==0:result.append(tuple(word));return
        for j in range(start,len(modes)):
            a,m=modes[j]
            if -m<=remaining:build(j,remaining+m,word+[(a,m)])
    build(0,grade,[])
    return result

def highest_null_coefficients(words):
    # (Jx_-1+i Jy_-1)^4, represented in PBW by explicit noncommutative expansion.
    # J+ commutes with itself; reordering x/y produces Jz_-2 terms. Therefore
    # compute its overlaps using the un-reordered 16 current words directly.
    from itertools import product
    return [(tuple((a,-1) for a in choice),(1j)**sum(choice)) for choice in product([0,1],repeat=4)]

def null_checks(modes,words):
    terms=highest_null_coefficients(words)
    overlaps=np.asarray([sum(c*modes.inner(w,v) for v,c in terms) for w in words])
    norm=sum(c.conjugate()*d*modes.inner(w,v) for w,c in terms for v,d in terms)
    return {'norm_real':float(norm.real),'norm_imag':float(norm.imag),'max_overlap':float(np.max(abs(overlaps)))}
