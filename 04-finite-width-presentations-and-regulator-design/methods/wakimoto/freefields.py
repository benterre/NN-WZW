"""CPU free-field polynomials, cross contractions and recursive Wakimoto fields.

No affine correlation formula is used by this module. Fields are normal ordered
in elementary p, q and Heisenberg variables. The recursive construction is
de Boer--Feher, hep-th/9611083, section 5.3 (levels shifted at every step).
"""
from __future__ import annotations
from collections import defaultdict
from functools import lru_cache
from itertools import product
from math import factorial, sqrt
import numpy as np

# A field is (kind, species, derivative order); a polynomial key is a sorted tuple.
def clean(p, tol=2e-12):
    return {m: complex(c) for m,c in p.items() if abs(c)>tol}

def add(*ps):
    out=defaultdict(complex)
    for p in ps:
        for m,c in p.items():out[m]+=c
    return clean(out)

def scale(p,c):return clean({m:c*v for m,v in p.items()})

def mul(*ps):
    out={():1.}
    for p in ps:
        acc=defaultdict(complex)
        for a,x in out.items():
            for b,y in p.items():acc[tuple(sorted(a+b))]+=x*y
        out=clean(acc)
    return out

def field(kind, species, derivative=0):return {((kind,species,derivative),):1.}

def derivative(p, order=1):
    for _ in range(order):
        out=defaultdict(complex)
        for mon,c in p.items():
            for j,(kind,species,d) in enumerate(mon):
                mm=list(mon);mm[j]=(kind,species,d+1)
                out[tuple(sorted(mm))]+=c
        p=clean(out)
    return p

def key(p):return tuple(sorted(p.items()))

class Wick:
    """Holomorphic Wick functional, not a positive measurement probability.

    Heisenberg s s = 1/z^2, p q = -1/z, q p = 1/z.
    scales changes actual elementary contractions, including their derivatives.
    """
    def __init__(self, scales=None):
        self.scales=scales or {};self._ope_cache={};self._moment_cache={}
        self.pair_terms=0

    def contraction(self,a,b):
        ka,sa,da=a;kb,sb,db=b
        if sa!=sb:return 0.,0
        if ka==kb=='s':base,power=1.,2
        elif (ka,kb)==('p','q'):base,power=-1.,1
        elif (ka,kb)==('q','p'):base,power=1.,1
        else:return 0.,0
        base*=self.scales.get((('s' if ka=='s' else 'g'),sa),1.)
        return base*(-1)**da*factorial(power+da+db-1)/factorial(power-1),power+da+db

    @lru_cache(maxsize=200000)
    def partial(self,left,right):
        """All bipartite matchings, with multiplicity, retaining unmatched fields."""
        if not left:return (((),right,0,1.),)
        first,tail=left[0],left[1:]
        acc=defaultdict(complex)
        for a,b,p,c in self.partial(tail,right):acc[((first,)+a,b,p)]+=c
        for j,other in enumerate(right):
            c,p=self.contraction(first,other)
            if not c:continue
            for a,b,p0,c0 in self.partial(tail,right[:j]+right[j+1:]):acc[(a,b,p+p0)]+=c*c0
        return tuple((a,b,p,c) for (a,b,p),c in acc.items())

    @staticmethod
    @lru_cache(maxsize=100000)
    def taylor(mon,order):
        if not mon:return (((),1.),) if order==0 else ()
        out=defaultdict(float)
        def visit(j,left,fields,coefficient):
            if j==len(mon):
                if left==0:out[tuple(sorted(fields))]+=coefficient
                return
            k,s,d=mon[j]
            for n in range(left+1):visit(j+1,left-n,fields+[(k,s,d+n)],coefficient/factorial(n))
        visit(0,order,[],1.)
        return tuple(out.items())

    def ope(self,left,right,regular=False):
        cachekey=(key(left),key(right),regular)
        if cachekey in self._ope_cache:return self._ope_cache[cachekey]
        out=defaultdict(lambda:defaultdict(complex))
        for a,ca in left.items():
            for b,cb in right.items():
                self.pair_terms+=1
                for aa,bb,p,c in self.partial(a,b):
                    for t in range(p+int(regular)):
                        for m,cm in self.taylor(aa,t):out[p-t][tuple(sorted(m+bb))]+=ca*cb*c*cm
        ans={p:clean(v) for p,v in out.items() if clean(v)}
        self._ope_cache[cachekey]=ans
        return ans

    def normal(self,a,b):return self.ope(a,b,True).get(0,{})

    def vacuum(self,p):return p.get((),0.)

    def moment(self,operators,positions):
        """Exact cross-Wick contraction. Charge pruning prevents n^4 term scans."""
        operators=tuple(operators);positions=tuple(positions)
        if not operators:return 1.+0j
        if len(operators)==1:return self.vacuum(operators[0])
        if len(operators)==2:
            total=0j;d=positions[0]-positions[1]
            for a,ca in operators[0].items():
                for b,cb in operators[1].items():
                    if len(a)!=len(b):continue
                    for aa,bb,p,c in self.partial(a,b):
                        if not aa and not bb:total+=ca*cb*c/d**p
            return total
        # Meromorphic partial fractions are exact when the selected first
        # insertion has positive weight termwise. Non-primary composites are
        # allowed. Bare dimension-zero q polynomials use direct Wick below.
        weights=[min((sum(d+(k!='q') for k,s,d in mon) for mon in op),default=0) for op in operators]
        if max(weights)>0:
            i=int(np.argmax(weights))
            if i:operators=(operators[i],)+operators[:i]+operators[i+1:];positions=(positions[i],)+positions[:i]+positions[i+1:]
            result=0j
            for j in range(1,len(operators)):
                for pole,p in self.ope(operators[0],operators[j]).items():
                    oo=(p,)+operators[1:j]+operators[j+1:]
                    zz=(positions[j],)+positions[1:j]+positions[j+1:]
                    result+=self.moment(oo,zz)/(positions[0]-positions[j])**pole
            return result
        # Only q polynomials remain; all their mutual contractions vanish.
        return np.prod([self.vacuum(p) for p in operators])

def recursive_wakimoto(n,level,offset=0):
    """Full sl(n) matrix, free stress tensor and field manifest.

    Each new independent s has unit positive holomorphic contraction, i.e.
    s=-i*dphi in the original negative dphi*dphi convention.
    """
    if n==1:return [[{}]],{},[]
    child,stress,manifest=recursive_wakimoto(n-1,level+1,offset+1)
    sid=f'b{offset}';xi=scale(field('s',sid),sqrt((level+n)/(n*(n-1))))
    pp=[field('p',f'g{offset}_{j+offset+1}') for j in range(n-1)]
    qq=[field('q',f'g{offset}_{j+offset+1}') for j in range(n-1)]
    pq=add(*(mul(p,q) for p,q in zip(pp,qq)))
    matrix=[[{} for _ in range(n)] for _ in range(n)]
    matrix[0][0]=add(scale(xi,n-1),scale(pq,-1))
    for i in range(n-1):
        matrix[0][i+1]=scale(pp[i],-1)
        matrix[i+1][0]=add(mul(qq[i],pq),*(mul(child[i][j],qq[j]) for j in range(n-1)),scale(mul(qq[i],xi),-n),scale(derivative(qq[i]),level))
        for j in range(n-1):matrix[i+1][j+1]=add(child[i][j],scale(xi,-1) if i==j else {},mul(qq[i],pp[j]))
    stress=add(stress,scale(mul(xi,xi),n*(n-1)/(2*(level+n))),scale(derivative(xi),n*(n-1)/(2*(level+n))),*(scale(mul(p,derivative(q)),-1) for p,q in zip(pp,qq)))
    manifest=manifest+[('s',sid)]+[('g',f'g{offset}_{j+offset+1}') for j in range(n-1)]
    return matrix,stress,manifest

def matrix_current(matrix,x):
    return add(*(scale(matrix[j][i],x[i,j]) for i in range(len(matrix)) for j in range(len(matrix)) if x[i,j]!=0))

def su_basis(n):
    out=[]
    for i in range(n):
        for j in range(i+1,n):
            a=np.zeros((n,n),complex);a[i,j]=a[j,i]=.5;out.append(a)
            a=np.zeros((n,n),complex);a[i,j]=-.5j;a[j,i]=.5j;out.append(a)
    for j in range(1,n):
        a=np.diag([1.]*j+[-float(j)]+[0.]*(n-j-1))/sqrt(2*j*(j+1));out.append(a)
    return out

def physical_models():
    # The fixed pi rotation matches e=beta, h=i*sqrt(10)*dphi+2*gamma*beta.
    t=su_basis(2);t=[t[0],-t[1],-t[2]]
    ma,ta,fa=recursive_wakimoto(2,3)
    mb,tb,fb=recursive_wakimoto(6,1)
    aa=[matrix_current(ma,x) for x in t]
    bb=[matrix_current(mb,np.kron(x,np.eye(3))) for x in t]
    denominator=[matrix_current(mb,np.kron(np.eye(2),x)) for x in su_basis(3)]
    return {'A':dict(currents=aa,stress=ta,fields=fa,matrix=ma),
            'B':dict(currents=bb,stress_parent=tb,denominator=denominator,fields=fb,matrix=mb)}
