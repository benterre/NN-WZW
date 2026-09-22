"""Exact large-parent reduction: all Cartans, no expanded off-diagonal claims."""
from functools import lru_cache
from fractions import Fraction as F
from atlas import add,scale,parent,cartan_components,generator_specs,smatmul,scomm,traceprod,stable_hash,ExactWick,ope
from exact_readout import field,mul

def cartan_poly(r,level,h):
    scalars,ghosts=cartan_components(r,level,h)
    terms=[scale(field('s',f'b{i}'),w) for i,(w,lam) in enumerate(scalars) if w]
    idx=0
    for i in range(r):
        for j in range(i+1,r):
            if ghosts[idx]:terms.append(scale(mul(field('p',f'g{i}_{j}'),field('q',f'g{i}_{j}')),ghosts[idx]))
            idx+=1
    return add(*terms)

@lru_cache(None)
def diagonal_parent(r,level=1):
    matrix=[[{} for _ in range(r)] for _ in range(r)]
    for i in range(r):matrix[i][i]=cartan_poly(r,level,tuple(F(i==j) for j in range(r)))
    lambdas={f'b{i}':F(level+r,(r-i)*(r-i-1)) for i in range(r-1)}
    return {'matrix':matrix,'lambdas':lambdas,'hash':stable_hash((matrix,lambdas)),'scope':'diagonal matrix only; off-diagonal entries deliberately absent'}

def build_large_pair(n,k):
    direct=diagonal_parent(n,k);p=diagonal_parent(n*k,1)
    matrix=[[{} for _ in range(n)] for _ in range(n)]
    for i in range(n):matrix[i][i]=add(*(p['matrix'][i*k+a][i*k+a] for a in range(k)))
    return {'A':direct,'B':{'matrix':matrix,'lambdas':p['lambdas'],'parent_hash':p['hash']}}

def embed(spec,n,k,denominator=False):
    if denominator:return {(a*k+i,a*k+j):v for (i,j),v in spec.items() for a in range(n)}
    return {(i*k+a,j*k+a):v for (i,j),v in spec.items() for a in range(k)}

def embedding_checks(n,k,pair):
    gs=generator_specs(n);ds=generator_specs(k);out=[]
    for a,b in [('H0','E0_1'),('E0_1','E1_0')]+([('E0_1','E1_2')] if n>2 else []):
        assert scomm(embed(gs[a],n,k),embed(gs[b],n,k))==embed(scomm(gs[a],gs[b]),n,k)
        assert traceprod(embed(gs[a],n,k),embed(gs[b],n,k))==k*traceprod(gs[a],gs[b]);out.append(['tensor_physical',a,b])
    for a,b in [('H0','H0'),('E0_1','E1_0')]:
        aa=embed(gs[a],n,k);bb=embed(ds[b],n,k,True);assert not scomm(aa,bb);assert traceprod(aa,bb)==0;out.append(['tensor_mixed',a,b])
    from atlas import current
    for rep,model in pair.items():
        h=current(model['matrix'],gs['H0']);w=ExactWick(model['lambdas']);assert ope(w,h,h)=={2:{():F(k,2)}};ExactWick.partial.cache_clear();out.append(['literal_Cartan',rep,'H0H0'])
    return out
