"""Exact rational multirank Wakimoto readouts and finite-annulus sectors.

No GPU imports. Independent pool law and feature partitions are inherited
without pruning from the frozen alpha_finite_width implementation.
"""
from __future__ import annotations
import argparse, hashlib, json, pickle, sys, time
from pathlib import Path
from fractions import Fraction as F
from collections import defaultdict
from functools import lru_cache
from itertools import product
import numpy as np

HERE=Path(__file__).resolve().parent
BASE=HERE.parents[1]/'alpha_finite_width'
ROOT=HERE.parents[3]
sys.path.insert(0,str(BASE));sys.path.insert(0,str(ROOT))
from exact_readout import recursive, ExactWick, add, scale, compile_exact
from symbolic_degrees import ZERO,ONE,plus,times,multiply,moment_recipe,expression_recipe
from coefficients import Engine
from alpha_law import Law
from direct_wzw_progress import progress_run

CORE=[(2,1),(3,1),(2,2),(2,3),(3,2),(2,4),(4,2),(2,5),(5,2),(3,3),(2,6),(6,2),(3,4),(4,3)]
EXTENSION=[(2,7),(7,2),(2,8),(8,2),(4,4),(3,5),(5,3),(3,6),(6,3),(2,9),(9,2),(4,6),(6,4),(3,8),(8,3)]
POSITIONS=[(1.3+.1j,.8+.2j,.3+.05j,-.1+.1j),(1.55+.3j,.91-.1j,.42+.12j,-.13-.07j)]

def stable_hash(obj):return hashlib.sha256(repr(obj).encode('utf-8')).hexdigest()
def cp(poly):return {m:(v,F(0)) for m,v in poly.items()}
def recipe_add(*recipes):
    out={}
    for recipe in recipes:
        for key,value in recipe.items():out[key]=plus(out.get(key,ZERO),value)
    return {key:v for key,v in out.items() if v!=ZERO}
def recipe_scale(recipe,x):return {key:times(v,(x,F(0))) for key,v in recipe.items() if x}

@lru_cache(None)
def parent(r,level=1):
    start=time.perf_counter();m,t,l=recursive(r,level)
    return {'matrix':m,'stress':t,'lambdas':l,'compile_seconds':time.perf_counter()-start,
            'hash':stable_hash((m,t,l))}

def embedded_matrix(matrix,n,k,denominator=False):
    if denominator:return [[add(*(matrix[a*k+i][a*k+j] for a in range(n))) for j in range(k)] for i in range(k)]
    return [[add(*(matrix[i*k+a][j*k+a] for a in range(k))) for j in range(n)] for i in range(n)]

def matrix_sugawara(matrix,level,lambdas):
    r=len(matrix)
    if r==1:return {}
    trace=add(*(matrix[i][i] for i in range(r)))
    ExactWick.partial.cache_clear()
    wick=ExactWick(lambdas)
    squares=add(*(wick.normal(matrix[i][j],matrix[j][i]) for i in range(r) for j in range(r)))
    # Completeness uses Tr(t_a t_b)=delta_ab/2. Here matrix is traceless,
    # but retaining the trace subtraction also handles a gl(r) input safely.
    answer=scale(add(squares,scale(wick.normal(trace,trace),F(-1,r))),F(1,2*(level+r)))
    ExactWick.partial.cache_clear()
    return answer

def build_pair(n,k,stress=True):
    direct=parent(n,k);p=parent(n*k,1)
    em=embedded_matrix(p['matrix'],n,k);dm=embedded_matrix(p['matrix'],n,k,True)
    b={'matrix':em,'lambdas':p['lambdas'],'parent_hash':p['hash'],'denominator':dm}
    if stress:
        start=time.perf_counter();dt=matrix_sugawara(dm,n,p['lambdas'])
        st=matrix_sugawara(em,k,p['lambdas'])
        b.update(stress=add(p['stress'],scale(dt,-1)),stress_sugawara=st,stress_denominator=dt,
                 stress_seconds=time.perf_counter()-start)
        b['Q']=add(b['stress'],scale(st,-1))
    return {'A':direct,'B':b}

def cartan_vectors(n):
    hs=[]
    for i in range(n-1):
        h=[F(0)]*n;h[i]=F(1,2);h[i+1]=F(-1,2);hs.append(tuple(h))
    # Frozen dense direction reaches every simple-root direction; unnormalized
    # rational coordinates avoid introducing artificial algebraic roundoff.
    if n>2:hs.append(tuple(F(n-1-2*i,2) for i in range(n)))
    return hs

def generator_specs(n):
    specs={f'H{i}':{(j,j):x for j,x in enumerate(h) if x} for i,h in enumerate(cartan_vectors(n))}
    for i,j in sorted(set([(0,1),(max(0,n-2),n-1),(0,n-1)])):
        specs[f'X{i}_{j}']={(i,j):F(1,2),(j,i):F(1,2)}
        specs[f'E{i}_{j}']={(i,j):F(1)};specs[f'E{j}_{i}']={(j,i):F(1)}
    if n>2:
        specs['E1_2']={(1,2):F(1)};specs['E2_0']={(2,0):F(1)}
    return specs

def current(matrix,spec):return add(*(scale(matrix[j][i],c) for (i,j),c in spec.items()))
def cartan_components(r,level,h):
    """Coefficients of xi_i and independent g_ij=p_ij q_ij, exactly."""
    scalar=[]
    for i in range(r-1):
        q=r-i;w=(q-1)*h[i]-sum(h[i+1:]);lam=F(level+r,q*(q-1))
        scalar.append((w,lam))
    ghosts=[h[j]-h[i] for i in range(r) for j in range(i+1,r)]
    return scalar,ghosts

def cartan_cumulant(r,level,hs,indices):
    n=len(indices);comps=[cartan_components(r,level,h) for h in hs]
    scalar=F(0)
    if n%2==0:scalar=sum(product_tuple(comps[j][0][i][0] for j in indices)*comps[0][0][i][1]**(n//2) for i in range(r-1))
    ghost=sum(product_tuple(comps[j][1][i] for j in indices) for i in range(r*(r-1)//2))
    sm=moment_recipe(tuple(('s',0,j) for j in range(n)))
    gm=moment_recipe(tuple(sorted((kind,0,j) for j in range(n) for kind in ('p','q'))))
    if n==4:
        for i,j,a,b in [(0,1,2,3),(0,2,1,3),(0,3,1,2)]:
            sm=recipe_add(sm,recipe_scale(multiply(moment_recipe((('s',0,i),('s',0,j))),moment_recipe((('s',0,a),('s',0,b)))),F(-1)))
            gm=recipe_add(gm,recipe_scale(multiply(moment_recipe(tuple(sorted((kind,0,pos) for pos in (i,j) for kind in ('p','q')))),moment_recipe(tuple(sorted((kind,0,pos) for pos in (a,b) for kind in ('p','q'))))),F(-1)))
    return recipe_add(recipe_scale(sm,scalar),recipe_scale(gm,ghost))

def product_tuple(xs):
    v=F(1)
    for x in xs:v*=x
    return v

def remap(recipe,indices):
    out={}
    for (j,fs),c in recipe.items():
        factors=[]
        for r,n,wave in fs:
            new=[0]*4
            for pos,value in enumerate(wave):
                if value:new[indices[pos]]+=value
            if next((v for v in new if v),1)<0:
                new=[-v for v in new];c=times(c,(F((-1)**n),F(0)))
            factors.append((r,n,tuple(new)))
        key=(j,tuple(sorted(factors)));out[key]=plus(out.get(key,ZERO),c)
    return {key:c for key,c in out.items() if c!=ZERO}

def cartan_moment(r,level,hs,indices,connected=False):
    ans=cartan_cumulant(r,level,hs,indices)
    if len(indices)==4 and not connected:
        for i,j,a,b in [(0,1,2,3),(0,2,1,3),(0,3,1,2)]:
            p=remap(cartan_cumulant(r,level,hs,(indices[i],indices[j])),(i,j))
            q=remap(cartan_cumulant(r,level,hs,(indices[a],indices[b])),(a,b))
            ans=recipe_add(ans,multiply(p,q))
    return ans

def ope(wick,left,right):
    out=defaultdict(lambda:defaultdict(F))
    for a,c in left.items():
        if ExactWick.partial.cache_info().currsize>20000:ExactWick.partial.cache_clear()
        for b,d in right.items():
            if not any(wick.contraction(x,y)[0] for x in a for y in b):continue
            for aa,bb,p,v in wick.partial(a,b):
                for t in range(p):
                    for m,u in wick.taylor(aa,t):out[p-t][tuple(sorted(m+bb))]+=c*d*v*u
    return {p:{m:c for m,c in q.items() if c} for p,q in out.items() if any(q.values())}

def smatmul(a,b):
    out=defaultdict(F)
    for (i,j),x in a.items():
        for (j2,k),y in b.items():
            if j==j2:out[i,k]+=x*y
    return {ij:v for ij,v in out.items() if v}
def scomm(a,b):
    ab=smatmul(a,b);ba=smatmul(b,a)
    return {ij:ab.get(ij,F(0))-ba.get(ij,F(0)) for ij in set(ab)|set(ba) if ab.get(ij,F(0))!=ba.get(ij,F(0))}
def traceprod(a,b):return sum(x*b.get((j,i),F(0)) for (i,j),x in a.items())

def algebra_checks(n,k,pair):
    ExactWick.partial.cache_clear()
    specs=generator_specs(n);names=list(specs);tests=[]
    selected=[('H0','H0'),('H0','E0_1'),('E0_1','E1_0')]
    if n>2:selected.extend([('E0_1','E1_2'),('H'+str(n-2),'E1_2')])
    for rep,model in pair.items():
        wick=ExactWick(model['lambdas'])
        for a,b in selected:
            got=ope(wick,current(model['matrix'],specs[a]),current(model['matrix'],specs[b]))
            expected={1:current(model['matrix'],scomm(specs[a],specs[b])),2:{():F(k)*traceprod(specs[a],specs[b])}}
            expected={j:{m:c for m,c in p.items() if c} for j,p in expected.items() if any(p.values())}
            if got!=expected:raise AssertionError((n,k,rep,a,b,got,expected))
            tests.append([rep,a,b]);ExactWick.partial.cache_clear()
    # Mixed OPE checked with noncommuting choices inside each factor, whose
    # tensor embeddings nevertheless commute with one another.
    if k>1:
        b=pair['B'];w=ExactWick(b['lambdas']);ds=generator_specs(k)
        for pn,dn in [('H0','H0'),('E0_1','E1_0')]:
            got=ope(w,current(b['matrix'],specs[pn]),current(b['denominator'],ds[dn]))
            if got:raise AssertionError(('mixed',n,k,pn,dn,got))
            tests.append(['mixed',pn,dn]);ExactWick.partial.cache_clear()
    return tests

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--output',required=True);ap.add_argument('--pairs',default='all');ap.add_argument('--stress-max-parent',type=int,default=12);ap.add_argument('--root-max-parent',type=int,default=12);ap.add_argument('--resume',action='store_true');args=ap.parse_args()
    out=Path(args.output);out.mkdir(parents=True,exist_ok=args.resume)
    pairs=CORE+EXTENSION if args.pairs=='all' else [tuple(map(int,x.split(','))) for x in args.pairs.split(';')]
    registry=[];recipes={};arrays={};alpha=np.linspace(-1,2,61);width=np.array([64,256,1024,8192,65536]);law=Law();meta={'law':law.__dict__,'alphas':alpha.tolist(),'widths':width.tolist(),'positions':[[[z.real,z.imag] for z in p] for p in POSITIONS], 'metric':'Cartesian selected-component sectors; fixed generator Hilbert-Schmidt scales; no full-bank claim.'}
    if args.resume:
        registry=json.loads((out/'registry.json').read_text(encoding='utf-8'))
        with (out/'recipes.pkl').open('rb') as f:recipes=pickle.load(f)
        saved=np.load(out/'coefficients.npz');arrays={key:saved[key] for key in saved if key not in ['alpha','width']}
        completed={(x['N'],x['k']) for x in registry};pairs=[p for p in pairs if p not in completed]
    with progress_run('Multirank exact current atlas','Rational readouts, independent pool cumulants, and affine embedding checks') as run:
        meta['relay_connected']=run.wait_connected(timeout=10)
        with run.task('Ordered rank-level pairs',total=len(pairs),unit='pairs') as task:
            for n,k in pairs:
                start=time.perf_counter();label=f'N{n}_k{k}'
                if n*k>12:
                    from large_cartan import build_large_pair,embedding_checks,diagonal_parent
                    pair=build_large_pair(n,k);checks=embedding_checks(n,k,pair);parent_hash=diagonal_parent(n*k,1)['hash']
                else:
                    pair=build_pair(n,k,stress=n*k<=args.stress_max_parent);checks=algebra_checks(n,k,pair);parent_hash=parent(n*k,1)['hash']
                hs=cartan_vectors(n);bank={}
                pats=[('HH',(i,i),False) for i in range(len(hs))]
                pats += [('HHH',(0,min(1,len(hs)-1),len(hs)-1),False),('HHHH',(0,0,len(hs)-1,len(hs)-1),False),('connected_HHHH',(0,0,len(hs)-1,len(hs)-1),True)]
                if len(hs)>1:pats.append(('mixed_HH',(0,len(hs)-1),False))
                scopes={}
                for rep,model in pair.items():
                    r,level=(n,k) if rep=='A' else (n*k,1);hrep=hs if rep=='A' else [tuple(x for x in h for _ in range(k)) for h in hs]
                    bank[rep]={}
                    for ix,(kind,indices,conn) in enumerate(pats):bank[rep][f'{kind}_{ix}']=cartan_moment(r,level,hrep,indices,conn)
                    # Independent generic compiler check, including actual species names.
                    h0=current(model['matrix'],generator_specs(n)['H0'])
                    independent,_=expression_recipe(compile_exact([cp(h0),cp(h0)],model['lambdas']))
                    assert independent==bank[rep]['HH_0']
                    if rep=='B':
                        ac1={key:c for key,c in bank['A']['HH_0'].items() if key[0]==1};bc1={key:c for key,c in bank[rep]['HH_0'].items() if key[0]==1};assert recipe_scale(ac1,F(k*k))==bc1
                    scopes[rep]={'cartan_patterns':len(bank[rep]),'stress_constructed':'stress' in model,'stress_terms':len(model.get('stress',{}))}
                    if n*k<=args.root_max_parent:
                        gs=generator_specs(n);ops={name:cp(current(model['matrix'],spec)) for name,spec in gs.items()}
                        selected={'EF':('E0_1','E1_0'),'HEF':('H0','E0_1','E1_0'),'EFEF':('E0_1','E1_0','E0_1','E1_0')}
                        if n>2:selected['root_cycle']=('E0_1','E1_2','E2_0')
                        if 'stress' in model:
                            ops['T']=cp(model['stress']);selected.update(TT=('T','T'),TH=('T','H0'),TEF=('T','E0_1','E1_0'))
                        for key,pat in selected.items():bank[rep][key]=expression_recipe(compile_exact([ops[i] for i in pat],model['lambdas']))[0]
                    arr=[]
                    for positions in POSITIONS:
                        engine=Engine(law,alpha,positions,order=24);rows=[]
                        for key,recipe in bank[rep].items():
                            c,_=engine.expression({'__radial__':recipe});rows.append(np.pad(c,((0,0),(0,5-c.shape[1]))))
                        arr.append(np.stack(rows))
                    arrays[label+'_'+rep]=np.stack(arr)
                    scopes[rep]['sectors']={key:{'degrees':sorted(set(j for j,fs in recipe)),'integral_monomials':len(recipe)} for key,recipe in bank[rep].items()}
                entry={'N':n,'k':k,'Nk':n*k,'identity_control':k==1,'feature_pools_A':(n-1)*(n+2)//2,'feature_pools_B':(n*k-1)*(n*k+2)//2,'real_parameters_per_width_A':4*(n-1)*(n+2)//2,'real_parameters_per_width_B':4*(n*k-1)*(n*k+2)//2,'parent_hash':parent_hash,'readout_hashes':{rep:stable_hash((model['matrix'],model['lambdas'],model.get('stress'),model.get('stress_sugawara'))) for rep,model in pair.items()},'algebra_checks':checks,'scopes':scopes,'seconds':time.perf_counter()-start,'cartan_c1_factor':k*k}
                if 'Q' in pair['B']:entry['finite_lift']={'Q_terms':len(pair['B']['Q']),'coset_terms':len(pair['B']['stress']),'physical_sugawara_terms':len(pair['B']['stress_sugawara']),'construct_seconds':pair['B']['stress_seconds']}
                registry.append(entry);recipes[label]=bank
                with (out/'recipes.pkl').open('wb') as f:pickle.dump(recipes,f)
                (out/'registry.json').write_text(json.dumps(registry,indent=2)+'\n',encoding='utf-8');np.savez_compressed(out/'coefficients.npz',alpha=alpha,width=width,**arrays)
                ExactWick.partial.cache_clear()
                print(label,'seconds',round(entry['seconds'],3),'sectors',{rep:len(b) for rep,b in bank.items()},flush=True);task.advance()
    meta['relay_flush_ok']=run.flush_ok;meta['parent_cache']=parent.cache_info()._asdict();(out/'metadata.json').write_text(json.dumps(meta,indent=2)+'\n',encoding='utf-8')

if __name__=='__main__':main()
