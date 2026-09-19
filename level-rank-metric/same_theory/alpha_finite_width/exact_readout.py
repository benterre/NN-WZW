"""Exact rational arithmetic for the same full parent polynomial, with xi variables.

xi_i=sqrt(lambda_i)*s_i. Before this last substitution every coefficient is
rational. SU(3) generator completeness implements the very same denominator
sum of affine normal products; no quotient polynomial is substituted.
"""
from fractions import Fraction as F
from collections import defaultdict
from functools import lru_cache
from itertools import product
from math import factorial,sqrt,prod
import argparse,json,pickle,sys
from pathlib import Path
from coefficients import symmetry,combine,opposite,PATTERNS,models_with_stress
from run_maps import EXTRA
from symbolic_degrees import ZERO,ONE,plus,times,ascomplex,expression_recipe
sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
from direct_wzw_progress import progress_run


def add(*polys):
    out=defaultdict(F)
    for p in polys:
        for m,c in p.items():out[m]+=c
    return {m:c for m,c in out.items() if c}
def scale(p,c):return {m:c*v for m,v in p.items() if c*v}
def mul(*polys):
    out={():F(1)}
    for p in polys:
        acc=defaultdict(F)
        for a,c in out.items():
            for b,d in p.items():acc[tuple(sorted(a+b))]+=c*d
        out={m:c for m,c in acc.items() if c}
    return out
def field(k,s,d=0):return {((k,s,d),):F(1)}
def derivative(p):
    out=defaultdict(F)
    for mon,c in p.items():
        for i,(k,s,d) in enumerate(mon):
            m=list(mon);m[i]=(k,s,d+1);out[tuple(sorted(m))]+=c
    return dict(out)


def recursive(n,k,offset=0):
    if n==1:return [[{}]],{},{}
    child,stress,lambdas=recursive(n-1,k+1,offset+1);sid=f'b{offset}';lam=F(k+n,n*(n-1));lambdas[sid]=lam;x=field('s',sid)
    pp=[field('p',f'g{offset}_{j+offset+1}') for j in range(n-1)];qq=[field('q',f'g{offset}_{j+offset+1}') for j in range(n-1)]
    pq=add(*(mul(p,q) for p,q in zip(pp,qq)));matrix=[[{} for _ in range(n)] for _ in range(n)]
    matrix[0][0]=add(scale(x,n-1),scale(pq,-1))
    for i in range(n-1):
        matrix[0][i+1]=scale(pp[i],-1)
        matrix[i+1][0]=add(mul(qq[i],pq),*(mul(child[i][j],qq[j]) for j in range(n-1)),scale(mul(qq[i],x),-n),scale(derivative(qq[i]),k))
        for j in range(n-1):matrix[i+1][j+1]=add(child[i][j],scale(x,-1) if i==j else {},mul(qq[i],pp[j]))
    stress=add(stress,scale(add(mul(x,x),derivative(x)),1/(2*lam)),*(scale(mul(p,derivative(q)),-1) for p,q in zip(pp,qq)))
    return matrix,stress,lambdas


class ExactWick:
    def __init__(self,lambdas):self.lambdas=lambdas
    def contraction(self,a,b):
        k,s,d=a;l,t,e=b
        if s!=t:return F(0),0
        if k==l=='s':c,n=self.lambdas[s],2
        elif (k,l)==('p','q'):c,n=F(-1),1
        elif (k,l)==('q','p'):c,n=F(1),1
        else:return F(0),0
        return c*(-1)**d*F(factorial(n+d+e-1),factorial(n-1)),n+d+e
    @lru_cache(None)
    def partial(self,left,right):
        if not left:return (((),right,0,F(1)),)
        first,tail=left[0],left[1:];acc=defaultdict(F)
        for a,b,p,c in self.partial(tail,right):acc[((first,)+a,b,p)]+=c
        for i,other in enumerate(right):
            c,p=self.contraction(first,other)
            if c:
                for a,b,q,d in self.partial(tail,right[:i]+right[i+1:]):acc[(a,b,p+q)]+=c*d
        return tuple((a,b,p,c) for (a,b,p),c in acc.items() if c)
    @staticmethod
    @lru_cache(None)
    def taylor(mon,order):
        if not mon:return (((),F(1)),) if order==0 else ()
        out=defaultdict(F);k,s,d=mon[0]
        for i in range(order+1):
            for m,c in ExactWick.taylor(mon[1:],order-i):out[tuple(sorted(((k,s,d+i),)+m))]+=c/F(factorial(i))
        return tuple(out.items())
    def normal(self,left,right):
        out=defaultdict(F)
        for a,c in left.items():
            for b,d in right.items():
                for aa,bb,p,v in self.partial(a,b):
                    for m,w in self.taylor(aa,p):out[tuple(sorted(m+bb))]+=c*d*v*w
        return {m:c for m,c in out.items() if c}


def exact_models():
    models={}
    for name,n,k in [('A',2,3),('B',6,1)]:
        matrix,stress,lambdas=recursive(n,k);q=n//2
        real=[scale(add(*(add(matrix[q+i][i],matrix[i][q+i]) for i in range(q))),F(1,2)),
              scale(add(*(add(matrix[q+i][i],scale(matrix[i][q+i],-1)) for i in range(q))),F(1,2)),
              scale(add(*(add(matrix[q+i][q+i],scale(matrix[i][i],-1)) for i in range(q))),F(1,2))]
        currents=[{m:((F(0),c) if j==1 else (c,F(0))) for m,c in p.items()} for j,p in enumerate(real)]
        if name=='B':
            denom=[[add(matrix[i][j],matrix[3+i][3+j]) for j in range(3)] for i in range(3)]
            wick=ExactWick(lambdas)
            # sum_a :J_a J_a: = 1/2 sum_ij :D_ij D_ji: - 1/6 :(Tr D)^2:.
            trace=add(*(denom[i][i] for i in range(3)));assert not trace
            stress=add(stress,scale(add(*(wick.normal(denom[i][j],denom[j][i]) for i in range(3) for j in range(3))),F(-1,10)))
        models[name]={'currents':currents,'stress':{m:(c,F(0)) for m,c in stress.items()},'lambdas':lambdas}
    return models


def compile_exact(operators,lambdas):
    def halves(ops,offset):
        out=defaultdict(list)
        for choice in product(*(p.items() for p in ops)):
            fields=[];c=ONE;ch=()
            for i,(mon,coef) in enumerate(choice):
                c=times(c,coef);ch=combine(ch,symmetry(mon));fields.extend((sid,k,d,offset+i) for k,sid,d in mon)
            out[ch].append((fields,c))
        return out
    half=len(operators)//2;left=halves(operators[:half],0);right=halves(operators[half:],half);out={}
    for charge,ls in left.items():
        for f,c in ls:
            for g,d in right.get(opposite(charge),()):
                pools=defaultdict(list)
                for sid,k,der,pos in f+g:pools[(k=='s',sid)].append((k,der,pos))
                factor=F(1)
                for (scalar,sid),fields in pools.items():
                    if scalar:factor*=lambdas[sid]**(len(fields)//2)
                key=tuple(sorted(tuple(sorted(fields)) for fields in pools.values()))
                out[key]=plus(out.get(key,ZERO),times(times(c,d),(factor,F(0))))
    return {k:c for k,c in out.items() if c!=ZERO}


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--output',required=True);args=ap.parse_args();out=Path(args.output);out.mkdir(parents=True,exist_ok=False)
    exact=exact_models();legacy=models_with_stress();result={};recipes={}
    with progress_run('WZW rational readout verification','Exact full parent normal products and finite harmonic cancellation') as run:
        result['relay_connected']=run.wait_connected(timeout=10)
        for name,model in exact.items():
            comparison=[];recipes[name]={};rows=[];ops={**dict(enumerate(model['currents'])),'T':model['stress']}
            oldops={**dict(enumerate(legacy[name]['currents'])),'T':legacy[name]['stress']}
            for op,p in ops.items():
                mapped={m:ascomplex(c)*prod(sqrt(model['lambdas'][s]) for k,s,d in m if k=='s') for m,c in p.items()}
                maxerr=max(abs(mapped.get(m,0)-oldops[op].get(m,0)) for m in set(mapped)|set(oldops[op]))
                comparison.append({'operator':op,'exact_terms':len(mapped),'legacy_terms':len(oldops[op]),'max_abs_difference':maxerr})
                assert set(mapped)==set(oldops[op]) and maxerr<1e-11
            with run.task(f'{name} exact finite polynomials',total=len(PATTERNS+EXTRA),unit='patterns') as task:
                for pat in PATTERNS+EXTRA:
                    expr=compile_exact([ops[i] for i in pat],model['lambdas']);recipe,err=expression_recipe(expr);assert err==0
                    recipes[name][pat]=recipe;rows.append({'pattern':pat,'powers':sorted(set(j for j,fs in recipe)),'radial_products':len(recipe)})
                    task.advance()
            result[name]={'readout_comparison':comparison,'correlators':rows}
    result['relay_flush_ok']=run.flush_ok
    with (out/'radial_recipes.pkl').open('wb') as f:pickle.dump(recipes,f)
    (out/'radial_recipes.json').write_text(json.dumps({name:[{'pattern':pat,'terms':[{'power':j,'radial_integrals':fs,'coefficient_real':str(c[0]),'coefficient_imag':str(c[1])} for (j,fs),c in recipe.items()]} for pat,recipe in bank.items()] for name,bank in recipes.items()},indent=2)+'\n',encoding='utf-8')
    (out/'results.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')


if __name__=='__main__':main()
