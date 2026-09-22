"""Exact baseline coset stress moments without constructing the full parent matrix.

The recursive entry formula is identical to exact_readout.recursive. Only the
within-block entries needed by the denominator are constructed. No finite-law
charge sector is discarded and no Gaussian-limit simplification is used.
"""
from __future__ import annotations
import argparse, gc, hashlib, json, pickle, sys, time
from pathlib import Path
from functools import lru_cache
from fractions import Fraction as F
from collections import defaultdict
HERE=Path(__file__).resolve().parent
ATLAS=HERE.parents[1]
MULTIRANK=ATLAS.parent
ROOT=ATLAS.parents[3]
sys.path.insert(0,str(MULTIRANK/'algebra'))
sys.path.insert(0,str(ROOT))
from atlas import CORE, EXTENSION, matrix_sugawara, cp
from exact_readout import recursive, ExactWick, add, scale, mul, field, derivative, compile_exact
from symbolic_degrees import expression_recipe, moment_recipe, ZERO, plus
from coefficients import symmetry, opposite
from direct_wzw_progress import progress_run

class LazyParent:
    def __init__(self,r,level=1):
        self.r,self.level=r,level
        self.lambdas={f'b{i}':F(level+r,(r-i)*(r-i-1)) for i in range(r-1)}
    @lru_cache(None)
    def entry(self,i,j,o=0):
        r=self.r
        if o==r-1:return {}
        s=field('s',f'b{o}')
        def p(a,b):return field('p',f'g{a}_{b}')
        def q(a,b):return field('q',f'g{a}_{b}')
        if i==j==o:
            return add(scale(s,r-o-1),scale(add(*(mul(p(o,l),q(o,l)) for l in range(o+1,r))),-1))
        if i==o:return scale(p(o,j),-1)
        if j==o:
            pq=add(*(mul(p(o,l),q(o,l)) for l in range(o+1,r)))
            return add(mul(q(o,i),pq),*(mul(self.entry(i,l,o+1),q(o,l)) for l in range(o+1,r)),
                       scale(mul(q(o,i),s),-(r-o)),scale(derivative(q(o,i)),self.level+o))
        return add(self.entry(i,j,o+1),scale(s,-1) if i==j else {},mul(q(o,i),p(o,j)))
    def stress(self):
        scalar=[scale(add(mul(field('s',sid),field('s',sid)),derivative(field('s',sid))),1/(2*lam)) for sid,lam in self.lambdas.items()]
        ghosts=[scale(mul(field('p',f'g{i}_{j}'),derivative(field('q',f'g{i}_{j}'))),-1) for i in range(self.r) for j in range(i+1,self.r)]
        return add(*scalar,*ghosts)
    def denominator(self,n,k):
        assert n*k==self.r
        return [[add(*(self.entry(a*k+i,a*k+j) for a in range(n))) for j in range(k)] for i in range(k)]

def compile_tt_exact(stress,lambdas):
    """Exact finite-law support join, before species labels are forgotten.

    An unmatched species is excluded only when its *entire finite-width*
    single-insertion moment is the empty rational recipe. In particular p²q²
    has a finite-width moment and is not treated as a Gaussian zero.
    """
    records=[];groups=defaultdict(list);index=defaultdict(lambda:defaultdict(set))
    for mon,c in stress.items():
        pools=defaultdict(list)
        for kind,sid,der in mon:pools[(kind=='s',sid)].append((kind,der,0))
        pools={key:tuple(sorted(v)) for key,v in pools.items()}
        mandatory={key for key,fields in pools.items() if not moment_recipe(fields)}
        charge=symmetry(mon);i=len(records)
        records.append((pools,mandatory,c));groups[charge].append(i)
        for key in pools:index[charge][key].add(i)
    out={};candidate_count=0
    for mon,c in stress.items():
        charge=symmetry(mon);other=opposite(charge)
        pools=defaultdict(list)
        for kind,sid,der in mon:pools[(kind=='s',sid)].append((kind,der,0))
        pools={key:tuple(sorted(v)) for key,v in pools.items()}
        mandatory=[key for key,fields in pools.items() if not moment_recipe(fields)]
        if mandatory:
            sets=sorted((index[other].get(key,set()) for key in mandatory),key=len)
            candidates=set.intersection(*sets)
        else:candidates=groups.get(other,())
        for j in candidates:
            rp,rm,d=records[j]
            if not rm.issubset(pools):continue
            candidate_count+=1;combined=[];factor=F(1);vanish=False
            for key in pools.keys()|rp.keys():
                fields=tuple(sorted(pools.get(key,())+tuple((kind,der,1) for kind,der,_ in rp.get(key,()))))
                if not moment_recipe(fields):vanish=True;break
                if key[0]:factor*=lambdas[key[1]]**(len(fields)//2)
                combined.append(fields)
            if not vanish:
                key=tuple(sorted(combined));out[key]=plus(out.get(key,ZERO),(c*d*factor,F(0)))
    return {key:c for key,c in out.items() if c!=ZERO},candidate_count

def tt_recipe(stress,lambdas):
    exact,candidates=compile_tt_exact(stress,lambdas)
    recipe,residual=expression_recipe(exact)
    assert residual==0
    return recipe,{'nonzero_species_expressions':len(exact),'support_matched_pairs':candidates}

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--pairs',default='extensions')
    ap.add_argument('--inspect-only',action='store_true')
    ap.add_argument('--resume',action='store_true')
    args=ap.parse_args();args.output.mkdir(parents=True,exist_ok=args.resume)
    pairs=EXTENSION if args.pairs=='extensions' else CORE+EXTENSION if args.pairs=='all' else [tuple(map(int,x.split(','))) for x in args.pairs.split(';')]
    saved=MULTIRANK/'algebra'/'results'/'recipes.pkl'
    with saved.open('rb') as f:frozen=pickle.load(f)
    bank={};rows=[]
    if args.resume and (args.output/'recipes.pkl').exists():
        with (args.output/'recipes.pkl').open('rb') as f:bank=pickle.load(f)
        rows=json.loads((args.output/'results.json').read_text())['pairs']
        pairs=[(n,k) for n,k in pairs if f'N{n}_k{k}' not in bank]
    summary={'source_sha256':{str(saved.relative_to(ROOT)):hashlib.sha256(saved.read_bytes()).hexdigest(),str(Path(__file__).relative_to(ROOT)):hashlib.sha256(Path(__file__).read_bytes()).hexdigest()},'convention':'T_B = T_SU(Nk)_1 - T_SU(k)_N, full affine denominator normal product; canonical independent pool law','pairs':rows}
    started=time.perf_counter()
    with progress_run('Derivative atlas canonical stress extension','Exact lazy denominator entries and complete finite-width TT recipes') as run:
        summary['relay_connected']=run.wait_connected(timeout=10)
        with run.task('Rank-level stress pairs',total=len(pairs) or None,unit='pairs') as task:
            for n,k in pairs:
                t=time.perf_counter();label=f'N{n}_k{k}';r=n*k
                lazy=LazyParent(r);dm=lazy.denominator(n,k)
                row={'N':n,'k':k,'parent_rank':r,'denominator_terms':[[len(x) for x in line] for line in dm], 'lazy_entry_count':lazy.entry.cache_info().currsize,'matrix_seconds':time.perf_counter()-t}
                print(label,'denominator ready',row,flush=True)
                if not args.inspect_only:
                    with run.task(f'{label} affine stress and TT',total=3,unit='phases') as phase:
                        dt=matrix_sugawara(dm,n,lazy.lambdas)
                        stressB=add(lazy.stress(),scale(dt,-1));row['stress_terms_B']=len(stressB);row['stress_seconds']=time.perf_counter()-t
                        print(label,'coset stress terms',len(stressB),'seconds',row['stress_seconds'],flush=True);phase.advance()
                        direct=LazyParent(n,k);a,na=tt_recipe(direct.stress(),direct.lambdas);phase.advance()
                        b,nb=tt_recipe(stressB,lazy.lambdas);phase.advance()
                        bank[label]={'A':a,'B':b};row['species_expression_counts']={'A':na,'B':nb};row['recipe_terms']={'A':len(a),'B':len(b)};row['powers']={rep:sorted({j for j,fs in recipe}) for rep,recipe in bank[label].items()}
                        if 'TT' in frozen[label]['A']:
                            row['frozen_exact_agreement']={rep:recipe==frozen[label][rep]['TT'] for rep,recipe in bank[label].items()}
                            assert all(row['frozen_exact_agreement'].values())
                        with (args.output/'recipes.pkl').open('wb') as f:pickle.dump(bank,f)
                        del stressB,dt,direct
                row['seconds']=time.perf_counter()-t;rows.append(row)
                summary['wall_seconds']=time.perf_counter()-started
                (args.output/'results.json').write_text(json.dumps(summary,indent=2)+'\n',encoding='utf-8')
                print(label,'complete',row,flush=True);task.advance()
                lazy.entry.cache_clear();ExactWick.partial.cache_clear();ExactWick.taylor.cache_clear();del lazy,dm;gc.collect()
    summary['relay_flush_ok']=run.flush_ok;summary['wall_seconds']=time.perf_counter()-started
    (args.output/'results.json').write_text(json.dumps(summary,indent=2)+'\n',encoding='utf-8')

if __name__=='__main__':main()
