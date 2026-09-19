"""Rational replay of Fourier/partition coefficients, to distinguish exact zeros from roundoff.

Every surviving species has even scalar multiplicity, so its Wakimoto square
roots occur in even total power. Surviving operator-product coefficients are
rational (possibly times i). This companion reconstructs those rationals,
records every reconstruction residual, and retains all finite radial symbols.
It does not remove terms by numerical size after integration.
"""
import argparse,json,pickle,sys
from pathlib import Path
from functools import lru_cache
from fractions import Fraction as F
from collections import defaultdict
import numpy as np
from coefficients import *
sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
from direct_wzw_progress import progress_run


ZERO=(F(0),F(0));ONE=(F(1),F(0))
def plus(a,b):return a[0]+b[0],a[1]+b[1]
def times(a,b):return a[0]*b[0]-a[1]*b[1],a[0]*b[1]+a[1]*b[0]
def rational(z):return F(float(z.real)).limit_denominator(10**8),F(float(z.imag)).limit_denominator(10**8)
def ascomplex(z):return float(z[0])+1j*float(z[1])
def add_term(out,k,c):out[k]=plus(out.get(k,ZERO),c)
def multiply(a,b):
    out={}
    for (j,fs),c in a.items():
        for (k,gs),d in b.items():add_term(out,(j+k,tuple(sorted(fs+gs))),times(c,d))
    return {k:v for k,v in out.items() if v!=ZERO}


@lru_cache(None)
def block_recipe(block):
    r=len(block)//2;out={}
    for n,wave,c in feature_fourier(block):
        if not any(wave) and n>0:continue
        add_term(out,(0,((r,n,wave),)),rational(c))
    return {k:v for k,v in out.items() if v!=ZERO}


@lru_cache(None)
def moment_recipe(pool):
    out={};n=len(pool)
    for partition in even_partitions(n):
        term={(0,()):ONE}
        for block in partition:
            term=multiply(term,block_recipe(tuple(pool[i] for i in block)))
            if not term:break
        for j,factor in enumerate(falling(n,len(partition))):
            if not factor:continue
            for (k,fs),value in term.items():add_term(out,(j+k,fs),times((F(int(factor)),F(0)),value))
    return {k:v for k,v in out.items() if v!=ZERO}


def expression_recipe(expression):
    out={};residuals=[]
    for pools,c in expression.items():
        rc=c if isinstance(c,tuple) else rational(c);residuals.append(0. if isinstance(c,tuple) else abs(c-ascomplex(rc)))
        if not isinstance(c,tuple) and abs(c-ascomplex(rc))>1e-10*max(1,abs(c)):raise ArithmeticError('Rational replay cannot identify the coefficient')
        term={(0,()):rc}
        for pool in pools:term=multiply(term,moment_recipe(pool))
        for key,value in term.items():add_term(out,key,value)
    return {k:v for k,v in out.items() if v!=ZERO},max(residuals,default=0.)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--maps',required=True);ap.add_argument('--output',required=True);args=ap.parse_args()
    out=Path(args.output);out.mkdir(parents=True,exist_ok=False)
    with (Path(args.maps)/'expressions.pkl').open('rb') as f:expressions=pickle.load(f)
    result={};recipes={}
    with progress_run('WZW exact polynomial degrees','Rational replay of every retained feature harmonic') as run:
        result['relay_connected']=run.wait_connected(timeout=10)
        for name,bank in expressions.items():
            result[name]=[];recipes[name]={}
            with run.task(f'{name} exact cancellations',total=len(bank),unit='patterns') as task:
                for pattern,expression in bank.items():
                    recipe,err=expression_recipe(expression);recipes[name][pattern]=recipe
                    row={'pattern':pattern,'powers':sorted(set(j for j,fs in recipe)), 'radial_products':len(recipe),'rational_reconstruction_max_absolute_residual':err}
                    result[name].append(row);task.advance();print(name,pattern,row['powers'],len(recipe),flush=True)
            with (out/'radial_recipes.pkl').open('wb') as f:pickle.dump(recipes,f)
    result['relay_flush_ok']=run.flush_ok
    (out/'results.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')


if __name__=='__main__':main()
