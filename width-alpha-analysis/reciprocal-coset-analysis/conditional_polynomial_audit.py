"""Exact conditional-amplitude collection, isolated from the production engine.

At fixed common frequencies/phases, all amplitude species are Gaussian and
independent. Species of the same type have identical conditional covariance.
This permits exact collection in universal scalar S and ghost G/H kernels
BEFORE averaging feature indices. No continuum normal-order identity is used.
"""
from collections import Counter, defaultdict
from fractions import Fraction as F
from functools import lru_cache
from pathlib import Path
import argparse
import hashlib
import json
import pickle
import sys
import time

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent.parent))
from direct_wzw_progress import progress_run
from shared_coefficients import add_coefficient, multiply_coefficient, ZERO


def kernel(left,right):
    """C_pp=-C_qq, C_pq=-C_qp; retain ALL same-insertion covariances."""
    kind_l,der_l,pos_l=left;kind_r,der_r,pos_r=right
    a,b=(der_l,pos_l),(der_r,pos_r)
    if kind_l=='s':
        assert kind_r=='s'
        return ('S',*sorted((a,b))),1
    if kind_l==kind_r:
        return ('G',*sorted((a,b))), -1 if kind_l=='p' else 1
    # H(a,b) = C_pq(a,b), an antisymmetric kernel. Commuting field covariance
    # means C_qp(a,b)=C_pq(b,a), and the literal draft features give -H(a,b).
    sign=1 if kind_l=='p' else -1
    if a==b:return None,0
    if a>b:a,b=b,a;sign=-sign
    return ('H',a,b),sign


@lru_cache(maxsize=None)
def group_wick(group):
    if not group:return {():1}
    first,rest=group[0],list(group[1:]);out=defaultdict(int)
    for second,multiplicity in Counter(rest).items():
        pair,sign=kernel(first,second)
        if sign==0:continue
        remaining=rest.copy();remaining.remove(second)
        for monomial,value in group_wick(tuple(remaining)).items():
            out[tuple(sorted((pair,*monomial)))]+=sign*multiplicity*value
    return {mon:value for mon,value in out.items() if value}


def collect(compiled,task=None):
    assert compiled.sharing=='shared' and compiled.scalar_phases=='shared' and compiled.ghost_convention=='draft'
    out={};items=compiled.expression.items()
    for groups,coefficient in items:
        product={():1}
        for group in groups:
            updated=defaultdict(int)
            for left,a in product.items():
                for right,b in group_wick(group).items():
                    updated[tuple(sorted(left+right))]+=a*b
            product={mon:value for mon,value in updated.items() if value}
        for monomial,value in product.items():
            out[monomial]=add_coefficient(out.get(monomial,ZERO),multiply_coefficient(coefficient,(F(value),F(0))))
        if task is not None:task.advance()
    return {mon:value for mon,value in out.items() if value!=ZERO}


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--compiled',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    args=p.parse_args();args.output.mkdir(parents=True,exist_ok=False)
    record=pickle.loads(args.compiled.read_bytes());compiled=record.get('observable',record) if isinstance(record,dict) else record
    before=time.perf_counter()
    with progress_run('Reciprocal cosets: exact conditional collection','Read-only mathematical optimization audit of the fixed common-pool law',close_timeout=5) as progress:
        with progress.task('Conditional Gaussian collection',total=len(compiled.expression),unit='patterns') as task:
            answer=collect(compiled,task)
    result={'compiled_sha256':hashlib.sha256(args.compiled.read_bytes()).hexdigest(),
            'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            'original_patterns':len(compiled.expression),'conditional_kernel_monomials':len(answer),
            'degrees':dict(Counter(len(mon) for mon in answer)), 'seconds':time.perf_counter()-before,
            'scope':'Exact conditional amplitude identities; no continuum quotient or dropped same-insertion contractions',
            'relay_flush_ok':progress.flush_ok,'group_wick_cache':str(group_wick.cache_info())}
    (args.output/'conditional.pkl').write_bytes(pickle.dumps(answer,protocol=5))
    (args.output/'report.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8');print(json.dumps(result))


if __name__=='__main__':main()
