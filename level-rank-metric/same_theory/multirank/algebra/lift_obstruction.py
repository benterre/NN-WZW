"""Exact common-root test for uniform removal of the cubic width term."""
import json,pickle
from pathlib import Path
from fractions import Fraction as F
from functools import reduce
import sympy as sp
from atlas import remap

def check(directory):
    root=Path(directory)
    with (root/'recipes.pkl').open('rb') as f:recipes=pickle.load(f)
    x=sp.Symbol('lambda');rows=[]
    for pair,rec in recipes.items():
        rec={key:remap(value,(0,1,2,3)) for key,value in rec.items()}
        keys=set().union(*(set(rec[k]) for k in ['CC','CS','SC','SS']));polys=[]
        for key in sorted(keys):
            if key[0]!=3:continue
            values=[rec[k].get(key,(F(0),F(0))) for k in ['CC','CS','SC','SS']]
            for part in [0,1]:
                a,b,c,d=[sp.Rational(v[part].numerator,v[part].denominator) for v in values]
                p=sp.Poly(a*(1-x)**2+(b+c)*x*(1-x)+d*x*x,x)
                if p:polys.append(p)
        gcd=reduce(sp.gcd,polys);rows.append({'pair':pair,'degree_three_radial_polynomials':len(polys),'gcd':str(gcd.as_expr()),'no_common_formal_radial_cancellation':gcd.degree()==0,'scope':'Formal radial recipe obstruction; accidental cancellations after integration at isolated regulator/positions remain possible.'})
    (root/'cubic_obstruction.json').write_text(json.dumps(rows,indent=2)+'\n',encoding='utf-8')
    return rows

if __name__=='__main__':
    import argparse
    ap=argparse.ArgumentParser();ap.add_argument('directory');args=ap.parse_args();print(json.dumps(check(args.directory),indent=2))
