"""Exact all-core stress recipe factor and fresh-pair midpoint verification."""
import argparse,json,pickle
from pathlib import Path
from fractions import Fraction as F
from atlas import *

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--atlas',required=True);ap.add_argument('--lifts',nargs='+',required=True);ap.add_argument('--output',required=True);args=ap.parse_args()
    with (Path(args.atlas)/'recipes.pkl').open('rb') as f:banks=pickle.load(f)
    pool=tuple(sorted((kind,0,pos) for pos in [0,1] for kind in ['p','p','q','q']))
    universal={key:c for key,c in moment_recipe(pool).items() if key[0]==3}
    rows=[]
    for name,bank in banks.items():
        if 'TT' not in bank['B']:continue
        n,k=[int(t[1:]) for t in name.split('_')];factor=F(n*(n-1)*k*(k-1),2*(n+k)**2)
        observed={key:c for key,c in bank['B']['TT'].items() if key[0]==3}
        assert observed==recipe_scale(universal,factor)
        rows.append({'pair':name,'crossed_roots':n*(n-1)*k*(k-1)//2,'factor':str(factor),'exact_recipe_identity':True})
    midpoint=[]
    for directory in args.lifts:
        with (Path(directory)/'recipes.pkl').open('rb') as f:lifts=pickle.load(f)
        for name,bank in lifts.items():
            bank={key:remap(value,(0,1,2,3)) for key,value in bank.items()}
            mid=recipe_scale(recipe_add(*(bank[key] for key in ['CC','CS','SC','SS'])),F(1,4))
            assert max(j for j,fs in mid)==2
            n,k=[int(t[1:]) for t in name.split('_')];factor=F(n*(n-1)*k*(k-1),2*(n+k)**2)
            for key,sign in [('CC',1),('CS',-1),('SC',-1),('SS',1)]:
                observed={j:c for j,c in bank[key].items() if j[0]==3};assert observed==recipe_scale(universal,sign*factor)
            midpoint.append({'pair':name,'TT_midpoint_degrees':sorted(set(j for j,fs in mid)),'signed_cross_recipe_factorization':True})
    Path(args.output).write_text(json.dumps({'universal_degree_three_radial_monomials':len(universal),'coset_factor_checks':rows,'midpoint_checks':midpoint},indent=2)+'\n',encoding='utf-8')

if __name__=='__main__':main()
