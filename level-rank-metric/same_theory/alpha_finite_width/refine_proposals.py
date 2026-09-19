"""Local alpha refinement with direct coefficient reevaluation, not Monte Carlo fits."""
import argparse,json,pickle,sys,time
from pathlib import Path
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import minimize_scalar
from coefficients import *
from alpha_law import Law
from run_maps import bank,FRESH,EXTRA
sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
from direct_wzw_progress import progress_run


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--maps',required=True);ap.add_argument('--output',required=True);args=ap.parse_args()
    source=Path(args.maps);out=Path(args.output);out.mkdir(parents=True,exist_ok=False)
    data=np.load(source/'coefficients.npz');alpha=data['alphas'];widths=data['widths'];models=models_with_stress()
    with (source/'expressions.pkl').open('rb') as f:expressions=pickle.load(f)
    arrays={};result={};selected={}
    # Interpolation locates candidates only. Every reported selected prediction is reintegrated.
    for name in ['A','B']:
        c=data[f'main_{name}'][:,:13];interpolate=CubicSpline(alpha,c,axis=0);stars=[]
        for m in widths:
            def loss(a):return float(np.sum(abs(interpolate(a)[...,1:]@((1/m)**np.arange(1,8)))**2)/104)
            initial=np.array([loss(a) for a in alpha]);i=np.argmin(initial)
            if i in [0,len(alpha)-1]:raise RuntimeError('Expand alpha interval before proceeding')
            optimum=minimize_scalar(loss,bounds=(alpha[i-1],alpha[i+1]),method='bounded',options={'xatol':2e-8})
            stars.append(float(optimum.x))
        selected[name]=stars
    candidates=np.unique(np.round([0,1.05,-.5,2]+[x+d for name in selected for x in selected[name] for d in [-.005,0,.005]],9))
    arrays['alphas']=candidates;arrays['widths']=widths
    protocol=json.loads((Path(__file__).resolve().parent/'protocol.json').read_text(encoding='utf-8'))
    with progress_run('WZW alpha minima verification','Reintegrate candidate minima and untouched configurations on CPU') as run:
        result['relay_connected']=run.wait_connected(timeout=10)
        for setting in protocol['regulators']:
            law=Law(**setting['law'])
            for name,model in models.items():
                positions=POSITIONS if setting['name']=='main' else FRESH
                patterns=PATTERNS if setting['name']=='main' else PATTERNS+EXTRA
                c,b,t=bank(model,expressions[name],law,candidates,positions,patterns,28,run)
                arrays[f"{setting['name']}_{name}"]=c
                if setting['name']=='main':
                    c,b,t=bank(model,expressions[name],law,candidates,FRESH,PATTERNS+EXTRA,28,run)
                    arrays[f'main_{name}_fresh']=c
                np.savez_compressed(out/'coefficients.npz',**arrays)
        result['selected_alphas']=selected
    result['relay_flush_ok']=run.flush_ok
    (out/'results.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')


if __name__=='__main__':main()
