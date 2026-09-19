"""Direct fine-grid coefficients resolve coarse spline proposal errors at small m."""
import argparse,json,pickle,sys
from pathlib import Path
import numpy as np
from coefficients import *
from alpha_law import Law
from run_maps import bank,FRESH,EXTRA
sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
from direct_wzw_progress import progress_run


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--maps',required=True);ap.add_argument('--output',required=True);args=ap.parse_args()
    out=Path(args.output);out.mkdir(parents=True,exist_ok=False);source=Path(args.maps)
    with (source/'expressions.pkl').open('rb') as f:expr=pickle.load(f)
    models=models_with_stress();alpha=np.round(np.r_[0,np.arange(.45,1.121,.002)],9);widths=2.**np.arange(17)
    arrays={'alphas':alpha,'widths':widths};result={'selection':'direct coefficient integration on a 0.002 grid around every coarse minimum; no spline objective accepted'}
    candidates=[]
    with progress_run('WZW alpha fine grid','Direct local coefficient integration and untouched validation') as run:
        result['relay_connected']=run.wait_connected(timeout=10)
        for name,model in models.items():
            c,b,t=bank(model,expr[name],Law(),alpha,POSITIONS,PATTERNS,28,run);arrays['main_'+name]=c
            error=np.sqrt(np.sum(abs(np.einsum('apzj,jm->apzm',c[:,:13,:,1:],widths[None,:]**-np.arange(1,8)[:,None]))**2,axis=(1,2))/104)
            ix=np.argmin(error,axis=0);candidates.extend(alpha[ix]);result[name]={'selected_alpha':alpha[ix].tolist(),'error':error[ix,np.arange(len(widths))].tolist()}
            np.savez_compressed(out/'coefficients.npz',**arrays)
        validation_alpha=np.unique(np.r_[0,1.05,candidates]);arrays['validation_alphas']=validation_alpha
        protocol=json.loads((Path(__file__).resolve().parent/'protocol.json').read_text(encoding='utf-8'))
        for setting in protocol['regulators']:
            for name,model in models.items():
                c,b,t=bank(model,expr[name],Law(**setting['law']),validation_alpha,FRESH,PATTERNS+EXTRA,28,run)
                arrays[setting['name']+'_'+name+'_fresh']=c
                np.savez_compressed(out/'coefficients.npz',**arrays)
    result['relay_flush_ok']=run.flush_ok
    (out/'results.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')


if __name__=='__main__':main()
