"""Projected leading zeros, next powers and translation/rotation comparisons."""
import argparse,json,pickle,sys
from pathlib import Path
import numpy as np
from scipy.optimize import brentq
from coefficients import Engine,POSITIONS,probe_scale
from alpha_law import Law
from run_maps import FRESH
sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
from direct_wzw_progress import progress_run


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--output',required=True);args=ap.parse_args();out=Path(args.output);out.mkdir(parents=True,exist_ok=False)
    here=Path(__file__).resolve().parent;data=np.load(here/'results/maps_symbolic/coefficients.npz')
    with (here/'results/exact_readout/radial_recipes.pkl').open('rb') as f:recipes=pickle.load(f)
    result={}
    with progress_run('WZW leading cancellation checks','Projected zeros, next inverse-width power, and geometric transformations') as run:
        result['relay_connected']=run.wait_connected(timeout=10)
        for name in ['A','B']:
            pattern=(0,1,2);recipe={'__radial__':recipes[name][pattern]};z=POSITIONS[0]
            def coefficients(a):return Engine(Law(),[a],z,28).expression(recipe)[0][0]*probe_scale(pattern,z[:3])
            values=data['main_'+name][:,5,0,1].real;alpha=data['alphas'];brackets=np.where(values[:-1]*values[1:]<0)[0];roots=[]
            for i in brackets:
                a=brentq(lambda a:coefficients(a)[1].real,alpha[i],alpha[i+1],xtol=5e-14);c=coefficients(a);m=2.**np.arange(5,14)
                scaled=m*m*np.real(np.array([c[1]/w+c[2]/w**2 for w in m]))
                roots.append({'alpha':a,'c1':[c[1].real,c[1].imag],'c2':[c[2].real,c[2].imag],
                              'widths':m.tolist(),'m_squared_projected_bias':scaled.tolist(),
                              'fresh_real_c1':[float((Engine(Law(),[a],zz,28).expression(recipe)[0][0,1]*probe_scale(pattern,zz[:3])).real) for zz in FRESH[:2]],
                              'next_power_max_abs_discrepancy':float(np.max(abs(scaled-c[2].real)))})
            main=data['main_'+name];fresh=data['main_'+name+'_fresh'];geom={}
            for a in [0.,1.05]:
                i=int(np.argmin(abs(alpha-a)));m=8192
                def bias(c):return c[...,1:]@((1/m)**np.arange(1,8))
                tr=bias(fresh[i,:13,2])-bias(main[i,:13,0]);rot=bias(fresh[i,:13,3])-bias(main[i,:13,1])
                geom[str(a)]={'translation_bias_change_RMS':float(np.sqrt(np.mean(abs(tr)**2)/2)),
                              'rotation_bias_change_RMS':float(np.sqrt(np.mean(abs(rot)**2)/2)),
                              'translation_gaussian_change_RMS':float(np.sqrt(np.mean(abs(fresh[i,:13,2,0]-main[i,:13,0,0])**2)/2)),
                              'rotation_gaussian_change_RMS':float(np.sqrt(np.mean(abs(fresh[i,:13,3,0]-main[i,:13,1,0])**2)/2))}
            result[name]={'projected_real_JJJ_zeros':roots,'transformations':geom}
    result['relay_flush_ok']=run.flush_ok
    (out/'results.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')


if __name__=='__main__':main()
