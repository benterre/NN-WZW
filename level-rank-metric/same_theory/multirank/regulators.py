"""Two regulator paths and a frozen finite-domain robust physical objective."""
import argparse,json,pickle,sys,time,hashlib
from pathlib import Path
import numpy as np
from scipy.optimize import minimize_scalar
BASE=Path(__file__).resolve().parents[1]/'alpha_finite_width';sys.path.insert(0,str(BASE))
from alpha_law import Law
from coefficients import PATTERNS,POSITIONS,probe_scale,Engine
from controlled_path import LaplaceRadials
from run_maps import FRESH
ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT))
from direct_wzw_progress import progress_run

def coefficients(recipes,name,law,alpha,z):
    lp=LaplaceRadials(law,alpha,z);c=np.zeros((len(PATTERNS),4),complex);bound=np.zeros_like(c.real)
    for i,pat in enumerate(PATTERNS):
        scale=probe_scale(pat,z[:len(pat)])
        for (j,factors),(re,im) in recipes[name][pat].items():
            v=1+0j;err=0.;absolute=1.
            for f in factors:
                x,b=lp.radial(*f);err=err*(abs(x)+b)+absolute*b;absolute*=abs(x);v*=x
            c[i,j]+=scale*complex(re,im)*v;bound[i,j]+=abs(scale*complex(re,im))*err
    return c,bound

def bank(recipes,name,law,alpha,positions):
    rows=[coefficients(recipes,name,law,alpha,z) for z in positions]
    return np.stack([r[0] for r in rows],axis=1),np.stack([r[1] for r in rows],axis=1)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--output',required=True);ap.add_argument('--smoke',action='store_true');args=ap.parse_args()
    out=Path(args.output);out.mkdir(parents=True,exist_ok=False)
    with (BASE/'results/exact_readout/radial_recipes.pkl').open('rb') as f:recipes=pickle.load(f)
    alphas=np.array([0.,.5,1.04]) if args.smoke else np.unique(np.r_[np.linspace(-.2,1.2,71),1.04,1.046])
    ts=[.0125] if args.smoke else [.05,.0125,.003125]
    domain=[(path,t) for path in ['I','II'] for t in ts]
    protocol={'paths':{'I':'p_IR=t,p_UV=t^-2,eps=t','II':'p_IR=t²,p_UV=t^-3,eps=t'},
      'domain':domain,'selection_alpha_interval':[-.2,1.2],'selection_grid_step':.02,
      'metric':'original 52 complex bank, W=I/104; no whitening',
      'robust_objective':'maximum leading-coefficient physical RMS over the six frozen regulator cells; also report minimax relative regret separately',
      'width_path':'ceil(t^-6.25), common across paths and alpha choices in this declared interval; conservative bound in report',
      'validation':'fresh positions and intermediate t=.025,.00625 after selection; not continuum-wide guarantee',
      'endpoint_control':'exact finite L; Laplace integral minus IR; propagate absolute omitted UV bounds; floating error separately checked',
      'smoke':args.smoke}
    raw=json.dumps(protocol,indent=2).encode();(out/'protocol.json').write_bytes(raw)
    result={'protocol_sha256':hashlib.sha256(raw).hexdigest(),'models':{},'cells':[]};arrays={'alpha':alphas}
    with progress_run('WZW regulator robustness','Two endpoint-controlled paths, absolute physical objectives and fresh validation') as run:
        result['relay_connected']=run.wait_connected(10)
        with run.task('Regulator coefficient cells',total=len(domain)*len(alphas)*2,unit='cells') as task:
            for name in ['A','B']:
                cs=[];bs=[]
                for path,t in domain:
                    law=Law(t if path=='I' else t*t,t**(-2 if path=='I' else -3),t)
                    c=[];b=[]
                    for a in alphas:
                        v,e=bank(recipes,name,law,a,POSITIONS);c.append(v);b.append(e);task.advance()
                    c=np.array(c);b=np.array(b);cs.append(c);bs.append(b)
                    np.savez_compressed(out/f'{name}_{path}_{t:g}.npz',alpha=alphas,coefficients=c,UV_bounds=b)
                cs=np.array(cs);bs=np.array(bs);leading=np.sqrt(np.sum(abs(cs[...,1])**2,axis=(2,3))/104)
                i=int(np.argmin(leading.max(axis=0)));regret=leading/leading.min(axis=1,keepdims=True);j=int(np.argmin(regret.max(axis=0)))
                result['models'][name]={'absolute_robust_alpha':float(alphas[i]),'worst_leading_RMS':float(leading[:,i].max()),
                  'regret_robust_alpha':float(alphas[j]),'worst_relative_regret':float(regret[:,j].max()),
                  'cell_optima':[float(alphas[v]) for v in np.argmin(leading,axis=1)],'cell_min_leading_RMS':leading.min(axis=1).tolist()}
                arrays[name+'_leading']=leading;arrays[name+'_regret']=regret
                for di,(path,t) in enumerate(domain):
                    m=int(np.ceil(t**-6.25));powers=m**(-np.arange(1,4,dtype=float));v=cs[di,...,1:]@powers
                    for aindex in sorted(set([int(np.argmin(abs(alphas-a))) for a in [0,1.04,alphas[i],alphas[j]]])):
                        result['cells'].append({'model':name,'path':path,'t':t,'alpha':float(alphas[aindex]),'width':m,
                          'RMS_width_bias':float(np.linalg.norm(v[aindex])/np.sqrt(104)),
                          'RMS_UV_bound':float(np.linalg.norm(bs[di,aindex,...,1:]@powers)/np.sqrt(104))})
                (out/'checkpoint.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
        result['validation']=[]
        with run.task('Fresh regulator and reference-scale checks',total=16 if not args.smoke else 4,unit='checks') as task:
            for name in ['A','B']:
                for path in ['I','II']:
                    for t in ([.025] if args.smoke else [.025,.00625]):
                        law=Law(t if path=='I' else t*t,t**(-2 if path=='I' else -3),t)
                        for a in ([result['models'][name]['absolute_robust_alpha']] if args.smoke else [0.,result['models'][name]['absolute_robust_alpha']]):
                            c,b=bank(recipes,name,law,a,FRESH);c2,_=bank(recipes,name,Law(law.ir,law.uv,law.eps,7.3),a,FRESH)
                            result['validation'].append({'model':name,'path':path,'t':t,'alpha':a,'leading_RMS':float(np.linalg.norm(c[...,1])/np.sqrt(104)),
                                'reference_momentum_relative_difference':float(np.max(abs(c-c2)/(1+abs(c))))});task.advance()
    result['relay_flush_ok']=run.flush_ok;np.savez_compressed(out/'summary_arrays.npz',**arrays)
    (out/'results.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8');print(json.dumps(result['models'],indent=2))

if __name__=='__main__':main()
