"""Fresh CPU pilot/production ensembles; saves unresolved uncertainty honestly."""
import argparse,json,sys,time,hashlib
from pathlib import Path
import numpy as np
from scipy.stats import kurtosis
from sampling import *
from coefficients import Engine,compile_expression
sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
from direct_wzw_progress import progress_run


def summarize(x):
    mean=x.mean(axis=0);var=x.var(axis=0,ddof=1);se=np.sqrt(var/len(x))
    return {'mean_real':mean.real.tolist(),'mean_imag':mean.imag.tolist(),
            'se_complex':se.tolist(),'se_real':(x.real.std(axis=0,ddof=1)/np.sqrt(len(x))).tolist(),
            'se_imag':(x.imag.std(axis=0,ddof=1)/np.sqrt(len(x))).tolist(),
            'trace_variance_over_104':float(np.sum(var)/104),
            'real_excess_kurtosis':np.nan_to_num(kurtosis(x.real,axis=0,bias=False)).tolist(),
            'batch_means_real':[v.mean(axis=0).real.tolist() for v in np.array_split(x,16)]}


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--output',required=True);ap.add_argument('--smoke',action='store_true');ap.add_argument('--conditional-only',action='store_true');ap.add_argument('--resume');args=ap.parse_args()
    out=Path(args.output);out.mkdir(parents=True,exist_ok=False);law=Law();models=models_with_stress()
    pilot_rng=np.random.default_rng(2026091901);rng=np.random.default_rng(2026091941)
    # Fixed representative map candidate 1.05, before any stochastic selection.
    cells=[(m,a) for m in [1,2,256] for a in [-.5,0.,1.05,2.]]
    conditional=[(m,a) for m in [2048,8192] for a in [-.5,0.,.5,1.05,2.]]
    if args.smoke:cells=[(2,0.)];conditional=[(8,.5)]
    if args.conditional_only:cells=[]
    protocol={'law':law.__dict__,'raw_cells':cells,'conditional_cells':conditional,'pilot':256 if not args.smoke else 32,
              'raw_maximum_production':4096,'conditional_maximum_production':16384,'conditional_target_real_SE':.005,
              'raw_target_metric_SE':1.,'pilot_seed':2026091901,'production_seed':2026091941,
              'allocation':'ceil(1.25*pilot_variance/target_variance), multiple of 32, minimum 2048; caps labelled',
              'raw_sampler':'all full current and coset stress fields; no conditional reordering',
              'conditional':'scalar integration plus radial ghost statistic, retains repeated indices, one cutoff',
              'boundary_diagnostic_guard':'After an exact-variance / pilot-variance ratio above 100, collect 2048 diagnostic draws and label the target unresolved; no attempt to certify a tail with a larger inadequate batch.',
              'resumed_from':args.resume}
    (out/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n',encoding='utf-8')
    result={'protocol_sha256':hashlib.sha256((out/'protocol.json').read_bytes()).hexdigest(),'runs':[]};arrays={}
    if args.resume:
        previous=Path(args.resume);result['runs']=json.loads((previous/'results.json').read_text(encoding='utf-8'))['runs']
        archive=np.load(previous/'ensembles.npz');arrays={k:archive[k] for k in archive.files}
        pilot_rng=np.random.default_rng(2026091981);rng=np.random.default_rng(2026091982)
        result['resumed_from']=str(previous);result['resume_seeds']=[2026091981,2026091982]
    with progress_run('WZW alpha independent ensembles','Fresh variance pilot and raw/conditional finite-law validation on CPU') as run:
        result['relay_connected']=run.wait_connected(timeout=10)
        for name in ['A','B']:
            for method,spec in [('raw',cells),('conditional',conditional)]:
                for m,a in spec:
                    existing=f'{name}_{method}_{m}_{a:g}'
                    if existing in arrays:continue
                    z,w=POSITIONS[0][:2]
                    def draw(S,rng):
                        return raw_bank(models[name],law,a,m,S,rng) if method=='raw' else conditional_cartan(name,law,a,m,S,rng,z,w)
                    S0=protocol['pilot'];pilot,cost=draw(S0,pilot_rng)
                    variance=np.sum(pilot.var(axis=0,ddof=1))/104 if method=='raw' else pilot.real.var(ddof=1)
                    target=1. if method=='raw' else .005
                    needed=int(np.ceil(1.25*variance/target**2/32)*32);cap=4096 if method=='raw' else 16384
                    S=64 if args.smoke else min(cap,max(2048,needed));boundary_unresolved=False
                    if method=='conditional' and not args.smoke:
                        truevar=cartan_noise(law,a,m,z,w)['variance_real']*(1 if name=='A' else 9)
                        if truevar>100*max(variance,1e-30):S=2048;boundary_unresolved=True
                    values=[];costs={};start=time.perf_counter()
                    with run.task(f'{name} {method} m={m} alpha={a:g}',total=S,unit='networks') as task:
                        for begin in range(0,S,32):
                            value,c=draw(min(32,S-begin),rng);values.append(value)
                            for k,v in c.items():costs[k]=costs.get(k,0)+v
                            task.advance(len(value))
                    values=np.concatenate(values);seconds=time.perf_counter()-start
                    key=f'{name}_{method}_{m}_{a:g}';arrays[key]=values;arrays[key+'_pilot']=pilot
                    row={'model':name,'method':method,'width':m,'alpha':a,'S':S,'requested_from_pilot':needed,
                         'budget_capped':needed>cap,'boundary_unresolved':boundary_unresolved,'seconds':seconds,'timing_parts':costs,
                         'pilot_seconds_parts':cost,'pilot_variance_objective':float(variance),'statistics':summarize(values)}
                    if method=='conditional':
                        exact=cartan_noise(law,a,m,z,w);g=1 if name=='A' else 9
                        row['exact_variance_real']=g*exact['variance_real'];row['exact_variance_imag']=g*exact['variance_imag']
                        expr,_=compile_expression([models[name]['currents'][2]]*2);c,_=Engine(law,[a],POSITIONS[0],28).expression(expr)
                        mean=(c[0]@((1/m)**np.arange(c.shape[1])))*(z-w)**2
                        row['exact_mean']=[mean.real,mean.imag]
                        row['z_real']=(values.real.mean()-mean.real)/np.sqrt(row['exact_variance_real']/S)
                        row['z_imag']=(values.imag.mean()-mean.imag)/np.sqrt(row['exact_variance_imag']/S)
                        row['measured_to_exact_real_variance']=float(values.real.var(ddof=1)/row['exact_variance_real'])
                    result['runs'].append(row)
                    np.savez_compressed(out/'ensembles.npz',**arrays)
                    (out/'results.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
                    print(key,S,round(seconds,3),'pilot capped',needed>cap,flush=True)
    result['relay_flush_ok']=run.flush_ok
    (out/'results.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')


if __name__=='__main__':main()
