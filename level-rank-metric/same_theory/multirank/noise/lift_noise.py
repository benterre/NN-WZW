"""Paired raw stress-lift comparison; empirical uncertainty is labelled explicitly."""
import argparse,json,sys,time
from pathlib import Path
from fractions import Fraction
import numpy as np
from scipy.special import logsumexp
from hermitian import Law
from coefficients import models_with_stress,POSITIONS,probe_scale
from sampling import raw_bank
from bounds import Bounds
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'algebra'))
from atlas import build_pair,add,scale
sys.path.insert(0,str(Path(__file__).resolve().parents[4]))
from direct_wzw_progress import progress_run


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--output',required=True);ap.add_argument('--samples',type=int,default=2048);args=ap.parse_args();out=Path(args.output);out.mkdir(parents=True,exist_ok=False)
    construction_start=time.perf_counter();construction_cpu=time.process_time()
    m=64;S=args.samples;alpha=.48;law=Law();base=models_with_stress()['B'];pair=build_pair(2,3)['B']
    polys={'coset':pair['stress'],'physical':pair['stress_sugawara'],
           'midpoint':scale(add(pair['stress'],pair['stress_sugawara']),Fraction(1,2))}
    models={}
    for name,poly in polys.items():
        stress={mon:float(c)*np.prod([np.sqrt(float(pair['lambdas'][sid])) for k,sid,d in mon if k=='s']) for mon,c in poly.items()}
        model=dict(base);model['stress']=stress;models[name]=model
    assert set(models['coset']['stress'])==set(base['stress'])
    discrepancy=max(abs(models['coset']['stress'][x]-base['stress'][x]) for x in base['stress']);assert discrepancy<1e-12
    construction_wall=time.perf_counter()-construction_start;construction_cpu=time.process_time()-construction_cpu
    records=[];arrays={};reference=None
    with progress_run('WZW finite stress-lift noise','Identical sampled fields for three literal stress readouts; empirical TT covariance') as run:
        connected=run.wait_connected(timeout=10)
        with run.task('Paired finite stress readouts',total=3*S,unit='networks') as task:
            for name,model in models.items():
                start=time.perf_counter();cpu=time.process_time();rng=np.random.default_rng(2026092601);chunks=[];costs={}
                for i in range(0,S,32):
                    y,t=raw_bank(model,law,alpha,m,min(32,S-i),rng);chunks.append(y);task.advance(len(y))
                    for key,value in t.items():costs[key]=costs.get(key,0.)+value
                y=np.concatenate(chunks)
                if reference is None:reference=y[:,:40]
                else:assert np.array_equal(reference,y[:,:40])
                tt=y[:,40:44];real=np.c_[tt.real,tt.imag];cov=np.cov(real,rowvar=False)
                b=Bounds(law,alpha,m)
                log2=b.bank_log_bounds(model,[('T','T')],POSITIONS,probe_scale,2)
                log4=b.bank_log_bounds(model,[('T','T')],POSITIONS,probe_scale,4)
                record={'readout':name,'terms':len(model['stress']),'alpha':alpha,'width':m,'samples':S,'seed':2026092601,
                    'empirical_TT_variance_trace':float(np.trace(cov)),'TT_mean_real':tt.mean(0).real.tolist(),'TT_mean_imag':tt.mean(0).imag.tolist(),
                    'log10_TT_trace_positive_upper':float(logsumexp(log2)/np.log(10)),
                    'log10_TT_norm_fourth_upper':float(2*logsumexp(.5*log4)/np.log(10)),
                    'CPU_seconds':time.process_time()-cpu,'wall_seconds':time.perf_counter()-start,'cost_components':costs,
                    'exact_raw_covariance':False,'speedup_claim':False}
                records.append(record);arrays[name+'_TT_raw']=tt;arrays[name+'_TT_covariance']=cov
    np.savez_compressed(out/'paired_TT.npz',**arrays)
    (out/'results.json').write_text(json.dumps({'baseline_polynomial_max_discrepancy':float(discrepancy),
        'unchanged_current_values_identical':True,'readout_construction_wall_seconds':construction_wall,'readout_construction_CPU_seconds':construction_cpu,'records':records,'relay_connected':connected,'relay_flush_ok':run.flush_ok},indent=2)+'\n',encoding='utf-8')


if __name__=='__main__':main()
