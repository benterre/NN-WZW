"""Fresh actual runs at matched finite-mean bias and exact Hermitian uncertainty."""
import argparse,json,sys,time
from pathlib import Path
import numpy as np
from sampling import *
from coefficients import Engine,compile_expression
sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
from direct_wzw_progress import progress_run


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--output',required=True);args=ap.parse_args();out=Path(args.output);out.mkdir(parents=True,exist_ok=False)
    law=Law();models=models_with_stress();z,w=POSITIONS[0][:2];rng=np.random.default_rng(2026091971);production=np.random.default_rng(2026091972)
    protocol={'law':law.__dict__,'alphas':[0.,.48,1.04],'width_candidates':[256,512,1024,2048,4096,8192,16384],
              'bias_rms_limit':.003,'uncertainty_rms_limit':.0015,'pilot_minimum_S':64,'pilot_minimum_CPU_seconds':.25,'pilot_maximum_batches':16,'minimum_S':512,'maximum_S':32768,
              'selection':'exact finite bias and Hermitian conditional variance; smallest pilot CPU-cost candidate satisfying both criteria',
              'estimator':'single-cutoff finite Cartan expectation, all active ghosts drawn, independent scalar expectation integrated',
              'timing':'actual fresh production CPU and wall seconds, including generation and finite conditional integration; CPU comparison avoids concurrent-job wall-time inflation',
              'seeds':[2026091971,2026091972]}
    (out/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n',encoding='utf-8');result={'runs':[]};arrays={}
    with progress_run('WZW alpha matched precision cost','Measured fresh finite-law estimators, fixed physical bias and uncertainty') as run:
        result['relay_connected']=run.wait_connected(timeout=10)
        for name in ['A','B']:
            g=1 if name=='A' else 9;expr,_=compile_expression([models[name]['currents'][2]]*2)
            for alpha in protocol['alphas']:
                c,_=Engine(law,[alpha],POSITIONS[0],28).expression(expr);c=c[0]*(z-w)**2;candidates=[]
                with run.task(f'{name} alpha={alpha:g} cost pilot',total=7,unit='widths') as task:
                    for m in protocol['width_candidates']:
                        noise=cartan_noise(law,alpha,m,z,w);bias=abs(c[1]/m)/np.sqrt(2)
                        S=max(512,int(np.ceil(g*noise['variance_complex']/2/.0015**2/32)*32))
                        if bias<=.003 and S<=32768:
                            t=time.process_time();count=0;cost=0.
                            while cost<.25 and count<1024:
                                conditional_cartan(name,law,alpha,m,64,rng,z,w);count+=64;cost=time.process_time()-t
                            if cost<=0:raise RuntimeError('CPU timer unresolved; lengthen pilot')
                            candidates.append({'m':m,'S':S,'bias_rms':float(bias),'exact_variance_complex':g*noise['variance_complex'],'pilot_CPU_seconds':cost,'pilot_S':count,'predicted_CPU_seconds':cost*S/count})
                        task.advance()
                if not candidates:raise RuntimeError('No matched-precision candidate; expand budget explicitly')
                chosen=min(candidates,key=lambda r:r['predicted_CPU_seconds']);m,S=chosen['m'],chosen['S'];chunks=[];parts={};cpu=0;wall=0
                with run.task(f'{name} alpha={alpha:g} matched run',total=S,unit='networks') as task:
                    for first in range(0,S,32):
                        tc=time.process_time();tw=time.perf_counter();v,p=conditional_cartan(name,law,alpha,m,min(32,S-first),production,z,w)
                        cpu+=time.process_time()-tc;wall+=time.perf_counter()-tw;chunks.append(v)
                        for k,val in p.items():parts[k]=parts.get(k,0)+val
                        task.advance(len(v))
                values=np.concatenate(chunks);mean=values.mean();exact=c@((1/m)**np.arange(len(c)));noise=cartan_noise(law,alpha,m,z,w)
                row={'model':name,'alpha':alpha,'chosen':chosen,'candidates':candidates,'CPU_seconds':cpu,'wall_seconds':wall,'timing_parts_wall':parts,
                     'finite_expected':[exact.real,exact.imag],'observed_mean':[mean.real,mean.imag],
                     'observed_physical_rms_error':float(abs(mean-c[0])/np.sqrt(2)),
                     'exact_uncertainty_rms':float(np.sqrt(g*noise['variance_complex']/2/S)),
                     'measured_to_exact_complex_variance':float(values.var(ddof=1)/(g*noise['variance_complex'])),
                     'z_real':float((mean.real-exact.real)/np.sqrt(g*noise['variance_real']/S)),
                     'active_sampled_ghost_features':int(g*m*S),'finite_prior_total_features_per_draw':int((2 if name=='A' else 20)*m)}
                result['runs'].append(row);arrays[f'{name}_{alpha:g}']=values
                np.savez_compressed(out/'arrays.npz',**arrays);(out/'results.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    result['relay_flush_ok']=run.flush_ok
    (out/'results.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')


if __name__=='__main__':main()
