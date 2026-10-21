"""Canonical alpha comparison on the frozen current Ward/translation probes."""
import os
for _k in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):os.environ[_k]="1"
import gc
import time
import numpy as np
from ensemble_adapter import models,compile_gains,load_program,sha,CachedRadialEvaluator
from pair_gain_adapter import pair_program
from pair_block_graph import compile_pairs
from dag_engine import evaluate_dag
from symmetry_study import derivative,descriptions
from run_study import freeze,DATA,jwrite
from direct_wzw_progress import progress_run


def main():
    p=freeze();out=DATA/'symmetry_alpha';out.mkdir(exist_ok=True);programs={};start=time.perf_counter()
    for n,m in models().items():
        programs[n,'JJ']=load_program(DATA/'compiled_pairs_v1'/f'{n}_J1_J1.pkl')
        programs[n,'TJJ']=load_program(DATA/'compiled_pairs_v1'/f'{n}_T_J1_J1.pkl')
        changed={**m,'currents':list(m['currents'])};changed['currents'][1]=derivative(m['currents'][0])
        for k,pat in [('dJJ',('J2','J1')),('JdJ',('J1','J2'))]:programs[n,k]=pair_program(compile_gains(changed,pat))
    graphs={key:compile_pairs(prog.observable.expression,prog.observable.insertions) for key,prog in programs.items()}
    jwrite(out/'stage_protocol.json',dict(protocol_sha256=p['protocol_sha256'],source_sha256=sha(__file__),
        profile='symmetric',alpha=p['alpha_centres'],L=[256,4096],theta=0,
        positions=descriptions(),scope='canonical alpha comparison, not retuned Ward objective',
        compiler='same current conditional-pair graph; gains summed at canonical theta=0'))
    rows=[]
    with progress_run('Current W/C: alpha Ward and translation controls',
        'Frozen symmetry probes at identical alpha/width settings; no symmetry fitting',close_timeout=5) as reporter:
        connected=reporter.wait_connected(timeout=10)
        with reporter.task('Alpha symmetry integrals',total=12,unit='configurations') as task:
            for label,kind,z in descriptions():
                path=out/f'{label}.npz'
                if path.exists():task.advance();continue
                arrays={}
                for order in (24,40):
                    ev=CachedRadialEvaluator(p['alpha_centres'],z,ir=.01,uv=1000.,
                        epsilon=p['epsilons']['symmetric'],regulator='symmetric',order=order,max_cache_bytes=64*1024**2)
                    for n in ('W','C'):arrays[f'{n}_q{order}']=evaluate_dag(graphs[n,kind],ev)[0]
                    del ev;gc.collect()
                np.savez_compressed(path,**arrays);task.advance()
        values={label:dict(np.load(out/f'{label}.npz')) for label,_,_ in descriptions()}
        for n in ('W','C'):
            for L in (256,4096):
                for ai,alpha in enumerate(p['alpha_centres']):
                    def get(label,order=40):return complex(np.polynomial.polynomial.polyval(1/L,values[label][f'{n}_q{order}'][:,ai]))
                    jj=get('JJ');dj=get('dJJ');jd=get('JdJ');z1=.7+.1j;z2=.12-.03j;tests=[]
                    for delta in (.075,.027,.012):
                        zt=z1+delta;label=f'TJJ_{delta:g}';actual=get(label)
                        predicted=jj/(zt-z1)**2+jj/(zt-z2)**2+dj/(zt-z1)+jd/(zt-z2)
                        factor=(zt-z1)**2*(zt-z2)**2
                        tests.append(dict(separation=delta,
                            relative_Ward=float(abs(actual-predicted)/max(abs(predicted),1e-10)),
                            scaled_absolute_Ward=float(abs(factor*(actual-predicted))),
                            scaled_translation=float(abs(factor*(get('translated_'+label)-actual))),
                            scaled_actual_order_change=float(abs(factor*(actual-get(label,24))))))
                    rows.append(dict(name=n,L=L,alpha=alpha,tests=tests,
                        maximum_relative_Ward=max(x['relative_Ward'] for x in tests),
                        maximum_scaled_translation=max(x['scaled_translation'] for x in tests),
                        JJ_translation=float(abs((get('translated_JJ')-jj)*(z1-z2)**2))))
    jwrite(out/'results.json',rows)
    jwrite(out/'lifecycle.json',dict(seconds=time.perf_counter()-start,relay_connected=connected,relay_flush_ok=reporter.flush_ok))


if __name__=='__main__':main()
