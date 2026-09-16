"""Fresh finite SU(2) ensembles: literal raw readout and canonical rescaling.

Both frequency-sharing conventions are explicit. Every radial feature is drawn;
amplitudes, scalar phases and angles are integrated in the stated observable.
"""
from pathlib import Path
import argparse,hashlib,json,sys,time
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
from direct_wzw_progress import progress_run
from kernels import Law,cartan_reference
from ensembles import radial_values,summarize


def main():
    p=argparse.ArgumentParser();p.add_argument('--protocol',required=True);p.add_argument('--output',required=True);args=p.parse_args()
    path=Path(args.protocol);protocol=json.loads(path.read_text());out=Path(args.output);out.mkdir(parents=True,exist_ok=False)
    (out/'protocol.json').write_bytes(path.read_bytes());law=Law(protocol['ir'],protocol['uv'],protocol['epsilon']);z,w=[complex(*v) for v in protocol['positions']]
    result={'protocol_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'rows':[]};arrays={}
    with progress_run('Manuscript law: finite networks','CPU shared and independent frequency pools; raw and canonical readouts kept separate') as run:
        result['relay_connected']=run.wait_connected(timeout=10)
        for index,case in enumerate(protocol['cases']):
            rng=np.random.default_rng(case['seed']);canonical=[];raw=[];start=time.perf_counter();width=case['width']
            with run.task(f"{case['pools']} width {width}",total=case['draws'],unit='ensembles') as task:
                for offset in range(0,case['draws'],32):
                    count=min(32,case['draws']-offset)
                    radial=law.sample(rng,(count,width));b,g=radial_values(radial,law,z,w)
                    if case['pools']=='independent':
                        _,g=radial_values(law.sample(rng,(count,width)),law,z,w)
                    canonical.append((z-w)**2*(2.5*b+g))
                    raw.append((z-w)**2*(5/(8*law.L)*b-g/law.L**2))
                    task.advance(count)
            seconds=time.perf_counter()-start;reference=cartan_reference('A',law,width,z,w)
            ghost=-reference['K1']**2+(z-w)**2*reference['diagonal']/width+reference['K1']**2/width
            means={'canonical':reference['finite_mean'],'literal_raw':5/(8*law.L)*reference['K2']-ghost/law.L**2}
            for label,values in [('canonical',canonical),('literal_raw',raw)]:
                data=np.concatenate(values);arrays[f'{index}_{label}']=data
                result['rows'].append({**case,'readout':label,**summarize(data),'seconds_for_both_readouts':seconds,
                                       'reference':[means[label].real,means[label].imag]})
            np.savez_compressed(out/'arrays.npz',**arrays);(out/'results.json').write_text(json.dumps(result,indent=2)+'\n')
    result['relay_flush_ok']=run.flush_ok;(out/'results.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':main()
