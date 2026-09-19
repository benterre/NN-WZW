"""Bounded calibration from finite-law estimates, with independent held-out draws.

This trains one real readout gain, not all neural weights. The alpha choices
use identical widths, sample counts, targets and positions within each frame.
"""
import argparse,json,sys,time
from pathlib import Path
import numpy as np
from sampling import conditional_cartan,Law,models_with_stress
from coefficients import Engine,compile_expression
from run_maps import FRESH,POSITIONS
sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
from direct_wzw_progress import progress_run


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--output',required=True);args=ap.parse_args();out=Path(args.output);out.mkdir(parents=True,exist_ok=False)
    law=Law();models=models_with_stress();rng=np.random.default_rng(2026091991);m=64;S=512;repetitions=12
    protocol={'law':law.__dict__,'width':m,'S_per_position':S,'repetitions':repetitions,'alphas':[0.,1.05],
              'fit':'one real gain clipped to [0.5,1.5] minimizes squared error of a finite-ensemble Cartan training mean',
              'target':'own regulated Gaussian Cartan at the same positions; exactly fixed before draws',
              'train_positions':[[z.real,z.imag] for z in POSITIONS[0][:2]],
              'heldout_positions':[[[z.real,z.imag] for z in row[:2]] for row in FRESH[:2]],
              'budget':'same m, S, number of positions, and estimator within each alpha comparison; no cross-frame equal-time learning claim'}
    (out/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n',encoding='utf-8');result={};arrays={}
    with progress_run('WZW finite-ensemble calibration','Bounded one-gain learning with untouched positions and new neural draws') as run:
        result['relay_connected']=run.wait_connected(timeout=10)
        for name,model in models.items():
            expr,_=compile_expression([model['currents'][2]]*2)
            for alpha in [0.,1.05]:
                configs=[POSITIONS[0],*FRESH[:2]];targets=[];finite=[]
                for zz in configs:
                    c,_=Engine(law,[alpha],zz,28).expression(expr);s=(zz[0]-zz[1])**2
                    targets.append(c[0,0]*s);finite.append((c[0]@((1/m)**np.arange(c.shape[1])))*s)
                targets=np.array(targets);finite=np.array(finite);rows=[];seconds=0
                with run.task(f'{name} alpha={alpha:g} calibration',total=repetitions,unit='repetitions') as task:
                    for _ in range(repetitions):
                        estimates=[];t=time.perf_counter()
                        for zz in configs:
                            chunks=[conditional_cartan(name,law,alpha,m,32,rng,zz[0],zz[1])[0] for _ in range(S//32)]
                            estimates.append(np.concatenate(chunks).mean())
                        estimates=np.array(estimates);gain=np.clip(np.real(np.conj(estimates[0])*targets[0])/abs(estimates[0])**2,.5,1.5)
                        rows.append([gain,np.mean(abs(estimates[1:]-targets[1:])**2)/2,
                                     np.mean(abs(gain*estimates[1:]-targets[1:])**2)/2,
                                     np.mean(abs(gain*finite[1:]-targets[1:])**2)/2])
                        seconds+=time.perf_counter()-t;task.advance()
                rows=np.array(rows);key=f'{name}_{alpha:g}';arrays[key]=rows
                result[key]={'mean_gain':float(rows[:,0].mean()),'untrained_heldout_MSE':float(rows[:,1].mean()),
                             'trained_heldout_MSE':float(rows[:,2].mean()),'trained_heldout_MSE_repetition_SE':float(rows[:,2].std(ddof=1)/np.sqrt(repetitions)),
                             'trained_exact_finite_mean_error_squared':float(rows[:,3].mean()),'seconds':seconds}
                np.savez_compressed(out/'arrays.npz',**arrays)
    result['relay_flush_ok']=run.flush_ok
    (out/'results.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')


if __name__=='__main__':main()
