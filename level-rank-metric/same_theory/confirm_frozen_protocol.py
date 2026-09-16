"""Prospectively hashed final-method confirmation on new starts and positions."""
from pathlib import Path
import argparse,hashlib,json,sys
import numpy as np
from scipy.optimize import brentq
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from direct_wzw_progress import progress_run
from physical import PhysicalModel
from extrapolate_regulator import Extrapolated
from train_extrapolated import fit,FixedParameters
from final_validation import vector,ward

POINTS=[(1.71+.18j,.88-.16j,.81-.19j,-.09+.03j),
        (1.39-.21j,.72+.17j,.31+.06j,-.13-.04j),
        (1.57+.16j,1.09-.12j,.29-.11j,.23-.13j),
        (1.31-.24j,.71+.23j,.24+.05j,-.1+.08j)]

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output',required=True);args=parser.parse_args()
    out=Path(args.output);out.mkdir(parents=True,exist_ok=False);here=Path(__file__).resolve().parent
    protocol={'seeds':[73013,75017,77023,79031],'epsilon':.000125,'penalty':1e-6,
              'initialization':'independent unit Gaussian parameter directions per model; matched error .05 U(.9,1.1)',
              'parameter_bound':.3,'step_bound':.02,'maximum_steps':160,
              'training':'original discovery plus calibration only',
              'new_positions':[[[z.real,z.imag] for z in row] for row in POINTS],
              'new_Ward_separations':[.065,.024,.011],
              'acceptance':'maximum relative new-bank error and each new Ward residual <= .01',
              'sources':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in here.glob('*.py')}}
    raw=(json.dumps(protocol,indent=2)+'\n').encode();digest=hashlib.sha256(raw).hexdigest()
    (out/'protocol.json').write_bytes(raw);(out/'protocol.sha256').write_text(digest+'\n')
    # All protocol/source hashes are persisted before reference or fit evaluation.
    models={name:Extrapolated(PhysicalModel.load(here/'results/probes_main',name)) for name in ['A','B']}
    target=models['A'].evaluate();fresh_target=vector(models['A'],POINTS);result={'protocol_sha256':digest,'rows':[]};arrays={'target':fresh_target}
    with progress_run('Same theory: frozen independent confirmation','CPU hashed final method, new parameter directions and unseen physical positions') as run:
        result['relay_connected']=run.wait_connected(timeout=10)
        with run.task('Independent random-direction fits',total=8,unit='fits') as task:
            for seed in protocol['seeds']:
                rng=np.random.default_rng(seed);desired=.05*rng.uniform(.9,1.1)
                for name,model in models.items():
                    indices=np.union1d(model.train,model.cal);direction=rng.normal(size=len(model.fields));direction/=np.linalg.norm(direction)
                    objective=lambda scale:model.distance(model.evaluate(scale*direction,protocol['epsilon']),target,indices)-desired
                    grid=np.linspace(0,.3/max(abs(direction)),65);values=[objective(x) for x in grid]
                    brackets=[(grid[j],grid[j+1]) for j in range(len(grid)-1) if values[j]*values[j+1]<0]
                    if not brackets:raise RuntimeError('Unable to match the declared start without changing protocol')
                    initial=brentq(objective,*brackets[0])*direction
                    eta,trace,stats=fit(model,target,initial,protocol['epsilon'],indices,penalty=protocol['penalty'])
                    prediction=vector(model,POINTS,eta,protocol['epsilon']);checks=[ward(FixedParameters(model,eta),protocol['epsilon'],d) for d in protocol['new_Ward_separations']]
                    stats.update(model=name,seed=seed,initial_eta=initial.tolist(),final_eta=eta.tolist(),matched_start_error=desired,
                                 relative_error=float(np.linalg.norm(prediction-fresh_target)/np.linalg.norm(fresh_target)),
                                 **{k+'_max_relative_residual':max(c[k] for c in checks) for k in ['three','four','TJJ']})
                    stats['passed']=max(stats[k] for k in ['relative_error','three_max_relative_residual','four_max_relative_residual','TJJ_max_relative_residual'])<=.01
                    result['rows'].append(stats);arrays[f'{name}_{seed}_trajectory']=trace;arrays[f'{name}_{seed}_prediction']=prediction;task.advance()
    result['relay_flush_ok']=run.flush_ok;result['all_passed']=all(r['passed'] for r in result['rows'])
    np.savez_compressed(out/'arrays.npz',**arrays);(out/'results.json').write_text(json.dumps(result,indent=2)+'\n')
    for name in ['A','B']:
        rows=[r for r in result['rows'] if r['model']==name]
        print(name,{k:max(r[k] for r in rows) for k in ['relative_error','TJJ_max_relative_residual','iterations']})
    print('all_passed',result['all_passed'])

if __name__=='__main__':main()
