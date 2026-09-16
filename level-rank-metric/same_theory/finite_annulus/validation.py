"""Five distinct calibration/extrapolation arms in the frozen physical metric."""
from pathlib import Path
import argparse,hashlib,json,sys,time
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
from direct_wzw_progress import progress_run
from kernels import FiniteModel,kernel,direct_kernel,Law,cartan_reference
from physical import PhysicalModel
from final_validation import vector,ward
from train_extrapolated import fit,FixedParameters
from extrapolate_regulator import Extrapolated
from build_probes import PATTERNS,POSITIONS


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--protocol',required=True);ap.add_argument('--output',required=True);args=ap.parse_args()
    path=Path(args.protocol);protocol=json.loads(path.read_text());out=Path(args.output);out.mkdir(parents=True,exist_ok=False)
    (out/'protocol.json').write_bytes(path.read_bytes())
    result={'protocol_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'rows':[],'kernels':[]};arrays={}
    root=Path(__file__).resolve().parents[1]
    models={n:PhysicalModel.load(root/'results/probes_main',n) for n in ['A','B']}
    fresh=[tuple(complex(*x) for x in row) for row in protocol['fresh_positions']]
    target=models['A'].evaluate();fresh_target=vector(models['A'],fresh)
    result['maximum_derivative_order']=max(int(p.orders.max()) for model in models.values() for p in model.programs if len(p.orders))
    with progress_run('Finite annulus: physical validation','CPU five-arm comparison, fresh components and Ward probes') as run:
        result['relay_connected']=run.wait_connected(timeout=10)
        with run.task('Finite endpoints and distinct learning arms',total=len(protocol['settings'])*2,unit='settings') as task:
            for setting in protocol['settings']:
                for name,base in models.items():
                    finite=FiniteModel(base,setting['ir'],setting['uv']);extra=Extrapolated(finite);eps=setting['epsilon']
                    eta0=.02*np.random.default_rng(protocol['initial_seed']).uniform(-1,1,len(base.fields))
                    indices=np.union1d(base.train,base.cal)
                    withheld_bank=np.asarray([j for j in range(len(target)) if (j%len(base.programs))//len(POSITIONS) in [1,6,8]])
                    indices=np.setdiff1d(indices,withheld_bank)
                    assert not np.intersect1d(indices,withheld_bank).size
                    raw_eta,raw_trace,raw_stats=fit(finite,target,eta0.copy(),eps,indices)
                    ext_eta,ext_trace,ext_stats=fit(extra,target,eta0.copy(),eps,indices)
                    arms=[('canonical_untrained',finite,None),('perturbed_initial',finite,eta0),
                          ('raw_trained',finite,raw_eta),('untrained_extrapolated',extra,None),
                          ('trained_through_extrapolation',extra,ext_eta)]
                    for label,model,eta in arms:
                        start=time.perf_counter();value=model.evaluate(eta,eps);new=vector(model,fresh,eta,eps)
                        checks=[ward(FixedParameters(model,eta),eps,complex(*d)) for d in protocol['ward_separations']]
                        withheld=np.asarray([j*len(fresh)+i for j in [1,6,8] for i in range(len(fresh))]);withheld=np.r_[withheld,withheld+len(fresh_target)//2]
                        row={'setting':setting['name'],'model':name,'arm':label,
                             'fixed_metric_error':base.distance(value,target),
                             'fresh_relative_error':float(np.linalg.norm(new-fresh_target)/np.linalg.norm(fresh_target)),
                             'fresh_withheld_component_rms':float(np.linalg.norm((new-fresh_target)[withheld])/np.sqrt(len(withheld))),
                             'ward':checks,'ward_max':{key:max(r[key] for r in checks) for key in ['three','four','TJJ']},
                             'evaluation_seconds':time.perf_counter()-start,'eta':None if eta is None else eta.tolist()}
                        if label=='raw_trained':row['fit']=raw_stats
                        if label=='trained_through_extrapolation':row['fit']=ext_stats
                        result['rows'].append(row);arrays[f"{setting['name']}_{name}_{label}"]=new
                    arrays[f"{setting['name']}_{name}_raw_trace"]=raw_trace;arrays[f"{setting['name']}_{name}_extrapolated_trace"]=ext_trace
                    task.advance();(out/'results.json').write_text(json.dumps(result,indent=2)+'\n')
        with run.task('Independent p and x kernel integrals',total=6,unit='settings') as task:
            for ir,uv,eps in [(.001,80,.1),(.001,1000,.1),(.001,80,.000125),(1e-5,1600000,.000125),(.001,1000,.075),(.001,1000,.0375)]:
                law=Law(ir,uv,eps);d=1+.05j
                row={'ir':ir,'uv':uv,'epsilon':eps,'L':law.L,'Z':law.Z,'epsilon_times_UV':eps*uv,'orders':[]}
                for order in range(1,result['maximum_derivative_order']+1):
                    val,err,route=kernel(order,abs(d),ir,uv,eps)
                    entry={'order':order,'value':val,'absolute_error_bound_or_quad_estimate':err,'route':route}
                    if uv<2000:
                        other,e2=direct_kernel(order,abs(d),ir,uv,eps,'x');entry['independent_x_difference']=abs(val-other)
                    row['orders'].append(entry)
                row['cartan']={n:{k:[v.real,v.imag] if isinstance(v,complex) else v for k,v in cartan_reference(n,law,8192,1.3+.1j,.3+.05j).items()} for n in ['A','B']}
                result['kernels'].append(row);task.advance()
    result['relay_flush_ok']=run.flush_ok;np.savez_compressed(out/'arrays.npz',**arrays)
    (out/'results.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':main()
