"""Frozen fresh probes, calibration-only method choice, cost tables and figures."""
from pathlib import Path
import argparse,copy,hashlib,json,sys,time
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from direct_wzw_progress import progress_run
from physical import PhysicalModel,probe_scale
from build_probes import PATTERNS
from freefields import *

FRESH=[(1.75+.12j,1.02+.25j,.44-.11j,-.07+.03j),
       (1.2-.27j,.69-.01j,.29+.17j,.06-.09j),
       (1.41+.31j,.52-.15j,.47-.13j,-.03+.06j),
       (1.37-.08j,.95+.13j,.16+.08j,-.07-.01j)]

def fresh_model(model):
    programs=[]
    for index,p in enumerate(model.programs):
        q=copy.copy(p);q.positions=np.asarray(FRESH[index%4][:len(PATTERNS[index//4])]);q._terms_cache={}
        q.base=np.asarray([(q.positions[i]-q.positions[j])**(-n) for kind,s,i,j,n in q.edges],complex)
        q.radii=np.asarray([abs(q.positions[i]-q.positions[j]) for kind,s,i,j,n in q.edges])
        programs.append(q)
    new=PhysicalModel(programs);new.scales=np.asarray([probe_scale(p,z) for p in PATTERNS for z in FRESH]);return new

def summary(values):
    a=np.asarray(values,float)
    return {'mean':float(a.mean()),'min':float(a.min()),'max':float(a.max()),'sd':float(a.std(ddof=1)) if len(a)>1 else 0.}

def construction_cost(name):
    begin=time.perf_counter();n,k=(2,3) if name=='A' else (6,1);matrix,stress,fields=recursive_wakimoto(n,k)
    t=su_basis(2);t=[t[0],-t[1],-t[2]]
    currents=[matrix_current(matrix,x if name=='A' else np.kron(x,np.eye(3))) for x in t]
    free=time.perf_counter()-begin;reduction=0.
    if name=='B':
        begin=time.perf_counter();denominator=[matrix_current(matrix,np.kron(np.eye(2),x)) for x in su_basis(3)];w=Wick()
        stress=add(stress,scale(add(*(w.normal(j,j) for j in denominator)),-.2));reduction=time.perf_counter()-begin
    return {'current_construction_seconds':free,'denominator_and_coset_seconds':reduction,'current_polynomial_terms':sum(map(len,currents)),'stress_polynomial_terms':len(stress)}

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output',required=True);args=parser.parse_args();out=Path(args.output);out.mkdir(parents=True,exist_ok=False)
    here=Path(__file__).resolve().parent;results=here/'results'
    protocol={'fresh_positions':[[[z.real,z.imag] for z in row] for row in FRESH],
              'selection':'per model and epsilon, minimize mean original calibration error across four seeds; no fresh target used',
              'candidates':['ordinary','fixed_geometry','trust_geometry','bounded_quadratic'],
              'cost_scenario':'one construction, diagram compilation, starting-error matching, one training run, 1000 repeated 52-observable queries',
              'timing_batches':12,'queries_per_timing_batch':200,
              'source_commit':'6aab579','this_script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              'program_hashes':{n:hashlib.sha256((results/f'probes_main/{n}_programs.pkl').read_bytes()).hexdigest() for n in ['A','B']}}
    (out/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n')
    models={n:PhysicalModel.load(results/'probes_main',n) for n in ['A','B']};fresh={n:fresh_model(m) for n,m in models.items()};target=models['A'].evaluate();fresh_target=fresh['A'].evaluate()
    result={'selection':[],'cost':{},'all_runs':[]};arrays={'fresh_target':fresh_target};program_stats=json.loads((results/'probes_main/compilation.json').read_text())
    with progress_run('Same theory: final comparison','CPU fresh held-out physical probes, matched task cost and scientific figures') as run:
        result['relay_connected']=run.wait_connected(timeout=10)
        with run.task('Actual forward and differentiation costs',total=2,unit='models') as task:
            for name,model in models.items():
                cost=construction_cost(name);forward=[];jacobian=[];initialization=[]
                for batch in range(12):
                    eta=np.full(len(model.fields),.002*(batch+1));begin=time.perf_counter()
                    for _ in range(200):model.evaluate(eta)
                    forward.append((time.perf_counter()-begin)/200);begin=time.perf_counter()
                    for _ in range(200):model.evaluate(eta,jacobian=True)
                    jacobian.append((time.perf_counter()-begin)/200)
                for _ in range(4):
                    begin=time.perf_counter()
                    for x in np.linspace(-.2,.2,161):model.distance(model.evaluate(np.full(len(model.fields),x),.01),target,model.train)
                    initialization.append(time.perf_counter()-begin)
                cost.update(forward_seconds=summary(forward),value_jacobian_seconds=summary(jacobian),initialization_grid_seconds=summary(initialization),
                    diagram_compilation_seconds=sum(row['compile_seconds'] for row in program_stats[name]),
                    numeric_program_bytes=sum(p.bytes for p in model.programs),cached_terms_bytes=sum(sum(v.nbytes for v in p._terms_cache.values()) for p in model.programs),
                    dense_exponent_multiplications=sum(p.powers.size for p in model.programs),
                    exponentials_per_query=sum(len(p.coefficients) for p in model.programs),
                    dense_jacobian_multiplications=sum(p.powers.size for p in model.programs))
                result['cost'][name]=cost;task.advance()
        rows=[];regular=json.loads((results/'response_main/results.json').read_text())
        for row in regular['training']:
            rows.append({'model':row['model'],'epsilon':row['epsilon'],'seed':row['seed'],'method':row['mode'],'eta':row['eta_final'],'training_seconds':row['seconds']})
        for directory,method in [('trust_main','trust_geometry'),('bounded_main','bounded_quadratic')]:
            data=json.loads((results/directory/'results.json').read_text())
            for row in data['runs']:
                if row['information']!='discovery':continue
                rows.append({'model':row['model'],'epsilon':row['epsilon'],'seed':row['seed'],'method':method,'eta':row['final_eta'],'training_seconds':row['seconds']})
        with run.task('Fresh held-out physical predictions',total=len(rows),unit='fits') as task:
            for row in rows:
                name=row['model'];model=models[name];value=model.evaluate(row['eta'],row['epsilon']);new=fresh[name].evaluate(row['eta'],row['epsilon'])
                row.update(calibration_error=model.distance(value,target,model.cal),original_heldout_error=model.distance(value,target,model.test),fresh_error=model.distance(new,fresh_target))
                cost=result['cost'][name]
                row['scenario_total_seconds']=cost['current_construction_seconds']+cost['denominator_and_coset_seconds']+cost['diagram_compilation_seconds']+cost['initialization_grid_seconds']['mean']+row['training_seconds']+1000*cost['forward_seconds']['mean']
                result['all_runs'].append(row);task.advance()
        for epsilon in [0.,.01,.04]:
            for name in ['A','B']:
                candidates=[r for r in rows if r['epsilon']==epsilon and r['model']==name]
                methods=sorted(set(r['method'] for r in candidates));best=min(methods,key=lambda m:np.mean([r['calibration_error'] for r in candidates if r['method']==m]))
                selected=[r for r in candidates if r['method']==best]
                result['selection'].append({'model':name,'epsilon':epsilon,'method':best,**{k:summary([r[k] for r in selected]) for k in ['calibration_error','original_heldout_error','fresh_error','training_seconds','scenario_total_seconds']}})
        result['fresh_exact_pair_distance']=fresh['A'].distance(fresh['A'].evaluate(),fresh['B'].evaluate())
        # Nonzero cutoff settings only: e=0 is an exact-law calibration control,
        # not a finite Fourier realization or a claim of free infinite width.
        result['observed_cost_frontier']=[]
        for tolerance in [.5,1.,2.]:
            for name in ['A','B']:
                eligible=[r for r in result['selection'] if r['model']==name and r['epsilon']>0 and r['fresh_error']['max']<=tolerance]
                best=min(eligible,key=lambda r:r['scenario_total_seconds']['mean']) if eligible else None
                result['observed_cost_frontier'].append({'model':name,'fresh_error_tolerance':tolerance,'resolved':best is not None,'epsilon':None if best is None else best['epsilon'],'scenario_seconds':None if best is None else best['scenario_total_seconds']['mean']})
        with run.task('Scientific figures',total=3,unit='figures') as task:
            plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':130})
            distance=json.loads((results/'distance_pilot/results.json').read_text())
            fig,ax=plt.subplots(1,2,figsize=(11,4.1))
            for kind in ['derivative','boson_coefficient','wrong_composite','background','ghost_contraction']:
                rr=[r for r in distance['negative_controls'] if r['kind']==kind]
                ax[0].loglog([r['delta'] for r in rr],[r['distance'] for r in rr],'-o',ms=3,label=kind.replace('_',' '))
            ax[0].axhline(1e-9,color='.5',ls=':',label='declared numerical tolerance');ax[0].set(xlabel='coefficient or covariance perturbation',ylabel='fixed physical-probe distance');ax[0].legend(fontsize=7)
            rr=regular['regulator_curve'];rr=[r for r in rr if 0<r['epsilon']<=.04]
            for name,label in [('A','direct A: target error'),('B','coset B: target error'),('pair_distance','A–B distance')]:ax[1].loglog([r['epsilon'] for r in rr],[r[name] for r in rr],'-o',label=label)
            ax[1].set(xlabel='Abel cutoff parameter',ylabel='fixed probe error');ax[1].legend(fontsize=8)
            fig.tight_layout();fig.savefig(out/'physical_distance.png');fig.savefig(out/'physical_distance.pdf');plt.close(fig);task.advance()
            fig,ax=plt.subplots(1,3,figsize=(14,4.1))
            for name in ['A','B']:
                s=np.asarray(regular['geometry'][name]['singular_values']);ax[0].semilogy(np.arange(1,len(s)+1),s*s,'-o',label=name)
                for mode,ls in [('ordinary','--'),('fixed_geometry',':')]:
                    r=next(r for r in regular['training'] if r['model']==name and r['epsilon']==.01 and r['mode']==mode);tr=np.asarray(r['trajectory']);ax[1].semilogy(tr[:,0],tr[:,2],ls,label=f'{name}: {mode.replace("_"," ")}')
                bounded=json.loads((results/'bounded_main/results.json').read_text());barrays=np.load(results/'bounded_main/arrays.npz');r=next(r for r in bounded['runs'] if r['model']==name and r['epsilon']==.01 and r['information']=='discovery');tr=barrays[r['array_key']];ax[1].semilogy(tr[:,0],tr[:,2],'-',label=f'{name}: bounded quadratic')
                local=json.loads((results/'local_dynamics/results.json').read_text());rr=[r for r in local['rows'] if r['model']==name];ax[2].loglog([r['amplitude'] for r in rr],[r['relative_linearization_error'] for r in rr],'-o',label=name)
            ax[0].set(xlabel='nonzero response mode',ylabel='physical response eigenvalue');ax[0].legend();ax[1].set(xlabel='gradient / local quadratic step',ylabel='held-out error, cutoff 0.01');ax[1].legend(fontsize=7);ax[2].set(xlabel='initial log-covariance perturbation',ylabel='relative error of linear dynamics');ax[2].legend();fig.tight_layout();fig.savefig(out/'response_and_learning.png');fig.savefig(out/'response_and_learning.pdf');plt.close(fig);task.advance()
            sampling=json.loads((results/'sampling_analysis/results.json').read_text());fig,ax=plt.subplots(1,2,figsize=(11,4.1))
            for name in ['A','B']:
                for method,ls in [('literal_conditional','--'),('angular_u_statistic','-')]:
                    rr=[r for r in sampling['rows'] if r['model']==name and r['method']==method];ax[0].loglog([r['width'] for r in rr],[r['standard_error'][0] for r in rr],ls+'o',label=f'{name}: {method.replace("_"," ")}')
                selected=[r for r in result['selection'] if r['model']==name and r['epsilon']>0]
                ax[1].plot([r['scenario_total_seconds']['mean'] for r in selected],[r['fresh_error']['mean'] for r in selected],'o-',label=name)
                for r in selected:ax[1].annotate(f"cutoff {r['epsilon']}",(r['scenario_total_seconds']['mean'],r['fresh_error']['mean']),xytext=(5,5),textcoords='offset points',fontsize=8)
            ax[0].set(xlabel='Fourier width per elementary field',ylabel='real standard error (4096 ensembles)');ax[0].legend(fontsize=7);ax[1].set(xlabel='setup + training + 1000 probe banks (CPU seconds)',ylabel='fresh physical error');ax[1].legend();fig.tight_layout();fig.savefig(out/'sampling_and_cost.png');fig.savefig(out/'sampling_and_cost.pdf');plt.close(fig);task.advance()
    result['relay_flush_ok']=run.flush_ok;np.savez_compressed(out/'arrays.npz',**arrays);(out/'summary.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({'selection':result['selection'],'frontier':result['observed_cost_frontier']},indent=2))

if __name__=='__main__':main()
