"""Measure the complete selected CPU task in separate fresh worker processes."""
from pathlib import Path
import argparse,json,subprocess,sys,time
import numpy as np
from scipy.optimize import brentq
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from direct_wzw_progress import progress_run
from freefields import *
from diagrams import compile_diagrams,Program
from build_probes import PATTERNS,POSITIONS
from physical import PhysicalModel
from refine_learning import descent
from final_validation import NEW,vector

def worker(name,start_error,refined=False):
    root=Path(__file__).resolve().parent/'results';target=np.load(root/'response_main/arrays.npz')['target'];fresh_target=np.load(root/'final_validation/arrays.npz')['target'];begin=time.perf_counter();phase={}
    n,k=(2,3) if name=='A' else (6,1);matrix,stress,fields=recursive_wakimoto(n,k);t=su_basis(2);t=[t[0],-t[1],-t[2]]
    currents=[matrix_current(matrix,x if name=='A' else np.kron(x,np.eye(3))) for x in t];phase['current_construction']=time.perf_counter()-begin
    mark=time.perf_counter()
    if name=='B':
        denominator=[matrix_current(matrix,np.kron(np.eye(2),x)) for x in su_basis(3)];w=Wick();stress=add(stress,scale(add(*(w.normal(j,j) for j in denominator)),-.2))
    phase['denominator_normal_ordering_and_reduction']=time.perf_counter()-mark;mark=time.perf_counter();ops={i:p for i,p in enumerate(currents)};ops['T']=stress;programs=[]
    for pattern in PATTERNS:
        ds,_=compile_diagrams([ops[p] for p in pattern])
        programs.extend(Program(ds,z[:len(pattern)],fields) for z in POSITIONS)
    model=PhysicalModel(programs);phase['wick_compilation_and_fixed_metric']=time.perf_counter()-mark;mark=time.perf_counter();epsilon=.000125 if refined else .0005
    if refined:
        from extrapolate_regulator import Extrapolated
        model=Extrapolated(model)
    indices=np.union1d(model.train,model.cal) if refined else model.train
    objective=lambda x:model.distance(model.evaluate(np.full(len(fields),x),epsilon),target,indices)-start_error
    grid=np.linspace(-.2,.2,161);vals=[objective(x) for x in grid];roots=[brentq(objective,grid[j],grid[j+1]) for j in range(len(grid)-1) if vals[j]*vals[j+1]<0]
    initial=np.full(len(fields),min(roots,key=abs));phase['regulator_setup_and_start_matching']=time.perf_counter()-mark;mark=time.perf_counter()
    if refined:
        from train_extrapolated import fit
        eta,trace,stats=fit(model,target,initial,epsilon,indices)
        stats['last_iteration']=stats['iterations']
    else:trace,eta,stats=descent(model,target,initial,epsilon,160,indices,method='bounded_quadratic')
    phase['all_training_work']=time.perf_counter()-mark;mark=time.perf_counter()
    for _ in range(1000):model.evaluate(eta,epsilon)
    phase['1000_repeated_banks']=time.perf_counter()-mark;mark=time.perf_counter();fresh=vector(model,NEW,eta,epsilon);phase['fresh_test_bank']=time.perf_counter()-mark
    result={'refined':refined,'model':name,'start_error':start_error,'epsilon':epsilon,'phase_seconds':phase,'total_in_process_seconds':time.perf_counter()-begin,
        'relative_fresh_error':float(np.linalg.norm(fresh-fresh_target)/np.linalg.norm(fresh_target)),'absolute_fresh_error':float(np.linalg.norm(fresh-fresh_target)/np.sqrt(len(fresh))),
        'actual_training_iterations':stats['last_iteration'],'training_forward_calls':stats['forward_calls'],'array_bytes':sum(p.bytes for p in programs)}
    try:
        import psutil
        memory=psutil.Process().memory_info();result['resident_bytes']=memory.rss;result['peak_working_set_bytes']=getattr(memory,'peak_wset',None)
    except ImportError:result['memory_limitation']='psutil not installed; numerical array storage is reported'
    return result

def main():
    p=argparse.ArgumentParser();p.add_argument('--output');p.add_argument('--worker',choices=['A','B']);p.add_argument('--start-error',type=float,default=.05);p.add_argument('--refined',action='store_true');args=p.parse_args()
    if args.worker:print(json.dumps(worker(args.worker,args.start_error,args.refined)));return
    if not args.output:p.error('--output is required')
    out=Path(args.output);out.mkdir(parents=True,exist_ok=False);protocol={'refined':args.refined,'epsilon':.000125 if args.refined else .0005,'start_errors':[.045,.05,.055],'steps':160,'method':'regularized_bounded_quadratic' if args.refined else 'bounded_quadratic','prior_penalty':1e-6 if args.refined else 0.,'training_information':'discovery plus calibration' if args.refined else 'discovery','queries':1000,'worker_processes':'fresh and sequential; interpreter startup timed separately','fixed_fresh_bank':'final_validation.NEW'}
    (out/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n');result={'runs':[]}
    with progress_run('Same theory: matched full cost','CPU construction, exact contractions, training and 1000 physical queries') as run:
        result['relay_connected']=run.wait_connected(timeout=10)
        with run.task('Fresh-process matched physical tasks',total=6,unit='tasks') as task:
            for error in protocol['start_errors']:
                for name in ['A','B']:
                    begin=time.perf_counter();completed=subprocess.run([sys.executable,str(Path(__file__).resolve()),'--worker',name,'--start-error',str(error)]+(['--refined'] if args.refined else []),capture_output=True,text=True,check=True)
                    row=json.loads(completed.stdout);row['including_interpreter_startup_seconds']=time.perf_counter()-begin;result['runs'].append(row);task.advance()
                    (out/'results.json').write_text(json.dumps(result,indent=2)+'\n')
    result['relay_flush_ok']=run.flush_ok;(out/'results.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))

if __name__=='__main__':main()
