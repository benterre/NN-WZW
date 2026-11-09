"""The three established workloads, newly measured in18 sequential fresh workers."""
from common import *
import argparse
from concurrent.futures import ThreadPoolExecutor
import gc
import pickle
import subprocess
import time
import psutil
from benchmark_study import single_model,numerical_bank
from pair_gain_adapter import pair_program
from population import PopulationBank
from calibration_study import bounded_fit

def status(name,L,rep,phase):
    write(f'scratch/status_{name}_L{L}_rep{rep}.json',dict(phase=phase))

def prepare(reporter):
    from continuum_checks import continuum_moment
    model=adapter.models()['W'];values={}
    with reporter.task('Generate independent common continuum benchmark labels',total=2,unit='banks') as task:
        for label,positions in [('historical',POSITIONS),('fresh',FRESH)]:
            complex_values=np.array([continuum_moment(model,pattern,z[:len(pattern)])*adapter.engineering_factor(pattern,z) for pattern in PATTERNS for z in positions])
            values[label]=adapter.realify(complex_values);task.advance()
    write('reference_labels.json',dict(values=values,source='Existing independent continuum evaluator applied newly to the fixed original and fresh banks',patterns=PATTERNS,positions=POSITIONS,fresh_positions=FRESH))

def worker(name,L,rep):
    refs=read('reference_labels.json')['values'];reference=np.array(refs['historical']);fresh_ref=np.array(refs['fresh'])
    phase={};start=time.perf_counter();cpu=time.process_time()
    status(name,L,rep,'Current construction and affine preprocessing')
    model=single_model(name,phase)
    status(name,L,rep,'Gain and finite-moment compilation')
    mark=time.perf_counter();programs=[pair_program(adapter.compile_gains(model,pattern)) for pattern in PATTERNS]
    phase['finite_moment_and_gain_compilation']=time.perf_counter()-mark
    cache_bytes=sum(len(pickle.dumps(program,protocol=5)) for program in programs)
    status(name,L,rep,'Original-position radial integration')
    mark=time.perf_counter();bank=numerical_bank(name,programs,P,POSITIONS,L);bank.reference=reference
    phase['radial_setup_and_population_coefficients']=time.perf_counter()-mark
    canonical=bank.evaluate(np.zeros(bank.n_parameters))
    status(name,L,rep,'Unchanged bounded calibration')
    mark=time.perf_counter();theta,trace,ys,fit=bounded_fit(bank,reference,np.zeros(bank.n_parameters),P['train_real'],P)
    phase['all_optimizer_work']=time.perf_counter()-mark
    status(name,L,rep,'Changing-parameters cached workload')
    mark=time.perf_counter()
    for _ in range(3):bank.evaluate(theta)
    phase['warmup_changing_parameters']=time.perf_counter()-mark
    mark=time.perf_counter()
    for _ in range(1000):bank.evaluate(theta)
    phase['changing_parameters_1000_calls']=time.perf_counter()-mark
    mark=time.perf_counter();canonical_coefficients=bank.polynomial(np.zeros(bank.n_parameters))
    phase['canonical_output_coefficient_collection']=time.perf_counter()-mark
    # Match the previous harness: collection followed directly by1000 calls.
    status(name,L,rep,'Fixed-parameters cached workload')
    mark=time.perf_counter()
    for _ in range(1000):np.polynomial.polynomial.polyval(1/L,canonical_coefficients)
    phase['fixed_parameters_1000_calls']=time.perf_counter()-mark
    status(name,L,rep,'Fresh-position integration and evaluation')
    mark=time.perf_counter();fresh=numerical_bank(name,programs,P,FRESH,L);fresh.reference=fresh_ref
    predicted=fresh.evaluate(theta)
    phase['fresh_position_integration_and_evaluation']=time.perf_counter()-mark
    value=bank.evaluate(theta)
    target_from_coeff=np.polynomial.polynomial.polyval(1/L,canonical_coefficients)
    coeff_check=float(np.linalg.norm(adapter.realify(target_from_coeff)-canonical)/max(1,np.linalg.norm(canonical)))
    assert coeff_check<1e-10
    memory=psutil.Process().memory_info();production=read('PROTOCOL.json')['full_calculation_phases']
    row=dict(name=name,L=L,rep=rep,alpha=0.,epsilon_B=EPS,regulator='R3',phase_seconds=phase,
        full_calculation_seconds=sum(phase[k] for k in production),changing_parameters_seconds=phase['changing_parameters_1000_calls'],
        fixed_parameters_seconds=phase['fixed_parameters_1000_calls'],production_task_phases=production,
        worker_elapsed_excluding_startup_seconds=time.perf_counter()-start,worker_CPU_seconds=time.process_time()-cpu,
        fitted_theta=theta,fit=fit,final_original_RMS=float(np.linalg.norm(value-reference)/np.sqrt(104)),
        final_fresh_RMS=float(np.linalg.norm(predicted-fresh_ref)/np.sqrt(104)),
        fresh_relative_error=float(np.linalg.norm(predicted-fresh_ref)/np.linalg.norm(fresh_ref)),
        gate_relative_error=P['timing']['gate_relative_bank'],gate_pass=bool(np.linalg.norm(predicted-fresh_ref)/np.linalg.norm(fresh_ref)<=P['timing']['gate_relative_bank']),
        canonical_coefficient_crosscheck=coeff_check,compiled_cache_serialized_bytes=cache_bytes,
        integrated_component_bytes=bank.loaded_bytes,canonical_coefficient_bytes=canonical_coefficients.nbytes,
        canonical_polynomial_degree=len(canonical_coefficients)-1,graph_nodes=sum(len(p.graph.nodes) for p in programs),
        gain_signature_counts=[len(p.exponents) for p in programs],calibration_parameters=bank.n_parameters,
        Gaussian_output_amplitudes=(3 if name=='W' else 35)*L,shared_frequency_phase_coordinates=3*L,
        RSS_bytes=memory.rss,peak_working_set_bytes=getattr(memory,'peak_wset',None),
        thread_counts={k:os.environ[k] for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS')},
        source_sha256=sha(__file__),new_measurement=True)
    write(f'workers/{name}_L{L}_rep{rep}.json',row)
    status(name,L,rep,'Completed')

def busy_workers():
    found=[]
    for process in psutil.process_iter(['pid','name']):
        try:
            if process.pid==os.getpid():continue
            scripts=[a for a in process.cmdline() if a.lower().endswith('.py')]
            if scripts and sum(process.cpu_times()[:2])>.1:
                script=Path(scripts[-1]);text=str(script).lower()
                if ('wzw' in text or 'heatmap' in text or 'run_tt_' in text) and script.name not in ('timing.py',):
                    found.append(dict(pid=process.pid,script=script.name,CPU_seconds=sum(process.cpu_times()[:2])))
        except (psutil.AccessDenied,psutil.NoSuchProcess):pass
    return found

def run(reporter,limit=None):
    if not (HERE/'reference_labels.json').exists():prepare(reporter)
    jobs=[(n,L,rep) for rep in range(3) for L in (1,1000,1000000) for n in ('W','C')]
    rows=read('timing_workers.json') if (HERE/'timing_workers.json').exists() else []
    completed={(r['name'],r['L'],r['rep']) for r in rows}
    remaining=[j for j in jobs if j not in completed]
    if limit:remaining=remaining[:limit]
    assert not busy_workers(),('Other scientific work is active',busy_workers())
    write('timing_quiet_start.json',dict(other_scientific_workers=[],sequential=True,math_threads=1,OS_cache_flushed=False,
        affinity_or_boost_controlled=False,background_OS_services_controlled=False))
    with reporter.task('Fresh sequential timing workers',total=len(remaining) if remaining else None,unit='workers') as task:
        for name,L,rep in remaining:
            assert not busy_workers(),('Other scientific work began',busy_workers())
            status_path=HERE/f'scratch/status_{name}_L{L}_rep{rep}.json'
            def invoke():
                started=time.perf_counter()
                result=subprocess.run([sys.executable,str(Path(__file__).resolve()),'--worker',name,'--width',str(L),'--rep',str(rep)],capture_output=True,text=True)
                ended=time.perf_counter()
                if result.returncode:
                    write(f'scratch/failure_{name}_L{L}_rep{rep}.json',dict(stderr=result.stderr[-6000:],stdout=result.stdout[-1000:]))
                    raise RuntimeError('Timing worker failed; inspect scoped failure record.')
                return ended-started
            with ThreadPoolExecutor(max_workers=1) as pool:
                future=pool.submit(invoke);last=None
                while not future.done():
                    if status_path.exists():
                        try:phase=json.loads(status_path.read_text())['phase']
                        except (json.JSONDecodeError,PermissionError):phase=None
                        if phase and phase!=last:
                            task.update(description=f'{name}, L={L}, repeat={rep+1}: {phase}');last=phase
                    time.sleep(.5)
                wall=future.result()
            row=read(f'workers/{name}_L{L}_rep{rep}.json')
            row['launch_to_exit_seconds']=wall
            row['startup_reference_load_and_worker_IO_seconds']=wall-row['worker_elapsed_excluding_startup_seconds']
            row['full_calculation_including_startup_and_IO_seconds']=row['full_calculation_seconds']+row['startup_reference_load_and_worker_IO_seconds']
            rows.append(row);write('timing_workers.json',rows)
            print(json.dumps(dict(name=name,L=L,rep=rep,full_seconds=row['full_calculation_seconds'],changing_seconds=row['changing_parameters_seconds'],fixed_seconds=row['fixed_parameters_seconds'])),flush=True)
            task.advance()

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--worker',choices=['W','C']);parser.add_argument('--width',type=int);parser.add_argument('--rep',type=int,default=0)
    parser.add_argument('--limit',type=int);args=parser.parse_args()
    if args.worker:worker(args.worker,args.width,args.rep);return
    freeze();environment();started=time.perf_counter()
    with progress_run('R3 alpha0 fresh cost measurements','Three workloads at three widths, three sequential repetitions',close_timeout=None) as reporter:
        connected=reporter.wait_connected(timeout=10);run(reporter,args.limit)
    write('timing_execution.json',dict(seconds=time.perf_counter()-started,relay_connected=connected,relay_flush_ok=reporter.flush_ok,
        shutdown_timeout=reporter.shutdown_timeout_used,source_sha256=sha(__file__),workers_completed=len(read('timing_workers.json'))))
if __name__=='__main__':main()
