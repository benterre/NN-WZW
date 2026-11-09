"""Frozen inputs and utilities for the new alpha-zero sampling/cost run."""
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
from pathlib import Path
import csv
import hashlib
import importlib.metadata as md
import json
import platform
import sys
import numpy as np
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
OLD=ROOT/'current-direct-coset-20261022-v1';SCRATCH=HERE/'scratch'
sys.path[:0]=[str(OLD),str(ROOT)]
import ensemble_adapter as adapter
from run_study import PATTERNS,POSITIONS,FRESH
from direct_wzw_progress import progress_run
P=json.loads((OLD/'protocol.json').read_text())
GRID_SOURCE=ROOT/'section4-calibration-loggrid-20261106-v1/PROTOCOL.json'
WIDTHS=json.loads(GRID_SOURCE.read_text())['widths']
EPS=P['epsilons']['symmetric'];NSAMP=4096
ESTIMATORS=('amplitude conditional','radius conditional','residual radial')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def default(v):
    if isinstance(v,complex):return [v.real,v.imag]
    if isinstance(v,np.ndarray):return v.tolist()
    if isinstance(v,np.generic):return v.item()
    raise TypeError(type(v).__name__)
def write(name,value):
    path=HERE/name;path.parent.mkdir(exist_ok=True,parents=True)
    path.write_text(json.dumps(value,indent=2,default=default,allow_nan=False)+'\n',encoding='utf-8')
def read(name):return json.loads((HERE/name).read_text())
def csvwrite(name,rows):
    with (HERE/name).open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
def protected_files():
    paths=[]
    for root in (ROOT,ROOT.parent/'WZW-project-notes'):
        for directory,subdirs,files in os.walk(root):
            subdirs[:]=[d for d in subdirs if d not in ('.git','.venv','__pycache__','node_modules','scratch','build')]
            paths.extend(Path(directory)/n for n in files if Path(n).suffix.lower() in ('.tex','.ltx','.sty','.cls','.bib'))
    return {str(p):sha(p) for p in sorted(paths)}
def freeze():
    numerical={k:sha(ROOT/k) for k in P['current_numerical_source_hashes']}
    assert numerical==P['current_numerical_source_hashes'],'Current law source differs from the saved campaign.'
    assert len(WIDTHS)==255 and WIDTHS==sorted(set(WIDTHS)) and WIDTHS[0]==1 and WIDTHS[-1]==1000000
    modules=['conditional_noise.py','radial_cartan.py','ensemble_adapter.py','pair_gain_adapter.py',
             'population.py','benchmark_study.py','calibration_study.py','run_study.py']
    protocol=dict(date='2026-11-09',regulator='R3 / symmetric',epsilon_B=EPS,alpha=0.,endpoints=[.01,1000.],
        presentations=['W','C'],sampling_theta='canonical zero gains',N_samp=NSAMP,
        widths=WIDTHS,width_grid_source=str(GRID_SOURCE.relative_to(ROOT)),width_grid_source_sha256=sha(GRID_SOURCE),
        current_law=P['law'],normalizers=P['normalizers'],stress='unchanged same-parent affine P-D',
        observable='(z-w)^2 J3(z) J3(w)',positions=[[1.3,.1],[.3,.05]],continuum_mean=[1.5,0.],metric='I_2/2',
        estimators=ESTIMATORS,mean_and_SE='Population mean and integrated estimator covariance; SE assumes4096 independent complete estimates; no4096-network-per-width simulation claimed',
        quadrature_orders=[24,40,56],sobol_powers=[16,18],sobol_replicates=4,
        sobol_seeds=[2026110901+i for i in range(4)],
        optional_refinement='If amplitude covariance order-change exceeds2%, add power20 once with the same four independent scrambles; retain all records',
        timing_widths=[1,1000,1000000],timing_repeats=3,timing_threads=1,warmup_calls=3,bank_calls=1000,
        timing_workloads=['Full calculation','Changing parameters','Fixed parameters'],
        full_calculation_phases=['current_construction','denominator_affine_preprocessing','finite_moment_and_gain_compilation',
            'radial_setup_and_population_coefficients','all_optimizer_work','fresh_position_integration_and_evaluation'],
        changing_parameters='1000 gain-dependent104-real-coordinate bank evaluations at final fitted gains, rebuilding gain contractions each call; gains admitted but fixed during timed loop, as in established workload',
        fixed_parameters='1000 inverse-width polynomial contractions of52 complex canonical observables after gains fixed at zero and coefficients collected',
        timing_exclusions=['interpreter/import startup','reference-label generation/load','relay','benchmark warmup/repeated loops','cache-size serialization','hyperparameter search','separate symmetry/accuracy campaigns'],
        fit={k:P[k] for k in ('iterations','theta_bound','physical_step_cap','penalty','train_real','held_real')},
        timing_gate_relative_fresh_error=P['timing']['gate_relative_bank'],
        source_numerical=numerical,source_drivers={str((OLD/n).relative_to(ROOT)):sha(OLD/n) for n in modules},
        all_numerical_results_new=True,archived_measurements_imported=False,manuscript_and_LaTeX_edits=False)
    path=HERE/'PROTOCOL.json';plain=json.loads(json.dumps(protocol,default=default))
    if path.exists():assert read('PROTOCOL.json')==plain
    else:write('PROTOCOL.json',plain)
    if not (HERE/'PROTECTED_FILES.json').exists():write('PROTECTED_FILES.json',protected_files())
    return protocol
def environment():
    import psutil
    dist=md.distribution('progressrelay');direct=json.loads(dist.read_text('direct_url.json'))
    wheel=Path('C:/Users/benja/Documents/Python/ProgressBarUpdate/dist/python/progressrelay-0.1.0-py3-none-any.whl')
    write('ENVIRONMENT.json',dict(Python=platform.python_version(),executable=sys.executable,platform=platform.platform(),
        processor=platform.processor(),logical_CPUs=psutil.cpu_count(),physical_CPUs=psutil.cpu_count(logical=False),
        packages={k:md.version(k) for k in ('numpy','scipy','matplotlib','progressrelay','tqdm','rich','psutil')},
        float_mantissa_bits=np.finfo(float).nmant+1,longdouble_mantissa_bits=np.finfo(np.longdouble).nmant+1,
        trusted_wheel_hash_matches=direct['archive_info']['hashes']['sha256']==sha(wheel),
        relay_variable_presence={k:bool(os.environ.get(k)) for k in ('PROGRESS_RELAY_URL','PROGRESS_RELAY_PRODUCER_TOKEN')},CPU_only=True))
