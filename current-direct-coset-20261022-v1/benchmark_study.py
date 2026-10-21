"""Fresh sequential workers for named CURRENT population-computation workloads."""
import os
for _k in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):os.environ[_k]="1"
from pathlib import Path
import argparse
import gc
import json
import math
import pickle
import subprocess
import sys
import time
import platform
import numpy as np
import psutil
from fractions import Fraction as F
from ensemble_adapter import HERE,CURRENT,ROOT,compile_gains,operator,sha,CachedRadialEvaluator,engineering_factor
from pair_gain_adapter import pair_program
from run_study import freeze,jwrite,DATA,PATTERNS,POSITIONS,FRESH
from population import PopulationBank
from calibration_study import bounded_fit
from direct_wzw_progress import progress_run


def single_model(name,phase):
    """CURRENT constructor restricted to the requested presentation only."""
    from models import recursive,rational_basis,current,embed_matrix,affine_stress,complex_poly,content_hash
    from exact_readout import add,scale
    begin=time.perf_counter()
    dimension,level=(2,3) if name=="W" else (6,1)
    matrix,stress,lambdas=recursive(dimension,level)
    specs,scales=rational_basis(2)
    physical=matrix if name=="W" else embed_matrix(matrix,2,3)
    js=[current(physical,spec) for spec in specs]
    phase["current_construction"]=time.perf_counter()-begin
    begin=time.perf_counter()
    if name=="C":
        denominator=embed_matrix(matrix,2,3,second=True)
        td=affine_stress(denominator,2,lambdas)
        stress=add(stress,scale(td,F(-1)))
    phase["denominator_affine_preprocessing"]=time.perf_counter()-begin
    fields=[("s",s) for s in lambdas]+[("g",f"g{i}_{j}") for i in range(dimension) for j in range(i+1,dimension)]
    return dict(id="A23" if name=="W" else "B23",n=2,k=3,currents=js,current_scales=scales,
        stress=complex_poly(stress),fields=fields,lambdas=lambdas,
        readout_hash=content_hash((js,scales,stress,lambdas,specs)))


def numerical_bank(name,programs,p,positions,width):
    b=PopulationBank.__new__(PopulationBank)
    b.name=name;b.regulator="symmetric";b.alpha=0.;b.width=width;b.order=40
    b.patterns=PATTERNS;b.positions=positions;b.programs=programs
    b.n_parameters=len(programs[0].fields);b.fields=programs[0].fields
    b.factors=np.array([engineering_factor(pattern,z) for pattern in PATTERNS for z in positions])
    b.components=[];b.references=[];b.loaded_bytes=0
    pieces=[[] for _ in programs]
    for z in positions:
        ev=CachedRadialEvaluator([0.],z,ir=.01,uv=1000.,epsilon=p["epsilons"]["symmetric"],
            regulator="symmetric",order=40,max_cache_bytes=32*1024**2)
        for i,program in enumerate(programs):
            c,_,_=program.integrate(ev);pieces[i].append(c[:,:,0])
        del ev;gc.collect()
    for part in pieces:
        c=np.stack(part,axis=-1);b.components.append(c);b.loaded_bytes+=c.nbytes
    # Reference labels are loaded as the common benchmark input outside the
    # worker task clock; the launch-to-exit record includes that load.
    b.reference=np.zeros(104)
    return b


def worker(name,rep,p):
    # Fixed common target labels, loaded before the within-worker clock.
    reference=PopulationBank("W","symmetric",0.,256).reference
    fresh_reference=PopulationBank("W","symmetric",0.,256,bank="fresh").reference
    delref=gc.collect()
    phase={};start=time.perf_counter();cpu=time.process_time()
    model=single_model(name,phase)
    mark=time.perf_counter()
    programs=[pair_program(compile_gains(model,pattern)) for pattern in PATTERNS]
    phase["finite_moment_and_gain_compilation"]=time.perf_counter()-mark
    cache_bytes=sum(len(pickle.dumps(program,protocol=5)) for program in programs)
    mark=time.perf_counter();b=numerical_bank(name,programs,p,POSITIONS,256);b.reference=reference
    phase["radial_setup_and_population_coefficients"]=time.perf_counter()-mark
    mark=time.perf_counter()
    theta,trace,ys,fit=bounded_fit(b,reference,np.zeros(b.n_parameters),p["train_real"],p)
    phase["all_optimizer_work"]=time.perf_counter()-mark
    mark=time.perf_counter()
    for _ in range(p["timing"]["warmup_calls"]):b.evaluate(theta)
    phase["declared_warmup"]=time.perf_counter()-mark
    mark=time.perf_counter()
    for _ in range(p["timing"]["bank_calls"]):b.evaluate(theta)
    phase["1000_warm_population_banks"]=time.perf_counter()-mark
    mark=time.perf_counter();canonical_coefficients=b.polynomial(np.zeros(b.n_parameters))
    phase["canonical_output_coefficient_collection"]=time.perf_counter()-mark
    mark=time.perf_counter()
    for _ in range(p["timing"]["bank_calls"]):
        np.polynomial.polynomial.polyval(1/256,canonical_coefficients)
    phase["1000_warm_canonical_width_banks"]=time.perf_counter()-mark
    mark=time.perf_counter()
    for _ in range(p["timing"]["jacobian_calls"]):b.evaluate(theta,jacobian=True)
    phase["200_warm_population_Jacobians"]=time.perf_counter()-mark
    mark=time.perf_counter();fresh=numerical_bank(name,programs,p,FRESH,256);fresh.reference=fresh_reference
    predicted=fresh.evaluate(theta);phase["fresh_position_integration_and_evaluation"]=time.perf_counter()-mark
    process=psutil.Process();memory=process.memory_info()
    value=b.evaluate(theta)
    result=dict(name=name,rep=rep,L=256,alpha=0.,regulator="symmetric",phase_seconds=phase,
        within_worker_seconds=time.perf_counter()-start,within_worker_CPU_seconds=time.process_time()-cpu,
        calibrated_relative_bank_error=float(np.linalg.norm(value-reference)/np.linalg.norm(reference)),
        calibrated_fresh_relative_error=float(np.linalg.norm(predicted-fresh_reference)/np.linalg.norm(fresh_reference)),
        bank_accuracy_gate=p["timing"]["gate_relative_bank"],
        bank_accuracy_gate_pass=bool(np.linalg.norm(predicted-fresh_reference)/np.linalg.norm(fresh_reference)<=p["timing"]["gate_relative_bank"]),
        no_time_to_accuracy_when_gate_fails=True,theta=theta,fit=fit,compiled_cache_bytes=cache_bytes,
        population_component_bytes=b.loaded_bytes,graph_nodes=sum(len(x.graph.nodes) for x in programs),
        gain_signature_counts=[len(x.exponents) for x in programs],
        RSS_bytes=memory.rss,peak_working_set_bytes=getattr(memory,"peak_wset",None),
        thread_counts={k:os.environ[k] for k in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS")},
        cache_policy="fresh process/current construction and graphs; one radial setup; coefficients retained for warm calls; fresh positions integrate again",
        workload="compiled gain-dependent population expectation and Jacobian, plus separate cached canonical inverse-width coefficient contraction; not an individual-network forward",
        excluded=["relay setup/shutdown","common reference generation","scientific validation","hyperparameter search"],
        source_sha256={q.name:sha(q) for q in [Path(__file__),HERE/"ensemble_adapter.py",HERE/"pair_gain_adapter.py",HERE/"population.py",HERE/"calibration_study.py"]})
    # Supplementary warm equal-L result uses the same exact coefficient bank.
    b.width=4096
    mark=time.perf_counter()
    for _ in range(1000):b.evaluate(np.zeros(b.n_parameters))
    result["supplement_L4096_1000_warm_banks_seconds"]=time.perf_counter()-mark
    b.width=4480 if name=="W" else 384
    mark=time.perf_counter()
    for _ in range(1000):b.evaluate(np.zeros(b.n_parameters))
    result["supplement_equal_amplitude_budget"]=dict(L=b.width,Gaussian_output_amplitudes=13440,
        shared_frequency_phase_coordinates=3*b.width,calibration_parameters=b.n_parameters,
        warm_1000_population_banks_seconds=time.perf_counter()-mark,
        canonical_RMS=float(np.linalg.norm(b.evaluate()-reference)/np.sqrt(104)),
        scope="same compiled coefficients at a different integer width; compilation/radial setup costs unchanged")
    production_phases=["current_construction","denominator_affine_preprocessing",
        "finite_moment_and_gain_compilation","radial_setup_and_population_coefficients",
        "all_optimizer_work","fresh_position_integration_and_evaluation"]
    result["production_task_seconds"]=sum(phase[k] for k in production_phases)
    result["production_task_phases"]=production_phases
    result["worker_elapsed_excluding_startup_seconds"]=time.perf_counter()-start
    result["production_excludes_benchmark_loop_overhead"]=True
    return result


def active_scientific_workers():
    rows=[]
    for process in psutil.process_iter(["pid","name"]):
        try:
            if process.pid==os.getpid():continue
            args=process.cmdline()
            scripts=[a for a in args if a.endswith(".py")]
            if any(("current-direct-coset-20261022-v1" in a and not a.endswith("benchmark_study.py"))
                   or "run_current_alpha_heatmaps.py" in a or "run_tt_biphase.py" in a for a in scripts):
                # Ignore virtual-environment launcher stubs with no CPU work.
                if sum(process.cpu_times()[:2])>.1:
                    rows.append(dict(pid=process.pid,script=Path(scripts[-1]).name))
        except (psutil.AccessDenied,psutil.NoSuchProcess):pass
    return rows


def main():
    parser=argparse.ArgumentParser();parser.add_argument("--worker",choices=["W","C"]);parser.add_argument("--rep",type=int,default=0)
    args=parser.parse_args();p=freeze()
    out=DATA/"benchmark";out.mkdir(exist_ok=True)
    if args.worker:
        record=worker(args.worker,args.rep,p)
        jwrite(out/f"{args.worker}_rep{args.rep}.json",record);return
    busy=active_scientific_workers()
    if busy:
        jwrite(out/"deferred_busy.json",dict(status="not_started",workers=busy))
        raise RuntimeError("Other scientific workers still active; benchmark deferred.")
    jwrite(out/"stage_protocol.json",dict(protocol_sha256=p["protocol_sha256"],source_sha256=sha(__file__),
        repeats=3,models=["W","C"],settings=p["timing"],hardware=psutil.cpu_count(logical=True),
        platform=platform.platform(),processor=platform.processor(),Python=platform.python_version(),
        numpy=np.__version__,float_mantissa_bits=np.finfo(float).nmant+1,
        longdouble_mantissa_bits=np.finfo(np.longdouble).nmant+1,
        CPU_only=True,cold_warm_policy="fresh sequential process; three warm-up calls; no concurrent study/heatmap worker"))
    records=[];begin=time.perf_counter()
    with progress_run("Current W/C: controlled task timings",
        "Fresh sequential single-thread workers; deterministic population workload",close_timeout=5) as reporter:
        connected=reporter.wait_connected(timeout=10)
        with reporter.task("Fresh process task timings",total=6,unit="workers") as task:
            for rep in range(3):
                for name in ("W","C"):
                    mark=time.perf_counter()
                    subprocess.run([sys.executable,str(Path(__file__).resolve()),"--worker",name,"--rep",str(rep)],
                        check=True,capture_output=True,text=True)
                    record=json.loads((out/f"{name}_rep{rep}.json").read_text())
                    record["including_interpreter_startup_seconds"]=time.perf_counter()-mark
                    record["startup_label_load_and_worker_IO_seconds"]=(record["including_interpreter_startup_seconds"]-
                        record["worker_elapsed_excluding_startup_seconds"])
                    record["production_including_startup_and_IO_seconds"]=(record["production_task_seconds"]+
                        record["startup_label_load_and_worker_IO_seconds"])
                    records.append(record);jwrite(out/"results.json",records)
                    print(dict(name=name,rep=rep,seconds=record["within_worker_seconds"],
                        accuracy_gate_pass=record["bank_accuracy_gate_pass"]),flush=True)
                    task.advance()
    jwrite(out/"lifecycle.json",dict(seconds=time.perf_counter()-begin,relay_connected=connected,relay_flush_ok=reporter.flush_ok))


if __name__=="__main__":main()
