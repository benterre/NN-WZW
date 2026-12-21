"""Evaluate actual B23/B24 finite TT readouts at the saved epsilon optima.

The direct A23/A24 compressed summaries are reused. Frequency integration and
finite-index algebra are unchanged; every inverse-width power is retained.
Only compressed position-aggregated maps/mean coefficients survive the run.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
import json
from pathlib import Path
import sys
import time

import numpy as np

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parents[1]))
from wzw_progress import progress_run
from dag_engine import compile_dag, evaluate_dag
from figure_studio.tt_biphase import compiled_tt as primary_tt, configuration, REGULATORS, sha
from full_rank_moments import frequency_graph
from grid_tools import alpha_grid, width_grid
from radial_cache import CachedRadialEvaluator
from run_tt_gaussian_relative_table import json_write
from run_tt_gaussian_relative_table_P24 import compiled_tt as rank24_tt
from run_tt_pool_comparison_A23_A24 import epsilon_for as direct_epsilon, target as direct_target

OUTPUT=ROOT/"tt_coset_pool_comparison_20261020"
DIRECT=ROOT/"tt_pool_comparison_A23_A24_20261020"
MODELS=("B23","B24")
MODES=("shared","independent-pairs")


@lru_cache(maxsize=4)
def readout(model,mode):
    """Respect raw-species versus conditional-pair cache representations."""
    if model=="B23":
        expression,factor,_=primary_tt(mode)[1]
        return compile_dag(expression),factor
    expression,factor=rank24_tt(mode)[1]
    return frequency_graph(expression),factor


def epsilon_for(model,regulator):
    return direct_epsilon("A"+model[1:],regulator)


def integrate_pair(job):
    model,regulator,index,alpha,orders=job
    pair=configuration()[1]["disk_primary"][index]
    degrees=[len(readout(model,mode)[0].outputs) for mode in MODES]
    count=max(degrees)
    values=np.zeros((2,2,count,len(alpha)),complex)
    arithmetic=np.zeros_like(values.real)
    for oi,order in enumerate(orders):
        radial=CachedRadialEvaluator(alpha,pair,ir=.01,uv=1000.,epsilon=epsilon_for(model,regulator),
            regulator=regulator,order=order,max_cache_bytes=96*1024**2)
        for mi,mode in enumerate(MODES):
            graph,factor=readout(model,mode)
            coefficient,detail=evaluate_dag(graph,radial)
            values[oi,mi,:len(coefficient)]=coefficient*factor
            arithmetic[oi,mi,:len(coefficient)]=detail["roundoff_indicator"]*abs(factor)
    if not np.isfinite(values).all():
        raise FloatingPointError(f"Nonfinite coefficient integral: {model}/{regulator}/{index}")
    return model,regulator,index,values,arithmetic


def log_rms(values):
    """Stable across extreme-alpha tails without squaring enormous numbers."""
    scale=np.max(abs(values),axis=-1)
    safe=np.where(scale>0,scale,1.)
    with np.errstate(divide="ignore"):
        return np.log10(scale)+.5*np.log10(np.mean(abs(values/safe[...,None])**2,axis=-1))


def horner(coefficients,widths):
    result=np.zeros((coefficients.shape[1],len(widths),coefficients.shape[2]),complex)
    for row in coefficients[::-1]:
        result=result/widths[None,:,None]+row[:,None,:]
    return result


def summarize(values,arithmetic,model,regulator,alpha,widths,count):
    reference=direct_target("A"+model[1:],configuration()[1]["disk_primary"][:count])
    low,high=values[0]/reference,values[1]/reference
    uncertainty=abs(high-low)+(arithmetic[0]+arithmetic[1])/abs(reference)
    mean=np.mean(high,axis=-1)
    errors=np.empty((2,len(alpha),len(widths)))
    floors=np.empty_like(errors)
    # Bound temporary tensors while genuinely evaluating every grid point.
    for mi in range(2):
        for start in range(0,len(widths),24):
            chosen=widths[start:start+24]
            q=horner(high[mi],chosen)
            indicator=abs(horner(uncertainty[mi],chosen))
            errors[mi,:,start:start+24]=log_rms(q-1)
            floors[mi,:,start:start+24]=log_rms(indicator)
    scale=np.max(errors,axis=0)
    gap=10.**(errors[0]-scale)-10.**(errors[1]-scale)
    sensitivity=(10.**(floors[0]-scale)+10.**(floors[1]-scale)+128*np.finfo(float).eps)
    winner=np.full(scale.shape,2,np.uint8)
    winner[gap < -sensitivity]=0
    winner[gap > sensitivity]=1
    valid=np.isfinite(errors)&(floors < errors+np.log10(.01))
    # A winner is not reported where either error has >1% numerical sensitivity.
    winner[~valid.all(axis=0)]=2
    gaussian=np.mean(high[:,0],axis=-1)
    old=json.loads((ROOT/("tt_gaussian_relative_optimum_20261020" if model=="B23" else
                          "tt_gaussian_relative_optimum_P24_20261020")/"results.json").read_text())
    if count==64:
        previous=complex(*old[regulator]["primary"][model]["normalized_mean"])
    else:
        # The safe smoke bank is a subset, so its mean must be compared with
        # its own Gaussian evaluation, never the full 64-pair table mean.
        from gaussian_paths import GaussianReadoutEvaluator
        expression,factor=(primary_tt("shared")[1][:2] if model=="B23" else rank24_tt("shared")[1])
        samples=[]
        for pair,normalization in zip(configuration()[1]["disk_primary"][:count],reference):
            gaussian_evaluator=GaussianReadoutEvaluator(pair,ir=.01,uv=1000.,
                epsilon=epsilon_for(model,regulator),regulator=regulator,order=56)
            samples.append(gaussian_evaluator.evaluate(expression)*factor/normalization)
        previous=np.mean(samples)
    difference=float(np.max(abs(gaussian-previous)))
    if difference>1e-6:
        raise ArithmeticError("Finite-index Gaussian intercept disagrees with the saved table")
    arrays=dict(alpha=alpha,widths=widths,mean_coefficients=mean,log_relative_rms=errors,
        log_numerical_sensitivity=floors,winner=winner,valid=valid,
        mean_sensitivity_coefficients=np.mean(uncertainty,axis=-1))
    report=dict(model=model,regulator=regulator,epsilon_B=epsilon_for(model,regulator),
        polynomial_degrees={mode:len(readout(model,mode)[0].outputs)-1 for mode in MODES},
        grid_shape=list(scale.shape),positions=count,
        winner_pixels={mode:int(np.sum(winner==mi)) for mi,mode in enumerate((*MODES,"unresolved-or-tied"))},
        valid_pixels_by_mode={mode:int(valid[mi].sum()) for mi,mode in enumerate(MODES)},
        gaussian_mean_maximum_change_from_previous_table=difference,
        maximum_scaled_order_refinement=float(np.max(abs(high-low)/np.maximum(1.,abs(high)))),
        metric="E=sqrt(mean_positions(abs(mu/continuum-1)^2)); ordinary ensemble TT",
        uncertainty="order24/40 refinement plus propagated arithmetic; not MC confidence intervals")
    return arrays,report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=OUTPUT)
    parser.add_argument("--workers",type=int,default=6)
    parser.add_argument("--smoke",action="store_true")
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    alpha=np.array([0.,.5,1.]) if args.smoke else alpha_grid(-5.,5.,301)
    widths=np.array([4,16,256,4096,65536]) if args.smoke else width_grid(301,2**18)
    count=2 if args.smoke else 64
    sources=[Path(__file__),ROOT/"dag_engine.py",ROOT/"pair_block_graph.py",ROOT/"shared_coefficients.py",
        ROOT/"radial_cache.py",ROOT/"full_rank_moments.py",ROOT/"figure_studio/tt_biphase.py",
        ROOT/"run_tt_gaussian_relative_table_P24.py"]
    compiled=list(configuration()[0]["compiled"])
    inputs=[dict(model=s["model"],sharing=s["sharing"],path=s["path"],sha256=s["sha256"])
            for s in compiled if s["model"]=="B23" and s["observable"]=="TT"]
    for mode in MODES:
        path=ROOT/"full_rank_compiled_medium_native_v1/B24"/mode/("7f4d11dbe413cd19e8164e94ac86a6cf41dea734e3d736e0f2e7843be667f204.pkl")
        inputs.append(dict(model="B24",sharing=mode,path=str(path),sha256=sha(path)))
    protocol=dict(models=list(MODELS),modes=list(MODES),regulators=list(REGULATORS),
        target_pairs={"B23":"SU(6)_1/SU(3)_2 -> SU(2)_3","B24":"SU(8)_1/SU(4)_2 -> SU(2)_4"},
        stress_policy="unchanged full same-parent denominator subtraction and affine corrections",
        law="draft asymmetric ghosts; shared W/shared scalar phases; independent-pairs control",
        epsilon_policy="reuse prior matched direct/coset infinite-width relative-minimax optima; no retuning",
        epsilons={m:{r:epsilon_for(m,r) for r in REGULATORS} for m in MODELS},
        momentum_bounds=[.01,1000.],quadrature_orders=[24,40],primary_pairs=count,
        alpha=alpha.tolist(),widths=widths.tolist(),smoke_only=args.smoke,
        positions=[[[z.real,z.imag] for z in p] for p in configuration()[1]["disk_primary"][:count]],
        source_sha256={str(p):sha(p) for p in sources},compiled=inputs,
        direct_summary_directory=str(DIRECT),
        storage="ZIP-compressed position-aggregated complex mean coefficients and error maps; no per-position arrays")
    json_write(args.output/"protocol.json",protocol)
    (args.output/"source_at_compute.py").write_bytes(Path(__file__).read_bytes())
    records={}
    for m in MODELS:
        degree=max(len(readout(m,mode)[0].outputs) for mode in MODES)
        for r in REGULATORS:
            records[m,r]=np.zeros((2,2,degree,len(alpha),count),complex)
    arithmetic={key:np.zeros_like(v.real) for key,v in records.items()}
    jobs=[(m,r,i,alpha,(24,40)) for m,r in records for i in range(count)]
    started=time.perf_counter()
    with progress_run("Coset B23/B24 TT sharing comparison","Actual finite readouts; saved epsilon optima") as progress:
        with progress.task("Integrate complete coset TT polynomials",total=len(jobs),unit="pairs") as task:
            with ProcessPoolExecutor(max_workers=args.workers) as pool:
                for future in as_completed([pool.submit(integrate_pair,j) for j in jobs]):
                    m,r,i,value,error=future.result()
                    records[m,r][...,i]=value
                    arithmetic[m,r][...,i]=error
                    task.advance()
        reports={}
        with progress.task("Evaluate and compress coset comparison maps",total=6,unit="maps") as task:
            for m,r in records:
                arrays,report=summarize(records[m,r],arithmetic[m,r],m,r,alpha,widths,count)
                np.savez_compressed(args.output/f"{m}_{r}_summary.npz",**arrays)
                reports[m+"_"+r]=report
                task.advance()
        json_write(args.output/"results.json",reports)
    json_write(args.output/"status.json",dict(completed=True,smoke_only=args.smoke,
        seconds=time.perf_counter()-started,per_position_arrays_retained=False))
    print(json.dumps(dict(output=str(args.output),seconds=time.perf_counter()-started,
        reports=reports)))


if __name__=="__main__":
    main()
