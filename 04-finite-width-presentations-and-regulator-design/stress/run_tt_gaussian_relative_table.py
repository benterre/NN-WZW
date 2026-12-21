"""Select matched epsilon by relative TT error and write auditable LaTeX tables.

The physical readouts, normal products, amplitude normalization and integrators
are reused unchanged. Gaussian readouts are evaluated directly at infinite width.
Only small scalar summaries, exact input recipes and compressed CSV are retained;
all per-position numerical arrays are temporary RAM values.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed, ThreadPoolExecutor
import csv
import gzip
import hashlib
import io
import json
from pathlib import Path
import sys
import time

import numpy as np
from scipy.optimize import brentq, minimize_scalar

ROOT = Path(__file__).resolve().parents[1] / "methods/engine"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT.parents[2]))
from wzw_progress import progress_run
from figure_studio.tt_biphase import (CAMPAIGN, MODELS, MODES, REGULATORS,
    compiled_tt, configuration, continuum_tt, gaussian_bank, sha)

OUTPUT = ROOT.parents[2] / "tmp/gaussian-damping"
FORMULAS = {
    "exponential": r"e^{-\epsilon_B p}",
    "smooth-ir": r"(1-e^{-p/\epsilon_B})e^{-\epsilon_Bp}",
    "symmetric": r"e^{-\epsilon_B(p+1/p)}",
}


def json_write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False)+"\n", encoding="utf-8")


def statistics(values, target):
    """Scale each complex correlator by its own nonzero continuum value."""
    ratio = values / target
    error = ratio - 1
    mean = np.mean(ratio, axis=-1)
    return [dict(normalized_mean=[float(mean[i].real), float(mean[i].imag)],
        relative_rms=float(np.sqrt(np.mean(abs(error[i])**2))),
        mean_absolute_relative_error=float(np.mean(abs(error[i]))),
        relative_error_p95=float(np.percentile(abs(error[i]),95)),
        relative_error_max=float(np.max(abs(error[i]))),
        absolute_rms=float(np.sqrt(np.mean(abs(values[i]-target)**2))))
        for i in range(len(values))]


def gaussian_mode(regulator, epsilon, positions, order, mode):
    """Evaluate each declared mode using its own frozen compiled readout."""
    from gaussian_paths import GaussianReadoutEvaluator
    expressions = compiled_tt(mode)
    values = np.zeros((2,len(positions)),complex)
    for i,pair in enumerate(positions):
        evaluator=GaussianReadoutEvaluator(pair,ir=.01,uv=1000.,epsilon=epsilon,
            regulator=regulator,order=order)
        for mi,(expression,scale,_) in enumerate(expressions):
            values[mi,i]=evaluator.evaluate(expression)*scale
    return values


def optimize_regulator(job):
    """Find one epsilon minimizing max(E_A23,E_B23) on the fixed 64 pairs."""
    regulator,count,nodes=job
    grid=configuration()[1]
    positions=grid["disk_primary"][:count]
    target=continuum_tt(positions)
    cache={}

    def objective(epsilon):
        epsilon=float(epsilon)
        if epsilon not in cache:
            values=gaussian_bank(regulator,epsilon,positions,order=40)
            errors=np.sqrt(np.mean(abs(values/target-1)**2,axis=-1))
            cache[epsilon]=float(np.max(errors))
        return cache[epsilon]

    axis=np.linspace(np.log(1e-7),np.log(2.),nodes)
    scores=np.array([objective(np.exp(x)) for x in axis])
    candidates=[(objective(0.),0.)]
    candidates.extend((float(y),float(np.exp(x))) for x,y in zip(axis,scores))
    basins=[i for i in range(1,len(axis)-1)
        if scores[i]<=scores[i-1] and scores[i]<=scores[i+1]]
    for i in basins:
        fit=minimize_scalar(lambda x:objective(np.exp(x)),method="bounded",
            bounds=(axis[i-1],axis[i+1]),options={"xatol":2e-8,"maxiter":80})
        if not fit.success:raise RuntimeError("Epsilon minimization failed")
        candidates.append((float(fit.fun),float(np.exp(fit.x))))
    best,epsilon=min(candidates)
    if epsilon==0. or epsilon<=np.exp(axis[0]) or epsilon>=np.exp(axis[-1]):
        raise RuntimeError("Minimum at a search boundary; expand and audit the protocol")

    # Report the connected five-percent band around this minimum. Other low
    # basins, if any, remain visible in the saved scalar search trace.
    centre=np.log(epsilon)
    def band_edge(direction):
        candidates_axis=axis[axis<centre][::-1] if direction<0 else axis[axis>centre]
        inside=centre
        for outside in candidates_axis:
            if objective(np.exp(outside))>1.05*best:
                lo,hi=sorted((inside,outside))
                return float(np.exp(brentq(lambda x:objective(np.exp(x))-1.05*best,lo,hi,xtol=1e-9)))
            inside=outside
        return float(np.exp(inside))
    band=[band_edge(-1),band_edge(1)]

    fine=gaussian_mode(regulator,epsilon,positions,56,"shared")
    refined=gaussian_mode(regulator,epsilon,positions,80,"shared")
    independent=gaussian_mode(regulator,epsilon,positions,56,"independent-pairs")
    held_positions=grid["disk_validation"]
    held=gaussian_mode(regulator,epsilon,held_positions,80,"shared")
    summary=statistics(fine,target)
    high_summary=statistics(refined,target)
    refinement=float(np.max(abs((fine-refined)/target)))
    mode_change=float(np.max(abs((fine-independent)/target)))
    if refinement>1e-8 or mode_change>1e-10:
        raise ArithmeticError("Gaussian quadrature or sharing invariance check failed")
    return dict(regulator=regulator,epsilon_B=epsilon,objective=best,
        objective_name="max of A23 and B23 complex relative RMS at infinite width",
        search_interval=[1e-7,2.],zero_boundary_objective=objective(0.),
        nodes=nodes,local_basins_refined=len(basins),objective_calls=len(cache),
        near_optimal_5percent_connected_interval=band,
        primary={model:summary[i] for i,model in enumerate(MODELS)},
        validation={model:row for model,row in zip(MODELS,statistics(held,continuum_tt(held_positions)))},
        maximum_relative_order56_80_change=refinement,
        rms_order56_80_change={model:abs(summary[i]["relative_rms"]-high_summary[i]["relative_rms"])
                              for i,model in enumerate(MODELS)},
        maximum_relative_shared_independent_change=mode_change,
        search_trace=[dict(epsilon_B=key,relative_minimax=value) for key,value in sorted(cache.items())])


def invariance_job(job):
    """Check c0 of the full finite-index engine at every saved alpha node."""
    regulator,epsilon,index,alphas=job
    from radial_cache import CachedRadialEvaluator
    pair=configuration()[1]["disk_primary"][index]
    reference=gaussian_bank(regulator,epsilon,[pair],order=40)[:,0]
    scale=abs(continuum_tt([pair])[0])
    evaluator=CachedRadialEvaluator(alphas,pair,ir=.01,uv=1000.,epsilon=epsilon,
        regulator=regulator,order=40,max_cache_bytes=128*1024**2)
    maximum=0.;spread=0.
    for mode in MODES:
        for mi,(expression,factor,_) in enumerate(compiled_tt(mode)):
            coefficients,_=evaluator.coefficients(expression)
            constant=coefficients[0]*factor
            maximum=max(maximum,float(np.max(abs(constant-reference[mi]))/max(1.,scale)))
            spread=max(spread,float(np.max(abs(constant-constant[0]))/max(1.,scale)))
    if maximum>1e-8 or spread>1e-10:
        raise ArithmeticError("Alpha-invariant Gaussian limit disagrees with finite-index c0")
    return dict(regulator=regulator,position_index=index,alpha_nodes=len(alphas),
        maximum_scaled_c0_vs_Gaussian=maximum,maximum_scaled_alpha_spread=spread)


def number(value):
    return f"{value:.6f}"


def mean_text(row):
    real,imag=row["normalized_mean"]
    if abs(imag)<.5e-6:return number(real)
    return f"{real:.6f}{imag:+.6f}i"


def cell(row,highlight):
    value=mean_text(row)+r"\,;\,"+number(row["relative_rms"])
    return r"\best{"+value+"}" if highlight else "$"+value+"$"


def winners(record):
    values=[record["primary"][model]["relative_rms"] for model in MODELS]
    floor=max(1e-12,record["maximum_relative_order56_80_change"])
    return [model for model,value in zip(MODELS,values) if value<=min(values)+floor]


def write_tables(output,records,alpha,protocol):
    """One regulator row; omit parameters that disappear at infinite width."""
    heading=(r"Regulator & $\epsilon_B^\star$ & $\overline Q_{A23}$ & $E_{A23}$ & $\overline Q_{B23}$ & $E_{B23}$ \\"+"\n"
             +r"\midrule"+"\n")
    compact=[r"\begin{table}[htbp]\centering\small"+"\n",
        r"\setlength{\tabcolsep}{5pt}"+"\n",
        r"\begin{tabular}{lrcccc}\toprule"+"\n",heading]
    for ri,regulator in enumerate(REGULATORS,1):
        record=records[regulator];best=winners(record)
        entries=[]
        for model in MODELS:
            row=record["primary"][model]
            values=[mean_text(row),number(row["relative_rms"])]
            entries.extend(r"\best{"+value+"}" if model in best else "$"+value+"$" for value in values)
        compact.append(f"$R_{ri}$ & ${record['epsilon_B']:.9g}$ & "+" & ".join(entries)+r" \\"+"\n")
    compact.extend([r"\bottomrule\end{tabular}"+"\n",
        r"\caption{Infinite-width TT at the matched relative-minimax regulator choice, "
        r"$p_-=0.01$, $p_+=1000$, and 64 fixed unit-disk pairs. The normalized continuum "
        r"reference is $\overline Q=1$, $E=0$. Bold colored entries identify the presentation "
        r"with the smaller relative RMS within each row.}"+"\n",
        r"\label{tab:tt-relative-gaussian}\end{table}"+"\n"])
    (output/"table_compact.tex").write_text("".join(compact),encoding="utf-8")

    summary=r"""We retain $p_-=0.01$, $p_+=1000$ and the 64 saved ordered unit-disk
pairs, with no separation cut. Width is removed analytically before selecting
the regulator. Define
\[
Q_{X,s}=\frac{10}{9}(z_s-w_s)^4\mu_{\infty,X}^{TT}(z_s,w_s),\quad
\overline Q_X=\frac1{64}\sum_sQ_{X,s},\quad
E_X=\left[\frac1{64}\sum_s|Q_{X,s}-1|^2\right]^{1/2}.
\]
Thus the normalized continuum value is $\overline Q=1$, $E=0$.
The complex normalization is essential; a mean alone can conceal cancellations.
For each regulator we use one matched value
\[
\epsilon_B^\star=\operatorname*{arg\,min}_{\epsilon_B}\max(E_{A23},E_{B23}).
\]
This is a finite-bank, relative-error minimax prescription. We do not select
separate epsilon values for individual presentations, alpha values or sharing
rules. The search scans a positive logarithmic grid, refines every detected
local minimum and checks the zero boundary. No global-optimality proof is claimed.
The three regulators are
\[
R_1=e^{-\epsilon_Bp},\qquad
R_2=(1-e^{-p/\epsilon_B})e^{-\epsilon_Bp},\qquad
R_3=e^{-\epsilon_B(p+1/p)}.
\]
\input{table_compact.tex}

Alpha and frequency-sharing choices drop out at infinite width and are omitted
from the table. Their numerical invariance checks remain in the supporting audit.

The normalization produces a position-averaged dimensionless diagnostic, not a
position-independent raw correlator. Values depend on the saved position bank.
Sixteen independent saved pairs are reserved for validation without retuning.
Orders 56 and 80 check Gaussian integration sensitivity; these are deterministic
quadrature diagnostics, not Monte Carlo error bars. All complex per-position
arrays are discarded after aggregation. Complex means are retained unrounded
in the machine-readable summaries; their displayed imaginary parts round to zero.
"""
    (output/"summary.tex").write_text(summary,encoding="utf-8")

    with gzip.open(output/"table_values.csv.gz","wt",encoding="utf-8",newline="") as stream:
        writer=csv.writer(stream)
        writer.writerow(["regulator","epsilon_B","model","normalized_mean_real",
            "normalized_mean_imag","relative_rms","mean_absolute_relative_error",
            "relative_error_p95","relative_error_max","absolute_rms","highlighted"])
        for regulator in REGULATORS:
            record=records[regulator];best=winners(record)
            for model in MODELS:
                stat=record["primary"][model]
                writer.writerow([regulator,record["epsilon_B"],model,*stat["normalized_mean"],
                    stat["relative_rms"],stat["mean_absolute_relative_error"],stat["relative_error_p95"],
                    stat["relative_error_max"],stat["absolute_rms"],model in best])
    # Only these obsolete presentation files are removed. All readouts,
    # numerical summaries, protocols and invariance evidence remain.
    for name in ("all_alpha_document.tex","table_all_alpha.tex","table_epsilon.tex"):
        path=(output/name).resolve()
        if not path.is_relative_to(output.resolve()):raise ValueError("Unsafe presentation cleanup path")
        path.unlink(missing_ok=True)




def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=OUTPUT)
    parser.add_argument("--workers",type=int,default=3)
    parser.add_argument("--smoke",action="store_true")
    parser.add_argument("--render-only",action="store_true",help="Reuse saved scalar summaries; no new integration")
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    if args.render_only:
        records=json.loads((args.output/"results.json").read_text())
        protocol=json.loads((args.output/"protocol.json").read_text())
        with progress_run("TT table presentation","Reuse frozen numerical results; omit invariant parameters") as progress:
            with progress.task("Write regulator and presentation table",total=1,unit="tables") as task:
                write_tables(args.output,records,np.asarray(protocol["alpha"]),protocol);task.advance()
        json_write(args.output/"presentation_status.json",dict(completed=True,numerical_results_reused=True,
            source_sha256=sha(Path(__file__)),numerical_source_snapshot="source_at_compute.py",table_rows=3,scalar_csv_rows=6))
        return
    count,nodes=(2,13) if args.smoke else (64,81)
    alpha=configuration()[1]["alpha"]
    started=time.perf_counter()
    sources=[Path(__file__).resolve(),ROOT/"gaussian_paths.py",ROOT/"shared_coefficients.py",
             ROOT/"radial_cache.py",ROOT.parent/"spectral.py",CAMPAIGN/"disk-design.json"]
    protocol=dict(version=1,scope="Infinite-width TT only; current asymmetric normalization",
        position_law="Saved iid area-uniform unit-disk ordered pairs; no separation cutoff",
        primary_count=count,alpha=alpha.tolist(),width="infinity",momentum_bounds=[.01,1000.],
        source_sha256={str(path):sha(path) for path in sources},
        compiled=[item for item in configuration()[0]["compiled"] if item["observable"]=="TT"],
        objective="argmin epsilon max(E_A23,E_B23); E=sqrt(mean(abs(mu_infinity/continuum-1)^2))",
        modes=list(MODES),models=list(MODELS),regulators=list(REGULATORS),smoke_only=args.smoke,
        primary_positions=[[[z.real,z.imag] for z in pair] for pair in configuration()[1]["disk_primary"][:count]],
        input_position_sha256=hashlib.sha256(
            np.asarray(configuration()[1]["disk_primary"][:count], dtype="<c16").tobytes()
        ).hexdigest())
    canonical=json.dumps(protocol,sort_keys=True)
    protocol["protocol_sha256"]=hashlib.sha256(canonical.encode()).hexdigest()
    (args.output/"source_at_compute.py").write_bytes(Path(__file__).read_bytes())
    json_write(args.output/"protocol.json",protocol)
    with progress_run("Gaussian TT relative-error table","Matched regulators; alpha and sharing invariance; compact LaTeX") as progress:
        with progress.task("Optimize matched Gaussian TT relative error",total=3,unit="regulators") as task:
            with ProcessPoolExecutor(max_workers=min(3,args.workers)) as pool:
                futures=[pool.submit(optimize_regulator,(r,count,nodes)) for r in REGULATORS]
                records={}
                for future in as_completed(futures):
                    record=future.result();records[record["regulator"]]=record;task.advance()
        json_write(args.output/"results.json",records)
        if not args.smoke:
            positions=configuration()[1]["disk_primary"]
            distance=abs(positions[:,0]-positions[:,1])
            audit_indices=sorted({0,int(np.argmin(distance)),int(np.argmax(distance))})
            jobs=[(r,records[r]["epsilon_B"],i,alpha) for r in REGULATORS for i in audit_indices]
            audits=[]
            with progress.task("Verify all-alpha finite-index c0 and sharing",total=len(jobs),unit="pairs") as task:
                with ProcessPoolExecutor(max_workers=args.workers) as pool:
                    for future in as_completed([pool.submit(invariance_job,job) for job in jobs]):
                        audits.append(future.result());task.advance()
            json_write(args.output/"invariance_audit.json",audits)
            with progress.task("Write compact and complete LaTeX tables",total=1,unit="tables") as task:
                write_tables(args.output,records,alpha,protocol);task.advance()
        else:
            # The actual command executes Gaussian integrations and minimization
            # on a safe two-pair workload, not just a package demonstration.
            assert all(np.isfinite(row["objective"]) for row in records.values())
    json_write(args.output/"status.json",dict(completed=True,smoke_only=args.smoke,
        seconds=time.perf_counter()-started,per_position_numeric_arrays_retained=False))
    print(json.dumps({"output":str(args.output),"seconds":time.perf_counter()-started,
        "epsilon":{r:records[r]["epsilon_B"] for r in REGULATORS}}))


if __name__=="__main__":main()
