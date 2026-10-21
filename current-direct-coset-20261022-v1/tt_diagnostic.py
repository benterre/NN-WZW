"""Fresh TT checks on exactly the manuscript's 64+16 saved ordered pairs."""
import os
for _k in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):os.environ[_k]="1"
import gc
import time
from pathlib import Path
import numpy as np
from ensemble_adapter import HERE,CURRENT,sha
from run_study import freeze,jwrite,DATA,REGULATORS
from figure_studio.tt_biphase import compiled_tt
from dag_engine import compile_dag,evaluate_dag
from radial_cache import CachedRadialEvaluator
from direct_wzw_progress import progress_run


def main():
    protocol=freeze();out=DATA/"tt_diagnostic";out.mkdir(exist_ok=True)
    bank=np.load(HERE/"disk_pairs.npz");pairs=np.r_[bank["primary"],bank["validation"]]
    alphas=np.array(protocol["alpha_centres"])
    compiled=compiled_tt("shared");graphs=[compile_dag(c) for c,f,d in compiled]
    jwrite(out/"stage_protocol.json",dict(protocol_sha256=protocol["protocol_sha256"],
        source_sha256=sha(__file__),pairs_sha256=sha(HERE/"disk_pairs.npz"),
        pairs=80,primary=64,validation=16,alphas=alphas,
        metric="Q=(10/9)(z-w)^4 mu; E=sqrt(mean |Q-1|^2); no separation cut; no retuning"))
    summary=[];start=time.perf_counter()
    with progress_run("Current W/C: manuscript TT diagnostic",
        "Fresh finite-law integration on the frozen disk bank; imported alpha selections",close_timeout=5) as progress:
        connected=progress.wait_connected(timeout=10)
        with progress.task("Fresh TT pair evaluations",total=240,unit="pairs") as task:
            for ri,r in enumerate(REGULATORS,1):
                arrays={}
                for i,pair in enumerate(pairs):
                    path=out/f"{r}_pair{i:02d}.npz"
                    if path.exists():task.advance();continue
                    values={};details=[]
                    for order in (24,40):
                        ev=CachedRadialEvaluator(alphas,pair,ir=.01,uv=1000.,
                            epsilon=protocol["epsilons"][r],regulator=r,order=order,max_cache_bytes=32*1024**2)
                        for n,(graph,(_,factor,_)) in enumerate(zip(graphs,compiled)):
                            coef,diag=evaluate_dag(graph,ev)
                            values[f"{'W' if n==0 else 'C'}_q{order}"]=np.asarray(coef*factor,complex)
                            values[f"{'W' if n==0 else 'C'}_indicator_q{order}"]=np.asarray(diag["roundoff_indicator"]*abs(factor),float)
                        del ev;gc.collect()
                    np.savez_compressed(path,alpha=alphas,positions=pair,**values)
                    task.advance()
                for name in ("W","C"):
                    coefs=[];low=[]
                    for i in range(80):
                        with np.load(out/f"{r}_pair{i:02d}.npz") as v:
                            coefs.append(v[name+"_q40"]);low.append(v[name+"_q24"])
                    coefs=np.stack(coefs,axis=-1);low=np.stack(low,axis=-1)
                    d=(pairs[:,0]-pairs[:,1])**4*(10/9)
                    coefs*=d[None,None,:];low*=d[None,None,:]
                    for L in (256,4096,np.inf):
                        q=np.polynomial.polynomial.polyval(0 if np.isinf(L) else 1/L,coefs)
                        qlow=np.polynomial.polynomial.polyval(0 if np.isinf(L) else 1/L,low)
                        for ai,alpha in enumerate(alphas):
                            row=dict(name=name,regulator=r,L="infinity" if np.isinf(L) else L,alpha=float(alpha),
                                TT_optimal_for_this_L=bool(not np.isinf(L) and abs(alpha-protocol["tt_optimal_imports"][r][name][str(L)]["alpha"])<1e-10),
                                primary_E_TT=float(np.sqrt(np.mean(abs(q[ai,:64]-1)**2))),
                                validation_E_TT=float(np.sqrt(np.mean(abs(q[ai,64:]-1)**2))),
                                normalized_mean_primary=[float(q[ai,:64].mean().real),float(q[ai,:64].mean().imag)],
                                primary_order_change_RMS=float(np.sqrt(np.mean(abs(q[ai,:64]-qlow[ai,:64])**2))))
                            if row["TT_optimal_for_this_L"]:
                                row["imported_E_TT"]=protocol["tt_optimal_imports"][r][name][str(L)]["error"]
                                row["fresh_minus_imported_E"]=row["primary_E_TT"]-row["imported_E_TT"]
                            summary.append(row)
                    arrays[name+"_Q_coefficients"]=coefs
                np.savez_compressed(out/f"{r}_normalized_coefficients.npz",alpha=alphas,positions=pairs,**arrays)
                jwrite(out/"results.json",summary)
    jwrite(out/"lifecycle.json",dict(seconds=time.perf_counter()-start,relay_connected=connected,relay_flush_ok=progress.flush_ok))


if __name__=="__main__":main()
