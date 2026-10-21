"""Five-arm control of calibration and the historical signed epsilon estimator."""
import os
for _k in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):os.environ[_k]="1"
from pathlib import Path
import gc
import json
import time
import numpy as np
from ensemble_adapter import models,sha,HERE,CURRENT
from population import PopulationBank
from calibration_study import bounded_fit
from run_study import freeze,jwrite,DATA,REGULATORS
from symmetry_study import metrics as symmetry_metrics
from direct_wzw_progress import progress_run
from shared_coefficients import compile_observable
from dag_engine import compile_dag,evaluate_dag
from radial_cache import CachedRadialEvaluator


class SignedBank:
    def __init__(self,full,half):
        self.full,self.half=full,half
        self.n_parameters=full.n_parameters;self.reference=full.reference
    def evaluate(self,theta=None,jacobian=False):
        if jacobian:
            yf,df=self.full.evaluate(theta,jacobian=True);yh,dh=self.half.evaluate(theta,jacobian=True)
            return 2*yh-yf,2*dh-df
        return 2*self.half.evaluate(theta)-self.full.evaluate(theta)


def main():
    p=freeze();out=DATA/"extrapolation";out.mkdir(exist_ok=True)
    jwrite(out/"stage_protocol.json",dict(protocol_sha256=p["protocol_sha256"],source_sha256=sha(__file__),
        main_case=["symmetric",256,0.],arms=["canonical_untrained","raw_trained","untrained_extrapolated",
          "raw_trained_then_extrapolated","trained_through_extrapolation"],
        formal_reference="epsilon->0 at FIXED positive endpoints gives the undamped finite annulus, not the continuum CFT",
        applicability="epsilon*UV about 20 or 10, epsilon/IR about 2 or 1; first-order asymptotic cancellation not assumed",
        fixed_epsilon_heatmap_protocol_unchanged=True))
    fits=json.loads((DATA/"calibration/fits.json").read_text())
    rows=[];arrays={};small=[];start=time.perf_counter()
    with progress_run("Current W/C: calibration/extrapolation ablation",
        "Five distinct arms; finite endpoint reference and actual half-epsilon costs retained",close_timeout=5) as reporter:
        connected=reporter.wait_connected(timeout=10)
        with reporter.task("Five-arm calibrated predictions",total=2,unit="presentations") as task:
            for name in ("W","C"):
                full=PopulationBank(name,"symmetric",0.,256)
                half=PopulationBank(name,"symmetric",0.,256,integral_root=DATA/"half_integrals")
                fresh=PopulationBank(name,"symmetric",0.,256,bank="fresh")
                fresh_half=PopulationBank(name,"symmetric",0.,256,bank="fresh",integral_root=DATA/"half_integrals")
                signed=SignedBank(full,half);signed_fresh=SignedBank(fresh,fresh_half)
                raw_fit=next(x for x in fits if x["name"]==name and x["regulator"]=="symmetric" and x["L"]==256 and x["start"]==0)
                zero=np.zeros(full.n_parameters);raw_theta=np.array(raw_fit["theta"])
                theta,trace,ys,detail=bounded_fit(signed,full.reference,zero,p["train_real"],p)
                arrays[name+"_trained_through_trace"]=trace;arrays[name+"_trained_through_outputs"]=ys
                arrays[name+"_trained_through_theta"]=theta
                arms=[("canonical_untrained",full,fresh,zero,False),
                    ("raw_trained",full,fresh,raw_theta,False),
                    ("untrained_extrapolated",signed,signed_fresh,zero,True),
                    ("raw_trained_then_extrapolated",signed,signed_fresh,raw_theta,True),
                    ("trained_through_extrapolation",signed,signed_fresh,theta,True)]
                for label,bank,held,eta,extra in arms:
                    y=bank.evaluate(eta);f=held.evaluate(eta)
                    arrays[name+"_"+label+"_y"]=y;arrays[name+"_"+label+"_fresh_y"]=f
                    row=dict(name=name,arm=label,theta=eta,
                        aggregate_RMS=float(np.linalg.norm(y-full.reference)/np.sqrt(104)),
                        train_RMS=float(np.linalg.norm((y-full.reference)[p["train_real"]])/np.sqrt(len(p["train_real"]))),
                        held_RMS=float(np.linalg.norm((y-full.reference)[p["held_real"]])/np.sqrt(len(p["held_real"]))),
                        fresh_RMS=float(np.linalg.norm(f-fresh.reference)/np.sqrt(104)),
                        family_errors=full.sector_errors(y),
                        symmetry=symmetry_metrics(name,"symmetric",eta,256,extrapolated=extra))
                    if label=="trained_through_extrapolation":row["optimizer"]=detail
                    rows.append(row)
                jwrite(out/"arms.json",rows);np.savez_compressed(out/"arrays.npz",**arrays)
                del full,half,fresh,fresh_half,signed,signed_fresh;gc.collect();task.advance()
        # A compact Gaussian diagnostic identifies the actual fixed-endpoint
        # epsilon limit and retains every endpoint in all evaluations.
        m=models();z=(1.3+.1j,.3+.05j)
        programs={}
        for name,model in m.items():
            for label,ops in (("JJ",[model["currents"][2]]*2),("TT",[model["stress"]]*2)):
                programs[name,label]=compile_dag(compile_observable(ops,model["lambdas"],
                    sharing="shared",ghost_convention="draft",scalar_phases="shared"))
        with reporter.task("Finite-endpoint epsilon applicability",total=12,unit="profiles") as task:
            for r in REGULATORS:
                for factor in (1.,.5,.25,0.):
                    ev=CachedRadialEvaluator([0.],z,ir=.01,uv=1000.,
                        epsilon=p["epsilons"][r]*factor,regulator=r,order=40,max_cache_bytes=16*1024**2)
                    for (name,label),graph in programs.items():
                        c,diag=evaluate_dag(graph,ev)
                        scale=(z[0]-z[1])**(2 if label=="JJ" else 4)
                        value=c[0,0]*scale
                        small.append(dict(name=name,regulator=r,epsilon_fraction=factor,observable=label,
                            scaled_Gaussian_mean=[float(value.real),float(value.imag)],
                            canonical_continuum_target=1.5 if label=="JJ" else .9,
                            note="all finite endpoints retained; epsilon zero is finite-annulus limit"))
                    del ev;gc.collect();task.advance()
    jwrite(out/"epsilon_applicability.json",small)
    jwrite(out/"lifecycle.json",dict(seconds=time.perf_counter()-start,relay_connected=connected,relay_flush_ok=reporter.flush_ok))


if __name__=="__main__":main()
