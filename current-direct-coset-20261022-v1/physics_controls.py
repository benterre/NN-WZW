"""Rerun existing continuum/low-grade checks and the current wrong-readout control."""
import os
for _k in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):os.environ[_k]="1"
from pathlib import Path
from fractions import Fraction as F
import gc
import math
import time
import numpy as np
from ensemble_adapter import CURRENT,HERE,models,operator,sha
from run_study import freeze,jwrite,DATA,REGULATORS
from direct_wzw_progress import progress_run
from models import numeric_model
from continuum_checks import compare_current_ope,stress_checks,mode_checks
from freefields import Wick
from descendants import DerivedModes
from covariance_matched_control import make_wrong
from shared_coefficients import compile_observable
from dag_engine import compile_dag,evaluate_dag
from radial_cache import CachedRadialEvaluator


def main():
    protocol=freeze();out=DATA/"physics_controls";out.mkdir(exist_ok=True)
    jwrite(out/"stage_protocol.json",dict(protocol_sha256=protocol["protocol_sha256"],source_sha256=sha(__file__),
        models=["W","C"],mode_grades=[1,2,3,4],wrong_angle=.1,
        finite_positions=[[1.3,.1],[.3,.05],[-.2,-.1],[-.7,.14]],
        main_two_point_entries="all nine; no current-basis refit",
        higher_patterns=[["J1","J2","J3"],["J1","J1","J3","J3"]]))
    all_models=models();arrays={};result={"continuum":{},"wrong_readout":[]}
    begin=time.perf_counter()
    with progress_run("Current W/C: continuum and wrong-current controls",
        "Existing OPE and grade-four regressions; current-parent covariance-matched mixture",close_timeout=5) as progress:
        connected=progress.wait_connected(timeout=10)
        for name,model in all_models.items():
            numeric=numeric_model(model);wick=Wick()
            checks,central,bracket,measured=compare_current_ope(numeric,wick,progress)
            checks["stress"]=stress_checks(numeric,wick,progress)
            checks["modes"]=mode_checks(numeric,progress,arrays)
            result["continuum"][name]=checks
            arrays[name+"_central"]=measured
            assert checks["maximum_current_ope_error"]<2e-8
            assert checks["stress"]["TT_polynomial_error"]<2e-8
            assert checks["stress"]["maximum_weight_one_error"]<2e-8
            jwrite(out/"results.json",result);np.savez_compressed(out/"arrays.npz",**arrays)
        numeric=numeric_model(all_models["C"]);wrong_numeric=make_wrong(numeric,.1)
        try:
            DerivedModes(wrong_numeric["currents"]);closed=True
        except ValueError:closed=False
        result["wrong_affine_closure"]=closed
        wrong={**all_models["C"]};wrong_polys=[]
        for poly in wrong_numeric["currents"]:
            p={}
            for mon,c in poly.items():
                divisor=math.prod(math.sqrt(float(wrong["lambdas"][s])) for k,s,d in mon if k=="s")
                v=c/divisor;p[mon]=(F(float(v.real)),F(float(v.imag)))
            wrong_polys.append(p)
        wrong["currents"]=wrong_polys
        patterns=[(f"J{i+1}",f"J{j+1}") for i in range(3) for j in range(3)]
        patterns += [("J1","J2","J3"),("J1","J1","J3","J3")]
        z=(1.3+.1j,.3+.05j,-.2-.1j,-.7+.14j)
        compiled={}
        with progress.task("Compile modified-readout control",total=2*len(patterns),unit="patterns") as task:
            for label,model in [("canonical",all_models["C"]),("modified",wrong)]:
                for p in patterns:
                    c=compile_observable([operator(model,k) for k in p],model["lambdas"],
                        sharing="shared",ghost_convention="draft",scalar_phases="shared")
                    compiled[label,p]=compile_dag(c)
                    task.advance()
        with progress.task("Finite wrong-current comparisons",total=len(REGULATORS),unit="regulators") as task:
            for regulator in REGULATORS:
                vals={}
                for order in (24,40):
                    ev=CachedRadialEvaluator([0.,.5,1.],z,ir=.01,uv=1000.,
                        epsilon=protocol["epsilons"][regulator],regulator=regulator,order=order,
                        max_cache_bytes=32*1024**2)
                    for (label,p),g in compiled.items():
                        c,diag=evaluate_dag(g,ev);vals[order,label,p]=np.asarray(c,complex)
                    del ev;gc.collect()
                for alpha_i,alpha in enumerate([0.,.5,1.]):
                    for L in (256,4096,np.inf):
                        values={label:np.array([np.polynomial.polynomial.polyval(0. if np.isinf(L) else 1/L,
                            vals[40,label,p][:,alpha_i]) for p in patterns]) for label in ("canonical","modified")}
                        diff=values["modified"]-values["canonical"]
                        key=f"{regulator}_a{alpha:g}_L{L:g}"
                        arrays[key+"_canonical"]=values["canonical"];arrays[key+"_modified"]=values["modified"]
                        result["wrong_readout"].append(dict(regulator=regulator,alpha=alpha,
                            L="infinity" if np.isinf(L) else int(L),
                            current_two_point_max_scaled_difference=float(np.max(abs(diff[:9]*(z[0]-z[1])**2))),
                            JJJ_scaled_difference=[float(x) for x in (diff[9]*np.prod([z[0]-z[1],z[1]-z[2],z[2]-z[0]])).view(float)] if False else
                                [float((diff[9]*(z[0]-z[1])*(z[1]-z[2])*(z[2]-z[0])).real),float((diff[9]*(z[0]-z[1])*(z[1]-z[2])*(z[2]-z[0])).imag)],
                            JJJJ_scaled_absolute_difference=float(abs(diff[10]*(z[0]-z[1])**2*(z[2]-z[3])**2))))
                jwrite(out/"results.json",result);np.savez_compressed(out/"arrays.npz",**arrays)
                task.advance()
        ww=Wick()
        result["wrong_continuum_two_point_max_error"]=max(abs((z[0]-z[1])**2*ww.moment(
            [wrong_numeric["currents"][i],wrong_numeric["currents"][j]],z[:2])-(1.5 if i==j else 0))
            for i in range(3) for j in range(3))
    result["lifecycle"]=dict(seconds=time.perf_counter()-begin,relay_connected=connected,relay_flush_ok=progress.flush_ok)
    jwrite(out/"results.json",result)


if __name__=="__main__":main()
