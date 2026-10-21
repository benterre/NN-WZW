"""Current finite-law TJJ Ward and explicit translation diagnostics."""
import os
for _k in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):os.environ[_k]="1"
from pathlib import Path
from collections import defaultdict
import argparse
import gc
import pickle
import time
import numpy as np
from ensemble_adapter import models,compile_gains,load_program,value_jacobian,CachedRadialEvaluator,HERE,sha
from pair_gain_adapter import pair_program
from run_study import freeze,jwrite,DATA,REGULATORS
from direct_wzw_progress import progress_run


def derivative(poly):
    result=defaultdict(lambda:(0,0))
    for mon,c in poly.items():
        for i,(k,s,d) in enumerate(mon):
            atoms=list(mon);atoms[i]=(k,s,d+1);key=tuple(sorted(atoms))
            old=result[key];result[key]=(old[0]+c[0],old[1]+c[1])
    return {m:c for m,c in result.items() if c!=(0,0)}


def descriptions():
    z1=.7+.1j;z2=.12-.03j;shift=.17+.11j
    rows=[]
    for translated in (False,True):
        tau=shift if translated else 0j
        prefix="translated_" if translated else ""
        for kind in ("JJ","dJJ","JdJ"):
            rows.append((prefix+kind,kind,(z1+tau,z2+tau)))
        for delta in (.075,.027,.012):
            rows.append((prefix+f"TJJ_{delta:g}","TJJ",(z1+delta+tau,z1+tau,z2+tau)))
    return rows


def integrate(p,reporter):
    out=DATA/"symmetry";out.mkdir(exist_ok=True)
    jwrite(out/"stage_protocol.json",dict(protocol_sha256=p["protocol_sha256"],source_sha256=sha(__file__),
        alpha=0.,profiles=[.075,.027,.012],translation=[.17,.11],
        current_derivatives="analytic derivative polynomials of current fields; same gain on input derivatives",
        Ward="model's own JJ and both Wirtinger insertion derivatives; canonical TJJ readout unchanged",
        half_epsilon="R3 only, signed-estimator ablation; not a new main setting"))
    programs={}
    for name,model in models().items():
        base=DATA/"compiled_pairs_v1"
        programs[name,"JJ"]=load_program(base/f"{name}_J1_J1.pkl")
        programs[name,"TJJ"]=load_program(base/f"{name}_T_J1_J1.pkl")
        altered={**model,"currents":list(model["currents"])}
        altered["currents"][1]=derivative(model["currents"][0])
        for key,pattern in (("dJJ",("J2","J1")),("JdJ",("J1","J2"))):
            programs[name,key]=pair_program(compile_gains(altered,pattern))
    settings=[(r,1.) for r in REGULATORS]+[("symmetric",.5)]
    records=[]
    with reporter.task("Current Ward and translation integrals",total=len(settings)*len(descriptions()),unit="configurations") as task:
        for r,fraction in settings:
            for label,kind,positions in descriptions():
                path=out/f"{r}_eps{fraction:g}_{label}.npz"
                if path.exists():task.advance();continue
                arrays={};begin=time.perf_counter()
                for order in (24,40):
                    ev=CachedRadialEvaluator([0.],positions,ir=.01,uv=1000.,
                        epsilon=p["epsilons"][r]*fraction,regulator=r,order=order,max_cache_bytes=32*1024**2)
                    for name in ("W","C"):
                        c,ind,diag=programs[name,kind].integrate(ev)
                        arrays[f"{name}_q{order}"]=c[:,:,0]
                        arrays[name+"_exponents"]=programs[name,kind].exponents
                    del ev;gc.collect()
                np.savez_compressed(path,positions=np.array(positions),**arrays)
                records.append(dict(regulator=r,fraction=fraction,label=label,seconds=time.perf_counter()-begin))
                jwrite(out/"integration_records.json",records);task.advance()


def value(name,r,fraction,label,theta,L,order=40):
    with np.load(DATA/"symmetry"/f"{r}_eps{fraction:g}_{label}.npz") as data:
        c=data[f"{name}_q{order}"];e=data[name+"_exponents"]
        terms=np.zeros(c.shape[0],complex)
        for row in c.T[::-1]:terms=terms/L+row
        return complex(np.exp(e@theta)@terms)


def metrics(name,r,theta,L,extrapolated=False):
    def get(label):
        v=value(name,r,1.,label,theta,L)
        return 2*value(name,r,.5,label,theta,L)-v if extrapolated else v
    rows=[];jj=get("JJ");djj=get("dJJ");jdj=get("JdJ")
    z1=.7+.1j;z2=.12-.03j
    for delta in (.075,.027,.012):
        zt=z1+delta
        actual=get(f"TJJ_{delta:g}")
        predicted=jj/(zt-z1)**2+jj/(zt-z2)**2+djj/(zt-z1)+jdj/(zt-z2)
        scale=(zt-z1)**2*(zt-z2)**2
        shifted=get("translated_"+f"TJJ_{delta:g}")
        rows.append(dict(separation=delta,actual=[actual.real,actual.imag],
            predicted_from_own_JJ=[predicted.real,predicted.imag],
            relative_Ward_residual=float(abs(actual-predicted)/max(abs(predicted),1e-10)),
            scaled_absolute_Ward_residual=float(abs(scale*(actual-predicted))),
            scaled_absolute_translation_defect=float(abs(scale*(shifted-actual)))))
    return dict(TJJ=rows,
        maximum_relative_TJJ_Ward=max(x["relative_Ward_residual"] for x in rows),
        maximum_scaled_TJJ_translation=max(x["scaled_absolute_translation_defect"] for x in rows),
        scaled_JJ_translation_defect=float(abs((get("translated_JJ")-jj)*(z1-z2)**2)),
        scope="one current component, three T-spectator separations and one fixed translation")


def main():
    parser=argparse.ArgumentParser();parser.add_argument("stage",choices=["integrate","evaluate"]);args=parser.parse_args()
    p=freeze();out=DATA/"symmetry";out.mkdir(exist_ok=True);started=time.perf_counter()
    with progress_run("Current W/C: "+args.stage+" symmetry diagnostics",
        "Separate current Ward and translation tests, no aggregate-error substitution",close_timeout=5) as reporter:
        connected=reporter.wait_connected(timeout=10)
        if args.stage=="integrate":integrate(p,reporter)
        else:
            rows=[]
            fits=json.loads((DATA/"calibration/fits.json").read_text())
            with reporter.task("Evaluate frozen calibration symmetry checks",total=len(fits),unit="fits") as task:
                for fit in fits:
                    n,r,L=fit["name"],fit["regulator"],fit["L"]
                    theta=np.array(fit["theta"])
                    rows.append(dict(name=n,regulator=r,L=L,start=fit["start"],
                        canonical=metrics(n,r,np.zeros(len(theta)),L),
                        calibrated=metrics(n,r,theta,L)))
                    task.advance()
            jwrite(out/"fit_results.json",rows)
    jwrite(out/f"{args.stage}_lifecycle.json",dict(seconds=time.perf_counter()-started,relay_connected=connected,relay_flush_ok=reporter.flush_ok))


if __name__=="__main__":
    import json
    main()
