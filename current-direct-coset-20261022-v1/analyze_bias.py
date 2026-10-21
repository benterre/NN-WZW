"""Current source-derived width coefficients and distinct approximation objectives."""
import os
for _k in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):os.environ[_k]="1"
import time
import numpy as np
from ensemble_adapter import realify,sha
from population import PopulationBank
from run_study import freeze,jwrite,DATA,REGULATORS
from direct_wzw_progress import progress_run


def rms(x):return float(np.linalg.norm(x)/np.sqrt(len(x)))


def main():
    p=freeze();out=DATA/"bias";out.mkdir(exist_ok=True);rows=[];arrays={};begin=time.perf_counter()
    jwrite(out/"stage_protocol.json",dict(protocol_sha256=p["protocol_sha256"],source_sha256=sha(__file__),
        coefficient_method="exact finite-feature partitions followed by numerical radial integration; no fit in L",
        held_widths=[512,1024,8192],amplitude_budget=dict(W=4480,C=384,total=13440),
        scope="six frozen alpha points; best among tested is not a global full-bank optimum"))
    with progress_run("Current W/C: bias and width coefficients",
        "Separate Gaussian regulator bias, width correction, and total continuum residual",close_timeout=5) as reporter:
        connected=reporter.wait_connected(timeout=10)
        with reporter.task("Distinct approximation objectives",total=36,unit="cells") as task:
            for r in REGULATORS:
                for n in ("W","C"):
                    for a in p["alpha_centres"]:
                        b=PopulationBank(n,r,a,256);low=PopulationBank(n,r,a,256,order=24)
                        co=b.polynomial();lo=low.polynomial();ref=b.reference
                        coef=np.array([realify(v) for v in co]);coeflow=np.array([realify(v) for v in lo])
                        gaussian=coef[0];regbias=gaussian-ref
                        thresholds=np.maximum(1e-9,10*np.linalg.norm(coef-coeflow,axis=1))
                        resolved=np.linalg.norm(coef,axis=1)>thresholds
                        active=np.where(resolved)[0]
                        key=f"{n}_{r}_a{a:g}"
                        arrays[key+"_coefficients"]=coef;arrays[key+"_coefficient_order_change"]=coef-coeflow
                        arrays[key+"_reference"]=ref;arrays[key+"_regulator_bias"]=regbias
                        errors=[]
                        for L in [256,4096,4480 if n=="W" else 384]:
                            y=np.polynomial.polynomial.polyval(1/L,coef)
                            width=y-gaussian;total=y-ref
                            arrays[key+f"_L{L}_width_correction"]=width
                            arrays[key+f"_L{L}_total_residual"]=total
                            errors.append(dict(L=L,comparison="amplitude_budget" if L not in (256,4096) else "equal_L",
                                regulator_bias_RMS=rms(regbias),width_correction_RMS=rms(width),total_residual_RMS=rms(total),
                                decomposition_closure_RMS=rms(total-regbias-width),families=b.sector_errors(y),
                                order_change_RMS=rms(np.polynomial.polynomial.polyval(1/L,coef-coeflow))))
                        # Held widths verify the integrated coefficient evaluation,
                        # not independent data for a coefficient fit.
                        held=[]
                        for L in (512,1024,8192):
                            b.width=L
                            held.append(dict(L=L,Horner_vs_population_RMS=rms(b.evaluate()-np.polynomial.polynomial.polyval(1/L,coef))))
                        first=next((j for j in active if j>0),None)
                        w256=errors[0]["width_correction_RMS"];w4096=errors[1]["width_correction_RMS"]
                        row=dict(name=n,regulator=r,alpha=a,
                            coefficient_norms=[rms(v) for v in coef],coefficient_thresholds=thresholds,
                            threshold_scope="each degree uses its own unweighted vector order24/40 norm; no cross-degree error pooling",
                            resolved_max_degree=int(active[-1]) if len(active) else None,
                            resolved_leading_width_power=int(first) if first is not None else None,
                            effective_256_to_4096_power=float(np.log(w256/w4096)/np.log(16)) if min(w256,w4096)>0 else None,
                            coefficients="source-derived, not fitted; nonzero tolerance sensitive",
                            held_width_identity_checks=held,settings=errors)
                        rows.append(row);jwrite(out/"results.json",rows)
                        np.savez_compressed(out/"arrays.npz",**arrays);task.advance()
    jwrite(out/"lifecycle.json",dict(seconds=time.perf_counter()-begin,relay_connected=connected,relay_flush_ok=reporter.flush_ok))


if __name__=="__main__":main()
