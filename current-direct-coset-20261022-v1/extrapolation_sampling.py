"""Sampling covariance and double-evaluation cost of the signed control."""
import os
for _k in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):os.environ[_k]="1"
import time
import numpy as np
from ensemble_adapter import models,sha
from run_study import freeze,jwrite,DATA,POSITIONS
from spectral import SpectralLaw
from conditional_curves import draw_bank,conditional_kernels
from raw_forward_audit import cartan_conditional
from population import PopulationBank
from direct_wzw_progress import progress_run


def main():
    p=freeze();out=DATA/"extrapolation_sampling";out.mkdir(exist_ok=True);rows=[];arrays={};begin=time.perf_counter()
    z=np.array(POSITIONS[0][:2]);scale=(z[0]-z[1])**2
    keys=[(k,(0,0),(0,1)) for k in ("S","G","H")]
    jwrite(out/"stage_protocol.json",dict(protocol_sha256=p["protocol_sha256"],source_sha256=sha(__file__),
        R="symmetric",L=256,alpha=0.,samples=1024,repeats=4,batch=16,base_seed=2026102291,
        coupling="same random uniform inputs to each CURRENT inverse radial CDF and shared angles/phases",
        estimator="2*amplitude_conditional_half-amplitude_conditional_full; unchanged finite readout",
        covariance_identity="Cov(2Y-X)=4Cov(Y)+Cov(X)-2(Cov(X,Y)+Cov(Y,X))",
        scope="narrow canonical Cartan check; not covariance for trained full bank; empirical uncertainty not a tail certificate"))
    with progress_run("Current W/C: signed-estimator sampling covariance",
        "Account for both spectral evaluations and their common-random-number covariance",close_timeout=5) as reporter:
        connected=reporter.wait_connected(timeout=10)
        with reporter.task("Signed Cartan estimator checks",total=2,unit="presentations") as task:
            for n,m in models().items():
                samples=[];seconds=[]
                for fraction in (1.,.5):
                    law=SpectralLaw(0.,p["epsilons"]["symmetric"]*fraction,.01,1000.,"symmetric",40)
                    values=[];mark=time.perf_counter()
                    for rep in range(4):
                        for batch in range(16):
                            seed=2026102291+rep*10000+batch*197
                            k=conditional_kernels(draw_bank(law,256,16,np.random.default_rng(seed)),law,z,keys)
                            values.extend(cartan_conditional(m,k[keys[0]],-k[keys[1]]**2-k[keys[2]]**2)*scale)
                    seconds.append(time.perf_counter()-mark);samples.append(np.array(values))
                x,y=samples;signed=2*y-x;v=np.c_[x.real,x.imag,y.real,y.imag]
                cov=np.cov(v,rowvar=False);A=np.c_[-np.eye(2),2*np.eye(2)]
                direct=np.cov(np.c_[signed.real,signed.imag],rowvar=False)
                reference=[]
                for integral_root in (None,DATA/"half_integrals"):
                    bank=PopulationBank(n,"symmetric",0.,256,integral_root=integral_root)
                    value=bank.evaluate();reference.append(complex(value[8],value[60]))
                target=2*reference[1]-reference[0]
                rows.append(dict(name=n,full_half_real_covariance=cov,signed_real_covariance=direct,
                    covariance_identity_error=float(np.linalg.norm(direct-A@cov@A.T)),
                    covariance_if_independent=4*cov[2:,2:]+cov[:2,:2],
                    signed_mean=[signed.mean().real,signed.mean().imag],signed_population_target=[target.real,target.imag],
                    RMS_sampling_SE=float(np.sqrt(np.trace(direct)/(2*len(signed)))),
                    evaluation_seconds=seconds,combined_seconds=sum(seconds),samples_per_law=len(signed)))
                arrays[n+"_full"]=x;arrays[n+"_half"]=y;arrays[n+"_signed"]=signed;task.advance()
    jwrite(out/"results.json",rows);np.savez_compressed(out/"arrays.npz",**arrays)
    jwrite(out/"lifecycle.json",dict(seconds=time.perf_counter()-begin,relay_connected=connected,relay_flush_ok=reporter.flush_ok))


if __name__=="__main__":main()
