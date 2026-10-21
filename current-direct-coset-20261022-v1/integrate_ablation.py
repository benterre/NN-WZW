"""Evaluate the historical signed-estimator control, without retuning main eps."""
import os
for _k in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):os.environ[_k]="1"
from pathlib import Path
import gc
import time
import numpy as np
from scipy.special import gammaincc,gamma
from ensemble_adapter import load_program,CachedRadialEvaluator,HERE,sha
from run_study import freeze,jwrite,DATA,REGULATORS,PATTERNS,POSITIONS,FRESH,pattern_key
from direct_wzw_progress import progress_run


def main():
    p=freeze();root=DATA/"half_integrals";root.mkdir(exist_ok=True)
    jwrite(root/"stage_protocol.json",dict(protocol_sha256=p["protocol_sha256"],source_sha256=sha(__file__),
        estimator="2*y(epsilon/2)-y(epsilon), same finite endpoints and unchanged finite readout",
        alpha=0.,widths=[256,4096],main_epsilon_retuned=False,
        interpretation="executed ablation; leading-error cancellation not presumed for R2/R3 or finite endpoints",
        tail_bounds={r:{str(div):{str(n):float(gamma(n)*gammaincc(n,p["epsilons"][r]/div*1000)/(p["epsilons"][r]/div)**n)
                    for n in (1,2,4)} for div in (1,2)} for r in REGULATORS},
        tail_scope="positive exp-profile upper envelopes of radial p^(n-1) tails; no tail omitted in actual finite integrals"))
    records=[];start=time.perf_counter()
    with progress_run("Current W/C: signed extrapolation ablation",
        "Separate half-epsilon evaluations at unchanged endpoints; no main-protocol substitution",close_timeout=5) as progress:
        connected=progress.wait_connected(timeout=10)
        with progress.task("Half-epsilon population controls",total=312,unit="configurations") as task:
            for bank,positions in (("historical",POSITIONS),("fresh",FRESH)):
                out=root/bank;out.mkdir(exist_ok=True)
                for r in REGULATORS:
                    for pi,pattern in enumerate(PATTERNS):
                        programs={n:load_program(DATA/"compiled_pairs_v1"/f"{n}_{pattern_key(pattern)}.pkl") for n in ("W","C")}
                        for zi,z in enumerate(positions):
                            path=out/f"{r}_{pi:02d}_g{zi}.npz"
                            if path.exists():task.advance();continue
                            arrays={"alpha":np.array([0.]),"positions":np.array(z[:len(pattern)])}
                            begin=time.perf_counter()
                            for order in (24,40):
                                ev=CachedRadialEvaluator([0.],z[:len(pattern)],ir=.01,uv=1000.,
                                    epsilon=p["epsilons"][r]/2,regulator=r,order=order,max_cache_bytes=32*1024**2)
                                for n,program in programs.items():
                                    c,ind,diag=program.integrate(ev)
                                    arrays[f"{n}_q{order}"]=c;arrays[f"{n}_indicator_q{order}"]=ind
                                del ev;gc.collect()
                            for n,program in programs.items():
                                arrays[n+"_continuum"]=program.holomorphic_components(z[:len(pattern)])
                                arrays[n+"_reference"]=arrays[n+"_continuum"].sum()
                            np.savez_compressed(path,**arrays)
                            records.append(dict(bank=bank,regulator=r,pattern=pattern,geometry=zi,
                                seconds=time.perf_counter()-begin,
                                gain_graph_sha256={n:sha(DATA/"compiled_pairs_v1"/f"{n}_{pattern_key(pattern)}.pkl") for n in ("W","C")}))
                            jwrite(root/"integration_records.json",records);task.advance()
    jwrite(root/"lifecycle.json",dict(seconds=time.perf_counter()-start,relay_connected=connected,relay_flush_ok=progress.flush_ok))


if __name__=="__main__":main()
