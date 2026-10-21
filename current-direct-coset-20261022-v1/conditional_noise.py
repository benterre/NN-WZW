"""Hoeffding variance of the unchanged shared-bank Cartan conditional estimator.

The historical degree-two variance calculation is generalized to its CURRENT
three jointly distributed S,G,H kernels. One-neuron moments use importance
integration in log radius, covering the entire annulus, and randomized Sobol
replicates. This is not raw-network variance or full-bank covariance.
"""
import os
for _k in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):os.environ[_k]="1"
import time
import numpy as np
from scipy.stats import qmc
from ensemble_adapter import models,sha
from run_study import freeze,jwrite,DATA,REGULATORS
from conditional_curves import conditional_kernels
from raw_forward_audit import cartan_conditional
from spectral import SpectralLaw
from direct_wzw_progress import progress_run
from pair_block_graph import compile_pairs
from dag_engine import evaluate_dag
from radial_cache import CachedRadialEvaluator
from fractions import Fraction as F

POSITION=np.array([1.3+.1j,.3+.05j])
KEYS=[(k,(0,0),(0,1)) for k in ("S","G","H")]


def coefficients(model):
    a=complex(cartan_conditional(model,1.,0.));b=complex(cartan_conditional(model,0.,-1.))
    return a*(POSITION[0]-POSITION[1])**2,b*(POSITION[0]-POSITION[1])**2


def calculate(kernels,weights,a,b,L,population_means=None,diagonal=None):
    # Exact U-statistic decomposition INCLUDING the diagonal (repeated neuron)
    # terms in u. No term has been removed from the finite readout.
    s,g,h=kernels;norm=weights.mean()
    avg=lambda x:np.einsum('n,n...->...',weights,x)/len(weights)
    means=avg(np.c_[g,h]) if population_means is None else np.array(population_means[1:3])
    v=np.c_[g,h]-means
    diagonal=g*g+h*h if diagonal is None else diagonal
    u=a*s+b*diagonal/L
    mu=avg(u) if population_means is None else a*population_means[0]+b*population_means[3]/L
    first=u-mu+2*(1-1/L)*b*(v@means)
    cov=avg(v[:,:,None]*v[:,None,:].conj());pseudo=avg(v[:,:,None]*v[:,None,:])
    linear=avg(abs(first)**2)/L
    quadratic=2*(L-1)/L**3*abs(b)**2*np.sum(cov*cov).real
    hermitian=float(linear+quadratic)
    pseudovar=avg(first*first)/L+2*(L-1)/L**3*b*b*np.sum(pseudo*pseudo)
    covariance=np.array([[(hermitian+pseudovar.real)/2,pseudovar.imag/2],
                         [pseudovar.imag/2,(hermitian-pseudovar.real)/2]])
    mean=mu+(1-1/L)*b*np.sum(means*means)
    return dict(mean=[mean.real,mean.imag],covariance=covariance,
        variance_complex=hermitian,first_order_variance=float(linear),degenerate_second_order_variance=float(quadratic),
        normalization_integral=float(norm),
        low_radius_first_order_variance=None,
        importance_integrated_mean=[complex(avg(u)+(1-1/L)*b*np.sum(avg(np.c_[g,h])**2)).real,
                                   complex(avg(u)+(1-1/L)*b*np.sum(avg(np.c_[g,h])**2)).imag]),first


def anchored_means(law):
    pairs=[(('s',0,0),('s',0,1)),(('q',0,0),('q',0,1)),(('p',0,0),('q',0,1))]
    expressions=[{(pair,):(F(1),F(0))} for pair in pairs]
    expressions.append({(pairs[1],pairs[1]):(F(1),F(0)),(pairs[2],pairs[2]):(F(1),F(0))})
    ev=CachedRadialEvaluator([law.alpha],POSITION,ir=law.ir,uv=law.uv,
        epsilon=law.epsilon,regulator=law.regulator,order=40,max_cache_bytes=16*1024**2)
    return np.array([evaluate_dag(compile_pairs(expr,2),ev)[0][:,0].sum() for expr in expressions],complex)


def main():
    p=freeze();out=DATA/"conditional_noise";out.mkdir(exist_ok=True);m=models();rows=[];start=time.perf_counter()
    jwrite(out/"stage_protocol.json",dict(protocol_sha256=p["protocol_sha256"],source_sha256=sha(__file__),
        predecessor="level-rank-metric/same_theory/alpha_finite_width/sampling.py:cartan_noise",
        adaptation="joint S,G,H Hoeffding decomposition; shared frequencies/phases, all repeated-index terms",
        moment_integration="log-uniform radial importance; full annulus; uniform angles/phases; scrambled Sobol; exact current radial S/G/H/quadratic means anchor the Hoeffding decomposition",
        powers=[16,18],replicates=4,seeds=[2026102281,2026102282,2026102283,2026102284],
        variance_scope="complete amplitude-conditional Cartan estimator only; not raw networks or 104-coordinate bank",
        uncertainty="spread across independent scrambled integrations and resolution change; not a rigorous tail bound"))
    with progress_run("Current W/C: conditional Cartan variance",
        "Analytic Hoeffding decomposition with full-annulus one-neuron moments",close_timeout=5) as reporter:
        connected=reporter.wait_connected(timeout=10)
        with reporter.task("Shared-law conditional variance cells",total=18,unit="cells") as task:
            for ri,r in enumerate(REGULATORS):
                for ai,alpha in enumerate(p["alpha_centres"]):
                    law=SpectralLaw(alpha,p["epsilons"][r],.01,1000.,r,40)
                    means=anchored_means(law)
                    for power in (16,18):
                        for rep in range(4):
                            seed=2026102281+rep+100*ai+1000*ri
                            x=qmc.Sobol(3,scramble=True,seed=seed).random_base2(power)
                            radius=law.ir*np.exp(np.log(law.uv/law.ir)*x[:,0])
                            weights=np.exp(law.log_regulator(radius)+2*alpha*np.log(radius)-law.log_L)*np.log(law.uv/law.ir)
                            bank=(radius[:,None],(2*np.pi*x[:,1])[:,None],(2*np.pi*x[:,2])[:,None])
                            k=conditional_kernels(bank,law,POSITION,KEYS);kernels=np.array([k[key] for key in KEYS])
                            for n,model in m.items():
                                a,b=coefficients(model)
                                for L in (256,4096):
                                    result,first=calculate(kernels,weights,a,b,L,means)
                                    result["low_radius_first_order_variance"]=float(np.mean(weights*(radius<.02)*abs(first)**2)/L)
                                    rows.append(dict(name=n,regulator=r,alpha=alpha,L=L,power=power,replicate=rep,seed=seed,**result))
                    jwrite(out/"results.json",rows);task.advance()
    jwrite(out/"lifecycle.json",dict(seconds=time.perf_counter()-start,relay_connected=connected,relay_flush_ok=reporter.flush_ok))


if __name__=="__main__":main()
