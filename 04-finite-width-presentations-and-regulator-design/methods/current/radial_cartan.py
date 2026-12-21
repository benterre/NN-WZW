"""Historical Cartan conditional task adapted to CURRENT shared-radius fields.

The unmodified current pair compiler performs Gaussian/angle/phase algebra.
Only its radial leaves are conditioned on one radius. A separate scalar
control variate gives an unbiased residual-radial estimator. Both retain the
complete repeated-neuron diagonal; neither is the diagonal-dropping U-statistic.
"""
import time
from functools import lru_cache
from fractions import Fraction as F
import numpy as np
from scipy.special import jv
from ensemble_adapter import models,sha
from conditional_noise import calculate,anchored_means,coefficients,POSITION
from pair_block_graph import compile_pairs
from dag_engine import evaluate_dag,compile_dag
from shared_coefficients import compile_observable
from radial_cache import CachedRadialEvaluator
from spectral import SpectralLaw,_radial_rule
from run_study import DATA,jwrite


@lru_cache(maxsize=1)
def graphs():
    pairs=[(('s',0,0),('s',0,1)),(('q',0,0),('q',0,1)),(('p',0,0),('q',0,1))]
    expressions=[{(pair,):(F(1),F(0))} for pair in pairs]
    expressions.append({(pairs[1],pairs[1]):(F(1),F(0)),(pairs[2],pairs[2]):(F(1),F(0))})
    return [compile_pairs(expression,2) for expression in expressions]


class RadiusEvaluator:
    """CURRENT Fourier radial symbol conditioned on its single neuron radius.

    Dividing its current integrand by dnu/dp gives
    Z^h p^(n-2h alpha) J_n(2|wave.z|p) exp(-in arg(wave.z)).
    No readout or normalizer changes; p0=1 as in the frozen protocol.
    """
    def __init__(self,radius,law):
        self.radius=np.asarray(radius).ravel();self.law=law;self.positions=tuple(POSITION)
        self.order=0  # Radius is conditioned, so this object performs no radial quadrature.
        self.alphas=np.full(len(self.radius),law.alpha);self.radials={};self.radial_absolute={}
        self.maximum_reduction_terms=1
    def radial(self,symbol):
        if symbol not in self.radials:
            h,n,wave=symbol;z=sum(x*y for x,y in zip(wave,self.positions));r=abs(z)
            if r==0 and n:value=np.zeros(len(self.radius),complex)
            else:
                pref=np.exp(h*self.law.log_L+(n-2*h*self.law.alpha)*np.log(self.radius))
                value=pref*jv(n,2*r*self.radius)*(np.exp(-1j*n*np.angle(z)) if r else 1.)
            self.radials[symbol]=value;self.radial_absolute[symbol]=abs(value)
        return self.radials[symbol]


def kernels(radius,law):
    ev=RadiusEvaluator(radius,law)
    # At width one every pair belongs to the SAME neuron, including q=G^2+H^2.
    # Summing the exact inverse-L coefficients at L=1 performs that restriction.
    return np.array([np.asarray(evaluate_dag(g,ev)[0].sum(axis=0),complex) for g in graphs()])


def estimate(k,a,b,L,scalar_mean=None):
    s,g,h,q=k.reshape(4,-1,L)
    scalar=s.mean(axis=1) if scalar_mean is None else scalar_mean
    return a*scalar+b*(g.mean(axis=1)**2+h.mean(axis=1)**2+(q-g*g-h*h).sum(axis=1)/L**2)


def moments(law,order=40):
    # Current composite radial quadrature resolves the highest product wave.
    radius=4*max(abs(POSITION[0]-POSITION[1]),abs(POSITION[0]+POSITION[1]))
    p,w=_radial_rule(law.ir,law.uv,order,radius)
    probability=w*np.exp(law.log_regulator(p)+(2*law.alpha-1)*np.log(p)-law.log_L)
    return p,probability,kernels(p,law)


def preflight(p):
    m=models();law=SpectralLaw(.5,p['epsilons']['symmetric'],.01,1000.,'symmetric',40)
    _,weights,k=moments(law,40);measured=k@weights;anchor=anchored_means(law);checks=[]
    for n,model in m.items():
        a,b=coefficients(model)
        graph=compile_dag(compile_observable([model['currents'][2]]*2,model['lambdas'],
            sharing='shared',ghost_convention='draft',scalar_phases='shared'))
        ev=CachedRadialEvaluator([.5],POSITION,ir=.01,uv=1000.,epsilon=law.epsilon,
            regulator='symmetric',order=40,max_cache_bytes=16*1024**2)
        co=evaluate_dag(graph,ev)[0][:,0]*(POSITION[0]-POSITION[1])**2
        for L in (1,256,4096):
            actual=complex(np.polynomial.polynomial.polyval(1/L,co))
            radial=a*measured[0]+b*((1-1/L)*(measured[1]**2+measured[2]**2)+measured[3]/L)
            error=float(abs(actual-radial));assert error<1e-8*max(1,abs(actual)),(n,L,actual,radial)
            checks.append(dict(name=n,L=L,full_current_compiler_target=actual,radial_conditional_target=radial,absolute_error=error))
    assert np.max(abs(measured-anchor))<1e-8
    return dict(source_sha256=sha(__file__),kernel_mean_max_error=float(np.max(abs(measured-anchor))),checks=checks,
        actual_readout_coefficients={n:dict(a=coefficients(model)[0],b=coefficients(model)[1]) for n,model in m.items()},
        interpretation='independent current full-readout compiler versus integrated radius-conditional kernels; unchanged finite expectation')


def study(p,reporter):
    from sampling_study import stats
    out=DATA/'radial_sampling';out.mkdir(exist_ok=True);m=models();records=[];sample_rows=[]
    jwrite(out/'stage_protocol.json',dict(protocol_sha256=p['protocol_sha256'],source_sha256=sha(__file__),
        predecessor='level-rank-metric/same_theory/alpha_finite_width/sampling.py:conditional_cartan,cartan_noise',
        current_backend='CURRENT PairGraphBuilder/evaluate_dag; radial leaf conditioning; no new state space',
        estimators=['radius-conditional full shared law','residual radial with exact scalar control variate'],
        diagonal='E_angle(G_i^2+H_i^2), retained; never replaced by products of angular means',
        scalar_control='a*(exact E[S]-sample mean E[S|p]); fixed coefficient, expectation zero, not a readout change',
        variance='complete estimator variance by joint shared-radius degree-two Hoeffding; current radial rules order24/40/56',
        samples=dict(profile='symmetric',alphas=[0.,.5,1.],L=[256,4096],repeats=4,samples_per_repeat=1024,batch=16,
                     seeds=[2026102401,2026102402,2026102403,2026102404]),
        gates=p['sampling'],timing='data collection shares kernels across W/C; use separate fresh-worker cost records'))
    with reporter.task('Verify radius conditioning against current readout',total=1,unit='protocol') as task:
        jwrite(out/'preflight.json',preflight(p));task.advance()
    with reporter.task('Current shared-radius conditional variances',total=18,unit='laws') as task:
        for r in p['regulators']:
            for alpha in p['alpha_centres']:
                law=SpectralLaw(alpha,p['epsilons'][r],.01,1000.,r,40);anchor=anchored_means(law)
                for order in (24,40,56):
                    radius,w,k=moments(law,order)
                    for n,model in m.items():
                        a,b=coefficients(model)
                        for L in (256,4096):
                            for estimator in ('radius-conditional','residual radial'):
                                kk=k[:3].copy()
                                if estimator=='residual radial':kk[0]=anchor[0]
                                value,first=calculate(kk,w*len(w),a,b,L,anchor,diagonal=k[3])
                                value.update(name=n,regulator=r,alpha=alpha,L=L,order=order,estimator=estimator,
                                    low_radius_first_order_variance=float(np.sum(w*(radius<.02)*abs(first)**2)/L))
                                records.append(value)
                jwrite(out/'variances.json',records);task.advance()
    with reporter.task('Independent radial Cartan estimation checks',total=6,unit='cells') as task:
        for ci,(L,alpha) in enumerate((L,a) for L in (256,4096) for a in (0.,.5,1.)):
            law=SpectralLaw(alpha,p['epsilons']['symmetric'],.01,1000.,'symmetric',40);anchor=anchored_means(law)
            values={(n,e):[] for n in m for e in ('radius-conditional','residual radial')};arrays={};mark=time.perf_counter()
            for rep in range(4):
                one={key:[] for key in values}
                for bi in range(64):
                    rng=np.random.default_rng(2026102401+rep+ci*100003+bi*197)
                    k=kernels(law.draw_radii(rng,(16,L)),law)
                    for n,model in m.items():
                        a,b=coefficients(model)
                        for e in ('radius-conditional','residual radial'):
                            one[n,e].extend(estimate(k,a,b,L,anchor[0] if e=='residual radial' else None))
                for key,v in one.items():values[key].extend(v);arrays[f'{key[0]}_{key[1]}_repeat{rep}']=np.array(v)
            for (n,e),v in values.items():
                a,b=coefficients(m[n]);target=a*anchor[0]+b*((1-1/L)*(anchor[1]**2+anchor[2]**2)+anchor[3]/L)
                row=stats(v,complex(target),1.5)
                exact=next(x for x in records if x['name']==n and x['regulator']=='symmetric' and x['alpha']==alpha and x['L']==L and x['order']==56 and x['estimator']==e)
                row.update(name=n,regulator='symmetric',L=L,alpha=alpha,estimator=e,
                    integrated_variance=exact['variance_complex'],
                    predicted_RMS_SE=float(np.sqrt(exact['variance_complex']/(2*len(v)))),
                    finite_law_gate_pass=bool(np.sqrt(exact['variance_complex']/(2*len(v)))<=p['sampling']['se_gate']),
                    empirical_total_gate_pass=bool(row['continuum_RMS_error']+1.96*row['RMS_sampling_SE']<=p['sampling']['total_error_gate']))
                row['integrated_variance_total_gate_pass']=bool(row['continuum_RMS_error']+1.96*row['predicted_RMS_SE']<=p['sampling']['total_error_gate'])
                row['continuum_gate_possible_by_sample_count']=bool(abs(complex(target)-1.5)/np.sqrt(2)<=p['sampling']['total_error_gate'])
                sample_rows.append(row)
            np.savez_compressed(out/f'R3_L{L}_a{alpha:g}.npz',**arrays)
            jwrite(out/'samples.json',sample_rows);task.advance()
    return dict(preflight=True,variance_rows=len(records),sampling_rows=len(sample_rows))
