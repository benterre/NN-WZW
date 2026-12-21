"""Independent reconstruction and direct finite-frequency MC checks.
Does not alter the ensemble extraction or exact-expectation files.
"""
from pathlib import Path
import json,sys
import numpy as np
from scipy.special import jv

ROOT=Path(__file__).resolve().parents[1]
OUT=Path(__file__).resolve().parent
sys.path[:0]=[str(ROOT/'ensemble_mode'),str(ROOT/'identification')]
from neural_mode_substitution import SubstitutedPhysicalProbe
from exact_mode_expectation import ModeMoments

variables=[(0,0),(0,2),(1,1),(2,0),(2,2)]
data=np.load(ROOT/'ensemble_mode/MODE_POLYNOMIALS.npz')
rng=np.random.default_rng(9958421)
checks=[];monomials=set()
for name in ['su2_3','su3_2']:
    probe=SubstitutedPhysicalProbe(name)
    for scale in [1.,3.,30.,100.]:
        gamma=np.zeros((3,3),complex)
        vals=(rng.normal(size=5)+1j*rng.normal(size=5))*scale
        for (n,k),v in zip(variables,vals):gamma[n,k]=v
        actual=probe.coefficients(gamma)
        delta=0.;norm=1.
        for c,(label,*_) in enumerate(probe.channels):
            for n in range(3):
                exp=data[f'{name}_c{c}_n{n}_exponents']
                coefficients=data[f'{name}_c{c}_n{n}_coefficients']
                monomials.update(map(tuple,exp))
                value=np.prod(vals[None,:]**exp,axis=1)@coefficients
                delta=max(delta,float(abs(value-actual[label][n]).max()))
                norm=max(norm,float(abs(actual[label][n]).max()))
        assert delta/norm<1e-10
        checks.append(dict(side=name,Gamma_scale=scale,max_absolute=delta,relative_to_max_coefficient=delta/norm))

# Direct iid draws of the actual alpha=.5 frequency law. Only distributional
# comparison is used; none of these pools appears in training or confirmation.
L=8;count=20000;epsilon=.02;lo=.001;hi=400.;R=1.;S=.5
Z=(np.exp(-epsilon*lo)-np.exp(-epsilon*hi))/epsilon
u=rng.random((count,L))
p=-np.log(np.exp(-epsilon*lo)-u*(np.exp(-epsilon*lo)-np.exp(-epsilon*hi)))/epsilon
angle=rng.uniform(0,2*np.pi,(count,L))
empirical=[]
for ni,ki in variables:
    n,k=ni+1,ki+1
    single=-2*((-1)**n)*Z*(1j**(n-k))*R**n*S**(1-k)*jv(n,2*p*R)*jv(1-k,2*p*S)*np.exp(1j*(k-n)*angle)
    empirical.append(single.mean(axis=1))
empirical=np.stack(empirical,axis=1)
exact=ModeMoments(order=28)
moments=[]
for exp in sorted(monomials):
    values=np.prod(empirical**np.array(exp)[None,:],axis=1)
    target=exact.empirical_product(exp,L)
    mean=values.mean()
    se_r=float(values.real.std(ddof=1)/np.sqrt(count))
    se_i=float(values.imag.std(ddof=1)/np.sqrt(count))
    zr=abs(mean.real-target)/max(se_r,1e-300)
    zi=abs(mean.imag)/max(se_i,1e-300)
    assert zr<6 and zi<6,(exp,zr,zi)
    moments.append(dict(exponents=list(map(int,exp)),exact_expectation=float(target),
                        MC_mean_real=float(mean.real),MC_mean_imag=float(mean.imag),
                        MC_SE_real=se_r,MC_SE_imag=se_i,real_z=float(zr),imag_z=float(zi)))
record=dict(status='PASS independent determinant-polynomial and finite-frequency checks',
            reconstruction=checks,max_reconstruction_relative=max(q['relative_to_max_coefficient'] for q in checks),
            direct_MC_width=L,independent_MC_pools=count,
            exact_angular_selection_and_set_partition_formula_reviewed=True,
            numeric_cleanup='1e-18 weight and1e-14final polynomialcoefficient thresholds in extraction; roundoff tolerances, not symbolic exact arithmetic',
            moments=moments,
            maximum_MC_standardized_error=max(max(q['real_z'],q['imag_z']) for q in moments),
            scope='Independent stochastic sanity check supports exact combinatorial moment implementation; MonteCarlo check itself is not proof of exactness or a trained outcome')
(OUT/'EXACT_MODE_EXPECTATION_AUDIT.json').write_text(json.dumps(record,indent=2)+'\n')
print(json.dumps({k:v for k,v in record.items() if k not in ['moments','reconstruction']},indent=2))
