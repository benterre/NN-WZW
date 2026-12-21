"""Independent exponential-generating-function collision check and real draws."""
from pathlib import Path
from itertools import product
from math import factorial, comb, prod
import json
import numpy as np
from scipy.special import jv
from multiset_moments import EmpiricalMoments, VARIABLES, conjugate_exponent

ROOT=Path(__file__).resolve().parent


def egf(moment, counts, width):
    counts=tuple(int(n) for n in counts)
    degree=sum(counts)
    if not degree:return 1.
    zero=(0,)*len(counts)
    base={b:moment.one_feature(b)/prod(factorial(n) for n in b)
          for b in product(*(range(n+1) for n in counts)) if any(b)}
    base={b:v for b,v in base.items() if v}
    power={zero:1.}; answer=0.
    for k in range(1,min(degree,width)+1):
        result={}
        for a,v in power.items():
            for b,w in base.items():
                c=tuple(x+y for x,y in zip(a,b))
                if all(x<=y for x,y in zip(c,counts)):
                    result[c]=result.get(c,0.)+v*w
        power=result
        answer+=comb(width,k)*power.get(counts,0.)
    return answer*prod(factorial(n) for n in counts)/width**degree


def main():
    moment=EmpiricalMoments(order=32)
    # Every exponent in the delivered matrix-product/covariance calculation.
    p=np.load(ROOT.parents[1]/'section5_finite_neural_20261104/ensemble_mode/MODE_POLYNOMIALS.npz')
    singles=set(tuple(e)+(0,0) for key in p.files if key.endswith('_exponents') for e in p[key])
    exponents=set()
    for a in singles:
        for b in singles:
            exponents.add(tuple(x+y for x,y in zip(a,b)))
            exponents.add(tuple(x+y for x,y in zip(a,conjugate_exponent(b))))
    maxerror=0.
    for width in [4,8,256,131072]:
        for e in exponents:
            actual=moment.empirical(e,width); independent=egf(moment,e,width)
            delta=abs(actual-independent)/max(1.,abs(actual))
            maxerror=max(maxerror,delta)
            assert delta<1e-11,(width,e,delta)
    # Actual independent frequency pools; no quadrature-node sampling.
    rng=np.random.default_rng(11260401); n=50000; width=8; eps=.02; lower=.001; upper=400.
    radial=-np.log(np.exp(-eps*lower)-rng.random((n,width))*(np.exp(-eps*lower)-np.exp(-eps*upper)))/eps
    angle=rng.uniform(0,2*np.pi,(n,width)); values=[]
    for ni,ki in VARIABLES:
        nn,kk=ni+1,ki+1
        g=-2*(-1)**nn*moment.Z*1j**(nn-kk)*.5**(1-kk)*jv(nn,2*radial)*jv(1-kk,radial)*np.exp(1j*(kk-nn)*angle)
        values.append(g.mean(axis=1))
    a,b,c,d,e=values
    trials=[((4,0,0,0,0,0,0),a**4),((8,0,0,0,0,0,0),a**8),
            ((12,0,0,0,0,0,0),a**12),((6,1,0,1,0,0,0),a**6*b*d),
            ((0,1,0,1,0,1,1),b*d*b.conjugate()*d.conjugate())]
    records=[]
    for exponent,draws in trials:
        expected=moment.empirical(exponent,width); estimate=draws.mean()
        se_real=float(draws.real.std(ddof=1)/np.sqrt(n))
        records.append({'counts':exponent,'exact_collision_sum':expected,'MC_real_mean':float(estimate.real),
                        'MC_imaginary_mean':float(estimate.imag),'MC_real_standard_error':se_real,
                        'real_difference_in_standard_errors':float((estimate.real-expected)/se_real)})
    report={'status':'PASS independent EGF collision identity; actual-frequency MC diagnostic retained',
            'compared_exponents':len(exponents),'max_EGF_relative_scaled_error':maxerror,
            'Monte_Carlo_pools':n,'Monte_Carlo_width':width,'Monte_Carlo_seed':11260401,
            'Monte_Carlo_scope':'Finite samples and heavy high-degree tails; z scores diagnostic, not a uniform confidence bound',
            'development_correction':'Initial direct-MC verifier omitted elementary S^(1-k) radial scaling for off-diagonal modes. Corrected in verifier only; empirical-moment production formula unchanged. Superseded diagnostic retained explicitly.',
            'records':records}
    assert max(abs(v['real_difference_in_standard_errors']) for v in records)<6
    (ROOT/'MOMENT_VERIFICATION.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
