"""Independent angular-feature quadrature and a larger native neural-bank check."""
from pathlib import Path
import json,numpy as np
from neural_mode_substitution import empirical_modes,mean_modes,SubstitutedPhysicalProbe,relative
import finite_probe as F

ROOT=Path(__file__).resolve().parent

def angular_coefficients(pool,n,radius,points=2048):
    theta=np.arange(points)*2*np.pi/points
    z=radius*np.exp(1j*theta)
    # Direct angular integration of the original trigonometric neural features,
    # independent of the Bessel identity used by empirical_modes.
    values=np.stack([F.feature_vector(v,pool) for v in z])
    return np.mean(np.exp(1j*n*theta)[:,None]*values,axis=0)*radius**n

def skew_pair(a,b):
    return np.sum(a.reshape(-1,2)[:,0]*b.reshape(-1,2)[:,1]-a.reshape(-1,2)[:,1]*b.reshape(-1,2)[:,0])

def main():
    pool=F.sample_frequencies(8,881110,lo=.001,hi=160.,eps=.05)
    direct=np.array([[skew_pair(angular_coefficients(pool,n,1.),angular_coefficients(pool,1-k,.5)) for k in range(1,4)] for n in range(1,4)])
    bessel=empirical_modes(pool)
    delta=float(abs(direct-bessel).max());assert delta<1e-10,delta
    probes=[SubstitutedPhysicalProbe(name) for name in ['su2_3','su3_2']]
    xs=np.linspace(.105,.395,30);eps=.02;upper=400.;mean=mean_modes(eps,upper)
    rows=[]
    for L in [32768,131072]:
        for seed in [920111,920112,920113]:
            bank=F.sample_frequencies(L,seed,lo=.001,hi=upper,eps=eps)
            gamma=empirical_modes(bank)
            row=dict(L=L,seed=seed,mode_max_difference_from_regulated_mean=float(abs(gamma-mean).max()),physical=[])
            for probe in probes:
                values=probe.curve(probe.coefficients(gamma),xs)
                exact=probe.curve(probe.reference,xs)
                regulated=probe.curve(probe.coefficients(mean),xs)
                row['physical'].append(dict(side=probe.name,relative_native_to_CAR_finitegrade=relative(values,exact),relative_native_to_regulated_Gaussian=relative(values,regulated)))
            rows.append(row)
    result=dict(status='PASS',angular_quadrature_points=2048,neural_Bessel_vs_direct_feature_quadrature_max=delta,
                averaging='quadrature fixture is an actual fixedfrequency neuralnetwork; largebank rows are individual nativefiniteLfrequencybanks, not GaussianmeanWick replacements',
                regulator=dict(epsilon=.02,lower=.001,upper=400.,R=1.,S=.5),
                actual_readout='finitegrade neural angularmode charged Riesz polynomials, conditionalWickordered within bra andket; fixedrepresentationpowers in the declared finitegrade sewn readout',
                warning='Finitegrade angularsewing is a different observable from bare pointwise charge6fourpoint correlator. It does not establish an allgrade pointwise blockidentity.',rows=rows)
    (ROOT/'NEURAL_MODE_VERIFICATION.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))

if __name__=='__main__':main()
