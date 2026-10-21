import numpy as np
from ensemble_adapter import models
from benchmark_study import single_model
from conditional_noise import calculate


def test_fresh_benchmark_constructors_preserve_current_readouts():
    expected=models()
    for n in ('W','C'):
        measured=single_model(n,{})
        for key in ('currents','stress','lambdas','fields','current_scales'):
            assert measured[key]==expected[n][key],(n,key)


def test_anchored_variance_matches_exact_discrete_moments():
    k=np.array([[1+2j,-.3+.2j,.7-1j],[.2+.4j,-.1+2j,1-.3j],[-.4+.1j,.5-.2j,.1+.8j]])
    p=np.array([.2,.3,.5]);means=np.r_[k@p,(k[1]**2+k[2]**2)@p]
    for L in (1,2,256):
        a,_=calculate(k,3*p,.7+.2j,-.4+.1j,L)
        b,_=calculate(k,3*p,.7+.2j,-.4+.1j,L,means)
        np.testing.assert_allclose(a['covariance'],b['covariance'],rtol=1e-13,atol=1e-14)
        np.testing.assert_allclose(a['mean'],b['mean'],rtol=1e-13,atol=1e-14)


def test_radius_conditioning_matches_current_full_readout():
    from radial_cartan import preflight
    from run_study import freeze
    result=preflight(freeze())
    assert len(result['checks'])==6
    assert result['kernel_mean_max_error']<1e-8
