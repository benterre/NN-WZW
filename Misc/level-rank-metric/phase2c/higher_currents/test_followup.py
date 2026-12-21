"""Independent finite probability and ordered-CAR checks for the neural follow-up."""
import math
import numpy as np
import pytest
from followup_neural import conditional_moments,empirical_risk,two_site_fock_check
from run_currents import charge_law,noisy_moments


@pytest.mark.parametrize('k',[2,3,8])
def test_neural_conditional_moments_against_exact_discrete_law(k):
    p=.375;sbar=p*(1-p);noise=.35
    actual=conditional_moments([p],k,sbar,noise)[:,0]
    independent=noisy_moments(*charge_law(k,p),noise)
    assert np.max(np.abs(actual-independent))<1e-10


def test_constant_neural_initialization_recovers_fixed_state_risk():
    p=.375;r=empirical_risk(np.repeat(p,9),p*(1-p),.35)
    assert abs(r['risk_reduction']-.00030082040071514307)<1e-14


@pytest.mark.parametrize('seed',[142,891,902])
def test_nontrivial_two_site_mixed_state_fock_derivation(seed):
    rng=np.random.default_rng(seed)
    a=rng.normal(size=(2,2))+1j*rng.normal(size=(2,2))
    u,_=np.linalg.qr(a);c=u@np.diag([.2,.7])@u.conj().T
    result=two_site_fock_check(c)
    assert result['third_error']<1e-14
    assert result['fourth_error']<1e-14
    assert result['density_trace_error']<1e-14
    assert result['minimum_density_eigenvalue']>0
