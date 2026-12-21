"""Offline mathematical checks; no production relay connections."""
import itertools
import math
import numpy as np
import pytest
from run_currents import (current_cumulant, contraction_matrix, small_fock_checks,
                          charge_law, noisy_moments, population_mmd,
                          commuting_checks, mixed_charge_cumulants)


@pytest.mark.parametrize('dimension',[2,3,4])
def test_continuum_mixed_cumulants_against_commutators(dimension):
    rng=np.random.default_rng(1990+dimension)
    ts=[]
    for _ in range(4):
        b=rng.normal(size=(dimension,dimension))+1j*rng.normal(size=(dimension,dimension))
        b=(b+b.conj().T)/2;b-=np.trace(b)*np.eye(dimension)/dimension
        ts.append(b/math.sqrt(2*np.trace(b@b).real))
    z=[1.6,1.3,1.05,.85];a=contraction_matrix(z)
    f=a[0,1]*a[1,2]*a[2,0]
    comm=lambda x,y:x@y-y@x
    third=-f*np.trace(ts[0]@comm(ts[1],ts[2]))
    p=a[0,1]*a[1,2]*a[2,3]*a[3,0]
    r=a[0,2]*a[2,1]*a[1,3]*a[3,0]
    fourth=-p*np.trace(comm(ts[0],ts[1])@comm(ts[2],ts[3]))-r*np.trace(comm(ts[0],ts[2])@comm(ts[1],ts[3]))
    assert abs(current_cumulant(ts[:3],z[:3])-third)<1e-12
    assert abs(current_cumulant(ts,z)-fourth)<1e-12


def test_independent_fock_and_product_measurement():
    result=small_fock_checks()
    assert result['maximum_error']<1e-12
    assert abs(result['same_site_ordered_xyz_imag']-result['same_site_expected_imag'])<1e-15
    assert result['real_part_norm']==0


@pytest.mark.parametrize('k',[1,2,3,8])
def test_born_charge_exact_fourth(k):
    p=.375;x,w=charge_law(k,p);s=p*(1-p)
    assert abs(w.sum()-1)<1e-14
    assert abs(w@x)<1e-14
    assert abs(w@(x*x)-1)<1e-14
    assert abs(w@(x**3))<1e-14
    assert abs(w@(x**4)-3-(1-6*s)/(2*k*s))<1e-13


def test_gaussian_noise_changes_fourth_only_by_normalization():
    law=charge_law(3,.375);sd=.35;m=noisy_moments(*law,sd)
    raw=noisy_moments(*law,0)
    assert abs(m[2]-1)<1e-14
    assert abs(m[4]-3-(raw[4]-3)/(1+sd*sd)**2)<1e-13
    assert abs(population_mmd(law,law,sd,1))<1e-14


def test_dpp_positive_law_and_mixed_cumulants():
    r=commuting_checks()
    assert abs(r['full_dpp_probability_sum']-1)<1e-14
    assert r['minimum_probability']>0
    assert r['marginal_error']<1e-14
    assert max(x['error'] for x in r['mixed_cumulants'].values())<1e-14


def test_total_cumulance_in_exact_finite_mixture():
    probabilities=np.array([.1,.35,.7]);s=probabilities*(1-probabilities);u=s.mean();k=3
    exact=0.
    for p in probabilities:
        x,w=charge_law(k,p)
        rescaled=x*math.sqrt(p*(1-p)/u)
        exact+=w@rescaled**4/len(probabilities)
    expected=np.mean(s*(1-6*s))/(2*k*u*u)+3*np.var(s)/(u*u)
    assert abs(exact-3-expected)<1e-13
    assert abs(expected-np.mean(s*(1-6*s))/(2*k*u*u))>.1


def test_noncommuting_contraction_is_not_a_real_joint_moment():
    # Three Hermitian spin components have an imaginary ordered product.
    from run_currents import pauli
    value=current_cumulant(list(pauli()),[1.6,1.3,1.05],8)
    assert abs(value.real)<1e-14 and abs(value.imag)>1


def test_mixed_cumulant_general_formula_for_bernoulli():
    p=.31;matrix=np.array([[p]]);w=np.ones(1)
    assert abs(mixed_charge_cumulants(matrix,[w,w,w])-p*(1-p)*(1-2*p))<1e-14
    assert abs(mixed_charge_cumulants(matrix,[w,w,w,w])-p*(1-p)*(1-6*p*(1-p)))<1e-14
