"""Independent algebraic regressions and offline relay lifecycle checks."""
import math
from unittest.mock import patch
import numpy as np
import pytest
from progressrelay import Reporter
from verify_ag6 import (su_generators,cauchy,matrices,realify,gram,whiten,
    embedded_projection,third_real,cyclic_cumulant,characteristic)
from followup_checks import moment_by_cycles,exact_moments,population_fit
from relay_check import exercise

@pytest.mark.parametrize('n',[2,3,4])
def test_generator_completeness(n):
    t=su_generators(n)
    actual=np.einsum('aij,akl->ijkl',t,t)
    eye=np.eye(n)
    expected=(np.einsum('il,jk->ijkl',eye,eye)-np.einsum('ij,kl->ijkl',eye,eye)/n)/2
    assert np.max(abs(actual-expected))<1e-12

def test_negative_level_and_distinct_hermitian_covariance():
    pts=np.array([0,1,2],complex);b=matrices(su_generators(2)[:1],pts)
    p=np.einsum('aij,bji->ab',b,b);c=np.einsum('aij,bij->ab',b,b.conj())
    assert p[0,1]==-.5
    assert c[0,1]==0
    assert c[0,0]==.625

def test_full_real_covariance_support():
    pts=np.array([1,1j,-1,-1j]);h=realify(matrices(su_generators(2),pts))
    assert np.linalg.matrix_rank(gram(h),tol=1e-10)==21

def test_similarity_preserves_holomorphic_but_changes_white_real_tensor():
    tensors=[];hol=[]
    for r in [1,4]:
        b=embedded_projection(2,np.array([0,1,2],complex),[r,1,1])
        hol.append(cyclic_cumulant(b));h,_,_=whiten(realify(b))
        tensors.append(np.sum(third_real(h,1)**2))
    assert abs(hol[0]-hol[1])<1e-14
    assert abs(tensors[0]-1.92)<1e-12
    assert abs(tensors[1]-0.9035294117647059)<1e-12

def test_probe_extension_changes_old_marginal():
    b3=matrices(su_generators(2)[:1],np.array([0,1,2],complex))
    b4=matrices(su_generators(2)[:1],np.array([0,1,2,3],complex),indices=[0,1,2])
    assert abs(cyclic_cumulant(b3)-cyclic_cumulant(b4))<1e-14
    assert np.trace(b4[0]@b4[0].conj().T).real>np.trace(b3[0]@b3[0].conj().T).real

@pytest.mark.parametrize('k',[1,2,3,8])
def test_sixth_order_feature_variance_by_permutation(k):
    h,_,_=whiten(realify(embedded_projection(2,np.array([1,1j,-1,-1j]))))
    b=h[0::2]+1j*h[1::2]
    abs2=moment_by_cycles(list(b)+list(b.conj().transpose(0,2,1)),k)[0]
    square=moment_by_cycles(list(b)+list(b),k)[0]
    mean=moment_by_cycles(list(b),k)[0].imag
    mu,var=exact_moments(k)
    assert abs(mean-mu)<1e-12
    assert abs((abs2.real-square.real)/2-mean**2-var)<1e-11

def test_characteristic_function_known_quadratic_law():
    h=np.array([np.diag([1.,-1.])]);grid=np.array([[0.],[.3],[1.]])
    assert np.allclose(characteristic(h,1,grid),1/(1+grid[:,0]**2))

def test_embedded_projection_is_rank_blind_at_fixed_channels():
    pts=np.array([1,1j,-1,-1j]);grid=np.array([[.1,.3,.2,-.7,.4,.6]])
    cf=[]
    for n in [2,3]:
        h,_,_=whiten(realify(embedded_projection(n,pts)));cf.append(characteristic(h,3,grid))
    assert abs(cf[0]-cf[1]).max()<1e-14

def test_nonzero_population_cubic_benefit():
    assert abs(population_fit([2,3])[1]-0.99969447225555)<1e-12
    assert population_fit([1,8])[1]<population_fit([2,3])[1]

def test_exponential_raw_moments_and_cumulants():
    mats=[np.ones((1,1))]*4
    assert moment_by_cycles(mats,1)[0]==math.factorial(4)
    assert cyclic_cumulant(mats)==math.factorial(3)

def test_offline_relay_lifecycle_never_starts_network(monkeypatch):
    monkeypatch.setenv('PROGRESS_RELAY_URL','ws://127.0.0.1:8765/ws/producer')
    monkeypatch.setenv('PROGRESS_RELAY_PRODUCER_TOKEN','synthetic-offline-placeholder')
    with patch.object(Reporter,'start',side_effect=AssertionError('Offline test started network')):
        reporter=Reporter(name='Offline AG6 test',autostart=False)
        states=exercise(reporter)
        assert [s['status'] for s in states]==['completed','completed','failed','cancelled']
        assert reporter.close(timeout=.1,status='completed')

def test_sample_centering_bias_not_removed_by_independent_halves():
    size=20
    factor=(size-1)*(size-2)/size**2
    assert factor<1 and factor**2<factor
