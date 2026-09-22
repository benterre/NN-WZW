"""Offline independent checks of population response envelopes."""
import itertools
import numpy as np
import pytest
from scipy.special import roots_hermitenorm
from population_bounds import amplitude_basis, amplitude_envelopes, basis_constants, output_bounds, Law


@pytest.mark.parametrize('q',[2,4,8,16])
def test_amplitude_absolute_moments_and_parameter_gradients(q):
    x,w=roots_hermitenorm(200); w=w/np.sqrt(2*np.pi)
    b=amplitude_basis(x);tau=np.array([.15,.15])
    value_bound,grad_bound,_,_=amplitude_envelopes(q,tau)
    for signs in itertools.product([-1,1],repeat=2):
        theta=tau*np.array(signs);norm=np.sqrt(1+theta@theta)
        value=(b[0]+theta@b[1:])/norm
        grad=b[1:]/norm-value*theta[:,None]/norm**2
        assert np.dot(w,abs(value)**q)**(1/q)<=value_bound
        assert np.all((abs(grad)**q@w)**(1/q)<=grad_bound)
        if q==2:
            np.testing.assert_allclose(np.dot(w,value**2),1,rtol=2e-13)
            np.testing.assert_allclose(grad**2@w,(1+theta@theta-theta**2)/(1+theta@theta)**2,rtol=2e-13)


def test_independent_pointwise_lipschitz_and_linear_growth_bounds():
    x=np.linspace(-30,30,10003);b=amplitude_basis(x)
    slope,constant,lip=basis_constants()
    assert np.all(abs(b[1:])<=slope[:,None]*abs(x)+constant[:,None]+1e-12)
    derivative=(amplitude_basis(x+1e-5)[1:]-amplitude_basis(x-1e-5)[1:])/2e-5
    assert np.all(abs(derivative)<=lip[:,None]+1e-8)


def test_single_linear_field_exact_second_moment_envelope():
    law=Law();alpha=.4;tau=np.full(4,.15);key=('s',0,0)
    model={'currents':[{(key,):2.}], 'stress':{(key,):3.}}
    bound=output_bounds(model,law,(alpha,.7),16,tau,'concentration')
    expected=2*np.sqrt(law.L(alpha))*max(law.ir**(1-alpha),law.uv**(1-alpha))
    np.testing.assert_allclose(bound,[[2*expected,2*expected,0,0],[3*expected,3*expected,0,0]],rtol=2e-15)


def test_complex_ghost_coefficients_have_one_phase_unit():
    phase=np.linspace(-20,20,1003)
    total=abs(np.cos(phase))**2+abs(-1j*np.sin(phase))**2
    np.testing.assert_allclose(total,1,atol=3e-16,rtol=3e-16)


@pytest.mark.parametrize('q',[2,4,8,16])
@pytest.mark.parametrize('phase',[np.pi/4,-.7])
def test_offaxis_ghost_paired_nongaussian_amplitudes(q,phase):
    # This independently tests the pairwise L^(q/2) argument that improves
    # an unnecessarily loose l1 sum over the two real amplitudes.
    x,w=roots_hermitenorm(160);w=w/np.sqrt(2*np.pi)
    basis=amplitude_basis(x)
    theta=np.array([.15,-.15]);norm=np.sqrt(1+theta@theta)
    value=(basis[0]+theta@basis[1:])/norm
    deriv=basis[1:]/norm-value*theta[:,None]/norm**2
    for amplitude in [value,*deriv]:
        paired=amplitude[:,None]*np.cos(phase)-1j*amplitude[None,:]*np.sin(phase)
        squared=amplitude[:,None]**2*np.cos(phase)**2+amplitude[None,:]**2*np.sin(phase)**2
        np.testing.assert_allclose(abs(paired)**2,squared,rtol=5e-16,atol=2e-12)
        joint_norm=(w@(abs(paired)**q)@w)**(1/q)
        marginal_norm=np.dot(w,abs(amplitude)**q)**(1/q)
        assert joint_norm<=marginal_norm*(1+2e-14)
        if q==4:
            second=np.dot(w,amplitude**2);fourth=np.dot(w,amplitude**4)
            exact=(np.cos(phase)**4+np.sin(phase)**4)*fourth+2*np.cos(phase)**2*np.sin(phase)**2*second**2
            assert joint_norm**4==pytest.approx(exact,rel=3e-14)
