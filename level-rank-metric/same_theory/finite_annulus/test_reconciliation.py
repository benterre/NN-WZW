"""Independent checks of the new law and unchanged finite observable."""
from math import factorial
import numpy as np
import pytest
from scipy.integrate import quad
from scipy.special import exp1,jv
from kernels import Law,kernel,direct_kernel,cartan_reference
from ensembles import radial_values,literal_values


def test_exact_normalizer_and_density():
    law=Law(.001,80,.1)
    val=quad(lambda t:np.exp(-law.epsilon*np.exp(t))/law.L,np.log(law.ir),np.log(law.uv))[0]
    assert abs(val-1)<2e-13
    assert abs(law.Z-2*np.pi*(exp1(.0001)-exp1(8)))<1e-13


@pytest.mark.parametrize('n',range(1,7))
@pytest.mark.parametrize('harmonic',[1,2])
def test_momentum_bessel_conversion(n,harmonic):
    a=direct_kernel(n,.37,.003,25,.19,'p',harmonic)[0]
    b=direct_kernel(n,.37,.003,25,.19,'x',harmonic)[0]
    assert abs(a-b)<1e-8*max(1,abs(a))


@pytest.mark.parametrize('n',range(1,6))
def test_all_derivative_orders(n):
    d=.47+.19j;h=2e-6
    def f(z):return kernel(n,abs(z),.003,25,.19)[0]/z**n
    derivative=((f(d+h)-f(d-h))-1j*(f(d+1j*h)-f(d-1j*h)))/(4*h)
    exact=-n*kernel(n+1,abs(d),.003,25,.19)[0]/d**(n+1)
    assert abs(derivative-exact)<3e-6*max(1,abs(exact))


def test_angular_rb_retains_literal_ghost_diagonal():
    law=Law(.01,20,.3);z,w=.43+.12j,.1-.07j
    # Independent tensor-product integration of BOTH angles at width two.
    theta=np.arange(512)*2*np.pi/512
    t=np.stack(np.meshgrid(theta,theta,indexing='ij'),axis=-1).reshape(-1,2)
    p=np.broadcast_to([1.3,2.7],t.shape)
    actual=np.asarray(literal_values(p,t,law,z,w)).mean(axis=1)
    expected=np.asarray(radial_values(np.array([[1.3,2.7]]),law,z,w))[:,0]
    assert np.max(abs(actual-expected))<3e-12
    f=2*law.L*np.array([1.3,2.7])*jv(1,2*abs(z-w)*np.array([1.3,2.7]))*np.exp(-1j*np.angle(z-w))
    u=-f[0]*f[1]
    assert abs(expected[1]-u)>.1


def test_cartan_coefficients_from_actual_implementation():
    from freefields import physical_models
    from fourier_cost import cartan_terms
    for name,wanted in [('A',(2.5,1)),('B',(10.5,9))]:
        b,g=cartan_terms(physical_models()[name])
        assert np.allclose([sum(c*c for _,c in b),sum(c*c for _,c in g)],wanted)
    law=Law(.001,80,.1);z,w=1.3+.1j,.3+.05j
    a=cartan_reference('A',law,512,z,w);b=cartan_reference('B',law,512,z,w)
    assert abs(a['gaussian']-1.407205614431)<2e-10
    assert abs(b['gaussian']-1.577010858153)<2e-10
    assert abs(b['gaussian']-a['gaussian']-8*(a['K2']-a['K1']**2))<1e-13


def test_source_stress_and_literal_product_are_different():
    from freefields import physical_models,Wick,add,scale,mul,field,derivative
    m=physical_models()['A'];wick=Wick()
    full=scale(add(*(wick.normal(j,j) for j in m['currents'])),1/5)
    assert not add(full,scale(m['stress'],-1))
    literal=scale(add(*(mul(j,j) for j in m['currents'])),1/5)
    expected=add(scale(mul(field('s','b0'),field('s','b0')),.5),
                 scale(mul(field('p','g0_1'),derivative(field('q','g0_1'))),-.6))
    assert not add(literal,scale(expected,-1))
    assert abs(2*wick.ope(literal,literal)[4][()]-1.72)<1e-12
    assert abs(2*wick.ope(full,full)[4][()]-1.8)<1e-12


def test_exact_sampler_empirical_cdf():
    law=Law(.001,80,.1);p=law.sample(np.random.default_rng(79331),(100000,))
    for x in [.003,.03,.3,3,30]:
        expected=(exp1(law.epsilon*law.ir)-exp1(law.epsilon*x))/law.L
        assert abs(np.mean(p<=x)-expected)<.008
