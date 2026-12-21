"""Offline scientific checks of the gain adapter against CURRENT evaluators."""
from fractions import Fraction as F
import numpy as np
import pytest
from ensemble_adapter import models, operator, compile_gains, value_jacobian, CachedRadialEvaluator
from shared_coefficients import compile_observable, RadialEvaluator


@pytest.mark.parametrize("name,pattern",[("W",("J1","J2","J3")),("W",("T","T")),
    ("C",("J3","J3")),("C",("T","T"))])
def test_unchanged_current_finite_law_and_gained_polynomials(name,pattern):
    model=models()[name];program=compile_gains(model,pattern)
    z=(.81+.17j,-.19+.23j,.13-.41j)[:len(pattern)]
    theta=np.linspace(-.013,.017,len(model["fields"]))
    index={field:i for i,field in enumerate(model["fields"])}
    # Independently change elementary amplitudes in the actual polynomials,
    # then run the unmodified canonical compiler and radial evaluator.
    polys=[]
    for label in pattern:
        poly={}
        for mon,c in operator(model,label).items():
            exponent=sum(theta[index[("s" if k=="s" else "g",sid)]]/2 for k,sid,d in mon)
            gain=F(float(np.exp(exponent)))
            poly[mon]=(c[0]*gain,c[1]*gain)
        polys.append(poly)
    expected=compile_observable(polys,model["lambdas"],sharing="shared",ghost_convention="draft",scalar_phases="shared")
    kw=dict(ir=.05,uv=7.,epsilon=.2,regulator="symmetric",order=32)
    coeff,_=RadialEvaluator([0.,.5],z,**kw).coefficients(expected)
    components,_,_=program.integrate(CachedRadialEvaluator([0.,.5],z,max_cache_bytes=0,**kw))
    value,jac=value_jacobian(program,components,theta,256)
    target=np.polynomial.polynomial.polyval(1/256,np.asarray(coeff,complex))
    np.testing.assert_allclose(value,target,rtol=1e-10,atol=2e-10)
    for j in (0,len(theta)-1):
        h=1e-5;direction=np.eye(len(theta))[j]*h
        fd=(value_jacobian(program,components,theta+direction,256)[0]-
            value_jacobian(program,components,theta-direction,256)[0])/(2*h)
        np.testing.assert_allclose(jac[...,j],fd,rtol=5e-7,atol=2e-8)


def test_continuum_components_and_fixed_normalization():
    from continuum_checks import continuum_moment
    for name,model in models().items():
        for pattern in [("J3","J3"),("J1","J2","J3"),("T","T")]:
            p=compile_gains(model,pattern);z=(1.3+.1j,.3+.05j,-.2-.1j)[:len(pattern)]
            np.testing.assert_allclose(p.holomorphic_components(z).sum(),
                continuum_moment(model,pattern,z),rtol=2e-11,atol=2e-11)


@pytest.mark.parametrize("name,pattern",[("W",("J1","J1","J1","J1")),
                                       ("C",("J3","J3","J3","J3"))])
def test_species_elimination_preserves_gain_response(name,pattern):
    from conditional_gain_adapter import compile_conditional_gains
    model=models()[name]
    p=compile_gains(model,pattern);q=compile_conditional_gains(model,pattern)
    z=(.8+.1j,.3-.2j,-.1+.4j,-.4-.2j)
    kw=dict(ir=.05,uv=4.,epsilon=.3,regulator="symmetric",order=24,max_cache_bytes=0)
    pc,_,_=p.integrate(CachedRadialEvaluator([0.,.5],z,**kw))
    qc,_,_=q.integrate(CachedRadialEvaluator([0.,.5],z,**kw))
    theta=np.linspace(-.01,.01,len(model["fields"]))
    pv,pd=value_jacobian(p,pc,theta,256)
    qv,qd=value_jacobian(q,qc,theta,256)
    np.testing.assert_allclose(pv,qv,rtol=2e-10,atol=2e-10)
    np.testing.assert_allclose(pd,qd,rtol=2e-9,atol=2e-10)


@pytest.mark.parametrize("name,pattern",[("W",("T","T")),("C",("T","T")),
    ("C",("J1","J1","J3","J3"))])
def test_conditional_pair_collection_keeps_gain_mean_and_jacobian(name,pattern):
    from pair_gain_adapter import pair_program
    p=compile_gains(models()[name],pattern);q=pair_program(p)
    z=(.8+.1j,.3-.2j,-.1+.4j,-.4-.2j)[:len(pattern)]
    kw=dict(ir=.05,uv=4.,epsilon=.3,regulator="symmetric",order=24,max_cache_bytes=0)
    pc,_,_=p.integrate(CachedRadialEvaluator([0.,.5],z,**kw))
    qc,_,_=q.integrate(CachedRadialEvaluator([0.,.5],z,**kw))
    theta=np.linspace(-.01,.01,len(p.fields))
    pv,pd=value_jacobian(p,pc,theta,256);qv,qd=value_jacobian(q,qc,theta,256)
    np.testing.assert_allclose(pv,qv,rtol=2e-10,atol=2e-9)
    np.testing.assert_allclose(pd,qd,rtol=2e-9,atol=2e-9)
