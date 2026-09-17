"""Independent tests of free-field construction, response and probability laws.

This module is intentionally named validate_... so the repository's historical
test*.py ignore pattern cannot silently omit it from a commit. Run with pytest.
"""
from pathlib import Path
from itertools import product
import numpy as np
import pytest
from scipy.integrate import quad
from scipy.special import jv
from freefields import *
from diagrams import compile_diagrams,Program,abel_factor
from build_probes import models_with_stress,PATTERNS,POSITIONS
from check_distance import changed
from descendants import DerivedModes,words_at_grade,null_checks
from physical import PhysicalModel,geometry

@pytest.fixture(scope='module')
def models():return models_with_stress()

def pnorm(p):return max((abs(c) for c in p.values()),default=0.)

def test_direct_original_formula(models):
    p=field('p','g0_1');q=field('q','g0_1');s=field('s','b0')
    x,y,z=models['A']['currents'];e=add(x,scale(y,1j));f=add(x,scale(y,-1j))
    assert pnorm(add(e,p))<1e-12
    assert pnorm(add(scale(z,2),scale(s,np.sqrt(10)),scale(mul(p,q),-2)))<1e-12
    assert pnorm(add(f,scale(mul(p,q,q),-1),scale(mul(s,q),np.sqrt(10)),scale(derivative(q),-3)))<1e-12

def test_full_parent_chevalley_ope(models):
    matrix=models['B']['matrix'];w=Wick();xs=[]
    for i in range(5):
        x=np.zeros((6,6));x[i,i+1]=1;xs.extend([x,x.T])
    for a in range(10):
        for b in range(10):
            x,y=xs[a],xs[b];op=w.ope(matrix_current(matrix,x),matrix_current(matrix,y))
            assert pnorm(add(op.get(2,{}),{():-np.trace(x@y)}))<1e-9
            assert pnorm(add(op.get(1,{}),scale(matrix_current(matrix,x@y-y@x),-1)))<1e-9

def test_stress_and_same_parent_denominator(models):
    b=models['B'];w=Wick();td=scale(add(*(w.normal(j,j) for j in b['denominator'])),.2)
    ts=scale(add(*(w.normal(j,j) for j in b['currents'])),.2)
    difference=add(b['stress'],scale(ts,-1))
    assert len(difference)>0 # auxiliary Fock equality is NOT asserted
    assert abs(w.moment([difference,difference],[1.2,0.]))<1e-10
    assert abs(2*w.ope(td,td)[4][()]-3.2)<1e-9
    for j in b['currents']:
        for k in b['denominator']:assert not w.ope(j,k)
        assert not w.ope(difference,j)

def test_wrong_currents_change_actual_cross_wick(models):
    z=POSITIONS[0];wrong=changed(models['A'],'wrong_composite',.013);w=Wick()
    for pattern in [(0,0),(0,1,2),(0,0,2,2)]:
        ops=[wrong['currents'][a] for a in pattern];diagrams,_=compile_diagrams(ops)
        measured=Program(diagrams,z[:len(pattern)],wrong['fields']).evaluate()
        assert abs(measured-w.moment(ops,z[:len(pattern)]))<1e-10

def test_abel_formula_by_independent_quadrature():
    for n in range(1,5):
        r=.7;epsilon=.3
        integral,error=quad(lambda x:x**(n-1)*jv(n,x)*np.exp(-epsilon*x/(2*r)),0,300,epsabs=1e-9,limit=1000)
        expected=integral/(2**(n-1)*__import__('math').factorial(n-1))
        assert abs(abel_factor(n,r,epsilon)-expected)<1e-9

def test_grade_four_null_is_quotient_not_fock_zero(models):
    for model in models.values():
        modes=DerivedModes(model['currents']);words=words_at_grade(4);gram=modes.gram(words)
        assert len(words)==51
        assert np.sum(np.linalg.eigvalsh(gram)>1e-8)==42
        assert null_checks(modes,words)['max_overlap']<1e-9

def test_nonclosing_readout_cannot_get_affine_gram(models):
    with pytest.raises(ValueError):DerivedModes(changed(models['A'],'wrong_composite',.1)['currents'])

def test_ensemble_jacobian_includes_covariance_law():
    fields=[('s','b0'),('g','g0_1')];model=physical_models()['A'];ops=model['currents']
    diagrams,_=compile_diagrams(ops);p=Program(diagrams,POSITIONS[0][:3],fields)
    eta=np.asarray([.017,-.024]);value,d=p.evaluate(eta,jacobian=True);h=1e-6
    fd=np.asarray([(p.evaluate(eta+np.eye(2)[j]*h)-p.evaluate(eta-np.eye(2)[j]*h))/(2*h) for j in range(2)])
    assert np.linalg.norm(fd-d)/np.linalg.norm(d)<1e-8

def test_nonorthogonal_metric_transport():
    rng=np.random.default_rng(931);d=rng.normal(size=(9,3));c=np.array([[2.,.2,0],[0,.5,.1],[0,0,3.]])
    transformed=d@c;metric=c.T@c
    assert np.allclose(d@d.T,transformed@np.linalg.solve(metric,transformed.T))
    # Check the geometry routine with a genuinely non-diagonal metric.
    residual=rng.normal(size=9);g,u,s,v=geometry(transformed,residual,metric)
    assert np.allclose(s,np.linalg.svd(d,compute_uv=False))

def test_feature_splitting_preserves_gaussian_law():
    rng=np.random.default_rng(123);feature=rng.normal(size=(5,7))+1j*rng.normal(size=(5,7))
    split=np.concatenate([feature/np.sqrt(2),feature/np.sqrt(2)],axis=1)
    assert np.allclose(feature@feature.T,split@split.T)
    assert np.allclose(feature@feature.conj().T,split@split.conj().T)

def test_physical_basis_map(models):
    c=np.array([[2.,.2,0],[0,.5,.1],[0,0,3.]]);inverse=np.linalg.inv(c);currents=models['A']['currents']
    new=[add(*(scale(p,c[i,j]) for j,p in enumerate(currents))) for i in range(3)]
    restored=[add(*(scale(p,inverse[i,j]) for j,p in enumerate(new))) for i in range(3)]
    for a,b in zip(currents,restored):assert pnorm(add(a,scale(b,-1)))<1e-12


def test_covariance_matched_wrong_is_not_a_basis_change(models):
    from covariance_matched_control import make_wrong
    wrong=make_wrong(models['B'],.1);w=Wick()
    for a in range(3):
        for b in range(3):
            assert abs(w.moment([wrong['currents'][a],wrong['currents'][b]],[1.,0.])-(1.5 if a==b else 0))<1e-10
    with pytest.raises(ValueError):DerivedModes(wrong['currents'])


def test_source_boson_sign_and_legacy_stress(models):
    # s=-i*dphi, p=-beta, q=-gamma. This fixes both h and the
    # background-charge sign, rather than just their two-point norms.
    beta=field('p','original');gamma=field('q','original');phi=field('s','original_phi')
    def substitute(poly):
        out={}
        for mon,c in poly.items():
            terms=[]
            for kind,sid,d in mon:
                base={'p':beta,'q':gamma,'s':phi}[kind]
                terms.append(scale(derivative(base,d),-1j if kind=='s' else -1))
            out=add(out,scale(mul(*terms),c))
        return out
    x,y,z=models['A']['currents']
    original_h=add(scale(phi,1j*np.sqrt(10)),scale(mul(beta,gamma),2))
    assert pnorm(add(substitute(scale(z,2)),scale(original_h,-1)))<1e-12
    original_t=add(scale(mul(phi,phi),-.5),scale(derivative(phi),-1j/np.sqrt(10)),scale(mul(beta,derivative(gamma)),-1))
    assert pnorm(add(substitute(models['A']['stress']),scale(original_t,-1)))<1e-12
    e=add(x,scale(y,1j));f=add(x,scale(y,-1j));h=scale(z,2)
    legacy=scale(add(scale(mul(h,h),.5),scale(mul(e,f),2)),1/8)
    assert abs(2*Wick().ope(legacy,legacy)[4][()]-2.6875)<1e-12


def test_new_position_interface_and_extrapolated_derivatives():
    from extrapolate_regulator import Extrapolated
    root=Path(__file__).parent/'results/probes_main'
    base=PhysicalModel.load(root,'A');model=Extrapolated(base)
    eta=np.array([.01,-.02]);epsilon=.002;z=[1.11+.13j,.35-.09j,-.07+.03j]
    p=(0,1,2);value,d=model.correlator(p,z,eta,epsilon,True);h=1e-6
    fd=np.array([(model.correlator(p,z,eta+np.eye(2)[j]*h,epsilon)-model.correlator(p,z,eta-np.eye(2)[j]*h,epsilon))/(2*h) for j in range(2)])
    assert np.linalg.norm(d-fd)/np.linalg.norm(d)<1e-8
    assert abs(value-(2*base.correlator(p,z,eta,epsilon/2)-base.correlator(p,z,eta,epsilon)))<1e-12
    with pytest.raises(ValueError):base.correlator((0,0),[1.,1.])
    assert len(np.intersect1d(base.heldout_after_calibration,np.union1d(base.train,base.cal)))==0


def test_extrapolation_cancels_leading_cutoff_bias():
    from extrapolate_regulator import Extrapolated
    root=Path(__file__).parent/'results/probes_main'
    base=PhysicalModel.load(root,'A');model=Extrapolated(base);target=base.evaluate()
    e1=np.linalg.norm(model.evaluate(epsilon=.001)-target)
    e2=np.linalg.norm(model.evaluate(epsilon=.0005)-target)
    assert 3.8<e1/e2<4.2
