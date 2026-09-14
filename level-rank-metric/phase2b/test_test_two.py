"""Independent algebra and numerical checks; no production relay connection."""
import json
from pathlib import Path
import numpy as np
import pytest
from numpy.polynomial.legendre import legval
from run_test_two import (HERE, reduced_fit, feature_metrics, folds, m6_bound,
                          inverse_bound, make_orbits, transport, design)
from followup import differential_design, constrained_fit, jacobian


@pytest.mark.parametrize('outputs',[1,2,4,7])
def test_rank_ceiling_for_arbitrary_nonphysical_targets(outputs):
    rng=np.random.default_rng(220+outputs)
    f=rng.normal(size=(37,12));y=rng.normal(size=(37,outputs))
    pred,_,_,_=reduced_fit(f,y,f,outputs)
    least=f@np.linalg.lstsq(f,y,rcond=None)[0]
    assert np.linalg.norm(pred-least)<2e-13


@pytest.mark.parametrize('alpha',[1e-2,1e-5])
def test_spectral_ridge_against_independent_primal_solve(alpha):
    rng=np.random.default_rng(455);f=rng.normal(size=(31,7));g=rng.normal(size=(11,7))
    y=rng.normal(size=(31,3));yt=rng.normal(size=(11,3))
    result,pred=feature_metrics(f,y,g,yt,[alpha],1e-12)
    centered=f-f.mean(0);scale=np.linalg.norm(centered)/np.sqrt(len(f))
    z=centered/scale
    w=np.linalg.solve(z.T@z+len(f)*alpha*np.eye(7),z.T@(y-y.mean(0)))
    assert np.allclose(pred[0],y.mean(0)+(g-f.mean(0))/scale@w,atol=1e-12)
    bias=np.linalg.norm(y-y.mean(0)-z@w)**2/np.linalg.norm(y-y.mean(0))**2
    assert abs(result['ridges'][0]['bias_squared_centered']-bias)<1e-12


def test_nearly_accessible_target_not_lost_by_subtraction():
    rng=np.random.default_rng(31);f=rng.normal(size=(30,3));q,_=np.linalg.qr(np.column_stack([np.ones(30),f,rng.normal(size=30)]))
    y=f[:,:1]+1e-8*q[:,-1:]
    met,_=feature_metrics(f,y,f,y,[1e-8],1e-12)
    assert 0<met['r_perp']<1e-14


def test_fold_partition():
    h=json.loads((HERE/'source/campaigns/phase2_test1_common_observable_v1/TEST2_HANDOFF.json').read_text())
    x=np.array(h['cross_ratio_grid']);parts=list(folds(x,h['contiguous_blocks']))
    assert [len(test) for _,test in parts]==[32,32,32,32,33]
    assert np.array_equal(np.sort(np.concatenate([v for _,v in parts])),np.arange(161))
    assert all(not set(t)&set(v) for t,v in parts)


@pytest.mark.parametrize('seed',range(4))
def test_m6_predictor_bound_with_matched_cross_kernels(seed):
    rng=np.random.default_rng(seed)
    f=rng.normal(size=(18,8));g=f+.002*rng.normal(size=f.shape)
    ft=rng.normal(size=(7,8));gt=ft+.002*rng.normal(size=ft.shape)
    y=rng.normal(size=(18,4))
    r=m6_bound(f@f.T,g@g.T,ft@f.T,gt@g.T,y,.4)
    assert r['absolute_bound'] is not None
    assert r['actual_frobenius']<=r['absolute_bound']+1e-11
    assert r['actual_frobenius']<=r['resolvent_bound']+1e-11


def test_training_gram_agreement_does_not_imply_test_agreement():
    k=np.eye(3);a=np.zeros((2,3));b=np.ones((2,3));y=np.ones((3,1))
    r=m6_bound(k,k,a,b,y,.1)
    assert r['e_alpha']==0 and r['actual_frobenius']>1
    assert r['actual_frobenius']<=r['absolute_bound']+1e-12


def test_two_orbit_normalization_theorem():
    mats=make_orbits()
    for side in mats.values():
        assert np.allclose(side['linear']['balanced'],np.ones((2,2)))
        for kind in ['quadratic','gaussian']:
            assert np.allclose(side[kind]['balanced'],2*np.eye(2),atol=1e-12)


def test_coefficient_projector_differs_from_sample_whitening():
    f=np.diag([1.,.01,.0001]);v=np.eye(3)[:,:2];car=f@v@v.T@f.T
    q,_=np.linalg.qr(f@v);white=q@q.T
    assert np.linalg.norm(car-white)>.9
    assert np.linalg.norm(q@q.T@car-car)<1e-12


@pytest.mark.parametrize('seed',range(3))
def test_inverse_bound_and_jacobian(seed):
    rng=np.random.default_rng(seed+600)
    p=np.array([[.7,.2],[-.2,.7]])
    b=np.eye(2)+.1*rng.normal(size=(2,2));h=.01*rng.normal(size=(2,2));x=.42
    r=inverse_bound(p,b[None],(b+h)[None],np.array([x]))[0]
    assert r['actual']<=r['bound']+1e-12
    j=jacobian(p,b,x);eps=1e-5
    fd=(transport(p,(b+eps*h)[None],np.array([x]))-
        transport(p,(b-eps*h)[None],np.array([x])))/(2*eps)
    assert np.linalg.norm(fd.ravel()-j@h.ravel())<1e-9


def test_differential_design_against_complex_step_matrix_equation():
    rng=np.random.default_rng(571);x=np.array([.13,.47,.86]);coef=rng.normal(size=(24,2,2))
    r0=rng.normal(size=(2,2));r1=rng.normal(size=(2,2))
    _,d=differential_design(x,r0,r1)
    actual=(d@coef.reshape(48,2)).reshape(-1,2,2)
    expected=[]
    for t in x:
        val=np.einsum('j,jab->ab',design(np.array([t]),24,'legendre')[0],coef)
        deriv=np.einsum('j,jab->ab',design(np.array([t+1e-25j]),24,'legendre')[0].imag/1e-25,coef)
        expected.append(t*(1-t)*deriv-((1-t)*r0-t*r1)@val)
    assert np.allclose(actual,expected,rtol=1e-12,atol=1e-10)


def test_constraint_fit_uses_no_holdout_labels():
    x=np.linspace(.2,.8,25);y=np.tile(np.eye(2),(25,1,1));grid=np.linspace(.1,.9,35)
    pred,_,_=constrained_fit(x,y,grid,np.zeros((2,2)),np.zeros((2,2)),
                             'global_KZ',collocation=grid)
    assert np.max(np.abs(pred-np.eye(2)))<1e-12


def test_saved_results_bounds_and_noise_controls():
    result=json.loads((HERE/'results/main_v2/results.json').read_text())
    assert all(v['actual_frobenius']<=v['absolute_bound']+1e-10 for v in result['M6_bounds'])
    assert max(v['max_bound_violation'] for v in result['nonlinear_transport'])<=1e-10
    assert result['checks']['transport_error']<1e-11
    assert result['checks']['wrong_bridge_error']>.1
    repaired=json.loads((HERE/'results/followup_final/results.json').read_text())
    good=[v for v in repaired['constrained_fits'] if v['model']=='global_KZ']
    wrong=[v for v in repaired['constrained_fits'] if v['model']=='global_wrong_KZ']
    assert len(good)==10 and max(v['midpoint_test_error'] for v in good)<1e-6
    assert min(v['midpoint_test_error'] for v in wrong)>1e-3


@pytest.mark.parametrize('side',['A','B'])
def test_car_spectrum_independent_exact_polynomials_and_cholesky(side):
    from fractions import Fraction
    from math import comb
    import mpmath as mp
    mp.mp.dps=110
    data=np.load(HERE/'results/main_v1/arrays.npz')
    coeff=data[f'{side}_legendre_coefficients']
    change=[[Fraction(0) for _ in range(24)] for _ in range(24)]
    for n in range(24):
        for j in range(n//2+1):
            power=n-2*j
            factor=Fraction((-1)**j*comb(n,j)*comb(2*n-2*j,n),2**n)
            for k in range(power+1):
                change[k][n]+=factor*comb(power,k)*Fraction(5,2)**k*Fraction(-5,4)**(power-k)
    transform=mp.matrix([[mp.mpf(v.numerator)/v.denominator for v in row] for row in change])
    c=transform*mp.matrix(coeff.tolist())
    chol=mp.cholesky(c.T*c);basis=c*(chol.T**-1)
    assert mp.norm(basis.T*basis-mp.eye(4))<mp.mpf('1e-80')
    values=np.array([[float(sum(mp.mpf(float(x))**k*basis[k,j] for k in range(24)))
                      for j in range(4)] for x in data['x']])
    s=np.linalg.svd(values,compute_uv=False);e=s*s/np.sum(s*s)
    result=json.loads((HERE/'results/followup_final/results.json').read_text())
    expected=result['high_precision'][side]['CAR_kernel']['kernel_eigenvalues_trace_one']
    assert np.allclose(e,expected,atol=0,rtol=1e-9)
