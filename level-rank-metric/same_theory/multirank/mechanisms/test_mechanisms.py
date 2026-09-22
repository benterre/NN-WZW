"""Offline independent checks; no production relay connection is required."""
import json,math,pickle,sys
from pathlib import Path
from contextlib import contextmanager
from types import SimpleNamespace
import mpmath as mp
import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parent))
from run_mechanisms import Law,scalar_moment,cumulants,iid_sum_moments,BASE,POSITIONS,Engine,PATTERNS,probe_scale
from check_obstructions import endpoint,F
from allocate_species import Bank


class OfflineProgress:
    @contextmanager
    def task(self,*args,**kwargs):yield SimpleNamespace(advance=lambda *args:None)


@pytest.mark.parametrize('d',[0,1,2,3])
@pytest.mark.parametrize('q',[2,3,4])
def test_higher_positive_minimum(d,q):
    law=Law()
    minimum=scalar_moment(law,d,q,d)
    for shift in [-3,-.2,.2,3]:assert scalar_moment(law,d+shift,q,d)>minimum


def test_absolute_cumulant_counterexample():
    law=Law()
    def eighth(a):
        raw=[1]+[0 if n%2 else scalar_moment(law,a,n//2) for n in range(1,9)]
        return cumulants(raw)[8]/law.L()**4
    assert eighth(0)==pytest.approx(-630,abs=1e-10)
    assert abs(eighth(.12457369841635287))<1e-7


@pytest.mark.parametrize('m',[1,2,5])
def test_explicit_feature_assignments_fourth(m):
    law=Law();a=.71;v=scalar_moment(law,a,1);fourth=scalar_moment(law,a,2)
    total=0
    import itertools
    for indices in itertools.product(range(m),repeat=4):
        counts=[indices.count(i) for i in set(indices)]
        if any(n%2 for n in counts):continue
        total+=fourth if counts==[4] else v*v
    assert iid_sum_moments(law,a,m)[4]==pytest.approx(total/m**2,rel=5e-14)


@pytest.mark.parametrize('p',[F(3,100),F(24)])
def test_rational_endpoint_independent_bessel(p):
    z,w=POSITIONS[0][:2];bound=endpoint(z,w,p)
    mp.mp.dps=100
    zz=mp.mpc(str(z.real),str(z.imag));ww=mp.mpc(str(w.real),str(w.imag));pp=mp.mpf(p.numerator)/p.denominator
    d=zz-ww;s=zz+ww
    value=2*d*d*pp*pp*(mp.besselj(2,4*abs(s)*pp)*mp.exp(-2j*mp.arg(s))-mp.besselj(2,4*abs(d)*pp)*mp.exp(-2j*mp.arg(d)))
    assert bound['real_interval'][0]<=float(mp.re(value))<=bound['real_interval'][1]
    assert bound['imag_interval'][0]<=float(mp.im(value))<=bound['imag_interval'][1]
    assert bound['nonzero_certified']


def test_positive_amplitude_minimax_exact():
    tau=F(8,5);v=F(12,5)
    assert abs(6*tau-12)==v and abs(4*tau-4)==v
    # The two relevant affine functions have opposite monotonicity until they
    # meet. Their common crossing proves the minimax, not a sampled search.
    assert (F(12)+4)/(6+4)==tau
    prob0=1-F(1)/tau;probpm=F(1)/(2*tau)
    assert prob0+2*probpm==1
    assert 2*probpm*tau==1
    assert 2*probpm*tau*tau==tau


@pytest.mark.parametrize('model',['A','B'])
def test_multispecies_equal_setting_matches_exact_recipe(model):
    with (BASE/'results/maps_v1/expressions.pkl').open('rb') as f:expressions=pickle.load(f)
    with (BASE/'results/exact_readout/radial_recipes.pkl').open('rb') as f:recipes=pickle.load(f)
    bank=Bank(expressions[model],Law(),POSITIONS[:1],[-.5,1.3],OfflineProgress())
    alpha=.71;m=37;observed=bank.evaluate(alpha,alpha,m,m,True)
    e=Engine(Law(),[alpha],POSITIONS[0],28);expected=[]
    for pat in PATTERNS:
        poly,_=e.expression({'__radial__':recipes[model][pat]})
        powers=float(m)**(-np.arange(1,poly.shape[1]))
        expected.append(np.dot(poly[0,1:],powers)*probe_scale(pat,POSITIONS[0][:len(pat)]))
    np.testing.assert_allclose(observed,expected,rtol=2e-10,atol=2e-11)


def test_recorded_interval_certificate_and_depth_controls():
    p=Path(__file__).parent/'results/production/results.json'
    result=json.loads(p.read_text(encoding='utf-8'))
    c=result['designs']['global_minimizer_interval_certificate']
    assert c['certified']
    assert c['endpoint_bounds'][0]['derivative_interval'][1]<0
    assert c['endpoint_bounds'][1]['derivative_interval'][0]>0
    for row in result['depth']['cells']:
        assert row['function_refactorization_max_error']==0
        assert row['added_scale_fourth']==(1+2/row['m'])**row['D']


def test_nonlinear_parameter_map_density_and_jacobian():
    from nonlinear_controls import rotate
    for x in [np.array([.3,-.7]),np.array([-1.2,.1]),np.array([2.,3.])]:
        y=rotate(x,.2)
        assert np.dot(x,x)==pytest.approx(np.dot(y,y),rel=2e-15)
        columns=[]
        for k in range(2):
            e=np.eye(2)[k]*1e-6
            columns.append((rotate(x+e,.2)-rotate(x-e,.2))/2e-6)
        assert np.linalg.det(np.stack(columns,axis=1))==pytest.approx(1.,abs=1e-8)


def test_spatial_kernel_gaussian_quadratic_integral():
    # Independently use the matrix Gaussian integral, rather than the closed
    # scalar expression implemented in the sampling comparison.
    for rho in [.2,.5,.8,1.]:
        lam=.2;sigma=2*np.array([[1.,rho],[rho,1.]])
        matrix=np.eye(2)-sigma@np.diag([1j*lam,-1j*lam])
        transformed=np.linalg.solve(matrix,sigma)[0,1]/np.linalg.det(matrix)/2
        expected=rho/(1+4*lam*lam*(1-rho*rho))**2
        assert transformed==pytest.approx(expected,abs=4e-15)
