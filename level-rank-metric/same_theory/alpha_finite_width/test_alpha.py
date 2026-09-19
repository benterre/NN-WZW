"""Independent normalization, feature, polynomial and Gaussian-limit checks."""
import sys
from pathlib import Path
from itertools import product
import numpy as np
import pytest
from scipy.integrate import quad
from scipy.special import jv
from alpha_law import Law
from coefficients import *


@pytest.mark.parametrize('eps',[0.,.3])
@pytest.mark.parametrize('alpha',[-2.,-1e-10,0.,1e-10,2.])
def test_normalization_and_reference_scale(alpha,eps):
    law=Law(eps=eps);a=law.L(alpha)
    b=quad(lambda p:(p/law.p0)**(2*alpha)*np.exp(-eps*p)/p,law.ir,law.uv,epsabs=1e-9,epsrel=1e-12)[0]
    assert np.isclose(a,b,rtol=3e-12)
    changed=Law(eps=eps,p0=3.7)
    assert np.isclose(changed.L(alpha)*3.7**(2*alpha),a,rtol=3e-13)
    e=Engine(law,[alpha],POSITIONS[0]);f=Engine(changed,[alpha],POSITIONS[0])
    block=(('p',0,0),('p',0,1),('q',0,0),('q',0,1))
    assert np.allclose(e.block(block),f.block(block),rtol=1e-11)


@pytest.mark.parametrize('alpha',[-2.,0.,2.])
def test_exact_sampler(alpha):
    law=Law();p=law.sample(np.random.default_rng(43210),alpha,(100000,))
    for x in [.08,.3,1.,4.,12.]:
        expected=quad(lambda t:np.exp(2*alpha*(t-np.log(law.p0))-law.eps*np.exp(t)-law.logL(alpha)),np.log(law.ir),np.log(x))[0]
        assert abs(np.mean(p<=x)-expected)<.007


def test_scalar_benchmark():
    law=Law();a=np.linspace(-2,2,33)
    c=np.array([18*law.L(t)*law.L(-t)-12*law.L(0)**2 for t in a])
    assert np.argmin(c)==16
    assert np.isclose(c[16],6*law.L(0)**2)


def direct_ghost_block(block,p,z,theta):
    """Separate conditional covariance Wick recursion, evaluated before angle integration."""
    W=p*np.exp(1j*theta);values=[]
    for kind,d,i in block:
        u=2*np.real(W*z[i]);cos=np.cos(u+d*np.pi/2);sin=np.sin(u+d*np.pi/2)
        factor=-np.sqrt(-2j*W)*W**d
        values.append((factor*(-1j*sin),factor*cos) if kind=='p' else (factor*cos,factor*(1j*sin)))
    def wick(ids):
        if not ids:return np.ones_like(W)
        i=ids[0]
        return sum((values[i][0]*values[j][0]+values[i][1]*values[j][1])*wick(tuple(k for k in ids[1:] if k!=j)) for j in ids[1:])
    return wick(tuple(range(len(block))))


@pytest.mark.parametrize('block',[
    (('p',0,0),('q',1,1)),
    (('p',0,0),('p',0,1),('q',0,0),('q',0,1)),
    (('p',1,0),('p',0,1),('p',0,2),('p',1,3)),
    (('p',0,0),('q',0,1),('q',0,1),('q',0,2)),
    (('p',0,0),('p',0,1),('p',0,2),('q',0,1),('q',0,2),('q',0,3))])
def test_angular_fourier_against_independent_conditional_wick(block):
    p=1.37;z=POSITIONS[0];theta=np.arange(4096)*2*np.pi/4096
    actual=direct_ghost_block(block,p,z,theta).mean()
    expected=0j
    for n,wave,c in feature_fourier(block):
        x=sum(v*s for v,s in zip(wave,z));expected+=c*p**n*jv(n,2*p*abs(x))*np.exp(-1j*n*np.angle(x))
    assert abs(actual-expected)<2e-10*max(1,abs(actual))


def test_falling_partitions_direct_assignment_width_two():
    # Independent explicit feature index assignments, with all odd blocks zero.
    block=(('p',0,0),('p',0,1),('q',0,0),('q',0,1),('p',0,2),('q',0,3))
    e=Engine(Law(),[-.37,.0,.64],POSITIONS[0]);p=e.moment(block)
    for m in [1,2,3]:
        direct=np.zeros(3,complex)
        for assignment in product(range(m),repeat=len(block)):
            groups=[[block[i] for i,j in enumerate(assignment) if j==k] for k in range(m)]
            if any(len(g)%2 for g in groups):continue
            value=np.ones(3,complex)
            for g in groups:
                if g:value*=e.block(tuple(g))
            direct+=value/m**(len(block)//2)
        assert np.allclose(direct,p@((1/m)**np.arange(p.shape[1])),rtol=2e-11,atol=1e-8)


def test_cartan_and_ef_formula():
    law=Law();alphas=[-.4,0,.6];z,w=POSITIONS[0][:2];d=z-w;s=z+w
    models=models_with_stress();outputs={}
    def kernel(n,x):return 2*abs(x)**n/factorial(n-1)*quad(lambda p:p**(n-1)*np.exp(-law.eps*p)*jv(n,2*abs(x)*p),law.ir,law.uv,epsabs=1e-10)[0]
    def H(a,x):return law.L(a)*np.exp(-2j*np.angle(x))*quad(lambda p:p*(p/law.p0)**(-2*a)*np.exp(-law.eps*p)*jv(2,2*abs(x)*p),law.ir,law.uv,epsabs=1e-9)[0]
    for name,model in models.items():
        expr,_=compile_expression([model['currents'][2]]*2);c,_=Engine(law,alphas,POSITIONS[0]).expression(expr);outputs[name]=c
        b,g=(2.5,1) if name=='A' else (10.5,9)
        assert np.allclose(c[:,0]*d*d,b*kernel(2,d)-g*kernel(1,d)**2,atol=1e-10)
        assert np.allclose(c[:,1]*d*d,[g*(2*d*d*(H(a,2*s)-H(a,2*d))+kernel(1,d)**2) for a in alphas],rtol=1e-10,atol=1e-10)
    assert np.allclose(outputs['B'][:,1],9*outputs['A'][:,1],rtol=1e-12)
    from freefields import add,scale
    a=models['A']['currents'];e=add(a[0],scale(a[1],1j));f=add(a[0],scale(a[1],-1j))
    expr,_=compile_expression([e,f]);c,_=Engine(law,alphas,POSITIONS[0]).expression(expr)
    assert np.allclose(c[:,0],3*kernel(2,d)/d**2,rtol=1e-11)
    assert np.allclose(c[:,1],[-2*(H(a,d)+H(a,z+3*w)) for a in alphas],rtol=1e-10,atol=1e-9)


def test_gaussian_limit_all_original_patterns():
    from physical import PhysicalModel
    from diagrams import Program,compile_diagrams
    law=Law();models=models_with_stress();z=POSITIONS[0]
    def kernel(n,r):return 2*r**n/factorial(n-1)*quad(lambda p:p**(n-1)*np.exp(-law.eps*p)*jv(n,2*r*p),law.ir,law.uv,epsabs=1e-10)[0]
    for name,model in models.items():
        e=Engine(law,[-.4,0,.7],z);ops={**dict(enumerate(model['currents'])),'T':model['stress']}
        base=PhysicalModel.load(Path(__file__).resolve().parents[1]/'results/probes_main',name)
        for i,pat in enumerate(PATTERNS):
            expr,_=compile_expression([ops[p] for p in pat]);c,_=e.expression(expr)
            p=base.programs[i*4];expected=p.evaluate(edge_factors=[kernel(n,r) for n,r in zip(p.orders,p.radii)])
            assert np.allclose(c[:,0],expected,rtol=3e-10,atol=2e-9),(name,pat,c[:,0],expected)


def test_degree_and_exact_zero_controls():
    models=models_with_stress();law=Law()
    for name,degree in [('A',1),('B',3)]:
        m=models[name];e=Engine(law,[0],POSITIONS[0]);expr,_=compile_expression([m['stress']]*2);c,_=e.expression(expr)
        assert c.shape[1]-1==degree and abs(c[0,-1])>1
        expr,_=compile_expression([m['currents'][0],m['currents'][2]])
        assert not expr


@pytest.mark.parametrize('alpha',[-.5,0.,.5,1.05,2.])
def test_conditional_hermitian_noise_independent_two_feature_integral(alpha):
    from sampling import cartan_noise,cartan_radial_arrays
    law=Law(.1,4.,.3);z,w=POSITIONS[0][:2]
    p,wq=law.quadrature(16,.12);prob=wq*np.exp(2*alpha*np.log(p)-law.logL(alpha))
    f,t=cartan_radial_arrays(p,law,alpha,z,w)
    y=(z-w)**2*(-2*f[:,None]*f[None,:]+t[:,None]+t[None,:])/4
    weights=prob[:,None]*prob[None,:];mean=np.sum(weights*y)
    v=np.sum(weights*(y.real-mean.real)**2);vi=np.sum(weights*(y.imag-mean.imag)**2)
    exact=cartan_noise(law,alpha,2,z,w)
    assert np.isclose(v,exact['variance_real'],rtol=1e-11)
    assert np.isclose(vi,exact['variance_imag'],rtol=1e-11)


def test_bessel_recurrence_used_in_sampling():
    from sampling import bessel2
    x=np.geomspace(1e-7,1e4,10000)
    assert np.max(abs(bessel2(x)-jv(2,x)))<3e-14


@pytest.mark.parametrize('conjugate',[False,True])
def test_normalized_elementary_chiral_and_hermitian_covariances(conjugate):
    law=Law(.1,4.,.3);p,w=law.quadrature(14,.2);theta=np.arange(256)*2*np.pi/256
    W=p[:,None]*np.exp(1j*theta);z,x=.43+.12j,.1-.07j;values=[]
    for alpha in [-2.,-.2,0.,.7,2.]:
        A=np.sqrt(law.L(alpha))*(p/law.p0)**(-alpha)
        pref=np.exp(-1j*np.pi/4)*A[:,None]*np.sqrt(2*p[:,None])*np.exp(.5j*theta)
        vectors=[]
        for point in [z,x]:
            u=2*np.real(W*point)
            vectors.append([np.stack([-1j*pref*np.sin(u),pref*np.cos(u)],axis=-1),np.stack([pref*np.cos(u),1j*pref*np.sin(u)],axis=-1)])
        prob=w*(p/law.p0)**(2*alpha)/law.L(alpha);row=[]
        for i in range(2):
            for j in range(2):
                b=vectors[1][j].conj() if conjugate else vectors[1][j]
                row.append(prob@np.mean(np.sum(vectors[0][i]*b,axis=-1),axis=1))
        phase=2*np.real(W*(z-x))+(1-2)*np.pi/2
        power=W*(W.conj()**2 if conjugate else W**2)
        row.append(prob@np.mean(2*A[:,None]**2*power*np.cos(phase),axis=1))
        values.append(row)
    assert np.max(abs(np.array(values)-values[2]))<3e-12


def test_exact_rational_readout_preserves_full_parent_terms():
    from exact_readout import exact_models,ascomplex
    from math import prod,sqrt
    exact=exact_models();legacy=models_with_stress()
    for name in ['A','B']:
        for a,b in zip(exact[name]['currents']+[exact[name]['stress']],legacy[name]['currents']+[legacy[name]['stress']]):
            assert set(a)==set(b)
            for mon,c in a.items():
                normalized=ascomplex(c)*prod(sqrt(exact[name]['lambdas'][sid]) for k,sid,d in mon if k=='s')
                assert abs(normalized-b[mon])<1e-12
    assert len(exact['B']['stress'])==575



def test_readable_mixed_third_and_TJJ_formulas():
    from run_maps import pad
    e=Engine(Law(),[-.4,0.,.6],POSITIONS[0],28)
    model=models_with_stress()['A']
    def M(*f):return pad(e.moment(tuple(f)))
    def times(a,b):return pad(e.polymul(a,b)[:,:8])
    def p(i):return ('p',0,i)
    def q(i):return ('q',0,i)
    def ss(i):return ('s',0,i)
    def U(i,j,l):
        return -M(p(i),p(j),q(j),q(j),p(l),q(l))-5*times(M(ss(j),ss(l)),M(p(i),q(j)))-3*M(p(i),('q',1,j),p(l),q(l))
    expected=(U(1,0,2)-U(0,1,2))/(4j)
    expr,_=compile_expression([model['currents'][i] for i in [0,1,2]])
    actual,_=e.expression(expr)
    assert np.allclose(pad(actual),expected,rtol=1e-11,atol=1e-8)
    def G(i):return [(-1,(p(i),)),(1,(p(i),q(i),q(i))),(3,(('q',1,i),))]
    def ghost(prefix,*polys):
        value=np.zeros((3,8),complex)
        for terms in product(*polys):
            coefficient=prod(t[0] for t in terms)
            fields=prefix+sum((t[1] for t in terms),())
            value+=coefficient*M(*fields)
        return value
    first=.5*times(M(ss(0),ss(0)),ghost((),G(1),G(2)))
    second=5*times(M(ss(0),ss(0),ss(1),ss(2)),M(q(1),q(2)))
    third=-times(M(('s',1,0),ss(1)),ghost((q(1),),G(2)))
    fourth=-times(M(('s',1,0),ss(2)),ghost((q(2),),G(1)))
    fifth=-ghost((p(0),('q',1,0)),G(1),G(2))
    sixth=-10*times(M(ss(1),ss(2)),M(p(0),('q',1,0),q(1),q(2)))
    expected=(first+second+third+fourth+fifth+sixth)/4
    expr,_=compile_expression([model['stress'],model['currents'][0],model['currents'][0]])
    actual,_=e.expression(expr)
    assert np.allclose(pad(actual),expected,rtol=1e-11,atol=1e-8)
