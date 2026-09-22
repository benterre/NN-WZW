import numpy as np
from functools import lru_cache
from scipy.special import jv
from hermitian import Law,HermitianEngine,CartanMoments,fourier
from coefficients import Engine,POSITIONS
from run_noise import bank_covariance
from bounds import Bounds


def test_chiral_recovery():
    law=Law();z=POSITIONS[0];widths=np.array([1.,13.,np.inf])
    e=HermitianEngine(law,[0.,.48,2.],z,widths);old=Engine(law,[0.,.48,2.],z,28)
    for fields in [(('s',0,0),('s',0,1)),(('p',0,0),('q',0,1)),
                   (('p',0,0),('q',0,0),('p',0,1),('q',0,1)),
                   (('s',1,0),('s',0,1),('s',0,2),('s',1,3))]:
        coeff=old.moment(fields);expected=coeff@((1/widths)[None,:]**np.arange(coeff.shape[1])[:,None])
        actual=e.moment(tuple((k,d,i,False) for k,d,i in fields))
        assert np.allclose(actual,expected,rtol=2e-12,atol=2e-12)


def test_conjugated_fourier_against_direct_angle_amplitude():
    z=np.array(POSITIONS[0]);theta=np.arange(2048)*2*np.pi/2048
    for p in [.031,.8,3.4]:
        W=p*np.exp(1j*theta)
        for conjugates in [(False,False,True,True),(False,True,False,True)]:
            fields=tuple((k,0,i,c) for i,c in enumerate(conjugates) for k in ('p','q'))
            vectors=[]
            for k,d,i,c in fields:
                co=np.cos(2*np.real(W*z[i]));si=np.sin(2*np.real(W*z[i]));pref=-np.sqrt(-2j*p)*np.exp(.5j*theta)
                v=(np.stack([-1j*si,co],-1) if k=='p' else np.stack([co,1j*si],-1))*pref[:,None]
                vectors.append(v.conj() if c else v)
            @lru_cache(None)
            def wick(ix):
                if not ix:return np.ones(len(theta),complex)
                return sum(np.sum(vectors[ix[0]]*vectors[ix[j]],axis=1)*wick(ix[1:j]+ix[j+1:]) for j in range(1,len(ix)))
            direct=wick(tuple(range(8))).mean();spectral=0j
            for power,angular,wave,c in fourier(fields,len(z)):
                zz=np.dot(wave,z)
                spectral+=c*p**power*jv(angular,2*abs(zz)*p)*np.exp(-1j*angular*np.angle(zz))
            assert np.allclose(spectral,direct,rtol=2e-12,atol=1e-9)


def test_elementary_positive_variance():
    law=Law();e=HermitianEngine(law,[0.,1.,2.],POSITIONS[0],[1.,8192.,np.inf])
    scalar=e.moment((('s',0,0,False),('s',0,0,True)))
    ghost=e.moment((('p',0,0,False),('p',0,0,True)))
    assert np.allclose(scalar,2*law.L(1),rtol=1e-12)
    assert np.allclose(ghost,2*law.L(.5),rtol=1e-12)


def test_covariance_psd_and_gaussian_alpha_independence():
    result,_=bank_covariance(Law(),[0.,.48,2.],[64.,8192.,np.inf],POSITIONS)
    for row in result.values():
        assert np.linalg.eigvalsh(row['cov']).min()>0
        assert np.allclose(row['cov'][:,-1],row['cov'][0,-1],rtol=2e-12)


def test_positive_field_envelope_gaussian_limit():
    law=Law();b=Bounds(law,0.,np.inf)
    assert np.isclose(np.exp(2*b.field_log_norm(True,0,2)),4*law.L(1))
    assert np.isclose(np.exp(2*b.field_log_norm(False,0,2)),2*law.L(.5))


def test_truncated_probability_and_compensation():
    law=Law();outside=Law(.06,law.uv,law.eps);alpha=2.
    e=HermitianEngine(law,[alpha],POSITIONS[0],[1.],integration_bounds=(.06,law.uv))
    f=HermitianEngine(outside,[alpha],POSITIONS[0],[1.])
    fields=(('p',0,0,False),('p',0,0,True),('q',0,1,False),('q',0,1,True))
    assert np.allclose(e.moment(fields),f.moment(fields)*(law.L(alpha)/outside.L(alpha))**2,rtol=1e-12)


def test_cubic_variance_at_withheld_width():
    from design_refined import coefficients
    alphas=[0.,.48,1.04];c=coefficients(alphas)
    direct,_=bank_covariance(Law(),alphas,[137.],POSITIONS)
    for name in ['A','B']:
        expected=np.trace(direct[name]['cov'][:,0],axis1=1,axis2=2)/104
        a=c[name]
        reconstructed=a[:,1]+a[:,2]/137+a[:,3]/137**2+a[:,4]/137**3
        assert np.allclose(reconstructed,expected,rtol=2e-11)


def test_population_gradient_and_unchanged_canonical_mean():
    from population_learning import SampledForward,exact_validation
    from run_noise import conditional_covariance
    model=SampledForward(Law(),'B',.48,8,32,[p[:2] for p in POSITIONS],731)
    theta=np.array([.03,-.04,.02]);v,j=model.evaluate(theta)
    for i in range(3):
        delta=np.zeros(3);delta[i]=1e-5
        numerical=(model.evaluate(theta+delta,False)[0].mean(0)-model.evaluate(theta-delta,False)[0].mean(0))/(2e-5)
        assert np.allclose(numerical,j[:,i],rtol=1e-8,atol=1e-8)
    exact,_=bank_covariance(Law(),[.48],[128.],POSITIONS)
    for name,ng in [('A',1),('B',9)]:
        mu,v,target=exact_validation(Law(),name,.48,128,np.zeros(3),POSITIONS)
        assert np.allclose(mu,exact[name]['mean'][0,0],rtol=1e-11,atol=1e-11)
        assert np.isclose(v.sum(),ng*np.trace(conditional_covariance(Law(),.48,128,POSITIONS)),rtol=1e-11)


def test_closed_gaussian_kernel_against_finite_quadrature():
    from controlled_gaussian_noise import ClosedGaussian
    law=Law(.03,160.,.3);positions=np.array(POSITIONS)[:,:2].ravel()
    closed,_=bank_covariance(law,[0.],[np.inf],POSITIONS,engine=ClosedGaussian(law,positions))
    numerical,_=bank_covariance(law,[0.],[np.inf],POSITIONS)
    for name in ['A','B']:
        assert np.allclose(closed[name]['mean'],numerical[name]['mean'],rtol=2e-11,atol=2e-11)
        assert np.allclose(closed[name]['cov'],numerical[name]['cov'],rtol=2e-11,atol=2e-11)


def test_repaired_trust_region_never_increases_sampled_loss():
    from population_learning import SampledForward,train
    sample=SampledForward(Law(),'A',.48,8,32,[p[:2] for p in POSITIONS],827)
    for start in [np.zeros(3),np.array([.08,-.06,.04])]:
        theta,history,final,info=train(sample,start)
        assert np.all(abs(theta)<=.15)
        assert final<=info['initial_sampled_loss']+1e-12
