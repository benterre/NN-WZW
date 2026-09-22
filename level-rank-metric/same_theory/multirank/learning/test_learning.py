"""Independent normalization, forward, derivative, and coordinate controls."""
from pathlib import Path
import sys
import numpy as np
from scipy.special import roots_hermitenorm
sys.path.insert(0,str(Path(__file__).resolve().parent))
from finite_fields import amplitude_basis,generate,forward,models_with_stress,Law
from sampling import raw_bank
from coefficients import POSITIONS,PATTERNS,probe_scale


def test_exact_amplitude_orthogonality_and_variance():
    x,w=roots_hermitenorm(100);w/=np.sqrt(2*np.pi);b=amplitude_basis(x)
    assert np.max(abs(b@(w[:,None]*b.T)-np.eye(3)))<1e-12
    for theta in [(0,0),(.06,-.03),(-.15,.15)]:
        a=(b[0]+theta[0]*b[1]+theta[1]*b[2])/np.sqrt(1+np.dot(theta,theta))
        assert abs(w@a)<1e-13 and abs(w@(a*a)-1)<1e-12


def test_literal_gaussian_forward_matches_preserved_sampler():
    for name,model in models_with_stress().items():
        z=np.asarray(POSITIONS).ravel();seed=449
        jets=generate(model,Law(),(.48,.48),4,3,z,np.random.default_rng(seed))
        y,_=forward(model,jets,np.zeros(4));y=y.reshape(3,4,4,4);bank=[]
        for pat in PATTERNS:
            for j,zz in enumerate(POSITIONS):
                bank.append(np.prod([y[:,j,i,3 if k=='T' else k] for i,k in enumerate(pat)],axis=0)*probe_scale(pat,zz[:len(pat)]))
        actual,_=raw_bank(model,Law(),.48,4,3,np.random.default_rng(seed))
        assert np.max(abs(np.asarray(bank).T-actual)/(1+abs(actual)))<2e-12


def test_forward_jacobian_and_transported_coordinate_step():
    model=models_with_stress()['B'];jets=generate(model,Law(),(.3,.8),4,5,[1+.1j,.4-.2j],np.random.default_rng(339))
    theta=np.array([.01,-.02,.03,.04]);y,j=forward(model,jets,theta)
    for k in range(4):
        step=np.eye(4)[k]*1e-6
        fd=(forward(model,jets,theta+step)[0]-forward(model,jets,theta-step)[0])/2e-6
        assert np.linalg.norm(fd-j[...,k])/np.linalg.norm(fd)<1e-8
    J=np.concatenate([j.real.reshape(-1,4),j.imag.reshape(-1,4)])
    r=np.r_[y.real.ravel(),y.imag.ravel()];C=np.diag([1,10,.1,2]);g=J.T@r
    transported=C@np.linalg.solve(C.T@C,C.T@g)
    assert np.allclose(transported,g)
    assert np.linalg.norm(C@(C.T@g)-g)>np.linalg.norm(g)
    direct=np.linalg.solve(J.T@J,g)
    changed=C@np.linalg.solve((J@C).T@(J@C),(J@C).T@r)
    assert np.allclose(direct,changed,rtol=1e-10,atol=1e-10)
