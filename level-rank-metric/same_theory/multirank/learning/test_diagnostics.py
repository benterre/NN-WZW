"""Independent identities for the reviewed output-kernel and gradient units."""
import numpy as np
from replay_diagnostics import kernel_drift
from run_learning import matrix
from finite_fields import models_with_stress,generate,forward,Law


def test_output_kernel_drift_without_dense_output_matrix():
    rng=np.random.default_rng(32019);J=rng.normal(size=(23,4));J0=rng.normal(size=(23,4))
    expected=np.linalg.norm(J@J.T-J0@J0.T)/np.linalg.norm(J0@J0.T)
    assert np.isclose(kernel_drift(J,J0),expected,rtol=1e-13)


def test_per_example_gradients_average_to_actual_optimizer_gradient():
    model=models_with_stress()['A'];jets=generate(model,Law(),(.2,.7),8,9,[1+.1j,.5-.1j],np.random.default_rng(191))
    y,j=forward(model,jets,[0,0,0,0]);target,_=forward(model,jets,[.06,-.03,.05,.02]);res=y-target;J=matrix(j)
    r=np.r_[res.real.ravel(),res.imag.ravel()]
    per=np.real(np.einsum('szoa,szo->sa',np.conj(j),res))/(2*y.shape[1]*y.shape[2])
    assert np.allclose(per.mean(axis=0),J.T@r/len(r),rtol=1e-12,atol=1e-12)
