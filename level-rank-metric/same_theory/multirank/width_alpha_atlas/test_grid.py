import numpy as np
from grid import integer_widths,polynomial_delta,summarize_minima


def test_integer_square_grid_and_mandatory_nodes():
    w=integer_widths();assert len(w)==len(set(w))==301
    assert w[0]==1 and w[-1]==2**18
    assert all(2**j in w for j in range(19))
    assert np.issubdtype(w.dtype,np.integer)


def test_complete_complex_polynomial_including_cancellations():
    w=np.array([1,2,17,2**18]);c=np.array([[99,2+3j,-5+7j,11-13j,17+19j]])
    got=polynomial_delta(c,w)[0]
    expected=np.array([sum(c[0,j]/float(m)**j for j in range(1,5)) for m in w])
    np.testing.assert_allclose(got,expected,rtol=1e-15,atol=1e-15)
    assert abs(got[0])>0 and not np.allclose(abs(got),abs(got.real))


def test_zero_unresolved_flat_and_boundary_are_distinct():
    a=np.array([-1.,0.,1.]);e=np.array([[0.,1.,0.1,3.],[0.,1.,0.2,2.],[0.,1.,0.3,1.]])
    floor=np.zeros_like(e);floor[:,2]=1
    z=np.zeros_like(e,dtype=bool);z[:,0]=True
    s=summarize_minima(a,e,floor,z)
    assert list(s['minimum_status'])==['exact_zero','flat','flat','boundary']
    assert np.all(s['cell_status'][:,2]==2)
