"""Small offline checks of the mathematical controls; no relay connections."""
import math
import unittest
import numpy as np
from metric_demonstrations import orbit_kernels, fit_readout


class MetricControls(unittest.TestCase):
    def test_charge_metric_against_fundamental_weight_formula(self):
        for n,k in [(2,6),(3,4),(6,2)]:
            labels,_,q,_,_,_=orbit_kernels(n,k,1.)
            weights=np.array(labels)[:,1:]
            inverse=np.array([[min(i,j)-i*j/n for j in range(1,n)] for i in range(1,n)])
            np.testing.assert_allclose(q@q.T,weights@inverse@weights.T/(n+k),atol=1e-14)

    def test_fixed_point_orbits_and_nonlinear_positivity(self):
        for n,k in [(2,6),(3,3),(6,2),(4,4)]:
            labels,orbits,q,p,linear,nonlinear=orbit_kernels(n,k,.6)
            self.assertEqual(len(labels),math.comb(n+k-1,n-1))
            self.assertEqual(sum(map(len,orbits)),len(labels))
            self.assertTrue(any(len(o)<n for o in orbits))
            np.testing.assert_allclose(p@q,np.tile((p@q)[0],(len(orbits),1)),atol=1e-14)
            self.assertEqual(np.linalg.matrix_rank(linear,tol=1e-10),1)
            self.assertGreater(np.linalg.eigvalsh(nonlinear).min(),0)

    def test_fisher_and_ntk_nonzero_eigenvalues(self):
        jac=np.random.default_rng(17).normal(size=(7,11));variance=.3
        fisher=np.linalg.eigvalsh(jac.T@jac/(7*variance))[-7:]
        ntk=np.linalg.eigvalsh(jac@jac.T)/(7*variance)
        np.testing.assert_allclose(fisher,ntk,rtol=1e-12)

    def test_sign_averaging_identity(self):
        rng=np.random.default_rng(33)
        argument=rng.normal(size=(12,8));phase=rng.normal(size=8)
        average=(np.cos(argument+phase)+np.cos(-argument+phase))/2
        np.testing.assert_allclose(average,np.cos(argument)*np.cos(phase),atol=1e-14)

    def test_ridge_readout_against_augmented_lstsq(self):
        rng=np.random.default_rng(29);x=rng.normal(size=(13,6));y=rng.normal(size=13)
        v=rng.normal(size=(5,6));yv=rng.normal(size=5);z=rng.normal(size=(7,6));ridge=.07
        pred,_=fit_readout(x,v,z,y,yv,[ridge])
        design=np.vstack([x-x.mean(0),np.sqrt(len(y)*ridge)*np.eye(6)])
        rhs=np.r_[y-y.mean(),np.zeros(6)]
        expected=(z-x.mean(0))@np.linalg.lstsq(design,rhs,rcond=None)[0]+y.mean()
        np.testing.assert_allclose(pred,expected,atol=1e-13)

    def test_pseudoinverse_does_not_hide_inaccessible_target(self):
        k=np.diag([1.,0.]);y=np.array([0.,1.]);pinv=np.linalg.pinv(k)
        self.assertEqual(y@pinv@y,0)
        self.assertEqual(np.linalg.norm(y-k@pinv@y)**2,1)


if __name__=='__main__':unittest.main()
