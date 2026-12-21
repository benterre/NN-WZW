"""Offline regression tests for the Wakimoto audit."""
import unittest
import time
import sympy as s
import numpy as np
from . import exact as E
from . import features as F


class ExactTests(unittest.TestCase):
    def test_all_ordered_algebras_and_stress(self):
        for sigma in (-1,1):
            model = E.currents(sigma)
            wick = E.ExactWick(sigma)
            for x in ('e','h','f'):
                for y in ('e','h','f'):
                    self.assertTrue(E.same_ope(wick.ope(model[x],model[y]),E.affine_expected(x,y,model)))
                self.assertTrue(E.same_ope(wick.ope(model['T'],model[x]),
                                          {2:model[x],1:E.derivative(model[x])}))
            numerator = E.add(E.scale(wick.normal(model['h'],model['h']),s.Rational(1,2)),
                              wick.normal(model['e'],model['f']),wick.normal(model['f'],model['e']))
            self.assertTrue(E.same(E.scale(numerator,1/(2*(E.k+2))),model['T']))
            tt = wick.ope(model['T'],model['T'])
            c = E.reduce(2*tt[4][()])
            self.assertTrue(E.same_ope(tt,{4:{():c/2},2:E.scale(model['T'],2),1:E.derivative(model['T'])}))

    def test_untransported_ghost_flip_fails(self):
        model = E.currents(-1)
        self.assertFalse(E.same_ope(E.ExactWick(1).ope(model['e'],model['f']),E.affine_expected('e','f',model)))

    def test_spectator_direct_pairing_vs_ward(self):
        model = E.currents(-1)
        wick = E.ExactWick(-1)
        positions = tuple(map(s.Rational,(4,2,1,-1)))
        for word in ('efef','hhef','ehfh','ffee'):
            self.assertEqual(E.reduce(wick.moment([model[x] for x in word],positions)
                                     -E.chevallley_ward(tuple(word),positions)),0)

    def test_ordinary_product_is_not_affine_normal(self):
        model = E.currents(-1)
        ordinary = E.add(E.scale(E.mul(model['h'],model['h']),s.Rational(1,2)),
                         E.scale(E.mul(model['e'],model['f']),2))
        self.assertFalse(E.same(E.scale(ordinary,1/(2*(E.k+2))),model['T']))

    def test_raw_normalization_requires_readout_transport(self):
        L,vb,vg=s.symbols('L v_b v_g',positive=True)
        raw=E.ExactWick(-1,boson_scale=vb/(4*L),ghost_scale=s.I*vg/L)
        model=E.currents(-1)
        self.assertFalse(E.same_ope(raw.ope(model['h'],model['e']),E.affine_expected('h','e',model)))
        Ab=2*s.sqrt(L/vb)
        Ag=s.sqrt(L/(s.I*vg))
        self.assertEqual(s.simplify(Ab**2*vb/(4*L)),1)
        self.assertEqual(s.simplify(Ag**2*s.I*vg/L),1)


class FeatureTests(unittest.TestCase):
    def test_direct_integral_and_differentiation(self):
        z,w = .8+.35j,-.25+.1j
        settings = dict(ir=.08,uv=3.,eps=.7)
        integral = F.FeatureIntegral((z,w),**settings,radial=64,angular=64)
        for x,y in [(('a',0),('a',0)),(('a',1),('a',1)),(('b',0),('g',0)),(('g',1),('b',0))]:
            expected = F.pole_pair(x,y,z,w,finite=lambda n,r:F.kernel(n,r,**settings)[0])
            self.assertLess(abs(integral.one(((x,0),(y,1)))-expected),1e-9)
        d=z-w
        def fn(d): return F.kernel(1,abs(d),**settings)[0]/d
        h=1e-5
        derivative=((fn(d+h)-fn(d-h))/(2*h)-1j*(fn(d+1j*h)-fn(d-1j*h))/(2*h))/2
        self.assertLess(abs(derivative+F.kernel(2,abs(d),**settings)[0]/d**2),1e-7)

    def test_width_and_shared_pool_are_substantive(self):
        fi=F.FeatureIntegral((.8+.35j,-.25+.1j,.12-.4j,-.6-.25j),radial=64,angular=64)
        fields=tuple(zip((('a',0),('a',0),('b',0),('g',0)),range(4)))
        independent=fi.finite(fields,8,False)
        shared=fi.finite(fields,8,True)
        self.assertGreater(abs(shared-independent),1e-4)
        self.assertLess(abs((shared-independent)-4*(fi.finite(fields,32,True)-fi.finite(fields,32,False))),1e-10)

    def test_conditional_covariance_is_symmetric_under_full_exchange(self):
        cov,_=F.conditional_covariances(np.random.default_rng(811),8,8,(.5+.2j,-.2+.1j),True,dict(ir=.08,uv=3.,eps=.7))
        np.testing.assert_allclose(cov(('b',0),('g',0),0,1),cov(('g',0),('b',0),1,0))


if __name__ == '__main__':
    unittest.main()
