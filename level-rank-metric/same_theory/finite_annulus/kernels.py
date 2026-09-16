"""Finite-annulus kernels, with explicit endpoint bounds. CPU only.

No original Wakimoto module is imported: those modules have GPU side effects.
"""
from functools import lru_cache
from math import factorial
from pathlib import Path
import copy
import sys
import numpy as np
from scipy.integrate import quad
from scipy.special import exp1, gammaincc, jv
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from diagrams import abel_factor
from physical import PhysicalModel
from build_probes import PATTERNS, POSITIONS


class Law:
    def __init__(self, ir, uv, epsilon):
        if not 0 < ir < uv or epsilon <= 0:
            raise ValueError('Positive finite endpoints and momentum damping required')
        self.ir, self.uv, self.epsilon = map(float, (ir, uv, epsilon))
        self.L = float(exp1(epsilon*ir)-exp1(epsilon*uv))
        self.Z = 2*np.pi*self.L
        self.logratio = np.log(uv/ir)

    def sample(self, rng, shape):
        """Exact rejection law; no interpolated CDF or self-normalized weights."""
        out = np.empty(int(np.prod(shape)))
        missing = np.arange(len(out))
        while len(missing):
            p = self.ir*np.exp(rng.random(len(missing))*self.logratio)
            accepted = rng.random(len(missing)) < np.exp(-self.epsilon*(p-self.ir))
            out[missing[accepted]] = p[accepted]
            missing = missing[~accepted]
        return out.reshape(shape)


def direct_kernel(n, r, ir, uv, epsilon, variable='p', harmonic=1):
    """Normalized harmonic integral; harmonic=2 uses epsilon/(4r)."""
    a = 2*harmonic*r
    norm = 2**(n-1)*factorial(n-1)
    if variable == 'p':
        f = lambda p: a**n*p**(n-1)*jv(n,a*p)*np.exp(-epsilon*p)/norm
        lo, hi = ir, uv
    elif variable == 'x':
        f = lambda x: x**(n-1)*jv(n,x)*np.exp(-epsilon*x/a)/norm
        lo, hi = a*ir, a*uv
    else:
        raise ValueError(variable)
    return quad(f, lo, hi, epsabs=2e-10, epsrel=2e-11, limit=10000)


@lru_cache(maxsize=100000)
def kernel(n, r, ir, uv, epsilon):
    """Return (finite integral approximation, error bound/quad estimate, route).

    For a remote upper endpoint use the infinite Abel integral minus the
    independently integrated missing IR interval. The omitted UV tail is
    bounded with |J_n(x)| <= 1, not dismissed on visual convergence grounds.
    """
    if epsilon <= 0:
        raise ValueError('The finite-law evaluator requires epsilon > 0')
    factor = (2*r)**n/(2**(n-1)*factorial(n-1))
    bound = factor*factorial(n-1)*gammaincc(n,epsilon*uv)/epsilon**n
    if epsilon*uv >= 40 and bound < 1e-11:
        low, error = quad(lambda p: factor*p**(n-1)*jv(n,2*r*p)*np.exp(-epsilon*p),
                          0,ir,epsabs=1e-20)
        return float(abel_factor(n,r,epsilon)-low), float(bound+error), 'Abel-minus-IR-with-UV-bound'
    val, error = direct_kernel(n,r,ir,uv,epsilon)
    return val, error, 'finite-quadrature'


def cartan_reference(name, law, width, z, w):
    d, s = z-w,z+w
    k1 = kernel(1,abs(d),law.ir,law.uv,law.epsilon)[0]
    k2 = kernel(2,abs(d),law.ir,law.uv,law.epsilon)[0]
    # Integral p J2(4 |point| p) = K2(2 |point|)/(8 |point|^2).
    diagonal = 0j
    for point, sign in [(s,1),(d,-1)]:
        if abs(point):
            kk = kernel(2,2*abs(point),law.ir,law.uv,law.epsilon)[0]
            diagonal += sign*law.L*kk/(4*point**2)
    b,g = (2.5,1) if name=='A' else (10.5,9)
    gaussian = b*k2-g*k1*k1
    bias = g*(d*d*diagonal+k1*k1)/width
    return {'gaussian':complex(gaussian),'width_bias':complex(bias),
            'finite_mean':complex(gaussian+bias),'diagonal':diagonal,'K1':k1,'K2':k2}


class FiniteModel:
    def __init__(self, base, ir, uv):
        self.base, self.ir, self.uv = base,ir,uv
        self._factor_cache = {}
    def __getattr__(self, name):
        return getattr(self.base,name)
    def factors(self, p, epsilon):
        return np.asarray([kernel(int(n),float(r),self.ir,self.uv,epsilon)[0]
                           for n,r in zip(p.orders,p.radii)])
    def evaluate(self, eta=None, epsilon=0., jacobian=False):
        if epsilon not in self._factor_cache:
            self._factor_cache[epsilon] = [self.factors(p,epsilon) for p in self.programs]
        return self.base.evaluate(eta,0.,jacobian,self._factor_cache[epsilon])
    def correlator(self, pattern, positions, eta=None, epsilon=0., jacobian=False):
        pattern = tuple(pattern)
        if pattern not in PATTERNS or len(set(positions)) != len(positions):
            raise ValueError('Use an existing pattern at distinct positions')
        p = copy.copy(self.programs[PATTERNS.index(pattern)*len(POSITIONS)])
        p.positions = np.asarray(positions,complex)
        p.base = np.asarray([(p.positions[i]-p.positions[j])**(-n) for _,_,i,j,n in p.edges])
        p.radii = np.asarray([abs(p.positions[i]-p.positions[j]) for _,_,i,j,n in p.edges])
        return p.evaluate(eta,0.,self.factors(p,epsilon),jacobian)
