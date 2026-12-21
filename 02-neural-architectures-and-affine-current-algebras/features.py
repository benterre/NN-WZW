"""Actual trigonometric feature integrals and fresh finite-network sampling.

This module does not import an affine or Virasoro target. Numerical Gaussian
moments use complete pairings with supplied spectral covariances. Finite-width
moments instead include every conditional self contraction.
"""
from functools import lru_cache
from itertools import product
from math import factorial
import numpy as np
import sympy as sy
from scipy.integrate import quad
from scipy.special import exp1, jv, gammaincc, gamma


def normalizer(ir, uv, eps):
    return float(exp1(eps*ir)-exp1(eps*uv)) if eps else np.log(uv/ir)


@lru_cache(None)
def abel_function(n):
    e, r = sy.symbols('epsilon r', positive=True)
    root = sy.sqrt(e**2+4*r**2)
    laplace = ((root-e)/(2*r))**n/root
    integral = (-1)**(n-1)*sy.diff(laplace, e, n-1)
    return sy.lambdify((e,r), (2*r)**n*integral/(2**(n-1)*sy.factorial(n-1)), 'numpy')


def abel(n, r, eps):
    return float(abel_function(n)(eps,r))


def kernel(n, r, ir, uv, eps):
    # Momentum is the integration variable throughout. No frozen r derivative.
    value, error = quad(lambda p: p**(n-1)*np.exp(-eps*p)*jv(n,2*r*p),
                        ir, uv, epsabs=2e-10, epsrel=2e-10, limit=20000)
    factor = (2*r)**n/(2**(n-1)*factorial(n-1))
    return factor*value, factor*error


def endpoint_bounds(n, r, ir, uv, eps):
    factor = (2*r)**n/(2**(n-1)*factorial(n-1))
    uv_bound = factor*eps**(-n)*gamma(n)*gammaincc(n,eps*uv)
    # |J_n(x)| <= (x/2)^n/n!, valid for real x from the integral representation.
    ir_bound = factor*r**n*ir**(2*n)/(2*n*factorial(n))
    return dict(ir=float(ir_bound), uv=float(uv_bound))


def pole_pair(x, y, z, w, sigma=-1, finite=None):
    tx, dx = x
    ty, dy = y
    if tx == ty == 'a':
        c, p = -1, 2
    elif (tx,ty) == ('b','g'):
        c, p = sigma, 1
    elif (tx,ty) == ('g','b'):
        c, p = -sigma, 1
    else:
        return 0j
    n = p+dx+dy
    f = finite(n, abs(z-w)) if finite else 1.
    return c*(-1)**dx*factorial(n-1)/factorial(p-1)*f/(z-w)**n


@lru_cache(None)
def pairings(n):
    if n == 0:
        return ((),)
    out = []
    def visit(items, pairs):
        if not items:
            out.append(tuple(pairs))
            return
        first, tail = items[0], items[1:]
        for j, other in enumerate(tail):
            visit(tail[:j]+tail[j+1:], pairs+[(first,other)])
    if n % 2 == 0:
        visit(tuple(range(n)), [])
    return tuple(out)


def numeric_polynomial(poly, level):
    from .exact import k, Q
    return {m: complex(c.subs({k:level,Q:np.sqrt(2*(level+2))})) for m,c in poly.items()}


def moment(operators, positions, covariance, internal=False):
    """Vectorized complete pairing implementation, distinct from OPE matching."""
    result = 0j
    for terms in product(*(tuple(op.items()) for op in operators)):
        coefficient = np.prod([c for mon,c in terms])
        fields = [(i,x) for i,(mon,c) in enumerate(terms) for x in mon]
        for pairing in pairings(len(fields)):
            if not internal and any(fields[i][0] == fields[j][0] for i,j in pairing):
                continue
            value = coefficient
            for i,j in pairing:
                ix,x = fields[i]
                iy,y = fields[j]
                value = value*covariance(x,y,ix,iy)
            result = result+value
    return result


def coefficients(W, positions, L, phases=None):
    """Rows of linear readouts for ONE feature (no width factor), real amplitudes.

    Last axis labels independent amplitudes (scalar, first ghost, second ghost).
    Arbitrary leading dimensions are retained.
    """
    u = 2*np.real(W[...,None]*np.asarray(positions))
    v = u if phases is None else u+phases[...,None]
    rows = {}
    def row(x,y,z):
        return np.stack([x,y,z],axis=-1)
    zero = np.zeros_like(u,dtype=complex)
    rows[('v',0)] = row(2*np.sqrt(L)*np.cos(v),zero,zero)
    for d in (0,1):
        scalar = 2*np.sqrt(L)*W[...,None]**(d+1)*np.cos(v+(d+1)*np.pi/2)
        rows[('a',d)] = row(scalar,zero,zero)
    # The sampled angle, rather than numpy's [-pi,pi) argument, fixes the branch.
    angle = np.mod(np.angle(W),2*np.pi)
    pref = np.sqrt(-1j*L)*np.sqrt(2*np.abs(W))*np.exp(0.5j*angle)
    for d in (0,1):
        c = np.cos(u+d*np.pi/2)*W[...,None]**d*pref[...,None]
        si = np.sin(u+d*np.pi/2)*W[...,None]**d*pref[...,None]
        rows[('b',d)] = row(zero,-1j*si,c)
        rows[('g',d)] = row(zero,c,1j*si)
    return rows


class FeatureIntegral:
    """Independent positive-law Gauss/periodic quadrature for moments up to four.

    The uniform scalar phase uses 8 nodes: exact for these trigonometric degrees.
    Radial/angular convergence is checked by doubling both orders in the audit.
    """
    def __init__(self, positions, ir=.08, uv=3., eps=.7, radial=96, angular=96):
        self.positions = positions
        self.ir,self.uv,self.eps = ir,uv,eps
        self.L = normalizer(ir,uv,eps)
        nodes,weights = np.polynomial.legendre.leggauss(radial)
        t = (nodes+1)/2*np.log(uv/ir)+np.log(ir)
        p = np.exp(t)
        self.weights = weights/2*np.log(uv/ir)*np.exp(-eps*p)/self.L
        theta = np.arange(angular)*2*np.pi/angular
        W = p[:,None]*np.exp(1j*theta)[None,:]
        self.rows = [coefficients(W,positions,self.L,np.full_like(W.real,2*np.pi*j/8)) for j in range(8)]

    @lru_cache(None)
    def one(self, fields):
        if not fields:
            return 1.+0j
        result = 0j
        for rows in self.rows:
            total = 0j
            for pairing in pairings(len(fields)):
                value = 1.
                for i,j in pairing:
                    x,ix = fields[i]
                    y,iy = fields[j]
                    value = value*np.sum(rows[x][...,ix,:]*rows[y][...,iy,:],axis=-1)
                total = total+value
            result += np.sum(np.mean(total,axis=-1)*self.weights)/8
        return complex(result)

    def finite(self, fields, width, shared=True):
        if not shared:
            scalar = tuple(v for v in fields if v[0][0] in ('a','v'))
            ghost = tuple(v for v in fields if v[0][0] not in ('a','v'))
            if scalar and ghost:
                return self.finite(scalar,width)*self.finite(ghost,width)
        n = len(fields)
        if n == 0:
            return 1.+0j
        if n % 2:
            return 0j
        if n == 2:
            return self.one(tuple(fields))
        if n != 4:
            raise ValueError('Finite reference limited to moments of degree at most four')
        gaussian = sum(self.one((fields[i],fields[j]))*self.one((fields[u],fields[v]))
                       for ((i,j),(u,v)) in pairings(4))
        return (1-1/width)*gaussian+self.one(tuple(fields))/width

    def polynomial(self, operators, width, shared=True):
        out = 0j
        for terms in product(*(tuple(op.items()) for op in operators)):
            fields = tuple((x,i) for i,(mon,c) in enumerate(terms) for x in mon)
            out += np.prod([c for mon,c in terms])*self.finite(fields,width,shared)
        return out


def draw_frequency(rng, shape, ir, uv, eps):
    """Exact accept/reject from log-uniform; no weighted ratio or CDF table."""
    p = np.empty(shape)
    flat = p.ravel()
    remaining = np.arange(flat.size)
    while remaining.size:
        proposal = ir*np.exp(rng.uniform(0,np.log(uv/ir),remaining.size))
        accepted = rng.random(remaining.size)<np.exp(-eps*(proposal-ir))
        flat[remaining[accepted]] = proposal[accepted]
        remaining = remaining[~accepted]
    return p*np.exp(1j*rng.uniform(0,2*np.pi,shape))


def conditional_covariances(rng, batch, width, positions, shared, settings):
    ir,uv,eps = (settings[x] for x in ('ir','uv','eps'))
    L = normalizer(ir,uv,eps)
    wg = draw_frequency(rng,(batch,width),ir,uv,eps)
    wb = wg if shared else draw_frequency(rng,(batch,width),ir,uv,eps)
    phases = rng.uniform(0,2*np.pi,(batch,width))
    ghost = coefficients(wg,positions,L,phases)
    scalar = coefficients(wb,positions,L,phases)
    rows = {key:(scalar if key[0] in ('a','v') else ghost)[key] for key in ghost}
    cache = {}
    def cov(x,y,ix,iy):
        key = (x,y,ix,iy)
        if key not in cache:
            cache[key] = np.sum(rows[x][...,ix,:]*rows[y][...,iy,:],axis=(-2,-1))/width
        return cache[key]
    return cov, rows
