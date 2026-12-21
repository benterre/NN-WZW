"""Exact shared-frequency collision sums via distinguished-slot recursion.

The only approximation is declared radial quadrature. Complex conjugate modes
are represented by reversed angular harmonics, never by an imposed Hermitian
pairing. No KZ data enter this module.
"""
from functools import lru_cache
from itertools import product
from math import comb, ceil, floor
import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.special import jv

VARIABLES = ((0, 0), (0, 2), (1, 1), (2, 0), (2, 2))


class EmpiricalMoments:
    def __init__(self, order=28, epsilon=.02, lower=.001, upper=400., R=1., S=.5):
        self.Z = (np.exp(-epsilon*lower)-np.exp(-epsilon*upper))/epsilon
        breaks = np.unique(np.r_[lower, np.arange(ceil(lower), floor(upper)+1), upper])
        x, w = leggauss(order)
        self.p = ((breaks[1:]+breaks[:-1])[:, None]/2
                  +(breaks[1:]-breaks[:-1])[:, None]/2*x).ravel()
        self.weights = ((breaks[1:]-breaks[:-1])[:, None]/2*w).ravel()*np.exp(-epsilon*self.p)/self.Z
        g, harmonic = [], []
        for ni, ki in VARIABLES:
            n, k = ni+1, ki+1
            values = -2*(-1)**n*self.Z*1j**(n-k)*R**n*S**(1-k)*jv(n, 2*self.p*R)*jv(1-k, 2*self.p*S)
            assert abs(values.imag).max() < 1e-12
            g.append(values.real)
            harmonic.append(k-n)
        # a,c,e are real; append conjugates of b and d only.
        self.g = np.asarray(g+[g[1], g[3]])
        self.harmonic = tuple(harmonic+[-harmonic[1], -harmonic[3]])
        self.powers = {}

    @lru_cache(None)
    def one_feature(self, counts):
        if sum(c*h for c, h in zip(counts, self.harmonic)):
            return 0.
        value = np.ones_like(self.p)
        for i, count in enumerate(counts):
            if count:
                if (i, count) not in self.powers:
                    self.powers[i, count] = self.g[i]**count
                value *= self.powers[i, count]
        return float(self.weights@value)

    @lru_cache(None)
    def empirical(self, counts, width):
        degree = sum(counts)
        if degree == 0:
            return 1.
        if width == 0:
            return 0.
        first = next(i for i, n in enumerate(counts) if n)
        result = 0.
        ranges = [range(1 if i == first else 0, n+1) for i, n in enumerate(counts)]
        for block in product(*ranges):
            moment = self.one_feature(block)
            if moment == 0.:
                continue
            ways = np.prod([comb(n-(i == first), b-(i == first))
                            for i, (n, b) in enumerate(zip(counts, block))], dtype=object)
            rest = tuple(n-b for n, b in zip(counts, block))
            size = sum(block)
            factor = width**(1-size)*((width-1)/width)**(degree-size)
            result += ways*factor*moment*self.empirical(rest, width-1)
        return float(result)

    def expected(self, polynomial, width):
        return sum((coefficient*self.empirical(tuple(exponent), int(width))
                    for exponent, coefficient in polynomial.items()), 0.)


def embed(exponent):
    return tuple(exponent)+(0, 0)


def conjugate_exponent(e):
    return (e[0], e[5], e[2], e[6], e[4], e[1], e[3])


def multiply(left, right, conjugate_right=False):
    result = {}
    for e, a in left.items():
        for f, b in right.items():
            if conjugate_right:
                f, b = conjugate_exponent(f), np.conjugate(b)
            key = tuple(x+y for x, y in zip(e, f))
            result[key] = result.get(key, 0.)+a*b
    return result


def add_scaled(destination, source, scale):
    for e, c in source.items():
        destination[e] = destination.get(e, 0.)+scale*c


def matrix_polynomials(data, side, x, normalizer):
    result = [[{} for _ in range(2)] for _ in range(2)]
    for channel in range(2):
        alpha = float(data[f'{side}_c{channel}_alpha'])
        for grade in range(3):
            exponents = data[f'{side}_c{channel}_n{grade}_exponents']
            coefficients = data[f'{side}_c{channel}_n{grade}_coefficients']
            for exponent, weights in zip(exponents, coefficients):
                key = embed(exponent)
                for i in range(2):
                    for j in range(2):
                        result[i][j][key] = result[i][j].get(key, 0.)+x**(alpha+grade)*weights[i]*normalizer[channel, j]
    return result
