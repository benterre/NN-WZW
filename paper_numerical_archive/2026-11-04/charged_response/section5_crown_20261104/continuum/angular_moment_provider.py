"""Generic one-feature angular moments under the original frequency law.

The eight grade-3 variables need not be hard-coded.  This module supplies
single-feature moments to a separate exact finite-L partition/multiset
engine; it never substitutes a mean covariance for a polynomial response.
Pairs are zero-based mode indices: (i,j) denotes n=i+1, k=j+1.
Optional conjugates refer to the explicitly appended conjugate variables.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.special import gammainc, gamma, jv


@dataclass(frozen=True)
class AngularVariable:
    row: int
    column: int
    conjugate: bool = False


class AngularMomentProvider:
    def __init__(self, variables, *, epsilon, lower, upper, order=16,
                 R=1.0, S=0.5, alpha=0.5, append_conjugates=False):
        if not (0 < S < R and 0 < lower < upper and epsilon > 0
                and alpha > 0 and order >= 2):
            raise ValueError("Require 0<S<R, 0<lower<upper, epsilon>0, alpha>0")
        entries = [v if isinstance(v, AngularVariable)
                   else AngularVariable(*v) for v in variables]
        if any(v.row < 0 or v.column < 0 for v in entries):
            raise ValueError("Mode indices must be nonnegative")
        if any((v.row-v.column) % 2 for v in entries):
            raise ValueError("Opposite parity modes vanish before averaging")
        if append_conjugates:
            # Diagonal variables are real.  Append only genuinely complex
            # variables, with a public map back to their un-conjugated index.
            self.conjugate_of = {len(entries)+j: i for j, i in enumerate(
                i for i, v in enumerate(entries) if v.row != v.column)}
            entries += [AngularVariable(entries[i].row, entries[i].column,
                                        not entries[i].conjugate)
                        for i in self.conjugate_of.values()]
        else:
            self.conjugate_of = {}
        self.variables = tuple(entries)
        self.eps, self.lower, self.upper = epsilon, lower, upper
        self.R, self.S, self.alpha, self.order = R, S, alpha, order
        if alpha == 0.5:
            self.Z = (np.exp(-epsilon*lower)-np.exp(-epsilon*upper))/epsilon
        else:
            self.Z = float(gamma(2*alpha)*epsilon**(-2*alpha)
                           * (gammainc(2*alpha, epsilon*upper)
                              - gammainc(2*alpha, epsilon*lower)))
        breaks = np.unique(np.r_[lower,
                                 np.arange(math.ceil(lower),
                                           math.floor(upper)+1), upper])
        x, w = leggauss(order)
        half = (breaks[1:]-breaks[:-1])[:, None]/2
        mid = (breaks[1:]+breaks[:-1])[:, None]/2
        self.p = (mid+half*x).ravel()
        self.weights = (half*w).ravel()*self.p**(2*alpha-1)
        self.weights *= np.exp(-epsilon*self.p)/self.Z
        g, harmonics = [], []
        for v in self.variables:
            n, k = v.row+1, v.column+1
            amplitude = (-2*(-1)**n*self.Z*1j**(n-k)*R**n*S**(1-k)
                         * self.p**(1-2*alpha)
                         * jv(n, 2*self.p*R)*jv(1-k, 2*self.p*S))
            harmonic = k-n
            if v.conjugate:
                amplitude, harmonic = amplitude.conj(), -harmonic
            # Equal parity implies that the phase coefficient is real.
            if np.max(abs(amplitude.imag), initial=0) > 1e-11:
                raise ArithmeticError("Unexpected imaginary radial amplitude")
            g.append(amplitude.real)
            harmonics.append(harmonic)
        self.g = np.asarray(g)
        self.harmonics = np.asarray(harmonics, dtype=int)
        self.cache = {}

    def moment_counts(self, counts):
        """E[prod_i g_i**counts_i], including exact angular selection."""
        key = tuple(int(n) for n in counts)
        if len(key) != len(self.variables) or any(n < 0 for n in key):
            raise ValueError("One nonnegative count per public variable required")
        if key in self.cache:
            return self.cache[key]
        if not any(key):
            return 1.0
        if int(np.dot(key, self.harmonics)):
            result = 0.0
        else:
            integrand = np.ones_like(self.p)
            for i, n in enumerate(key):
                if n:
                    integrand *= self.g[i]**n
            result = float(integrand @ self.weights)
        self.cache[key] = result
        return result

    def moment(self, types):
        """Types-based adapter used by the legacy partition implementation."""
        return self.moment_counts(np.bincount(types,
                                              minlength=len(self.variables)))


def _partitions(items):
    if not items:
        yield []
        return
    for parts in _partitions(items[1:]):
        yield [(items[0],)]+parts
        for i, block in enumerate(parts):
            yield parts[:i]+[(items[0],)+block]+parts[i+1:]


class AngularModeMoments(AngularMomentProvider):
    """Grade-3-ready exact empirical products at arbitrary R,S.

    Default variables are the eight equal-parity W=4 entries in row-major
    order.  The set-partition adapter is suitable through degree eight.
    Use the separate multiset recurrence for higher product degrees.
    """
    def __init__(self, eps=.02, lower=.001, upper=400., order=28,
                 R=1., S=.5, alpha=.5, variables=None, mode_count=4,
                 append_conjugates=False):
        if variables is None:
            variables = tuple((i, j) for i in range(mode_count)
                              for j in range(mode_count) if (i-j) % 2 == 0)
        super().__init__(variables, epsilon=eps, lower=lower, upper=upper,
                         order=order, R=R, S=S, alpha=alpha,
                         append_conjugates=append_conjugates)
        self.descriptors = self.variables
        self.variables = tuple((v.row, v.column) for v in self.descriptors)
        self.partition_cache, self.product_cache = {}, {}

    def empirical_product(self, exponents, L):
        key = (tuple(int(e) for e in exponents), int(L))
        if key in self.product_cache:
            return self.product_cache[key]
        if L < 1 or key[1] != L or len(key[0]) != len(self.variables):
            raise ValueError("Positive integer width and one count per variable required")
        if any(e < 0 for e in key[0]):
            raise ValueError("Exponents must be nonnegative")
        types = tuple(i for i, e in enumerate(key[0]) for _ in range(e))
        r = len(types)
        if not r:
            return 1.0
        if r not in self.partition_cache:
            self.partition_cache[r] = list(_partitions(tuple(range(r))))
        total = 0.0
        for part in self.partition_cache[r]:
            b = len(part)
            if b > L:
                continue
            factor = math.prod(range(L-b+1, L+1))/L**r
            for block in part:
                factor *= self.moment(tuple(types[i] for i in block))
                if factor == 0:
                    break
            total += factor
        self.product_cache[key] = total
        return total


def validate():
    """Independent finite-window scalar quadratures and conjugate checks."""
    from scipy.integrate import quad
    variables = tuple((i, j) for i in range(4) for j in range(4)
                      if (i-j) % 2 == 0)
    common = dict(epsilon=.02, lower=.001, upper=400., R=1., S=.3,
                  alpha=.5, append_conjugates=True)
    a = AngularMomentProvider(variables, order=16, **common)
    b = AngularMomentProvider(variables, order=24, **common)
    assert len(a.variables) == 12
    assert a.moment([1]) == 0
    assert a.moment([]) == 1
    checks = []
    for counts in [np.eye(12, dtype=int)[0],
                   np.eye(12, dtype=int)[1]+np.eye(12, dtype=int)[8],
                   2*np.eye(12, dtype=int)[2],
                   4*np.eye(12, dtype=int)[0]]:
        types = np.repeat(np.arange(12), counts)
        high = b.moment(types)
        def radial(p):
            product = 1.0
            for i in types:
                v = b.variables[i]
                n, k = v.row+1, v.column+1
                product *= float((-2*(-1)**n*b.Z*1j**(n-k)
                                  * common['R']**n*common['S']**(1-k)
                                  * jv(n, 2*p*common['R'])
                                  * jv(1-k, 2*p*common['S'])).real)
            return product*np.exp(-common['epsilon']*p)/b.Z
        exact = (quad(radial, common['lower'], common['upper'],
                      epsabs=1e-8, epsrel=2e-10, limit=5000)[0]
                 if np.dot(counts, b.harmonics) == 0 else 0.)
        scale = max(1.0, abs(exact))
        refined = abs(a.moment(types)-high)/scale
        independent = abs(high-exact)/scale
        assert refined < 1e-10 and independent < 1e-8
        checks.append(dict(counts=counts.tolist(), value=high,
                           relative_refinement=refined,
                           relative_independent_quad=independent))
    empirical = AngularModeMoments(eps=.02, lower=.001, upper=400,
                                   order=24, S=.3)
    e = np.zeros(8, dtype=int)
    e[0] = 2
    # Independent elementary second-moment identity; no partition replay.
    mu = empirical.moment((0,))
    L = 23
    direct = mu**2+(empirical.moment((0, 0))-mu**2)/L
    assert abs(empirical.empirical_product(e, L)-direct) < 1e-12
    return dict(status='PASS', variables=[v.__dict__ for v in b.variables],
                checks=checks,
                empirical_second_moment_check=abs(empirical.empirical_product(e, L)-direct),
                scope='One-feature moments only; exact finite-L multiset engine separate')


if __name__ == '__main__':
    import json
    from pathlib import Path
    result = validate()
    Path(__file__).with_name('ANGULAR_PROVIDER_VALIDATION.json').write_text(
        json.dumps(result, indent=2)+'\n')
    print(json.dumps(result, indent=2))
