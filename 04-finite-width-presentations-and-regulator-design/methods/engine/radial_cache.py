"""Bounded reuse of identical finite-annulus quadrature weight matrices.

The reference quadrature nodes, integrand expression and reduction order are
unchanged. Only exp(log_weight), which depends on (half-degree, power, panel
count) but not the wave's angle/radius inside that panel choice, is reused.
This is a separate optional backend; shared_coefficients.py remains frozen.
"""
from collections import OrderedDict

import numpy as np
from scipy.special import jv

from shared_coefficients import RadialEvaluator


class CachedRadialEvaluator(RadialEvaluator):
    """Reference radial evaluation with an explicit byte-bounded LRU cache."""

    def __init__(self, *args, max_cache_bytes=1024**3, **kwargs):
        if max_cache_bytes < 0:
            raise ValueError("The weight-cache byte limit must be nonnegative")
        self.max_cache_bytes = int(max_cache_bytes)
        self.weight_matrices = OrderedDict()
        self.weight_bytes = self.peak_weight_bytes = 0
        self.weight_hits = self.weight_misses = self.weight_evictions = 0
        super().__init__(*args, **kwargs)

    def _weights(self, half_degree, power, radius):
        panels = max(1, int(np.ceil((self.uv - self.ir) * radius / np.pi)))
        key = half_degree, power, panels
        p, weight = self.quadrature(radius)
        if key in self.weight_matrices:
            self.weight_hits += 1
            values = self.weight_matrices.pop(key)
            self.weight_matrices[key] = values
            return p, values
        self.weight_misses += 1
        # Keep precisely the expression and operation order of the reference.
        log_weight = (np.log(weight)[None, :] + self.log_regulator(p)[None, :]
                      + (power - 1) * np.log(p)[None, :]
                      + (half_degree - 1) * self.log_L[:, None]
                      - 2 * (half_degree - 1) * self.alphas[:, None] * np.log(p[None, :] / self.p0))
        values = np.exp(log_weight)
        if values.nbytes <= self.max_cache_bytes:
            while self.weight_matrices and self.weight_bytes + values.nbytes > self.max_cache_bytes:
                _, old = self.weight_matrices.popitem(last=False)
                self.weight_bytes -= old.nbytes
                self.weight_evictions += 1
            self.weight_matrices[key] = values
            self.weight_bytes += values.nbytes
            self.peak_weight_bytes = max(self.peak_weight_bytes, self.weight_bytes)
        return p, values

    def radial(self, symbol):
        if symbol not in self.radials:
            half_degree, power, wave = symbol
            z = sum(value * point for value, point in zip(wave, self.positions))
            radius = abs(z)
            if radius == 0 and power:
                answer = np.zeros(len(self.alphas), dtype=np.clongdouble)
                absolute = np.zeros(len(self.alphas), dtype=np.longdouble)
            else:
                p, weight = self._weights(half_degree, power, radius)
                bessel = jv(power, np.asarray(2 * radius * p, dtype=float)).astype(np.longdouble)
                angle = np.clongdouble(np.exp(-1j * power * np.angle(z))) if radius else np.clongdouble(1)
                integrand = weight * bessel[None, :]
                answer = np.sum(integrand, axis=1) * angle
                absolute = np.sum(abs(integrand), axis=1)
            self.radials[symbol] = answer
            self.radial_absolute[symbol] = absolute
        return self.radials[symbol]

    def cache_info(self):
        """Return measured cache use; these are resource diagnostics, not errors."""
        return {
            "max_cache_bytes": self.max_cache_bytes,
            "retained_weight_bytes": self.weight_bytes,
            "peak_weight_bytes": self.peak_weight_bytes,
            "weight_hits": self.weight_hits,
            "weight_misses": self.weight_misses,
            "weight_evictions": self.weight_evictions,
            "scope": "Identical finite quadrature weights reused; no node, regulator or reduction-order change",
        }
