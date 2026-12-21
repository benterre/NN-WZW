"""Optional, numerically validated reuse of integer spectral moment weights.

This mixin changes neither quadrature nodes nor an integrand. The reference
implementation remains available through ``super().factorized_weights``.
Importing this module does not enable it in the publication evaluator.
"""
from __future__ import annotations
import numpy as np


class IntegerWeightReuse:
    """Reuse exp(A) across exp((h-1)A), for integer feature-block degree h.

    The production leaf order is sorted by quadrature panel count and degree.
    Only one panel's root-weight matrix is retained in addition to the existing
    bounded weight cache. Arbitrary leaf orders are still valid. Noninteger or
    nonfinite cases fall back to the unchanged reference expression.
    """
    def factorized_weights(self, half_degree, radius):
        degree = int(half_degree)
        if degree != half_degree or degree < 1:
            return super().factorized_weights(half_degree, radius)
        panels = max(1, int(np.ceil((self.uv-self.ir)*radius/np.pi)))
        key = half_degree, panels
        p, quadrature_weight = self.quadrature(radius)
        if key in self.base_weights:
            value = self.base_weights.pop(key)
            self.base_weights[key] = value
            return p, value

        state = getattr(self, "_integer_weight_state", None)
        if state is None or state[0] != panels or degree < state[1]:
            with np.errstate(over="ignore", under="ignore", invalid="ignore"):
                root = np.exp(self.log_L[:, None]
                    -2*self.alphas[:, None]*np.log(p[None, :]/self.p0))
                initial = np.exp(np.log(quadrature_weight)+self.log_regulator(p))
                value = np.broadcast_to(initial[None, :], root.shape).copy()
            if not np.isfinite(root).all():
                self._integer_weight_state = None
                return super().factorized_weights(half_degree, radius)
            previous_degree = 1
        else:
            _, previous_degree, root, value = state
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            for _ in range(previous_degree, degree):
                value = value*root
        if not np.isfinite(value).all():
            self._integer_weight_state = None
            return super().factorized_weights(half_degree, radius)
        self._integer_weight_state = panels, degree, root, value
        if value.nbytes <= self.max_cache_bytes:
            while self.base_weights and self.base_weight_bytes+value.nbytes > self.max_cache_bytes:
                _, old = self.base_weights.popitem(last=False)
                self.base_weight_bytes -= old.nbytes
            self.base_weights[key] = value
            self.base_weight_bytes += value.nbytes
        return p, value
