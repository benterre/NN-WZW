"""Positive annulus laws and finite radial integrals for the neural fields.

Only the momentum radius is integrated numerically.  The moment engine uses
the exact uniform-angle Bessel identity before calling this module.  All
endpoints are retained; a large annulus is never silently made infinite.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property, lru_cache
import math

import numpy as np
from scipy.optimize import brentq
from scipy.special import jv, logsumexp


REGULATORS = ("exponential", "smooth-ir", "symmetric")


@lru_cache(maxsize=256)
def _radial_rule(ir: float, uv: float, order: int, radius: float):
    """Composite Gauss--Legendre nodes, resolving scales and oscillations.

    Logarithmic panels resolve the infrared endpoint and powers of momentum.
    Additional linear panels contain at most two Bessel oscillations.  Their
    union is inexpensive for the bounded annuli used in this exploration.
    """
    log_panels = max(1, math.ceil(math.log(uv / ir) / 0.4))
    boundaries = np.geomspace(ir, uv, log_panels + 1)
    if radius > 0:
        oscillation_panels = max(1, math.ceil((uv - ir) * radius / (2 * math.pi)))
        if oscillation_panels > 200_000:
            raise ValueError(
                "The requested radial integral needs more than 200000 panels; "
                "reduce the annulus/separation or use a dedicated asymptotic method."
            )
        boundaries = np.unique(
            np.concatenate((boundaries, np.linspace(ir, uv, oscillation_panels + 1)))
        )
    nodes, weights = np.polynomial.legendre.leggauss(order)
    centres = (boundaries[1:] + boundaries[:-1]) / 2
    half_widths = np.diff(boundaries) / 2
    momentum = (centres[:, None] + half_widths[:, None] * nodes).ravel()
    integration_weights = (half_widths[:, None] * weights).ravel()
    momentum.setflags(write=False)
    integration_weights.setflags(write=False)
    return momentum, integration_weights


@lru_cache(maxsize=512)
def _bessel_rule(ir: float, uv: float, order: int, radius: float, harmonic: int):
    momentum, weights = _radial_rule(ir, uv, order, radius)
    values = jv(harmonic, 2 * radius * momentum)
    values.setflags(write=False)
    return momentum, weights, values


@dataclass(frozen=True)
class SpectralLaw:
    """The area law ``p(W) = R(k) k**(2*alpha-2) / Z``.

    ``ir`` and ``uv`` are strictly positive momentum radii.  ``epsilon`` is
    the regulator parameter, not a fitted Bessel-variable damping.  ``Z`` is
    the area normalizer and ``L=Z/(2*pi)`` its radial counterpart.  Every
    regulator has the undamped finite-annulus limit at ``epsilon=0``.
    """

    alpha: float
    epsilon: float
    ir: float
    uv: float
    regulator: str = "smooth-ir"
    order: int = 24

    def __post_init__(self):
        for name in ("alpha", "epsilon", "ir", "uv"):
            if not math.isfinite(getattr(self, name)):
                raise ValueError(f"{name} must be finite.")
        if not 0 < self.ir < self.uv:
            raise ValueError("Require 0 < ir < uv.")
        if self.epsilon < 0:
            raise ValueError("epsilon must be nonnegative.")
        if self.regulator not in REGULATORS:
            raise ValueError(f"Unknown regulator {self.regulator!r}; choose {REGULATORS}.")
        if self.order < 8:
            raise ValueError("Quadrature order must be at least eight.")

    def log_regulator(self, momentum):
        """Log R, using stable ``expm1`` for the smooth infrared factor."""
        momentum = np.asarray(momentum, dtype=float)
        if self.epsilon == 0:
            return np.zeros_like(momentum)
        answer = -self.epsilon * momentum
        if self.regulator == "smooth-ir":
            answer = answer + np.log(-np.expm1(-momentum / self.epsilon))
        elif self.regulator == "symmetric":
            answer = answer - self.epsilon / momentum
        return answer

    def regulator_values(self, momentum):
        return np.exp(self.log_regulator(momentum))

    def regulator_derivative(self, momentum):
        """Analytic R'(k), used only in exact finite-endpoint integration by parts."""
        momentum = np.asarray(momentum, dtype=float)
        if self.epsilon == 0:
            return np.zeros_like(momentum)
        logarithmic_derivative = np.full_like(momentum, -self.epsilon)
        if self.regulator == "smooth-ir":
            x = momentum / self.epsilon
            correction = np.zeros_like(momentum)
            active = x < 700
            correction[active] = 1 / (self.epsilon * np.expm1(x[active]))
            logarithmic_derivative += correction
        elif self.regulator == "symmetric":
            logarithmic_derivative += self.epsilon / momentum**2
        return self.regulator_values(momentum) * logarithmic_derivative

    @cached_property
    def log_L(self) -> float:
        """Compute the finite normalizer with a positive, scaled integral."""
        momentum, weights = _radial_rule(self.ir, self.uv, max(self.order, 32), 0.0)
        logarithms = (
            np.log(weights)
            + (2 * self.alpha - 1) * np.log(momentum)
            + self.log_regulator(momentum)
        )
        return float(logsumexp(logarithms))

    @cached_property
    def L(self) -> float:
        if self.log_L > math.log(np.finfo(float).max):
            raise ValueError("The annulus normalizer exceeds float64 range.")
        return math.exp(self.log_L)

    @property
    def Z(self) -> float:
        return 2 * math.pi * self.L

    @property
    def normalization(self) -> float:
        """Alias used by sampling and result metadata: the area normalizer."""
        return self.Z

    @lru_cache(maxsize=32_768)
    def radial_integral(self, power: float, order_n: int, argument_radius: float) -> float:
        """Return ``integral_ir^uv R(k) k**power J_n(2*r*k) dk``.

        The caller supplies the actual momentum power.  This avoids any
        ambiguity between the generalized-I delta and twice-delta notation.
        Log scaling controls large compensating powers without dropping tails.
        """
        if order_n < 0 or int(order_n) != order_n:
            raise ValueError("The angular harmonic must be a nonnegative integer.")
        radius = float(abs(argument_radius))
        if radius == 0 and order_n > 0:
            return 0.0
        # Direct summation of k^3 J_4 over a very wide annulus loses digits:
        # its large oscillatory pieces cancel to an O(1) answer.  The finite
        # Bessel derivative identity moves those powers into endpoint terms
        # and lower-power residual integrals.  No annulus tail is discarded.
        if power == order_n - 1 and 1 <= order_n <= 4 and 2 * radius * self.uv >= 40:
            if self.regulator == "smooth-ir" and self.epsilon > 0:
                return self._bessel_integration_by_parts(power, order_n, radius, self.epsilon) - self._bessel_integration_by_parts(
                    power, order_n, radius, self.epsilon + 1 / self.epsilon
                )
            if self.regulator == "symmetric" and self.epsilon > 0:
                return self._bessel_integration_by_parts(power, order_n, radius, None)
            return self._bessel_integration_by_parts(power, order_n, radius, self.epsilon)
        return self._direct_radial_integral(power, order_n, radius)

    def _direct_radial_integral(self, power, order_n, radius, damping=None):
        """Composite finite quadrature, optionally for a single exponential."""
        momentum, weights, bessel = _bessel_rule(
            self.ir, self.uv, self.order, radius, int(order_n)
        )
        log_regulator = self.log_regulator(momentum) if damping is None else -damping * momentum
        logarithms = power * np.log(momentum) + log_regulator
        shift = float(np.max(logarithms))
        reduced = float(np.dot(weights * np.exp(logarithms - shift), bessel))
        if reduced == 0:
            return 0.0
        log_absolute = shift + math.log(abs(reduced))
        if log_absolute > math.log(np.finfo(float).max):
            raise ValueError("A requested radial moment exceeds float64 range.")
        return math.copysign(math.exp(log_absolute), reduced)

    def _bessel_integration_by_parts(self, power, order_n, radius, damping):
        """An exact recurrence with all IR/UV boundary terms retained.

        For b=2r, d[k^p J_(nu+1)(bk)]/dk is
        b k^p J_nu(bk) + (p-nu-1) k^(p-1) J_(nu+1)(bk).
        After multiplying by R and integrating, -R' supplies the remaining
        terms.  An exponential has -R'=epsilon R.  The symmetric regulator
        has -R'=(epsilon-epsilon/k^2)R.  The smooth infrared regulator is
        evaluated as its exact difference of two exponential integrals.
        """
        b = 2 * radius
        current = {float(power): 1.0}
        boundary_terms = []
        for step in range(int(order_n)):
            nu = order_n + step
            next_terms = {}
            for exponent, coefficient in current.items():
                if damping is None:
                    log_ir = float(self.log_regulator(self.ir))
                    log_uv = float(self.log_regulator(self.uv))
                    rate = self.epsilon
                else:
                    log_ir, log_uv = -damping * self.ir, -damping * self.uv
                    rate = damping
                upper = math.exp(log_uv + exponent * math.log(self.uv)) * jv(nu + 1, b * self.uv)
                lower = math.exp(log_ir + exponent * math.log(self.ir)) * jv(nu + 1, b * self.ir)
                boundary_terms.append(coefficient * (upper - lower) / b)
                next_terms[exponent] = next_terms.get(exponent, 0.0) + coefficient * rate / b
                next_terms[exponent - 1] = next_terms.get(exponent - 1, 0.0) + coefficient * (nu + 1 - exponent) / b
                if damping is None:
                    next_terms[exponent - 2] = next_terms.get(exponent - 2, 0.0) - coefficient * self.epsilon / b
            current = {exponent: coefficient for exponent, coefficient in next_terms.items() if coefficient != 0}
        residual_terms = [
            coefficient * self._direct_radial_integral(exponent, 2 * order_n, radius, damping)
            for exponent, coefficient in current.items()
        ]
        return math.fsum(boundary_terms + residual_terms)

    def generalized_I(self, nu: int, delta: float, scale: float) -> float:
        """The user-approved consistent generalized-I convention.

        I_nu^(epsilon,delta) = 2^(2 delta) Gamma(nu) Gamma(1+delta)
        / Gamma(nu-delta) times integral R(x/scale) x^(nu-1-2delta)
        J_nu(x) dx, with finite endpoints x=scale*k.

        The moment engine evaluates raw radial integrals directly.  This
        convenience interface is intended for reproducing the notes, where
        the gamma prefactor is finite and the definition is meaningful.
        """
        from scipy.special import gamma

        if nu <= 0 or scale <= 0:
            raise ValueError("Require positive nu and scale for generalized I.")
        prefactor = 2.0 ** (2 * delta) * gamma(nu) * gamma(1 + delta) / gamma(nu - delta)
        if not np.isfinite(prefactor):
            raise ValueError("Generalized-I gamma prefactor is singular here; use the raw integral.")
        return float(
            prefactor
            * scale ** (nu - 2 * delta)
            * self.radial_integral(nu - 1 - 2 * delta, nu, scale / 2)
        )

    def _log_radius_density(self, log_radius):
        radius = np.exp(log_radius)
        return 2 * self.alpha * np.asarray(log_radius) + self.log_regulator(radius)

    def _log_radius_derivative(self, log_radius: float) -> float:
        radius = math.exp(log_radius)
        result = 2 * self.alpha
        if self.epsilon == 0:
            return result
        result -= self.epsilon * radius
        if self.regulator == "smooth-ir":
            x = radius / self.epsilon
            result += x / math.expm1(x) if x < 700 else 0.0
        elif self.regulator == "symmetric":
            result += self.epsilon / radius
        return result

    @cached_property
    def _rejection_envelope(self):
        """Exact per-bin maxima of the concave log-radius density."""
        boundaries = np.linspace(math.log(self.ir), math.log(self.uv), 129)
        maxima = np.empty(128)
        for index, (left, right) in enumerate(zip(boundaries[:-1], boundaries[1:])):
            if self._log_radius_derivative(left) <= 0:
                peak = left
            elif self._log_radius_derivative(right) >= 0:
                peak = right
            else:
                peak = brentq(self._log_radius_derivative, left, right, xtol=1e-14)
            # The tiny upward rounding guard keeps this an envelope in float64.
            maxima[index] = float(self._log_radius_density(peak)) + 32 * np.finfo(float).eps * (
                1 + abs(float(self._log_radius_density(peak)))
            )
        masses = np.diff(boundaries) * np.exp(maxima - np.max(maxima))
        return boundaries, maxima, masses / np.sum(masses)

    def draw_radii(self, rng: np.random.Generator, size):
        """Draw the finite positive law by exact rejection in log momentum.

        Gaussian amplitudes and angles are drawn by the sampling layer.  This
        method does not normalize weights within a batch or interpolate a CDF.
        """
        shape = (size,) if isinstance(size, (int, np.integer)) else tuple(size)
        count = int(np.prod(shape))
        if count < 0:
            raise ValueError("size must be nonnegative.")
        if count == 0:
            return np.empty(shape)
        boundaries, maxima, probabilities = self._rejection_envelope
        result = np.empty(count)
        written = 0
        while written < count:
            batch_size = max(64, math.ceil((count - written) * 1.15))
            bins = rng.choice(len(maxima), size=batch_size, p=probabilities)
            logs = rng.uniform(boundaries[bins], boundaries[bins + 1])
            acceptance = np.exp(self._log_radius_density(logs) - maxima[bins])
            accepted = np.exp(logs[rng.random(batch_size) < acceptance])
            take = min(len(accepted), count - written)
            result[written : written + take] = accepted[:take]
            written += take
        return result.reshape(shape)

