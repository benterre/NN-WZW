"""Independent SU(2) neural output maps and CPU microbenchmarks.

Coordinates obey X = i u_a sigma_a, so r^2 = -tr(X^2)/2 = |u|^2.
For coefficients in the normalized generators used by nn_wzw_direct, r is
half the Euclidean coefficient norm.  All maps below accept X itself, avoiding
any convention-dependent rescaling of the group's generator basis.

The quaternion expression is exactly exp(X), with its exact differential.
The Cayley expression is another output map.  Interpolating its coordinates
linearly on a mesh generally gives a different field between nodes.  Agreement
of node matrices does not establish equality of two finite-element actions.

The stereographic quaternion q=((1-r^2), 2u)/(1+r^2) has metric
ds^2 = 4 du.du/(1+r^2)^2.  Its volume density is therefore 8/(1+r^2)^3.
Dividing by the unit three-sphere volume 2*pi^2 gives normalized SU(2) Haar
density 4/pi^2 * (1+r^2)^(-3), with respect to d^3u.  This geometric density
does not supply any WZW correlation function or central charge.
"""

from __future__ import annotations

import platform
import time
from typing import Callable

import numpy as np


PAULI_ANTIHERMITIAN = np.array([
    [[0, 1j], [1j, 0]], [[0, 1], [-1, 0]], [[1j, 0], [0, -1j]],
], dtype=np.complex128)
PAULI_ANTIHERMITIAN.setflags(write=False)
_IDENTITY = np.eye(2, dtype=np.complex128)


def su2_algebra(coordinates: np.ndarray) -> np.ndarray:
    """Convert real (...,3) coordinates u into X=i*u.sigma."""
    raw = np.asarray(coordinates)
    if np.iscomplexobj(raw) and np.any(raw.imag != 0):
        raise ValueError("SU(2) coordinates must be real")
    value = np.asarray(raw.real, dtype=float)
    if value.ndim < 1 or value.shape[-1] != 3 or not np.isfinite(value).all():
        raise ValueError("finite coordinates with shape (...,3) required")
    return np.einsum("...a,aij->...ij", value, PAULI_ANTIHERMITIAN)


def _algebra(value: np.ndarray) -> np.ndarray:
    x = np.asarray(value, dtype=np.complex128)
    if x.ndim < 2 or x.shape[-2:] != (2, 2) or not np.isfinite(x).all():
        raise ValueError("finite algebra matrices with shape (...,2,2) required")
    scale = np.maximum(1.0, np.max(np.abs(x), axis=(-2, -1)))
    hermitian_error = np.max(np.abs(x + x.swapaxes(-1, -2).conj()), axis=(-2, -1))
    trace_error = np.abs(np.trace(x, axis1=-2, axis2=-1))
    if np.any(hermitian_error > 1e-12 * scale) or np.any(trace_error > 1e-12 * scale):
        raise ValueError("matrices must be anti-Hermitian and traceless")
    return x


def _radius_squared(x: np.ndarray) -> np.ndarray:
    result = 0.5 * np.einsum("...ij,...ij->...", x.conj(), x).real
    if not np.isfinite(result).all():
        raise ValueError("algebra coordinates exceed the floating-point range")
    return result


def _derivative_data(x: np.ndarray, dx: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    x = _algebra(x)
    dx = _algebra(dx)
    if dx.ndim != x.ndim + 1 or dx.shape[:-3] != x.shape[:-2]:
        raise ValueError("dx must have shape (...,D,2,2) for x of shape (...,2,2)")
    # h = u.du = r dr, evaluated without dividing by r at the origin.
    h = 0.5 * np.einsum("...ij,...dij->...d", x.conj(), dx).real
    return x, dx, h


def exp_eigh(x: np.ndarray) -> np.ndarray:
    """Batched Hermitian eigendecomposition reference for exp(X), using NumPy."""
    x = _algebra(x)
    eigenvalues, vectors = np.linalg.eigh(-1j * x)
    return (vectors * np.exp(1j * eigenvalues)[..., None, :]) @ vectors.swapaxes(-1, -2).conj()


def exp_quaternion(x: np.ndarray) -> np.ndarray:
    """Exact SU(2) exponential cos(r) I + sinc(r/pi) X; regular at X=0."""
    x = _algebra(x)
    radius = np.sqrt(_radius_squared(x))
    return np.cos(radius)[..., None, None] * _IDENTITY + np.sinc(radius / np.pi)[..., None, None] * x


def exp_quaternion_derivative(x: np.ndarray, dx: np.ndarray) -> np.ndarray:
    """Exact d exp(X) in D directions; returns shape (...,D,2,2)."""
    x, dx, h = _derivative_data(x, dx)
    r2 = _radius_squared(x)
    radius = np.sqrt(r2)
    sinc = np.sinc(radius / np.pi)
    coefficient = np.empty_like(radius)
    small = radius < 1e-3
    coefficient[small] = -1 / 3 + r2[small] / 30 - r2[small]**2 / 840 + r2[small]**3 / 45360
    np.divide(radius * np.cos(radius) - np.sin(radius), radius**3,
              out=coefficient, where=~small)
    return (sinc[..., None, None, None] * dx
            - (sinc[..., None] * h)[..., None, None] * _IDENTITY
            + (coefficient[..., None] * h)[..., None, None] * x[..., None, :, :])


def cayley_output(x: np.ndarray) -> np.ndarray:
    """(I+X)(I-X)^(-1), evaluated as an analytic SU(2) quaternion.

    This chart covers SU(2) except the matrix -I, which lies at |u|=infinity.
    """
    x = _algebra(x)
    r2 = _radius_squared(x)
    denominator = 1 + r2
    return ((1 - r2)[..., None, None] * _IDENTITY + 2 * x) / denominator[..., None, None]


def cayley_derivative(x: np.ndarray, dx: np.ndarray) -> np.ndarray:
    """Exact derivative of the Cayley output in D algebra directions."""
    x, dx, h = _derivative_data(x, dx)
    r2 = _radius_squared(x)
    output = ((1 - r2)[..., None, None] * _IDENTITY + 2 * x) / (1 + r2)[..., None, None]
    return (2 * dx - 2 * h[..., None, None] * (_IDENTITY + output)[..., None, :, :]) / (1 + r2)[..., None, None, None]


def cayley_to_exp_algebra(x: np.ndarray, dx: np.ndarray | None = None):
    """Pointwise Y=(2 atan(r)/r)X, so exp(Y)=Cayley(X).

    If dx is supplied, also return dY for a pointwise derivative comparison.
    This conversion must be applied throughout a field, not just at mesh nodes,
    to preserve its continuum derivatives and action.
    """
    x = _algebra(x)
    r2 = _radius_squared(x)
    radius = np.sqrt(r2)
    factor = np.full_like(radius, 2.0)
    np.divide(2 * np.arctan(radius), radius, out=factor, where=radius != 0)
    y = factor[..., None, None] * x
    if dx is None:
        return y
    x, dx, h = _derivative_data(x, dx)
    coefficient = np.empty_like(radius)
    small = radius < 1e-3
    coefficient[small] = -4 / 3 + 8 * r2[small] / 5 - 12 * r2[small]**2 / 7 + 16 * r2[small]**3 / 9
    np.divide(2 * radius / (1 + r2) - 2 * np.arctan(radius), radius**3,
              out=coefficient, where=~small)
    dy = factor[..., None, None, None] * dx + (coefficient[..., None] * h)[..., None, None] * x[..., None, :, :]
    return y, dy


def cayley_log_haar_density(x: np.ndarray, normalized: bool = True) -> np.ndarray:
    """Log node Haar density with respect to d^3u, X=i*u.sigma.

    Constants must be transformed if a different coefficient convention is
    used.  They cancel from normalized correlators, but not partition functions.
    """
    x = _algebra(x)
    constant = np.log(4 / np.pi**2) if normalized else 0.0
    return constant - 3 * np.log1p(_radius_squared(x))


def cayley_haar_integral(radial_order: int = 64, radius: float = np.inf) -> float:
    """Numerically integrate normalized Haar density on the radius-R ball.

    Substitute r=tan(t) to integrate the infinite chart on a finite interval.
    """
    if isinstance(radial_order, bool) or not isinstance(radial_order, (int, np.integer)) or radial_order < 1:
        raise ValueError("radial_order must be a positive integer")
    if np.isnan(radius) or radius < 0:
        raise ValueError("radius must be nonnegative")
    nodes, weights = np.polynomial.legendre.leggauss(radial_order)
    upper = np.arctan(radius)
    angle = (nodes + 1) * upper / 2
    integrand = 16 / np.pi * np.sin(angle)**2 * np.cos(angle)**2
    return float(upper / 2 * np.dot(weights, integrand))


def _metric_singular_values(derivative: np.ndarray) -> np.ndarray:
    # The SU(2) matrix Frobenius metric divided by two is the unit S^3 metric.
    gram = 0.5 * np.einsum("...aij,...bij->...ab", derivative.conj(), derivative).real
    return np.sqrt(np.maximum(np.linalg.eigvalsh(gram), 0))


def _median_seconds(function: Callable[[], np.ndarray], repeats: int) -> float:
    for _ in range(3):
        function()
    elapsed = []
    for _ in range(repeats):
        start = time.perf_counter()
        function()
        elapsed.append(time.perf_counter() - start)
    return float(np.median(elapsed))


def run_representation_benchmark(batch_size: int = 4096, repeats: int = 7,
                                 seed: int = 20260909) -> dict:
    """Return JSON-serializable map accuracy, geometry and warmed CPU timings.

    Timings include identical input-validation contracts.  All kernels use
    NumPy complex128 on CPU, and speed ratios are local measurements.  Cayley
    timings concern a different coordinate map, not the same operation as exp.
    """
    for value in (batch_size, repeats):
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 1:
            raise ValueError("batch_size and repeats must be positive integers")
    rng = np.random.default_rng(seed)
    x = su2_algebra(rng.normal(scale=0.7, size=(batch_size, 3)))
    reference = exp_eigh(x)
    quaternion = exp_quaternion(x)
    cayley = cayley_output(x)
    equivalent = exp_quaternion(cayley_to_exp_algebra(x))
    errors = {
        "exp_quaternion_vs_eigh_max_abs": float(np.max(np.abs(quaternion - reference))),
        "cayley_vs_pointwise_log_exp_max_abs": float(np.max(np.abs(cayley - equivalent))),
    }
    for label, output in (("exponential", quaternion), ("cayley", cayley)):
        errors[label + "_unitarity_max_abs"] = float(np.max(np.abs(output.swapaxes(-1, -2).conj() @ output - _IDENTITY)))
        errors[label + "_determinant_max_abs"] = float(np.max(np.abs(np.linalg.det(output) - 1)))
    probe = x[:min(batch_size, 32)]
    dx = np.broadcast_to(PAULI_ANTIHERMITIAN, probe.shape[:-2] + (3, 2, 2))
    step = 1e-6
    for label, output, derivative in (("exponential", exp_quaternion, exp_quaternion_derivative),
                                       ("cayley", cayley_output, cayley_derivative)):
        finite_difference = np.stack([(output(probe + step * direction) - output(probe - step * direction)) / (2 * step)
                                      for direction in PAULI_ANTIHERMITIAN], axis=-3)
        errors[label + "_derivative_finite_difference_max_abs"] = float(np.max(np.abs(derivative(probe, dx) - finite_difference)))
    y, dy = cayley_to_exp_algebra(probe, dx)
    errors["cayley_derivative_chain_rule_max_abs"] = float(np.max(np.abs(cayley_derivative(probe, dx) - exp_quaternion_derivative(y, dy))))
    timings = {
        "numpy_eigh_exponential": _median_seconds(lambda: exp_eigh(x), repeats),
        "analytic_quaternion_exponential": _median_seconds(lambda: exp_quaternion(x), repeats),
        "analytic_cayley_output": _median_seconds(lambda: cayley_output(x), repeats),
    }
    condition = []
    for angle in (0.0, 1.0, np.pi - 1e-2, np.pi - 1e-4):
        exp_x = su2_algebra(np.array([angle, 0, 0]))
        cayley_x = su2_algebra(np.array([np.tan(angle / 2), 0, 0]))
        exp_sv = _metric_singular_values(exp_quaternion_derivative(exp_x, PAULI_ANTIHERMITIAN))
        cayley_sv = _metric_singular_values(cayley_derivative(cayley_x, PAULI_ANTIHERMITIAN))
        condition.append({"group_angle": float(angle), "cayley_coordinate_radius": float(np.tan(angle / 2)),
                          "exp_differential_singular_values": exp_sv.tolist(),
                          "cayley_differential_singular_values": cayley_sv.tolist(),
                          "exp_condition_number": float(exp_sv[-1] / exp_sv[0]),
                          "cayley_condition_number": float(cayley_sv[-1] / cayley_sv[0])})
    return {
        "device": "cpu", "dtype": "complex128", "numpy_version": np.__version__,
        "python_version": platform.python_version(), "batch_size": int(batch_size),
        "repeats": int(repeats), "warmup_calls_per_kernel": 3, "seed": int(seed),
        "errors": errors, "median_seconds": timings,
        "quaternion_speedup_over_eigh": timings["numpy_eigh_exponential"] / timings["analytic_quaternion_exponential"],
        "haar_integral_full_chart": cayley_haar_integral(),
        "haar_integral_unit_ball": cayley_haar_integral(radius=1.0),
        "chart_conditioning": condition,
        "interpretation": {
            "quaternion": "Exact SU(2) exponential and derivative; a replacement kernel with identical coordinates.",
            "cayley": "Rational almost-everywhere chart with isotropic differential, unbounded coordinates and algebraic Haar tails.",
            "near_minus_identity": "The exponential loses angular resolution; the Cayley inverse requires large coordinates despite isotropy.",
            "finite_element_equivalence": False,
            "product_exponentials": "Not implemented; redundant factors require a separately derived many-to-one measure.",
            "wzw_correlators_computed": False,
        },
    }


if __name__ == "__main__":
    import json
    print(json.dumps(run_representation_benchmark(), indent=2, allow_nan=False))
