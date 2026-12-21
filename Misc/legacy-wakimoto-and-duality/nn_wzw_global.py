"""Large-width random-feature benchmarks beyond local plane OPEs.

This module intentionally works at infinite width.  It benchmarks the
projected random-Fourier current kernel in the sphere KZ connection and uses
Laplacian Fourier modes on a flat torus for boson/current and twisted
beta-gamma kernels.  The analytic targets are rational KZ transport and Jacobi
theta/Kronecker functions, respectively.
"""

from __future__ import annotations

import json
import os

import matplotlib.pyplot as plt
import mpmath as mp
import numpy as np
from scipy.integrate import cumulative_trapezoid, solve_ivp
from scipy.interpolate import PchipInterpolator
from scipy.special import beta as beta_function
from scipy.special import gammainc, gammaincinv, hyp2f1, jv

from level_rank import su2_four_fundamental_kz_path

try:
    import cupy as cp
    from cupyx.scipy import special as gpu_special
    _ = cp.zeros(1)
    HAS_CUPY = True
except Exception:
    cp = np
    gpu_special = None
    HAS_CUPY = False


def _kz_connection(x, omega12, omega23, denominator, kernel):
    return 2.0 * (omega12 * kernel(x) - omega23 * kernel(1.0 - x)) / denominator


def _sample_regulated_I1(radii, feature_count, epsilon, k_min, k_max, seed):
    """Randomized-stratified large-width estimate of the plane I1 moment."""
    radii = np.asarray(radii, dtype=float)
    rng = np.random.default_rng(seed)
    offset = rng.random()
    u = (cp.arange(int(feature_count), dtype=cp.float64) + offset) / feature_count
    p_lo = gammainc(1, epsilon * k_min)
    p_hi = gammainc(1, epsilon * k_max)
    if HAS_CUPY:
        radial = gpu_special.gammaincinv(1, p_lo + u * (p_hi - p_lo)) / epsilon
    else:
        radial = gammaincinv(1, p_lo + u * (p_hi - p_lo)) / epsilon
    normalization = (p_hi - p_lo) / epsilon
    output = np.empty_like(radii)
    for index, radius in enumerate(radii):
        argument = 2 * radius * radial
        bessel = gpu_special.j1(argument) if HAS_CUPY else jv(1, argument)
        output[index] = 2.0 * radius * normalization * float(
            cp.asnumpy(cp.mean(bessel)) if HAS_CUPY else np.mean(bessel)
        )
    return output


def run_plane_kz_random_feature_benchmark(
        feature_counts=(10_000, 100_000, 1_000_000),
        epsilon=0.003, k_min=1e-4, k_max=1e4, seed=20260813):
    """Transport SU(2)_3 KZ blocks with a measured random-feature kernel.

    At fixed regulator the projected derivative kernel is I1(r)/r.  The test
    measures I1 by randomized radial features, interpolates that measurement,
    and inserts it into the null-vector/KZ connection.  Agreement with the
    rational target is then assessed as the regulator is made small compared
    with all insertion separations.
    """
    exact = su2_four_fundamental_kz_path(
        level=3, x_values=np.linspace(0.1, 0.9, 81), x0=0.08
    )
    x_values = exact["x"]
    omega12, omega23 = exact["omega12"], exact["omega23"]
    denominator = 5.0
    grid = np.linspace(0.07, 0.93, 161)
    results = []
    for run_index, count in enumerate(feature_counts):
        I1 = _sample_regulated_I1(
            grid, int(count), epsilon, k_min, k_max, seed + run_index
        )

        def kernel(radius):
            return np.interp(radius, grid, I1) / radius

        initial = np.diag(exact["x0"] ** exact["exponents"]).astype(complex)

        def equation(x, flat):
            connection = _kz_connection(
                x, omega12, omega23, denominator, kernel
            )
            return (connection @ flat.reshape(2, 2)).reshape(-1)

        solution = solve_ivp(
            equation, (exact["x0"], float(x_values[-1])), initial.reshape(-1),
            t_eval=x_values, rtol=2e-9, atol=2e-11, method="DOP853",
        )
        if not solution.success:
            raise ArithmeticError(solution.message)
        measured = solution.y.T.reshape(-1, 2, 2)
        relative = np.linalg.norm(measured - exact["blocks"], axis=(1, 2)) \
            / np.linalg.norm(exact["blocks"], axis=(1, 2))
        kernel_residual = np.maximum(
            np.abs(I1 - 1.0), 0.0
        )
        results.append({
            "feature_count": int(count), "I1": I1, "blocks": measured,
            "relative_block_error": relative,
            "max_relative_block_error": float(np.max(relative)),
            "max_kernel_regulator_plus_sampling_error": float(np.max(kernel_residual)),
        })
    return {"x": x_values, "grid": grid, "exact_blocks": exact["blocks"],
            "epsilon": epsilon, "k_min": k_min, "k_max": k_max,
            "runs": results}


def run_plane_regulator_sweep(
        epsilons=(0.01, 0.005, 0.003, 0.002, 0.001),
        feature_count=1_000_000, k_min=1e-5, k_max=3e4,
        seed=20260813):
    """Separate continuum-regulator bias from radial quadrature error."""
    epsilons = np.asarray(epsilons, dtype=float)
    errors = []
    for epsilon in epsilons:
        result = run_plane_kz_random_feature_benchmark(
            feature_counts=(int(feature_count),), epsilon=float(epsilon),
            k_min=k_min, k_max=k_max, seed=seed,
        )
        errors.append(result["runs"][0]["max_relative_block_error"])
    return {
        "epsilons": epsilons,
        "max_relative_block_error": np.asarray(errors),
        "feature_count": int(feature_count),
        "k_min": float(k_min),
        "k_max": float(k_max),
    }


def su2_one_screen_hypergeometric_block(x_values, level=3):
    """Exact one-screen, four-fundamental SU(2) KZ block."""
    x_values = np.asarray(x_values, dtype=float)
    a = 1.0 / (level + 2.0)
    prefactor = x_values ** (a / 2) * (1 - x_values) ** (a / 2)
    rows = np.vstack([
        x_values ** (-2 * a) * beta_function(-a, 1 - a)
        * hyp2f1(a, -a, 1 - 2 * a, x_values),
        -x_values ** (-2 * a) * beta_function(1 - a, -a)
        * hyp2f1(a, 1 - a, 1 - 2 * a, x_values),
        -x_values ** (1 - 2 * a) * beta_function(1 - a, 1 - a)
        * hyp2f1(1 + a, 1 - a, 2 - 2 * a, x_values),
    ]).T
    return prefactor[:, None] * rows


def _calibrate_contour(contour, exact, x_values, calibration_x=0.4):
    """Fix the one conventional contour constant at one cross-ratio only."""
    index = int(np.argmin(np.abs(np.asarray(x_values) - calibration_x)))
    source = np.asarray(contour)[index]
    target = np.asarray(exact)[index]
    # All components share one contour multiplier.  Estimating it from the
    # three components at this single x reduces quadrature imbalance without
    # using any held-out cross-ratio information.
    normalization = np.vdot(source, target) / np.vdot(source, source)
    normalized = normalization * contour
    relative = np.linalg.norm(normalized - exact, axis=1) \
        / np.linalg.norm(exact, axis=1)
    heldout = np.ones(len(x_values), dtype=bool)
    heldout[index] = False
    return normalization, normalized, relative, index, heldout


def _pochhammer_one_screen(x, level=3, radius_fraction=0.07,
                           chiral_kernel=None, chiral_primitive=None):
    """Branch-transported Wakimoto screening integral around 0 and x.

    The contour is the commutator of counter-clockwise loops about 0 and x.
    Logarithms are evolved by d log(t-z_i)=dt/(t-z_i), so no principal-branch
    resets occur while the contour crosses cuts.
    """
    a = 1.0 / (level + 2.0)
    radius = radius_fraction * min(x, 1 - x)
    base = x / 2 + 1j * max(0.2, x / 2)
    p0, px = 1j * radius, x + 1j * radius
    points = np.asarray([0.0, x, 1.0], dtype=complex)

    def line(first, second):
        return lambda s: (first + (second - first) * s, second - first)

    def circle(center, start, orientation):
        initial_angle = np.angle(start - center)
        return lambda s: (
            center + radius * np.exp(1j * (initial_angle + orientation * 2 * np.pi * s)),
            1j * orientation * 2 * np.pi * radius
            * np.exp(1j * (initial_angle + orientation * 2 * np.pi * s)),
        )

    def loop(center, start, orientation):
        return [line(base, start), circle(center, start, orientation), line(start, base)]

    segments = (loop(0.0, p0, 1) + loop(x, px, 1)
                + loop(0.0, p0, -1) + loop(x, px, -1))
    if chiral_kernel is None:
        chiral_kernel = lambda separation: 1.0 / separation
    if chiral_primitive is None:
        chiral_primitive = np.log
    state = np.concatenate([
        np.asarray(chiral_primitive(base - points), dtype=complex),
        np.zeros(3, dtype=complex),
    ])
    for segment in segments:
        def equation(s, current):
            t, dt = segment(s)
            kernels = chiral_kernel(t - points)
            free_field_weight = np.exp(-a * np.sum(current[:3]))
            return np.concatenate([kernels * dt, free_field_weight * kernels * dt])

        solution = solve_ivp(
            equation, (0.0, 1.0), state, rtol=2e-10, atol=2e-12,
            method="DOP853",
        )
        if not solution.success:
            raise ArithmeticError(solution.message)
        state = solution.y[:, -1]
    external = np.exp(
        (a / 2) * (chiral_primitive(x) + chiral_primitive(1 - x))
    )
    return external * state[3:]


def _branch_aware_chiral_kernel(radial_grid, I1):
    """Create K(w)=I1(|w|)/w and a canonical branch-aware path functional.

    At finite regulator K is not closed, so this is not an endpoint-only
    primitive or Gaussian covariance.  We use a radial segment from radius
    one followed by an angular arc and subsequently transport the functional
    continuously along the Pochhammer contour.  It converges to log(w) as
    I1 -> 1.
    """
    radial_grid = np.asarray(radial_grid, dtype=float)
    I1 = np.asarray(I1, dtype=float)
    order = np.argsort(radial_grid)
    radii = radial_grid[order]
    moments = I1[order]
    if radii[0] <= 0 or radii[-1] < 1.0:
        raise ValueError("radial grid must be positive and contain radius one")
    log_radii = np.log(radii)
    moment_spline = PchipInterpolator(log_radii, moments, extrapolate=False)
    integral = cumulative_trapezoid(moments, log_radii, initial=0.0)
    integral -= np.interp(0.0, log_radii, integral)
    primitive_spline = PchipInterpolator(log_radii, integral, extrapolate=False)

    def moment(radius):
        radius = np.asarray(radius, dtype=float)
        if np.any(radius < radii[0]) or np.any(radius > radii[-1]):
            raise ValueError("chiral-kernel radius lies outside interpolation grid")
        return moment_spline(np.log(radius))

    def kernel(separation):
        separation = np.asarray(separation, dtype=complex)
        return moment(np.abs(separation)) / separation

    def primitive(separation):
        separation = np.asarray(separation, dtype=complex)
        radius = np.abs(separation)
        # Canonical path: radial transport at angle zero, then an angular arc.
        return primitive_spline(np.log(radius)) \
            + 1j * moment(radius) * np.angle(separation)

    return kernel, primitive


def run_random_feature_screening_benchmark(
        x_values=None, level=3, feature_counts=(10_000, 100_000, 1_000_000),
        epsilon=1e-4, k_min=1e-6, k_max=2e5, seed=20260813,
        radial_nodes=241, radius_fraction=0.12, calibration_x=0.4):
    """Use the measured RF kernel and its transported path weight in a screen.

    A deterministic infinite-cutoff regulated kernel is evaluated alongside
    the sampled one.  This separates continuum-regulator bias from random
    spectral quadrature error without ever sampling finite network weights.
    """
    if x_values is None:
        x_values = np.linspace(0.18, 0.78, 9)
    x_values = np.asarray(x_values, dtype=float)
    exact = su2_one_screen_hypergeometric_block(x_values, level)
    radial_grid = np.unique(np.concatenate([
        np.geomspace(0.003, 1.5, int(radial_nodes)), np.asarray([1.0])
    ]))

    def integrate(moment_values):
        kernel, primitive = _branch_aware_chiral_kernel(radial_grid, moment_values)
        return np.asarray([
            _pochhammer_one_screen(
                x, level, radius_fraction=radius_fraction,
                chiral_kernel=kernel, chiral_primitive=primitive,
            )
            for x in x_values
        ])

    regulated_I1 = 1.0 - epsilon / np.sqrt(epsilon ** 2 + 4 * radial_grid ** 2)
    regulated = integrate(regulated_I1)
    (regulated_normalization, regulated_normalized, regulated_error,
     calibration_index, heldout) = _calibrate_contour(
        regulated, exact, x_values, calibration_x
    )

    runs = []
    for run_index, count in enumerate(feature_counts):
        sampled_I1 = _sample_regulated_I1(
            radial_grid, int(count), epsilon, k_min, k_max, seed + run_index
        )
        contour = integrate(sampled_I1)
        normalization, normalized, error, _, _ = _calibrate_contour(
            contour, exact, x_values, calibration_x
        )
        source = contour[calibration_index]
        target = regulated[calibration_index]
        regulated_comparison = np.vdot(source, target) / np.vdot(source, source)
        quadrature_error = np.linalg.norm(
            regulated_comparison * contour - regulated, axis=1
        ) / np.linalg.norm(regulated, axis=1)
        runs.append({
            "feature_count": int(count), "I1": sampled_I1,
            "contour": contour, "normalized_contour": normalized,
            "normalization": normalization, "relative_error": error,
            "quadrature_error": quadrature_error,
            "max_relative_error": float(np.max(error)),
            "max_heldout_relative_error": float(np.max(error[heldout])),
            "max_quadrature_error": float(np.max(quadrature_error)),
            "max_heldout_quadrature_error": float(np.max(
                quadrature_error[heldout]
            )),
        })
    return {
        "x": x_values, "exact": exact, "radial_grid": radial_grid,
        "regulated_I1": regulated_I1, "regulated_contour": regulated,
        "regulated_normalized_contour": regulated_normalized,
        "regulated_normalization": regulated_normalization,
        "regulated_relative_error": regulated_error,
        "calibration_index": calibration_index,
        "calibration_x": float(x_values[calibration_index]),
        "max_heldout_regulated_relative_error": float(np.max(
            regulated_error[heldout]
        )),
        "epsilon": float(epsilon), "k_min": float(k_min),
        "k_max": float(k_max), "radius_fraction": float(radius_fraction),
        "runs": runs,
    }


def run_screening_geometry_sweep(
        epsilons=(3e-4, 1e-4, 3e-5),
        radius_fractions=(0.04, 0.08, 0.12, 0.16, 0.20),
        x_values=(0.2, 0.4, 0.7), radial_nodes=161):
    """Measure path/contour dependence of the non-closed regulated kernel."""
    epsilons = np.asarray(epsilons, dtype=float)
    radius_fractions = np.asarray(radius_fractions, dtype=float)
    errors = np.empty((len(epsilons), len(radius_fractions)))
    for epsilon_index, epsilon in enumerate(epsilons):
        for radius_index, radius_fraction in enumerate(radius_fractions):
            result = run_random_feature_screening_benchmark(
                x_values=np.asarray(x_values), feature_counts=(),
                epsilon=float(epsilon), radial_nodes=radial_nodes,
                radius_fraction=float(radius_fraction), calibration_x=0.4,
            )
            errors[epsilon_index, radius_index] = \
                result["max_heldout_regulated_relative_error"]
    return {
        "epsilons": epsilons, "radius_fractions": radius_fractions,
        "max_heldout_relative_error": errors,
        "x": np.asarray(x_values, dtype=float),
        "radial_nodes": int(radial_nodes),
    }


def run_one_screening_contour_benchmark(x_values=None, level=3,
                                        calibration_x=0.4):
    """Compare the actual Wakimoto Pochhammer integral with hypergeometric KZ."""
    if x_values is None:
        x_values = np.linspace(0.15, 0.8, 14)
    x_values = np.asarray(x_values, dtype=float)
    exact = su2_one_screen_hypergeometric_block(x_values, level)
    contour = np.asarray([_pochhammer_one_screen(x, level) for x in x_values])
    # One x-independent contour constant is fixed at one calibration point.
    normalization, normalized, relative, calibration_index, heldout = \
        _calibrate_contour(contour, exact, x_values, calibration_x)
    highest_weight = np.abs(np.sum(normalized, axis=1)) \
        / np.linalg.norm(normalized, axis=1)
    # Finite-difference KZ residual in the 3-site weight-one sector.
    sx = np.array([[0, 1], [1, 0]], dtype=complex) / 2
    sy = np.array([[0, -1j], [1j, 0]], dtype=complex) / 2
    sz = np.array([[1, 0], [0, -1]], dtype=complex) / 2
    generators = (sx, sy, sz)
    basis_indices = np.asarray([4, 2, 1])  # |down up up>, |up down up>, |up up down>

    def local(generator, site):
        factors = [np.eye(2, dtype=complex)] * 3
        factors[site] = generator
        return np.kron(np.kron(factors[0], factors[1]), factors[2])

    locals_ = [[local(generator, site) for generator in generators] for site in range(3)]

    def omega(first, second):
        ambient = sum(locals_[first][a] @ locals_[second][a] for a in range(3))
        return ambient[np.ix_(basis_indices, basis_indices)]

    omega21, omega23 = omega(1, 0), omega(1, 2)
    # Differentiate the contour integral locally instead of differentiating
    # the sparse plotting grid; the latter masks the true integration accuracy.
    step = 2e-5
    derivative = normalization * np.asarray([
        (_pochhammer_one_screen(x + step, level)
         - _pochhammer_one_screen(x - step, level)) / (2 * step)
        for x in x_values
    ])
    rhs = np.asarray([
        2.0 / (level + 2.0) * (omega21 / x + omega23 / (x - 1)) @ vector
        for x, vector in zip(x_values, normalized)
    ])
    kz_residual = np.linalg.norm(derivative - rhs, axis=1) \
        / np.maximum(np.linalg.norm(derivative, axis=1), 1e-15)
    return {
        "x": x_values, "exact": exact, "contour": contour,
        "normalized_contour": normalized, "normalization": normalization,
        "relative_error": relative,
        "highest_weight_residual": highest_weight,
        "kz_finite_difference_residual": kz_residual,
        "calibration_index": calibration_index,
        "calibration_x": float(x_values[calibration_index]),
        "max_heldout_relative_error": float(np.max(relative[heldout])),
        "max_kz_residual": float(np.max(kz_residual)),
    }


class TorusSpectralRandomFeatures:
    """Infinite-width spectral features on C/(Z + tau Z).

    A Euclidean plane wave is replaced by a Laplace eigenmode
    exp(2 pi i (m u+n v)), where z=u+tau v.  Heat time t regulates the mode
    sum.  Nonzero scalar modes give the torus Green/current kernel; shifting
    n by a holonomy alpha removes the beta-gamma zero mode and gives the
    twisted Kronecker kernel.
    """

    def __init__(self, tau=1j, spectral_tolerance=1e-14, chunk_size=4096):
        self.tau = complex(tau)
        if self.tau.imag <= 0:
            raise ValueError("tau must lie in the upper half-plane")
        self.spectral_tolerance = float(spectral_tolerance)
        if not 0 < self.spectral_tolerance < 1:
            raise ValueError("spectral_tolerance must lie strictly between zero and one")
        self.chunk_size = int(chunk_size)
        if self.chunk_size < 1:
            raise ValueError("chunk_size must be positive")
        self._mode_cache = {}

    def coordinates(self, z):
        z = np.asarray(z, dtype=complex)
        v = z.imag / self.tau.imag
        u = z.real - self.tau.real * v
        return u, v

    @staticmethod
    def canonical_holonomy(alpha):
        """Reduce a real holonomy to [-1/2,1/2), where the kernel is unique."""
        alpha = float(alpha)
        reduced = alpha - np.floor(alpha + 0.5)
        if abs(reduced) < 1e-12:
            raise ValueError(
                "a non-integral holonomy is required to remove the ghost zero mode"
            )
        return float(reduced)

    def _spectral_modes(self, heat_time, alpha=0.0):
        """Enumerate the intrinsic heat-relevant eigenvalue ellipse.

        Modes are retained when exp(-t lambda) >= spectral_tolerance.  Unlike
        a rectangular index box, this selection is invariant under integer
        shears of the torus lattice basis and adapts to elongated tori.
        """
        heat_time = float(heat_time)
        if heat_time <= 0:
            raise ValueError("heat_time must be positive")
        alpha = float(alpha)
        key = (heat_time, alpha)
        if key in self._mode_cache:
            return self._mode_cache[key]
        tau1, tau2 = self.tau.real, self.tau.imag
        lambda_max = -np.log(self.spectral_tolerance) / heat_time
        radius = tau2 * np.sqrt(lambda_max) / (2 * np.pi)
        m_max = int(np.floor(radius / tau2))
        m_values, n_values = [], []
        for m in range(-m_max, m_max + 1):
            remaining = radius ** 2 - (m * tau2) ** 2
            if remaining < -1e-12:
                continue
            half_width = np.sqrt(max(remaining, 0.0))
            center = alpha + m * tau1
            n_min = int(np.ceil(center - half_width - 1e-12))
            n_max = int(np.floor(center + half_width + 1e-12))
            for n in range(n_min, n_max + 1):
                if alpha == 0.0 and m == 0 and n == 0:
                    continue
                m_values.append(m)
                n_values.append(n)
        m = np.asarray(m_values, dtype=float)
        n = np.asarray(n_values, dtype=float)
        momentum = n - alpha - m * self.tau
        eigenvalue = 4 * np.pi ** 2 * np.abs(momentum) ** 2 / tau2 ** 2
        keep = eigenvalue <= lambda_max * (1 + 2e-14)
        result = (m[keep], n[keep], momentum[keep], eigenvalue[keep])
        self._mode_cache[key] = result
        return result

    def mode_count(self, heat_time, alpha=0.0):
        if alpha != 0.0:
            alpha = self.canonical_holonomy(alpha)
        return int(len(self._spectral_modes(heat_time, alpha)[0]))

    def _sum_modes(self, z_values, heat_time, alpha, coefficient):
        z_values = np.asarray(z_values, dtype=complex)
        shape = z_values.shape
        u, v = self.coordinates(z_values.ravel())
        m, n, momentum, eigenvalue = self._spectral_modes(heat_time, alpha)
        weights = coefficient(momentum) * np.exp(-heat_time * eigenvalue)
        output = np.zeros(z_values.size, dtype=complex)
        for start in range(0, len(m), self.chunk_size):
            stop = min(start + self.chunk_size, len(m))
            phase = np.exp(2j * np.pi * (
                m[start:stop, None] * u[None, :]
                + (n[start:stop, None] - alpha) * v[None, :]
            ))
            output += np.sum(weights[start:stop, None] * phase, axis=0)
        return output.reshape(shape)

    def current_kernel(self, z_values, heat_time):
        output = self._sum_modes(
            z_values, heat_time, 0.0,
            lambda momentum: np.conj(momentum) / momentum,
        )
        return -np.pi * output / self.tau.imag

    def twisted_ghost_kernel(self, z_values, alpha, heat_time):
        alpha = self.canonical_holonomy(alpha)
        return self._sum_modes(
            z_values, heat_time, alpha,
            lambda momentum: -1.0 / momentum,
        )

    def theta_current_target(self, z_values):
        mp.mp.dps = 40
        q = mp.e ** (mp.pi * 1j * self.tau)

        def one(z):
            theta = lambda w: mp.jtheta(1, mp.pi * w, q)
            return complex(mp.diff(lambda w: mp.log(theta(w)), complex(z), 2)
                           + mp.pi / self.tau.imag)
        return np.asarray([one(z) for z in np.asarray(z_values).ravel()]).reshape(
            np.asarray(z_values).shape
        )

    def kronecker_target(self, z_values, alpha):
        alpha = self.canonical_holonomy(alpha)
        mp.mp.dps = 40
        q = mp.e ** (mp.pi * 1j * self.tau)
        theta = lambda w: mp.jtheta(1, mp.pi * w, q)
        theta_prime_zero = mp.diff(theta, 0)

        def one(z):
            return complex(theta_prime_zero * theta(complex(z) + alpha)
                           / (theta(complex(z)) * theta(alpha)))
        return np.asarray([one(z) for z in np.asarray(z_values).ravel()]).reshape(
            np.asarray(z_values).shape
        )


def run_torus_spectral_benchmark(
        tau=1j, alpha=0.23,
        heat_times=(0.02, 0.01, 0.005, 0.002, 0.001),
        spectral_tolerance=1e-14):
    model = TorusSpectralRandomFeatures(
        tau=tau, spectral_tolerance=spectral_tolerance
    )
    alpha = model.canonical_holonomy(alpha)
    z = np.linspace(0.12, 0.82, 48) + 0.17j
    current_target = model.theta_current_target(z)
    ghost_target = model.kronecker_target(z, alpha)
    current, ghost, current_error, ghost_error = [], [], [], []
    for heat_time in heat_times:
        ck = model.current_kernel(z, heat_time)
        gk = model.twisted_ghost_kernel(z, alpha, heat_time)
        current.append(ck)
        ghost.append(gk)
        current_error.append(np.max(np.abs(ck - current_target))
                             / np.max(np.abs(current_target)))
        ghost_error.append(np.max(np.abs(gk - ghost_target))
                           / np.max(np.abs(ghost_target)))

    # Compare against a deliberately looser intrinsic spectral cutoff to
    # measure truncation independently of the heat-regulator bias.
    coarse = TorusSpectralRandomFeatures(tau=tau, spectral_tolerance=1e-9)
    t = float(heat_times[-1])
    current_fine = current[-1]
    ghost_fine = ghost[-1]
    current_cutoff_residual = np.max(np.abs(
        coarse.current_kernel(z, t) - current_fine
    )) / np.max(np.abs(current_fine))
    ghost_cutoff_residual = np.max(np.abs(
        coarse.twisted_ghost_kernel(z, alpha, t) - ghost_fine
    )) / np.max(np.abs(ghost_fine))

    # Termwise periodicity/quasi-periodicity sanity checks at smallest t.
    current_base = model.current_kernel(z, t)
    periodic_a = np.max(np.abs(model.current_kernel(z + 1, t) - current_base))
    periodic_b = np.max(np.abs(model.current_kernel(z + tau, t) - current_base))
    ghost_base = model.twisted_ghost_kernel(z, alpha, t)
    ghost_a = np.max(np.abs(model.twisted_ghost_kernel(z + 1, alpha, t) - ghost_base))
    ghost_b = np.max(np.abs(model.twisted_ghost_kernel(z + tau, alpha, t)
                            - np.exp(-2j * np.pi * alpha) * ghost_base))
    return {
        "tau": tau, "alpha": alpha, "z": z,
        "heat_times": np.asarray(heat_times),
        "current_target": current_target, "ghost_target": ghost_target,
        "current": np.asarray(current), "ghost": np.asarray(ghost),
        "current_relative_sup_error": np.asarray(current_error),
        "ghost_relative_sup_error": np.asarray(ghost_error),
        "automorphy_residuals": np.asarray([periodic_a, periodic_b, ghost_a, ghost_b]),
        "spectral_cutoff_residuals": np.asarray([
            current_cutoff_residual, ghost_cutoff_residual
        ]),
        "current_mode_counts": np.asarray([
            model.mode_count(t_value) for t_value in heat_times
        ]),
        "ghost_mode_counts": np.asarray([
            model.mode_count(t_value, alpha) for t_value in heat_times
        ]),
        "spectral_tolerance": float(spectral_tolerance),
    }


def run_torus_geometry_benchmark(
        tori=(1j, 0.3 + 2j, 0.3 + 20j), heat_time=0.001,
        alpha=0.23, spectral_tolerance=1e-14):
    """Validate intrinsic spectral selection on non-square and sheared tori."""
    records = []
    for tau in tori:
        model = TorusSpectralRandomFeatures(
            tau=tau, spectral_tolerance=spectral_tolerance
        )
        reduced_alpha = model.canonical_holonomy(alpha)
        u = np.linspace(0.17, 0.73, 12)
        z = u + complex(tau) * 0.13
        current = model.current_kernel(z, heat_time)
        ghost = model.twisted_ghost_kernel(z, reduced_alpha, heat_time)
        current_target = model.theta_current_target(z)
        ghost_target = model.kronecker_target(z, reduced_alpha)
        records.append({
            "tau": complex(tau),
            "current_relative_sup_error": float(
                np.max(np.abs(current - current_target))
                / np.max(np.abs(current_target))
            ),
            "ghost_relative_sup_error": float(
                np.max(np.abs(ghost - ghost_target))
                / np.max(np.abs(ghost_target))
            ),
            "current_mode_count": model.mode_count(heat_time),
            "ghost_mode_count": model.mode_count(heat_time, reduced_alpha),
        })

    base_tau = 0.3 + 2j
    shifted_tau = base_tau + 10
    u = np.linspace(0.19, 0.69, 10)
    z = u + base_tau * 0.11
    base = TorusSpectralRandomFeatures(base_tau, spectral_tolerance)
    shifted = TorusSpectralRandomFeatures(shifted_tau, spectral_tolerance)
    current_base = base.current_kernel(z, heat_time)
    current_shifted = shifted.current_kernel(z, heat_time)
    ghost_base = base.twisted_ghost_kernel(z, alpha, heat_time)
    ghost_shifted = shifted.twisted_ghost_kernel(z, alpha, heat_time)
    return {
        "heat_time": float(heat_time), "alpha": float(alpha),
        "tori": np.asarray([record["tau"] for record in records]),
        "current_relative_sup_error": np.asarray([
            record["current_relative_sup_error"] for record in records
        ]),
        "ghost_relative_sup_error": np.asarray([
            record["ghost_relative_sup_error"] for record in records
        ]),
        "current_mode_count": np.asarray([
            record["current_mode_count"] for record in records
        ]),
        "ghost_mode_count": np.asarray([
            record["ghost_mode_count"] for record in records
        ]),
        "shear_current_relative_residual": float(
            np.max(np.abs(current_shifted - current_base))
            / np.max(np.abs(current_base))
        ),
        "shear_ghost_relative_residual": float(
            np.max(np.abs(ghost_shifted - ghost_base))
            / np.max(np.abs(ghost_base))
        ),
        "spectral_tolerance": float(spectral_tolerance),
    }


def save_global_benchmarks(output_root="."):
    """Run plane and torus benchmarks and save data plus publication plots."""
    plane = run_plane_kz_random_feature_benchmark()
    plane_regulator = run_plane_regulator_sweep()
    screening = run_one_screening_contour_benchmark()
    rf_screening = run_random_feature_screening_benchmark()
    screening_geometry = run_screening_geometry_sweep()
    torus = run_torus_spectral_benchmark()
    torus_geometry = run_torus_geometry_benchmark()
    data_dir = os.path.join(output_root, "data", "global_nn_wzw")
    figure_dir = os.path.join(output_root, "figures", "global_nn_wzw")
    os.makedirs(data_dir, exist_ok=True)
    os.makedirs(figure_dir, exist_ok=True)

    plane_npz = os.path.join(data_dir, "plane_kz_random_feature.npz")
    np.savez_compressed(
        plane_npz, x=plane["x"], grid=plane["grid"],
        exact_blocks=plane["exact_blocks"],
        feature_counts=np.asarray([r["feature_count"] for r in plane["runs"]]),
        measured_blocks=np.asarray([r["blocks"] for r in plane["runs"]]),
        relative_error=np.asarray([r["relative_block_error"] for r in plane["runs"]]),
        epsilon=plane["epsilon"], k_min=plane["k_min"], k_max=plane["k_max"],
        regulator_epsilons=plane_regulator["epsilons"],
        regulator_max_relative_block_error=
        plane_regulator["max_relative_block_error"],
        regulator_feature_count=plane_regulator["feature_count"],
        regulator_k_min=plane_regulator["k_min"],
        regulator_k_max=plane_regulator["k_max"],
    )
    torus_npz = os.path.join(data_dir, "torus_spectral_random_features.npz")
    np.savez_compressed(torus_npz, **{
        key: value for key, value in torus.items()
        if isinstance(value, (np.ndarray, int, float, complex))
    })
    torus_geometry_npz = os.path.join(
        data_dir, "torus_geometry_spectral_cutoff.npz"
    )
    np.savez_compressed(torus_geometry_npz, **torus_geometry)
    screening_npz = os.path.join(data_dir, "su2_3_one_screening_contour.npz")
    np.savez_compressed(screening_npz, **{
        key: value for key, value in screening.items()
        if isinstance(value, (np.ndarray, int, float, complex, np.integer))
    })
    rf_screening_npz = os.path.join(
        data_dir, "su2_3_random_feature_screening.npz"
    )
    np.savez_compressed(
        rf_screening_npz,
        x=rf_screening["x"], exact=rf_screening["exact"],
        radial_grid=rf_screening["radial_grid"],
        regulated_I1=rf_screening["regulated_I1"],
        regulated_contour=rf_screening["regulated_contour"],
        regulated_normalized_contour=
        rf_screening["regulated_normalized_contour"],
        regulated_relative_error=rf_screening["regulated_relative_error"],
        feature_counts=np.asarray([
            run["feature_count"] for run in rf_screening["runs"]
        ]),
        sampled_I1=np.asarray([run["I1"] for run in rf_screening["runs"]]),
        normalized_contours=np.asarray([
            run["normalized_contour"] for run in rf_screening["runs"]
        ]),
        relative_error=np.asarray([
            run["relative_error"] for run in rf_screening["runs"]
        ]),
        quadrature_error=np.asarray([
            run["quadrature_error"] for run in rf_screening["runs"]
        ]),
        epsilon=rf_screening["epsilon"], k_min=rf_screening["k_min"],
        k_max=rf_screening["k_max"],
        radius_fraction=rf_screening["radius_fraction"],
        calibration_index=rf_screening["calibration_index"],
        calibration_x=rf_screening["calibration_x"],
    )
    screening_geometry_npz = os.path.join(
        data_dir, "screening_chiral_completion_sensitivity.npz"
    )
    np.savez_compressed(screening_geometry_npz, **screening_geometry)

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8))
    counts = np.asarray([r["feature_count"] for r in plane["runs"]])
    max_errors = np.asarray([r["max_relative_block_error"] for r in plane["runs"]])
    axes[0].loglog(counts, max_errors, "o-", label="RF-kernel KZ transport")
    axes[0].set_xlabel("radial Fourier features")
    axes[0].set_ylabel("maximum relative block error")
    axes[0].grid(True, which="both", alpha=0.3)
    axes[0].legend()
    axes[1].loglog(
        plane_regulator["epsilons"],
        plane_regulator["max_relative_block_error"], "o-",
        label=r"$10^6$ radial features",
    )
    axes[1].invert_xaxis()
    axes[1].set_xlabel(r"radial regulator $\epsilon$")
    axes[1].set_ylabel("maximum relative block error")
    axes[1].grid(True, which="both", alpha=0.3)
    axes[1].legend()
    last = plane["runs"][-1]
    axes[2].plot(plane["x"], np.abs(plane["exact_blocks"][:, 0, 0]),
                 color="black", lw=1.5, label="exact KZ")
    axes[2].plot(plane["x"], np.abs(last["blocks"][:, 0, 0]), "--",
                 label=f"RF kernel, {last['feature_count']:.0e}")
    axes[2].set_xlabel("cross-ratio $x$")
    axes[2].set_ylabel("$|F_{00}(x)|$")
    axes[2].grid(True, alpha=0.3)
    axes[2].legend()
    fig.suptitle(r"Large-width random-feature $SU(2)_3$ null-vector/KZ benchmark")
    fig.tight_layout()
    plane_pdf = os.path.join(figure_dir, "plane_kz_random_feature.pdf")
    plane_jpg = os.path.join(figure_dir, "plane_kz_random_feature.jpg")
    fig.savefig(plane_pdf, bbox_inches="tight")
    fig.savefig(plane_jpg, dpi=300, bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    for component in range(3):
        axes[0].plot(screening["x"], screening["exact"][:, component].real,
                     lw=1.5, label=f"exact component {component + 1}")
        axes[0].plot(screening["x"],
                     screening["normalized_contour"][:, component].real,
                     "o", ms=3)
    axes[0].set_xlabel("cross-ratio $x$")
    axes[0].set_ylabel("screened block component")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=8)
    axes[1].semilogy(screening["x"], screening["relative_error"], "o-",
                     label="hypergeometric block error")
    axes[1].semilogy(
        screening["x"], screening["highest_weight_residual"], "s-",
        label="global highest-weight residual",
    )
    axes[1].set_xlabel("cross-ratio $x$")
    axes[1].set_ylabel("relative residual")
    axes[1].grid(True, which="both", alpha=0.3)
    axes[1].legend()
    fig.suptitle(r"Branch-tracked one-screen Wakimoto block for $SU(2)_3$")
    fig.tight_layout()
    screening_pdf = os.path.join(figure_dir, "su2_3_one_screening_contour.pdf")
    screening_jpg = os.path.join(figure_dir, "su2_3_one_screening_contour.jpg")
    fig.savefig(screening_pdf, bbox_inches="tight")
    fig.savefig(screening_jpg, dpi=300, bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8))
    rf_counts = np.asarray([
        run["feature_count"] for run in rf_screening["runs"]
    ])
    rf_total_errors = np.asarray([
        run["max_relative_error"] for run in rf_screening["runs"]
    ])
    rf_quadrature_errors = np.asarray([
        run["max_quadrature_error"] for run in rf_screening["runs"]
    ])
    axes[0].loglog(rf_counts, rf_total_errors, "o-", label="error vs exact block")
    axes[0].loglog(rf_counts, rf_quadrature_errors, "s-",
                   label="RF quadrature error")
    axes[0].axhline(np.max(rf_screening["regulated_relative_error"]),
                    color="black", ls=":", label="regulator bias")
    axes[0].set_xlabel("radial Fourier features")
    axes[0].set_ylabel("maximum relative block error")
    axes[0].grid(True, which="both", alpha=0.3)
    axes[0].legend(fontsize=8)
    last_rf = rf_screening["runs"][-1]
    axes[1].semilogx(rf_screening["radial_grid"],
                     rf_screening["regulated_I1"], color="black",
                     label="regulated continuum")
    axes[1].semilogx(rf_screening["radial_grid"], last_rf["I1"], "--",
                     label=f"RF, {last_rf['feature_count']:.0e}")
    axes[1].set_xlabel("separation $r$")
    axes[1].set_ylabel(r"projected moment $I_1(r)$")
    axes[1].grid(True, which="both", alpha=0.3)
    axes[1].legend(fontsize=8)
    axes[2].plot(rf_screening["x"], np.abs(rf_screening["exact"][:, 0]),
                 color="black", label="exact hypergeometric")
    axes[2].plot(rf_screening["x"],
                 np.abs(last_rf["normalized_contour"][:, 0]), "o--",
                 label=f"RF screen, {last_rf['feature_count']:.0e}")
    axes[2].set_xlabel("cross-ratio $x$")
    axes[2].set_ylabel("$|F_1(x)|$")
    axes[2].grid(True, alpha=0.3)
    axes[2].legend(fontsize=8)
    fig.suptitle(r"End-to-end random-feature Wakimoto screening for $SU(2)_3$")
    fig.tight_layout()
    rf_screening_pdf = os.path.join(
        figure_dir, "su2_3_random_feature_screening.pdf"
    )
    rf_screening_jpg = os.path.join(
        figure_dir, "su2_3_random_feature_screening.jpg"
    )
    fig.savefig(rf_screening_pdf, bbox_inches="tight")
    fig.savefig(rf_screening_jpg, dpi=300, bbox_inches="tight")
    plt.close(fig)

    fig, axis = plt.subplots(figsize=(7.2, 5.2))
    for epsilon, errors in zip(
            screening_geometry["epsilons"],
            screening_geometry["max_heldout_relative_error"]):
        axis.semilogy(
            screening_geometry["radius_fractions"], errors, "o-",
            label=rf"$\epsilon={epsilon:g}$",
        )
    axis.set_xlabel("Pochhammer loop radius / nearest separation")
    axis.set_ylabel("maximum held-out block error")
    axis.grid(True, which="both", alpha=0.3)
    axis.legend()
    axis.set_title("Finite-regulator path dependence of the chiral completion")
    fig.tight_layout()
    screening_geometry_pdf = os.path.join(
        figure_dir, "screening_chiral_completion_sensitivity.pdf"
    )
    screening_geometry_jpg = os.path.join(
        figure_dir, "screening_chiral_completion_sensitivity.jpg"
    )
    fig.savefig(screening_geometry_pdf, bbox_inches="tight")
    fig.savefig(screening_geometry_jpg, dpi=300, bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    axes[0].loglog(torus["heat_times"], torus["current_relative_sup_error"], "o-",
                   label="boson/current kernel")
    axes[0].loglog(torus["heat_times"], torus["ghost_relative_sup_error"], "s-",
                   label="twisted beta-gamma kernel")
    axes[0].invert_xaxis()
    axes[0].set_xlabel("heat-kernel regulator $t$")
    axes[0].set_ylabel("relative sup-norm error")
    axes[0].grid(True, which="both", alpha=0.3)
    axes[0].legend()
    index = -1
    axes[1].plot(torus["z"].real, torus["current_target"].real,
                 color="black", lw=1.5, label="theta target")
    axes[1].plot(torus["z"].real, torus["current"][index].real, "--",
                 label=f"spectral RF, t={torus['heat_times'][index]:g}")
    axes[1].set_xlabel(r"$\operatorname{Re}z$ at $\operatorname{Im}z=0.17$")
    axes[1].set_ylabel("real current kernel")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()
    fig.suptitle(r"Infinite-width spectral features on $\mathbb C/(\mathbb Z+\tau\mathbb Z)$")
    fig.tight_layout()
    torus_pdf = os.path.join(figure_dir, "torus_spectral_random_features.pdf")
    torus_jpg = os.path.join(figure_dir, "torus_spectral_random_features.jpg")
    fig.savefig(torus_pdf, bbox_inches="tight")
    fig.savefig(torus_jpg, dpi=300, bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    tau2 = torus_geometry["tori"].imag
    axes[0].semilogy(
        tau2, torus_geometry["current_relative_sup_error"], "o-",
        label="current kernel",
    )
    axes[0].semilogy(
        tau2, torus_geometry["ghost_relative_sup_error"], "s-",
        label="twisted ghost kernel",
    )
    axes[0].set_xlabel(r"$\operatorname{Im}\tau$")
    axes[0].set_ylabel("relative sup-norm error")
    axes[0].grid(True, which="both", alpha=0.3)
    axes[0].legend()
    axes[1].semilogy(
        tau2, torus_geometry["current_mode_count"], "o-",
        label="current modes",
    )
    axes[1].semilogy(
        tau2, torus_geometry["ghost_mode_count"], "s-",
        label="twisted ghost modes",
    )
    axes[1].set_xlabel(r"$\operatorname{Im}\tau$")
    axes[1].set_ylabel("intrinsically selected modes")
    axes[1].grid(True, which="both", alpha=0.3)
    axes[1].legend()
    fig.suptitle("Geometry-adaptive torus spectral cutoff")
    fig.tight_layout()
    torus_geometry_pdf = os.path.join(
        figure_dir, "torus_geometry_spectral_cutoff.pdf"
    )
    torus_geometry_jpg = os.path.join(
        figure_dir, "torus_geometry_spectral_cutoff.jpg"
    )
    fig.savefig(torus_geometry_pdf, bbox_inches="tight")
    fig.savefig(torus_geometry_jpg, dpi=300, bbox_inches="tight")
    plt.close(fig)

    summary = {
        "plane": {
            "feature_counts": counts.tolist(),
            "max_relative_block_error": max_errors.tolist(),
            "epsilon": plane["epsilon"], "k_min": plane["k_min"],
            "k_max": plane["k_max"],
            "regulator_sweep": {
                "epsilons": plane_regulator["epsilons"].tolist(),
                "max_relative_block_error":
                plane_regulator["max_relative_block_error"].tolist(),
                "feature_count": plane_regulator["feature_count"],
                "k_min": plane_regulator["k_min"],
                "k_max": plane_regulator["k_max"],
            },
        },
        "torus": {
            "tau": [torus["tau"].real, torus["tau"].imag],
            "alpha": torus["alpha"],
            "heat_times": torus["heat_times"].tolist(),
            "current_relative_sup_error":
            torus["current_relative_sup_error"].tolist(),
            "ghost_relative_sup_error":
            torus["ghost_relative_sup_error"].tolist(),
            "automorphy_residuals": torus["automorphy_residuals"].tolist(),
            "spectral_cutoff_residuals":
            torus["spectral_cutoff_residuals"].tolist(),
            "current_mode_counts": torus["current_mode_counts"].tolist(),
            "ghost_mode_counts": torus["ghost_mode_counts"].tolist(),
            "spectral_tolerance": torus["spectral_tolerance"],
        },
        "torus_geometry": {
            "tori": [[value.real, value.imag]
                     for value in torus_geometry["tori"]],
            "current_relative_sup_error":
            torus_geometry["current_relative_sup_error"].tolist(),
            "ghost_relative_sup_error":
            torus_geometry["ghost_relative_sup_error"].tolist(),
            "current_mode_count":
            torus_geometry["current_mode_count"].tolist(),
            "ghost_mode_count": torus_geometry["ghost_mode_count"].tolist(),
            "shear_current_relative_residual":
            torus_geometry["shear_current_relative_residual"],
            "shear_ghost_relative_residual":
            torus_geometry["shear_ghost_relative_residual"],
        },
        "screening": {
            "max_relative_error": float(np.max(screening["relative_error"])),
            "max_heldout_relative_error":
            screening["max_heldout_relative_error"],
            "calibration_x": screening["calibration_x"],
            "max_highest_weight_residual": float(np.max(
                screening["highest_weight_residual"]
            )),
            "max_kz_residual": screening["max_kz_residual"],
            "normalization": [screening["normalization"].real,
                              screening["normalization"].imag],
        },
        "random_feature_screening": {
            "feature_counts": rf_counts.tolist(),
            "max_relative_block_error": rf_total_errors.tolist(),
            "max_quadrature_error": rf_quadrature_errors.tolist(),
            "max_regulated_continuum_error": float(np.max(
                rf_screening["regulated_relative_error"]
            )),
            "max_heldout_regulated_continuum_error":
            rf_screening["max_heldout_regulated_relative_error"],
            "calibration_x": rf_screening["calibration_x"],
            "epsilon": rf_screening["epsilon"],
            "k_min": rf_screening["k_min"],
            "k_max": rf_screening["k_max"],
        },
        "screening_chiral_completion_sensitivity": {
            "epsilons": screening_geometry["epsilons"].tolist(),
            "radius_fractions":
            screening_geometry["radius_fractions"].tolist(),
            "max_heldout_relative_error":
            screening_geometry["max_heldout_relative_error"].tolist(),
        },
        "artifacts": {"plane_npz": plane_npz, "torus_npz": torus_npz,
                      "torus_geometry_npz": torus_geometry_npz,
                      "screening_npz": screening_npz,
                      "rf_screening_npz": rf_screening_npz,
                      "screening_geometry_npz": screening_geometry_npz,
                      "plane_pdf": plane_pdf, "plane_jpg": plane_jpg,
                      "torus_pdf": torus_pdf, "torus_jpg": torus_jpg,
                      "torus_geometry_pdf": torus_geometry_pdf,
                      "torus_geometry_jpg": torus_geometry_jpg,
                      "screening_pdf": screening_pdf,
                      "screening_jpg": screening_jpg,
                      "rf_screening_pdf": rf_screening_pdf,
                      "rf_screening_jpg": rf_screening_jpg,
                      "screening_geometry_pdf": screening_geometry_pdf,
                      "screening_geometry_jpg": screening_geometry_jpg},
    }
    summary_path = os.path.join(data_dir, "global_nn_wzw_summary.json")
    summary["artifacts"]["summary"] = summary_path
    with open(summary_path, "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    return summary


if __name__ == "__main__":
    result = save_global_benchmarks(".")
    print(json.dumps(result, indent=2))
