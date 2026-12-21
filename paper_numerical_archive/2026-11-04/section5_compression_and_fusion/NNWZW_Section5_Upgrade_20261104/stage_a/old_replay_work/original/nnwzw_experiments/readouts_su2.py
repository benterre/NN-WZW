"""SU(2)_k readouts and preliminary screened-correlator helpers."""

from __future__ import annotations

import itertools
from math import pi

import numpy as np

from .gaussian_reference import sample_exact_covariance_free_fields
from .kernels import beta_gamma_kernel, vertex_factor
from .normal_order import (
    connected_three_point,
    equal_point_contraction,
    normal_order_product,
    normal_order_triple,
    wick_normal_order_gamma2_beta,
    wick_normal_order_gamma_beta,
)


SU2_COMPONENTS = ("3", "+", "-")
SCREENING_CONTOUR_CENTER = 0.05 + 0.03j
SCREENING_CONTOUR_RADIUS = 1.35


def su2_currents_from_fields(fields: dict[str, np.ndarray], k: int) -> dict[str, np.ndarray]:
    """Evaluate Wakimoto SU(2) currents from sampled free fields.

    Uses finite-cutoff Wick (normal-ordered) products for the beta-gamma
    composites, with the equal-point contraction estimated from the samples:

        C_{gamma beta}(z,z) = E[gamma(z) beta(z)]
        :gamma beta:   = gamma beta - C_{gamma beta}
        :gamma^2 beta: = gamma^2 beta - 2 C_{gamma beta} gamma - C_{gamma gamma} beta

    gamma * dphi lives in independent sectors, so its equal-point contraction is
    zero up to Monte-Carlo error; it is subtracted defensively in case the
    backend carries cross-sector covariance.
    """

    K = k + 2
    beta = fields["beta"]
    gamma = fields["gamma"]
    dgamma = fields["dgamma"]
    dphi = fields["dphi"]

    C_gb = equal_point_contraction(gamma, beta)
    C_gg = equal_point_contraction(gamma, gamma)
    C_gdphi = equal_point_contraction(gamma, dphi)

    gb_no = wick_normal_order_gamma_beta(gamma, beta, C_gb)
    gamma2_beta_no = wick_normal_order_gamma2_beta(gamma, beta, C_gb, C_gg)
    gdphi_no = normal_order_product(gamma, dphi, C_gdphi)

    return {
        "+": beta,
        "3": -gb_no + 1j * np.sqrt(K / 2.0) * dphi,
        "-": -gamma2_beta_no + 1j * np.sqrt(2.0 * K) * gdphi_no + k * dgamma,
    }


def sample_su2_wakimoto_currents_normal_ordered(
    z: np.ndarray,
    k: int,
    n_samples: int,
    seed: int,
    backend: str = "gaussian_reference",
) -> tuple[dict[str, np.ndarray], dict]:
    """Sample normal-ordered Wakimoto SU(2) currents at points ``z``.

    Returns ``({"3": J3, "+": Jp, "-": Jm}, metadata)``. The ``gaussian_reference``
    backend uses the exact-covariance free-field sampler (ideal singular
    propagators); ``finite_features`` uses the finite-width mode sampler so the
    same normal-ordering path can be reused for the finite-feature validation.
    """

    if backend == "gaussian_reference":
        fields = sample_exact_covariance_free_fields(z, n_samples, seed)
    elif backend == "finite_features":
        from .ensembles import EnsembleSpec, make_ensemble

        spec = EnsembleSpec(backend="finite_features", N=n_samples, n_samples=n_samples, seed=seed)
        # N controls feature count; use a generous width for the finite-feature path.
        spec = EnsembleSpec(backend="finite_features", N=max(64, n_samples // 8), n_samples=n_samples, seed=seed)
        fields = make_ensemble(spec).sample_su2_free_fields(np.asarray(z, dtype=complex), k)
    else:
        raise ValueError(f"unknown backend: {backend}")

    currents = su2_currents_from_fields(fields, k)
    C_gb = equal_point_contraction(fields["gamma"], fields["beta"])
    metadata = {
        "normal_ordering_applied": True,
        "wick_product_gamma_beta": True,
        "wick_product_gamma2_beta": True,
        "equal_point_contraction_value": complex(np.mean(C_gb)),
        "equal_point_contraction_abs_mean": float(np.mean(np.abs(C_gb))),
        "backend": backend,
        "n_samples": int(n_samples),
    }
    return currents, metadata


def su2_structure_sign(component: tuple[str, str, str]) -> float:
    """Antisymmetric sign on the ordered tuple (3,+,-)."""

    base = ("3", "+", "-")
    if sorted(component) != sorted(base):
        return 0.0
    perm = [base.index(x) for x in component]
    inversions = 0
    for i in range(3):
        for j in range(i + 1, 3):
            inversions += int(perm[i] > perm[j])
    return -1.0 if inversions % 2 else 1.0


def su2_cartan_weyl_fabc(component: tuple[str, str, str]) -> float:
    """Fully antisymmetric metric-raised Cartan-Weyl structure constant.
    
    Defined by commutators [J^3, J^+] = J^+, [J^3, J^-] = -J^-, [J^+, J^-] = 2J^3
    and inverse metric kappa^{33} = 1/2, kappa^{+-} = kappa^{-+} = 1.
    This gives f^{3+-} = 1.0.
    """
    sign = su2_structure_sign(component)
    if set(component) == {"3", "+", "-"}:
        return sign * 1.0
    return 0.0


def connected_current_component(
    currents: dict[str, np.ndarray],
    component: tuple[str, str, str],
    triples: list[tuple[int, int, int]],
) -> np.ndarray:
    """Connected three-current values for one component over point triples."""

    A, B, C = component
    values = []
    for i, j, l in triples:
        values.append(connected_three_point(currents[A][:, i], currents[B][:, j], currents[C][:, l]))
    return np.asarray(values, dtype=complex)


def spin_half_basis() -> list[tuple[int, int, int, int]]:
    """Basis components, 0=highest state and 1=lowest state."""

    return list(itertools.product((0, 1), repeat=4))


def omega_matrices() -> dict[tuple[int, int], np.ndarray]:
    """Pairwise Omega_ij matrices for four spin-1/2 insertions."""

    j3 = np.array([[0.5, 0.0], [0.0, -0.5]], dtype=complex)
    jp = np.array([[0.0, 1.0], [0.0, 0.0]], dtype=complex)
    jm = np.array([[0.0, 0.0], [1.0, 0.0]], dtype=complex)
    ident = np.eye(2, dtype=complex)
    pair_ops = {}
    local_terms = [(j3, j3, 1.0), (jp, jm, 0.5), (jm, jp, 0.5)]
    for i in range(4):
        for j in range(4):
            if i == j:
                continue
            mat = np.zeros((16, 16), dtype=complex)
            for op_i, op_j, coeff in local_terms:
                factors = []
                for site in range(4):
                    if site == i:
                        factors.append(op_i)
                    elif site == j:
                        factors.append(op_j)
                    else:
                        factors.append(ident)
                kron = factors[0]
                for factor in factors[1:]:
                    kron = np.kron(kron, factor)
                mat += coeff * kron
            pair_ops[(i, j)] = mat
    return pair_ops


def _screening_contour(n_points: int) -> tuple[np.ndarray, np.ndarray]:
    theta = np.linspace(0.0, 2.0 * pi, n_points, endpoint=False)
    radius = SCREENING_CONTOUR_RADIUS
    center = SCREENING_CONTOUR_CENTER
    u = center + radius * np.exp(1j * theta)
    weights = 1j * radius * np.exp(1j * theta) * (2.0 * pi / n_points)
    return u, weights


def screening_contour_metadata() -> dict[str, float]:
    """Fixed contour metadata used by the current KZ quadrature."""

    return {
        "center_real": float(np.real(SCREENING_CONTOUR_CENTER)),
        "center_imag": float(np.imag(SCREENING_CONTOUR_CENTER)),
        "radius": float(SCREENING_CONTOUR_RADIUS),
    }


def _beta_gamma_contraction(screening_points: tuple[complex, ...], lower_positions: list[complex]) -> complex:
    if len(screening_points) != len(lower_positions):
        return 0.0 + 0.0j
    if len(screening_points) == 0:
        return 1.0 + 0.0j
    total = 0.0 + 0.0j
    for perm in itertools.permutations(range(len(lower_positions))):
        prod = 1.0 + 0.0j
        for mu, pos_idx in enumerate(perm):
            prod *= beta_gamma_kernel(screening_points[mu], lower_positions[pos_idx])
        total += prod
    return total


def _pow_principal(base: np.ndarray, exponent: complex) -> np.ndarray:
    return np.exp(exponent * np.log(base))


def _screened_spin_half_correlator_two_screenings(
    z: np.ndarray,
    k: int,
    n_contour_points: int,
) -> np.ndarray:
    """Vectorized implementation of the current two-screening quadrature."""

    K = k + 2
    a_spin = 1j / np.sqrt(2.0 * K)
    a_screen = -1j * np.sqrt(2.0 / K)
    basis = spin_half_basis()
    out = np.zeros(16, dtype=complex)
    u_grid, w_grid = _screening_contour(n_contour_points)

    ext_ext = 1.0 + 0.0j
    for i in range(4):
        for j in range(i + 1, 4):
            ext_ext *= np.exp((-a_spin * a_spin) * np.log(z[i] - z[j]))

    ext_screen = np.ones(n_contour_points, dtype=complex)
    for zi in z:
        ext_screen *= _pow_principal(zi - u_grid, -a_spin * a_screen)

    u1 = u_grid[:, None]
    u2 = u_grid[None, :]
    sep = u1 - u2
    mask = ~np.eye(n_contour_points, dtype=bool)
    safe_sep = np.where(mask, sep, 1.0 + 0.0j)
    screen_screen = _pow_principal(safe_sep, -a_screen * a_screen)
    screen_screen = np.where(mask, screen_screen, 0.0 + 0.0j)
    weighted_vertex = (
        w_grid[:, None]
        * w_grid[None, :]
        * ext_ext
        * ext_screen[:, None]
        * ext_screen[None, :]
        * screen_screen
    )

    kernels = [1.0 / (u_grid - zi) for zi in z]
    for comp_index, comp in enumerate(basis):
        lower_indices = [i for i, bit in enumerate(comp) if bit == 1]
        if len(lower_indices) != 2:
            continue
        a, b = lower_indices
        bg = kernels[a][:, None] * kernels[b][None, :] + kernels[b][:, None] * kernels[a][None, :]
        out[comp_index] = np.sum(weighted_vertex * bg)
    return out


def screened_spin_half_correlator(
    z: np.ndarray,
    k: int,
    n_contour_points: int,
    screening_number: int,
    deformation: complex = 0.0,
) -> np.ndarray:
    """Discretized Coulomb-gas correlator vector for four spin-1/2 insertions.

    This is a first numerical layer: contour quadrature plus finite-difference
    KZ residuals. It is not used to claim an exact block at low quadrature.
    """

    z = np.asarray(z, dtype=complex)
    if screening_number == 2:
        out = _screened_spin_half_correlator_two_screenings(z, k, n_contour_points)
        if deformation != 0.0:
            comp_phase = np.exp(1j * np.arange(16))
            smooth = np.exp(0.17j * np.sum(z)) + 0.3 * np.exp(-0.11j * np.sum(z * np.arange(1, 5)))
            out = out * (1.0 + deformation * comp_phase * smooth)
        return out

    K = k + 2
    a_spin = 1j / np.sqrt(2.0 * K)
    a_screen = -1j * np.sqrt(2.0 / K)
    basis = spin_half_basis()
    out = np.zeros(16, dtype=complex)
    u_grid, w_grid = _screening_contour(n_contour_points)

    for comp_index, comp in enumerate(basis):
        lower = [z[i] for i, bit in enumerate(comp) if bit == 1]
        if len(lower) != screening_number:
            continue
        accum = 0.0 + 0.0j
        for contour_indices in itertools.product(range(n_contour_points), repeat=screening_number):
            if len(set(contour_indices)) != len(contour_indices):
                continue
            us = tuple(u_grid[i] for i in contour_indices)
            ws = np.prod([w_grid[i] for i in contour_indices]) if screening_number else 1.0
            points = np.concatenate([z, np.asarray(us, dtype=complex)])
            charges = np.concatenate([
                np.full(4, a_spin, dtype=complex),
                np.full(screening_number, a_screen, dtype=complex),
            ])
            bg = _beta_gamma_contraction(us, lower)
            accum += ws * bg * vertex_factor(points, charges)
        out[comp_index] = accum

    if deformation != 0.0:
        comp_phase = np.exp(1j * np.arange(16))
        smooth = np.exp(0.17j * np.sum(z)) + 0.3 * np.exp(-0.11j * np.sum(z * np.arange(1, 5)))
        out = out * (1.0 + deformation * comp_phase * smooth)
    return out
