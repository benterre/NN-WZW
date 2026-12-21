"""Reproducible controls for NN--WZW observable-law compression.

This module deliberately separates four notions that can otherwise be
confused:

1. finite-width random-feature laws;
2. positive measurement laws of a smeared stress tensor;
3. exact recombination of a finite numerical observable bank; and
4. formal Wakimoto resource counts for conformal embeddings.

The default command writes machine-readable data below ``data/ml_compression``
and figures below ``figures/ml_compression``.  It does not import the main
Wakimoto implementation, because that module may initialize optional GPU
state; the regulated Bessel moment formulas used here are copied verbatim in
mathematical content and independently tested against their defining
integrals.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from dataclasses import asdict, dataclass
from fractions import Fraction
from pathlib import Path
from typing import Iterable, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import linprog
from scipy.special import expi, gammainc, gammaincinv, gammaln, i0e, jv
from scipy.stats import gamma as gamma_distribution
from scipy.stats import ks_2samp, kstest


ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data" / "ml_compression"
FIGURE_DIR = ROOT / "figures" / "ml_compression"


def _save_figure(fig: plt.Figure, stem: str) -> None:
    """Save both a Markdown-friendly raster and a vector source."""
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURE_DIR / f"{stem}.png", dpi=220, bbox_inches="tight")
    fig.savefig(FIGURE_DIR / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)


def _json_dump(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")


# ---------------------------------------------------------------------------
# 1. Finite-width RFF law: same covariance, width-dependent fourth cumulant
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class KurtosisResult:
    width: int
    analytic_excess_kurtosis: float
    monte_carlo_excess_kurtosis: float
    batch_standard_error: float
    variance: float
    characteristic_tv_lower_bound_vs_gaussian: float
    characteristic_witness_t: float


def cosine_rff_log_characteristic(argument: np.ndarray, width: int) -> np.ndarray:
    """Exact log characteristic function of the scalar cosine RFF output."""
    argument = np.asarray(argument, dtype=float)
    scaled = argument**2 / (4.0 * width)
    return width * np.log(i0e(scaled))


def cosine_rff_kurtosis_experiment(
    rng: np.random.Generator,
    widths: Sequence[int],
    batches: int,
    batch_size: int,
) -> tuple[list[KurtosisResult], dict[int, np.ndarray]]:
    """Measure the one-point law of D^{-1/2} sum A_j cos(Gamma_j).

    The exact variance is 1/2 and the exact excess kurtosis is 3/(2D).
    A common stream of atoms is used for all widths, which lowers the noise in
    comparisons without changing any marginal law.
    """
    widths = tuple(sorted(int(width) for width in widths))
    maximum_width = max(widths)
    batch_estimates: dict[int, list[float]] = {width: [] for width in widths}
    pooled_m2 = {width: 0.0 for width in widths}
    pooled_count = 0
    density_samples: dict[int, list[np.ndarray]] = {
        width: [] for width in widths if width in {widths[0], widths[len(widths) // 2], widths[-1]}
    }

    for batch in range(batches):
        coefficients = rng.standard_normal((batch_size, maximum_width))
        phases = rng.uniform(0.0, 2.0 * np.pi, (batch_size, maximum_width))
        partial = np.cumsum(coefficients * np.cos(phases), axis=1)
        for width in widths:
            values = partial[:, width - 1] / math.sqrt(width)
            centered = values - values.mean()
            m2 = float(np.mean(centered**2))
            m4 = float(np.mean(centered**4))
            batch_estimates[width].append(m4 / m2**2 - 3.0)
            pooled_m2[width] += float(np.sum(centered**2))
            if width in density_samples and batch < 5:
                density_samples[width].append(values.copy())
        pooled_count += batch_size

    results = []
    packed_density = {}
    for width in widths:
        estimates = np.asarray(batch_estimates[width])
        characteristic_grid = np.linspace(0.0, 10.0, 20_001)
        finite_characteristic = np.exp(
            cosine_rff_log_characteristic(characteristic_grid, width)
        )
        gaussian_characteristic = np.exp(-characteristic_grid**2 / 4.0)
        gaps = np.abs(finite_characteristic - gaussian_characteristic)
        witness_index = int(np.argmax(gaps))
        results.append(
            KurtosisResult(
                width=width,
                analytic_excess_kurtosis=3.0 / (2.0 * width),
                monte_carlo_excess_kurtosis=float(estimates.mean()),
                batch_standard_error=float(estimates.std(ddof=1) / math.sqrt(batches)),
                variance=pooled_m2[width] / pooled_count,
                characteristic_tv_lower_bound_vs_gaussian=float(
                    0.5 * gaps[witness_index]
                ),
                characteristic_witness_t=float(characteristic_grid[witness_index]),
            )
        )
        if width in density_samples:
            packed_density[width] = np.concatenate(density_samples[width])
    return results, packed_density


def plot_kurtosis(results: Sequence[KurtosisResult], samples: dict[int, np.ndarray]) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.3))
    ax = axes[0]
    grid = np.linspace(-4.2, 4.2, 500)
    normal = np.exp(-grid**2 / 2.0) / math.sqrt(2.0 * math.pi)
    ax.plot(grid, normal, color="black", linewidth=2.0, label="Gaussian limit")
    colors = plt.cm.viridis(np.linspace(0.12, 0.88, len(samples)))
    bins = np.linspace(-4.2, 4.2, 90)
    for color, (width, values) in zip(colors, sorted(samples.items())):
        standardized = values / math.sqrt(0.5)
        hist, edges = np.histogram(standardized, bins=bins, density=True)
        centers = 0.5 * (edges[:-1] + edges[1:])
        ax.plot(centers, hist, color=color, linewidth=1.45, label=rf"$D={width}$")
    ax.set_xlabel(r"standardized output $f_D/\sqrt{\mathrm{Var}(f_D)}$")
    ax.set_ylabel("density")
    ax.set_title("Same variance does not mean same law")
    ax.legend(frameon=False)
    ax.grid(alpha=0.2)

    ax = axes[1]
    widths = np.asarray([item.width for item in results])
    analytic = np.asarray([item.analytic_excess_kurtosis for item in results])
    measured = np.asarray([item.monte_carlo_excess_kurtosis for item in results])
    error = np.asarray([item.batch_standard_error for item in results])
    ax.loglog(widths, analytic, color="black", linewidth=2.0, label=r"exact $3/(2D)$")
    ax.errorbar(
        widths,
        measured,
        yerr=error,
        fmt="o",
        color="#0072B2",
        capsize=2.5,
        label="Monte Carlo",
    )
    ax.set_xlabel("number of random features $D$")
    ax.set_ylabel("excess kurtosis")
    ax.set_title("A fourth cumulant remembers the width")
    ax.grid(alpha=0.25, which="both")
    ax.legend(frameon=False)
    ax = axes[2]
    tv_bounds = np.asarray(
        [item.characteristic_tv_lower_bound_vs_gaussian for item in results]
    )
    asymptotic_witness = np.exp(-2.0) / (2.0 * widths)
    ax.loglog(
        widths,
        tv_bounds,
        marker="o",
        color="#CC79A7",
        label=r"$\frac{1}{2}\sup_t|\varphi_D(t)-e^{-t^2/4}|$",
    )
    ax.loglog(
        widths,
        asymptotic_witness,
        color="black",
        linestyle="--",
        label=r"$e^{-2}/(2D)$ asymptotic witness",
    )
    ax.set_xlabel("number of random features $D$")
    ax.set_ylabel("lower bound on total variation")
    ax.set_title("Exact characteristic functions stay distinct")
    ax.grid(alpha=0.25, which="both")
    ax.legend(frameon=False, fontsize=8)
    fig.suptitle("Finite-width cosine RFF control", y=1.02, fontsize=13)
    fig.tight_layout()
    _save_figure(fig, "finite_width_rff_no_go")


# ---------------------------------------------------------------------------
# 2. Positive stress-tensor measurement law
# ---------------------------------------------------------------------------


def stress_parameters(central_charge: float, tau: float) -> tuple[float, float, float]:
    """Return shape, rate, and lower-support shift of the shifted Gamma law."""
    if central_charge <= 0.0:
        raise ValueError("central_charge must be positive")
    if tau <= 0.0:
        raise ValueError("tau must be positive")
    alpha = central_charge / 24.0
    beta = math.pi * tau**2
    sigma = alpha / beta
    return alpha, beta, sigma


def stress_sample(
    rng: np.random.Generator, central_charge: float, tau: float, size: int
) -> np.ndarray:
    alpha, beta, sigma = stress_parameters(central_charge, tau)
    return rng.gamma(shape=alpha, scale=1.0 / beta, size=size) - sigma


def stress_cdf(x: np.ndarray, central_charge: float, tau: float) -> np.ndarray:
    alpha, beta, sigma = stress_parameters(central_charge, tau)
    return gamma_distribution.cdf(np.asarray(x) + sigma, a=alpha, scale=1.0 / beta)


def stress_log_mgf(argument: np.ndarray, central_charge: float, tau: float) -> np.ndarray:
    """Log MGF on argument < pi*tau^2, evaluated stably."""
    alpha, beta, sigma = stress_parameters(central_charge, tau)
    argument = np.asarray(argument, dtype=float)
    return -argument * sigma - alpha * np.log1p(-argument / beta)


def stress_convolution_experiment(
    rng: np.random.Generator,
    c_factor_a: float = 9.0 / 5.0,
    c_factor_b: float = 16.0 / 5.0,
    tau: float = 1.0,
    size: int = 200_000,
) -> dict:
    factor_a = stress_sample(rng, c_factor_a, tau, size)
    factor_b = stress_sample(rng, c_factor_b, tau, size)
    child_sum = factor_a + factor_b
    parent = stress_sample(rng, c_factor_a + c_factor_b, tau, size)
    two_sample = ks_2samp(child_sum, parent, method="asymp")
    one_sample = kstest(
        child_sum,
        lambda value: stress_cdf(value, c_factor_a + c_factor_b, tau),
        method="asymp",
    )
    ordered = np.sort(child_sum)
    exact_at_sample = stress_cdf(ordered, c_factor_a + c_factor_b, tau)
    empirical = (np.arange(size) + 0.5) / size
    one_sample_distance = float(np.max(np.abs(empirical - exact_at_sample)))
    _, beta, _ = stress_parameters(c_factor_a + c_factor_b, tau)
    mgf_grid = np.linspace(-0.8 * beta, 0.8 * beta, 81)
    log_mgf_residual = float(
        np.max(
            np.abs(
                stress_log_mgf(mgf_grid, c_factor_a, tau)
                + stress_log_mgf(mgf_grid, c_factor_b, tau)
                - stress_log_mgf(mgf_grid, c_factor_a + c_factor_b, tau)
            )
        )
    )

    quantile_levels = np.linspace(0.001, 0.999, 700)
    child_quantiles = np.quantile(child_sum, quantile_levels)
    parent_quantiles = np.quantile(parent, quantile_levels)
    c_parent = c_factor_a + c_factor_b
    alpha, beta, sigma = stress_parameters(c_parent, tau)
    exact_quantiles = gamma_distribution.ppf(
        quantile_levels, a=alpha, scale=1.0 / beta
    ) - sigma

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3))
    x_min = float(exact_quantiles[0])
    x_max = float(exact_quantiles[-1])
    x_grid = np.linspace(x_min, x_max, 700)
    axes[0].plot(
        x_grid,
        stress_cdf(x_grid, c_parent, tau),
        color="black",
        linewidth=2.2,
        label=rf"exact $X_{{c={c_parent:g}}}$",
    )
    for values, label, color in (
        (child_sum, r"$X_{9/5}+X_{16/5}$", "#D55E00"),
        (parent, r"direct $X_5$", "#0072B2"),
    ):
        ordered_values = np.sort(values)
        stride = max(1, len(values) // 2500)
        axes[0].plot(
            ordered_values[::stride],
            ((np.arange(len(values)) + 0.5) / len(values))[::stride],
            color=color,
            linewidth=1.25,
            alpha=0.9,
            label=label,
        )
    axes[0].set_xlabel("smeared stress measurement")
    axes[0].set_ylabel("CDF")
    axes[0].set_title("Central charges add by convolution")
    axes[0].grid(alpha=0.2)
    axes[0].legend(frameon=False)

    axes[1].plot(exact_quantiles, exact_quantiles, color="black", linewidth=1.8)
    axes[1].scatter(
        exact_quantiles,
        child_quantiles,
        s=7,
        alpha=0.6,
        color="#D55E00",
        label="child sum vs exact",
    )
    axes[1].scatter(
        exact_quantiles,
        parent_quantiles,
        s=7,
        alpha=0.45,
        color="#0072B2",
        label="direct parent vs exact",
    )
    axes[1].set_xlabel("exact shifted-Gamma quantile")
    axes[1].set_ylabel("empirical quantile")
    axes[1].set_title("Positive-law check")
    axes[1].grid(alpha=0.2)
    axes[1].legend(frameon=False)
    fig.suptitle(r"Gaussian-smeared vacuum stress: $SU(2)_3\times SU(3)_2\subset SU(6)_1$", y=1.02)
    fig.tight_layout()
    _save_figure(fig, "stress_shifted_gamma_convolution")

    return {
        "factor_a_central_charge": c_factor_a,
        "factor_b_central_charge": c_factor_b,
        "parent_central_charge": c_parent,
        "tau": tau,
        "sample_size": size,
        "two_sample_ks_statistic": float(two_sample.statistic),
        "two_sample_ks_pvalue": float(two_sample.pvalue),
        "one_sample_ks_statistic": float(one_sample.statistic),
        "one_sample_ks_pvalue": float(one_sample.pvalue),
        "midpoint_ecdf_vs_exact_sup_norm": one_sample_distance,
        "exact_log_mgf_additivity_max_abs_residual": log_mgf_residual,
        "parameters": {
            "factor_a": dict(
                zip(("shape", "rate", "lower_support_shift_magnitude"), stress_parameters(c_factor_a, tau))
            ),
            "factor_b": dict(
                zip(("shape", "rate", "lower_support_shift_magnitude"), stress_parameters(c_factor_b, tau))
            ),
            "parent": dict(
                zip(("shape", "rate", "lower_support_shift_magnitude"), stress_parameters(c_parent, tau))
            ),
        },
    }


# ---------------------------------------------------------------------------
# 3. Fixed-parent factorization and extension-resource trade-off
# ---------------------------------------------------------------------------


def factor_pairs(composite: int) -> list[tuple[int, int]]:
    return [
        (left, composite // left)
        for left in range(2, math.isqrt(composite) + 1)
        if composite % left == 0
    ]


def _partitions_in_rectangle(max_rows: int, max_columns: int) -> Iterable[tuple[int, ...]]:
    """Yield partitions with at most max_rows rows and row length <= max_columns."""

    def visit(rows_left: int, ceiling: int, prefix: tuple[int, ...]):
        if rows_left == 0:
            yield prefix
            return
        for row in range(ceiling, -1, -1):
            yield from visit(rows_left - 1, row, prefix + (row,))

    yield from visit(max_rows, max_columns, ())


def vacuum_extension_branch_count(rank_size: int, level: int) -> int:
    """Count parent-vacuum branches in SU(N)_K x SU(K)_N subset SU(NK)_1.

    A finite SU(N)_K diagram lambda has a unique affine floor in
    {0,...,K-1} with parent charge zero iff |lambda| is divisible by N.
    """
    return sum(
        sum(partition) % rank_size == 0
        for partition in _partitions_in_rectangle(rank_size - 1, level)
    )


def _euler_totient(value: int) -> int:
    result = value
    prime = 2
    remaining = value
    while prime * prime <= remaining:
        if remaining % prime == 0:
            while remaining % prime == 0:
                remaining //= prime
            result -= result // prime
        prime += 1
    if remaining > 1:
        result -= result // remaining
    return result


def vacuum_extension_branch_formula(rank_size: int, level: int) -> int:
    """Closed root-of-unity-filter formula for the parent-vacuum branches."""
    common = math.gcd(rank_size, level)
    numerator = 0
    for divisor in range(1, common + 1):
        if common % divisor == 0:
            numerator += _euler_totient(divisor) * math.comb(
                rank_size // divisor + level // divisor - 1,
                rank_size // divisor - 1,
            )
    if numerator % rank_size:
        raise ArithmeticError("vacuum branch formula was not integral")
    return numerator // rank_size


def factorization_record(composite: int, left: int, right: int) -> dict:
    primitive_channels = left**2 + right**2 - 2
    parent_channels = composite**2 - 1
    complement = (left**2 - 1) * (right**2 - 1)
    momentum_atoms = (left**2 + right**2 + left + right - 4) // 2
    branch_count = vacuum_extension_branch_count(left, right)
    formula_count = vacuum_extension_branch_formula(left, right)
    if branch_count != formula_count:
        raise AssertionError(
            f"vacuum branch mismatch for ({left},{right}): {branch_count} != {formula_count}"
        )
    return {
        "M": composite,
        "N": left,
        "K": right,
        "factorization": f"{left}x{right}",
        "central_charge": composite - 1,
        "primitive_scalar_channels": primitive_channels,
        "independent_momentum_atoms_per_feature": momentum_atoms,
        "total_real_random_scalars_per_feature": 4 * momentum_atoms,
        "parent_wakimoto_channels": parent_channels,
        "lattice_boson_channels": composite - 1,
        "fraction_of_parent_wakimoto_channels": primitive_channels / parent_channels,
        "formal_channels_saved_vs_parent": parent_channels - primitive_channels,
        "vacuum_extension_branches": branch_count,
        "nontrivial_vacuum_extension_branches": branch_count - 1,
        "branches_across_all_parent_modules": right
        * math.comb(left + right - 1, left - 1),
        "gaussian_coefficient_saving_per_feature": complement,
        "missing_grade_one_complement_dimension": complement,
        "channels_after_explicit_grade_one_current_restoration": primitive_channels
        + complement,
        "independently_parameterized_grade_one_restoration_erases_channel_saving": primitive_channels
        + complement
        == parent_channels,
    }


def fixed_parent_scan(composites: Sequence[int] = (6, 12, 18, 24, 30, 36, 48, 60)) -> list[dict]:
    records = []
    for composite in composites:
        for left, right in factor_pairs(composite):
            records.append(factorization_record(composite, left, right))
    return records


def plot_fixed_parent_tradeoff(records: Sequence[dict], composite: int = 60) -> None:
    selected = [row for row in records if row["M"] == composite]
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.6))
    ax = axes[0]
    x = np.asarray([row["primitive_scalar_channels"] for row in selected])
    y = np.asarray([row["vacuum_extension_branches"] for row in selected])
    ax.plot(x, y, color="#777777", linewidth=1.2, zorder=1)
    ax.scatter(x, y, s=70, color="#0072B2", zorder=2)
    for row in selected:
        ax.annotate(
            row["factorization"],
            (row["primitive_scalar_channels"], row["vacuum_extension_branches"]),
            xytext=(5, 5),
            textcoords="offset points",
            fontsize=9,
        )
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("pre-extension Wakimoto scalar channels")
    ax.set_ylabel("parent-vacuum branching sectors")
    ax.set_title(rf"$SU({composite})_1$: latent/extension trade-off")
    ax.grid(alpha=0.25, which="both")

    ax = axes[1]
    labels = [row["factorization"] for row in selected]
    channels = np.asarray([row["primitive_scalar_channels"] for row in selected])
    fractions = channels / (composite**2 - 1)
    complement_fractions = 1.0 - fractions
    order = np.argsort(channels)[::-1]
    positions = np.arange(len(selected))
    ax.barh(
        positions,
        fractions[order],
        color=plt.cm.viridis(np.linspace(0.18, 0.82, len(selected))),
        label="bare child pair",
    )
    ax.barh(
        positions,
        complement_fractions[order],
        left=fractions[order],
        color="#E69F00",
        alpha=0.72,
        label=r"missing grade-one $(\mathrm{adj}_N,\mathrm{adj}_K)$ currents",
    )
    ax.set_yticks(positions, [labels[index] for index in order])
    ax.axvline((composite - 1) / (composite**2 - 1), color="#D55E00", linestyle="--", linewidth=1.8)
    ax.text(
        (composite - 1) / (composite**2 - 1) * 1.1,
        len(selected) - 0.35,
        rf"$SU({composite})_1$ lattice: {composite - 1} bosons",
        color="#D55E00",
        fontsize=9,
        va="top",
    )
    ax.set_xlim(0.0, 1.04)
    ax.set_xlabel(r"fraction of direct-parent current channels $(M^2-1)$")
    ax.set_title("Making every parent current primitive erases the saving")
    ax.grid(alpha=0.25, axis="x")
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    fig.suptitle(
        "Every point has the same aggregate Virasoro law; extension cost is not free",
        y=1.02,
        fontsize=13,
    )
    fig.tight_layout()
    _save_figure(fig, "fixed_parent_factorization_tradeoff")


# ---------------------------------------------------------------------------
# 4. Finite-bank positive cubature of the regulated projected moments
# ---------------------------------------------------------------------------


def finite_regulated_moments(
    radii: Sequence[float],
    *,
    k_min: float,
    k_max: float,
    epsilon: float,
    quadrature_order: int = 32,
) -> np.ndarray:
    """Independent Gauss--Legendre targets for the I_1, I_2 and I_4 moments."""
    nodes, weights = np.polynomial.legendre.leggauss(quadrature_order)
    radii_array = np.atleast_1d(np.asarray(radii, dtype=float))
    result = np.empty((3, len(radii_array)), dtype=float)
    for column, radius in enumerate(radii_array):
        lower = 2.0 * radius * k_min
        upper = 2.0 * radius * k_max
        decay = epsilon / (2.0 * radius)
        edges = np.arange(lower, upper, np.pi)
        if len(edges) == 0 or edges[0] != lower:
            edges = np.concatenate([[lower], edges])
        if edges[-1] < upper:
            edges = np.concatenate([edges, [upper]])
        left, right = edges[:-1], edges[1:]
        midpoint = 0.5 * (left + right)
        halfwidth = 0.5 * (right - left)
        x = midpoint[:, None] + halfwidth[:, None] * nodes[None, :]
        quadrature_weights = halfwidth[:, None] * weights[None, :]
        exponential = np.exp(-decay * x)
        for row, order in enumerate((1, 2, 4)):
            result[row, column] = np.sum(
                quadrature_weights * x ** (order - 1) * jv(order, x) * exponential
            )
    return result


def importance_nodes(order: int, count: int, k_min: float, k_max: float, epsilon: float) -> tuple[np.ndarray, float]:
    """Equal-probability midpoint nodes for truncated Gamma importance law."""
    p_lo = gammainc(order, epsilon * k_min)
    p_hi = gammainc(order, epsilon * k_max)
    probability = p_lo + ((np.arange(count) + 0.5) / count) * (p_hi - p_lo)
    radial = gammaincinv(order, probability) / epsilon
    normalization = math.exp(gammaln(order)) / epsilon**order * (p_hi - p_lo)
    return radial, normalization


def projected_integrand_matrix(
    order: int, radii: Sequence[float], radial: np.ndarray, normalization: float
) -> np.ndarray:
    radii_array = np.asarray(radii, dtype=float)
    return np.asarray(
        [normalization * (2.0 * radius) ** order * jv(order, 2.0 * radius * radial) for radius in radii_array]
    )


def positive_recombination(features: np.ndarray, seed: int) -> np.ndarray:
    """Recombine a uniform quadrature into a positive basic feasible rule.

    The target is the original finite quadrature, not the continuum integral.
    With q feature rows plus the constant row, a dual-simplex basic solution
    has at most q+1 positive weights (up to numerical tolerances).
    """
    count = features.shape[1]
    augmented = np.vstack([np.ones(count), features])
    target = augmented @ np.full(count, 1.0 / count)
    scale = np.maximum(np.max(np.abs(augmented), axis=1), 1.0)
    scaled = augmented / scale[:, None]
    scaled_target = target / scale
    objective_rng = np.random.default_rng(seed)
    objective = objective_rng.uniform(0.0, 1.0, count)
    solution = linprog(
        objective,
        A_eq=scaled,
        b_eq=scaled_target,
        bounds=(0.0, None),
        method="highs-ds",
        options={"presolve": True},
    )
    if not solution.success:
        raise RuntimeError(f"positive recombination failed: {solution.message}")
    weights = np.asarray(solution.x)
    weights[np.abs(weights) < 1e-12] = 0.0
    return weights


def cubature_experiment(
    *,
    candidate_count: int = 20_000,
    k_min: float = 1.0e-3,
    k_max: float = 1.0e3,
    epsilon: float = 0.3,
    seed: int = 20260819,
) -> dict:
    construction_radii = np.asarray([0.12, 0.18, 0.27, 0.40, 0.60, 0.85])
    held_out_radii = np.asarray([0.14, 0.22, 0.33, 0.50, 0.72])
    dense_radii = np.linspace(0.105, 0.90, 130)
    exact_dense = finite_regulated_moments(
        dense_radii, k_min=k_min, k_max=k_max, epsilon=epsilon
    )
    exact_construction = finite_regulated_moments(
        construction_radii, k_min=k_min, k_max=k_max, epsilon=epsilon
    )
    exact_held_out = finite_regulated_moments(
        held_out_radii, k_min=k_min, k_max=k_max, epsilon=epsilon
    )

    records = []
    curves = {}
    rules = {}
    importance_cache = {}
    for row, order in enumerate((1, 2, 4)):
        radial, normalization = importance_nodes(order, candidate_count, k_min, k_max, epsilon)
        importance_cache[order] = (radial, normalization)
        build_features = projected_integrand_matrix(order, construction_radii, radial, normalization)
        weights = positive_recombination(build_features, seed + order)
        active = np.flatnonzero(weights > 0.0)
        active_nodes = radial[active]
        active_weights = weights[active]

        baseline_build = build_features.mean(axis=1)
        compressed_build = build_features[:, active] @ active_weights
        dense_features = projected_integrand_matrix(order, dense_radii, radial, normalization)
        baseline_dense = dense_features.mean(axis=1)
        compressed_dense = dense_features[:, active] @ active_weights
        held_features = projected_integrand_matrix(order, held_out_radii, radial, normalization)
        baseline_held = held_features.mean(axis=1)
        compressed_held = held_features[:, active] @ active_weights

        scale = max(float(np.max(np.abs(exact_dense[row]))), 1.0e-14)
        build_recombination_error = float(np.max(np.abs(compressed_build - baseline_build)))
        if build_recombination_error > 1.0e-8:
            raise RuntimeError(
                f"truncated coreset failed its construction bank at order {order}: "
                f"{build_recombination_error}"
            )
        augmented_rank = int(
            np.linalg.matrix_rank(
                np.vstack([np.ones(candidate_count), build_features])
            )
        )
        baseline_build_error = float(np.max(np.abs(baseline_build - exact_construction[row])) / scale)
        compressed_build_error = float(np.max(np.abs(compressed_build - exact_construction[row])) / scale)
        baseline_held_error = float(np.max(np.abs(baseline_held - exact_held_out[row])) / scale)
        compressed_held_error = float(np.max(np.abs(compressed_held - exact_held_out[row])) / scale)

        records.append(
            {
                "order": order,
                "candidate_nodes": candidate_count,
                "active_nodes": int(len(active)),
                "augmented_constraint_rank": augmented_rank,
                "basic_solution_node_bound": augmented_rank,
                "construction_recombination_max_abs_error": build_recombination_error,
                "construction_baseline_normalized_error_vs_integral": baseline_build_error,
                "construction_compressed_normalized_error_vs_integral": compressed_build_error,
                "held_out_baseline_normalized_error_vs_integral": baseline_held_error,
                "held_out_compressed_normalized_error_vs_integral": compressed_held_error,
            }
        )
        curves[order] = {
            "baseline": baseline_dense,
            "compressed": compressed_dense,
            "exact": exact_dense[row],
            "scale": scale,
        }
        rules[str(order)] = {
            "radial_nodes": active_nodes.tolist(),
            "weights": active_weights.tolist(),
            "normalization": normalization,
        }

    fig, axes = plt.subplots(2, 3, figsize=(14.0, 7.3), sharex="col")
    for column, order in enumerate((1, 2, 4)):
        curve = curves[order]
        axes[0, column].plot(dense_radii, curve["exact"], color="black", linewidth=2.0, label="regulated integral")
        axes[0, column].plot(dense_radii, curve["baseline"], color="#0072B2", linestyle="--", linewidth=1.4, label=f"{candidate_count:,}-node rule")
        axes[0, column].plot(dense_radii, curve["compressed"], color="#D55E00", linewidth=1.35, label="positive coreset")
        axes[0, column].scatter(
            construction_radii,
            finite_regulated_moments(
                construction_radii, k_min=k_min, k_max=k_max, epsilon=epsilon
            )[(1, 2, 4).index(order)],
            s=18,
            color="black",
            zorder=4,
        )
        axes[0, column].set_title(rf"projected moment $I_{order}$")
        axes[0, column].grid(alpha=0.2)
        if column == 0:
            axes[0, column].set_ylabel("moment")
        baseline_error = np.abs(curve["baseline"] - curve["exact"]) / curve["scale"]
        compressed_error = np.abs(curve["compressed"] - curve["exact"]) / curve["scale"]
        axes[1, column].semilogy(dense_radii, baseline_error + 1e-17, color="#0072B2", linestyle="--", linewidth=1.3)
        axes[1, column].semilogy(dense_radii, compressed_error + 1e-17, color="#D55E00", linewidth=1.3)
        axes[1, column].scatter(construction_radii, np.full_like(construction_radii, 2e-16), marker="|", s=80, color="black", label="construction radii")
        axes[1, column].set_xlabel("separation radius")
        axes[1, column].grid(alpha=0.2, which="both")
        if column == 0:
            axes[1, column].set_ylabel("normalized absolute error")
    axes[0, 0].legend(frameon=False, fontsize=8)
    axes[1, 0].legend(frameon=False, fontsize=8)
    active_total = sum(record["active_nodes"] for record in records)
    fig.suptitle(
        f"Finite-observable positive recombination: {3*candidate_count:,} radial nodes to {active_total}",
        y=1.01,
        fontsize=13,
    )
    fig.tight_layout()
    _save_figure(fig, "finite_probe_positive_cubature")

    # How much of the continuum is controlled as the declared observable bank
    # grows?  These are new LPs rather than a fitted error curve.  Chebyshev
    # radii prevent the construction bank from being needlessly endpoint-poor.
    bank_sweep = []
    for bank_size in (4, 6, 10, 16, 24):
        indices = np.arange(1, bank_size + 1)
        chebyshev = np.cos((2 * indices - 1) * np.pi / (2 * bank_size))
        bank_radii = np.sort(0.5 * (0.105 + 0.90) + 0.5 * (0.90 - 0.105) * chebyshev)
        order_errors = {}
        active_total = 0
        recombination_residual = 0.0
        for row, order in enumerate((1, 2, 4)):
            radial, normalization = importance_cache[order]
            bank_features = projected_integrand_matrix(order, bank_radii, radial, normalization)
            weights = positive_recombination(bank_features, seed + 1000 * bank_size + order)
            active = np.flatnonzero(weights > 0.0)
            active_total += len(active)
            recombination_residual = max(
                recombination_residual,
                float(
                    np.max(
                        np.abs(
                            bank_features[:, active] @ weights[active]
                            - bank_features.mean(axis=1)
                        )
                    )
                ),
            )
            dense_features = projected_integrand_matrix(order, dense_radii, radial, normalization)
            compressed = dense_features[:, active] @ weights[active]
            scale = max(float(np.max(np.abs(exact_dense[row]))), 1.0e-14)
            order_errors[str(order)] = float(np.max(np.abs(compressed - exact_dense[row])) / scale)
        bank_sweep.append(
            {
                "observables_per_order": bank_size,
                "total_active_nodes": int(active_total),
                "maximum_construction_recombination_error": recombination_residual,
                "dense_grid_normalized_errors": order_errors,
                "worst_dense_grid_normalized_error": max(order_errors.values()),
            }
        )

    fig, ax = plt.subplots(figsize=(7.6, 4.8))
    node_counts = np.asarray([row["total_active_nodes"] for row in bank_sweep])
    for order, color in zip((1, 2, 4), ("#009E73", "#0072B2", "#D55E00")):
        errors = np.asarray(
            [row["dense_grid_normalized_errors"][str(order)] for row in bank_sweep]
        )
        ax.loglog(node_counts, errors, marker="o", color=color, label=rf"$I_{order}$")
    ax.loglog(
        node_counts,
        [row["worst_dense_grid_normalized_error"] for row in bank_sweep],
        marker="s",
        linestyle="--",
        color="black",
        label="worst order",
    )
    for row in bank_sweep:
        ax.annotate(
            rf"$q={row['observables_per_order']}$",
            (row["total_active_nodes"], row["worst_dense_grid_normalized_error"]),
            xytext=(4, 4),
            textcoords="offset points",
            fontsize=8,
        )
    ax.set_xlabel("total positive radial nodes across three moment orders")
    ax.set_ylabel("maximum normalized error on a 130-radius grid")
    ax.set_title("Finite-bank exactness becomes continuum approximation only as the bank grows")
    ax.grid(alpha=0.25, which="both")
    ax.legend(frameon=False)
    fig.tight_layout()
    _save_figure(fig, "finite_probe_cubature_tradeoff")

    payload = {
        "regulator": {"k_min": k_min, "k_max": k_max, "epsilon": epsilon},
        "construction_radii": construction_radii.tolist(),
        "held_out_radii": held_out_radii.tolist(),
        "records": records,
        "observable_bank_sweep": bank_sweep,
        "rules": rules,
        "interpretation": (
            "The sparse rule exactly recombines the finite midpoint quadrature on the six "
            "construction observables. Agreement with the continuum integral and held-out "
            "radii is numerical approximation, not a Tchakaloff guarantee."
        ),
    }
    _json_dump(DATA_DIR / "projected_moment_coreset.json", payload)
    return payload


# ---------------------------------------------------------------------------
# 5. One shared finite-probe Gaussian RFF coreset
# ---------------------------------------------------------------------------


def annulus_midpoint_radii(
    count: int, k_min: float, k_max: float, epsilon: float
) -> np.ndarray:
    """Midpoint quantiles of p(k) proportional to exp(-epsilon*k)/k."""
    grid = np.geomspace(k_min, k_max, 250_000)
    cumulative = expi(-epsilon * grid) - expi(-epsilon * k_min)
    cumulative /= cumulative[-1]
    probabilities = (np.arange(count) + 0.5) / count
    return np.interp(probabilities, cumulative, grid)


def real_annulus_features(
    probes: Sequence[float],
    radial: np.ndarray,
    angles: np.ndarray,
    phases: np.ndarray,
) -> np.ndarray:
    probes = np.asarray(probes, dtype=float)
    wave_numbers = 2.0 * radial * np.cos(angles)
    return math.sqrt(2.0) * np.cos(
        probes[:, None] * wave_numbers[None, :] + phases[None, :]
    )


def covariance_feature_rows(features: np.ndarray) -> tuple[np.ndarray, list[tuple[int, int]]]:
    probe_count = features.shape[0]
    pairs = [(row, column) for row in range(probe_count) for column in range(row, probe_count)]
    rows = np.asarray([features[row] * features[column] for row, column in pairs])
    return rows, pairs


def finite_probe_gp_coreset_experiment(
    *,
    candidate_count: int,
    seed: int,
    k_min: float = 1.0e-3,
    k_max: float = 1.0e3,
    epsilon: float = 0.3,
) -> dict:
    """Compress one positive real RFF covariance, hence its Gaussian FDD."""
    rng = np.random.default_rng(seed + 303)
    probes = np.linspace(-0.72, 0.72, 8)
    held_out = np.linspace(-0.87, 0.87, 11) + 0.013
    radial = annulus_midpoint_radii(candidate_count, k_min, k_max, epsilon)
    angles = rng.uniform(0.0, 2.0 * np.pi, candidate_count)
    phases = rng.uniform(0.0, 2.0 * np.pi, candidate_count)
    features = real_annulus_features(probes, radial, angles, phases)
    constraint_rows, pairs = covariance_feature_rows(features)
    weights = positive_recombination(constraint_rows, seed + 404)
    active = np.flatnonzero(weights > 0.0)

    dense_covariance = features @ features.T / candidate_count
    sparse_covariance = (features[:, active] * weights[active]) @ features[:, active].T
    residual = sparse_covariance - dense_covariance
    construction_error = float(np.max(np.abs(residual)))
    if construction_error > 1.0e-8:
        raise RuntimeError(f"finite-probe covariance recombination failed: {construction_error}")
    constraint_rank = int(
        np.linalg.matrix_rank(np.vstack([np.ones(candidate_count), constraint_rows]))
    )
    covariance_rank = int(np.linalg.matrix_rank(dense_covariance, tol=1.0e-11))

    test_vectors = rng.standard_normal((200, len(probes)))
    log_characteristic_dense = -0.5 * np.einsum(
        "bi,ij,bj->b", test_vectors, dense_covariance, test_vectors
    )
    log_characteristic_sparse = -0.5 * np.einsum(
        "bi,ij,bj->b", test_vectors, sparse_covariance, test_vectors
    )
    characteristic_residual = float(
        np.max(np.abs(log_characteristic_dense - log_characteristic_sparse))
    )

    held_features = real_annulus_features(held_out, radial, angles, phases)
    held_dense = held_features @ held_features.T / candidate_count
    held_sparse = (
        held_features[:, active] * weights[active]
    ) @ held_features[:, active].T
    held_relative_error = float(
        np.linalg.norm(held_sparse - held_dense) / np.linalg.norm(held_dense)
    )

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.1))
    image0 = axes[0].imshow(dense_covariance, cmap="viridis")
    axes[0].set_title("dense candidate covariance")
    axes[0].set_xlabel("probe index")
    axes[0].set_ylabel("probe index")
    fig.colorbar(image0, ax=axes[0], fraction=0.046, pad=0.04)
    residual_scale = max(float(np.max(np.abs(residual))), 1.0e-16)
    image1 = axes[1].imshow(
        residual / residual_scale,
        cmap="coolwarm",
        vmin=-1.0,
        vmax=1.0,
    )
    axes[1].set_title(rf"coreset residual; $\|\Delta K\|_\infty={construction_error:.1e}$")
    axes[1].set_xlabel("probe index")
    axes[1].set_ylabel("probe index")
    residual_bar = fig.colorbar(image1, ax=axes[1], fraction=0.046, pad=0.04)
    residual_bar.set_label("residual / maximum absolute residual")
    labels = ("candidate\nfeatures", "positive legal\nnodes", "unconstrained\nrank lower bound")
    counts = (candidate_count, len(active), covariance_rank)
    axes[2].bar(labels, counts, color=("#777777", "#0072B2", "#009E73"))
    axes[2].set_yscale("log")
    axes[2].set_ylabel("Gaussian latent/node count")
    axes[2].set_title("exact only on the declared probes")
    axes[2].text(
        0.04,
        0.06,
        f"held-out covariance\nrelative error = {held_relative_error:.2e}",
        transform=axes[2].transAxes,
        fontsize=9,
    )
    axes[2].grid(alpha=0.2, axis="y", which="both")
    fig.suptitle("A shared positive RFF coreset reproduces one finite Gaussian law", y=1.02)
    fig.tight_layout()
    _save_figure(fig, "finite_probe_gp_coreset")

    payload = {
        "candidate_nodes": candidate_count,
        "probe_count": len(probes),
        "covariance_constraints": len(pairs),
        "augmented_constraint_rank": constraint_rank,
        "positive_active_nodes": int(len(active)),
        "covariance_rank_lower_bound_for_linear_gaussian_latents": covariance_rank,
        "construction_covariance_max_abs_residual": construction_error,
        "construction_gaussian_log_characteristic_max_abs_residual": characteristic_residual,
        "held_out_probe_count": len(held_out),
        "held_out_covariance_relative_frobenius_error": held_relative_error,
        "active_rule": {
            "radial": radial[active].tolist(),
            "angles": angles[active].tolist(),
            "phases": phases[active].tolist(),
            "weights": weights[active].tolist(),
        },
        "interpretation": (
            "The dense and sparse generators are centered Gaussian with deterministic feature "
            "nodes, so covariance equality gives exact joint-law equality at the eight declared "
            "real probes. This is not the annealed law of random locations, a chiral ghost "
            "covariance, or a global process-law equality."
        ),
    }
    _json_dump(DATA_DIR / "finite_probe_gp_coreset.json", payload)
    return payload


# ---------------------------------------------------------------------------
# 6. Factorized grade-one extension: covariance match and higher-law no-go
# ---------------------------------------------------------------------------


def factorized_extension_experiment(
    rng: np.random.Generator,
    *,
    batches: int,
    batch_size: int,
    widths: Sequence[int] = (1, 2, 4, 8, 16, 32, 64),
    composite: int = 60,
) -> dict:
    """Test X_R=R^{-1/2} sum u_r tensor v_r at one component."""
    widths = tuple(sorted(widths))
    maximum_width = max(widths)
    estimates = {width: [] for width in widths}
    for _ in range(batches):
        factor_a = rng.standard_normal((batch_size, maximum_width))
        factor_b = rng.standard_normal((batch_size, maximum_width))
        partial = np.cumsum(factor_a * factor_b, axis=1)
        for width in widths:
            values = partial[:, width - 1] / math.sqrt(width)
            centered = values - values.mean()
            second = np.mean(centered**2)
            fourth = np.mean(centered**4)
            estimates[width].append(float(fourth / second**2 - 3.0))

    width_records = []
    characteristic_grid = np.linspace(0.0, 8.0, 16_001)
    for width in widths:
        batch_values = np.asarray(estimates[width])
        finite_cf = np.exp(-0.5 * width * np.log1p(characteristic_grid**2 / width))
        gaussian_cf = np.exp(-0.5 * characteristic_grid**2)
        gap = np.abs(finite_cf - gaussian_cf)
        witness = int(np.argmax(gap))
        width_records.append(
            {
                "replicas": width,
                "analytic_excess_kurtosis": 6.0 / width,
                "monte_carlo_excess_kurtosis": float(batch_values.mean()),
                "batch_standard_error": float(
                    batch_values.std(ddof=1) / math.sqrt(batches)
                ),
                "characteristic_tv_lower_bound_vs_gaussian": float(0.5 * gap[witness]),
                "characteristic_witness_t": float(characteristic_grid[witness]),
            }
        )

    storage_records = []
    for left, right in factor_pairs(composite):
        p = left**2 - 1
        q = right**2 - 1
        minimum_replicas_for_full_matrix_rank = min(p, q)
        factor_latents = minimum_replicas_for_full_matrix_rank * (p + q)
        direct_latents = p * q
        maximum_strictly_compressed_replicas = max(0, (direct_latents - 1) // (p + q))
        storage_records.append(
            {
                "factorization": f"{left}x{right}",
                "left_adjoint_dimension": p,
                "right_adjoint_dimension": q,
                "complement_dimension": direct_latents,
                "minimum_replicas_for_full_matrix_rank": minimum_replicas_for_full_matrix_rank,
                "factor_latents_at_rank_threshold": factor_latents,
                "factor_to_direct_latent_ratio": factor_latents / direct_latents,
                "storage_break_even_replica_count": direct_latents / (p + q),
                "maximum_integer_replicas_with_strict_storage_saving": maximum_strictly_compressed_replicas,
                "minimum_excess_kurtosis_while_strictly_storage_compressed": (
                    6.0 / maximum_strictly_compressed_replicas
                    if maximum_strictly_compressed_replicas
                    else math.inf
                ),
            }
        )

    # Multivariate check in the repository's SU(2) x SU(3) complement:
    # p=3, q=8 and d=24.  This tests what the scalar kurtosis plot cannot.
    multivariate_checks = []
    p_check, q_check = 3, 8
    vector_sample_count = min(50_000, max(2_500, batches * batch_size // 4))
    test_matrix = rng.standard_normal((p_check, q_check))
    test_matrix *= 2.0 / np.linalg.norm(test_matrix)
    for replicas in (1, 2, 3, 4, 8):
        factor_a = rng.standard_normal((vector_sample_count, p_check, replicas))
        factor_b = rng.standard_normal((vector_sample_count, q_check, replicas))
        matrices = np.einsum("spr,sqr->spq", factor_a, factor_b) / math.sqrt(replicas)
        flattened = matrices.reshape(vector_sample_count, p_check * q_check)
        empirical_covariance = np.cov(flattened, rowvar=False, bias=True)
        covariance_error = float(
            np.max(np.abs(empirical_covariance - np.eye(p_check * q_check)))
        )
        numerical_ranks = np.linalg.matrix_rank(matrices[: min(1000, vector_sample_count)])
        contractions = np.einsum("pq,spq->s", test_matrix, matrices)
        empirical_characteristic = complex(np.mean(np.exp(1j * contractions)))
        determinant = np.linalg.det(
            np.eye(p_check) + test_matrix @ test_matrix.T / replicas
        )
        exact_characteristic = float(determinant ** (-0.5 * replicas))
        multivariate_checks.append(
            {
                "replicas": replicas,
                "sample_count": vector_sample_count,
                "empirical_covariance_max_abs_error_vs_identity": covariance_error,
                "median_sample_matrix_rank": float(np.median(numerical_ranks)),
                "maximum_possible_matrix_rank": min(replicas, p_check, q_check),
                "empirical_characteristic_real": float(empirical_characteristic.real),
                "empirical_characteristic_imag": float(empirical_characteristic.imag),
                "exact_determinant_characteristic": exact_characteristic,
                "characteristic_abs_error": float(
                    abs(empirical_characteristic - exact_characteristic)
                ),
            }
        )

    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.3))
    replica_values = np.asarray([row["replicas"] for row in width_records])
    axes[0].loglog(
        replica_values,
        [row["analytic_excess_kurtosis"] for row in width_records],
        color="black",
        linewidth=2.0,
        label=r"exact $6/R$",
    )
    axes[0].errorbar(
        replica_values,
        [row["monte_carlo_excess_kurtosis"] for row in width_records],
        yerr=[row["batch_standard_error"] for row in width_records],
        fmt="o",
        capsize=2.5,
        color="#D55E00",
        label="Monte Carlo",
    )
    axes[0].set_xlabel("outer-product replicas $R$")
    axes[0].set_ylabel("one-component excess kurtosis")
    axes[0].set_title("Covariance matches; finite law does not")
    axes[0].grid(alpha=0.25, which="both")
    axes[0].legend(frameon=False)

    labels = [row["factorization"] for row in storage_records]
    ratios = [row["factor_to_direct_latent_ratio"] for row in storage_records]
    axes[1].bar(labels, ratios, color=plt.cm.viridis(np.linspace(0.15, 0.85, len(labels))))
    axes[1].axhline(1.0, color="black", linestyle="--", linewidth=1.5, label="direct complement")
    axes[1].set_ylabel("factor latents / direct complement latents")
    axes[1].set_xlabel(rf"factorization of $M={composite}$")
    axes[1].set_title("Full matrix support already removes the saving")
    axes[1].grid(alpha=0.2, axis="y")
    axes[1].legend(frameon=False)
    fig.suptitle("Naive Kronecker generation of the grade-one extension sector", y=1.02)
    fig.tight_layout()
    _save_figure(fig, "factorized_extension_no_go")

    payload = {
        "scalar_component_characteristic_function": "(1+t^2/R)^(-R/2)",
        "width_records": width_records,
        "fixed_parent_storage": storage_records,
        "su2_su3_multivariate_checks": multivariate_checks,
        "matrix_characteristic_function": (
            "det(I_p + T T^T/R)^(-R/2) for the Frobenius test functional <T,X_R>"
        ),
        "third_tensor_obstruction": (
            "The parent complement tensor is proportional to f_N tensor d_K plus d_N "
            "tensor f_K (Kronecker separation rank two generically, one when a factor is SU(2)). "
            "The implemented centered Gaussian outer product has identically zero third tensor. "
            "More generally, one independent pure outer product has rank at most one, and iid "
            "replica averaging scales any nonzero third cumulant as R^(-1/2), while the WZW "
            "current three-point tensor is fixed."
        ),
        "interpretation": (
            "Independent Gaussian factor fields exactly reproduce the complement two-point "
            "Kronecker covariance, but at every finite replica count they have excess kurtosis "
            "6/R and the wrong three-point tensor. Reaching full p-by-q matrix support requires "
            "R at least min(p,q), at which point factor-coordinate storage exceeds pq."
        ),
    }
    _json_dump(DATA_DIR / "factorized_extension_no_go.json", payload)
    return payload


# ---------------------------------------------------------------------------
# 7. Same-central-charge catalogue scan: a required novelty baseline
# ---------------------------------------------------------------------------


def same_central_charge_scan(catalogue_path: Path) -> dict:
    with catalogue_path.open("r", encoding="utf-8") as handle:
        catalogue = json.load(handle)
    groups: dict[Fraction, list[dict]] = defaultdict(list)
    for theory in catalogue["theories"]:
        charge = Fraction(
            int(theory["level"]) * int(theory["dimension"]),
            int(theory["level"]) + int(theory["dual_coxeter"]),
        )
        groups[charge].append(theory)

    records = []
    for charge, members in groups.items():
        if len(members) < 2:
            continue
        dimensions = [int(member["dimension"]) for member in members]
        records.append(
            {
                "central_charge": f"{charge.numerator}/{charge.denominator}",
                "central_charge_float": float(charge),
                "theory_count": len(members),
                "minimum_dimension": min(dimensions),
                "maximum_dimension": max(dimensions),
                "dimension_ratio": max(dimensions) / min(dimensions),
                "theories": [
                    {
                        "key": member["key"],
                        "label": member["label"],
                        "dimension": int(member["dimension"]),
                        "rank": int(member["rank"]),
                        "level": int(member["level"]),
                    }
                    for member in sorted(members, key=lambda item: (int(item["dimension"]), item["key"]))
                ],
            }
        )
    records.sort(key=lambda row: (row["dimension_ratio"], row["theory_count"]), reverse=True)

    fig, ax = plt.subplots(figsize=(8.2, 5.0))
    charges = np.asarray([row["central_charge_float"] for row in records])
    ratios = np.asarray([row["dimension_ratio"] for row in records])
    counts = np.asarray([row["theory_count"] for row in records])
    scatter = ax.scatter(
        charges,
        ratios,
        c=counts,
        s=18 + 8 * counts,
        cmap="plasma",
        alpha=0.72,
        edgecolors="none",
    )
    annotation_offsets = ((24, -28), (48, -8), (18, -48))
    for row, offset in zip(records[:3], annotation_offsets):
        ax.annotate(
            rf"$c={row['central_charge']}$",
            (row["central_charge_float"], row["dimension_ratio"]),
            xytext=offset,
            textcoords="offset points",
            fontsize=8,
            arrowprops={"arrowstyle": "-", "color": "#555555", "linewidth": 0.7},
        )
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("central charge")
    ax.set_ylabel("largest / smallest current-algebra dimension")
    ax.set_title("Same Virasoro stress law is highly non-unique in the WZW catalogue")
    ax.grid(alpha=0.2, which="both")
    colorbar = fig.colorbar(scatter, ax=ax, pad=0.015)
    colorbar.set_label("number of theories at the same central charge")
    fig.tight_layout()
    _save_figure(fig, "same_central_charge_degeneracy")

    payload = {
        "catalogue": str(catalogue_path.relative_to(ROOT)),
        "number_of_theories": len(catalogue["theories"]),
        "number_of_repeated_exact_central_charges": len(records),
        "groups": records,
        "interpretation": (
            "All unitary WZW theories in one exact-c group have the same single Gaussian-"
            "smeared vacuum stress law, although their current algebras and full CFTs differ."
        ),
    }
    _json_dump(DATA_DIR / "same_central_charge_groups.json", payload)
    return payload


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=20260819)
    parser.add_argument("--mc-batches", type=int, default=64)
    parser.add_argument("--mc-batch-size", type=int, default=30_000)
    parser.add_argument("--stress-samples", type=int, default=200_000)
    parser.add_argument("--cubature-candidates", type=int, default=20_000)
    parser.add_argument(
        "--quiet", action="store_true", help="Write full JSON to disk and print only a short summary."
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Run a reduced smoke-test calculation while retaining every code path.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    if args.quick:
        args.mc_batches = min(args.mc_batches, 5)
        args.mc_batch_size = min(args.mc_batch_size, 2_000)
        args.stress_samples = min(args.stress_samples, 10_000)
        args.cubature_candidates = min(args.cubature_candidates, 800)

    rng = np.random.default_rng(args.seed)
    widths = (1, 2, 4, 8, 16, 32, 64, 128)
    kurtosis, density_samples = cosine_rff_kurtosis_experiment(
        rng, widths, args.mc_batches, args.mc_batch_size
    )
    plot_kurtosis(kurtosis, density_samples)

    stress = stress_convolution_experiment(rng, size=args.stress_samples)
    factorization = fixed_parent_scan()
    plot_fixed_parent_tradeoff(factorization, composite=60)
    factorized_extension = factorized_extension_experiment(
        rng,
        batches=max(5, args.mc_batches // 2),
        batch_size=min(args.mc_batch_size, 20_000),
    )
    cubature = cubature_experiment(
        candidate_count=args.cubature_candidates, seed=args.seed
    )
    gp_coreset = finite_probe_gp_coreset_experiment(
        candidate_count=args.cubature_candidates, seed=args.seed
    )
    same_c = same_central_charge_scan(ROOT / "data" / "candidate_duality" / "catalogue.json")

    results = {
        "seed": args.seed,
        "run_configuration": {
            "quick": bool(args.quick),
            "mc_batches": args.mc_batches,
            "mc_batch_size": args.mc_batch_size,
            "stress_samples": args.stress_samples,
            "cubature_candidates": args.cubature_candidates,
        },
        "finite_width_cosine_rff": [asdict(item) for item in kurtosis],
        "stress_convolution": stress,
        "fixed_parent_factorizations": factorization,
        "factorized_extension_no_go": factorized_extension,
        "cubature_summary": cubature["records"],
        "finite_probe_gp_coreset": {
            key: value for key, value in gp_coreset.items() if key != "active_rule"
        },
        "same_central_charge_summary": {
            "number_of_theories": same_c["number_of_theories"],
            "number_of_repeated_exact_central_charges": same_c[
                "number_of_repeated_exact_central_charges"
            ],
            "top_dimension_ratio_groups": same_c["groups"][:10],
        },
    }
    _json_dump(DATA_DIR / "results.json", results)
    if args.quiet:
        print(
            json.dumps(
                {
                    "results": str(DATA_DIR / "results.json"),
                    "figures": str(FIGURE_DIR),
                    "cubature_active_nodes": sum(
                        row["active_nodes"] for row in cubature["records"]
                    ),
                    "same_c_groups": same_c[
                        "number_of_repeated_exact_central_charges"
                    ],
                },
                indent=2,
            )
        )
    else:
        print(json.dumps(results, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
