"""Reproducible controls for NN--WZW level--rank learning claims.

This is not a physical SU(3)_2 Wakimoto implementation. Its finite feature
maps use the annular spectral law and assign scalar columns according to the
formal Wakimoto amplitude-slot count,

    rank(su(L)) + 2 |Delta_+(su(L))| = L^2 - 1,

so SU(2) and SU(3) are labelled by 3D and 8D trainable coefficient slots at D
columns per formal stream. The oracle nesting used below is an optimistic model
of a future representation-resolved level--rank intertwiner.  Results from it
must therefore be presented as conditional controls, not as a simulation of
the absent SU(3)_2 neural construction.

The script studies six falsifiable statements:

1. identical projected kernels imply identical kernel learning curves;
2. irrelevant unmatched feature directions hurt finite-sample learning;
3. a task component in the unmatched sector creates a crossover where the
   larger model is necessary; and
4. identical initialization laws do not determine gradient-flow speed unless
   the parameterization/NTK normalization is also fixed;
5. identical protected priors and likelihoods give identical Bayesian
   posterior predictives; and
6. finite-budget advantage depends on feature-variance constants, not the raw
   3-versus-8 stream count alone.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.special import expi, gammaln, roots_genlaguerre


ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data" / "level_rank_learning"
OUT = DATA_DIR / "results.json"
FIGURE_DIR = ROOT / "figures" / "level_rank_learning"


def wakimoto_streams(group_size: int) -> dict[str, int]:
    """Exact free-field/real-coefficient counts for su(group_size)."""
    rank = group_size - 1
    positive_roots = group_size * (group_size - 1) // 2
    return {
        "rank_bosons": rank,
        "positive_root_ghost_pairs": positive_roots,
        "real_coefficient_streams": rank + 2 * positive_roots,
        "independent_atom_families": rank + positive_roots,
        "all_real_atom_parameters": 4 * (rank + positive_roots),
    }


def wakimoto_parameter_counts(group_size: int, atoms_per_stream: int) -> dict[str, int]:
    """Amplitude-only and end-to-end per-atom resource conventions.

    A frozen-feature linear readout trains ``dim(su(L))*D`` real amplitudes.
    If every repository atom draw (radial momentum, angle/phase and Gaussian
    amplitudes) is optimized, the corresponding bookkeeping is
    ``4*(rank+|Delta_+|)*D``.  The latter is 8D for SU(2) and 20D for SU(3).
    """
    inventory = wakimoto_streams(group_size)
    width = int(atoms_per_stream)
    return {
        "frozen_rff_trainable_amplitudes": inventory["real_coefficient_streams"] * width,
        "end_to_end_real_atom_parameters": inventory["all_real_atom_parameters"] * width,
    }


def annulus_radial_draws(
    rng: np.random.Generator,
    count: int,
    *,
    k_min: float = 0.05,
    k_max: float = 12.0,
    epsilon: float = 0.35,
    table_size: int = 32768,
) -> np.ndarray:
    """Draw p(k) proportional to exp(-epsilon*k)/k as in the repository."""
    grid = np.logspace(math.log10(k_min), math.log10(k_max), table_size)
    cdf = expi(-epsilon * grid) - expi(-epsilon * k_min)
    cdf /= cdf[-1]
    cdf = np.maximum.accumulate(cdf)
    return np.exp(np.interp(rng.random(count), cdf, np.log(grid)))


class ScalarizedWakimotoRFF:
    """Whitened scalar-column design with the NN--WZW annular spectral law.

    Every column is one trainable coefficient multiplying an independently
    sampled frozen Fourier atom. The 3-versus-8 grouping is amplitude-slot
    bookkeeping only: it does not instantiate boson/beta-gamma field algebra,
    shared ghost momenta, nonlinear currents, or screening constraints.
    """

    def __init__(
        self,
        rng: np.random.Generator,
        group_size: int,
        atoms_per_stream: int,
        *,
        shared_dictionary: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
    ) -> None:
        self.inventory = wakimoto_streams(group_size)
        self.streams = self.inventory["real_coefficient_streams"]
        self.atoms_per_stream = int(atoms_per_stream)
        count = self.streams * self.atoms_per_stream
        if shared_dictionary is None:
            radial = annulus_radial_draws(rng, count)
            angle = rng.uniform(0.0, 2.0 * np.pi, count)
            phase = rng.uniform(0.0, 2.0 * np.pi, count)
        else:
            radial, angle, phase = shared_dictionary
            if len(radial) != count:
                raise ValueError("shared dictionary has the wrong coefficient count")
        self.radial = np.asarray(radial)
        self.angle = np.asarray(angle)
        self.phase = np.asarray(phase)
        self.direction = np.column_stack((np.cos(self.angle), -np.sin(self.angle)))

    @property
    def parameter_count(self) -> int:
        return self.streams * self.atoms_per_stream

    def transform(self, points: np.ndarray) -> np.ndarray:
        points = np.asarray(points, dtype=float)
        argument = 2.0 * (points @ self.direction.T) * self.radial + self.phase
        return math.sqrt(2.0) * np.cos(argument)


def ridge_weights(features: np.ndarray, targets: np.ndarray, ridge: float) -> np.ndarray:
    """Ridge solution with objective mean squared error + ridge*||w||^2."""
    n, p = features.shape
    if p <= n:
        return np.linalg.solve(
            features.T @ features + n * ridge * np.eye(p), features.T @ targets
        )
    dual = np.linalg.solve(
        features @ features.T + n * ridge * np.eye(n), targets
    )
    return features.T @ dual


def fit_with_validation(
    train_x: np.ndarray,
    train_y: np.ndarray,
    validation_x: np.ndarray,
    validation_y: np.ndarray,
    ridge_grid: np.ndarray,
) -> tuple[np.ndarray, float]:
    best = None
    for ridge in ridge_grid:
        weights = ridge_weights(train_x, train_y, float(ridge))
        error = float(np.mean((validation_x @ weights - validation_y) ** 2))
        candidate = (error, float(ridge), weights)
        if best is None or candidate[0] < best[0]:
            best = candidate
    assert best is not None
    return best[2], best[1]


def ridge_effective_dimension(features: np.ndarray, ridge: float) -> float:
    """Trace K(K+n*ridge I)^-1, the fitted kernel degrees of freedom."""
    singular_values = np.linalg.svd(features, compute_uv=False)
    eigenvalues = singular_values**2
    if ridge == 0.0:
        tolerance = np.finfo(float).eps * max(features.shape) * eigenvalues.max()
        return float(np.count_nonzero(eigenvalues > tolerance))
    return float(np.sum(eigenvalues / (eigenvalues + len(features) * ridge)))


def random_worldsheet_points(rng: np.random.Generator, count: int) -> np.ndarray:
    """Uniform points in a centered square patch of the plane worldsheet."""
    return rng.uniform(-1.0, 1.0, size=(count, 2))


def _mean_se(values: list[float]) -> tuple[float, float]:
    array = np.asarray(values, dtype=float)
    return float(array.mean()), float(array.std(ddof=1) / math.sqrt(len(array)))


def protected_learning_experiment(
    *,
    seeds: int = 48,
    atoms_per_stream: int = 6,
    sample_sizes: tuple[int, ...] = (24, 32, 48, 64, 96, 128, 192, 256),
    noise: float = 0.25,
) -> dict:
    """Oracle nested comparison on a task confined to a shared sector.

    The SU(3)-sized design contains the full SU(2)-sized design followed by
    five additional streams.  This nesting is the unproved oracle assumption.
    The projected large model is exactly the small model, providing a strict
    internal check.  Ridge is selected separately on an independent validation
    set, so the large model is not artificially denied regularization.
    """
    small_streams = wakimoto_streams(2)["real_coefficient_streams"]
    large_streams = wakimoto_streams(3)["real_coefficient_streams"]
    p_small = small_streams * atoms_per_stream
    p_large = large_streams * atoms_per_stream
    ridge_grid = np.concatenate(([0.0], np.logspace(-6, 0.5, 15)))
    records = []
    for sample_size in sample_sizes:
        errors = {"small": [], "large_unconstrained": [], "large_projected": []}
        selected_ridges = {"small": [], "large_unconstrained": []}
        effective_dimensions = {"small": [], "large_unconstrained": []}
        projection_residuals = []
        for seed in range(seeds):
            rng = np.random.default_rng(10_000 + seed)
            large_map = ScalarizedWakimotoRFF(rng, 3, atoms_per_stream)
            beta = rng.standard_normal(p_small)
            beta /= np.linalg.norm(beta)
            points = random_worldsheet_points(rng, sample_size + 512 + 2048 + 4096)
            all_large = large_map.transform(points)
            all_small = all_large[:, :p_small]
            noiseless = all_small @ beta
            sl_calibration = slice(sample_size + 512 + 2048, None)
            signal_scale = float(np.std(noiseless[sl_calibration], ddof=1))
            noiseless /= signal_scale
            observed = noiseless.copy()
            observed[: sample_size + 512] += noise * rng.standard_normal(sample_size + 512)

            sl_train = slice(0, sample_size)
            sl_val = slice(sample_size, sample_size + 512)
            sl_test = slice(sample_size + 512, sample_size + 512 + 2048)
            ws, rs = fit_with_validation(
                all_small[sl_train], observed[sl_train],
                all_small[sl_val], observed[sl_val], ridge_grid,
            )
            wl, rl = fit_with_validation(
                all_large[sl_train], observed[sl_train],
                all_large[sl_val], observed[sl_val], ridge_grid,
            )
            # The oracle duality projector suppresses all unmatched directions.
            wp = ws
            pred_small = all_small[sl_test] @ ws
            pred_large = all_large[sl_test] @ wl
            pred_projected = all_small[sl_test] @ wp
            truth = noiseless[sl_test]
            errors["small"].append(float(np.mean((pred_small - truth) ** 2)))
            errors["large_unconstrained"].append(float(np.mean((pred_large - truth) ** 2)))
            errors["large_projected"].append(float(np.mean((pred_projected - truth) ** 2)))
            selected_ridges["small"].append(rs)
            selected_ridges["large_unconstrained"].append(rl)
            effective_dimensions["small"].append(
                ridge_effective_dimension(all_small[sl_train], rs)
            )
            effective_dimensions["large_unconstrained"].append(
                ridge_effective_dimension(all_large[sl_train], rl)
            )
            projection_residuals.append(float(np.max(np.abs(pred_small - pred_projected))))
        row = {
            "sample_size": sample_size,
            "parameter_counts": {"small": p_small, "large": p_large},
            "test_mse_mean_se": {key: _mean_se(value) for key, value in errors.items()},
            "paired_large_minus_small_mse_mean_se": _mean_se(
                (np.asarray(errors["large_unconstrained"])
                 - np.asarray(errors["small"])).tolist()
            ),
            "median_selected_ridge": {
                key: float(np.median(value)) for key, value in selected_ridges.items()
            },
            "effective_dimension_mean_se": {
                key: _mean_se(value) for key, value in effective_dimensions.items()
            },
            "max_small_vs_projected_prediction_residual": max(projection_residuals),
        }
        records.append(row)
    first_below = {}
    for model in ("small", "large_unconstrained"):
        first_below[model] = next(
            (
                row["sample_size"] for row in records
                if row["test_mse_mean_se"][model][0] < 1e-2
            ),
            None,
        )
    return {
        "interpretation": "conditional oracle-nested scalarized Wakimoto RFF control",
        "seeds": seeds,
        "atoms_per_stream": atoms_per_stream,
        "noise_standard_deviation": noise,
        "first_sample_size_with_mean_test_mse_below_1e-2": first_below,
        "records": records,
    }


def protected_noise_sweep_experiment(
    *,
    noise_values: tuple[float, ...] = (0.0, 0.1, 0.25, 0.5),
    seeds: int = 24,
    atoms_per_stream: int = 6,
    sample_sizes: tuple[int, ...] = (32, 64, 128, 256),
) -> dict:
    """Repeat the oracle protected task across observation-noise levels.

    Common seed labels make architecture and noise comparisons paired.  At
    zero noise the shared teacher belongs exactly to both nested models, so any
    residual difference after enough samples is numerical/conditioning error;
    the statistically meaningful compression advantage appears with finite
    noise or before the large model is identified.
    """
    runs = []
    for noise in noise_values:
        result = protected_learning_experiment(
            seeds=seeds,
            atoms_per_stream=atoms_per_stream,
            sample_sizes=sample_sizes,
            noise=float(noise),
        )
        runs.append({
            "noise_standard_deviation": float(noise),
            "records": result["records"],
        })
    return {
        "interpretation": "paired noise/sample-size sweep of the oracle nested tangent model",
        "seeds": seeds,
        "atoms_per_stream": atoms_per_stream,
        "sample_sizes": list(sample_sizes),
        "runs": runs,
    }


def mismatch_crossover_experiment(
    *,
    seeds: int = 64,
    atoms_per_stream: int = 6,
    sample_size: int = 128,
    mismatch_values: tuple[float, ...] = (
        0.0, 0.01, 0.02, 0.03, 0.04, 0.05, 0.075, 0.1,
        0.2, 0.35, 0.5, 0.75, 1.0, 1.5,
    ),
    noise: float = 0.15,
) -> dict:
    """Add an unmatched-sector label component and locate the risk crossover."""
    p_small = wakimoto_streams(2)["real_coefficient_streams"] * atoms_per_stream
    p_large = wakimoto_streams(3)["real_coefficient_streams"] * atoms_per_stream
    ridge_grid = np.concatenate(([0.0], np.logspace(-6, 0.5, 15)))
    results = {alpha: {"small": [], "large": []} for alpha in mismatch_values}
    for seed in range(seeds):
        rng = np.random.default_rng(30_000 + seed)
        feature_map = ScalarizedWakimotoRFF(rng, 3, atoms_per_stream)
        beta_s = rng.standard_normal(p_small)
        beta_s /= np.linalg.norm(beta_s)
        beta_u = rng.standard_normal(p_large - p_small)
        beta_u /= np.linalg.norm(beta_u)
        points = random_worldsheet_points(rng, sample_size + 512 + 2048 + 4096)
        design = feature_map.transform(points)
        shared = design[:, :p_small] @ beta_s
        unmatched = design[:, p_small:] @ beta_u
        calibration = slice(sample_size + 512 + 2048, None)
        shared /= float(np.std(shared[calibration], ddof=1))
        unmatched -= float(np.mean(unmatched[calibration]))
        # Remove the best linear shared-sector prediction from the unmatched
        # component.  This makes "mismatch" operationally identifiable rather
        # than relying on finite-dictionary accidental correlations.
        projection = ridge_weights(
            design[calibration, :p_small], unmatched[calibration], ridge=1e-10
        )
        unmatched -= design[:, :p_small] @ projection
        unmatched /= float(np.std(unmatched[calibration], ddof=1))
        sl_train = slice(0, sample_size)
        sl_val = slice(sample_size, sample_size + 512)
        sl_test = slice(sample_size + 512, sample_size + 512 + 2048)
        fixed_noise = noise * rng.standard_normal(sample_size + 512)
        for alpha in mismatch_values:
            truth = (shared + alpha * unmatched) / math.sqrt(1.0 + alpha**2)
            observed = truth.copy()
            observed[: sample_size + 512] += fixed_noise
            ws, _ = fit_with_validation(
                design[sl_train, :p_small], observed[sl_train],
                design[sl_val, :p_small], observed[sl_val], ridge_grid,
            )
            wl, _ = fit_with_validation(
                design[sl_train], observed[sl_train],
                design[sl_val], observed[sl_val], ridge_grid,
            )
            results[alpha]["small"].append(float(np.mean(
                (design[sl_test, :p_small] @ ws - truth[sl_test]) ** 2
            )))
            results[alpha]["large"].append(float(np.mean(
                (design[sl_test] @ wl - truth[sl_test]) ** 2
            )))
    rows = []
    for alpha in mismatch_values:
        small = _mean_se(results[alpha]["small"])
        large = _mean_se(results[alpha]["large"])
        rows.append({
            "mismatch_amplitude": alpha,
            "small_test_mse_mean_se": small,
            "large_test_mse_mean_se": large,
            "large_minus_small_mse": large[0] - small[0],
            "paired_large_minus_small_mse_mean_se": _mean_se(
                (np.asarray(results[alpha]["large"])
                 - np.asarray(results[alpha]["small"])).tolist()
            ),
        })
    sign_changes = []
    for before, after in zip(rows[:-1], rows[1:]):
        if before["large_minus_small_mse"] * after["large_minus_small_mse"] <= 0:
            sign_changes.append([
                before["mismatch_amplitude"], after["mismatch_amplitude"]
            ])
    return {
        "interpretation": "conditional oracle mismatch control",
        "seeds": seeds,
        "sample_size": sample_size,
        "atoms_per_stream": atoms_per_stream,
        "noise_standard_deviation": noise,
        "crossover_brackets": sign_changes,
        "records": rows,
    }


def identical_kernel_control(seed: int = 20260820) -> dict:
    """Embed one feature map isometrically into a larger parameter space.

    Besides kernel ridge, this checks the exact Gaussian-process posterior.
    Equal pushforward priors on a protected function and a likelihood depending
    only on that function imply equal posterior laws for every dataset.  The
    finite matrices below are a pathwise instance of that measure-theoretic
    statement.
    """
    rng = np.random.default_rng(seed)
    n_train, n_test, p_small, p_large = 73, 211, 18, 48
    small_train = rng.standard_normal((n_train, p_small))
    small_test = rng.standard_normal((n_test, p_small))
    # Q Q^T = I, so Phi_large Phi_large^T = Phi_small Phi_small^T exactly.
    raw = rng.standard_normal((p_large, p_small))
    q_columns, _ = np.linalg.qr(raw)
    q = q_columns.T
    large_train = small_train @ q
    large_test = small_test @ q
    target = rng.standard_normal(n_train)
    ridge = 0.07
    kernel_small = small_train @ small_train.T
    kernel_large = large_train @ large_train.T
    alpha_small = np.linalg.solve(kernel_small + n_train * ridge * np.eye(n_train), target)
    alpha_large = np.linalg.solve(kernel_large + n_train * ridge * np.eye(n_train), target)
    pred_small = small_test @ small_train.T @ alpha_small
    pred_large = large_test @ large_train.T @ alpha_large
    test_kernel_small = small_test @ small_test.T
    test_kernel_large = large_test @ large_test.T
    cross_small = small_test @ small_train.T
    cross_large = large_test @ large_train.T
    noise_variance = 0.17
    covariance_small = kernel_small + noise_variance * np.eye(n_train)
    covariance_large = kernel_large + noise_variance * np.eye(n_train)
    posterior_mean_small = cross_small @ np.linalg.solve(covariance_small, target)
    posterior_mean_large = cross_large @ np.linalg.solve(covariance_large, target)
    posterior_covariance_small = (
        test_kernel_small
        - cross_small @ np.linalg.solve(covariance_small, cross_small.T)
    )
    posterior_covariance_large = (
        test_kernel_large
        - cross_large @ np.linalg.solve(covariance_large, cross_large.T)
    )
    sign_small, logdet_small = np.linalg.slogdet(covariance_small)
    sign_large, logdet_large = np.linalg.slogdet(covariance_large)
    if sign_small <= 0 or sign_large <= 0:
        raise ArithmeticError("GP observation covariance must be positive definite")
    log_evidence_small = -0.5 * (
        target @ np.linalg.solve(covariance_small, target)
        + logdet_small + n_train * math.log(2.0 * math.pi)
    )
    log_evidence_large = -0.5 * (
        target @ np.linalg.solve(covariance_large, target)
        + logdet_large + n_train * math.log(2.0 * math.pi)
    )
    return {
        "kernel_residual_max_abs": float(np.max(np.abs(kernel_small - kernel_large))),
        "prediction_residual_max_abs": float(np.max(np.abs(pred_small - pred_large))),
        "gp_posterior_mean_residual_max_abs": float(np.max(np.abs(
            posterior_mean_small - posterior_mean_large
        ))),
        "gp_posterior_covariance_residual_max_abs": float(np.max(np.abs(
            posterior_covariance_small - posterior_covariance_large
        ))),
        "gp_log_evidence_residual_abs": float(abs(log_evidence_small - log_evidence_large)),
        "gp_noise_variance": noise_variance,
        "small_parameters": p_small,
        "large_parameters": p_large,
        "statement": (
            "same protected Gram matrices give the same kernel-ridge predictor, "
            "GP evidence and posterior predictive law"
        ),
    }


def fixed_budget_pooled_rff_control(seed: int = 20260821) -> dict:
    """Regroup one finite NN--WZW dictionary as 3x32 or 8x12 atoms.

    A pooled linear readout only sees the 96 columns, so the two groupings are
    pathwise identical.  This falsifies any claim that the 3-versus-8 stream
    count alone improves learning at fixed total coefficient budget.  A gain
    requires field-specific constraints or nonlinear Wakimoto composites.
    """
    rng = np.random.default_rng(seed)
    total_parameters = 96
    su2_atoms = total_parameters // wakimoto_streams(2)["real_coefficient_streams"]
    su3_atoms = total_parameters // wakimoto_streams(3)["real_coefficient_streams"]
    su3 = ScalarizedWakimotoRFF(rng, 3, su3_atoms)
    dictionary = (su3.radial.copy(), su3.angle.copy(), su3.phase.copy())
    su2 = ScalarizedWakimotoRFF(
        rng, 2, su2_atoms, shared_dictionary=dictionary
    )
    points = random_worldsheet_points(rng, 96 + 512)
    phi2 = su2.transform(points)
    phi3 = su3.transform(points)
    feature_residual = float(np.max(np.abs(phi2 - phi3)))
    train = slice(0, 96)
    test = slice(96, None)
    target = np.sin(1.7 * points[:, 0]) * np.cos(0.9 * points[:, 1])
    w2 = ridge_weights(phi2[train], target[train], ridge=0.01)
    w3 = ridge_weights(phi3[train], target[train], ridge=0.01)
    prediction_residual = float(np.max(np.abs(
        phi2[test] @ w2 - phi3[test] @ w3
    )))
    return {
        "total_trainable_coefficients": total_parameters,
        "su2_grouping": {"streams": 3, "atoms_per_stream": su2_atoms},
        "su3_grouping": {"streams": 8, "atoms_per_stream": su3_atoms},
        "feature_matrix_residual_max_abs": feature_residual,
        "prediction_residual_max_abs": prediction_residual,
        "statement": (
            "after scalar whitening and unrestricted pooling, only the total atom "
            "count matters; stream grouping supplies no statistical advantage"
        ),
    }


def finite_budget_variance_criterion(
    variance_constant_su2: float = 1.0,
    variance_constant_su3: float = 1.0,
    total_amplitude_budget: int = 960,
) -> dict:
    """Criterion for a protected finite-feature kernel at fixed budget.

    Suppose architecture A has m_A amplitude streams and D_A atoms per stream,
    with p=m_A D_A total trained amplitudes.  If its protected empirical-kernel
    variance is V_A/D_A, then its RMS error is sqrt(m_A V_A/p).  Level--rank
    equality can fix the mean kernel, but it does not fix the fourth-moment
    constant V_A.  Therefore the SU(2)-sized realization wins only when
    ``3*V_2 < 8*V_3``.

    The separate pooled-RFF control is an important counterexample: there the
    streams are exchangeable and V_A scales inversely with m_A, so only the
    total atom count matters and regrouping gives no gain.
    """
    v2 = float(variance_constant_su2)
    v3 = float(variance_constant_su3)
    budget = int(total_amplitude_budget)
    if v2 < 0 or v3 < 0 or budget <= 0:
        raise ValueError("variance constants must be nonnegative and budget positive")
    rms2 = math.sqrt(3.0 * v2 / budget)
    rms3 = math.sqrt(8.0 * v3 / budget)
    return {
        "assumed_variance_constants": {"su2": v2, "su3": v3},
        "total_amplitude_budget": budget,
        "rms_kernel_error_proxy": {"su2": rms2, "su3": rms3},
        "su2_over_su3_rms_ratio": rms2 / rms3 if rms3 else None,
        "su2_more_efficient": 3.0 * v2 < 8.0 * v3,
        "exact_criterion": "3*V_SU2 < 8*V_SU3",
        "equal_constant_ratio": math.sqrt(3.0 / 8.0),
        "scope_warning": (
            "level--rank fixes neither V_SU2 nor V_SU3; they require the actual "
            "matched-sector Wakimoto feature maps and screening estimator"
        ),
    }


def optimal_stream_allocation(
    coefficients: np.ndarray,
    variances: np.ndarray,
    costs: np.ndarray,
    total_budget: float,
) -> dict:
    """Optimal independent-stream allocation for a linearized observable.

    For O=sum_a c_a mu_a, Var(mu_hat_a)=v_a/D_a and
    sum_a q_a D_a=P, the optimum is

        D_a = P |c_a| sqrt(v_a/q_a) / S,
        min Var(O_hat) = S^2/P,
        S = sum_a |c_a| sqrt(v_a q_a).

    For nonlinear Wakimoto composites this is only the delta-method leading
    term and must be augmented by cross-stream covariances.
    """
    c = np.asarray(coefficients, dtype=float)
    v = np.asarray(variances, dtype=float)
    q = np.asarray(costs, dtype=float)
    budget = float(total_budget)
    if c.shape != v.shape or c.shape != q.shape or c.ndim != 1:
        raise ValueError("coefficients, variances and costs must be same-length vectors")
    if np.any(v < 0) or np.any(q <= 0) or budget <= 0:
        raise ValueError("variances must be nonnegative; costs and budget positive")
    score = np.abs(c) * np.sqrt(v * q)
    total_score = float(np.sum(score))
    if total_score == 0.0:
        allocation = np.zeros_like(c)
        minimum_variance = 0.0
    else:
        allocation = budget * np.abs(c) * np.sqrt(v / q) / total_score
        minimum_variance = total_score**2 / budget
    return {
        "allocation": allocation.tolist(),
        "minimum_variance": minimum_variance,
        "budget_residual": float(abs(np.dot(q, allocation) - budget))
        if total_score else 0.0,
    }


def nested_ols_expected_risks(
    protected_dimension: int,
    unmatched_dimension: int,
    sample_size: int,
    noise_variance: float,
    mismatch_energy: float,
) -> dict:
    """Exact Gaussian-design OLS bias--variance crossover.

    Inputs split as x=(x_s,x_u) with independent standard-normal blocks of
    dimensions p and q, and the noiseless target is
    x_s beta + alpha x_u gamma.  ``mismatch_energy`` is
    A=alpha^2 ||gamma||^2.  Risks are expected squared errors to the noiseless
    target.  Test-label noise would add the same constant to both.
    """
    p = int(protected_dimension)
    q = int(unmatched_dimension)
    n = int(sample_size)
    sigma2 = float(noise_variance)
    mismatch = float(mismatch_energy)
    if p < 0 or q < 0 or sigma2 < 0 or mismatch < 0:
        raise ValueError("dimensions, noise variance and mismatch energy must be nonnegative")
    if n <= p + q + 1:
        raise ValueError("the stated underparameterized OLS formula needs n > p+q+1")
    full = sigma2 * (p + q) / (n - p - q - 1)
    small = mismatch + (sigma2 + mismatch) * p / (n - p - 1)
    threshold = sigma2 * q / (n - p - q - 1)
    return {
        "protected_dimension": p,
        "unmatched_dimension": q,
        "sample_size": n,
        "noise_variance": sigma2,
        "mismatch_energy": mismatch,
        "small_model_risk": small,
        "full_model_risk": full,
        "small_model_wins": mismatch < threshold,
        "exact_mismatch_energy_threshold": threshold,
        "risk_difference_small_minus_full": small - full,
    }


def stress_shifted_gamma_parameters(central_charge: float, tau: float) -> tuple[float, float, float]:
    """Shape, rate and lower-support shift for Gaussian-smeared chiral stress."""
    if central_charge <= 0 or tau <= 0:
        raise ValueError("central charge and smearing scale must be positive")
    shape = central_charge / 24.0
    rate = math.pi * tau**2
    shift = shape / rate
    return shape, rate, shift


def stress_bayesian_posterior_control(
    observations: tuple[float, ...] = (-0.02, 0.08, 0.12),
    observation_noise: float = 0.15,
    tau: float = 1.0,
    quadrature_order: int = 160,
) -> dict:
    """Honest positive-law Bayesian control in the aggregate stress sector.

    For independent factors, the Gaussian-smeared stress variables obey

        X_{c1} + X_{c2} =_d X_{c1+c2}.

    Here c1=9/5 and c2=16/5, so the child-product observable has exactly the
    c=5 shifted-Gamma prior of SU(6)_1.  A common Gaussian observation model
    therefore yields the same posterior for every dataset.  Independent
    generalized Gauss--Laguerre quadratures of the one-dimensional parent and
    two-dimensional child priors verify the evidence, mean and variance.

    This is SU(2)_3 x SU(3)_2 versus SU(6)_1, not SU(2)_3 in place of SU(3)_2,
    and the stress-law identity is generic to additive central charge.
    """
    if observation_noise <= 0 or quadrature_order < 8:
        raise ValueError("observation_noise must be positive and quadrature_order at least 8")
    y = np.asarray(observations, dtype=float)
    c2, c3 = 9.0 / 5.0, 16.0 / 5.0
    a2, rate2, shift2 = stress_shifted_gamma_parameters(c2, tau)
    a3, rate3, shift3 = stress_shifted_gamma_parameters(c3, tau)
    ap, ratep, shiftp = stress_shifted_gamma_parameters(c2 + c3, tau)
    if not np.isclose(rate2, rate3) or not np.isclose(rate2, ratep):
        raise AssertionError("the convolution requires the same smearing/rate")

    def likelihood(values: np.ndarray) -> np.ndarray:
        residual = y.reshape((-1,) + (1,) * values.ndim) - values
        return np.exp(-0.5 * np.sum(residual**2, axis=0) / observation_noise**2)

    parent_nodes, parent_weights = roots_genlaguerre(quadrature_order, ap - 1.0)
    parent_x = parent_nodes / ratep - shiftp
    parent_likelihood = likelihood(parent_x)
    parent_normalizer = float(np.sum(parent_weights * parent_likelihood) / math.exp(gammaln(ap)))
    parent_mean = float(
        np.sum(parent_weights * parent_likelihood * parent_x)
        / np.sum(parent_weights * parent_likelihood)
    )
    parent_second = float(
        np.sum(parent_weights * parent_likelihood * parent_x**2)
        / np.sum(parent_weights * parent_likelihood)
    )

    nodes2, weights2 = roots_genlaguerre(quadrature_order, a2 - 1.0)
    nodes3, weights3 = roots_genlaguerre(quadrature_order, a3 - 1.0)
    child_x = (
        nodes2[:, None] / rate2 + nodes3[None, :] / rate3 - shift2 - shift3
    )
    child_weights = weights2[:, None] * weights3[None, :]
    child_likelihood = likelihood(child_x)
    weighted_likelihood = child_weights * child_likelihood
    child_normalizer = float(
        np.sum(weighted_likelihood) / math.exp(gammaln(a2) + gammaln(a3))
    )
    child_mean = float(np.sum(weighted_likelihood * child_x) / np.sum(weighted_likelihood))
    child_second = float(
        np.sum(weighted_likelihood * child_x**2) / np.sum(weighted_likelihood)
    )
    parent_variance = parent_second - parent_mean**2
    child_variance = child_second - child_mean**2
    return {
        "observable": "Gaussian-smeared aggregate chiral stress",
        "central_charges": {"su2_3": c2, "su3_2": c3, "su6_1": c2 + c3},
        "shifted_gamma": {
            "child_shapes": [a2, a3],
            "parent_shape": ap,
            "shape_additivity_residual": abs(a2 + a3 - ap),
            "common_rate": ratep,
            "shift_additivity_residual": abs(shift2 + shift3 - shiftp),
        },
        "likelihood": {
            "type": "independent Gaussian observations conditional on one latent stress value",
            "observations": y.tolist(),
            "noise_standard_deviation": observation_noise,
        },
        "posterior": {
            "child_product": {
                "evidence_without_Gaussian_prefactor": child_normalizer,
                "mean": child_mean,
                "variance": child_variance,
            },
            "parent": {
                "evidence_without_Gaussian_prefactor": parent_normalizer,
                "mean": parent_mean,
                "variance": parent_variance,
            },
            "evidence_residual_abs": abs(child_normalizer - parent_normalizer),
            "mean_residual_abs": abs(child_mean - parent_mean),
            "variance_residual_abs": abs(child_variance - parent_variance),
            "analytic_equality": True,
        },
        "common_width_amplitude_streams": {
            "child_product": "11w",
            "direct_parent": "35w",
            "saving": "24w",
        },
        "scope_warning": (
            "exact positive Bayesian result for child product versus parent and one "
            "aggregate Virasoro observable; not SU(2) replacing SU(3), not the full "
            "WZW theory, and not a sampled finite-RFF-law identity"
        ),
    }


def parameterization_dynamics_control(
    stream_counts: tuple[int, ...] = (3, 8),
    steps: int = 600,
    learning_rate: float = 0.05,
) -> dict:
    """Same scalar initialization law, tunably different NTK and GD speed.

    f = s_m sum_i theta_i.  Choosing Var(theta_i)=1/(m*s_m^2)
    fixes Var(f)=1 for every m and scaling convention, while the scalar NTK is
    m*s_m^2.  Thus an output law does not identify training dynamics.
    """
    conventions = {
        "sum": lambda m: 1.0,
        "sqrt_normalized": lambda m: 1.0 / math.sqrt(m),
        "mean": lambda m: 1.0 / m,
    }
    target = 1.0
    records = []
    for name, scale_fn in conventions.items():
        for streams in stream_counts:
            scale = scale_fn(streams)
            ntk = streams * scale**2
            # Start at f=0 so the deterministic loss trajectory is exact.
            output = 0.0
            losses = []
            for _ in range(steps + 1):
                losses.append(0.5 * (output - target) ** 2)
                output -= learning_rate * ntk * (output - target)
            records.append({
                "convention": name,
                "streams": streams,
                "initialization_output_variance": 1.0,
                "per_parameter_initialization_variance": 1.0 / (streams * scale**2),
                "ntk": ntk,
                "losses": losses,
                "steps_to_loss_below_1e-3": next(
                    (index for index, loss in enumerate(losses) if loss < 1e-3), None
                ),
                "coefficient_updates_per_step": streams,
                "coefficient_updates_to_loss_below_1e-3": (
                    streams * next(
                        (index for index, loss in enumerate(losses) if loss < 1e-3),
                        steps + 1,
                    )
                ),
            })
    return {
        "learning_rate": learning_rate,
        "records": records,
        "statement": (
            "identical one-point output laws admit NTKs proportional to m, 1, or 1/m; "
            "level--rank output statistics alone cannot predict ordinary-GD speed"
        ),
    }


def plot_oracle_controls(payload: dict) -> None:
    """Plot learning and mismatch controls with two-standard-error bands."""
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    protected = payload["protected_learning"]["records"]
    mismatch = payload["mismatch_crossover"]["records"]
    colors = {"small": "#0072B2", "large": "#D55E00"}
    fig, axes = plt.subplots(1, 3, figsize=(16.0, 4.5))

    x = np.asarray([row["sample_size"] for row in protected], dtype=float)
    for model, label, color in (
        ("small", r"3-stream oracle ($SU(2)$ count)", colors["small"]),
        ("large_unconstrained", r"8-stream unconstrained ($SU(3)$ count)", colors["large"]),
    ):
        mean = np.asarray([row["test_mse_mean_se"][model][0] for row in protected])
        se = np.asarray([row["test_mse_mean_se"][model][1] for row in protected])
        axes[0].plot(x, mean, "o-", color=color, label=label)
        axes[0].fill_between(x, np.maximum(mean - 2 * se, 1e-12), mean + 2 * se,
                             color=color, alpha=0.18, linewidth=0)
    axes[0].set_xscale("log")
    axes[0].set_yscale("log")
    axes[0].set_xlabel("training examples")
    axes[0].set_ylabel("held-out MSE to noiseless target")
    axes[0].set_title("Protected oracle target")
    axes[0].grid(alpha=0.22, which="both")
    axes[0].legend(frameon=False, fontsize=8)

    alpha = np.asarray([row["mismatch_amplitude"] for row in mismatch])
    for model, key, label, color in (
        ("small", "small_test_mse_mean_se", "3-stream oracle", colors["small"]),
        ("large", "large_test_mse_mean_se", "8-stream unconstrained", colors["large"]),
    ):
        mean = np.asarray([row[key][0] for row in mismatch])
        se = np.asarray([row[key][1] for row in mismatch])
        for axis in axes[1:]:
            axis.plot(alpha, mean, "o-", color=color, label=label)
            axis.fill_between(alpha, np.maximum(mean - 2 * se, 1e-12), mean + 2 * se,
                              color=color, alpha=0.18, linewidth=0)
    axes[1].set_xlim(-0.003, 0.103)
    axes[1].set_yscale("log")
    axes[1].set_ylim(1.4e-3, 1.5e-2)
    axes[1].axvspan(0.03, 0.05, color="#777777", alpha=0.14,
                    label="clear-reversal interval")
    axes[1].set_xlabel("unmatched-sector amplitude $\\alpha$")
    axes[1].set_ylabel("held-out MSE")
    axes[1].set_title("Compatibility boundary (zoom)")
    axes[1].grid(alpha=0.22)
    axes[1].legend(frameon=False, fontsize=8)

    axes[2].set_yscale("log")
    axes[2].set_xlabel("unmatched-sector amplitude $\\alpha$")
    axes[2].set_ylabel("held-out MSE")
    axes[2].set_title("Mismatch bias dominates")
    axes[2].grid(alpha=0.22, which="both")
    axes[2].legend(frameon=False, fontsize=8)
    fig.suptitle(
        "Oracle nested NN--WZW tangent surrogate (conditional, not a two-sided physical simulation)",
        fontsize=12,
    )
    fig.tight_layout()
    for extension in ("png", "pdf"):
        fig.savefig(
            FIGURE_DIR / f"oracle_learning_and_mismatch.{extension}",
            dpi=220 if extension == "png" else None,
            bbox_inches="tight",
        )
    plt.close(fig)


def plot_parameterization_control(payload: dict) -> None:
    """Show how scaling changes GD despite an identical initialization law."""
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    rows = payload["parameterization_dynamics"]["records"]
    fig, axes = plt.subplots(1, 2, figsize=(11.3, 4.4))
    styles = {3: "-", 8: "--"}
    colors = {"sum": "#0072B2", "sqrt_normalized": "#009E73", "mean": "#D55E00"}
    labels = {"sum": "sum", "sqrt_normalized": r"$1/\sqrt{m}$", "mean": r"$1/m$"}
    for row in rows:
        steps = np.arange(len(row["losses"]))
        loss = np.asarray(row["losses"])
        axes[0].semilogy(
            steps, loss, linestyle=styles[row["streams"]], color=colors[row["convention"]],
            label=f"{labels[row['convention']]}, m={row['streams']}",
        )
        work = steps * row["streams"]
        axes[1].semilogy(
            work, loss, linestyle=styles[row["streams"]], color=colors[row["convention"]],
            label=f"{labels[row['convention']]}, m={row['streams']}",
        )
    for axis, xlabel in zip(axes, ("gradient steps", "coefficient updates (work proxy)")):
        axis.axhline(1e-3, color="#777777", linewidth=1.0, alpha=0.7)
        axis.set_xlabel(xlabel)
        axis.set_ylabel("squared loss / 2")
        axis.grid(alpha=0.22, which="both")
        axis.legend(frameon=False, fontsize=8, ncol=2)
        axis.set_ylim(5e-13, 1.0)
    axes[0].set_title("Same output law, different NTK")
    axes[1].set_title("Step speed is not compute efficiency")
    fig.tight_layout()
    for extension in ("png", "pdf"):
        fig.savefig(
            FIGURE_DIR / f"parameterization_dynamics.{extension}",
            dpi=220 if extension == "png" else None,
            bbox_inches="tight",
        )
    plt.close(fig)


def plot_noise_sweep(payload: dict) -> None:
    """Plot sample-size learning curves across the paired noise sweep."""
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    runs = payload["protected_noise_sweep"]["runs"]
    fig, axes = plt.subplots(2, 2, figsize=(11.6, 8.3), sharex=True, sharey=False)
    colors = {"small": "#0072B2", "large_unconstrained": "#D55E00"}
    labels = {
        "small": "3-stream oracle",
        "large_unconstrained": "8-stream unconstrained",
    }
    for axis, run in zip(axes.flat, runs):
        records = run["records"]
        x = np.asarray([row["sample_size"] for row in records], dtype=float)
        for model in ("small", "large_unconstrained"):
            mean = np.asarray([row["test_mse_mean_se"][model][0] for row in records])
            se = np.asarray([row["test_mse_mean_se"][model][1] for row in records])
            axis.plot(x, mean, "o-", color=colors[model], label=labels[model])
            axis.fill_between(
                x, np.maximum(mean - 2 * se, 1e-20), mean + 2 * se,
                color=colors[model], alpha=0.18, linewidth=0,
            )
        axis.set_xscale("log")
        axis.set_yscale("log")
        axis.set_title(rf"label noise $\sigma={run['noise_standard_deviation']:g}$")
        axis.grid(alpha=0.22, which="both")
    for axis in axes[-1, :]:
        axis.set_xlabel("training examples")
    for axis in axes[:, 0]:
        axis.set_ylabel("held-out MSE to noiseless target")
    axes[0, 0].legend(frameon=False, fontsize=8)
    fig.suptitle(
        "Noise/sample phase diagram for the conditional oracle NN--WZW tangent model",
        fontsize=12,
    )
    fig.tight_layout()
    for extension in ("png", "pdf"):
        fig.savefig(
            FIGURE_DIR / f"protected_noise_sample_sweep.{extension}",
            dpi=220 if extension == "png" else None,
            bbox_inches="tight",
        )
    plt.close(fig)


def build_payload(quick: bool = False) -> dict:
    """Run all controls and return a JSON-serializable result bundle."""
    protected_kwargs = {}
    mismatch_kwargs = {}
    noise_sweep_kwargs = {}
    if quick:
        protected_kwargs = {
            "seeds": 8,
            "sample_sizes": (24, 64, 128, 256),
        }
        mismatch_kwargs = {"seeds": 8}
        noise_sweep_kwargs = {"seeds": 4, "sample_sizes": (32, 64, 128, 256)}
    payload = {
        "scope_warning": (
            "The numerical learning tasks use annular scalar columns and the formal "
            "su(2)/su(3) amplitude-slot counts, but an oracle nested "
            "duality map; they are controls for a future two-sided implementation, "
            "not evidence that the absent SU(3)_2 Wakimoto network realizes the map. "
            "There is no physical inclusion of three SU(2) streams into eight SU(3) "
            "streams; the matched sector is j=1 <-> (1,1) with reversed chirality."
        ),
        "training_interpretation_warning": (
            "The production NN--WZW calculations integrate the Gaussian base "
            "coefficients by Wick's theorem. Optimizing those coefficients changes "
            "the vacuum ensemble unless Ward/KZ constraints are enforced. A future "
            "physical control should freeze complete Wakimoto features and train an "
            "external readout, or condition a protected positive observable. The "
            "surrogate experiments here freeze only annular scalar columns."
        ),
        "inventories": {"su2": wakimoto_streams(2), "su3": wakimoto_streams(3)},
        "parameter_counts_at_D_equals_6": {
            "su2": wakimoto_parameter_counts(2, 6),
            "su3": wakimoto_parameter_counts(3, 6),
        },
        "matched_sector": {
            "su2_3": {"label": [2], "spin": 1, "conformal_weight": 2.0 / 5.0},
            "su3_2": {"label": [1, 1], "conformal_weight": 3.0 / 5.0},
            "map": "Fibonacci fusion/braiding with orientation reversal (complex conjugation)",
            "repository_gap": (
                "no dynamical SU(3)_2 Wakimoto RFF and no two-sided matched screened block"
            ),
        },
        "identical_kernel": identical_kernel_control(),
        "stress_bayesian_posterior": stress_bayesian_posterior_control(),
        "fixed_budget_pooled_rff": fixed_budget_pooled_rff_control(),
        "finite_budget_variance_criterion": finite_budget_variance_criterion(),
        "optimal_allocation_example": optimal_stream_allocation(
            coefficients=np.ones(3) / math.sqrt(3.0),
            variances=np.ones(3),
            costs=np.ones(3),
            total_budget=96.0,
        ),
        "nested_ols_example": nested_ols_expected_risks(
            protected_dimension=18,
            unmatched_dimension=30,
            sample_size=128,
            noise_variance=0.15**2,
            mismatch_energy=0.0,
        ),
        "parameterization_dynamics": parameterization_dynamics_control(),
        "protected_learning": protected_learning_experiment(**protected_kwargs),
        "protected_noise_sweep": protected_noise_sweep_experiment(**noise_sweep_kwargs),
        "mismatch_crossover": mismatch_crossover_experiment(**mismatch_kwargs),
    }
    return payload


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--quick", action="store_true",
        help="use eight paired seeds and a reduced sample-size grid",
    )
    parser.add_argument("--quiet", action="store_true", help="suppress the JSON summary")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    payload = build_payload(quick=args.quick)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    plot_oracle_controls(payload)
    plot_parameterization_control(payload)
    plot_noise_sweep(payload)
    if not args.quiet:
        protected = payload["protected_learning"]
        print(json.dumps({
            "output": str(OUT),
            "figure_directory": str(FIGURE_DIR),
            "scope_warning": payload["scope_warning"],
            "identical_kernel": payload["identical_kernel"],
            "stress_bayesian_posterior": payload["stress_bayesian_posterior"],
            "protected_first_sample_size_below_mse_1e-2": (
                protected["first_sample_size_with_mean_test_mse_below_1e-2"]
            ),
            "mismatch_crossover_brackets": payload["mismatch_crossover"]["crossover_brackets"],
        }, indent=2))


if __name__ == "__main__":
    main()
