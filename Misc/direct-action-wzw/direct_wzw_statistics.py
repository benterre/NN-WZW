"""Measured-data estimators for direct matrix neural-network WZW experiments.

This module has no group, level, or theoretical central-charge inputs.  Its
synthetic tests check estimators, not the existence of a WZW continuum limit.
All sample arrays start with (chains, samples).  Complex covariance matrices
pack all real components followed by all imaginary components.  Equal-sized
contiguous blocks are deleted across chains; choose blocks longer than the
measured autocorrelation time and check errors at more than one block size.
"""

from __future__ import annotations

import numpy as np


def _complex_vector(value):
    array = np.asarray(value, dtype=np.complex128)
    return np.concatenate((array.real.ravel(), array.imag.ravel()))


def _jackknife_covariance(replicas, complex_values=True):
    replicas = np.asarray(replicas)
    count = len(replicas)
    if complex_values:
        flat = np.asarray([_complex_vector(item) for item in replicas])
    else:
        flat = replicas.reshape(count, -1).astype(float)
    differences = flat - flat.mean(axis=0)
    return (count - 1.0) / count * differences.T @ differences


def _checked_samples(observables, phases, block_size):
    phases = np.asarray(phases, dtype=np.complex128)
    observables = np.asarray(observables, dtype=np.complex128)
    if phases.ndim != 2 or observables.shape[:2] != phases.shape:
        raise ValueError("Sample axes must be (chains, samples), matching phases.")
    if observables.ndim < 2 or min(phases.shape) == 0:
        raise ValueError("At least one nonempty chain is required.")
    if not np.all(np.isfinite(phases)) or not np.all(np.isfinite(observables)):
        raise ValueError("Samples and phases must be finite.")
    if not np.allclose(np.abs(phases), 1.0, rtol=1e-6, atol=1e-8):
        raise ValueError("phases must have unit modulus; these are phase estimators.")
    if isinstance(block_size, bool) or not isinstance(block_size, (int, np.integer)):
        raise ValueError("block_size must be a positive integer.")
    chains, samples = phases.shape
    if block_size <= 0 or samples % block_size:
        raise ValueError("block_size must divide samples per chain exactly.")
    blocks = chains * (samples // block_size)
    if blocks < 4:
        raise ValueError("At least four equal contiguous blocks are required.")
    return observables, phases, blocks


def _ratio_statistics(observables, phases, block_size, min_phase_snr):
    observables, phases, blocks = _checked_samples(observables, phases, block_size)
    shape = observables.shape[2:]
    flattened = observables.reshape(*phases.shape, -1)
    weighted = flattened * phases[..., None]
    block_numerators = weighted.reshape(blocks, block_size, -1).sum(axis=1)
    block_denominators = phases.reshape(blocks, block_size).sum(axis=1)
    numerator = block_numerators.sum(axis=0)
    denominator = block_denominators.sum()
    leave_denominators = denominator - block_denominators
    sample_count = phases.size
    phase_mean = denominator / sample_count
    phase_replicas = leave_denominators / (sample_count - block_size)
    phase_covariance = _jackknife_covariance(phase_replicas)
    phase_error = float(np.sqrt(max(0.0, np.trace(phase_covariance))))
    if phase_error == 0:
        phase_snr = float("inf") if abs(phase_mean) > 0 else 0.0
    else:
        phase_snr = float(abs(phase_mean) / phase_error)
    reasons = []
    if not np.isfinite(min_phase_snr) or min_phase_snr <= 0:
        raise ValueError("min_phase_snr must be positive and finite.")
    if phase_snr < min_phase_snr:
        reasons.append("average_phase_below_required_signal_to_noise")
    # This is a hard failure, not a replacement/clipping of the denominator.
    tolerance = np.finfo(float).eps * sample_count * 8
    if abs(denominator) <= tolerance or np.any(np.abs(leave_denominators) <= tolerance):
        reasons.append("unresolved_reweighting_denominator")
        estimate = np.full(shape, np.nan + 1j * np.nan, dtype=complex)
        replicas = np.full((blocks,) + shape, np.nan + 1j * np.nan, dtype=complex)
    else:
        estimate = (numerator / denominator).reshape(shape)
        replicas = ((numerator - block_numerators) / leave_denominators[:, None])
        replicas = replicas.reshape((blocks,) + shape)
    covariance = _jackknife_covariance(replicas)
    return {
        "estimate": estimate,
        "jackknife_replicas": replicas,
        "covariance": covariance,
        "covariance_order": "real_flat_then_imaginary_flat",
        "phase_mean": complex(phase_mean),
        "phase_error": phase_error,
        "phase_covariance": phase_covariance,
        "phase_snr": phase_snr,
        "minimum_phase_snr": float(min_phase_snr),
        "block_size": int(block_size),
        "block_count": int(blocks),
        "sample_count": int(sample_count),
        "valid": not reasons,
        "invalid_reasons": reasons,
        "uncertainty_method": "delete_one_equal_contiguous_block_jackknife",
    }


def reweight(observables, phases, block_size, min_phase_snr=3.0):
    """Estimate <O phase>/<phase> and its full complex block covariance.

    ``valid`` only concerns phase resolution and ratio arithmetic. It does not
    certify equilibration, block length, regulator convergence, or a field
    theory. A low phase SNR invalidates inference even if a ratio is finite.
    """
    return _ratio_statistics(observables, phases, block_size, min_phase_snr)


def connected_tt(stress, phases, pairs, block_size, min_phase_snr=3.0):
    """Connected <T_i T_j>-<T_i><T_j>, without complex conjugating T_j.

    Disconnected terms are recomputed within every delete-block replicate.
    ``stress`` has shape (chains, samples, positions), ``pairs`` (P, 2).
    """
    stress = np.asarray(stress, dtype=np.complex128)
    pairs = np.asarray(pairs)
    if stress.ndim != 3 or pairs.ndim != 2 or pairs.shape[1] != 2 or not len(pairs):
        raise ValueError("stress must be 3D and pairs a nonempty (P, 2) array.")
    if not np.issubdtype(pairs.dtype, np.integer):
        raise ValueError("Pair indices must be integers.")
    if np.any(pairs < 0) or np.any(pairs >= stress.shape[2]):
        raise ValueError("Pair indices are outside stress positions.")
    left, right = stress[..., pairs[:, 0]], stress[..., pairs[:, 1]]
    observables = np.stack((left * right, left, right), axis=-1)
    result = _ratio_statistics(observables, phases, block_size, min_phase_snr)
    raw = result["estimate"]
    replicas = result["jackknife_replicas"]
    result["one_point_left"] = raw[..., 1].copy()
    result["one_point_right"] = raw[..., 2].copy()
    result["uncentered_pair"] = raw[..., 0].copy()
    result["estimate"] = raw[..., 0] - raw[..., 1] * raw[..., 2]
    result["jackknife_replicas"] = replicas[..., 0] - replicas[..., 1] * replicas[..., 2]
    result["covariance"] = _jackknife_covariance(result["jackknife_replicas"])
    result["pairs"] = pairs.copy()
    result["observable"] = "connected_holomorphic_stress_tensor_pair"
    return result


def autocorrelation_ess(traces):
    """Real traces: pooled within-chain autocovariance and positive-pair ESS.

    Geyer's initial-positive sequence is made nonincreasing. ESS is capped at
    the sample count. It estimates precision inside sampled regions; examine
    split R-hat separately for between-chain disagreement. Do not concatenate
    chains before estimating autocorrelation.
    """
    traces = np.asarray(traces)
    if np.iscomplexobj(traces):
        raise ValueError("Pass a real component explicitly for autocorrelation.")
    traces = traces.astype(float)
    if traces.ndim == 1:
        traces = traces[None, :]
    if traces.ndim != 2 or traces.shape[0] == 0 or traces.shape[1] < 4 or not np.all(np.isfinite(traces)):
        raise ValueError("Finite real traces with at least four samples are required.")
    chains, samples = traces.shape
    centered = traces - traces.mean(axis=1, keepdims=True)
    transform_size = 1 << (2 * samples - 1).bit_length()
    frequencies = np.fft.rfft(centered, n=transform_size, axis=1)
    autocovariance = np.fft.irfft(frequencies * frequencies.conj(), n=transform_size, axis=1)
    autocovariance = autocovariance[:, :samples].mean(axis=0) / samples
    if autocovariance[0] <= 0:
        return {"ess": float(chains * samples), "tau_int": 1.0,
                "retained_lags": 0, "constant_within_chains": True,
                "method": "initial_positive_monotone_pair_sequence"}
    rho = autocovariance / autocovariance[0]
    pair_sum = 0.0
    previous = float("inf")
    retained_lags = 0
    for lag in range(0, samples - 1, 2):
        pair = float(rho[lag] + rho[lag + 1])
        if pair <= 0:
            break
        pair = min(pair, previous)
        pair_sum += pair
        previous = pair
        retained_lags = lag + 1
    tau = max(1.0, -1.0 + 2.0 * pair_sum)
    return {"ess": float(chains * samples / tau), "tau_int": float(tau),
            "retained_lags": retained_lags, "constant_within_chains": False,
            "method": "initial_positive_monotone_pair_sequence"}


def split_rhat(traces):
    """Ordinary split R-hat for real scalar traces from at least two chains.

    This is not rank-normalized R-hat. For odd lengths, the middle sample is
    omitted when splitting. Constant chains at distinct values give infinity;
    entirely identical constant chains give NaN, since mixing is untestable.
    """
    traces = np.asarray(traces)
    if np.iscomplexobj(traces):
        raise ValueError("Pass a real component explicitly for split R-hat.")
    traces = traces.astype(float)
    if traces.ndim != 2 or traces.shape[0] < 2 or traces.shape[1] < 4:
        raise ValueError("R-hat requires at least two chains and four samples.")
    if not np.all(np.isfinite(traces)):
        raise ValueError("R-hat traces must be finite.")
    half = traces.shape[1] // 2
    split = np.concatenate((traces[:, :half], traces[:, -half:]), axis=0)
    within = np.var(split, axis=1, ddof=1).mean()
    between = half * np.var(split.mean(axis=1), ddof=1)
    if within == 0:
        return float("inf") if between > 0 else float("nan")
    pooled = (half - 1.0) / half * within + between / half
    return float(np.sqrt(pooled / within))


def _invalid_fit(reasons, indices=None, **diagnostics):
    return {"valid": False, "invalid_reasons": list(reasons),
            "central_charge_validated": False, "c_estimate": float("nan"),
            "c_error": float("nan"), "selected_indices": indices,
            **diagnostics}


def fit_central_charge(correlator_result, separations, *, include_intercept=False,
                       include_subleading=False,
                       min_distance=None, max_distance=None, min_points=4,
                       covariance_rcond=1e-8, max_reduced_chi2=5.0,
                       sampling_diagnostics=None, min_ess=50.0, max_rhat=1.05):
    """GLS fit to C_TT(z)=c/(2 z**4), using only measured correlations.

    The real parameter c is fitted jointly to real and imaginary observations.
    Optional complex amplitudes multiplying z**-2 and a constant probe local
    finite-surface terms. They do not model a general compact-surface global
    correlator. Eigenvalue truncation regularizes the
    measured covariance; covariance and design ranks are reported. The same
    fitted covariance is used in each jackknife replica to propagate errors.

    ``sampling_diagnostics`` must contain measured ``minimum_ess`` and
    ``maximum_split_rhat`` for relevant nonconstant traces. Missing diagnostics
    leave an exploratory fit invalid. Passing gates certifies this fit only:
    ``central_charge_validated`` always remains False because continuum,
    stress normalization, fit-window, and blocking studies are external.
    This plane form must not be used as a global torus/higher-genus formula.
    """
    z = np.asarray(separations, dtype=np.complex128)
    values = np.asarray(correlator_result["estimate"], dtype=complex)
    replicas = np.asarray(correlator_result["jackknife_replicas"], dtype=complex)
    covariance = np.asarray(correlator_result["covariance"], dtype=float)
    if z.ndim != 1 or values.shape != z.shape or replicas.ndim != 2 or replicas.shape[1:] != z.shape:
        raise ValueError("separations and correlator estimates must be matching vectors.")
    if covariance.shape != (2 * len(z), 2 * len(z)):
        raise ValueError("Expected full real/imaginary covariance of shape (2P, 2P).")
    if not np.all(np.isfinite(z)) or np.any(np.abs(z) == 0):
        raise ValueError("Separations must be finite and nonzero.")
    if not isinstance(min_points, (int, np.integer)) or min_points < 2:
        raise ValueError("min_points must be an integer of at least two.")
    if not (0 < covariance_rcond < 1) or not np.isfinite(max_reduced_chi2) or max_reduced_chi2 <= 0:
        raise ValueError("Invalid covariance cutoff or chi-squared threshold.")
    if not np.isfinite(min_ess) or min_ess <= 0 or not np.isfinite(max_rhat) or max_rhat <= 0:
        raise ValueError("ESS and R-hat thresholds must be positive and finite.")
    distances = np.abs(z)
    mask = np.ones(len(z), dtype=bool)
    if min_distance is not None:
        if not np.isfinite(min_distance) or min_distance < 0:
            raise ValueError("min_distance must be finite and nonnegative.")
        mask &= distances >= min_distance
    if max_distance is not None:
        if not np.isfinite(max_distance) or max_distance <= 0:
            raise ValueError("max_distance must be positive and finite.")
        mask &= distances <= max_distance
    indices = np.flatnonzero(mask)
    reasons = list(correlator_result.get("invalid_reasons", []))
    if not correlator_result.get("valid", False) and not reasons:
        reasons.append("input_correlator_invalid")
    parameter_count = 1 + 2 * bool(include_subleading) + 2 * bool(include_intercept)
    if len(indices) < max(min_points, parameter_count + 1):
        return _invalid_fit(reasons + ["too_few_points_in_fit_window"], indices)
    if not (np.all(np.isfinite(values)) and np.all(np.isfinite(replicas))
            and np.all(np.isfinite(covariance))):
        return _invalid_fit(reasons + ["nonfinite_measured_correlator"], indices)
    if len(replicas) < 4:
        return _invalid_fit(reasons + ["too_few_jackknife_replicas"], indices)
    if sampling_diagnostics is None:
        reasons.append("sampling_diagnostics_missing")
    else:
        ess = float(sampling_diagnostics.get("minimum_ess", np.nan))
        rhat = float(sampling_diagnostics.get("maximum_split_rhat", np.nan))
        if not np.isfinite(ess) or ess < min_ess:
            reasons.append("insufficient_effective_samples")
        if not np.isfinite(rhat) or rhat > max_rhat:
            reasons.append("chains_not_demonstrated_to_agree")
    packed_indices = np.concatenate((indices, indices + len(z)))
    selected_covariance = covariance[np.ix_(packed_indices, packed_indices)]
    selected_covariance = (selected_covariance + selected_covariance.T) / 2
    eigenvalues, eigenvectors = np.linalg.eigh(selected_covariance)
    largest = float(eigenvalues[-1])
    if largest <= 0:
        return _invalid_fit(reasons + ["zero_or_negative_measured_covariance"], indices,
                            covariance_rank=0)
    cutoff = largest * covariance_rcond
    if eigenvalues[0] < -max(cutoff, largest * 1e-12):
        return _invalid_fit(reasons + ["measured_covariance_not_positive_semidefinite"], indices)
    retained = eigenvalues > cutoff
    rank = int(retained.sum())
    whiten = (eigenvectors[:, retained] / np.sqrt(eigenvalues[retained])).T
    predictor = 1.0 / (2.0 * z[indices] ** 4)
    columns = [_complex_vector(predictor)]
    parameter_names = ["c"]
    if include_subleading:
        subleading_predictor = z[indices] ** -2
        columns.extend((_complex_vector(subleading_predictor),
                        _complex_vector(1j * subleading_predictor)))
        parameter_names.extend(("subleading_real", "subleading_imaginary"))
    if include_intercept:
        columns.extend((_complex_vector(np.ones(len(indices))),
                        _complex_vector(1j * np.ones(len(indices)))))
        parameter_names.extend(("intercept_real", "intercept_imaginary"))
    design = np.column_stack(columns)
    whitened_design = whiten @ design
    design_rank = int(np.linalg.matrix_rank(whitened_design))
    parameter_count = design.shape[1]
    common = {"covariance_rank": rank, "covariance_dimension": 2 * len(indices),
              "covariance_eigenvalues": eigenvalues, "covariance_cutoff": cutoff,
              "covariance_regularization": "truncated_eigenvalue_pseudoinverse",
              "covariance_condition_retained": float(largest / eigenvalues[retained][0]),
              "design_rank": design_rank, "parameter_count": parameter_count}
    if design_rank < parameter_count or rank <= parameter_count:
        return _invalid_fit(reasons + ["insufficient_measured_covariance_or_design_rank"], indices, **common)
    solver = np.linalg.pinv(whitened_design) @ whiten
    packed_value = _complex_vector(values[indices])
    parameters = solver @ packed_value
    parameter_replicas = np.asarray([solver @ _complex_vector(item[indices]) for item in replicas])
    parameter_covariance = _jackknife_covariance(parameter_replicas, complex_values=False)
    residual = whiten @ (packed_value - design @ parameters)
    chi2 = float(residual @ residual)
    dof = rank - parameter_count
    reduced_chi2 = chi2 / dof
    if reduced_chi2 > max_reduced_chi2:
        reasons.append("stress_correlator_fit_fails_chi_squared_gate")
    if rank < 2 * len(indices):
        # Truncated modes cannot silently hide a gross deterministic mismatch.
        null_projection = eigenvectors[:, ~retained].T @ (packed_value - design @ parameters)
        scale = max(1.0, float(np.linalg.norm(packed_value)))
        null_tolerance = max(np.sqrt(cutoff) * 5.0, np.finfo(float).eps * scale * 100)
        if np.any(np.abs(null_projection) > null_tolerance):
            reasons.append("model_mismatch_in_discarded_covariance_modes")
    result = {"valid": not reasons, "invalid_reasons": reasons,
              "central_charge_validated": False,
              "c_estimate": float(parameters[0]),
              "c_error": float(np.sqrt(max(0.0, parameter_covariance[0, 0]))),
              "parameters": parameters, "parameter_covariance": parameter_covariance,
              "parameter_names": parameter_names,
              "parameter_jackknife_replicas": parameter_replicas,
              "include_intercept": bool(include_intercept),
              "include_subleading": bool(include_subleading),
              "chi2": chi2, "degrees_of_freedom": dof, "reduced_chi2": reduced_chi2,
              "selected_indices": indices, "minimum_distance": float(distances[indices].min()),
              "maximum_distance": float(distances[indices].max()),
              "sampling_diagnostics": sampling_diagnostics, **common}
    for name, offset, enabled in (("subleading", 1, include_subleading),
                                  ("intercept", 1 + 2 * bool(include_subleading), include_intercept)):
        if not enabled:
            continue
        nuisance = parameters[offset:offset + 2]
        nuisance_covariance = parameter_covariance[offset:offset + 2, offset:offset + 2]
        result[name] = complex(nuisance[0], nuisance[1])
        result[name + "_error"] = float(np.sqrt(max(0.0, np.trace(nuisance_covariance))))
        result[name + "_signal_to_noise"] = float(np.sqrt(max(0.0,
            nuisance @ np.linalg.pinv(nuisance_covariance) @ nuisance)))
    result["finite_box_contamination_flag"] = any(
        result.get(name + "_signal_to_noise", 0.0) > 3.0
        for name in ("subleading", "intercept"))
    return result


def compare_fit_windows(fits, sigma_threshold=3.0):
    """Compare correlated fitted c values using their shared jackknife blocks.

    Every pair of windows is compared. Fits must come from the same ensemble
    and identical block ordering. This
    tests window compatibility only and never validates a central charge.
    """
    if len(fits) < 2 or not np.isfinite(sigma_threshold) or sigma_threshold <= 0:
        raise ValueError("At least two fits and a positive threshold are required.")
    comparisons = []
    all_valid = all(item.get("valid", False) for item in fits)
    pairs = ((left, right) for left in range(len(fits)) for right in range(left + 1, len(fits)))
    for left_index, right_index in pairs:
        left, right = fits[left_index], fits[right_index]
        if "parameter_jackknife_replicas" not in left or "parameter_jackknife_replicas" not in right:
            comparisons.append({"compatible": False, "reason": "missing_fit_replicas"})
            continue
        lrep = np.asarray(left["parameter_jackknife_replicas"])[:, 0]
        rrep = np.asarray(right["parameter_jackknife_replicas"])[:, 0]
        if lrep.shape != rrep.shape:
            raise ValueError("Window fits must use identical jackknife blocks.")
        error = float(np.sqrt(max(0.0, _jackknife_covariance(lrep - rrep, False)[0, 0])))
        difference = float(left["c_estimate"] - right["c_estimate"])
        zscore = abs(difference) / error if error > 0 else (0.0 if difference == 0 else float("inf"))
        comparisons.append({"left_index": left_index, "right_index": right_index,
                            "difference": difference, "error": error,
                            "sigma_distance": zscore, "compatible": zscore <= sigma_threshold})
    return {"window_compatible": bool(all_valid and all(x["compatible"] for x in comparisons)),
            "comparisons": comparisons, "central_charge_validated": False}


def central_charge_closure(left_mean, left_error, right_mean, right_error,
                           parent_mean, parent_error, *, sigma_threshold=3.0):
    """Test c_left+c_right-c_parent=0 for three independently sampled theories.

    Inputs are measured means and standard errors. No predicted charges or
    target constants are accepted. Compatibility of this necessary condition
    is not evidence sufficient to establish level-rank duality.
    """
    numbers = np.asarray([left_mean, left_error, right_mean, right_error,
                          parent_mean, parent_error, sigma_threshold], dtype=float)
    if not np.all(np.isfinite(numbers)) or min(left_error, right_error, parent_error) <= 0:
        raise ValueError("Measured values must be finite and errors strictly positive.")
    if sigma_threshold <= 0:
        raise ValueError("sigma_threshold must be positive.")
    residual = float(left_mean + right_mean - parent_mean)
    error = float(np.sqrt(left_error ** 2 + right_error ** 2 + parent_error ** 2))
    sigma = float(abs(residual) / error)
    return {"closure_residual": residual, "closure_error": error,
            "sigma_distance": sigma, "sigma_threshold": float(sigma_threshold),
            "compatible": bool(sigma <= sigma_threshold),
            "assumes_independently_sampled_theories": True,
            "duality_validated": False}
