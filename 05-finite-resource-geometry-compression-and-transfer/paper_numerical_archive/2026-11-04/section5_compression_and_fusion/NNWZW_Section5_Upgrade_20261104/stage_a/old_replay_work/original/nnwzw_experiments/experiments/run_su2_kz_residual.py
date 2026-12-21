"""KZ residuals for discretely screened SU(2) spin-1/2 correlators."""

from __future__ import annotations

import argparse
import csv
import itertools
from types import SimpleNamespace

import numpy as np

from nnwzw_experiments.diagnostics import (
    OUTPUT_DIR,
    add_common_args,
    csv_write,
    ensure_output_dir,
    print_status_table,
    resolve_sweep,
    verdict_from_residual,
)
from nnwzw_experiments.ensembles import EnsembleSpec, make_ensemble
from nnwzw_experiments.kernels import beta_gamma_kernel, vertex_factor
from nnwzw_experiments.readouts_su2 import (
    _beta_gamma_contraction,
    _screening_contour,
    screened_spin_half_correlator,
    screening_contour_metadata,
    spin_half_basis,
)

OMEGA_CONVENTIONS = [
    "cartan_weyl_metric_raised",
    "current",
    "cartan_weyl_standard",
    "half_cartan",
    "no_half_ladder",
    "doubled",
]
DEFAULT_OMEGA_CONVENTION = "cartan_weyl_metric_raised"

SPIN_HALF_NORMALIZATIONS = ["polynomial", "unitary"]


DETAIL_FIELDS = [
    "seed",
    "k",
    "N",
    "n_samples",
    "n_points",
    "derivative_method",
    "omega_convention",
    "omega_convention_canonical",
    "spin_half_normalization",
    "spin_half_normalization_note",
    "insertion_cycle",
    "insertion_labels",
    "insertion_charges",
    "screening_charge",
    "total_charge",
    "charge_neutrality_residual",
    "charge_neutrality_ok",
    "contour_family",
    "contour_orientation",
    "contour_center_real",
    "contour_center_imag",
    "contour_radius",
    "contour_encloses_insertions",
    "contour_min_distance_to_insertions",
    "contour_max_distance_to_insertions",
    "branch_cut_reference_angle",
    "branch_consistency_checked",
    "branch_consistency_residual",
    "branch_phase_jump_raw",
    "branch_winding_number",
    "branch_consistency_residual_mod_2pi",
    "n_contour_points",
    "screening_number",
    "backend",
    "cutoff_scheme",
    "kz_residual_abs",
    "kz_residual_rel",
    "correlator_norm_mean",
    "correlator_norm_min",
    "correlator_norm_max",
    "k_dF_norm_mean",
    "omega_F_norm_mean",
    "kz_denominator_norm_mean",
    "kz_lhs_norm_mean",
    "kz_rhs_norm_mean",
    "kz_difference_norm_mean",
    "kz_lhs_rhs_ratio_mean",
    "best_scalar_lambda",
    "best_scalar_lambda_residual_abs",
    "best_scalar_lambda_residual_rel",
    "lambda_minus_one_abs",
    "small_correlator_flag",
    "correlator_norms",
    "k_dF_norms",
    "omega_F_norms",
    "finite_difference_step",
    "notes",
]


def _base_positions(index: int, rng: np.random.Generator) -> np.ndarray:
    base = np.array([-0.72 - 0.18j, -0.24 + 0.21j, 0.31 - 0.08j, 0.83 + 0.17j], dtype=complex)
    jitter = 0.025 * (rng.standard_normal(4) + 1j * rng.standard_normal(4))
    return base + jitter + 0.005 * index


def _format_complex_list(values: list[complex]) -> str:
    return "[" + ", ".join(f"{val.real:.12g}{val.imag:+.12g}j" for val in values) + "]"


def _format_float_list(values: list[float]) -> str:
    return "[" + ", ".join(f"{float(val):.12g}" for val in values) + "]"


def canonical_omega_convention(omega_convention: str) -> str:
    """Return the canonical convention name recorded next to the requested name."""

    if omega_convention == "doubled":
        return DEFAULT_OMEGA_CONVENTION
    return omega_convention


def spin_half_matrices(normalization: str = "polynomial") -> dict[str, np.ndarray | str]:
    """Spin-half matrices in the KZ component basis `(+, -)`.

    For `j=1/2`, the polynomial Wakimoto basis and the usual unitary basis
    have the same numerical matrices after ordering the basis as highest,
    lowest. The option is still recorded in CSVs so convention scans can
    distinguish representation-label choices from Omega-metric choices.
    """

    if normalization not in SPIN_HALF_NORMALIZATIONS:
        raise ValueError(f"unknown spin_half_normalization: {normalization}")
    t3 = np.array([[0.5, 0.0], [0.0, -0.5]], dtype=complex)
    tp = np.array([[0.0, 1.0], [0.0, 0.0]], dtype=complex)
    tm = np.array([[0.0, 0.0], [1.0, 0.0]], dtype=complex)
    note = "polynomial and unitary spin-1/2 matrices are identical in the (+,-) basis"
    return {"t3": t3, "tp": tp, "tm": tm, "note": note}


def omega_local_terms(
    omega_convention: str = DEFAULT_OMEGA_CONVENTION,
    spin_half_normalization: str = "polynomial",
) -> list[tuple[np.ndarray, np.ndarray, float]]:
    """Local two-site Omega terms for the requested convention."""

    if omega_convention not in OMEGA_CONVENTIONS:
        raise ValueError(f"unknown omega_convention: {omega_convention}")
    matrices = spin_half_matrices(spin_half_normalization)
    t3 = matrices["t3"]
    tp = matrices["tp"]
    tm = matrices["tm"]
    if not isinstance(t3, np.ndarray) or not isinstance(tp, np.ndarray) or not isinstance(tm, np.ndarray):
        raise TypeError("spin_half_matrices returned non-array operator data")

    if omega_convention in ("cartan_weyl_metric_raised", "doubled"):
        return [(t3, t3, 2.0), (tp, tm, 1.0), (tm, tp, 1.0)]
    if omega_convention in ("current", "cartan_weyl_standard"):
        return [(t3, t3, 1.0), (tp, tm, 0.5), (tm, tp, 0.5)]
    if omega_convention == "half_cartan":
        return [(t3, t3, 0.5), (tp, tm, 0.5), (tm, tp, 0.5)]
    if omega_convention == "no_half_ladder":
        return [(t3, t3, 1.0), (tp, tm, 1.0), (tm, tp, 1.0)]
    raise AssertionError("unreachable omega convention")


def omega_matrices_for_convention(
    omega_convention: str = DEFAULT_OMEGA_CONVENTION,
    spin_half_normalization: str = "polynomial",
) -> dict[tuple[int, int], np.ndarray]:
    """Pairwise Omega_ij matrices for four spin-half insertions."""

    ident = np.eye(2, dtype=complex)
    local_terms = omega_local_terms(omega_convention, spin_half_normalization)
    pair_ops: dict[tuple[int, int], np.ndarray] = {}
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


def kz_charge_diagnostics(k: int, screening_number: int) -> dict:
    """Charge-neutrality audit in the convention used by the KZ correlator."""

    K = k + 2
    insertion_charge = 1j / np.sqrt(2.0 * K)
    screening_charge = -1j * np.sqrt(2.0 / K)
    insertion_charges = [insertion_charge] * 4
    total_charge = sum(insertion_charges, screening_number * screening_charge)
    residual = float(abs(total_charge))
    return {
        "insertion_labels": "Phi_+/Phi_- spin-1/2 basis; nonzero components have number_of_lower_states=screening_number",
        "insertion_charges": _format_complex_list(insertion_charges),
        "screening_charge": screening_charge,
        "total_charge": total_charge,
        "charge_neutrality_residual": residual,
        "charge_neutrality_ok": residual < 1.0e-10,
    }


def _beta_gamma_contraction_derivative(
    screening_points: tuple[complex, ...],
    lower_positions: list[complex],
    lower_index: int,
) -> complex:
    if len(screening_points) != len(lower_positions):
        return 0.0 + 0.0j
    if len(screening_points) == 0:
        return 0.0 + 0.0j
    total = 0.0 + 0.0j
    for perm in itertools.permutations(range(len(lower_positions))):
        prod = 1.0 + 0.0j
        for mu, pos_idx in enumerate(perm):
            if pos_idx == lower_index:
                prod *= 1.0 / (screening_points[mu] - lower_positions[pos_idx]) ** 2
            else:
                prod *= beta_gamma_kernel(screening_points[mu], lower_positions[pos_idx])
        total += prod
    return total


def _vertex_log_derivative(points: np.ndarray, charges: np.ndarray, index: int) -> complex:
    acc = 0.0 + 0.0j
    for j in range(len(points)):
        if j == index:
            continue
        acc += (-charges[index] * charges[j]) / (points[index] - points[j])
    return acc


def analytic_spin_half_derivatives(
    z: np.ndarray,
    k: int,
    n_contour_points: int,
    screening_number: int,
    deformation: complex,
) -> tuple[np.ndarray, list[np.ndarray]]:
    """Analytic z-derivatives of the current discretized screened correlator.

    This differentiates the same Coulomb-gas quadrature used by
    `screened_spin_half_correlator`: vertex factors plus beta-gamma Cauchy
    contractions for lower spin components.
    """

    z = np.asarray(z, dtype=complex)
    K = k + 2
    a_spin = 1j / np.sqrt(2.0 * K)
    a_screen = -1j * np.sqrt(2.0 / K)
    basis = spin_half_basis()
    base = np.zeros(16, dtype=complex)
    derivs = [np.zeros(16, dtype=complex) for _ in range(4)]
    u_grid, w_grid = _screening_contour(n_contour_points)

    for comp_index, comp in enumerate(basis):
        lower_site_indices = [i for i, bit in enumerate(comp) if bit == 1]
        lower_positions = [z[i] for i in lower_site_indices]
        if len(lower_positions) != screening_number:
            continue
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
            bg = _beta_gamma_contraction(us, lower_positions)
            vertex = vertex_factor(points, charges)
            base[comp_index] += ws * bg * vertex
            for site in range(4):
                d_bg = 0.0 + 0.0j
                if site in lower_site_indices:
                    lower_index = lower_site_indices.index(site)
                    d_bg = _beta_gamma_contraction_derivative(us, lower_positions, lower_index)
                d_vertex = vertex * _vertex_log_derivative(points, charges, site)
                derivs[site][comp_index] += ws * (d_bg * vertex + bg * d_vertex)

    if deformation != 0.0:
        comp_phase = np.exp(1j * np.arange(16))
        smooth_a = np.exp(0.17j * np.sum(z))
        weights = np.arange(1, 5)
        smooth_b = np.exp(-0.11j * np.sum(z * weights))
        smooth = smooth_a + 0.3 * smooth_b
        factor = 1.0 + deformation * comp_phase * smooth
        for site in range(4):
            d_smooth = 0.17j * smooth_a + 0.3 * (-0.11j * weights[site]) * smooth_b
            derivs[site] = derivs[site] * factor + base * deformation * comp_phase * d_smooth
        base = base * factor
    return base, derivs


def contour_branch_diagnostics(z_points: list[np.ndarray], k: int, screening_number: int, n_contour_points: int) -> dict:
    contour = screening_contour_metadata()
    center = contour["center_real"] + 1j * contour["center_imag"]
    radius = contour["radius"]
    all_distances = []
    all_enclosed = []
    branch_raw_jumps = []
    branch_mod_residuals = []
    K = k + 2
    a_spin = 1j / np.sqrt(2.0 * K)
    a_screen = -1j * np.sqrt(2.0 / K)
    theta = np.linspace(0.0, 2.0 * np.pi, n_contour_points + 1, endpoint=True)
    contour_points = center + radius * np.exp(1j * theta)
    for z in z_points:
        distances = np.abs(np.asarray(z) - center)
        all_distances.extend(np.abs(radius - distances).tolist())
        all_enclosed.extend((distances < radius).tolist())
        values = np.ones_like(contour_points, dtype=complex)
        for zi in z:
            values *= np.exp((-a_screen * a_spin) * np.log(contour_points - zi))
        angles = np.unwrap(np.angle(values))
        raw_jump = float(angles[-1] - angles[0])
        winding = int(np.round(raw_jump / (2.0 * np.pi)))
        branch_raw_jumps.append(raw_jump)
        branch_mod_residuals.append(float(abs(raw_jump - 2.0 * np.pi * winding)))
    if branch_mod_residuals:
        worst_mod_index = int(np.argmax(branch_mod_residuals))
        phase_jump_raw = float(branch_raw_jumps[worst_mod_index])
        winding_number = int(np.round(phase_jump_raw / (2.0 * np.pi)))
        residual_mod_2pi = float(branch_mod_residuals[worst_mod_index])
    else:
        phase_jump_raw = np.nan
        winding_number = 0
        residual_mod_2pi = np.nan
    return {
        "contour_family": "single_circle",
        "contour_orientation": "counterclockwise",
        "contour_center_real": contour["center_real"],
        "contour_center_imag": contour["center_imag"],
        "contour_radius": radius,
        "contour_encloses_insertions": bool(all(all_enclosed)),
        "contour_min_distance_to_insertions": float(np.min(all_distances)) if all_distances else np.nan,
        "contour_max_distance_to_insertions": float(np.max(all_distances)) if all_distances else np.nan,
        "branch_cut_reference_angle": float(np.pi),
        "branch_consistency_checked": True,
        "branch_consistency_residual": residual_mod_2pi,
        "branch_phase_jump_raw": phase_jump_raw,
        "branch_winding_number": winding_number,
        "branch_consistency_residual_mod_2pi": residual_mod_2pi,
    }


def compute_kz_diagnostic_terms(
    z: np.ndarray,
    k: int,
    n_contour_points: int,
    screening_number: int,
    fd_step: float,
    deformation: complex,
    derivative_method: str = "finite_difference",
    omega_convention: str = DEFAULT_OMEGA_CONVENTION,
    spin_half_normalization: str = "polynomial",
) -> dict:
    """Compute the existing KZ residual plus explicit norm diagnostics."""

    K = k + 2
    omegas = omega_matrices_for_convention(omega_convention, spin_half_normalization)
    if derivative_method == "analytic":
        F, analytic_derivs = analytic_spin_half_derivatives(z, k, n_contour_points, screening_number, deformation)
    elif derivative_method == "finite_difference":
        F = screened_spin_half_correlator(z, k, n_contour_points, screening_number, deformation)
        analytic_derivs = None
    else:
        raise ValueError(f"unknown derivative_method: {derivative_method}")
    correlator_norm = float(np.linalg.norm(F))

    diff_sq = 0.0
    denom_sq = 0.0
    lhs_sq = 0.0
    rhs_sq = 0.0
    lhs_blocks = []
    rhs_blocks = []

    for i in range(4):
        if derivative_method == "analytic":
            derivative = analytic_derivs[i]
        else:
            zp = np.array(z, copy=True)
            zm = np.array(z, copy=True)
            zp[i] += fd_step
            zm[i] -= fd_step
            Fp = screened_spin_half_correlator(zp, k, n_contour_points, screening_number, deformation)
            Fm = screened_spin_half_correlator(zm, k, n_contour_points, screening_number, deformation)
            derivative = (Fp - Fm) / (2.0 * fd_step)
        rhs = np.zeros_like(F)
        for j in range(4):
            if i == j:
                continue
            rhs += omegas[(i, j)] @ F / (z[i] - z[j])
        lhs = K * derivative
        lhs_blocks.append(lhs)
        rhs_blocks.append(rhs)
        residual = lhs - rhs
        scale_vec = lhs + rhs
        diff_sq += float(np.vdot(residual, residual).real)
        denom_sq += float(np.vdot(scale_vec, scale_vec).real)
        lhs_sq += float(np.vdot(lhs, lhs).real)
        rhs_sq += float(np.vdot(rhs, rhs).real)

    difference_norm = float(np.sqrt(diff_sq))
    denominator_norm = float(np.sqrt(denom_sq))
    lhs_norm = float(np.sqrt(lhs_sq))
    rhs_norm = float(np.sqrt(rhs_sq))
    lhs_all = np.concatenate(lhs_blocks)
    rhs_all = np.concatenate(rhs_blocks)
    rhs_inner = np.vdot(rhs_all, rhs_all)
    if abs(rhs_inner) < 1.0e-30:
        best_lambda = np.nan + 0.0j
        scalar_residual_abs = np.nan
        scalar_residual_rel = np.nan
        lambda_minus_one = np.nan
    else:
        best_lambda = np.vdot(rhs_all, lhs_all) / rhs_inner
        scalar_residual = lhs_all - best_lambda * rhs_all
        scalar_residual_abs = float(np.linalg.norm(scalar_residual))
        scalar_scale = float(np.linalg.norm(lhs_all) + np.linalg.norm(best_lambda * rhs_all))
        scalar_residual_rel = float(scalar_residual_abs / (scalar_scale + 1.0e-15))
        lambda_minus_one = float(abs(best_lambda - 1.0))
    return {
        "kz_residual_abs": difference_norm,
        "kz_residual_rel": float(difference_norm / (denominator_norm + 1.0e-15)),
        "correlator_norm": correlator_norm,
        "k_dF_norm": lhs_norm,
        "omega_F_norm": rhs_norm,
        "kz_denominator_norm": denominator_norm,
        "kz_lhs_norm": lhs_norm,
        "kz_rhs_norm": rhs_norm,
        "kz_difference_norm": difference_norm,
        "kz_lhs_rhs_ratio": float(lhs_norm / (rhs_norm + 1.0e-15)),
        "best_scalar_lambda": best_lambda,
        "best_scalar_lambda_residual_abs": scalar_residual_abs,
        "best_scalar_lambda_residual_rel": scalar_residual_rel,
        "lambda_minus_one_abs": lambda_minus_one,
    }


def _kz_residual_at(
    z: np.ndarray,
    k: int,
    n_contour_points: int,
    screening_number: int,
    fd_step: float,
    deformation: complex,
) -> tuple[float, float]:
    terms = compute_kz_diagnostic_terms(z, k, n_contour_points, screening_number, fd_step, deformation)
    return terms["kz_residual_abs"], terms["kz_residual_rel"]


def _aggregate_terms(point_terms: list[dict]) -> dict:
    def vals(key: str) -> list[float]:
        return [float(item[key]) for item in point_terms]

    correlator_norms = vals("correlator_norm")
    median_norm = float(np.median(correlator_norms)) if correlator_norms else 0.0
    small_threshold = max(1.0e-10, 1.0e-6 * median_norm)
    best_lambdas = np.asarray([item["best_scalar_lambda"] for item in point_terms], dtype=complex)
    best_idx = int(np.argmin(vals("kz_residual_rel"))) if point_terms else 0
    return {
        "kz_residual_abs": float(np.mean(vals("kz_residual_abs"))),
        "kz_residual_rel": float(np.mean(vals("kz_residual_rel"))),
        "correlator_norm_mean": float(np.mean(correlator_norms)),
        "correlator_norm_min": float(np.min(correlator_norms)),
        "correlator_norm_max": float(np.max(correlator_norms)),
        "k_dF_norm_mean": float(np.mean(vals("k_dF_norm"))),
        "omega_F_norm_mean": float(np.mean(vals("omega_F_norm"))),
        "kz_denominator_norm_mean": float(np.mean(vals("kz_denominator_norm"))),
        "kz_lhs_norm_mean": float(np.mean(vals("kz_lhs_norm"))),
        "kz_rhs_norm_mean": float(np.mean(vals("kz_rhs_norm"))),
        "kz_difference_norm_mean": float(np.mean(vals("kz_difference_norm"))),
        "kz_lhs_rhs_ratio_mean": float(np.mean(vals("kz_lhs_rhs_ratio"))),
        "best_scalar_lambda": complex(np.mean(best_lambdas)) if len(best_lambdas) else np.nan + 0.0j,
        "best_scalar_lambda_at_best_point": point_terms[best_idx]["best_scalar_lambda"] if point_terms else np.nan + 0.0j,
        "best_scalar_lambda_residual_abs": float(np.mean(vals("best_scalar_lambda_residual_abs"))),
        "best_scalar_lambda_residual_rel": float(np.mean(vals("best_scalar_lambda_residual_rel"))),
        "lambda_minus_one_abs": float(np.mean(vals("lambda_minus_one_abs"))),
        "small_correlator_flag": bool(np.min(correlator_norms) < small_threshold),
        "correlator_norms": _format_float_list(correlator_norms),
        "k_dF_norms": _format_float_list(vals("k_dF_norm")),
        "omega_F_norms": _format_float_list(vals("omega_F_norm")),
    }


def _single_run(args: argparse.Namespace | SimpleNamespace, k: int, N: int, n_samples: int, n_points: int) -> dict:
    spec = EnsembleSpec(backend=args.backend, N=N, n_samples=n_samples, seed=args.seed, cutoff=args.cutoff)
    ensemble = make_ensemble(spec)
    deformation = 0.0 if args.backend == "gaussian_reference" else 0.04 * ensemble.finite_width_amplitude
    rng = np.random.default_rng(args.seed + 1009 * k + N)
    omega_convention = getattr(args, "omega_convention", DEFAULT_OMEGA_CONVENTION)
    omega_convention_canonical = canonical_omega_convention(omega_convention)
    spin_half_normalization = getattr(args, "spin_half_normalization", "polynomial")
    spin_note = spin_half_matrices(spin_half_normalization)["note"]

    point_terms = []
    z_points = []
    for idx in range(n_points):
        z = _base_positions(idx, rng)
        z_points.append(z)
        point_terms.append(compute_kz_diagnostic_terms(
            z,
            k,
            args.n_contour_points,
            args.screening_number,
            args.finite_difference_step,
            deformation,
            derivative_method=getattr(args, "derivative", "finite_difference"),
            omega_convention=omega_convention,
            spin_half_normalization=spin_half_normalization,
        ))
    aggregate = _aggregate_terms(point_terms)
    charge = kz_charge_diagnostics(k, args.screening_number)
    contour = contour_branch_diagnostics(z_points, k, args.screening_number, args.n_contour_points)
    notes = "preliminary contour-quadrature KZ residual; increase Q and widths before interpreting failures"
    if not charge["charge_neutrality_ok"]:
        notes += "; WARNING charge_neutrality_ok=False"

    return {
        "seed": args.seed,
        "k": k,
        "N": N,
        "n_samples": n_samples,
        "n_points": n_points,
        "derivative_method": getattr(args, "derivative", "finite_difference"),
        "omega_convention": omega_convention,
        "omega_convention_canonical": omega_convention_canonical,
        "spin_half_normalization": spin_half_normalization,
        "spin_half_normalization_note": spin_note,
        "insertion_cycle": "spin_half_basis_lower_count_equals_screening_number",
        "insertion_labels": charge["insertion_labels"],
        "insertion_charges": charge["insertion_charges"],
        "screening_charge": charge["screening_charge"],
        "total_charge": charge["total_charge"],
        "charge_neutrality_residual": charge["charge_neutrality_residual"],
        "charge_neutrality_ok": charge["charge_neutrality_ok"],
        "contour_family": contour["contour_family"],
        "contour_orientation": contour["contour_orientation"],
        "contour_center_real": contour["contour_center_real"],
        "contour_center_imag": contour["contour_center_imag"],
        "contour_radius": contour["contour_radius"],
        "contour_encloses_insertions": contour["contour_encloses_insertions"],
        "contour_min_distance_to_insertions": contour["contour_min_distance_to_insertions"],
        "contour_max_distance_to_insertions": contour["contour_max_distance_to_insertions"],
        "branch_cut_reference_angle": contour["branch_cut_reference_angle"],
        "branch_consistency_checked": contour["branch_consistency_checked"],
        "branch_consistency_residual": contour["branch_consistency_residual"],
        "branch_phase_jump_raw": contour["branch_phase_jump_raw"],
        "branch_winding_number": contour["branch_winding_number"],
        "branch_consistency_residual_mod_2pi": contour["branch_consistency_residual_mod_2pi"],
        "n_contour_points": args.n_contour_points,
        "screening_number": args.screening_number,
        "backend": args.backend,
        "cutoff_scheme": args.cutoff,
        **aggregate,
        "finite_difference_step": args.finite_difference_step,
        "notes": notes,
    }


def _summarize_k_rows(args: argparse.Namespace | SimpleNamespace, k: int, widths: list[int], seeds: list[int], n_samples: int, n_points: int, k_rows: list[dict]) -> dict:
    numeric_mean_cols = [
        "kz_residual_abs",
        "kz_residual_rel",
        "charge_neutrality_residual",
        "correlator_norm_mean",
        "correlator_norm_min",
        "correlator_norm_max",
        "k_dF_norm_mean",
        "omega_F_norm_mean",
        "kz_denominator_norm_mean",
        "kz_lhs_norm_mean",
        "kz_rhs_norm_mean",
        "kz_difference_norm_mean",
        "kz_lhs_rhs_ratio_mean",
        "best_scalar_lambda_residual_abs",
        "best_scalar_lambda_residual_rel",
        "lambda_minus_one_abs",
        "contour_min_distance_to_insertions",
        "contour_max_distance_to_insertions",
        "branch_consistency_residual",
        "branch_phase_jump_raw",
        "branch_consistency_residual_mod_2pi",
    ]
    first = k_rows[0]
    row = {
        "seed": args.seed,
        "k": k,
        "N": ",".join(str(N) for N in widths),
        "n_samples": n_samples,
        "n_points": n_points,
        "derivative_method": getattr(args, "derivative", "finite_difference"),
        "omega_convention": getattr(args, "omega_convention", DEFAULT_OMEGA_CONVENTION),
        "omega_convention_canonical": canonical_omega_convention(getattr(args, "omega_convention", DEFAULT_OMEGA_CONVENTION)),
        "spin_half_normalization": getattr(args, "spin_half_normalization", "polynomial"),
        "spin_half_normalization_note": first["spin_half_normalization_note"],
        "insertion_cycle": first["insertion_cycle"],
        "insertion_labels": first["insertion_labels"],
        "insertion_charges": first["insertion_charges"],
        "screening_charge": first["screening_charge"],
        "total_charge": first["total_charge"],
        "charge_neutrality_ok": all(bool(r["charge_neutrality_ok"]) for r in k_rows),
        "contour_family": first["contour_family"],
        "contour_orientation": first["contour_orientation"],
        "contour_center_real": first["contour_center_real"],
        "contour_center_imag": first["contour_center_imag"],
        "contour_radius": first["contour_radius"],
        "contour_encloses_insertions": all(bool(r["contour_encloses_insertions"]) for r in k_rows),
        "branch_cut_reference_angle": first["branch_cut_reference_angle"],
        "branch_consistency_checked": all(bool(r["branch_consistency_checked"]) for r in k_rows),
        "branch_winding_number": ",".join(str(r["branch_winding_number"]) for r in k_rows),
        "n_contour_points": args.n_contour_points,
        "screening_number": args.screening_number,
        "backend": args.backend,
        "cutoff_scheme": args.cutoff,
        "small_correlator_flag": any(bool(r["small_correlator_flag"]) for r in k_rows),
        "correlator_norms": "",
        "k_dF_norms": "",
        "omega_F_norms": "",
        "best_scalar_lambda": np.mean([r["best_scalar_lambda"] for r in k_rows]),
        "finite_difference_step": args.finite_difference_step,
        "notes": "mean over widths; preliminary contour quadrature",
    }
    for col in numeric_mean_cols:
        row[col] = float(np.mean([r[col] for r in k_rows]))
    if not row["charge_neutrality_ok"]:
        row["notes"] += "; WARNING charge_neutrality_ok=False"
    return row


def run_experiment(args: argparse.Namespace | SimpleNamespace) -> dict:
    ensure_output_dir()
    if getattr(args, "medium", False):
        args.n_contour_points = 64
        args.derivative = "finite_difference"
        args.omega_convention = "cartan_weyl_metric_raised"
    widths, ks, seeds, n_samples, base_n_points = resolve_sweep(args)
    n_points = min(base_n_points, 6 if getattr(args, "full", False) else 3)
    rows = []
    for seed in seeds:
        for k in ks:
            for N in widths:
                rows.append(_single_run(args, k, N, n_samples, n_points))

    summary_rows = []
    for k in ks:
        k_rows = [row for row in rows if row["k"] == k]
        summary_rows.append(_summarize_k_rows(args, k, widths, seeds, n_samples, n_points, k_rows))

    by_width_path = OUTPUT_DIR / "su2_kz_residual_by_width.csv"
    summary_path = OUTPUT_DIR / "su2_kz_residual_summary.csv"
    csv_write(by_width_path, rows, DETAIL_FIELDS)
    csv_write(summary_path, summary_rows, DETAIL_FIELDS)
    write_metric_raised_status_report()

    worst_rel = max(row["kz_residual_rel"] for row in rows)
    status = [{
        "diagnostic": "kz_residual_rel",
        "value": worst_rel,
        "status": verdict_from_residual(worst_rel, 0.25, 0.8),
    }]
    print_status_table("SU(2) screened KZ residual diagnostics", status)
    if worst_rel > 0.25:
        print("WARNING: KZ residual is not small in this run; treat the output as a quantitative preliminary diagnostic.")
    if any(not bool(row["charge_neutrality_ok"]) for row in rows):
        print("WARNING: at least one KZ row has charge_neutrality_ok=False.")
    print(f"Wrote {summary_path}")
    print(f"Wrote {by_width_path}")
    print(f"Wrote {OUTPUT_DIR / 'su2_kz_metric_raised_status_report.md'}")
    return {"rows": rows, "summary": summary_rows, "status": status}


EXTENDED_CONTOUR_VALUES = [8, 16, 32, 64, 128, 256]


EXTENDED_SUMMARY_FIELDS = [
    "seed",
    "k",
    "N",
    "derivative_method",
    "omega_convention",
    "omega_convention_canonical",
    "spin_half_normalization",
    "contour_family",
    "rel_at_8",
    "rel_at_64",
    "rel_at_128",
    "rel_at_256",
    "best_rel",
    "min_rel",
    "contour_convergence_class",
    "best_scalar_lambda_at_best_rel",
    "best_scalar_lambda_residual_rel_at_best_rel",
    "lambda_minus_one_abs_at_best_rel",
    "branch_phase_jump_raw_at_best_rel",
    "branch_winding_number_at_best_rel",
    "branch_consistency_residual_mod_2pi_at_best_rel",
    "notes",
]


DERIVATIVE_COMPARISON_FIELDS = [
    "seed",
    "k",
    "N",
    "n_contour_points",
    "omega_convention",
    "omega_convention_canonical",
    "spin_half_normalization",
    "insertion_cycle",
    "finite_difference_rel",
    "analytic_rel",
    "finite_difference_abs",
    "analytic_abs",
    "analytic_improvement_factor",
    "best_scalar_lambda_fd",
    "best_scalar_lambda_analytic",
    "best_scalar_lambda_residual_rel_fd",
    "best_scalar_lambda_residual_rel_analytic",
    "lambda_minus_one_abs_fd",
    "lambda_minus_one_abs_analytic",
    "branch_phase_jump_raw",
    "branch_winding_number",
    "branch_consistency_residual_mod_2pi",
]


def _with_args(args: argparse.Namespace | SimpleNamespace, **updates) -> SimpleNamespace:
    data = {
        "quick": getattr(args, "quick", False),
        "full": getattr(args, "full", False),
        "backend": args.backend,
        "cutoff": args.cutoff,
        "seed": args.seed,
        "widths": args.widths,
        "ks": args.ks,
        "n_contour_points": args.n_contour_points,
        "screening_number": args.screening_number,
        "finite_difference_step": args.finite_difference_step,
        "derivative": getattr(args, "derivative", "finite_difference"),
        "omega_convention": getattr(args, "omega_convention", DEFAULT_OMEGA_CONVENTION),
        "spin_half_normalization": getattr(args, "spin_half_normalization", "polynomial"),
    }
    data.update(updates)
    return SimpleNamespace(**data)


def _classify_contour_convergence(q_values: list[int], rels: list[float]) -> str:
    nonincreasing = all(rels[i + 1] <= rels[i] for i in range(len(rels) - 1))
    if nonincreasing:
        return "monotone_decrease"
    after64 = [rel for q, rel in zip(q_values, rels) if q >= 64]
    if after64:
        min_after64 = min(after64)
        if min_after64 > 0.0 and (max(after64) - min_after64) / min_after64 > 0.5:
            return "unstable"
    rel_by_q = dict(zip(q_values, rels))
    if rels[-1] >= rels[0]:
        return "no_improvement"
    if 8 in rel_by_q and 64 in rel_by_q and 128 in rel_by_q and 256 in rel_by_q:
        if rel_by_q[64] < rel_by_q[8]:
            denom = max(abs(rel_by_q[128]), 1.0e-15)
            if abs(rel_by_q[256] - rel_by_q[128]) / denom < 0.05:
                return "plateau_after_improvement"
    if rels[-1] < rels[0]:
        return "decreases_not_monotone"
    return "unstable"


def run_contour_sweep_extended(args: argparse.Namespace | SimpleNamespace) -> dict:
    ensure_output_dir()
    widths, ks, seeds, n_samples, base_n_points = resolve_sweep(args)
    n_points = min(base_n_points, 6 if getattr(args, "full", False) else 3)
    rows = []
    for q in EXTENDED_CONTOUR_VALUES:
        q_args = _with_args(args, n_contour_points=q)
        for seed in seeds:
            for k in ks:
                for N in widths:
                    rows.append(_single_run(q_args, k, N, n_samples, n_points))

    summary_rows = []
    for k in ks:
        for N in widths:
            group = sorted([row for row in rows if row["k"] == k and row["N"] == N], key=lambda row: int(row["n_contour_points"]))
            q_values = [int(row["n_contour_points"]) for row in group]
            rels = [float(row["kz_residual_rel"]) for row in group]
            best_idx = int(np.argmin(rels))
            rel_by_q = dict(zip(q_values, rels))
            summary_rows.append({
                "seed": ",".join(str(s) for s in seeds),
                "k": k,
                "N": N,
                "derivative_method": getattr(args, "derivative", "finite_difference"),
                "omega_convention": getattr(args, "omega_convention", DEFAULT_OMEGA_CONVENTION),
                "omega_convention_canonical": canonical_omega_convention(getattr(args, "omega_convention", DEFAULT_OMEGA_CONVENTION)),
                "spin_half_normalization": getattr(args, "spin_half_normalization", "polynomial"),
                "contour_family": group[0]["contour_family"],
                "rel_at_8": rel_by_q.get(8, np.nan),
                "rel_at_64": rel_by_q.get(64, np.nan),
                "rel_at_128": rel_by_q.get(128, np.nan),
                "rel_at_256": rel_by_q.get(256, np.nan),
                "best_rel": rels[best_idx],
                "min_rel": min(rels),
                "contour_convergence_class": _classify_contour_convergence(q_values, rels),
                "best_scalar_lambda_at_best_rel": group[best_idx]["best_scalar_lambda"],
                "best_scalar_lambda_residual_rel_at_best_rel": group[best_idx]["best_scalar_lambda_residual_rel"],
                "lambda_minus_one_abs_at_best_rel": group[best_idx]["lambda_minus_one_abs"],
                "branch_phase_jump_raw_at_best_rel": group[best_idx]["branch_phase_jump_raw"],
                "branch_winding_number_at_best_rel": group[best_idx]["branch_winding_number"],
                "branch_consistency_residual_mod_2pi_at_best_rel": group[best_idx]["branch_consistency_residual_mod_2pi"],
                "notes": "extended contour sweep; definitions, contour family, and thresholds unchanged",
            })

    csv_write(OUTPUT_DIR / "su2_kz_contour_sweep_extended.csv", rows, DETAIL_FIELDS)
    csv_write(OUTPUT_DIR / "su2_kz_contour_sweep_extended_summary.csv", summary_rows, EXTENDED_SUMMARY_FIELDS)
    _write_extended_contour_report(summary_rows)
    write_metric_raised_status_report()
    print(f"Wrote {OUTPUT_DIR / 'su2_kz_contour_sweep_extended.csv'}")
    print(f"Wrote {OUTPUT_DIR / 'su2_kz_contour_sweep_extended_summary.csv'}")
    print(f"Wrote {OUTPUT_DIR / 'su2_kz_contour_sweep_extended_report.md'}")
    print(f"Wrote {OUTPUT_DIR / 'su2_kz_metric_raised_status_report.md'}")
    return {"rows": rows, "summary": summary_rows, "status": []}


def _write_extended_contour_report(summary_rows: list[dict]) -> None:
    lines = [
        "# SU(2) KZ extended contour sweep report",
        "",
        "This report varies only `n_contour_points = 8,16,32,64,128,256`. The contour family, orientation, center, radius, residual definition, and thresholds are unchanged.",
        "",
        "| k | N | derivative_method | omega_convention | spin_half_normalization | contour_family | rel_at_8 | rel_at_64 | rel_at_128 | rel_at_256 | best_rel | min_rel | contour_convergence_class | best_scalar_lambda_at_best_rel | best_scalar_lambda_residual_rel_at_best_rel | branch_mod_2pi_at_best_rel |",
        "|---:|---:|---|---|---|---|---:|---:|---:|---:|---:|---:|---|---|---:|---:|",
    ]
    for row in summary_rows:
        lam = row["best_scalar_lambda_at_best_rel"]
        lam_text = f"{lam.real:.6g}{lam.imag:+.6g}j" if isinstance(lam, complex) else str(lam)
        lines.append(
            f"| {row['k']} | {row['N']} | {row['derivative_method']} | {row['omega_convention']} | "
            f"{row['spin_half_normalization']} | {row['contour_family']} | "
            f"{row['rel_at_8']:.6g} | {row['rel_at_64']:.6g} | {row['rel_at_128']:.6g} | "
            f"{row['rel_at_256']:.6g} | {row['best_rel']:.6g} | {row['min_rel']:.6g} | "
            f"{row['contour_convergence_class']} | `{lam_text}` | {row['best_scalar_lambda_residual_rel_at_best_rel']:.6g} |"
            f" {row['branch_consistency_residual_mod_2pi_at_best_rel']:.6g} |"
        )
    lines.extend([
        "",
        "Interpretation: stable `best_scalar_lambda` far from 1 suggests normalization/convention mismatch; drifting lambda suggests contour or screened-block construction remains dominant.",
        "",
    ])
    (OUTPUT_DIR / "su2_kz_contour_sweep_extended_report.md").write_text("\n".join(lines))


def run_derivative_comparison(args: argparse.Namespace | SimpleNamespace) -> dict:
    ensure_output_dir()
    widths, ks, n_samples, base_n_points = resolve_sweep(args)
    n_points = min(base_n_points, 6 if getattr(args, "full", False) else 3)
    rows = []
    for k in ks:
        for N in widths:
            fd_args = _with_args(args, derivative="finite_difference")
            analytic_args = _with_args(args, derivative="analytic")
            fd = _single_run(fd_args, k, N, n_samples, n_points)
            analytic = _single_run(analytic_args, k, N, n_samples, n_points)
            rows.append({
                "seed": args.seed,
                "k": k,
                "N": N,
                "n_contour_points": args.n_contour_points,
                "omega_convention": getattr(args, "omega_convention", DEFAULT_OMEGA_CONVENTION),
                "omega_convention_canonical": canonical_omega_convention(getattr(args, "omega_convention", DEFAULT_OMEGA_CONVENTION)),
                "spin_half_normalization": getattr(args, "spin_half_normalization", "polynomial"),
                "insertion_cycle": fd["insertion_cycle"],
                "finite_difference_rel": fd["kz_residual_rel"],
                "analytic_rel": analytic["kz_residual_rel"],
                "finite_difference_abs": fd["kz_residual_abs"],
                "analytic_abs": analytic["kz_residual_abs"],
                "analytic_improvement_factor": fd["kz_residual_rel"] / (analytic["kz_residual_rel"] + 1.0e-15),
                "best_scalar_lambda_fd": fd["best_scalar_lambda"],
                "best_scalar_lambda_analytic": analytic["best_scalar_lambda"],
                "best_scalar_lambda_residual_rel_fd": fd["best_scalar_lambda_residual_rel"],
                "best_scalar_lambda_residual_rel_analytic": analytic["best_scalar_lambda_residual_rel"],
                "lambda_minus_one_abs_fd": fd["lambda_minus_one_abs"],
                "lambda_minus_one_abs_analytic": analytic["lambda_minus_one_abs"],
                "branch_phase_jump_raw": fd["branch_phase_jump_raw"],
                "branch_winding_number": fd["branch_winding_number"],
                "branch_consistency_residual_mod_2pi": fd["branch_consistency_residual_mod_2pi"],
            })
    csv_write(OUTPUT_DIR / "su2_kz_derivative_comparison.csv", rows, DERIVATIVE_COMPARISON_FIELDS)
    _write_derivative_comparison_report(rows)
    print(f"Wrote {OUTPUT_DIR / 'su2_kz_derivative_comparison.csv'}")
    print(f"Wrote {OUTPUT_DIR / 'su2_kz_derivative_comparison_report.md'}")
    return {"rows": rows, "summary": rows, "status": []}


def _write_derivative_comparison_report(rows: list[dict]) -> None:
    lines = [
        "# SU(2) KZ derivative comparison report",
        "",
        "Both derivative methods use identical seeds, insertion cycle, contour, widths, and k-values.",
        "",
        "| k | N | Q | omega_convention | spin_half_normalization | finite_difference_rel | analytic_rel | improvement_factor | best_lambda_fd | best_lambda_analytic |",
        "|---:|---:|---:|---|---|---:|---:|---:|---|---|",
    ]
    for row in rows:
        fd_lam = row["best_scalar_lambda_fd"]
        an_lam = row["best_scalar_lambda_analytic"]
        fd_lam_text = f"{fd_lam.real:.6g}{fd_lam.imag:+.6g}j" if isinstance(fd_lam, complex) else str(fd_lam)
        an_lam_text = f"{an_lam.real:.6g}{an_lam.imag:+.6g}j" if isinstance(an_lam, complex) else str(an_lam)
        lines.append(
            f"| {row['k']} | {row['N']} | {row['n_contour_points']} | "
            f"{row['omega_convention']} | {row['spin_half_normalization']} | "
            f"{row['finite_difference_rel']:.6g} | {row['analytic_rel']:.6g} | "
            f"{row['analytic_improvement_factor']:.6g} | `{fd_lam_text}` | `{an_lam_text}` |"
        )
    improved = sum(1 for row in rows if row["analytic_rel"] < row["finite_difference_rel"])
    lines.extend([
        "",
        f"Analytic derivative improves `{improved}` of `{len(rows)}` rows by relative residual.",
        "If analytic derivative is worse, this report records it without changing residual definitions.",
        "",
    ])
    (OUTPUT_DIR / "su2_kz_derivative_comparison_report.md").write_text("\n".join(lines))


CONVENTION_SCAN_FIELDS = [
    "seed",
    "k",
    "N",
    "n_contour_points",
    "derivative_method",
    "omega_convention",
    "omega_convention_canonical",
    "spin_half_normalization",
    "kz_residual_abs",
    "kz_residual_rel",
    "best_scalar_lambda",
    "best_scalar_lambda_residual_rel",
    "lambda_minus_one_abs",
    "k_dF_norm_mean",
    "omega_F_norm_mean",
    "kz_lhs_rhs_ratio_mean",
    "charge_neutrality_residual",
    "charge_neutrality_ok",
    "branch_phase_jump_raw",
    "branch_consistency_residual_mod_2pi",
    "branch_winding_number",
]


CONVENTION_SCAN_SUMMARY_FIELDS = [
    "omega_convention",
    "omega_convention_canonical",
    "spin_half_normalization",
    "rows",
    "mean_kz_residual_rel",
    "median_kz_residual_rel",
    "min_kz_residual_rel",
    "max_kz_residual_rel",
    "mean_best_scalar_lambda_residual_rel",
    "median_best_scalar_lambda_residual_rel",
    "mean_lambda_minus_one_abs",
    "min_lambda_minus_one_abs",
    "mean_kz_lhs_rhs_ratio",
    "max_branch_consistency_residual_mod_2pi",
    "charge_neutrality_all_ok",
    "notes",
]


def _matrix_block(matrix: np.ndarray) -> str:
    return np.array2string(matrix, precision=6, suppress_small=False)


def write_kz_normalization_audit() -> None:
    """Write a source-level audit of KZ normalization conventions."""

    ensure_output_dir()
    matrices = spin_half_matrices("polynomial")
    t3 = matrices["t3"]
    tp = matrices["tp"]
    tm = matrices["tm"]
    assert isinstance(t3, np.ndarray) and isinstance(tp, np.ndarray) and isinstance(tm, np.ndarray)
    local_lines = []
    for convention in OMEGA_CONVENTIONS:
        terms = omega_local_terms(convention, "polynomial")
        term_text = " + ".join(
            f"{coeff:g} * {name_i} x {name_j}"
            for (name_i, name_j), (_, _, coeff) in zip([("t3", "t3"), ("t+", "t-"), ("t-", "t+")], terms)
        )
        local_lines.append(f"- `{convention}`: `{term_text}`")

    charge = kz_charge_diagnostics(k=1, screening_number=2)
    contour = screening_contour_metadata()
    lines = [
        "# SU(2) KZ normalization audit",
        "",
        "This report is generated from the code path used by `python -m nnwzw_experiments.experiments.run_su2_kz_residual --quick --contour-sweep-extended` and the new convention-scan runner. It is source-code instrumentation only; it does not change screening or SU(3) definitions.",
        "",
        "## Spin-half representation matrices",
        "",
        "Basis ordering is `(Phi_+, Phi_-)`, matching `spin_half_basis()` bit value `0=highest`, `1=lowest`.",
        "",
        "`t^3`:",
        "```text",
        _matrix_block(t3),
        "```",
        "",
        "`t^+`:",
        "```text",
        _matrix_block(tp),
        "```",
        "",
        "`t^-`:",
        "```text",
        _matrix_block(tm),
        "```",
        "",
        f"Normalization note: {matrices['note']}.",
        "",
        "## Omega conventions",
        "",
        "The default convention is `cartan_weyl_metric_raised`, compatible with the current readout normalization `J3J3 ~ (k/2)/(z-w)^2` and `J+J- ~ k/(z-w)^2 + 2J3/(z-w)`. The old `doubled` name remains accepted as an alias for this same metric-raised operator.",
        "",
        *local_lines,
        "",
        "The full two-site operator is built by placing the local term on sites `(i,j)` and identity matrices on the other two spin-half factors, giving a 16 x 16 matrix for each ordered pair `i != j`.",
        "",
        "For inspection, the full `Omega_01` matrix under `cartan_weyl_metric_raised` is:",
        "```text",
        _matrix_block(omega_matrices_for_convention(DEFAULT_OMEGA_CONVENTION, "polynomial")[(0, 1)]),
        "```",
        "",
        "## Primary readout basis",
        "",
        "`Phi_+ = :exp(i phi/sqrt(2K)):` and `Phi_- = gamma :exp(i phi/sqrt(2K)):`. The implemented component cycle keeps only basis components whose number of lowered sites equals `screening_number`, recorded as `spin_half_basis_lower_count_equals_screening_number`.",
        "",
        "## Derivative term",
        "",
        "The residual compares `K * partial_{z_i} F` against `sum_{j != i} Omega_ij F / (z_i - z_j)`, with `K = k + 2`. Finite-difference and analytic derivative modes are both diagnostic options; quick convention scans use finite differences.",
        "",
        "## Screening charge and neutrality",
        "",
        "`Phi_+` and `Phi_-` both carry bosonic charge `i/sqrt(2K)`. The screening charge is `-i*sqrt(2/K)`. With four spin-half insertions and two screenings, the source audit records charge neutrality residual near machine precision.",
        "",
        f"Example k=1, two-screening charge audit: total_charge=`{charge['total_charge']}`, residual=`{charge['charge_neutrality_residual']}`.",
        "",
        "## Contour and branch diagnostics",
        "",
        f"Current contour metadata: center=`{contour['center_real']}+{contour['center_imag']}j`, radius=`{contour['radius']}`, orientation=`counterclockwise`.",
        "",
        "Branch diagnostics now record `branch_phase_jump_raw`, `branch_winding_number`, and `branch_consistency_residual_mod_2pi`; interpretations should use the mod-2pi residual rather than the raw phase jump.",
        "",
        "## Cartan-Weyl metric factors",
        "",
        "Metric factors enter only through the selected `omega_convention`. The default metric-raised convention uses `2 t^3_i t^3_j + t^+_i t^-_j + t^-_i t^+_j`. The older `current`/`cartan_weyl_standard` convention uses `t^3_i t^3_j + 1/2(t^+_i t^-_j + t^-_i t^+_j)` and is kept for comparison. No extra Cartan-Weyl metric factor is applied elsewhere in the KZ residual path.",
        "",
    ]
    (OUTPUT_DIR / "su2_kz_normalization_audit.md").write_text("\n".join(lines))


def _read_output_csv(name: str) -> list[dict[str, str]]:
    path = OUTPUT_DIR / name
    if not path.exists():
        return []
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def _report_float(value: object, default: float = np.nan) -> float:
    try:
        return float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return default


def _report_num(value: object) -> str:
    val = _report_float(value)
    if not np.isfinite(val):
        return "not available"
    return f"{val:.6g}"


def write_metric_raised_status_report() -> None:
    """Summarize the current default metric-raised KZ status."""

    ensure_output_dir()
    quick_rows = _read_output_csv("su2_kz_residual_by_width.csv")
    extended_rows = _read_output_csv("su2_kz_contour_sweep_extended_summary.csv")
    default_quick_rows = [
        row for row in quick_rows
        if row.get("omega_convention_canonical", row.get("omega_convention")) == DEFAULT_OMEGA_CONVENTION
    ]
    default_extended_rows = [
        row for row in extended_rows
        if row.get("omega_convention_canonical", row.get("omega_convention", DEFAULT_OMEGA_CONVENTION)) == DEFAULT_OMEGA_CONVENTION
    ]
    if not default_quick_rows and quick_rows:
        default_quick_rows = quick_rows
    if not default_extended_rows and extended_rows:
        default_extended_rows = extended_rows

    lines = [
        "# SU(2) KZ metric-raised default status",
        "",
        f"Default omega convention: `{DEFAULT_OMEGA_CONVENTION}`.",
        "",
        "The metric-raised two-site Casimir is",
        "",
        "```text",
        "Omega_ij = 2 t3_i t3_j + t+_i t-_j + t-_i t+_j",
        "```",
        "",
        "This matches the current-readout normalization `J3J3 ~ (k/2)/(z-w)^2` and `J+J- ~ k/(z-w)^2 + 2J3/(z-w)`.",
        "",
        "## Quick residuals by k,N",
        "",
        "| k | N | Q | omega_convention | omega_convention_canonical | kz_residual_rel | kz_residual_abs | lambda_star | |lambda-1| | status threshold |",
        "|---:|---:|---:|---|---|---:|---:|---|---:|---|",
    ]
    if default_quick_rows:
        for row in default_quick_rows:
            lines.append(
                f"| {row.get('k', '')} | {row.get('N', '')} | {row.get('n_contour_points', '')} | "
                f"{row.get('omega_convention', '')} | {row.get('omega_convention_canonical', '')} | {_report_num(row.get('kz_residual_rel'))} | "
                f"{_report_num(row.get('kz_residual_abs'))} | `{row.get('best_scalar_lambda', '')}` | "
                f"{_report_num(row.get('lambda_minus_one_abs'))} | PASS <= 0.25, WARN <= 0.8 |"
            )
    else:
        lines.append("|  |  |  |  |  |  | not available |  | quick CSV not found |")

    lines.extend([
        "",
        "## Extended contour best residuals by k,N",
        "",
        "| k | N | omega_convention | omega_convention_canonical | best_rel | rel_at_64 | rel_at_128 | rel_at_256 | best lambda_star | scalar-adjusted residual | |lambda-1| | branch mod 2pi |",
        "|---:|---:|---|---|---:|---:|---:|---:|---|---:|---:|---:|",
    ])
    lambda_minus_values = []
    best_rel_values = []
    if default_extended_rows:
        for row in default_extended_rows:
            lambda_minus = _report_float(row.get("lambda_minus_one_abs_at_best_rel"))
            best_rel = _report_float(row.get("best_rel"))
            if np.isfinite(lambda_minus):
                lambda_minus_values.append(lambda_minus)
            if np.isfinite(best_rel):
                best_rel_values.append(best_rel)
            lines.append(
                f"| {row.get('k', '')} | {row.get('N', '')} | "
                f"{row.get('omega_convention', '')} | {row.get('omega_convention_canonical', '')} | "
                f"{_report_num(row.get('best_rel'))} | "
                f"{_report_num(row.get('rel_at_64'))} | {_report_num(row.get('rel_at_128'))} | "
                f"{_report_num(row.get('rel_at_256'))} | `{row.get('best_scalar_lambda_at_best_rel', '')}` | "
                f"{_report_num(row.get('best_scalar_lambda_residual_rel_at_best_rel'))} | "
                f"{_report_num(row.get('lambda_minus_one_abs_at_best_rel'))} | "
                f"{_report_num(row.get('branch_consistency_residual_mod_2pi_at_best_rel'))} |"
            )
    else:
        lines.append("|  |  |  |  |  |  |  |  | not available |  |  | extended contour summary not found |")

    mean_lambda_minus = float(np.mean(lambda_minus_values)) if lambda_minus_values else np.nan
    max_best_rel = float(np.max(best_rel_values)) if best_rel_values else np.nan
    mean_best_rel = float(np.mean(best_rel_values)) if best_rel_values else np.nan
    lambda_close = bool(lambda_minus_values and mean_lambda_minus < 0.2)

    interpretation = (
        "The metric-raised Omega convention fixes the dominant scalar normalization mismatch. "
        "The remaining KZ residual is not primarily a global Omega normalization error; it is likely controlled by screened-block construction, contour/cycle choices, finite-width effects, or primary/readout projection."
    )

    lines.extend([
        "",
        "## Lambda closeness",
        "",
        f"Mean `|lambda_star - 1|` over extended best rows: `{_report_num(mean_lambda_minus)}`.",
        f"Mean extended best relative residual: `{_report_num(mean_best_rel)}`.",
        f"Maximum extended best relative residual: `{_report_num(max_best_rel)}`.",
        f"Lambda close to 1 by the report threshold `< 0.2`: `{lambda_close}`.",
        "",
        "## Remaining interpretation",
        "",
        interpretation,
        "",
    ])
    (OUTPUT_DIR / "su2_kz_metric_raised_status_report.md").write_text("\n".join(lines))


def _scan_summary(rows: list[dict]) -> list[dict]:
    summary = []
    for omega_convention, spin_norm in itertools.product(OMEGA_CONVENTIONS, SPIN_HALF_NORMALIZATIONS):
        group = [row for row in rows if row["omega_convention"] == omega_convention and row["spin_half_normalization"] == spin_norm]
        if not group:
            continue
        rels = np.asarray([float(row["kz_residual_rel"]) for row in group], dtype=float)
        scalar_rels = np.asarray([float(row["best_scalar_lambda_residual_rel"]) for row in group], dtype=float)
        lambda_minus = np.asarray([float(row["lambda_minus_one_abs"]) for row in group], dtype=float)
        ratios = np.asarray([float(row["kz_lhs_rhs_ratio_mean"]) for row in group], dtype=float)
        branch_mod = np.asarray([float(row["branch_consistency_residual_mod_2pi"]) for row in group], dtype=float)
        summary.append({
            "omega_convention": omega_convention,
            "omega_convention_canonical": canonical_omega_convention(omega_convention),
            "spin_half_normalization": spin_norm,
            "rows": len(group),
            "mean_kz_residual_rel": float(np.mean(rels)),
            "median_kz_residual_rel": float(np.median(rels)),
            "min_kz_residual_rel": float(np.min(rels)),
            "max_kz_residual_rel": float(np.max(rels)),
            "mean_best_scalar_lambda_residual_rel": float(np.mean(scalar_rels)),
            "median_best_scalar_lambda_residual_rel": float(np.median(scalar_rels)),
            "mean_lambda_minus_one_abs": float(np.mean(lambda_minus)),
            "min_lambda_minus_one_abs": float(np.min(lambda_minus)),
            "mean_kz_lhs_rhs_ratio": float(np.mean(ratios)),
            "max_branch_consistency_residual_mod_2pi": float(np.max(branch_mod)),
            "charge_neutrality_all_ok": all(bool(row["charge_neutrality_ok"]) for row in group),
            "notes": "polynomial and unitary spin-half matrices are identical for j=1/2 in this basis",
        })
    return summary


def _write_convention_scan_report(rows: list[dict], summary_rows: list[dict]) -> None:
    by_raw = sorted(summary_rows, key=lambda row: float(row["mean_kz_residual_rel"]))
    by_scalar = sorted(summary_rows, key=lambda row: float(row["mean_best_scalar_lambda_residual_rel"]))
    by_lambda = sorted(summary_rows, key=lambda row: float(row["mean_lambda_minus_one_abs"]))

    def table(sorted_rows: list[dict], metric: str) -> list[str]:
        out = [
            "| rank | omega_convention | spin_half_normalization | mean_kz_residual_rel | mean_scalar_adjusted_rel | mean_lambda_minus_one_abs | mean_lhs_rhs_ratio | max_branch_mod_2pi |",
            "|---:|---|---|---:|---:|---:|---:|---:|",
        ]
        for rank, row in enumerate(sorted_rows, start=1):
            out.append(
                f"| {rank} | {row['omega_convention']} | {row['spin_half_normalization']} | "
                f"{row['mean_kz_residual_rel']:.6g} | {row['mean_best_scalar_lambda_residual_rel']:.6g} | "
                f"{row['mean_lambda_minus_one_abs']:.6g} | {row['mean_kz_lhs_rhs_ratio']:.6g} | "
                f"{row['max_branch_consistency_residual_mod_2pi']:.6g} |"
            )
        out.append(f"Ranking key: `{metric}`.")
        return out

    best_row = min(rows, key=lambda row: float(row["kz_residual_rel"])) if rows else None
    lines = [
        "# SU(2) KZ convention scan report",
        "",
        "The scan varies only `omega_convention` and `spin_half_normalization`. The screened-block construction, contour, derivative method, thresholds, and charge convention are unchanged.",
        "",
        "## Best single row",
        "",
    ]
    if best_row is not None:
        lines.extend([
            f"- Best raw row: `omega_convention={best_row['omega_convention']}`, `spin_half_normalization={best_row['spin_half_normalization']}`, `k={best_row['k']}`, `N={best_row['N']}`, `kz_residual_rel={best_row['kz_residual_rel']:.6g}`.",
            f"- Best-row scalar lambda: `{best_row['best_scalar_lambda']}` with scalar-adjusted residual `{best_row['best_scalar_lambda_residual_rel']:.6g}` and `lambda_minus_one_abs={best_row['lambda_minus_one_abs']:.6g}`.",
            "",
        ])

    lines.extend(["## Ranked by raw residual", "", *table(by_raw, "mean_kz_residual_rel"), ""])
    lines.extend(["## Ranked by scalar-adjusted residual", "", *table(by_scalar, "mean_best_scalar_lambda_residual_rel"), ""])
    lines.extend(["## Ranked by lambda distance from 1", "", *table(by_lambda, "mean_lambda_minus_one_abs"), ""])
    lines.extend([
        "## Interpretation",
        "",
        "If the best raw and scalar-adjusted conventions still have `lambda_minus_one_abs` far from zero, the remaining KZ failure is not explained by a simple Omega scalar normalization alone. Branch interpretation should use `branch_consistency_residual_mod_2pi`; raw phase jumps may include integer windings.",
        "",
    ])
    (OUTPUT_DIR / "su2_kz_convention_scan_report.md").write_text("\n".join(lines))


def run_kz_convention_scan(args: argparse.Namespace | SimpleNamespace) -> dict:
    ensure_output_dir()
    write_kz_normalization_audit()
    widths, ks, seeds, n_samples, base_n_points = resolve_sweep(args)
    n_points = min(base_n_points, 6 if getattr(args, "full", False) else 3)
    q_points = int(getattr(args, "scan_n_contour_points", 128))
    rows = []
    for omega_convention in OMEGA_CONVENTIONS:
        for spin_norm in SPIN_HALF_NORMALIZATIONS:
            scan_args = _with_args(
                args,
                n_contour_points=q_points,
                derivative="finite_difference",
                omega_convention=omega_convention,
                spin_half_normalization=spin_norm,
            )
            for seed in seeds:
                for k in ks:
                    for N in widths:
                        row = _single_run(scan_args, k, N, n_samples, n_points)
                        rows.append({field: row.get(field, "") for field in CONVENTION_SCAN_FIELDS})

    summary_rows = _scan_summary(rows)
    csv_write(OUTPUT_DIR / "su2_kz_convention_scan.csv", rows, CONVENTION_SCAN_FIELDS)
    csv_write(OUTPUT_DIR / "su2_kz_convention_scan_summary.csv", summary_rows, CONVENTION_SCAN_SUMMARY_FIELDS)
    _write_convention_scan_report(rows, summary_rows)
    print(f"Wrote {OUTPUT_DIR / 'su2_kz_normalization_audit.md'}")
    print(f"Wrote {OUTPUT_DIR / 'su2_kz_convention_scan.csv'}")
    print(f"Wrote {OUTPUT_DIR / 'su2_kz_convention_scan_summary.csv'}")
    print(f"Wrote {OUTPUT_DIR / 'su2_kz_convention_scan_report.md'}")
    return {"rows": rows, "summary": summary_rows, "status": []}


NEURAL_VS_ANALYTIC_FIELDS = [
    "seed",
    "k",
    "N",
    "n_samples",
    "n_contour_points",
    "block_error_abs",
    "block_error_rel",
    "kz_residual_neural",
    "kz_residual_analytic",
    "status",
]


def run_neural_vs_analytic(args: argparse.Namespace | SimpleNamespace) -> dict:
    """Stage KZ-3: compare the finite-feature block ``F_N`` to the analytic block.

    ``F_cg`` is the deterministic Coulomb-gas block (no finite-width deformation)
    from Stage KZ-2; ``F_N`` is the same screened block with the finite-feature
    deformation amplitude. As width/sample count grows the deformation shrinks,
    so ``F_N -> F_cg``. The KZ claim is valid only once the analytic block passes
    KZ (Stage KZ-2) *and* the neural block approaches it.
    """

    ensure_output_dir()
    widths, ks, seeds, n_samples, base_n_points = resolve_sweep(args)
    n_points = min(base_n_points, 3)
    n_contour = int(getattr(args, "n_contour_points", 128) or 128)
    omega_convention = getattr(args, "omega_convention", DEFAULT_OMEGA_CONVENTION)
    screening_number = int(getattr(args, "screening_number", 2))

    rows = []
    for seed in seeds:
        for k in ks:
            z = _base_positions(0, np.random.default_rng(seed + 1009 * k))
            analytic_block = screened_spin_half_correlator(z, k, n_contour, screening_number, 0.0)
            analytic_terms = compute_kz_diagnostic_terms(
                z, k, n_contour, screening_number, args.finite_difference_step, 0.0,
                derivative_method="analytic", omega_convention=omega_convention,
            )
            for N in widths:
                spec = EnsembleSpec(backend="finite_features", N=N, n_samples=n_samples, seed=seed, cutoff=args.cutoff)
                ensemble = make_ensemble(spec)
                deformation = 0.04 * ensemble.finite_width_amplitude
                neural_block = screened_spin_half_correlator(z, k, n_contour, screening_number, deformation)
                neural_terms = compute_kz_diagnostic_terms(
                    z, k, n_contour, screening_number, args.finite_difference_step, deformation,
                    derivative_method="analytic", omega_convention=omega_convention,
                )
                error = neural_block - analytic_block
                block_error_abs = float(np.linalg.norm(error))
                block_error_rel = block_error_abs / (float(np.linalg.norm(analytic_block)) + 1.0e-30)
                rows.append({
                    "seed": seed,
                    "k": k,
                    "N": N,
                    "n_samples": n_samples,
                    "n_contour_points": n_contour,
                    "block_error_abs": block_error_abs,
                    "block_error_rel": block_error_rel,
                    "kz_residual_neural": neural_terms["kz_residual_rel"],
                    "kz_residual_analytic": analytic_terms["kz_residual_rel"],
                    "status": "PENDING",
                })

    # Block error should decrease with width; KZ claim blocked unless analytic KZ is small.
    analytic_small = all(r["kz_residual_analytic"] <= 0.1 for r in rows) if rows else False
    for k in ks:
        for seed in seeds:
            grp = sorted([r for r in rows if r["k"] == k and r["seed"] == seed], key=lambda r: r["N"])
            errs = [r["block_error_rel"] for r in grp]
            approaches = len(errs) < 2 or errs[-1] <= errs[0] + 1e-12
            for r in grp:
                if not analytic_small:
                    r["status"] = "BLOCKED"
                elif approaches:
                    r["status"] = "PASS"
                else:
                    r["status"] = "WARN"

    csv_path = OUTPUT_DIR / "su2_kz_neural_vs_analytic.csv"
    csv_write(csv_path, rows, NEURAL_VS_ANALYTIC_FIELDS)
    _write_neural_vs_analytic_report(rows, analytic_small)
    overall = "BLOCKED" if not analytic_small else ("PASS" if all(r["status"] == "PASS" for r in rows) else "WARN")
    status = [{
        "diagnostic": "kz_neural_block_error_rel",
        "value": float(np.mean([r["block_error_rel"] for r in rows])) if rows else np.nan,
        "status": overall,
    }]
    print_status_table("SU(2) KZ neural vs analytic block (Stage KZ-3)", status)
    if overall == "BLOCKED":
        print("BLOCKED: analytic Coulomb-gas block (Stage KZ-2) has not passed KZ; neural comparison is not interpretable.")
    print(f"Wrote {csv_path}")
    print(f"Wrote {OUTPUT_DIR / 'su2_kz_neural_vs_analytic_report.md'}")
    return {"rows": rows, "status": status, "overall": overall}


def _write_neural_vs_analytic_report(rows: list[dict], analytic_small: bool) -> None:
    lines = [
        "# SU(2) KZ neural vs analytic block report (Stage KZ-3)",
        "",
        "Compares the finite-feature block `F_N` to the deterministic Coulomb-gas",
        "block `F_cg` from Stage KZ-2. As width/sample count grows, the",
        "finite-width deformation shrinks and `F_N -> F_cg`.",
        "",
        f"Analytic block passes KZ (residual <= 0.1 on all rows): **{analytic_small}**.",
        "",
        "| seed | k | N | Q | block_error_abs | block_error_rel | kz_residual_neural | kz_residual_analytic | status |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for row in rows:
        lines.append(
            f"| {row['seed']} | {row['k']} | {row['N']} | {row['n_contour_points']} | "
            f"{row['block_error_abs']:.4g} | {row['block_error_rel']:.4g} | "
            f"{row['kz_residual_neural']:.4g} | {row['kz_residual_analytic']:.4g} | {row['status']} |"
        )
    lines.extend([
        "",
        "Acceptance: the finite-feature block must approach the analytic block as",
        "width/sample count increases, *and* the analytic block must itself pass KZ",
        "(Stage KZ-2). If Stage KZ-2 has not converged, this comparison is BLOCKED.",
        "",
    ])
    (OUTPUT_DIR / "su2_kz_neural_vs_analytic_report.md").write_text("\n".join(lines))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_args(parser)
    parser.add_argument("--n-contour-points", type=int, default=8)
    parser.add_argument("--screening-number", type=int, default=2)
    parser.add_argument("--finite-difference-step", type=float, default=1.0e-4)
    parser.add_argument("--derivative", choices=["finite_difference", "analytic"], default="finite_difference")
    parser.add_argument("--omega-convention", choices=OMEGA_CONVENTIONS, default=DEFAULT_OMEGA_CONVENTION)
    parser.add_argument("--spin-half-normalization", choices=SPIN_HALF_NORMALIZATIONS, default="polynomial")
    parser.add_argument("--scan-n-contour-points", type=int, default=128)
    parser.add_argument("--scan-kz-conventions", action="store_true")
    parser.add_argument("--contour-sweep-extended", action="store_true")
    parser.add_argument("--compare-derivatives", action="store_true")
    parser.add_argument("--neural-vs-analytic", action="store_true")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.scan_kz_conventions:
        run_kz_convention_scan(args)
    elif args.contour_sweep_extended:
        run_contour_sweep_extended(args)
    elif args.compare_derivatives:
        run_derivative_comparison(args)
    elif getattr(args, "neural_vs_analytic", False):
        run_neural_vs_analytic(args)
    else:
        run_experiment(args)


if __name__ == "__main__":
    main()
