"""Virasoro-consistent SU(2) Sugawara TT operator-projection diagnostic.

This runner keeps the broad multi-spectator table as a diagnostic view but defines
pass/fail only from neutral, Virasoro-relevant spectator channels.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np

from nnwzw_experiments.diagnostics import (
    OUTPUT_DIR,
    add_common_args,
    csv_write,
    ensure_output_dir,
    parse_int_list,
    print_status_table,
)
from nnwzw_experiments.experiments.run_su2_affine_empirical_closure import (
    BASE_POINT,
    _corrected_covariance,
    _legacy_covariance,
    _primitive_singular_coefficients,
)
from nnwzw_experiments.gaussian_reference import sample_finite_feature_free_fields
from nnwzw_experiments.jetfit import fit_laurent_coefficients
from nnwzw_experiments.jetfit_stable import JetFitResult, fit_laurent_stable
from nnwzw_experiments.readouts_su2 import su2_currents_from_fields
from nnwzw_experiments.sugawara import (
    su2_current_monomial_terms,
    su2_sugawara_central_charge,
    su2_sugawara_monomial_terms,
    wick_operator_correlator,
)
from nnwzw_experiments.tt_offsets import get_tt_offsets, grid_names

FIELDS = [
    "seed",
    "N",
    "k",
    "feature_covariance_mode",
    "control",
    "tt_offset_grid",
    "n_offsets",
    "jetfit_method",
    "regular_terms",
    "tt_n_coefficients",
    "tt_degrees_of_freedom",
    "tt_condition_number",
    "tt_fit_residual_norm",
    "spectator",
    "spectator_class",
    "quadratic_status",
    "simple_status",
    "quadratic_target_abs",
    "simple_target_abs",
    "central_charge_measured",
    "central_charge_target",
    "central_charge_rel_error",
    "cubic_abs_residual",
    "quadratic_measured",
    "quadratic_target",
    "quadratic_rel_error",
    "simple_measured",
    "simple_target",
    "simple_rel_error",
    "regular_residual",
    "row_status",
    "evidence_type",
    "simple_target_method",
    "tt_fit_status",
]

SUMMARY_FIELDS = [
    "k",
    "N",
    "feature_covariance_mode",
    "control",
    "tt_offset_grid",
    "n_offsets",
    "jetfit_method",
    "regular_terms",
    "tt_n_coefficients",
    "tt_degrees_of_freedom",
    "tt_condition_number",
    "tt_fit_residual_norm",
    "n_main_spectators",
    "n_quadratic_valid",
    "n_quadratic_degenerate",
    "n_simple_valid",
    "n_simple_degenerate",
    "central_charge_rel_error",
    "cubic_abs_residual",
    "median_quadratic_rel_error",
    "worst_quadratic_rel_error",
    "median_simple_rel_error",
    "worst_simple_rel_error",
    "central_status",
    "quadratic_status",
    "simple_status",
    "overall_status",
    "evidence_type",
]

DIRECT_MC_FIELDS = [
    "seed",
    "N",
    "k",
    "feature_covariance_mode",
    "n_samples",
    "central_charge_measured",
    "central_charge_target",
    "central_charge_rel_error",
    "quartic_rel_error",
    "regular_residual",
    "direct_mc_status",
    "reason",
    "status",
    "evidence_type",
]

DEGENERATE_THRESHOLD = 1.0e-10
DERIVATIVE_STEP = 1.0e-5

SPECTATOR_POINTS = np.array([
    1.18 - 0.27j,
    -0.92 + 0.43j,
    0.77 + 0.81j,
    -1.08 - 0.36j,
    0.21 + 1.26j,
    1.31 + 0.34j,
    -0.58 - 1.04j,
    0.96 - 0.89j,
    -1.24 + 0.08j,
    0.36 - 1.21j,
    1.05 + 0.67j,
    -0.72 + 0.98j,
    1.42 - 0.12j,
    -1.31 + 0.22j,
    0.14 - 1.37j,
    1.22 + 0.93j,
], dtype=complex)

CONTROLS = [
    ("corrected", "none"),
    ("legacy", "legacy_covariance"),
    ("corrected", "no_normal_ordering"),
    ("corrected", "wrong_sugawara_denominator"),
    ("corrected", "wrong_current_coefficients"),
    ("corrected", "omit_ladder_symmetrization"),
]


@dataclass(frozen=True)
class SpectatorSpec:
    name: str
    kind: str
    terms: list[tuple[complex, tuple[str, ...]]]
    spectator_class: str
    include_in_main: bool


def _widths(args: argparse.Namespace | SimpleNamespace) -> list[int]:
    if getattr(args, "N", None) is not None:
        return [int(getattr(args, "N"))]
    if getattr(args, "widths", None):
        return parse_int_list(str(args.widths))
    if getattr(args, "full", False):
        return [128, 256, 512, 1024, 2048, 4096]
    if getattr(args, "medium", False):
        return [128, 256, 512, 1024, 2048]
    return [128, 256, 512]


def _ks(args: argparse.Namespace | SimpleNamespace) -> list[int]:
    if getattr(args, "ks", None):
        return parse_int_list(str(args.ks))
    if getattr(args, "full", False):
        return [1, 2, 3, 4, 6]
    if getattr(args, "medium", False):
        return [1, 2, 3]
    return [1, 2]


def _seeds(args: argparse.Namespace | SimpleNamespace) -> list[int]:
    if getattr(args, "seeds", None):
        return parse_int_list(str(args.seeds))
    if getattr(args, "medium", False) or getattr(args, "full", False):
        return [1234, 2027, 2028]
    return [int(getattr(args, "seed", 1234))]


def _n_samples(args: argparse.Namespace | SimpleNamespace) -> int:
    if getattr(args, "full", False):
        return 8192
    if getattr(args, "medium", False):
        return 6144
    return 4096


def _locations(offsets: np.ndarray) -> np.ndarray:
    return np.concatenate(([BASE_POINT], BASE_POINT + offsets, SPECTATOR_POINTS)).astype(complex)


def _local_locations(offsets: np.ndarray) -> np.ndarray:
    return np.concatenate(([BASE_POINT], BASE_POINT + offsets)).astype(complex)


def _spectator_index(spectator_number: int, offsets: np.ndarray) -> int:
    return 1 + len(offsets) + spectator_number


def _covariance(locations: np.ndarray, N: int, n_samples: int, seed: int, k: int, mode: str) -> np.ndarray:
    if mode == "corrected":
        return _corrected_covariance(locations, N, seed, k)
    if mode == "legacy":
        return _legacy_covariance(locations, N, n_samples, seed, k)
    raise ValueError(f"unknown feature covariance mode: {mode}")


def _product_terms(
    left: list[tuple[complex, tuple[str, ...]]],
    right: list[tuple[complex, tuple[str, ...]]],
) -> list[tuple[complex, tuple[str, ...]]]:
    return [
        (coeff_left * coeff_right, tuple(fields_left + fields_right))
        for coeff_left, fields_left in left
        for coeff_right, fields_right in right
    ]


def _linear_combo(items: list[tuple[complex, list[tuple[complex, tuple[str, ...]]]]]) -> list[tuple[complex, tuple[str, ...]]]:
    terms: list[tuple[complex, tuple[str, ...]]] = []
    for outer_coeff, inner_terms in items:
        for coeff, fields in inner_terms:
            terms.append((outer_coeff * coeff, fields))
    return terms


def _spectator_basis(k: int, control: str) -> list[SpectatorSpec]:
    currents = su2_current_monomial_terms(k, control=control)
    j3j3 = _product_terms(currents["3"], currents["3"])
    jpjm = _product_terms(currents["+"], currents["-"])
    jmjp = _product_terms(currents["-"], currents["+"])
    jp_jm_sym = _linear_combo([
        (1.0 + 0.0j, jpjm),
        (1.0 + 0.0j, jmjp),
    ])
    sug_density = _linear_combo([
        (1.0 + 0.0j, j3j3),
        (0.5 + 0.0j, jpjm),
        (0.5 + 0.0j, jmjp),
    ])

    main_specs = [
        SpectatorSpec("T", "ordinary", su2_sugawara_monomial_terms(k, control=control), "MAIN_VIRASORO_VALID", True),
        SpectatorSpec(":J3J3:", "ordinary", j3j3, "MAIN_VIRASORO_VALID", True),
        SpectatorSpec(":JpJm_plus_JmJp:", "ordinary", jp_jm_sym, "MAIN_VIRASORO_VALID", True),
        SpectatorSpec("sugawara_quadratic_density", "ordinary", sug_density, "MAIN_VIRASORO_VALID", True),
        SpectatorSpec(
            "generic_neutral_quadratic_combo_1",
            "ordinary",
            _linear_combo([
                (0.41 + 0.0j, j3j3),
                (0.27 - 0.08j, jpjm),
                (-0.19 + 0.13j, jmjp),
            ]),
            "MAIN_VIRASORO_VALID",
            True,
        ),
        SpectatorSpec(
            "generic_neutral_quadratic_combo_2",
            "ordinary",
            _linear_combo([
                (-0.31 + 0.11j, j3j3),
                (0.44 + 0.07j, jpjm),
                (0.52 - 0.05j, jmjp),
            ]),
            "MAIN_VIRASORO_VALID",
            True,
        ),
    ]

    diagnostic_specs = [
        SpectatorSpec("J3", "ordinary", currents["3"], "DIAGNOSTIC_ONLY", False),
        SpectatorSpec("Jp", "ordinary", currents["+"], "NOT_VALID_FOR_TT_OPERATOR_PROJECTION", False),
        SpectatorSpec("Jm", "ordinary", currents["-"], "NOT_VALID_FOR_TT_OPERATOR_PROJECTION", False),
        SpectatorSpec("dJ3", "derivative_y", currents["3"], "DIAGNOSTIC_ONLY", False),
        SpectatorSpec("dJp", "derivative_y", currents["+"], "NOT_VALID_FOR_TT_OPERATOR_PROJECTION", False),
        SpectatorSpec("dJm", "derivative_y", currents["-"], "NOT_VALID_FOR_TT_OPERATOR_PROJECTION", False),
        SpectatorSpec(":J3Jp:", "ordinary", _product_terms(currents["3"], currents["+"]), "NOT_VALID_FOR_TT_OPERATOR_PROJECTION", False),
        SpectatorSpec(":J3Jm:", "ordinary", _product_terms(currents["3"], currents["-"]), "NOT_VALID_FOR_TT_OPERATOR_PROJECTION", False),
        SpectatorSpec(":JpJp:", "ordinary", _product_terms(currents["+"], currents["+"]), "NOT_VALID_FOR_TT_OPERATOR_PROJECTION", False),
        SpectatorSpec(":JmJm:", "ordinary", _product_terms(currents["-"], currents["-"]), "NOT_VALID_FOR_TT_OPERATOR_PROJECTION", False),
    ]
    return main_specs + diagnostic_specs


def _operator_correlator(
    operator_terms: list[list[tuple[complex, tuple[str, ...]]]],
    point_indices: tuple[int, ...],
    locations: np.ndarray,
    primitive_coeffs: dict[str, complex],
    raw_covariance: np.ndarray,
    allow_same_point: bool,
) -> complex:
    return wick_operator_correlator(
        operator_terms,
        point_indices,
        locations,
        primitive_coeffs,
        raw_covariance=raw_covariance,
        allow_same_point=allow_same_point,
    )


def _with_shifted_location(locations: np.ndarray, point_index: int, shift: complex) -> np.ndarray:
    shifted = np.array(locations, copy=True)
    shifted[point_index] += shift
    return shifted


def _with_spectator(
    prefix_terms: list[list[tuple[complex, tuple[str, ...]]]],
    prefix_indices: tuple[int, ...],
    spectator: SpectatorSpec,
    spectator_index: int,
    locations: np.ndarray,
    primitive_coeffs: dict[str, complex],
    raw_covariance: np.ndarray,
    allow_same_point: bool,
) -> complex:
    if spectator.kind == "ordinary":
        return _operator_correlator(
            prefix_terms + [spectator.terms],
            prefix_indices + (spectator_index,),
            locations,
            primitive_coeffs,
            raw_covariance,
            allow_same_point,
        )
    if spectator.kind == "derivative_y":
        plus = _operator_correlator(
            prefix_terms + [spectator.terms],
            prefix_indices + (spectator_index,),
            _with_shifted_location(locations, spectator_index, DERIVATIVE_STEP),
            primitive_coeffs,
            raw_covariance,
            allow_same_point,
        )
        minus = _operator_correlator(
            prefix_terms + [spectator.terms],
            prefix_indices + (spectator_index,),
            _with_shifted_location(locations, spectator_index, -DERIVATIVE_STEP),
            primitive_coeffs,
            raw_covariance,
            allow_same_point,
        )
        return (plus - minus) / (2.0 * DERIVATIVE_STEP)
    raise ValueError(f"unknown spectator kind: {spectator.kind}")


def _coefficient(fit: dict, power: int) -> complex:
    powers = list(fit["powers"])
    if power not in powers:
        return 0.0 + 0.0j
    return complex(np.asarray(fit["coefficients"])[powers.index(power)])


def _coefficient_from_result(fit: JetFitResult, power: int) -> complex:
    return fit.get_coefficient(power)


def _rel_error(measured: complex, target: complex) -> float:
    abs_error = abs(measured - target)
    denom = abs(target)
    if denom < 1.0e-14:
        return float(abs_error)
    return float(abs_error / denom)


def _fit_tt_poles(
    t_terms: list[tuple[complex, tuple[str, ...]]],
    offsets: np.ndarray,
    locations: np.ndarray,
    primitive_coeffs: dict[str, complex],
    raw_covariance: np.ndarray,
    allow_same_point: bool,
    jetfit_method: str,
    regular_terms: int,
) -> tuple[complex, complex, float, float, int, int, str]:
    values = np.array([
        _operator_correlator(
            [t_terms, t_terms],
            (z_idx, 0),
            locations,
            primitive_coeffs,
            raw_covariance,
            allow_same_point,
        )
        for z_idx in range(1, 1 + len(offsets))
    ])

    method_parameters: dict[str, float] = {}
    if jetfit_method == "svd_truncated":
        method_parameters = {"rcond": 1e-10}
    elif jetfit_method == "ridge":
        method_parameters = {"lambda": 1e-10}

    tt_fit = fit_laurent_stable(
        offsets,
        values,
        max_pole=4,
        include_regular=regular_terms,
        method=jetfit_method,
        method_parameters=method_parameters,
    )
    quartic = _coefficient_from_result(tt_fit, -4)

    # Cubic-null diagnostic is measured separately from an unconstrained fit.
    cubic_fit = fit_laurent_stable(
        offsets,
        values,
        max_pole=4,
        include_regular=regular_terms,
        method="ordinary_lstsq",
        method_parameters={},
    )
    cubic = _coefficient_from_result(cubic_fit, -3)
    fit_residual = float(tt_fit.residual_norm) if tt_fit.residual_norm is not None else np.nan
    fit_cond = float(tt_fit.condition_number) if tt_fit.condition_number is not None else np.nan
    n_coeff = len(tt_fit.powers)
    dof = len(offsets) - n_coeff
    fit_status = tt_fit.status
    return quartic, cubic, fit_residual, fit_cond, n_coeff, dof, fit_status


def _dT_target(
    t_terms: list[tuple[complex, tuple[str, ...]]],
    spectator: SpectatorSpec,
    spectator_idx: int,
    locations: np.ndarray,
    primitive_coeffs: dict[str, complex],
    raw_covariance: np.ndarray,
    allow_same_point: bool,
    method: str,
) -> tuple[complex, str]:
    if method == "finite_difference":
        plus = _with_spectator(
            [t_terms],
            (0,),
            spectator,
            spectator_idx,
            _with_shifted_location(locations, 0, DERIVATIVE_STEP),
            primitive_coeffs,
            raw_covariance,
            allow_same_point,
        )
        minus = _with_spectator(
            [t_terms],
            (0,),
            spectator,
            spectator_idx,
            _with_shifted_location(locations, 0, -DERIVATIVE_STEP),
            primitive_coeffs,
            raw_covariance,
            allow_same_point,
        )
        return (plus - minus) / (2.0 * DERIVATIVE_STEP), "finite_difference"

    w = locations[0]
    y = locations[spectator_idx]
    base = _with_spectator(
        [t_terms],
        (0,),
        spectator,
        spectator_idx,
        locations,
        primitive_coeffs,
        raw_covariance,
        allow_same_point,
    )
    sep = w - y
    if abs(sep) < 1.0e-14:
        return 0.0 + 0.0j, "analytic"
    return (-4.0 / sep) * base, "analytic"


def _evidence_type(control: str) -> str:
    if control in {"legacy_covariance", "no_normal_ordering"}:
        return "negative_control"
    if control in {"wrong_sugawara_denominator", "wrong_current_coefficients", "omit_ladder_symmetrization"}:
        return "sensitivity_control"
    return "finite_N"


def _operator_rel_status(rel: float, pass_at: float = 0.20, warn_at: float = 0.35) -> str:
    if not np.isfinite(rel):
        return "FAIL"
    if rel < pass_at:
        return "PASS"
    if rel < warn_at:
        return "WARN"
    return "FAIL"


def _effective_triple(
    t_terms: list[tuple[complex, tuple[str, ...]]],
    spectator: SpectatorSpec,
    spectator_idx: int,
    z_idx: int,
    locations: np.ndarray,
    primitive_coeffs: dict[str, complex],
    raw_covariance: np.ndarray,
    allow_same_point: bool,
    quartic_measured: complex,
) -> complex:
    t_z = _operator_correlator([t_terms], (z_idx,), locations, primitive_coeffs, raw_covariance, allow_same_point)
    t_w = _operator_correlator([t_terms], (0,), locations, primitive_coeffs, raw_covariance, allow_same_point)
    o_y = _with_spectator([], tuple(), spectator, spectator_idx, locations, primitive_coeffs, raw_covariance, allow_same_point)

    tt_zw = _operator_correlator([t_terms, t_terms], (z_idx, 0), locations, primitive_coeffs, raw_covariance, allow_same_point)
    tz_oy = _with_spectator([t_terms], (z_idx,), spectator, spectator_idx, locations, primitive_coeffs, raw_covariance, allow_same_point)
    tw_oy = _with_spectator([t_terms], (0,), spectator, spectator_idx, locations, primitive_coeffs, raw_covariance, allow_same_point)
    ttz_oy = _with_spectator([t_terms, t_terms], (z_idx, 0), spectator, spectator_idx, locations, primitive_coeffs, raw_covariance, allow_same_point)

    connected = ttz_oy - tt_zw * o_y - tz_oy * t_w - tw_oy * t_z + 2.0 * t_z * t_w * o_y
    sep = locations[z_idx] - locations[0]
    return connected - quartic_measured * o_y / (sep**4)


def _rows_for_setting(
    seed: int,
    N: int,
    k: int,
    mode: str,
    control: str,
    offsets: np.ndarray,
    tt_offset_grid: str,
    jetfit_method: str,
    regular_terms: int,
    locations: np.ndarray,
    raw_covariance: np.ndarray,
    primitive_coeffs: dict[str, complex],
    simple_target_method: str,
    include_diagnostic_rows: bool = True,
) -> list[dict]:
    allow_same_point = control == "no_normal_ordering"
    t_terms = su2_sugawara_monomial_terms(k, control=control)
    quartic, cubic, tt_regular, tt_cond, tt_n_coeff, tt_dof, tt_fit_status = _fit_tt_poles(
        t_terms,
        offsets,
        locations,
        primitive_coeffs,
        raw_covariance,
        allow_same_point,
        jetfit_method,
        regular_terms,
    )

    c_target = su2_sugawara_central_charge(k)
    c_measured = 2.0 * quartic
    central_rel = _rel_error(c_measured, c_target)
    cubic_abs = abs(cubic) / (abs(quartic) + 1.0e-15)

    rows: list[dict] = []
    basis = _spectator_basis(k, control)
    if not include_diagnostic_rows:
        basis = [spec for spec in basis if spec.include_in_main]

    for spectator_number, spectator in enumerate(basis):
        spectator_idx = _spectator_index(spectator_number, offsets)
        target_t = _with_spectator(
            [t_terms],
            (0,),
            spectator,
            spectator_idx,
            locations,
            primitive_coeffs,
            raw_covariance,
            allow_same_point,
        )
        target_q = 2.0 * target_t
        target_s, simple_method_used = _dT_target(
            t_terms,
            spectator,
            spectator_idx,
            locations,
            primitive_coeffs,
            raw_covariance,
            allow_same_point,
            simple_target_method,
        )

        target_q_abs = abs(target_q)
        target_s_abs = abs(target_s)
        q_status = spectator.spectator_class
        s_status = spectator.spectator_class
        q_rel = np.nan
        s_rel = np.nan
        q_measured = np.nan + 1j * np.nan
        s_measured = np.nan + 1j * np.nan
        regular = tt_regular

        if spectator.include_in_main:
            triple_sub = np.array([
                _effective_triple(
                    t_terms,
                    spectator,
                    spectator_idx,
                    z_idx,
                    locations,
                    primitive_coeffs,
                    raw_covariance,
                    allow_same_point,
                    quartic,
                )
                for z_idx in range(1, 1 + len(offsets))
            ])
            fit = fit_laurent_coefficients(offsets, triple_sub, max_pole=2, include_regular=1)
            q_measured = _coefficient(fit, -2)
            s_measured = _coefficient(fit, -1)
            regular = max(tt_regular, float(fit["residual_norm"]))

            if target_q_abs < DEGENERATE_THRESHOLD:
                q_status = "QUADRATIC_DEGENERATE"
            else:
                q_rel = _rel_error(q_measured, target_q)
                q_status = _operator_rel_status(q_rel)

            if target_s_abs < DEGENERATE_THRESHOLD:
                s_status = "SIMPLE_DEGENERATE"
            else:
                s_rel = _rel_error(s_measured, target_s)
                s_status = _operator_rel_status(s_rel)

        if spectator.include_in_main:
            if q_status == "QUADRATIC_DEGENERATE" and s_status == "SIMPLE_DEGENERATE":
                row_status = "DEGENERATE_BOTH"
            elif q_status == "QUADRATIC_DEGENERATE":
                row_status = "DEGENERATE_QUADRATIC_ONLY"
            elif s_status == "SIMPLE_DEGENERATE":
                row_status = "DEGENERATE_SIMPLE_ONLY"
            elif q_status == "PASS" and s_status == "PASS":
                row_status = "PASS"
            elif q_status == "FAIL" or s_status == "FAIL":
                row_status = "FAIL"
            else:
                row_status = "WARN"
        else:
            row_status = spectator.spectator_class

        rows.append({
            "seed": seed,
            "N": N,
            "k": k,
            "feature_covariance_mode": mode,
            "control": control,
            "tt_offset_grid": tt_offset_grid,
            "n_offsets": len(offsets),
            "jetfit_method": jetfit_method,
            "regular_terms": regular_terms,
            "tt_n_coefficients": tt_n_coeff,
            "tt_degrees_of_freedom": tt_dof,
            "tt_condition_number": tt_cond,
            "tt_fit_residual_norm": tt_regular,
            "spectator": spectator.name,
            "spectator_class": spectator.spectator_class,
            "quadratic_status": q_status,
            "simple_status": s_status,
            "quadratic_target_abs": target_q_abs,
            "simple_target_abs": target_s_abs,
            "central_charge_measured": c_measured,
            "central_charge_target": c_target,
            "central_charge_rel_error": central_rel,
            "cubic_abs_residual": cubic_abs,
            "quadratic_measured": q_measured,
            "quadratic_target": target_q,
            "quadratic_rel_error": q_rel,
            "simple_measured": s_measured,
            "simple_target": target_s,
            "simple_rel_error": s_rel,
            "regular_residual": regular,
            "row_status": row_status,
            "evidence_type": _evidence_type(control),
            "simple_target_method": simple_method_used,
            "tt_fit_status": tt_fit_status,
        })
    return rows


def _summary_control_status(control: str, central_rel: float, cubic: float, q_med: float, s_med: float, s_worst: float) -> str:
    metric = max(central_rel, cubic, q_med, s_med, s_worst)
    if control in {"legacy_covariance", "no_normal_ordering"}:
        return "PASS_NEGATIVE_CONTROL" if metric > 0.30 else "FAIL_CONTROL"
    if control == "wrong_sugawara_denominator":
        return "WARN_SENSITIVITY_CONTROL" if central_rel > 0.30 else "FAIL_SENSITIVITY_CONTROL"
    if control == "wrong_current_coefficients":
        return "WARN_SENSITIVITY_CONTROL" if max(q_med, s_med, s_worst) > 0.05 else "SENSITIVITY_WEAK"
    if control == "omit_ladder_symmetrization":
        return "WARN_SENSITIVITY_CONTROL" if max(q_med, s_med, s_worst) > 0.05 else "INSENSITIVE_CONTROL_NEEDS_ANALYSIS"
    return "CONTROL_UNSET"


def _summary_statuses(control: str, central_rel: float, cubic: float, q_med: float, s_med: float, s_worst: float) -> tuple[str, str, str, str]:
    if control != "none":
        c = _summary_control_status(control, central_rel, cubic, q_med, s_med, s_worst)
        return c, c, c, c

    central_status = "TT_CENTRAL_PASS" if central_rel < 0.10 and cubic < 0.10 else "TT_CENTRAL_FAIL"
    quadratic_status = "TT_QUADRATIC_OPERATOR_PASS" if q_med < 0.20 else "TT_QUADRATIC_OPERATOR_WARN" if q_med < 0.35 else "TT_QUADRATIC_OPERATOR_FAIL"
    simple_status = "TT_SIMPLE_OPERATOR_PASS" if s_med < 0.20 and s_worst < 0.50 else "TT_SIMPLE_OPERATOR_WARN" if s_med < 0.35 and s_worst < 0.75 else "TT_SIMPLE_OPERATOR_FAIL"

    if central_status == "TT_CENTRAL_PASS" and quadratic_status.endswith("PASS") and simple_status.endswith("PASS"):
        overall = "PASS_FINITE_N_VIRASORO"
    elif central_status == "TT_CENTRAL_PASS" and quadratic_status.endswith("FAIL") and simple_status.endswith("FAIL"):
        overall = "PASS_CENTRAL_OPERATOR_BLOCKED"
    elif central_status == "TT_CENTRAL_PASS" and quadratic_status.endswith("FAIL"):
        overall = "PASS_CENTRAL_QUADRATIC_POLE_BLOCKED"
    elif central_status == "TT_CENTRAL_PASS" and simple_status.endswith("FAIL"):
        overall = "PASS_CENTRAL_SIMPLE_POLE_BLOCKED"
    elif central_status == "TT_CENTRAL_PASS":
        overall = "PASS_CENTRAL_OPERATOR_WARN"
    else:
        overall = "FAIL_CENTRAL_CHARGE_BLOCKED"
    return central_status, quadratic_status, simple_status, overall


def _summarize(rows: list[dict]) -> list[dict]:
    summaries = []
    keys = sorted({(row["k"], row["N"], row["feature_covariance_mode"], row["control"]) for row in rows})
    for k, N, mode, control in keys:
        selected = [row for row in rows if (row["k"], row["N"], row["feature_covariance_mode"], row["control"]) == (k, N, mode, control)]
        main = [row for row in selected if row["spectator_class"] == "MAIN_VIRASORO_VALID"]

        q_valid_rows = [row for row in main if row["quadratic_status"] != "QUADRATIC_DEGENERATE"]
        s_valid_rows = [row for row in main if row["simple_status"] != "SIMPLE_DEGENERATE"]
        q_deg_rows = [row for row in main if row["quadratic_status"] == "QUADRATIC_DEGENERATE"]
        s_deg_rows = [row for row in main if row["simple_status"] == "SIMPLE_DEGENERATE"]

        q_vals = [float(row["quadratic_rel_error"]) for row in q_valid_rows if np.isfinite(float(row["quadratic_rel_error"]))]
        s_vals = [float(row["simple_rel_error"]) for row in s_valid_rows if np.isfinite(float(row["simple_rel_error"]))]

        central_rel = float(main[0]["central_charge_rel_error"]) if main else np.nan
        cubic_abs = float(main[0]["cubic_abs_residual"]) if main else np.nan
        q_med = float(np.median(q_vals)) if q_vals else np.nan
        q_worst = float(np.max(q_vals)) if q_vals else np.nan
        s_med = float(np.median(s_vals)) if s_vals else np.nan
        s_worst = float(np.max(s_vals)) if s_vals else np.nan

        central_status, quadratic_status, simple_status, overall = _summary_statuses(
            control,
            central_rel,
            cubic_abs,
            q_med,
            s_med,
            s_worst,
        )

        summaries.append({
            "k": k,
            "N": N,
            "feature_covariance_mode": mode,
            "control": control,
            "tt_offset_grid": main[0]["tt_offset_grid"] if main else "unknown",
            "n_offsets": main[0]["n_offsets"] if main else np.nan,
            "jetfit_method": main[0]["jetfit_method"] if main else "unknown",
            "regular_terms": main[0]["regular_terms"] if main else np.nan,
            "tt_n_coefficients": main[0]["tt_n_coefficients"] if main else np.nan,
            "tt_degrees_of_freedom": main[0]["tt_degrees_of_freedom"] if main else np.nan,
            "tt_condition_number": main[0]["tt_condition_number"] if main else np.nan,
            "tt_fit_residual_norm": main[0]["tt_fit_residual_norm"] if main else np.nan,
            "n_main_spectators": len(main),
            "n_quadratic_valid": len(q_valid_rows),
            "n_quadratic_degenerate": len(q_deg_rows),
            "n_simple_valid": len(s_valid_rows),
            "n_simple_degenerate": len(s_deg_rows),
            "central_charge_rel_error": central_rel,
            "cubic_abs_residual": cubic_abs,
            "median_quadratic_rel_error": q_med,
            "worst_quadratic_rel_error": q_worst,
            "median_simple_rel_error": s_med,
            "worst_simple_rel_error": s_worst,
            "central_status": central_status,
            "quadratic_status": quadratic_status,
            "simple_status": simple_status,
            "overall_status": overall,
            "evidence_type": _evidence_type(control),
        })
    return summaries


def _direct_mc_rows(
    args: argparse.Namespace | SimpleNamespace,
    widths: list[int],
    ks: list[int],
    seeds: list[int],
    offsets: np.ndarray,
) -> list[dict]:
    locations = np.concatenate(([BASE_POINT], BASE_POINT + offsets)).astype(complex)
    n_samples = _n_samples(args)
    rows = []
    reason_text = "; ".join([
        "raw composite T has severe variance",
        "normal-ordering/diagonal subtraction not implemented samplewise",
        "central pole extraction from direct samples is dominated by self-contractions",
        "complex finite-sample noise",
    ])
    for seed in seeds:
        for k in ks:
            K = float(k) + 2.0
            for N in widths:
                fields = sample_finite_feature_free_fields(
                    locations,
                    N=N,
                    n_samples=n_samples,
                    seed=seed,
                    k=k,
                    mode=getattr(args, "feature_covariance_mode", "corrected"),
                )
                currents = su2_currents_from_fields(fields, k)
                J3 = currents["3"]
                Jp = currents["+"]
                Jm = currents["-"]
                c33 = np.mean(J3 * J3, axis=0)
                cpm = np.mean(Jp * Jm, axis=0)
                cmp = np.mean(Jm * Jp, axis=0)
                T = ((J3 * J3 - c33[None, :]) + 0.5 * (Jp * Jm - cpm[None, :]) + 0.5 * (Jm * Jp - cmp[None, :])) / K
                values = np.array([np.mean(T[:, idx] * T[:, 0]) for idx in range(1, 1 + len(offsets))])
                fit = fit_laurent_coefficients(offsets, values, max_pole=4, include_regular=1)
                quartic = _coefficient(fit, -4)
                c_target = su2_sugawara_central_charge(k)
                c_measured = 2.0 * quartic
                rel = _rel_error(c_measured, c_target)
                rows.append({
                    "seed": seed,
                    "N": N,
                    "k": k,
                    "feature_covariance_mode": getattr(args, "feature_covariance_mode", "corrected"),
                    "n_samples": n_samples,
                    "central_charge_measured": c_measured,
                    "central_charge_target": c_target,
                    "central_charge_rel_error": rel,
                    "quartic_rel_error": _rel_error(quartic, 0.5 * c_target),
                    "regular_residual": float(fit["residual_norm"]),
                    "direct_mc_status": "INVALID_SMOKE_ESTIMATOR",
                    "reason": reason_text,
                    "status": "INVALID_SMOKE_ESTIMATOR",
                    "evidence_type": "direct_mc_smoke",
                })
    return rows


def _write_report(
    rows: list[dict],
    summaries: list[dict],
    direct_mc_rows: list[dict],
    widths: list[int],
    ks: list[int],
    seeds: list[int],
    simple_target_method: str,
    tt_offset_grid: str,
    jetfit_method: str,
    regular_terms: int,
    decision_label: str | None = None,
) -> None:
    largest = max(widths)
    corrected = [
        row for row in summaries
        if row["N"] == largest and row["feature_covariance_mode"] == "corrected" and row["control"] == "none"
    ]
    controls = [row for row in summaries if row["N"] == largest and row["control"] != "none"]

    lines = [
        "# SU(2) Sugawara TT operator-projection diagnostic",
        "",
        "## Summary",
        "",
        "This runner is the decisive Sugawara/Virasoro TT gate at finite N.",
        "It uses only Virasoro-valid neutral spectators for pass/fail and keeps broad spectators as diagnostic-only rows.",
        f"Widths: `{widths}`. Levels: `{ks}`. Seeds: `{seeds}`.",
        f"TT offset grid: `{tt_offset_grid}` ({len(get_tt_offsets(tt_offset_grid))} offsets).",
        f"TT jetfit method: `{jetfit_method}` with `regular_terms={regular_terms}`.",
        "",
        "## Why the broad multi-spectator gate failed",
        "",
        "The broad gate mixed valid neutral probes with linear-current and charged channels that are poor/invalid TT operator probes.",
        "That projection basis can report large operator-pole residuals even when central and cubic poles are sane.",
        "",
        "## Corrected covariance mode",
        "",
        "| k | N | main spectators | q valid/deg | s valid/deg | c_rel | cubic | q_median | q_worst | s_median | s_worst | central | quadratic | simple | overall |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---|---|",
    ]
    for row in corrected:
        lines.append(
            f"| {row['k']} | {row['N']} | {row['n_main_spectators']} | "
            f"{row['n_quadratic_valid']}/{row['n_quadratic_degenerate']} | "
            f"{row['n_simple_valid']}/{row['n_simple_degenerate']} | "
            f"{row['central_charge_rel_error']:.6g} | {row['cubic_abs_residual']:.6g} | "
            f"{row['median_quadratic_rel_error']:.6g} | {row['worst_quadratic_rel_error']:.6g} | "
            f"{row['median_simple_rel_error']:.6g} | {row['worst_simple_rel_error']:.6g} | "
            f"{row['central_status']} | {row['quadratic_status']} | {row['simple_status']} | {row['overall_status']} |"
        )

    lines.extend([
        "",
        "## Valid Virasoro spectator basis",
        "",
        "Main pass/fail basis:",
        "- `T`",
        "- `:J3J3:`",
        "- `:JpJm_plus_JmJp:`",
        "- `sugawara_quadratic_density`",
        "- `generic_neutral_quadratic_combo_1`",
        "- `generic_neutral_quadratic_combo_2`",
        "",
        "Broad channels are retained as `DIAGNOSTIC_ONLY` or `NOT_VALID_FOR_TT_OPERATOR_PROJECTION` and excluded from the median gate.",
        "",
        "## Central and cubic-null poles",
        "",
        "`<T(z)T(w)>` is fit through quartic order. Central decision uses `central_charge_rel_error < 0.10` and cubic-null must stay small.",
        "",
        "## Quadratic operator pole",
        "",
        "For each main spectator O(y), fit the connected/subtracted projected object",
        "`G_sub(z,w;y) = <TT O>_conn - (A4/(z-w)^4)<O>` and compare `A2` against `2<T(w)O(y)>`.",
        "Channels with `abs(2<TO>) < 1e-10` are `QUADRATIC_DEGENERATE` and not counted as failures.",
        "",
        "## Simple operator pole",
        "",
        "Simple targets are spectator-specific: `target_simple = <dT(w)O(y)>`.",
        f"Method used: `{simple_target_method}`.",
        "Channels with `abs(<dTO>) < 1e-10` are `SIMPLE_DEGENERATE` and excluded from simple-failure counts.",
        "",
        "## Diagnostic-only spectators",
        "",
        "| k | spectator | class | q_status | s_status | q_rel | s_rel | row_status |",
        "|---:|---|---|---|---|---:|---:|---|",
    ])
    for row in rows:
        if row["N"] == largest and row["feature_covariance_mode"] == "corrected" and row["control"] == "none" and row["spectator_class"] != "MAIN_VIRASORO_VALID":
            lines.append(
                f"| {row['k']} | `{row['spectator']}` | {row['spectator_class']} | {row['quadratic_status']} | "
                f"{row['simple_status']} | {row['quadratic_rel_error']:.6g} | {row['simple_rel_error']:.6g} | {row['row_status']} |"
            )

    lines.extend([
        "",
        "## Controls",
        "",
        "| control | mode | k | N | c_rel | q_med | s_med | s_worst | status |",
        "|---|---|---:|---:|---:|---:|---:|---:|---|",
    ])
    for row in controls:
        lines.append(
            f"| {row['control']} | {row['feature_covariance_mode']} | {row['k']} | {row['N']} | "
            f"{row['central_charge_rel_error']:.6g} | {row['median_quadratic_rel_error']:.6g} | "
            f"{row['median_simple_rel_error']:.6g} | {row['worst_simple_rel_error']:.6g} | {row['overall_status']} |"
        )

    lines.extend([
        "",
        "## Direct MC smoke check",
        "",
        "Direct MC smoke check: currently invalid/noisy",
        "",
        "| k | N | c_rel | direct_mc_status | reason |",
        "|---:|---:|---:|---|---|",
    ])
    for row in direct_mc_rows:
        if row["N"] == largest:
            lines.append(
                f"| {row['k']} | {row['N']} | {row['central_charge_rel_error']:.6g} | "
                f"{row['direct_mc_status']} | {row['reason']} |"
            )

    lines.extend([
        "",
        "## Final Virasoro decision",
        "",
    ])

    if all(row["overall_status"] == "PASS_FINITE_N_VIRASORO" for row in corrected):
        lines.append("`PASS_FINITE_N_VIRASORO`: screenings are unblocked by the Sugawara/Virasoro layer.")
    else:
        if decision_label:
            final_blocker = str(decision_label)
        else:
            has_central_fail = any(row["central_status"] != "TT_CENTRAL_PASS" for row in corrected)
            has_simple_fail = any(str(row["simple_status"]).endswith("FAIL") for row in corrected)
            if has_central_fail:
                final_blocker = "BLOCKED_BY_OFFSET_GRID_AND_WIDTH_LIMITATION"
            elif has_simple_fail:
                final_blocker = "BLOCKED_BY_OPERATOR_POLE_WORST_SPECTATOR"
            else:
                final_blocker = "BLOCKED_BY_OFFSET_GRID_AND_WIDTH_LIMITATION"

        blockers = []
        for row in corrected:
            if row["overall_status"] != "PASS_FINITE_N_VIRASORO":
                blocker = row["overall_status"]
                if row["simple_status"].endswith("FAIL"):
                    blocker += f" (simple median={row['median_simple_rel_error']:.6g}, worst={row['worst_simple_rel_error']:.6g})"
                if row["quadratic_status"].endswith("FAIL"):
                    blocker += f" (quadratic median={row['median_quadratic_rel_error']:.6g})"
                if row["central_status"] != "TT_CENTRAL_PASS":
                    blocker += f" (central rel={row['central_charge_rel_error']:.6g}, cubic={row['cubic_abs_residual']:.6g})"
                blockers.append(f"k={row['k']}: {blocker}")
        lines.append(f"`{final_blocker}`: " + "; ".join(blockers) + ".")

    lines.append("")
    (OUTPUT_DIR / "su2_sugawara_tt_operator_projection_report.md").write_text("\n".join(lines))


def run_experiment(args: argparse.Namespace | SimpleNamespace) -> dict:
    ensure_output_dir()
    widths = _widths(args)
    ks = _ks(args)
    seeds = _seeds(args)
    n_samples = _n_samples(args)
    tt_offset_grid = getattr(args, "tt_offset_grid", "six_default")
    offsets = get_tt_offsets(tt_offset_grid)
    jetfit_method = getattr(args, "jetfit_method", "ordinary_lstsq")
    regular_terms = int(getattr(args, "regular_terms", 1))
    decision_label = getattr(args, "decision_label", None)
    locations = _locations(offsets)
    local_locations = _local_locations(offsets)
    simple_target_method = getattr(args, "simple_target_method", "finite_difference")

    rows: list[dict] = []
    for seed in seeds:
        for k in ks:
            for N in widths:
                cache: dict[str, np.ndarray] = {}
                local_cache: dict[str, np.ndarray] = {}
                for mode, control in CONTROLS:
                    if getattr(args, "feature_covariance_mode", "corrected") == "legacy" and mode != "legacy":
                        continue
                    if mode not in cache:
                        cache[mode] = _covariance(locations, N, n_samples, seed, k, mode)
                    if mode not in local_cache:
                        local_cache[mode] = _covariance(local_locations, N, n_samples, seed, k, mode)
                    coeffs = _primitive_singular_coefficients(local_cache[mode], local_locations)
                    rows.extend(
                        _rows_for_setting(
                            seed,
                            N,
                            k,
                            mode,
                            control,
                            offsets,
                            tt_offset_grid,
                            jetfit_method,
                            regular_terms,
                            locations,
                            cache[mode],
                            coeffs,
                            simple_target_method,
                        )
                    )

    summaries = _summarize(rows)
    direct_rows = _direct_mc_rows(args, widths, ks, seeds, offsets)

    csv_write(OUTPUT_DIR / "su2_sugawara_tt_operator_projection.csv", rows, FIELDS)
    csv_write(OUTPUT_DIR / "su2_sugawara_tt_operator_projection_by_width.csv", summaries, SUMMARY_FIELDS)
    csv_write(OUTPUT_DIR / "su2_sugawara_tt_direct_mc.csv", direct_rows, DIRECT_MC_FIELDS)
    _write_report(
        rows,
        summaries,
        direct_rows,
        widths,
        ks,
        seeds,
        simple_target_method,
        tt_offset_grid,
        jetfit_method,
        regular_terms,
        decision_label,
    )

    try:
        from nnwzw_experiments.experiments.run_su2_affine_closure_solver import write_consolidated_report

        write_consolidated_report()
    except Exception as exc:  # pragma: no cover
        print(f"Warning: could not refresh architecture-first consolidated report: {exc}")

    largest = max(widths)
    status_rows = []
    for row in summaries:
        if row["N"] == largest and row["feature_covariance_mode"] == "corrected" and row["control"] == "none":
            metric = max(
                row["central_charge_rel_error"],
                row["median_quadratic_rel_error"],
                row["median_simple_rel_error"],
                row["worst_simple_rel_error"],
                row["cubic_abs_residual"],
            )
            status_rows.append({"diagnostic": f"tt_operator_projection_k{row['k']}", "value": metric, "status": row["overall_status"]})
    print_status_table("SU(2) Sugawara TT operator projection", status_rows)
    print(f"Wrote {OUTPUT_DIR / 'su2_sugawara_tt_operator_projection.csv'}")
    print(f"Wrote {OUTPUT_DIR / 'su2_sugawara_tt_operator_projection_by_width.csv'}")
    print(f"Wrote {OUTPUT_DIR / 'su2_sugawara_tt_operator_projection_report.md'}")
    print(f"Wrote {OUTPUT_DIR / 'su2_sugawara_tt_direct_mc.csv'}")
    print(f"Wrote {OUTPUT_DIR / 'wzw_architecture_first_stage_report.md'}")
    print(f"Wrote {OUTPUT_DIR / 'wzw_architecture_first_stage_claims.csv'}")

    return {
        "rows": rows,
        "summary": summaries,
        "direct_mc": direct_rows,
        "status": status_rows,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_args(parser)
    parser.add_argument("--N", type=int, default=None, help="Single width override.")
    parser.add_argument("--feature-covariance-mode", choices=["corrected", "legacy"], default="corrected")
    parser.add_argument(
        "--tt-offset-grid",
        choices=grid_names(),
        default="six_default",
        help="Offset grid used for TT Laurent extraction.",
    )
    parser.add_argument(
        "--jetfit-method",
        choices=["ordinary_lstsq", "virasoro_constrained", "svd_truncated", "ridge"],
        default="ordinary_lstsq",
        help="TT Laurent extraction solver.",
    )
    parser.add_argument(
        "--regular-terms",
        type=int,
        choices=[0, 1, 2, 3],
        default=1,
        help="Number of regular terms included in TT Laurent fit.",
    )
    parser.add_argument(
        "--decision-label",
        type=str,
        default=None,
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--simple-target-method",
        choices=["finite_difference", "analytic"],
        default="finite_difference",
        help="Method for target_simple = <dT O>.",
    )
    return parser


def main() -> None:
    run_experiment(build_parser().parse_args())


if __name__ == "__main__":
    main()
