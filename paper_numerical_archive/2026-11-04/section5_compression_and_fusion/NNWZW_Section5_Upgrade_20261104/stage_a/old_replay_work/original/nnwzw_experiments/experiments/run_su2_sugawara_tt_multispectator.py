"""Multi-spectator empirical TT Virasoro diagnostic for SU(2) Sugawara."""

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
    OFFSETS,
    _corrected_covariance,
    _legacy_covariance,
    _primitive_singular_coefficients,
)
from nnwzw_experiments.gaussian_reference import sample_finite_feature_free_fields
from nnwzw_experiments.jetfit import fit_laurent_coefficients
from nnwzw_experiments.readouts_su2 import su2_currents_from_fields
from nnwzw_experiments.sugawara import (
    su2_current_monomial_terms,
    su2_sugawara_central_charge,
    su2_sugawara_monomial_terms,
    wick_operator_correlator,
)


FIELDS = [
    "seed",
    "N",
    "k",
    "feature_covariance_mode",
    "control",
    "spectator",
    "spectator_status",
    "denominator_abs",
    "central_charge_measured",
    "central_charge_target",
    "central_charge_rel_error",
    "quartic_rel_error",
    "cubic_abs_residual",
    "quadratic_measured",
    "quadratic_target",
    "quadratic_rel_error",
    "simple_measured",
    "simple_target",
    "simple_rel_error",
    "regular_residual",
    "status",
    "evidence_type",
]

SUMMARY_FIELDS = [
    "k",
    "N",
    "feature_covariance_mode",
    "control",
    "n_spectators",
    "n_valid_spectators",
    "n_degenerate_spectators",
    "median_central_charge_rel_error",
    "median_cubic_abs_residual",
    "median_quadratic_rel_error",
    "median_simple_rel_error",
    "worst_quadratic_rel_error",
    "worst_simple_rel_error",
    "median_regular_residual",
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
    "status",
    "evidence_type",
]

DEGENERATE_THRESHOLD = 1.0e-10
SPECTATOR_DERIVATIVE_STEP = 1.0e-5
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
], dtype=complex)


@dataclass(frozen=True)
class SpectatorSpec:
    name: str
    kind: str
    terms: list[tuple[complex, tuple[str, ...]]]


CONTROLS = [
    ("corrected", "none"),
    ("legacy", "legacy_covariance"),
    ("corrected", "no_normal_ordering"),
    ("corrected", "wrong_sugawara_denominator"),
    ("corrected", "omit_ladder_symmetrization"),
    ("corrected", "wrong_current_coefficients"),
]


def _widths(args: argparse.Namespace | SimpleNamespace) -> list[int]:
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


def _locations() -> np.ndarray:
    return np.concatenate(([BASE_POINT], BASE_POINT + OFFSETS, SPECTATOR_POINTS)).astype(complex)


def _local_locations() -> np.ndarray:
    return np.concatenate(([BASE_POINT], BASE_POINT + OFFSETS)).astype(complex)


def _spectator_index(spectator_number: int) -> int:
    return 1 + len(OFFSETS) + spectator_number


def _covariance(locations: np.ndarray, N: int, n_samples: int, seed: int, k: int, mode: str) -> np.ndarray:
    if mode == "corrected":
        return _corrected_covariance(locations, N, seed, k)
    if mode == "legacy":
        return _legacy_covariance(locations, N, n_samples, seed, k)
    raise ValueError(f"unknown feature covariance mode: {mode}")


def _current_terms(k: int, control: str) -> dict[str, list[tuple[complex, tuple[str, ...]]]]:
    return su2_current_monomial_terms(k, control=control)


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
    currents = _current_terms(k, control)
    return [
        SpectatorSpec("T", "ordinary", su2_sugawara_monomial_terms(k, control=control)),
        SpectatorSpec("J3", "ordinary", currents["3"]),
        SpectatorSpec("Jp", "ordinary", currents["+"]),
        SpectatorSpec("Jm", "ordinary", currents["-"]),
        SpectatorSpec(":J3J3:", "ordinary", _product_terms(currents["3"], currents["3"])),
        SpectatorSpec(":JpJm:", "ordinary", _product_terms(currents["+"], currents["-"])),
        SpectatorSpec(":JmJp:", "ordinary", _product_terms(currents["-"], currents["+"])),
        SpectatorSpec("dJ3", "derivative_y", currents["3"]),
        SpectatorSpec("dJp", "derivative_y", currents["+"]),
        SpectatorSpec("dJm", "derivative_y", currents["-"]),
        SpectatorSpec("generic_linear_current_combo_1", "ordinary", _linear_combo([
            (1.0 + 0.0j, currents["3"]),
            (0.37 - 0.11j, currents["+"]),
            (-0.29 + 0.17j, currents["-"]),
        ])),
        SpectatorSpec("generic_linear_current_combo_2", "ordinary", _linear_combo([
            (-0.23 + 0.31j, currents["3"]),
            (0.61 + 0.0j, currents["+"]),
            (0.19 - 0.43j, currents["-"]),
        ])),
        SpectatorSpec("generic_quadratic_combo_1", "ordinary", _linear_combo([
            (0.41 + 0.0j, _product_terms(currents["3"], currents["3"])),
            (0.27 - 0.08j, _product_terms(currents["+"], currents["-"])),
            (-0.19 + 0.13j, _product_terms(currents["-"], currents["+"])),
        ])),
    ]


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
            _with_shifted_location(locations, spectator_index, SPECTATOR_DERIVATIVE_STEP),
            primitive_coeffs,
            raw_covariance,
            allow_same_point,
        )
        minus = _operator_correlator(
            prefix_terms + [spectator.terms],
            prefix_indices + (spectator_index,),
            _with_shifted_location(locations, spectator_index, -SPECTATOR_DERIVATIVE_STEP),
            primitive_coeffs,
            raw_covariance,
            allow_same_point,
        )
        return (plus - minus) / (2.0 * SPECTATOR_DERIVATIVE_STEP)
    raise ValueError(f"unknown spectator kind: {spectator.kind}")


def _dT_denominator(
    t_terms: list[tuple[complex, tuple[str, ...]]],
    spectator: SpectatorSpec,
    spectator_index: int,
    locations: np.ndarray,
    primitive_coeffs: dict[str, complex],
    raw_covariance: np.ndarray,
    allow_same_point: bool,
) -> complex:
    plus = _with_spectator(
        [t_terms],
        (0,),
        spectator,
        spectator_index,
        _with_shifted_location(locations, 0, SPECTATOR_DERIVATIVE_STEP),
        primitive_coeffs,
        raw_covariance,
        allow_same_point,
    )
    minus = _with_spectator(
        [t_terms],
        (0,),
        spectator,
        spectator_index,
        _with_shifted_location(locations, 0, -SPECTATOR_DERIVATIVE_STEP),
        primitive_coeffs,
        raw_covariance,
        allow_same_point,
    )
    return (plus - minus) / (2.0 * SPECTATOR_DERIVATIVE_STEP)


def _coefficient(fit: dict, power: int) -> complex:
    powers = list(fit["powers"])
    if power not in powers:
        return 0.0 + 0.0j
    return complex(np.asarray(fit["coefficients"])[powers.index(power)])


def _rel_error(measured: complex, target: complex) -> float:
    diff = abs(measured - target)
    denom = abs(target)
    if denom < 1.0e-14:
        return float(diff)
    return float(diff / denom)


def _fit_tt_poles(
    t_terms: list[tuple[complex, tuple[str, ...]]],
    k: int,
    control: str,
    locations: np.ndarray,
    primitive_coeffs: dict[str, complex],
    raw_covariance: np.ndarray,
    allow_same_point: bool,
) -> tuple[complex, complex, float]:
    values = np.array([
        _operator_correlator(
            [t_terms, t_terms],
            (z_idx, 0),
            locations,
            primitive_coeffs,
            raw_covariance,
            allow_same_point,
        )
        for z_idx in range(1, 1 + len(OFFSETS))
    ])
    fit = fit_laurent_coefficients(OFFSETS, values, max_pole=4, include_regular=1)
    return _coefficient(fit, -4), _coefficient(fit, -3), float(fit["residual_norm"])


def _evidence_type(control: str) -> str:
    if control in {"legacy_covariance", "no_normal_ordering"}:
        return "negative_control"
    if control in {"wrong_sugawara_denominator", "omit_ladder_symmetrization", "wrong_current_coefficients"}:
        return "sensitivity_control"
    return "finite_N"


def _row_status(control: str, spectator_status: str, central: float, cubic: float, quadratic: float, simple: float, regular: float) -> str:
    if spectator_status == "DEGENERATE":
        return "DEGENERATE"
    metric = max(central, cubic, quadratic, simple, regular)
    if control in {"legacy_covariance", "no_normal_ordering"}:
        return "PASS_NEGATIVE_CONTROL" if metric > 0.30 else "FAIL_CONTROL"
    if control == "omit_ladder_symmetrization":
        return "WARN_SENSITIVITY_CONTROL" if metric > 0.05 else "INSENSITIVE_CONTROL_NEEDS_ANALYSIS"
    if control in {"wrong_sugawara_denominator", "wrong_current_coefficients"}:
        return "WARN_SENSITIVITY_CONTROL" if metric > 0.05 else "SENSITIVITY_WEAK"
    if central < 0.10 and cubic < 0.10 and quadratic < 0.20 and simple < 0.20 and regular < 0.20:
        return "PASS"
    if central < 0.30 and cubic < 0.25 and quadratic < 0.35 and simple < 0.35:
        return "WARN"
    if central < 0.10:
        return "BLOCKED_OPERATOR_POLE_PROJECTION"
    return "FAIL"


def _rows_for_setting(
    seed: int,
    N: int,
    k: int,
    mode: str,
    control: str,
    locations: np.ndarray,
    raw_covariance: np.ndarray,
    primitive_coeffs: dict[str, complex],
) -> list[dict]:
    allow_same_point = control == "no_normal_ordering"
    t_terms = su2_sugawara_monomial_terms(k, control=control)
    quartic, cubic, tt_regular = _fit_tt_poles(t_terms, k, control, locations, primitive_coeffs, raw_covariance, allow_same_point)
    c_target = su2_sugawara_central_charge(k)
    c_measured = 2.0 * quartic
    central_rel = _rel_error(c_measured, c_target)
    quartic_rel = _rel_error(quartic, 0.5 * c_target)
    cubic_abs = abs(cubic) / (abs(quartic) + 1.0e-15)

    rows: list[dict] = []
    for spectator_number, spectator in enumerate(_spectator_basis(k, control)):
        spectator_idx = _spectator_index(spectator_number)
        denom_t = _with_spectator(
            [t_terms],
            (0,),
            spectator,
            spectator_idx,
            locations,
            primitive_coeffs,
            raw_covariance,
            allow_same_point,
        )
        denom_dt = _dT_denominator(
            t_terms,
            spectator,
            spectator_idx,
            locations,
            primitive_coeffs,
            raw_covariance,
            allow_same_point,
        )
        denominator_abs = min(abs(denom_t), abs(denom_dt))
        if denominator_abs < DEGENERATE_THRESHOLD:
            spectator_status = "DEGENERATE"
            quadratic = np.nan + 1j * np.nan
            simple = np.nan + 1j * np.nan
            quadratic_rel = np.nan
            simple_rel = np.nan
            regular = tt_regular
        else:
            triple_values = np.array([
                _with_spectator(
                    [t_terms, t_terms],
                    (z_idx, 0),
                    spectator,
                    spectator_idx,
                    locations,
                    primitive_coeffs,
                    raw_covariance,
                    allow_same_point,
                )
                for z_idx in range(1, 1 + len(OFFSETS))
            ])
            quad_fit = fit_laurent_coefficients(OFFSETS, triple_values / denom_t, max_pole=4, include_regular=1)
            simple_fit = fit_laurent_coefficients(OFFSETS, triple_values / denom_dt, max_pole=4, include_regular=1)
            quadratic = _coefficient(quad_fit, -2)
            simple = _coefficient(simple_fit, -1)
            quadratic_rel = _rel_error(quadratic, 2.0 + 0.0j)
            simple_rel = _rel_error(simple, 1.0 + 0.0j)
            regular = max(tt_regular, float(quad_fit["residual_norm"]), float(simple_fit["residual_norm"]))
            spectator_status = "VALID"
        status = _row_status(control, spectator_status, central_rel, cubic_abs, quadratic_rel, simple_rel, regular)
        rows.append({
            "seed": seed,
            "N": N,
            "k": k,
            "feature_covariance_mode": mode,
            "control": control,
            "spectator": spectator.name,
            "spectator_status": spectator_status,
            "denominator_abs": denominator_abs,
            "central_charge_measured": c_measured,
            "central_charge_target": c_target,
            "central_charge_rel_error": central_rel,
            "quartic_rel_error": quartic_rel,
            "cubic_abs_residual": cubic_abs,
            "quadratic_measured": quadratic,
            "quadratic_target": 2.0 + 0.0j,
            "quadratic_rel_error": quadratic_rel,
            "simple_measured": simple,
            "simple_target": 1.0 + 0.0j,
            "simple_rel_error": simple_rel,
            "regular_residual": regular,
            "status": status,
            "evidence_type": _evidence_type(control),
        })
    return rows


def _summary_status(control: str, central: float, cubic: float, q_med: float, s_med: float, q_worst: float, s_worst: float, regular: float, no_growth: bool) -> str:
    if control in {"legacy_covariance", "no_normal_ordering"}:
        return "PASS_NEGATIVE_CONTROL" if max(central, cubic, q_med, s_med, q_worst, s_worst, regular) > 0.30 else "FAIL_CONTROL"
    if control == "omit_ladder_symmetrization":
        return "WARN_SENSITIVITY_CONTROL" if max(central, cubic, q_med, s_med, q_worst, s_worst) > 0.05 else "INSENSITIVE_CONTROL_NEEDS_ANALYSIS"
    if control in {"wrong_sugawara_denominator", "wrong_current_coefficients"}:
        return "WARN_SENSITIVITY_CONTROL" if max(central, cubic, q_med, s_med, q_worst, s_worst) > 0.05 else "SENSITIVITY_WEAK"
    if central < 0.10 and q_med < 0.20 and s_med < 0.20 and cubic < 0.10 and s_worst < 0.50 and no_growth:
        return "PASS_FINITE_N_VIRASORO"
    if central < 0.10 and (q_med >= 0.20 or s_med >= 0.20 or s_worst >= 0.50):
        return "BLOCKED_OPERATOR_POLE_PROJECTION"
    if central < 0.10:
        return "PASS_CENTRAL_ONLY"
    return "FAIL"


def _summarize(rows: list[dict]) -> list[dict]:
    summaries = []
    keys = sorted({(row["k"], row["N"], row["feature_covariance_mode"], row["control"]) for row in rows})
    raw_summaries = []
    for k, N, mode, control in keys:
        selected = [row for row in rows if (row["k"], row["N"], row["feature_covariance_mode"], row["control"]) == (k, N, mode, control)]
        valid = [row for row in selected if row["spectator_status"] == "VALID"]
        degenerate = [row for row in selected if row["spectator_status"] == "DEGENERATE"]

        def vals(column: str) -> list[float]:
            out = []
            for row in valid:
                try:
                    value = float(row[column])
                    if np.isfinite(value):
                        out.append(value)
                except (TypeError, ValueError):
                    pass
            return out

        central_vals = vals("central_charge_rel_error")
        cubic_vals = vals("cubic_abs_residual")
        q_vals = vals("quadratic_rel_error")
        s_vals = vals("simple_rel_error")
        reg_vals = vals("regular_residual")
        central = float(np.median(central_vals)) if central_vals else np.nan
        cubic = float(np.median(cubic_vals)) if cubic_vals else np.nan
        q_med = float(np.median(q_vals)) if q_vals else np.nan
        s_med = float(np.median(s_vals)) if s_vals else np.nan
        q_worst = float(np.max(q_vals)) if q_vals else np.nan
        s_worst = float(np.max(s_vals)) if s_vals else np.nan
        reg = float(np.median(reg_vals)) if reg_vals else np.nan
        raw_summaries.append({
            "k": k,
            "N": N,
            "feature_covariance_mode": mode,
            "control": control,
            "n_spectators": len(selected),
            "n_valid_spectators": len(valid),
            "n_degenerate_spectators": len(degenerate),
            "median_central_charge_rel_error": central,
            "median_cubic_abs_residual": cubic,
            "median_quadratic_rel_error": q_med,
            "median_simple_rel_error": s_med,
            "worst_quadratic_rel_error": q_worst,
            "worst_simple_rel_error": s_worst,
            "median_regular_residual": reg,
            "evidence_type": _evidence_type(control),
        })

    for row in raw_summaries:
        same = [
            item for item in raw_summaries
            if item["k"] == row["k"]
            and item["feature_covariance_mode"] == row["feature_covariance_mode"]
            and item["control"] == row["control"]
        ]
        same = sorted(same, key=lambda item: item["N"])
        no_growth = True
        if row["control"] == "none" and row["feature_covariance_mode"] == "corrected" and len(same) >= 2:
            first = max(same[0]["median_quadratic_rel_error"], same[0]["median_simple_rel_error"])
            last = max(same[-1]["median_quadratic_rel_error"], same[-1]["median_simple_rel_error"])
            no_growth = bool(np.isfinite(first) and np.isfinite(last) and last <= 1.25 * max(first, 1.0e-14))
        row["overall_status"] = _summary_status(
            row["control"],
            row["median_central_charge_rel_error"],
            row["median_cubic_abs_residual"],
            row["median_quadratic_rel_error"],
            row["median_simple_rel_error"],
            row["worst_quadratic_rel_error"],
            row["worst_simple_rel_error"],
            row["median_regular_residual"],
            no_growth,
        )
        summaries.append(row)
    return summaries


def _direct_mc_status(rel_error: float) -> str:
    if rel_error < 0.30:
        return "PASS_DIRECT_MC_SMOKE"
    if rel_error < 0.75:
        return "WARN_DIRECT_MC_SMOKE"
    return "FAIL_DIRECT_MC_SMOKE"


def _direct_mc_rows(args: argparse.Namespace | SimpleNamespace, widths: list[int], ks: list[int], seeds: list[int]) -> list[dict]:
    locations = np.concatenate(([BASE_POINT], BASE_POINT + OFFSETS)).astype(complex)
    n_samples = _n_samples(args)
    rows = []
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
                values = np.array([np.mean(T[:, idx] * T[:, 0]) for idx in range(1, 1 + len(OFFSETS))])
                fit = fit_laurent_coefficients(OFFSETS, values, max_pole=4, include_regular=1)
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
                    "status": _direct_mc_status(rel),
                    "evidence_type": "direct_mc_smoke",
                })
    return rows


def _write_direct_mc_report(rows: list[dict], widths: list[int]) -> None:
    largest = max(widths)
    selected = [row for row in rows if row["N"] == largest]
    lines = [
        "# SU(2) Sugawara TT direct MC smoke check",
        "",
        "This is a secondary direct composite-readout Monte Carlo check of the quartic TT pole.",
        "",
        "| k | N | c_measured | c_target | rel_error | status |",
        "|---:|---:|---:|---:|---:|---|",
    ]
    for row in selected:
        lines.append(
            f"| {row['k']} | {row['N']} | `{row['central_charge_measured']}` | "
            f"{row['central_charge_target']:.6g} | {row['central_charge_rel_error']:.6g} | {row['status']} |"
        )
    lines.extend([
        "",
        "The direct MC estimator is noisier than the Wick singular-jet diagnostic and is reported as a smoke cross-check, not the primary Virasoro evidence.",
        "",
    ])
    (OUTPUT_DIR / "su2_sugawara_tt_direct_mc_report.md").write_text("\n".join(lines))


def _write_report(rows: list[dict], summaries: list[dict], direct_mc_rows: list[dict] | None, widths: list[int], ks: list[int], seeds: list[int]) -> None:
    largest = max(widths)
    corrected = [
        row for row in summaries
        if row["N"] == largest and row["feature_covariance_mode"] == "corrected" and row["control"] == "none"
    ]
    controls = [row for row in summaries if row["N"] == largest and row["control"] != "none"]
    lines = [
        "# SU(2) Sugawara TT multi-spectator diagnostic",
        "",
        "## Summary",
        "",
        "This broad gate is a diagnostic projection stress test and is not the decisive Sugawara/Virasoro pass-fail layer.",
        "It intentionally includes spectator channels that can be invalid or unstable for operator-pole extraction.",
        f"Widths: `{widths}`. Levels: `{ks}`. Seeds: `{seeds}`.",
        "",
        "## Corrected covariance mode",
        "",
        "| k | N | valid/total | degenerate | c_rel | cubic | q_median | s_median | q_worst | s_worst | status |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for row in corrected:
        lines.append(
            f"| {row['k']} | {row['N']} | {row['n_valid_spectators']}/{row['n_spectators']} | "
            f"{row['n_degenerate_spectators']} | {row['median_central_charge_rel_error']:.6g} | "
            f"{row['median_cubic_abs_residual']:.6g} | {row['median_quadratic_rel_error']:.6g} | "
            f"{row['median_simple_rel_error']:.6g} | {row['worst_quadratic_rel_error']:.6g} | "
            f"{row['worst_simple_rel_error']:.6g} | {row['overall_status']} |"
        )
    lines.extend([
        "",
        "## Spectator basis",
        "",
        "Basis: `T`, `J3`, `Jp`, `Jm`, `:J3J3:`, `:JpJm:`, `:JmJp:`, `dJ3`, `dJp`, `dJm`, `generic_linear_current_combo_1`, `generic_linear_current_combo_2`, and `generic_quadratic_combo_1`.",
        f"Channels with `abs(<T O>)` or `abs(<dT O>)` below `{DEGENERATE_THRESHOLD:g}` are labeled `DEGENERATE` and retained in the CSV.",
        "",
        "## Central charge and cubic-null poles",
        "",
        "The quartic and cubic coefficients are fit from `<T(z)T(w)>`; the central charge estimate is `2*A4`, and the cubic pole is normalized by the quartic scale.",
        "",
        "## Quadratic and simple operator poles",
        "",
        "For each valid spectator `O_i`, quadratic and simple coefficients are fit from `<T(z)T(w)O_i>/<T(w)O_i>` and `<T(z)T(w)O_i>/<dT(w)O_i>` respectively.",
        "",
        "## Per-spectator residuals",
        "",
        "| k | control | spectator | status | denominator_abs | q_rel | s_rel | row_status |",
        "|---:|---|---|---|---:|---:|---:|---|",
    ])
    for row in rows:
        if row["N"] == largest and row["feature_covariance_mode"] == "corrected" and row["control"] == "none":
            lines.append(
                f"| {row['k']} | {row['control']} | `{row['spectator']}` | {row['spectator_status']} | "
                f"{row['denominator_abs']:.6g} | {row['quadratic_rel_error']:.6g} | "
                f"{row['simple_rel_error']:.6g} | {row['status']} |"
            )
    lines.extend([
        "",
        "## Direct Monte Carlo cross-check",
        "",
    ])
    if direct_mc_rows:
        selected_mc = [row for row in direct_mc_rows if row["N"] == largest]
        lines.extend([
            "| k | N | c_rel | status |",
            "|---:|---:|---:|---|",
        ])
        for row in selected_mc:
            lines.append(f"| {row['k']} | {row['N']} | {row['central_charge_rel_error']:.6g} | {row['status']} |")
    else:
        lines.append("Direct MC was not requested. Run with `--include-direct-mc` to write the smoke cross-check.")
    lines.extend([
        "",
        "## Negative and sensitivity controls",
        "",
        "| control | mode | k | N | c_rel | q_med | s_med | q_worst | s_worst | status |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ])
    for row in controls:
        lines.append(
            f"| {row['control']} | {row['feature_covariance_mode']} | {row['k']} | {row['N']} | "
            f"{row['median_central_charge_rel_error']:.6g} | {row['median_quadratic_rel_error']:.6g} | "
            f"{row['median_simple_rel_error']:.6g} | {row['worst_quadratic_rel_error']:.6g} | "
            f"{row['worst_simple_rel_error']:.6g} | {row['overall_status']} |"
        )
    lines.extend([
        "",
        "## Evidence type and limitations",
        "",
        "Corrected rows are `finite_N` evidence because all pole fits use empirical finite-feature primitive singular coefficients. Operator poles are tested through a spectator basis; degenerate channels are explicitly listed rather than dropped silently.",
        "",
        "## Final Virasoro status",
        "",
    ])
    if all(row["overall_status"] == "PASS_FINITE_N_VIRASORO" for row in corrected):
        lines.append("The broad multi-spectator gate is currently non-blocking diagnostic evidence. Screening readiness is decided by `run_su2_sugawara_tt_operator_projection`.")
    else:
        blockers = [
            f"k={row['k']}: {row['overall_status']} (median simple={row['median_simple_rel_error']:.6g}, worst simple={row['worst_simple_rel_error']:.6g})"
            for row in corrected
            if row["overall_status"] != "PASS_FINITE_N_VIRASORO"
        ]
        lines.append("The broad multi-spectator gate identified a projection failure: " + "; ".join(blockers) + ".")
        lines.append("This result is treated as diagnostic. The operator-projection runner refines pass/fail to Virasoro-valid neutral spectators and term-specific denominators.")
    lines.append("")
    (OUTPUT_DIR / "su2_sugawara_tt_multispectator_report.md").write_text("\n".join(lines))


def run_experiment(args: argparse.Namespace | SimpleNamespace) -> dict:
    ensure_output_dir()
    widths = _widths(args)
    ks = _ks(args)
    seeds = _seeds(args)
    n_samples = _n_samples(args)
    locations = _locations()
    local_locations = _local_locations()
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
                    rows.extend(_rows_for_setting(seed, N, k, mode, control, locations, cache[mode], coeffs))
    summaries = _summarize(rows)
    direct_rows = _direct_mc_rows(args, widths, ks, seeds) if getattr(args, "include_direct_mc", False) else None
    csv_write(OUTPUT_DIR / "su2_sugawara_tt_multispectator.csv", rows, FIELDS)
    csv_write(OUTPUT_DIR / "su2_sugawara_tt_multispectator_by_width.csv", summaries, SUMMARY_FIELDS)
    if direct_rows is not None:
        csv_write(OUTPUT_DIR / "su2_sugawara_tt_direct_mc.csv", direct_rows, DIRECT_MC_FIELDS)
        _write_direct_mc_report(direct_rows, widths)
    _write_report(rows, summaries, direct_rows, widths, ks, seeds)
    try:
        from nnwzw_experiments.experiments.run_su2_affine_closure_solver import write_consolidated_report

        write_consolidated_report()
    except Exception as exc:  # pragma: no cover
        print(f"Warning: could not refresh architecture-first consolidated report: {exc}")
    largest = max(widths)
    status_rows = []
    for row in summaries:
        if row["N"] == largest and row["feature_covariance_mode"] == "corrected" and row["control"] == "none":
            metric = max(row["median_central_charge_rel_error"], row["median_quadratic_rel_error"], row["median_simple_rel_error"], row["worst_simple_rel_error"])
            status_rows.append({"diagnostic": f"tt_multispectator_k{row['k']}", "value": metric, "status": row["overall_status"]})
    print_status_table("SU(2) Sugawara TT multi-spectator", status_rows)
    print(f"Wrote {OUTPUT_DIR / 'su2_sugawara_tt_multispectator.csv'}")
    print(f"Wrote {OUTPUT_DIR / 'su2_sugawara_tt_multispectator_by_width.csv'}")
    print(f"Wrote {OUTPUT_DIR / 'su2_sugawara_tt_multispectator_report.md'}")
    if direct_rows is not None:
        print(f"Wrote {OUTPUT_DIR / 'su2_sugawara_tt_direct_mc.csv'}")
        print(f"Wrote {OUTPUT_DIR / 'su2_sugawara_tt_direct_mc_report.md'}")
    print(f"Wrote {OUTPUT_DIR / 'wzw_architecture_first_stage_report.md'}")
    print(f"Wrote {OUTPUT_DIR / 'wzw_architecture_first_stage_claims.csv'}")
    return {"rows": rows, "summary": summaries, "direct_mc": direct_rows, "status": status_rows}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_args(parser)
    parser.add_argument("--feature-covariance-mode", choices=["corrected", "legacy"], default="corrected")
    parser.add_argument("--include-direct-mc", action="store_true", help="Run direct composite-readout MC central-charge smoke check.")
    return parser


def main() -> None:
    run_experiment(build_parser().parse_args())


if __name__ == "__main__":
    main()
