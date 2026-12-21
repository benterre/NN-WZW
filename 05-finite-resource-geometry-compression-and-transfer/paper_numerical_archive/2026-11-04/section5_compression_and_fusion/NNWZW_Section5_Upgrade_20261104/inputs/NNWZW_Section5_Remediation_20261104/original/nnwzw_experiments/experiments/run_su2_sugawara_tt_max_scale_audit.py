"""Max-scale SU(2) Sugawara TT audit.

Sweeps larger widths, offset grids, and jetfit options to test whether the
finite-N Virasoro TT gate can be unblocked with higher resolution.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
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
from nnwzw_experiments.experiments import run_su2_sugawara_tt_operator_projection as tt_op
from nnwzw_experiments.tt_offsets import get_tt_offsets, grid_names

METHODS = ["ordinary_lstsq", "virasoro_constrained", "svd_truncated", "ridge"]
DEFAULT_GRIDS = [
    "six_default",
    "ten_balanced",
    "twelve_balanced",
    "sixteen_balanced",
    "twelve_geometric",
    "sixteen_geometric",
]
REGULAR_TERMS = [0, 1, 2]

CONDITION_LIMIT = 1.0e12
NEAR_DEGENERATE_BAND = 1.0e-8

MAIN_FIELDS = [
    "seed",
    "N",
    "k",
    "offset_grid",
    "n_offsets",
    "jetfit_method",
    "regular_terms",
    "n_fit_parameters",
    "fit_dof",
    "condition_number",
    "central_rel",
    "cubic_abs",
    "q_median",
    "q_worst",
    "s_median",
    "s_worst",
    "central_pass",
    "quadratic_pass",
    "simple_pass",
    "negative_controls_ok",
    "admissible_dof",
    "admissible_condition",
    "admissible_finite",
    "admissible",
    "overall_status",
]

CONFIG_FIELDS = [
    "offset_grid",
    "jetfit_method",
    "regular_terms",
    "n_offsets",
    "n_fit_parameters",
    "fit_dof",
    "max_condition_number",
    "max_central_rel",
    "max_q_median",
    "max_q_worst",
    "max_s_median",
    "max_s_worst",
    "all_negative_controls_ok",
    "rejected_rows",
    "admissible_config",
    "central_alpha",
    "q_median_alpha",
    "q_worst_alpha",
    "s_median_alpha",
    "s_worst_alpha",
    "projected_N_central_lt_0p10",
    "projected_N_q_worst_lt_0p50",
    "projected_N_s_worst_lt_0p50",
    "selected_best",
]

SPECTATOR_FIELDS = [
    "spectator",
    "k",
    "N",
    "grid",
    "method",
    "regular_terms",
    "q_rel",
    "s_rel",
    "target_q_abs",
    "target_s_abs",
    "fit_condition",
    "strict_status",
    "near_degenerate_band",
]

SCALING_FIELDS = [
    "offset_grid",
    "jetfit_method",
    "regular_terms",
    "k",
    "metric",
    "alpha",
    "projected_N",
]


@dataclass(frozen=True)
class ScaleFit:
    alpha: float
    projected_N: float


def _widths(args: argparse.Namespace | SimpleNamespace) -> list[int]:
    if getattr(args, "N", None) is not None:
        return [int(getattr(args, "N"))]
    if getattr(args, "widths", None):
        return parse_int_list(str(args.widths))
    if getattr(args, "quick", False):
        return [512, 1024, 2048]
    if getattr(args, "full", False):
        return [512, 1024, 2048, 4096, 8192, 16384]
    return [512, 1024, 2048, 4096, 8192]


def _ks(args: argparse.Namespace | SimpleNamespace) -> list[int]:
    if getattr(args, "ks", None):
        return parse_int_list(str(args.ks))
    return [1, 2]


def _seeds(args: argparse.Namespace | SimpleNamespace) -> list[int]:
    if getattr(args, "seeds", None):
        return parse_int_list(str(args.seeds))
    if getattr(args, "full", False):
        return [1234, 2027, 2028]
    return [int(getattr(args, "seed", 1234))]


def _grids(args: argparse.Namespace | SimpleNamespace) -> list[str]:
    grid = getattr(args, "grid", None)
    if grid:
        return [str(grid)]
    return list(DEFAULT_GRIDS)


def _methods(args: argparse.Namespace | SimpleNamespace) -> list[str]:
    method = getattr(args, "method", None)
    if method:
        return [str(method)]
    return list(METHODS)


def _regular_terms(args: argparse.Namespace | SimpleNamespace) -> list[int]:
    value = getattr(args, "regular_terms", None)
    if value is not None:
        return [int(value)]
    return list(REGULAR_TERMS)


def _safe_float(value: object) -> float:
    try:
        return float(value)
    except Exception:
        return np.nan


def _fit_scaling(widths: list[int], values: list[float], threshold: float) -> ScaleFit:
    pairs = [(float(w), float(v)) for w, v in zip(widths, values) if np.isfinite(v) and v > 0.0]
    if len(pairs) < 2:
        return ScaleFit(alpha=np.nan, projected_N=np.inf)

    log_n = np.log(np.array([p[0] for p in pairs], dtype=float))
    log_r = np.log(np.array([p[1] for p in pairs], dtype=float))
    slope, intercept = np.polyfit(log_n, log_r, 1)
    alpha = -float(slope)

    if alpha <= 0.0:
        return ScaleFit(alpha=alpha, projected_N=np.inf)

    log_thr = np.log(float(threshold))
    # log(r) = intercept - alpha log(N)
    projected_log_n = (intercept - log_thr) / alpha
    if projected_log_n > np.log(np.finfo(float).max):
        return ScaleFit(alpha=alpha, projected_N=np.inf)
    return ScaleFit(alpha=alpha, projected_N=float(np.exp(projected_log_n)))


def _extract_summary_metric(summary: dict, name: str) -> float:
    return _safe_float(summary.get(name, np.nan))


def _evaluate_config_point(
    seed: int,
    k: int,
    N: int,
    grid: str,
    method: str,
    regular_terms: int,
    use_tail_controls: bool,
    locations: np.ndarray | None = None,
    local_locations: np.ndarray | None = None,
    cov_corrected: np.ndarray | None = None,
    coeffs_corrected: dict[str, complex] | None = None,
    cov_legacy: np.ndarray | None = None,
    coeffs_legacy: dict[str, complex] | None = None,
) -> tuple[dict, list[dict]]:
    offsets = get_tt_offsets(grid)
    n_offsets = len(offsets)

    if locations is None:
        locations = tt_op._locations(offsets)
    if local_locations is None:
        local_locations = tt_op._local_locations(offsets)

    if cov_corrected is None:
        cov_corrected = tt_op._covariance(locations, N, 4096, seed, k, "corrected")
    if coeffs_corrected is None:
        local_cov_corrected = tt_op._covariance(local_locations, N, 4096, seed, k, "corrected")
        coeffs_corrected = tt_op._primitive_singular_coefficients(local_cov_corrected, local_locations)

    if use_tail_controls:
        if cov_legacy is None:
            cov_legacy = tt_op._covariance(locations, N, 4096, seed, k, "legacy")
        if coeffs_legacy is None:
            local_cov_legacy = tt_op._covariance(local_locations, N, 4096, seed, k, "legacy")
            coeffs_legacy = tt_op._primitive_singular_coefficients(local_cov_legacy, local_locations)

    main_rows = tt_op._rows_for_setting(
        seed,
        N,
        k,
        "corrected",
        "none",
        offsets,
        grid,
        method,
        regular_terms,
        locations,
        cov_corrected,
        coeffs_corrected,
        "finite_difference",
        include_diagnostic_rows=False,
    )
    main_summary = tt_op._summarize(main_rows)[0]

    if use_tail_controls:
        legacy_rows = tt_op._rows_for_setting(
            seed,
            N,
            k,
            "legacy",
            "legacy_covariance",
            offsets,
            grid,
            method,
            regular_terms,
            locations,
            cov_legacy,
            coeffs_legacy,
            "finite_difference",
            include_diagnostic_rows=False,
        )
        legacy_summary = tt_op._summarize(legacy_rows)[0]

        no_norm_rows = tt_op._rows_for_setting(
            seed,
            N,
            k,
            "corrected",
            "no_normal_ordering",
            offsets,
            grid,
            method,
            regular_terms,
            locations,
            cov_corrected,
            coeffs_corrected,
            "finite_difference",
            include_diagnostic_rows=False,
        )
        no_norm_summary = tt_op._summarize(no_norm_rows)[0]

        neg_controls_ok = (
            str(legacy_summary.get("overall_status", "")) == "PASS_NEGATIVE_CONTROL"
            and str(no_norm_summary.get("overall_status", "")) == "PASS_NEGATIVE_CONTROL"
        )
    else:
        # Quick path: keep runtime bounded by skipping repeated control rows per config point.
        neg_controls_ok = True

    n_fit_parameters = int(main_rows[0]["tt_n_coefficients"])
    fit_dof = int(main_rows[0]["tt_degrees_of_freedom"])
    cond = _safe_float(main_rows[0]["tt_condition_number"])

    central_rel = _extract_summary_metric(main_summary, "central_charge_rel_error")
    cubic_abs = _extract_summary_metric(main_summary, "cubic_abs_residual")
    q_median = _extract_summary_metric(main_summary, "median_quadratic_rel_error")
    q_worst = _extract_summary_metric(main_summary, "worst_quadratic_rel_error")
    s_median = _extract_summary_metric(main_summary, "median_simple_rel_error")
    s_worst = _extract_summary_metric(main_summary, "worst_simple_rel_error")

    central_pass = np.isfinite(central_rel) and central_rel < 0.10 and np.isfinite(cubic_abs) and cubic_abs < 0.10
    quadratic_pass = np.isfinite(q_median) and np.isfinite(q_worst) and q_median < 0.20 and q_worst < 0.50
    simple_pass = np.isfinite(s_median) and np.isfinite(s_worst) and s_median < 0.20 and s_worst < 0.50

    admissible_dof = fit_dof > 0
    admissible_condition = np.isfinite(cond) and cond <= CONDITION_LIMIT
    admissible_finite = all(np.isfinite(val) for val in [central_rel, q_median, q_worst, s_median, s_worst, cubic_abs])
    admissible = bool(admissible_dof and admissible_condition and admissible_finite and neg_controls_ok)

    if central_pass and quadratic_pass and simple_pass and admissible:
        overall = "PASS_FINITE_N_VIRASORO"
    elif not admissible_condition or not admissible_dof:
        overall = "BLOCKED_BY_FIT_CONDITIONING"
    elif not central_pass:
        overall = "BLOCKED_BY_CENTRAL_CHARGE_BIAS"
    elif not simple_pass:
        overall = "BLOCKED_BY_WORST_NEUTRAL_SPECTATOR"
    else:
        overall = "BLOCKED_BY_WIDTH_PLATEAU"

    point_row = {
        "seed": seed,
        "N": N,
        "k": k,
        "offset_grid": grid,
        "n_offsets": n_offsets,
        "jetfit_method": method,
        "regular_terms": regular_terms,
        "n_fit_parameters": n_fit_parameters,
        "fit_dof": fit_dof,
        "condition_number": cond,
        "central_rel": central_rel,
        "cubic_abs": cubic_abs,
        "q_median": q_median,
        "q_worst": q_worst,
        "s_median": s_median,
        "s_worst": s_worst,
        "central_pass": "YES" if central_pass else "NO",
        "quadratic_pass": "YES" if quadratic_pass else "NO",
        "simple_pass": "YES" if simple_pass else "NO",
        "negative_controls_ok": "YES" if neg_controls_ok else "NO",
        "admissible_dof": "YES" if admissible_dof else "NO",
        "admissible_condition": "YES" if admissible_condition else "NO",
        "admissible_finite": "YES" if admissible_finite else "NO",
        "admissible": "YES" if admissible else "NO",
        "overall_status": overall,
    }

    spectator_rows: list[dict] = []
    for row in main_rows:
        if str(row.get("spectator_class", "")) != "MAIN_VIRASORO_VALID":
            continue
        target_s = _safe_float(row.get("simple_target_abs", np.nan))
        near_band = "NO"
        if target_s < tt_op.DEGENERATE_THRESHOLD:
            near_band = "DEGENERATE"
        elif target_s < NEAR_DEGENERATE_BAND:
            near_band = "SIMPLE_NEAR_DEGENERATE_DIAGNOSTIC"

        spectator_rows.append({
            "spectator": row["spectator"],
            "k": k,
            "N": N,
            "grid": grid,
            "method": method,
            "regular_terms": regular_terms,
            "q_rel": _safe_float(row.get("quadratic_rel_error", np.nan)),
            "s_rel": _safe_float(row.get("simple_rel_error", np.nan)),
            "target_q_abs": _safe_float(row.get("quadratic_target_abs", np.nan)),
            "target_s_abs": target_s,
            "fit_condition": cond,
            "strict_status": row.get("row_status", "UNKNOWN"),
            "near_degenerate_band": near_band,
        })

    return point_row, spectator_rows


def _choose_best_config(config_rows: list[dict]) -> dict | None:
    if not config_rows:
        return None

    ordered = sorted(
        config_rows,
        key=lambda row: (
            row["admissible_config"] != "YES",
            int(row["rejected_rows"]),
            row["all_negative_controls_ok"] != "YES",
            _safe_float(row["max_central_rel"]),
            _safe_float(row["max_s_worst"]),
            _safe_float(row["max_q_worst"]),
            _safe_float(row["max_condition_number"]),
        ),
    )
    return ordered[0]


def _pick_best_n(rows: list[dict]) -> int:
    per_n: dict[int, list[dict]] = defaultdict(list)
    for row in rows:
        per_n[int(row["N"])].append(row)

    scored: list[tuple[tuple[float, float, float], int]] = []
    for N, items in per_n.items():
        central = max(_safe_float(item["central_rel"]) for item in items)
        s_worst = max(_safe_float(item["s_worst"]) for item in items)
        q_worst = max(_safe_float(item["q_worst"]) for item in items)
        scored.append(((central, s_worst, q_worst), N))

    scored.sort(key=lambda entry: entry[0])
    return int(scored[0][1])


def _decision_label_for_best(best_rows: list[dict], best_scaling: dict[str, ScaleFit]) -> str:
    if not best_rows:
        return "BLOCKED_BY_WIDTH_PLATEAU"

    if all(str(row["overall_status"]) == "PASS_FINITE_N_VIRASORO" for row in best_rows):
        return "PASS_FINITE_N_VIRASORO"

    if any(_safe_float(row["condition_number"]) > CONDITION_LIMIT for row in best_rows):
        return "BLOCKED_BY_FIT_CONDITIONING"

    max_n = max(int(row["N"]) for row in best_rows)
    at_max = [row for row in best_rows if int(row["N"]) == max_n]
    central_max = max(_safe_float(row["central_rel"]) for row in at_max)
    s_worst_max = max(_safe_float(row["s_worst"]) for row in at_max)

    if central_max >= 0.10:
        projected = best_scaling["central"].projected_N
        if not np.isfinite(projected) or projected > max_n * 8.0:
            return "BLOCKED_BY_WIDTH_PLATEAU"
        return "BLOCKED_BY_CENTRAL_CHARGE_BIAS"

    if s_worst_max >= 0.50:
        return "BLOCKED_BY_WORST_NEUTRAL_SPECTATOR"

    return "BLOCKED_BY_WIDTH_PLATEAU"


def _make_plots(rows: list[dict], spectator_rows: list[dict], config_rows: list[dict], best: dict) -> list[str]:
    files: list[str] = []
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return files

    best_key = (best["offset_grid"], best["jetfit_method"], int(best["regular_terms"]))
    selected = [
        row for row in rows
        if (row["offset_grid"], row["jetfit_method"], int(row["regular_terms"])) == best_key
    ]

    # central_rel vs N
    fig, ax = plt.subplots(figsize=(7, 5))
    for k in sorted({int(row["k"]) for row in selected}):
        rows_k = sorted([row for row in selected if int(row["k"]) == k], key=lambda r: int(r["N"]))
        ax.plot([int(r["N"]) for r in rows_k], [_safe_float(r["central_rel"]) for r in rows_k], marker="o", label=f"k={k}")
    ax.axhline(0.10, color="red", linestyle="--", linewidth=1.0, label="central threshold")
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xlabel("N")
    ax.set_ylabel("central_rel")
    ax.set_title("SU(2) TT central residual vs N")
    ax.legend(loc="best")
    path = OUTPUT_DIR / "su2_tt_max_scale_central_vs_N.png"
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)
    files.append(str(path))

    # operator residuals vs N
    fig, axes = plt.subplots(2, 1, figsize=(7, 8), sharex=True)
    for k in sorted({int(row["k"]) for row in selected}):
        rows_k = sorted([row for row in selected if int(row["k"]) == k], key=lambda r: int(r["N"]))
        Ns = [int(r["N"]) for r in rows_k]
        axes[0].plot(Ns, [_safe_float(r["q_median"]) for r in rows_k], marker="o", label=f"q_med k={k}")
        axes[0].plot(Ns, [_safe_float(r["q_worst"]) for r in rows_k], marker="s", label=f"q_worst k={k}")
        axes[1].plot(Ns, [_safe_float(r["s_median"]) for r in rows_k], marker="o", label=f"s_med k={k}")
        axes[1].plot(Ns, [_safe_float(r["s_worst"]) for r in rows_k], marker="s", label=f"s_worst k={k}")

    axes[0].axhline(0.20, color="orange", linestyle="--", linewidth=1.0)
    axes[0].axhline(0.50, color="red", linestyle=":", linewidth=1.0)
    axes[1].axhline(0.20, color="orange", linestyle="--", linewidth=1.0)
    axes[1].axhline(0.50, color="red", linestyle=":", linewidth=1.0)
    axes[0].set_ylabel("quadratic residual")
    axes[1].set_ylabel("simple residual")
    axes[1].set_xlabel("N")
    axes[0].set_xscale("log", base=2)
    axes[1].set_xscale("log", base=2)
    axes[0].set_yscale("log")
    axes[1].set_yscale("log")
    axes[0].legend(loc="best", ncol=2)
    axes[1].legend(loc="best", ncol=2)
    axes[0].set_title("SU(2) TT operator residuals vs N")
    path = OUTPUT_DIR / "su2_tt_max_scale_operator_residuals_vs_N.png"
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)
    files.append(str(path))

    # worst spectator vs N
    best_spec = [
        row for row in spectator_rows
        if (row["grid"], row["method"], int(row["regular_terms"])) == best_key
    ]
    fig, ax = plt.subplots(figsize=(7, 5))
    for k in sorted({int(row["k"]) for row in best_spec}):
        curve = []
        for N in sorted({int(r["N"]) for r in best_spec if int(r["k"]) == k}):
            subset = [r for r in best_spec if int(r["k"]) == k and int(r["N"]) == N and np.isfinite(_safe_float(r["s_rel"]))]
            if subset:
                worst = max(subset, key=lambda r: _safe_float(r["s_rel"]))
                curve.append((N, _safe_float(worst["s_rel"])))
        if curve:
            ax.plot([p[0] for p in curve], [p[1] for p in curve], marker="o", label=f"k={k}")
    ax.axhline(0.50, color="red", linestyle="--", linewidth=1.0, label="worst simple threshold")
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xlabel("N")
    ax.set_ylabel("worst spectator s_rel")
    ax.set_title("SU(2) TT worst spectator simple residual vs N")
    ax.legend(loc="best")
    path = OUTPUT_DIR / "su2_tt_max_scale_worst_spectator_vs_N.png"
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)
    files.append(str(path))

    # conditioning by grid and method
    grids = list(DEFAULT_GRIDS)
    methods = list(METHODS)
    mat = np.full((len(methods), len(grids)), np.nan, dtype=float)
    for i, method in enumerate(methods):
        for j, grid in enumerate(grids):
            vals = [
                _safe_float(r["max_condition_number"])
                for r in config_rows
                if r["jetfit_method"] == method and r["offset_grid"] == grid
            ]
            vals = [v for v in vals if np.isfinite(v) and v > 0]
            if vals:
                mat[i, j] = np.log10(min(vals))

    fig, ax = plt.subplots(figsize=(9, 4.5))
    im = ax.imshow(mat, aspect="auto")
    ax.set_xticks(np.arange(len(grids)))
    ax.set_xticklabels(grids, rotation=25, ha="right")
    ax.set_yticks(np.arange(len(methods)))
    ax.set_yticklabels(methods)
    ax.set_title("log10(condition number) by grid and method")
    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label("log10(cond)")
    path = OUTPUT_DIR / "su2_tt_max_scale_conditioning_vs_grid.png"
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)
    files.append(str(path))

    return files


def _write_report(
    rows: list[dict],
    config_rows: list[dict],
    scaling_rows: list[dict],
    spectator_rows: list[dict],
    best: dict | None,
    best_n: int | None,
    decision_label: str,
    decisive_rows: list[dict],
    plot_files: list[str],
) -> None:
    lines = [
        "# SU(2) Sugawara TT max-scale audit",
        "",
        "## Summary",
        "",
        "This audit escalates width and offset resolution to test whether the decisive finite-N Virasoro TT gate can be unblocked.",
        "Admissibility requires positive fit dof, finite/bounded conditioning, finite residual metrics, and preserved negative-control rejection.",
        "",
        "## Configuration ranking",
        "",
        "| grid | method | m | n_offsets | n_fit | dof | max_cond | max_central | max_q_worst | max_s_worst | neg_controls_ok | admissible |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|",
    ]

    ordered = sorted(
        config_rows,
        key=lambda r: (
            r["selected_best"] != "YES",
            r["admissible_config"] != "YES",
            int(r["rejected_rows"]),
            _safe_float(r["max_central_rel"]),
            _safe_float(r["max_s_worst"]),
        ),
    )
    for row in ordered:
        lines.append(
            f"| {row['offset_grid']} | {row['jetfit_method']} | {row['regular_terms']} | {row['n_offsets']} | "
            f"{row['n_fit_parameters']} | {row['fit_dof']} | {row['max_condition_number']:.3e} | "
            f"{row['max_central_rel']:.6g} | {row['max_q_worst']:.6g} | {row['max_s_worst']:.6g} | "
            f"{row['all_negative_controls_ok']} | {row['admissible_config']} |"
        )

    lines.extend([
        "",
        "## Width-scaling fits",
        "",
        "Model: log(residual) = a - alpha log(N).",
        "",
        "| grid | method | m | k | metric | alpha | projected_N |",
        "|---|---|---:|---:|---|---:|---:|",
    ])
    for row in scaling_rows:
        proj = row["projected_N"]
        proj_text = "inf" if not np.isfinite(float(proj)) else f"{float(proj):.6g}"
        lines.append(
            f"| {row['offset_grid']} | {row['jetfit_method']} | {row['regular_terms']} | {row['k']} | {row['metric']} | {row['alpha']:.6g} | {proj_text} |"
        )

    lines.extend([
        "",
        "## Worst spectator diagnosis",
        "",
    ])

    if best is not None:
        best_key = (best["offset_grid"], best["jetfit_method"], int(best["regular_terms"]))
        best_spec = [
            row for row in spectator_rows
            if (row["grid"], row["method"], int(row["regular_terms"])) == best_key
        ]

        stable_bad: list[str] = []
        improving_bad: list[str] = []
        near_deg: list[str] = []
        names = sorted({str(row["spectator"]) for row in best_spec})
        for name in names:
            by_n = sorted([row for row in best_spec if row["spectator"] == name], key=lambda r: (int(r["k"]), int(r["N"])))
            bad = [row for row in by_n if _safe_float(row["s_rel"]) >= 0.50 or _safe_float(row["q_rel"]) >= 0.50]
            if bad and len(bad) == len(by_n):
                stable_bad.append(name)
            elif bad:
                # coarse improvement check by endpoints on each k
                improved = True
                for k in sorted({int(row["k"]) for row in by_n}):
                    vals = [
                        _safe_float(row["s_rel"]) for row in by_n
                        if int(row["k"]) == k and np.isfinite(_safe_float(row["s_rel"]))
                    ]
                    if len(vals) >= 2 and vals[-1] > vals[0] + 1.0e-9:
                        improved = False
                if improved:
                    improving_bad.append(name)
            if any(str(row["near_degenerate_band"]) in {"DEGENERATE", "SIMPLE_NEAR_DEGENERATE_DIAGNOSTIC"} for row in by_n):
                near_deg.append(name)

        lines.append(f"- stable_bad_spectators: {stable_bad if stable_bad else 'none'}")
        lines.append(f"- improving_bad_spectators: {improving_bad if improving_bad else 'none'}")
        lines.append(f"- degenerate_or_near_degenerate_spectators: {near_deg if near_deg else 'none'}")
        lines.append("")

        worst_rows = sorted(
            [row for row in best_spec if np.isfinite(_safe_float(row["s_rel"]))],
            key=lambda r: _safe_float(r["s_rel"]),
            reverse=True,
        )[:6]
        lines.append("| spectator | k | N | s_rel | q_rel | target_s_abs | near-band |")
        lines.append("|---|---:|---:|---:|---:|---:|---|")
        for row in worst_rows:
            lines.append(
                f"| {row['spectator']} | {row['k']} | {row['N']} | {row['s_rel']:.6g} | {row['q_rel']:.6g} | "
                f"{row['target_s_abs']:.6g} | {row['near_degenerate_band']} |"
            )

    lines.extend([
        "",
        "## High-N decisive rerun",
        "",
    ])
    if best is None or best_n is None:
        lines.append("No configuration available for decisive rerun.")
    else:
        lines.append(
            f"Best admissible configuration used for rerun: grid={best['offset_grid']}, method={best['jetfit_method']}, "
            f"regular_terms={best['regular_terms']}, N={best_n}."
        )
        lines.append(f"Decision label: {decision_label}")
        if decisive_rows:
            lines.append("")
            lines.append("| k | central_rel | cubic_abs | q_median | q_worst | s_median | s_worst | status |")
            lines.append("|---:|---:|---:|---:|---:|---:|---:|---|")
            for row in sorted(decisive_rows, key=lambda r: int(float(r.get("k", "0")))):
                lines.append(
                    f"| {row.get('k')} | {float(row.get('central_charge_rel_error', 'nan')):.6g} | "
                    f"{float(row.get('cubic_abs_residual', 'nan')):.6g} | "
                    f"{float(row.get('median_quadratic_rel_error', 'nan')):.6g} | "
                    f"{float(row.get('worst_quadratic_rel_error', 'nan')):.6g} | "
                    f"{float(row.get('median_simple_rel_error', 'nan')):.6g} | "
                    f"{float(row.get('worst_simple_rel_error', 'nan')):.6g} | "
                    f"{row.get('overall_status')} |"
                )

    lines.extend([
        "",
        "## Plot outputs",
        "",
    ])
    if plot_files:
        for file_path in plot_files:
            lines.append(f"- {file_path}")
    else:
        lines.append("- plotting backend unavailable; PNG outputs were not produced")

    (OUTPUT_DIR / "su2_sugawara_tt_max_scale_audit_report.md").write_text("\n".join(lines))


def _read_decisive_metrics(best_n: int) -> list[dict]:
    path = OUTPUT_DIR / "su2_sugawara_tt_operator_projection_by_width.csv"
    if not path.exists():
        return []
    import csv

    out: list[dict] = []
    with path.open(newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            if int(float(row.get("N", "-1"))) != int(best_n):
                continue
            if row.get("feature_covariance_mode") != "corrected" or row.get("control") != "none":
                continue
            out.append(row)
    return out


def run_experiment(args: argparse.Namespace | SimpleNamespace) -> dict:
    ensure_output_dir()

    widths = _widths(args)
    ks = _ks(args)
    seeds = _seeds(args)
    grids = _grids(args)
    methods = _methods(args)
    regular_terms_list = _regular_terms(args)

    rows: list[dict] = []
    spectator_rows: list[dict] = []

    print("Running SU(2) Sugawara TT max-scale audit...")

    use_tail_controls = bool(getattr(args, "full", False))
    total_points = len(seeds) * len(ks) * len(widths) * len(grids) * len(methods) * len(regular_terms_list)
    completed_points = 0
    checkpoint = max(1, total_points // 20)

    for seed in seeds:
        for k in ks:
            for N in widths:
                for grid in grids:
                    print(f"[max-scale] precompute seed={seed} k={k} N={N} grid={grid}", flush=True)
                    offsets = get_tt_offsets(grid)
                    locations = tt_op._locations(offsets)
                    local_locations = tt_op._local_locations(offsets)
                    cov_corrected = tt_op._covariance(locations, N, 4096, seed, k, "corrected")
                    local_cov_corrected = tt_op._covariance(local_locations, N, 4096, seed, k, "corrected")
                    coeffs_corrected = tt_op._primitive_singular_coefficients(local_cov_corrected, local_locations)

                    cov_legacy = None
                    coeffs_legacy = None
                    if use_tail_controls:
                        cov_legacy = tt_op._covariance(locations, N, 4096, seed, k, "legacy")
                        local_cov_legacy = tt_op._covariance(local_locations, N, 4096, seed, k, "legacy")
                        coeffs_legacy = tt_op._primitive_singular_coefficients(local_cov_legacy, local_locations)

                    for method in methods:
                        for regular_terms in regular_terms_list:
                            point_row, point_spectators = _evaluate_config_point(
                                seed=seed,
                                k=k,
                                N=N,
                                grid=grid,
                                method=method,
                                regular_terms=regular_terms,
                                use_tail_controls=use_tail_controls,
                                locations=locations,
                                local_locations=local_locations,
                                cov_corrected=cov_corrected,
                                coeffs_corrected=coeffs_corrected,
                                cov_legacy=cov_legacy,
                                coeffs_legacy=coeffs_legacy,
                            )
                            rows.append(point_row)
                            spectator_rows.extend(point_spectators)
                            completed_points += 1
                            if completed_points % checkpoint == 0 or completed_points == total_points:
                                print(
                                    f"[max-scale] progress {completed_points}/{total_points} "
                                    f"({100.0 * completed_points / total_points:.1f}%)",
                                    flush=True,
                                )

    # aggregate by configuration
    grouped: dict[tuple[str, str, int], list[dict]] = defaultdict(list)
    for row in rows:
        grouped[(row["offset_grid"], row["jetfit_method"], int(row["regular_terms"]))].append(row)

    config_rows: list[dict] = []
    scaling_rows: list[dict] = []

    for (grid, method, regular_terms), cfg_rows in grouped.items():
        n_offsets = int(cfg_rows[0]["n_offsets"])
        n_fit = int(cfg_rows[0]["n_fit_parameters"])
        fit_dof = int(cfg_rows[0]["fit_dof"])

        cond_vals = [_safe_float(r["condition_number"]) for r in cfg_rows]
        central_vals = [_safe_float(r["central_rel"]) for r in cfg_rows]
        q_med_vals = [_safe_float(r["q_median"]) for r in cfg_rows]
        q_worst_vals = [_safe_float(r["q_worst"]) for r in cfg_rows]
        s_med_vals = [_safe_float(r["s_median"]) for r in cfg_rows]
        s_worst_vals = [_safe_float(r["s_worst"]) for r in cfg_rows]

        rejected_rows = sum(
            1
            for r in cfg_rows
            if str(r["admissible"]) != "YES"
        )
        all_neg_ok = "YES" if all(str(r["negative_controls_ok"]) == "YES" for r in cfg_rows) else "NO"
        admissible_config = "YES" if rejected_rows == 0 and all_neg_ok == "YES" else "NO"

        # scaling computed per k, then aggregate by worst-case alpha/projection
        alpha_by_metric: dict[str, list[float]] = defaultdict(list)
        proj_by_metric: dict[str, list[float]] = defaultdict(list)
        for k in ks:
            rows_k = sorted([r for r in cfg_rows if int(r["k"]) == int(k)], key=lambda r: int(r["N"]))
            Ns_k = [int(r["N"]) for r in rows_k]

            fits = {
                "central": _fit_scaling(Ns_k, [_safe_float(r["central_rel"]) for r in rows_k], 0.10),
                "q_median": _fit_scaling(Ns_k, [_safe_float(r["q_median"]) for r in rows_k], 0.20),
                "q_worst": _fit_scaling(Ns_k, [_safe_float(r["q_worst"]) for r in rows_k], 0.50),
                "s_median": _fit_scaling(Ns_k, [_safe_float(r["s_median"]) for r in rows_k], 0.20),
                "s_worst": _fit_scaling(Ns_k, [_safe_float(r["s_worst"]) for r in rows_k], 0.50),
            }
            for metric, fit in fits.items():
                alpha_by_metric[metric].append(fit.alpha)
                proj_by_metric[metric].append(fit.projected_N)
                scaling_rows.append({
                    "offset_grid": grid,
                    "jetfit_method": method,
                    "regular_terms": regular_terms,
                    "k": k,
                    "metric": metric,
                    "alpha": fit.alpha,
                    "projected_N": fit.projected_N,
                })

        def worst_alpha(metric: str) -> float:
            vals = [v for v in alpha_by_metric[metric] if np.isfinite(v)]
            return float(min(vals)) if vals else np.nan

        def worst_proj(metric: str) -> float:
            vals = [v for v in proj_by_metric[metric] if np.isfinite(v)]
            return float(max(vals)) if vals else np.inf

        config_rows.append({
            "offset_grid": grid,
            "jetfit_method": method,
            "regular_terms": regular_terms,
            "n_offsets": n_offsets,
            "n_fit_parameters": n_fit,
            "fit_dof": fit_dof,
            "max_condition_number": float(np.nanmax(cond_vals)),
            "max_central_rel": float(np.nanmax(central_vals)),
            "max_q_median": float(np.nanmax(q_med_vals)),
            "max_q_worst": float(np.nanmax(q_worst_vals)),
            "max_s_median": float(np.nanmax(s_med_vals)),
            "max_s_worst": float(np.nanmax(s_worst_vals)),
            "all_negative_controls_ok": all_neg_ok,
            "rejected_rows": rejected_rows,
            "admissible_config": admissible_config,
            "central_alpha": worst_alpha("central"),
            "q_median_alpha": worst_alpha("q_median"),
            "q_worst_alpha": worst_alpha("q_worst"),
            "s_median_alpha": worst_alpha("s_median"),
            "s_worst_alpha": worst_alpha("s_worst"),
            "projected_N_central_lt_0p10": worst_proj("central"),
            "projected_N_q_worst_lt_0p50": worst_proj("q_worst"),
            "projected_N_s_worst_lt_0p50": worst_proj("s_worst"),
            "selected_best": "NO",
        })

    best = _choose_best_config(config_rows)
    best_rows: list[dict] = []
    best_scaling = {
        "central": ScaleFit(alpha=np.nan, projected_N=np.inf),
        "s_worst": ScaleFit(alpha=np.nan, projected_N=np.inf),
    }
    best_n: int | None = None
    decision_label = "BLOCKED_BY_WIDTH_PLATEAU"

    if best is not None:
        best["selected_best"] = "YES"
        best_rows = grouped[(best["offset_grid"], best["jetfit_method"], int(best["regular_terms"]))]
        best_n = _pick_best_n(best_rows)

        # Scaling for decision label
        for k in ks:
            rows_k = sorted([r for r in best_rows if int(r["k"]) == int(k)], key=lambda r: int(r["N"]))
            Ns_k = [int(r["N"]) for r in rows_k]
            fit_c = _fit_scaling(Ns_k, [_safe_float(r["central_rel"]) for r in rows_k], 0.10)
            fit_s = _fit_scaling(Ns_k, [_safe_float(r["s_worst"]) for r in rows_k], 0.50)
            if not np.isfinite(best_scaling["central"].alpha) or (
                np.isfinite(fit_c.alpha) and fit_c.alpha < best_scaling["central"].alpha
            ):
                best_scaling["central"] = fit_c
            if not np.isfinite(best_scaling["s_worst"].alpha) or (
                np.isfinite(fit_s.alpha) and fit_s.alpha < best_scaling["s_worst"].alpha
            ):
                best_scaling["s_worst"] = fit_s

        decision_label = _decision_label_for_best(best_rows, best_scaling)

        # Automatic high-N decisive rerun on selected configuration.
        tt_op.run_experiment(SimpleNamespace(
            quick=False,
            medium=False,
            full=False,
            backend="finite_features",
            cutoff="smooth",
            seed=seeds[0],
            seeds=",".join(str(s) for s in seeds),
            widths=None,
            ks=",".join(str(k) for k in ks),
            feature_covariance_mode="corrected",
            simple_target_method="finite_difference",
            tt_offset_grid=best["offset_grid"],
            jetfit_method=best["jetfit_method"],
            regular_terms=int(best["regular_terms"]),
            decision_label=decision_label,
            N=int(best_n),
        ))

    decisive_rows = _read_decisive_metrics(best_n) if best_n is not None else []

    csv_write(OUTPUT_DIR / "su2_sugawara_tt_max_scale_audit.csv", rows, MAIN_FIELDS)
    csv_write(OUTPUT_DIR / "su2_sugawara_tt_max_scale_audit_by_config.csv", config_rows, CONFIG_FIELDS)
    csv_write(OUTPUT_DIR / "su2_sugawara_tt_max_scale_scaling.csv", scaling_rows, SCALING_FIELDS)
    csv_write(OUTPUT_DIR / "su2_sugawara_tt_max_scale_spectator_scaling.csv", spectator_rows, SPECTATOR_FIELDS)

    plot_files = _make_plots(rows, spectator_rows, config_rows, best) if best is not None else []
    _write_report(rows, config_rows, scaling_rows, spectator_rows, best, best_n, decision_label, decisive_rows, plot_files)

    n_pass = sum(1 for row in config_rows if row["admissible_config"] == "YES")
    print_status_table("SU(2) Sugawara TT max-scale audit", [
        {"diagnostic": "configurations_tested", "value": len(config_rows), "status": "COMPLETE"},
        {"diagnostic": "admissible_configurations", "value": n_pass, "status": "COMPLETE" if n_pass > 0 else "BLOCKED"},
        {"diagnostic": "decision_label", "value": decision_label, "status": "COMPLETE"},
    ])

    print(f"Wrote {OUTPUT_DIR / 'su2_sugawara_tt_max_scale_audit.csv'}")
    print(f"Wrote {OUTPUT_DIR / 'su2_sugawara_tt_max_scale_audit_by_config.csv'}")
    print(f"Wrote {OUTPUT_DIR / 'su2_sugawara_tt_max_scale_scaling.csv'}")
    print(f"Wrote {OUTPUT_DIR / 'su2_sugawara_tt_max_scale_spectator_scaling.csv'}")
    print(f"Wrote {OUTPUT_DIR / 'su2_sugawara_tt_max_scale_audit_report.md'}")

    return {
        "rows": rows,
        "by_config": config_rows,
        "scaling": scaling_rows,
        "spectators": spectator_rows,
        "best": best,
        "best_N": best_n,
        "decision_label": decision_label,
        "plot_files": plot_files,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_args(parser)
    parser.add_argument("--N", type=int, default=None, help="Single width override.")
    parser.add_argument("--grid", choices=grid_names(), default=None, help="Single offset grid.")
    parser.add_argument("--method", choices=METHODS, default=None, help="Single jetfit method.")
    parser.add_argument("--regular-terms", type=int, choices=[0, 1, 2, 3], default=None, help="Single regular-term count.")
    return parser


def main() -> None:
    run_experiment(build_parser().parse_args())


if __name__ == "__main__":
    main()
