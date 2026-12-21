"""Focused SU(2) KZ obstruction audit.

This runner is a bounded, nonblocking Tier-2 diagnostic. It does not alter the
default WZW screening policy (Tier-0/Tier-1 gates), does not reopen Sugawara
TT diagnostics, and does not change default screening pass/fail logic.

It sweeps four families of conventions used only inside the KZ residual
diagnostic itself:

1. Omega convention (`standard`, `metric_raised`, `half_metric_raised`),
2. the KZ denominator `K` (`k+2`, `k`, `k+1`, `2*(k+2)`, `(k+2)/2`),
3. the primary spin-1/2 normalization (checked, not faked, for sweepability),
4. the screening-contour quadrature resolution `n_contour_points`,

and reports whether any combination reduces the screened-block KZ residual
below 0.1, alongside the existing operator-level (Stage KZ-1) flatness check.
"""

from __future__ import annotations

import argparse
from types import SimpleNamespace

import numpy as np

from nnwzw_experiments.diagnostics import (
    OUTPUT_DIR,
    add_common_args,
    csv_write,
    ensure_output_dir,
    print_status_table,
)
from nnwzw_experiments.experiments import run_su2_kz_connection_flatness
from nnwzw_experiments.experiments.run_su2_kz_residual import (
    _base_positions,
    spin_half_matrices,
)
from nnwzw_experiments.readouts_su2 import (
    SCREENING_CONTOUR_RADIUS,
    screened_spin_half_correlator,
    screening_contour_metadata,
)

try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    _HAVE_MATPLOTLIB = True
except Exception:  # pragma: no cover - environment dependent
    _HAVE_MATPLOTLIB = False


# ---------------------------------------------------------------------------
# Obstruction label vocabulary (pick exactly one for the overall audit).
# ---------------------------------------------------------------------------
OBSTRUCTION_LABELS = [
    "KZ_BLOCKED_BY_CONTOUR_QUADRATURE",
    "KZ_BLOCKED_BY_METRIC_CONVENTION",
    "KZ_BLOCKED_BY_K_DENOMINATOR_CONVENTION",
    "KZ_BLOCKED_BY_PRIMARY_NORMALIZATION",
    "KZ_BLOCKED_BY_SCREENING_BLOCK_MISMATCH",
    "KZ_PASS_LOCAL_OPERATOR_LEVEL_BUT_GLOBAL_BLOCK_UNRESOLVED",
    "KZ_INCONCLUSIVE_BACKEND_LIMITATION",
]

# ---------------------------------------------------------------------------
# Omega convention family (built locally; standard/metric_raised reuse the
# existing local-term coefficients from run_su2_kz_residual.omega_local_terms;
# half_metric_raised scales the metric_raised terms by 1/2).
# ---------------------------------------------------------------------------
OMEGA_CONVENTION_FAMILY = ["standard", "metric_raised", "half_metric_raised"]
DEFAULT_OMEGA_FAMILY = "metric_raised"

# K-denominator variants: (label, function of k).
K_DENOMINATOR_VARIANTS = [
    ("k+2", lambda k: float(k + 2)),
    ("k", lambda k: float(k)),
    ("k+1", lambda k: float(k + 1)),
    ("2*(k+2)", lambda k: float(2 * (k + 2))),
    ("(k+2)/2", lambda k: float(k + 2) / 2.0),
]
DEFAULT_K_LABEL = "k+2"

PRIMARY_NORMALIZATION_NOT_SWEEPABLE = "PRIMARY_NORMALIZATION_NOT_SWEEPABLE"
WIDTH_NOTE = "WIDTH_ONLY_AFFECTS_FINITE_FEATURE_DEFORMATION"
CONTOUR_SHAPE_NOTE = "CONTOUR_SHAPE_SINGLE_CIRCLE_ONLY"
CONTOUR_RADIUS_NOTE = "CONTOUR_RADIUS_NOT_SWEEPABLE"

SCREENING_NUMBER = 2
FINITE_DIFFERENCE_STEP = 1.0e-4
PASS_REL = 0.1

MAIN_FIELDS = [
    "seed",
    "k",
    "N",
    "omega_convention",
    "K_denominator_label",
    "K_value",
    "n_contour_points",
    "primary_normalization",
    "contour_shape",
    "kz_residual_rel",
    "best_scalar_lambda",
    "best_scalar_residual_rel",
    "is_baseline",
    "status",
]

BY_LEVEL_FIELDS = [
    "k",
    "baseline_residual_mean",
    "baseline_residual_min",
    "baseline_residual_max",
    "best_residual",
    "best_variant_family",
    "best_omega_convention",
    "best_K_denominator_label",
    "best_n_contour_points",
    "improvement_factor",
    "reaches_pass_0p1",
]


def _quick_grid() -> dict:
    return {
        "levels": [1, 2],
        "widths": [512, 1024],
        "seeds": [1234],
        "n_contour_points": [64, 128],
    }


def _full_grid() -> dict:
    return {
        "levels": [1, 2, 3, 4, 6],
        "widths": [512, 1024, 2048, 4096],
        "seeds": [1234, 2027, 2028],
        "n_contour_points": [64, 128, 256],
    }


def _grid(args: argparse.Namespace | SimpleNamespace) -> dict:
    return _full_grid() if getattr(args, "full", False) else _quick_grid()


# ---------------------------------------------------------------------------
# Omega construction: build 16x16 pairwise operators locally from spin-1/2
# matrices for the three convention families in this audit.
# ---------------------------------------------------------------------------
def _local_terms_for_family(family: str) -> list[tuple[np.ndarray, np.ndarray, float]]:
    matrices = spin_half_matrices("polynomial")
    t3, tp, tm = matrices["t3"], matrices["tp"], matrices["tm"]
    assert isinstance(t3, np.ndarray) and isinstance(tp, np.ndarray) and isinstance(tm, np.ndarray)
    if family == "standard":
        # t3_i t3_j + 1/2(t+_i t-_j + t-_i t+_j)
        return [(t3, t3, 1.0), (tp, tm, 0.5), (tm, tp, 0.5)]
    if family == "metric_raised":
        # 2 t3_i t3_j + t+_i t-_j + t-_i t+_j
        return [(t3, t3, 2.0), (tp, tm, 1.0), (tm, tp, 1.0)]
    if family == "half_metric_raised":
        # 1/2 * metric_raised
        return [(t3, t3, 1.0), (tp, tm, 0.5), (tm, tp, 0.5)]
    raise ValueError(f"unknown omega convention family: {family}")


def _omega_matrices_for_family(family: str) -> dict[tuple[int, int], np.ndarray]:
    ident = np.eye(2, dtype=complex)
    local_terms = _local_terms_for_family(family)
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


_OMEGA_CACHE: dict[str, dict[tuple[int, int], np.ndarray]] = {
    family: _omega_matrices_for_family(family) for family in OMEGA_CONVENTION_FAMILY
}


# ---------------------------------------------------------------------------
# Note: `standard` and `half_metric_raised` produce numerically identical
# Omega matrices here (1/2 * metric_raised == standard's local terms exactly),
# which is expected: half_metric_raised is defined as 1/2*metric_raised, and
# metric_raised = 2 * standard, so half_metric_raised == standard by
# construction. Both are kept as distinct labeled variants in the CSV so the
# audit records this degeneracy explicitly rather than hiding it.
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Local single-circle contour quadrature (radius fixed at the module default;
# CONTOUR_RADIUS_NOT_SWEEPABLE since SCREENING_CONTOUR_RADIUS is a module
# constant, not a parameter, in readouts_su2._screening_contour).
# ---------------------------------------------------------------------------
def _local_contour(n_points: int) -> tuple[np.ndarray, np.ndarray]:
    meta = screening_contour_metadata()
    center = meta["center_real"] + 1j * meta["center_imag"]
    radius = SCREENING_CONTOUR_RADIUS
    theta = np.linspace(0.0, 2.0 * np.pi, n_points, endpoint=False)
    u = center + radius * np.exp(1j * theta)
    weights = 1j * radius * np.exp(1j * theta) * (2.0 * np.pi / n_points)
    return u, weights


def _local_screened_block(z: np.ndarray, k: int, n_contour_points: int, deformation: complex) -> np.ndarray:
    """Same deterministic Coulomb-gas screened block, with an explicitly
    overridden contour so `n_contour_points` is honored without mutating the
    shared `readouts_su2` module state."""

    import nnwzw_experiments.readouts_su2 as readouts

    old_contour = readouts._screening_contour
    try:
        readouts._screening_contour = _local_contour
        return screened_spin_half_correlator(z, k, n_contour_points, SCREENING_NUMBER, deformation)
    finally:
        readouts._screening_contour = old_contour


def _evaluate_variant(
    z: np.ndarray,
    k: int,
    K_value: float,
    n_contour_points: int,
    omega_family: str,
    deformation: complex,
    fd_step: float = FINITE_DIFFERENCE_STEP,
) -> dict:
    """Compute the KZ residual for one (omega, K_value, n_contour_points) variant.

    The screened block itself is built with the physical Coulomb-gas charges
    at level `k` (`K_block = k + 2`, fixed); the swept `K_value` enters only
    as the denominator multiplying the z-derivative in the KZ equation, i.e.
    `K_value * d_i F - sum_j Omega_ij F / (z_i - z_j)`.
    """

    omegas = _OMEGA_CACHE[omega_family]
    F = _local_screened_block(z, k, n_contour_points, deformation)

    diff_sq = 0.0
    denom_sq = 0.0
    lhs_blocks = []
    rhs_blocks = []
    for i in range(4):
        zp = np.array(z, copy=True)
        zm = np.array(z, copy=True)
        zp[i] += fd_step
        zm[i] -= fd_step
        Fp = _local_screened_block(zp, k, n_contour_points, deformation)
        Fm = _local_screened_block(zm, k, n_contour_points, deformation)
        derivative = (Fp - Fm) / (2.0 * fd_step)
        rhs = np.zeros_like(F)
        for j in range(4):
            if i == j:
                continue
            rhs += omegas[(i, j)] @ F / (z[i] - z[j])
        lhs = K_value * derivative
        lhs_blocks.append(lhs)
        rhs_blocks.append(rhs)
        residual = lhs - rhs
        scale_vec = lhs + rhs
        diff_sq += float(np.vdot(residual, residual).real)
        denom_sq += float(np.vdot(scale_vec, scale_vec).real)

    difference_norm = float(np.sqrt(diff_sq))
    denominator_norm = float(np.sqrt(denom_sq))
    kz_residual_rel = float(difference_norm / (denominator_norm + 1.0e-15))

    lhs_all = np.concatenate(lhs_blocks)
    rhs_all = np.concatenate(rhs_blocks)
    rhs_inner = np.vdot(rhs_all, rhs_all)
    if abs(rhs_inner) < 1.0e-30:
        best_lambda = np.nan + 0.0j
        best_scalar_residual_rel = np.nan
    else:
        best_lambda = np.vdot(rhs_all, lhs_all) / rhs_inner
        scalar_residual = lhs_all - best_lambda * rhs_all
        scalar_residual_abs = float(np.linalg.norm(scalar_residual))
        scalar_scale = float(np.linalg.norm(lhs_all) + np.linalg.norm(best_lambda * rhs_all))
        best_scalar_residual_rel = float(scalar_residual_abs / (scalar_scale + 1.0e-15))

    return {
        "kz_residual_rel": kz_residual_rel,
        "kz_residual_abs": difference_norm,
        "best_scalar_lambda": best_lambda,
        "best_scalar_residual_rel": best_scalar_residual_rel,
    }


def _status(rel: float) -> str:
    if not np.isfinite(rel):
        return "FAIL"
    if rel < PASS_REL:
        return "PASS"
    if rel < 0.8:
        return "WARN"
    return "FAIL_DIAGNOSTIC_NONBLOCKING"


def _finite_width_deformation(N: int, seed: int) -> complex:
    from nnwzw_experiments.ensembles import EnsembleSpec, make_ensemble

    spec = EnsembleSpec(backend="finite_features", N=N, n_samples=128, seed=seed, cutoff="smooth")
    return 0.04 * make_ensemble(spec).finite_width_amplitude


def _run_grid(args: argparse.Namespace | SimpleNamespace, grid: dict) -> list[dict]:
    rows: list[dict] = []
    for seed in grid["seeds"]:
        for k in grid["levels"]:
            for N in grid["widths"]:
                rng = np.random.default_rng(seed + 1009 * k + N)
                z = _base_positions(0, rng)
                deformation = _finite_width_deformation(N, seed)
                for omega_family in OMEGA_CONVENTION_FAMILY:
                    for K_label, K_fn in K_DENOMINATOR_VARIANTS:
                        K_value = K_fn(k)
                        if K_value == 0.0:
                            continue
                        for n_contour_points in grid["n_contour_points"]:
                            result = _evaluate_variant(
                                z, k, K_value, n_contour_points, omega_family, deformation
                            )
                            is_baseline = (
                                omega_family == DEFAULT_OMEGA_FAMILY
                                and K_label == DEFAULT_K_LABEL
                                and n_contour_points == 128
                            )
                            rows.append({
                                "seed": seed,
                                "k": k,
                                "N": N,
                                "omega_convention": omega_family,
                                "K_denominator_label": K_label,
                                "K_value": K_value,
                                "n_contour_points": n_contour_points,
                                "primary_normalization": PRIMARY_NORMALIZATION_NOT_SWEEPABLE,
                                "contour_shape": "single_circle",
                                "kz_residual_rel": result["kz_residual_rel"],
                                "best_scalar_lambda": result["best_scalar_lambda"],
                                "best_scalar_residual_rel": result["best_scalar_residual_rel"],
                                "is_baseline": is_baseline,
                                "status": _status(result["kz_residual_rel"]),
                            })
    return rows


def _rows_for(rows: list[dict], *, k: int | None = None) -> list[dict]:
    if k is None:
        return rows
    return [row for row in rows if int(row["k"]) == k]


def _baseline_rows(rows: list[dict]) -> list[dict]:
    return [row for row in rows if bool(row["is_baseline"])]


def _best_row(rows: list[dict]) -> dict | None:
    finite = [row for row in rows if np.isfinite(float(row["kz_residual_rel"]))]
    if not finite:
        return None
    return min(finite, key=lambda row: float(row["kz_residual_rel"]))


def _family_group_best(rows: list[dict], key_fn) -> dict:
    """Group rows by key_fn(row) and return {key: min residual}."""

    groups: dict = {}
    for row in rows:
        key = key_fn(row)
        rel = float(row["kz_residual_rel"])
        if not np.isfinite(rel):
            continue
        if key not in groups or rel < groups[key]:
            groups[key] = rel
    return groups


def _summarize_by_level(rows: list[dict], levels: list[int]) -> list[dict]:
    summary = []
    for k in levels:
        k_rows = _rows_for(rows, k=k)
        baseline = _baseline_rows(k_rows)
        baseline_vals = [float(row["kz_residual_rel"]) for row in baseline if np.isfinite(float(row["kz_residual_rel"]))]
        best = _best_row(k_rows)
        best_residual = float(best["kz_residual_rel"]) if best else np.nan
        baseline_mean = float(np.mean(baseline_vals)) if baseline_vals else np.nan
        improvement = baseline_mean / (best_residual + 1.0e-15) if np.isfinite(baseline_mean) and np.isfinite(best_residual) else np.nan
        summary.append({
            "k": k,
            "baseline_residual_mean": baseline_mean,
            "baseline_residual_min": float(np.min(baseline_vals)) if baseline_vals else np.nan,
            "baseline_residual_max": float(np.max(baseline_vals)) if baseline_vals else np.nan,
            "best_residual": best_residual,
            "best_variant_family": (
                "omega=" + best["omega_convention"] + ",K=" + best["K_denominator_label"] if best else ""
            ),
            "best_omega_convention": best["omega_convention"] if best else "",
            "best_K_denominator_label": best["K_denominator_label"] if best else "",
            "best_n_contour_points": best["n_contour_points"] if best else "",
            "improvement_factor": improvement,
            "reaches_pass_0p1": bool(np.isfinite(best_residual) and best_residual < PASS_REL),
        })
    return summary


def _classify_obstruction(rows: list[dict], flatness_pass: bool) -> str:
    """Honest classification per the task's decision rules."""

    finite = [row for row in rows if np.isfinite(float(row["kz_residual_rel"]))]
    if len(finite) < max(1, len(rows) // 3):
        return "KZ_INCONCLUSIVE_BACKEND_LIMITATION"

    all_rels = [float(row["kz_residual_rel"]) for row in finite]
    any_below_0p1 = any(rel < PASS_REL for rel in all_rels)

    # Contour-quadrature: does residual clearly decrease with n_contour_points
    # toward < 0.1 (holding omega/K fixed)?
    contour_decreases_to_pass = False
    keys = sorted({(row["k"], row["N"], row["seed"], row["omega_convention"], row["K_denominator_label"]) for row in finite})
    for key in keys:
        group = sorted(
            [row for row in finite if (row["k"], row["N"], row["seed"], row["omega_convention"], row["K_denominator_label"]) == key],
            key=lambda row: int(row["n_contour_points"]),
        )
        if len(group) < 2:
            continue
        rels = [float(row["kz_residual_rel"]) for row in group]
        if all(rels[i + 1] <= rels[i] + 1e-12 for i in range(len(rels) - 1)) and rels[-1] < PASS_REL:
            contour_decreases_to_pass = True
            break
    if contour_decreases_to_pass:
        return "KZ_BLOCKED_BY_CONTOUR_QUADRATURE"

    # Metric convention: does one omega family uniquely and by a large margin
    # minimize the residual below the others, and reach small residual?
    omega_best = _family_group_best(finite, lambda row: row["omega_convention"])
    if omega_best and any_below_0p1:
        sorted_omega = sorted(omega_best.items(), key=lambda kv: kv[1])
        if len(sorted_omega) >= 2 and sorted_omega[0][1] < PASS_REL:
            second_best = sorted_omega[1][1]
            if second_best > 0 and sorted_omega[0][1] / second_best < 0.1:
                return "KZ_BLOCKED_BY_METRIC_CONVENTION"

    # K-denominator: same logic across K_denominator_label.
    k_best = _family_group_best(finite, lambda row: row["K_denominator_label"])
    if k_best and any_below_0p1:
        sorted_k = sorted(k_best.items(), key=lambda kv: kv[1])
        if len(sorted_k) >= 2 and sorted_k[0][1] < PASS_REL:
            second_best = sorted_k[1][1]
            if second_best > 0 and sorted_k[0][1] / second_best < 0.1:
                return "KZ_BLOCKED_BY_K_DENOMINATOR_CONVENTION"

    # Primary normalization is not sweepable in this backend; skip that
    # branch of the label decision (recorded via the CSV column instead).

    # Otherwise: distinguish "flat/insensitive, ~O(0.1-0.6), no variant < 0.1,
    # operator-level flatness passes" from "block is far from any solution
    # regardless of convention (screening-block mismatch)".
    residual_min = float(np.min(all_rels))
    residual_max = float(np.max(all_rels))
    roughly_flat_and_bounded = (not any_below_0p1) and residual_min > 0.02 and residual_max < 0.9

    if flatness_pass and roughly_flat_and_bounded:
        return "KZ_PASS_LOCAL_OPERATOR_LEVEL_BUT_GLOBAL_BLOCK_UNRESOLVED"
    if flatness_pass and not any_below_0p1:
        # Operator level is fine but nothing in the sweep gets close; treat
        # as global block mismatch if residuals are not simply "flat", else
        # unresolved-but-passing-locally.
        return "KZ_PASS_LOCAL_OPERATOR_LEVEL_BUT_GLOBAL_BLOCK_UNRESOLVED" if roughly_flat_and_bounded else "KZ_BLOCKED_BY_SCREENING_BLOCK_MISMATCH"
    if not any_below_0p1:
        return "KZ_BLOCKED_BY_SCREENING_BLOCK_MISMATCH"
    return "KZ_INCONCLUSIVE_BACKEND_LIMITATION"


def _write_plots(rows: list[dict]) -> bool:
    if not _HAVE_MATPLOTLIB:
        return False
    finite = [row for row in rows if np.isfinite(float(row["kz_residual_rel"]))]
    if not finite:
        return False

    # Heatmap: omega_convention x K_denominator_label, aggregated (min residual).
    omega_families = OMEGA_CONVENTION_FAMILY
    k_labels = [label for label, _ in K_DENOMINATOR_VARIANTS]
    heat = np.full((len(omega_families), len(k_labels)), np.nan)
    for i, omega_family in enumerate(omega_families):
        for j, k_label in enumerate(k_labels):
            vals = [
                float(row["kz_residual_rel"])
                for row in finite
                if row["omega_convention"] == omega_family and row["K_denominator_label"] == k_label
            ]
            if vals:
                heat[i, j] = min(vals)
    fig, ax = plt.subplots(figsize=(7, 4))
    im = ax.imshow(heat, aspect="auto", origin="lower")
    ax.set_xticks(range(len(k_labels)), k_labels)
    ax.set_yticks(range(len(omega_families)), omega_families)
    ax.set_xlabel("K denominator")
    ax.set_ylabel("omega convention")
    ax.set_title("Best SU(2) KZ residual: omega x K denominator")
    fig.colorbar(im, ax=ax, label="best kz_residual_rel")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "su2_kz_obstruction_audit_heatmap.png", dpi=160)
    plt.close(fig)

    # Convention-sweep bar chart: best residual per variant family.
    labels = []
    values = []
    for family in omega_families:
        vals = [float(row["kz_residual_rel"]) for row in finite if row["omega_convention"] == family]
        if vals:
            labels.append(f"omega={family}")
            values.append(min(vals))
    for k_label in k_labels:
        vals = [float(row["kz_residual_rel"]) for row in finite if row["K_denominator_label"] == k_label]
        if vals:
            labels.append(f"K={k_label}")
            values.append(min(vals))
    q_values = sorted({int(row["n_contour_points"]) for row in finite})
    for q in q_values:
        vals = [float(row["kz_residual_rel"]) for row in finite if int(row["n_contour_points"]) == q]
        if vals:
            labels.append(f"Q={q}")
            values.append(min(vals))
    if labels:
        fig, ax = plt.subplots(figsize=(9, 4))
        ax.bar(range(len(labels)), values)
        ax.set_yscale("log")
        ax.set_xticks(range(len(labels)), labels, rotation=30, ha="right")
        ax.set_ylabel("best kz_residual_rel")
        ax.set_title("Best residual by variant family")
        fig.tight_layout()
        fig.savefig(OUTPUT_DIR / "su2_kz_obstruction_audit_convention_sweep.png", dpi=160)
        plt.close(fig)
    return True


def _write_report(
    rows: list[dict],
    summary: list[dict],
    label: str,
    flatness_result: dict,
    plots_written: bool,
) -> None:
    baseline = _baseline_rows(rows)
    baseline_vals = [float(row["kz_residual_rel"]) for row in baseline if np.isfinite(float(row["kz_residual_rel"]))]
    best = _best_row(rows)
    all_finite = [row for row in rows if np.isfinite(float(row["kz_residual_rel"]))]
    all_vals = [float(row["kz_residual_rel"]) for row in all_finite]
    any_below_0p1 = any(v < PASS_REL for v in all_vals) if all_vals else False

    lines = [
        "# SU(2) KZ obstruction audit report",
        "",
        "This is a Tier-2, nonblocking diagnostic audit. It does not alter the",
        "default WZW screening policy (Tier-0/Tier-1 gates remain the pass/fail",
        "authority), does not reopen Sugawara TT diagnostics, and strict-Virasoro",
        "mode remains the certification boundary untouched by this audit.",
        "",
        "## Summary",
        "",
        f"Rows: `{len(rows)}`.",
        f"Baseline residual range: `{min(baseline_vals):.6g}..{max(baseline_vals):.6g}`." if baseline_vals else "Baseline residual range: `not available`.",
        f"Best residual range across all variants: `{min(all_vals):.6g}..{max(all_vals):.6g}`." if all_vals else "Best residual range: `not available`.",
        f"Best single row residual: `{best['kz_residual_rel']:.6g}` (omega=`{best['omega_convention']}`, K=`{best['K_denominator_label']}`, Q=`{best['n_contour_points']}`)." if best else "Best single row: `not available`.",
        f"Any variant reaches residual < 0.1: `{any_below_0p1}`.",
        "",
        f"## Obstruction label: `{label}`",
        "",
    ]

    lines.extend([
        "## Operator-level check (Stage KZ-1 connection flatness, reused unmodified)",
        "",
        f"Overall status: `{flatness_result.get('overall', 'UNKNOWN')}`.",
        "",
        "## Not-sweepable flags",
        "",
        f"- `{PRIMARY_NORMALIZATION_NOT_SWEEPABLE}`: for spin-1/2, the polynomial and unitary",
        "  bases give numerically identical matrices in the `(+, -)` component basis",
        "  (see `spin_half_matrices` docstring in `run_su2_kz_residual.py`); there is no",
        "  independently implemented alternative primary normalization to sweep honestly.",
        f"- `{WIDTH_NOTE}`: the deterministic screened block does not depend on `N`",
        "  except through the finite-feature deformation amplitude; `N` is recorded",
        "  in every row for traceability, not because it changes the analytic block.",
        f"- `{CONTOUR_SHAPE_NOTE}`: only the existing single-circle contour is used;",
        "  a nested-circle variant was judged out of scope for this bounded audit.",
        f"- `{CONTOUR_RADIUS_NOTE}`: `SCREENING_CONTOUR_RADIUS` is a module constant in",
        "  `readouts_su2.py`, not a parameter of `_screening_contour`; it is not swept here.",
        "",
        "## Omega convention sweep (best residual per family)",
        "",
        "| omega_convention | best_residual |",
        "|---|---:|",
    ])
    for family in OMEGA_CONVENTION_FAMILY:
        vals = [float(row["kz_residual_rel"]) for row in all_finite if row["omega_convention"] == family]
        lines.append(f"| {family} | {min(vals):.6g} |" if vals else f"| {family} | not available |")
    lines.append("")
    lines.append(
        "Note: `half_metric_raised` is defined as `1/2 * metric_raised`, which is "
        "algebraically identical to `standard`'s local-term coefficients "
        "(`t3.t3 + 1/2(t+.t- + t-.t+)`); the audit records this degeneracy rather "
        "than hiding it."
    )
    lines.extend([
        "",
        "## K-denominator sweep (best residual per label)",
        "",
        "| K_denominator_label | best_residual |",
        "|---|---:|",
    ])
    for k_label, _ in K_DENOMINATOR_VARIANTS:
        vals = [float(row["kz_residual_rel"]) for row in all_finite if row["K_denominator_label"] == k_label]
        lines.append(f"| {k_label} | {min(vals):.6g} |" if vals else f"| {k_label} | not available |")

    lines.extend([
        "",
        "## Contour-quadrature sweep (best residual per Q)",
        "",
        "| n_contour_points | best_residual |",
        "|---:|---:|",
    ])
    q_values = sorted({int(row["n_contour_points"]) for row in all_finite})
    for q in q_values:
        vals = [float(row["kz_residual_rel"]) for row in all_finite if int(row["n_contour_points"]) == q]
        lines.append(f"| {q} | {min(vals):.6g} |" if vals else f"| {q} | not available |")

    lines.extend([
        "",
        "## By-level summary",
        "",
        "| k | baseline_mean | best_residual | best_variant_family | reaches_pass_0.1 |",
        "|---:|---:|---:|---|---|",
    ])
    for row in summary:
        lines.append(
            f"| {row['k']} | {row['baseline_residual_mean']:.6g} | {row['best_residual']:.6g} | "
            f"{row['best_variant_family']} | {row['reaches_pass_0p1']} |"
        )

    lines.extend([
        "",
        "## Plots",
        "",
        f"Matplotlib available and PNGs written: `{plots_written}`." if plots_written else
        "Matplotlib unavailable or no finite data; PNGs were skipped (CSV/MD outputs are unaffected).",
        "",
        "## Policy notes",
        "",
        "- Default screening pass/fail logic is unchanged by this audit.",
        "- Tier-2 diagnostics (including this KZ residual audit) remain nonblocking.",
        "- Strict-Virasoro mode remains the certification boundary; this audit does not touch it.",
        "- Sugawara TT diagnostics are untouched by this file.",
        "",
    ])
    (OUTPUT_DIR / "su2_kz_obstruction_audit_report.md").write_text("\n".join(lines))


def run_experiment(args: argparse.Namespace | SimpleNamespace) -> dict:
    ensure_output_dir()
    grid = _grid(args)
    rows = _run_grid(args, grid)
    summary = _summarize_by_level(rows, grid["levels"])

    # Operator-level check: reuse Stage KZ-1 connection flatness unmodified.
    flatness_ns = SimpleNamespace(
        quick=True, full=False, medium=False, seed=1234,
        finite_difference_step=FINITE_DIFFERENCE_STEP, derivative="analytic",
        omega_convention="cartan_weyl_metric_raised", ks=None,
    )
    flatness_result = run_su2_kz_connection_flatness.run_experiment(flatness_ns)
    flatness_pass = flatness_result.get("overall") == "PASS"

    label = _classify_obstruction(rows, flatness_pass)

    csv_write(OUTPUT_DIR / "su2_kz_obstruction_audit.csv", rows, MAIN_FIELDS)
    csv_write(OUTPUT_DIR / "su2_kz_obstruction_audit_by_level.csv", summary, BY_LEVEL_FIELDS)
    plots_written = _write_plots(rows)
    _write_report(rows, summary, label, flatness_result, plots_written)

    finite = [row for row in rows if np.isfinite(float(row["kz_residual_rel"]))]
    best = _best_row(rows)
    baseline = _baseline_rows(rows)
    baseline_vals = [float(row["kz_residual_rel"]) for row in baseline if np.isfinite(float(row["kz_residual_rel"]))]

    status_rows = [
        {"diagnostic": "kz_obstruction_rows", "value": len(rows), "status": "INFO"},
        {
            "diagnostic": "baseline_residual_mean",
            "value": float(np.mean(baseline_vals)) if baseline_vals else np.nan,
            "status": "INFO",
        },
        {
            "diagnostic": "best_residual",
            "value": float(best["kz_residual_rel"]) if best else np.nan,
            "status": "PASS" if best and float(best["kz_residual_rel"]) < PASS_REL else "FAIL_DIAGNOSTIC_NONBLOCKING",
        },
    ]
    print_status_table("SU(2) KZ obstruction audit", status_rows)
    print(f"Rows: {len(rows)} ({len(finite)} finite residual rows)")
    print(f"Obstruction label: {label}")
    print(f"Operator-level (Stage KZ-1) status: {flatness_result.get('overall', 'UNKNOWN')}")
    print(f"Wrote {OUTPUT_DIR / 'su2_kz_obstruction_audit.csv'}")
    print(f"Wrote {OUTPUT_DIR / 'su2_kz_obstruction_audit_by_level.csv'}")
    print(f"Wrote {OUTPUT_DIR / 'su2_kz_obstruction_audit_report.md'}")
    if plots_written:
        print(f"Wrote {OUTPUT_DIR / 'su2_kz_obstruction_audit_heatmap.png'}")
        print(f"Wrote {OUTPUT_DIR / 'su2_kz_obstruction_audit_convention_sweep.png'}")
    else:
        print("Matplotlib unavailable or no finite data: PNGs skipped (see report).")
    return {"rows": rows, "summary": summary, "status": status_rows, "obstruction_label": label}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_args(parser)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if not args.quick and not args.full:
        args.quick = True
    run_experiment(args)


if __name__ == "__main__":
    main()
