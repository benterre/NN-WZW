"""Central-pole estimator comparison for SU(2) Sugawara TT."""

from __future__ import annotations

import argparse

import numpy as np

from nnwzw_experiments.diagnostics import OUTPUT_DIR, csv_write, ensure_output_dir, print_status_table
from nnwzw_experiments.experiments import run_su2_sugawara_tt_operator_projection as tt_op
from nnwzw_experiments.jetfit import fit_laurent_coefficients
from nnwzw_experiments.jetfit_stable import fit_laurent_stable
from nnwzw_experiments.sugawara import su2_sugawara_central_charge, su2_sugawara_monomial_terms
from nnwzw_experiments.tt_offsets import get_tt_offsets

FIELDS = [
    "k",
    "N",
    "grid",
    "scale",
    "method",
    "regular_terms",
    "A4_mean",
    "A4_std",
    "A4_flat_window_mean",
    "central_rel_ratio",
    "central_rel_laurent",
    "central_rel_constrained",
    "central_rel_best",
    "offset_window_stability",
]


def _safe_float(value: object) -> float:
    try:
        return float(value)
    except Exception:
        return np.nan


def _rel(measured: complex, target: float) -> float:
    return float(abs(measured - target) / (abs(target) + 1.0e-15))


def _fit_a4(offsets: np.ndarray, vals: np.ndarray, method: str, regular_terms: int) -> complex:
    if method == "ordinary_lstsq":
        fit = fit_laurent_coefficients(offsets, vals, max_pole=4, include_regular=regular_terms)
        powers = list(fit["powers"])
        return complex(np.asarray(fit["coefficients"])[powers.index(-4)])

    params = {}
    if method == "ridge":
        params = {"lambda": 1e-10}
    elif method == "svd_truncated":
        params = {"rcond": 1e-10}

    fit2 = fit_laurent_stable(
        offsets,
        vals,
        max_pole=4,
        include_regular=regular_terms,
        method=method,
        method_parameters=params,
    )
    return fit2.get_coefficient(-4)


def _central_row(k: int, N: int, grid: str, scale: float, method: str, regular_terms: int) -> dict:
    offsets = np.array(get_tt_offsets(grid) * float(scale), dtype=complex)
    locations = tt_op._locations(offsets)
    local_locations = tt_op._local_locations(offsets)

    cov = tt_op._covariance(locations, N, 4096, 1234, k, "corrected")
    local_cov = tt_op._covariance(local_locations, N, 4096, 1234, k, "corrected")
    coeffs = tt_op._primitive_singular_coefficients(local_cov, local_locations)

    t_terms = su2_sugawara_monomial_terms(k, control="none")
    vals = np.array([
        tt_op._operator_correlator([t_terms, t_terms], (z_idx, 0), locations, coeffs, cov, allow_same_point=False)
        for z_idx in range(1, 1 + len(offsets))
    ], dtype=complex)

    # Ratio estimator A4(s) = s^4 <TT>
    ratio_samples = (offsets**4) * vals
    a4_mean = complex(np.mean(ratio_samples))
    a4_std = float(np.std(ratio_samples))

    # Flat-window mean from middle quantiles by |offset|
    radii = np.abs(offsets)
    order = np.argsort(radii)
    lo = len(order) // 4
    hi = len(order) - lo
    mid = order[lo:hi]
    if len(mid) == 0:
        mid = order
    a4_flat = complex(np.mean(ratio_samples[mid]))

    a4_laurent = _fit_a4(offsets, vals, method, regular_terms)
    a4_constrained = _fit_a4(offsets, vals, "virasoro_constrained", regular_terms)

    c_target = float(su2_sugawara_central_charge(k))
    c_ratio = 2.0 * a4_mean
    c_flat = 2.0 * a4_flat
    c_laurent = 2.0 * a4_laurent
    c_constrained = 2.0 * a4_constrained

    rel_ratio = _rel(c_ratio, c_target)
    rel_flat = _rel(c_flat, c_target)
    rel_laurent = _rel(c_laurent, c_target)
    rel_constrained = _rel(c_constrained, c_target)

    rel_best = float(min(rel_ratio, rel_flat, rel_laurent, rel_constrained))
    window_stability = float(abs(a4_flat - a4_mean) / (abs(a4_mean) + 1.0e-15))

    return {
        "k": k,
        "N": N,
        "grid": grid,
        "scale": float(scale),
        "method": method,
        "regular_terms": regular_terms,
        "A4_mean": a4_mean,
        "A4_std": a4_std,
        "A4_flat_window_mean": a4_flat,
        "central_rel_ratio": rel_ratio,
        "central_rel_laurent": rel_laurent,
        "central_rel_constrained": rel_constrained,
        "central_rel_best": rel_best,
        "offset_window_stability": window_stability,
    }


def _make_plots(rows: list[dict]) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return

    ks = sorted({int(r["k"]) for r in rows})
    scales = sorted({float(r["scale"]) for r in rows})

    fig, axes = plt.subplots(len(ks), 1, figsize=(9, 4.2 * len(ks)), sharex=True)
    if len(ks) == 1:
        axes = [axes]

    for ax, k in zip(axes, ks):
        for scale in scales:
            sub = sorted([r for r in rows if int(r["k"]) == k and float(r["scale"]) == scale], key=lambda r: int(r["N"]))
            if not sub:
                continue
            Ns = [int(r["N"]) for r in sub]
            ax.plot(Ns, [float(r["central_rel_ratio"]) for r in sub], marker="o", label=f"ratio scale={scale:.2f}")
            ax.plot(Ns, [float(r["central_rel_laurent"]) for r in sub], marker="s", linestyle="--", label=f"laurent scale={scale:.2f}")
            ax.plot(Ns, [float(r["central_rel_constrained"]) for r in sub], marker="^", linestyle=":", label=f"constrained scale={scale:.2f}")
        ax.axhline(0.10, color="red", linestyle="--", linewidth=1.0)
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_ylabel(f"central_rel (k={k})")
        ax.legend(loc="best", fontsize=7, ncol=2)

    axes[-1].set_xlabel("N")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "su2_tt_central_estimators_by_N.png", dpi=140)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 5))
    for k in ks:
        sub = [r for r in rows if int(r["k"]) == k]
        scale_to_vals = {}
        for scale in scales:
            vals = [float(r["central_rel_ratio"]) for r in sub if float(r["scale"]) == scale]
            if vals:
                scale_to_vals[scale] = float(np.median(vals))
        if not scale_to_vals:
            continue
        xs = sorted(scale_to_vals.keys())
        ys = [scale_to_vals[x] for x in xs]
        ax.plot(xs, ys, marker="o", label=f"k={k}")
    ax.axhline(0.10, color="red", linestyle="--", linewidth=1.0)
    ax.set_yscale("log")
    ax.set_xlabel("offset scale")
    ax.set_ylabel("median central_rel_ratio")
    ax.set_title("A4 flat-window/ratio stability by scale")
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "su2_tt_A4_flat_window.png", dpi=140)
    plt.close(fig)


def _write_report(rows: list[dict]) -> None:
    # Estimator spread across the same (k, N, scale, method) row.
    spreads: list[float] = []
    ratio_better = 0
    for r in rows:
        rel_ratio = float(r["central_rel_ratio"])
        rel_l = float(r["central_rel_laurent"])
        rel_c = float(r["central_rel_constrained"])
        vals = [rel_ratio, rel_l, rel_c]
        vals = [v for v in vals if np.isfinite(v)]
        if vals:
            spreads.append(max(vals) - min(vals))
        if np.isfinite(rel_ratio) and np.isfinite(rel_l) and np.isfinite(rel_c) and rel_ratio < min(rel_l, rel_c) - 1.0e-9:
            ratio_better += 1

    median_spread = float(np.median(spreads)) if spreads else np.nan
    estimators_equal = np.isfinite(median_spread) and median_spread < 1.0e-8

    # Stable window criterion: a scale where best central_rel < 0.10 for all k,N rows.
    scales = sorted({float(r["scale"]) for r in rows})
    stable_scales: list[float] = []
    for scale in scales:
        vals = [float(r["central_rel_best"]) for r in rows if float(r["scale"]) == scale and np.isfinite(float(r["central_rel_best"]))]
        if vals and all(v < 0.10 for v in vals):
            stable_scales.append(scale)
    has_stable_sub10_window = len(stable_scales) > 0

    if estimators_equal and not has_stable_sub10_window:
        attribution = "finite-regulator/covariance bias"
    elif ratio_better > max(1, len(rows) // 4):
        attribution = "fit artifact"
    else:
        attribution = "mixed fit + finite-regulator bias"

    # Plateau at baseline window (scale ~1.0) where prior runs reported ~0.13-0.16.
    baseline_rows = [r for r in rows if abs(float(r["scale"]) - 1.0) < 1.0e-12]
    baseline_vals = [float(r["central_rel_best"]) for r in baseline_rows if np.isfinite(float(r["central_rel_best"]))]
    plateau = bool(baseline_vals) and all(0.10 <= v <= 0.20 for v in baseline_vals)

    lines = [
        "# SU(2) TT central estimator audit",
        "",
        "## Direct answers",
        "",
        f"- Do all central estimators plateau at 0.13-0.16? {'YES' if plateau else 'NO'}",
        f"- Does the ratio/flat-window estimator beat Laurent fitting? {'YES' if ratio_better > 0 else 'NO'}",
        f"- Is there a stable offset window with central_rel < 0.10? {'YES' if has_stable_sub10_window else 'NO'}",
        f"- Is central error a fit artifact or a finite-regulator/covariance bias? {attribution}",
        f"- Estimator median spread (ratio/laurent/constrained): {median_spread:.3e}",
        "",
        "## Table",
        "",
        "| k | N | scale | method | rel_ratio | rel_laurent | rel_constrained | rel_best | window_stability |",
        "|---:|---:|---:|---|---:|---:|---:|---:|---:|",
    ]

    for r in sorted(rows, key=lambda x: (int(x["k"]), float(x["scale"]), int(x["N"]), str(x["method"]))):
        lines.append(
            f"| {r['k']} | {r['N']} | {float(r['scale']):.2f} | {r['method']} | "
            f"{float(r['central_rel_ratio']):.6g} | {float(r['central_rel_laurent']):.6g} | "
            f"{float(r['central_rel_constrained']):.6g} | {float(r['central_rel_best']):.6g} | {float(r['offset_window_stability']):.6g} |"
        )

    (OUTPUT_DIR / "su2_tt_central_estimator_audit_report.md").write_text("\n".join(lines))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--N", nargs="+", type=int, default=[512, 1024, 2048])
    parser.add_argument("--ks", nargs="+", type=int, default=[1, 2])
    parser.add_argument("--grid", type=str, default="six_default")
    parser.add_argument("--methods", nargs="+", default=["ordinary_lstsq", "virasoro_constrained"])
    parser.add_argument("--regular-terms", type=int, default=0)
    parser.add_argument("--offset-scales", nargs="+", type=float, default=[0.5, 0.75, 1.0, 1.25, 1.5])
    return parser


def main() -> None:
    args = build_parser().parse_args()
    ensure_output_dir()

    rows: list[dict] = []
    for method in args.methods:
        for scale in args.offset_scales:
            for k in args.ks:
                for N in args.N:
                    rows.append(_central_row(int(k), int(N), str(args.grid), float(scale), str(method), int(args.regular_terms)))

    csv_write(OUTPUT_DIR / "su2_tt_central_estimator_audit.csv", rows, FIELDS)
    _make_plots(rows)
    _write_report(rows)

    best_under = sum(1 for r in rows if float(r["central_rel_best"]) < 0.10)
    print_status_table("SU(2) TT central estimator audit", [
        {"diagnostic": "rows", "value": len(rows), "status": "COMPLETE"},
        {"diagnostic": "rows_with_rel_best_lt_0p10", "value": best_under, "status": "COMPLETE" if best_under > 0 else "BLOCKED"},
    ])

    print(f"Wrote {OUTPUT_DIR / 'su2_tt_central_estimator_audit.csv'}")
    print(f"Wrote {OUTPUT_DIR / 'su2_tt_central_estimator_audit_report.md'}")
    print(f"Wrote {OUTPUT_DIR / 'su2_tt_central_estimators_by_N.png'}")
    print(f"Wrote {OUTPUT_DIR / 'su2_tt_A4_flat_window.png'}")


if __name__ == "__main__":
    main()
