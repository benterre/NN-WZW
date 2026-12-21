"""Neutral-basis audit for SU(2) Sugawara TT operator-pole residuals."""

from __future__ import annotations

import argparse
from collections import defaultdict

import numpy as np

from nnwzw_experiments.diagnostics import OUTPUT_DIR, csv_write, ensure_output_dir, print_status_table
from nnwzw_experiments.experiments import run_su2_sugawara_tt_operator_projection as tt_op
from nnwzw_experiments.tt_offsets import get_tt_offsets

EPS = 1.0e-12
NEAR_DEGENERATE_BAND = 1.0e-8

FIELDS = [
    "k",
    "N",
    "grid",
    "method",
    "regular_terms",
    "gram_condition_number",
    "gram_rank",
    "raw_q_median",
    "raw_q_worst",
    "raw_s_median",
    "raw_s_worst",
    "basis_inv_q",
    "basis_inv_s",
    "worst_spectator",
    "worst_target_abs",
    "near_degenerate_flag",
    "status_raw",
    "status_basis_invariant",
]


def _safe_float(value: object) -> float:
    try:
        return float(value)
    except Exception:
        return np.nan


def _rel(measured: complex, target: complex) -> float:
    denom = abs(target)
    if denom < 1.0e-14:
        return float(abs(measured - target))
    return float(abs(measured - target) / denom)


def _status(q: float, s: float) -> str:
    if np.isfinite(q) and np.isfinite(s) and q < 0.50 and s < 0.50:
        return "PASS"
    if np.isfinite(q) and np.isfinite(s) and q < 0.75 and s < 0.75:
        return "WARN"
    return "FAIL"


def _gram_and_residuals(
    k: int,
    N: int,
    grid: str,
    method: str,
    regular_terms: int,
    pinv_rcond: float,
) -> dict:
    offsets = np.array(get_tt_offsets(grid), dtype=complex)
    locations = tt_op._locations(offsets)
    local_locations = tt_op._local_locations(offsets)

    cov = tt_op._covariance(locations, N, 4096, 1234, k, "corrected")
    local_cov = tt_op._covariance(local_locations, N, 4096, 1234, k, "corrected")
    coeffs = tt_op._primitive_singular_coefficients(local_cov, local_locations)

    rows = tt_op._rows_for_setting(
        seed=1234,
        N=N,
        k=k,
        mode="corrected",
        control="none",
        offsets=offsets,
        tt_offset_grid=grid,
        jetfit_method=method,
        regular_terms=regular_terms,
        locations=locations,
        raw_covariance=cov,
        primitive_coeffs=coeffs,
        simple_target_method="finite_difference",
        include_diagnostic_rows=False,
    )
    summary = tt_op._summarize(rows)[0]

    basis = [s for s in tt_op._spectator_basis(k, "none") if s.include_in_main]
    n = len(basis)
    gram = np.zeros((n, n), dtype=complex)
    for i, spec_i in enumerate(basis):
        idx_i = tt_op._spectator_index(i, offsets)
        for j, spec_j in enumerate(basis):
            idx_j = tt_op._spectator_index(j, offsets)
            gram[i, j] = tt_op._operator_correlator(
                [spec_i.terms, spec_j.terms],
                (idx_i, idx_j),
                locations,
                coeffs,
                cov,
                allow_same_point=False,
            )

    gram = 0.5 * (gram + gram.conj().T)
    svals = np.linalg.svd(gram, compute_uv=False)
    gram_rank = int(np.sum(svals > (svals[0] * pinv_rcond if svals.size > 0 else 0.0)))
    gram_cond = np.inf
    if svals.size > 0 and svals[-1] > 0:
        gram_cond = float(svals[0] / svals[-1])

    gram_inv = np.linalg.pinv(gram, rcond=pinv_rcond)

    r2 = np.array([complex(r["quadratic_measured"]) - complex(r["quadratic_target"]) for r in rows], dtype=complex)
    t2 = np.array([complex(r["quadratic_target"]) for r in rows], dtype=complex)
    r1 = np.array([complex(r["simple_measured"]) - complex(r["simple_target"]) for r in rows], dtype=complex)
    t1 = np.array([complex(r["simple_target"]) for r in rows], dtype=complex)

    num2 = float(np.sqrt(max(np.real(np.vdot(r2, gram_inv @ r2)), 0.0)))
    den2 = float(np.sqrt(max(np.real(np.vdot(t2, gram_inv @ t2)), 0.0))) + EPS
    num1 = float(np.sqrt(max(np.real(np.vdot(r1, gram_inv @ r1)), 0.0)))
    den1 = float(np.sqrt(max(np.real(np.vdot(t1, gram_inv @ t1)), 0.0))) + EPS

    basis_inv_q = num2 / den2
    basis_inv_s = num1 / den1

    worst = None
    worst_val = -np.inf
    for r in rows:
        sval = _safe_float(r.get("simple_rel_error", np.nan))
        if np.isfinite(sval) and sval > worst_val:
            worst = r
            worst_val = sval

    worst_name = str(worst.get("spectator", "unknown")) if worst is not None else "unknown"
    worst_target_abs = _safe_float(worst.get("simple_target_abs", np.nan)) if worst is not None else np.nan
    near_flag = "NO"
    if np.isfinite(worst_target_abs) and worst_target_abs < tt_op.DEGENERATE_THRESHOLD:
        near_flag = "DEGENERATE"
    elif np.isfinite(worst_target_abs) and worst_target_abs < NEAR_DEGENERATE_BAND:
        near_flag = "NEAR_DEGENERATE_DIAGNOSTIC"

    row = {
        "k": k,
        "N": N,
        "grid": grid,
        "method": method,
        "regular_terms": regular_terms,
        "gram_condition_number": gram_cond,
        "gram_rank": gram_rank,
        "raw_q_median": _safe_float(summary.get("median_quadratic_rel_error", np.nan)),
        "raw_q_worst": _safe_float(summary.get("worst_quadratic_rel_error", np.nan)),
        "raw_s_median": _safe_float(summary.get("median_simple_rel_error", np.nan)),
        "raw_s_worst": _safe_float(summary.get("worst_simple_rel_error", np.nan)),
        "basis_inv_q": basis_inv_q,
        "basis_inv_s": basis_inv_s,
        "worst_spectator": worst_name,
        "worst_target_abs": worst_target_abs,
        "near_degenerate_flag": near_flag,
        "status_raw": _status(
            _safe_float(summary.get("worst_quadratic_rel_error", np.nan)),
            _safe_float(summary.get("worst_simple_rel_error", np.nan)),
        ),
        "status_basis_invariant": _status(basis_inv_q, basis_inv_s),
    }

    return {"row": row, "svals": svals}


def _make_plots(rows: list[dict], spectra: dict[tuple[str, int, int], np.ndarray]) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return

    # Residual trends
    fig, axes = plt.subplots(2, 1, figsize=(9, 8), sharex=True)
    methods = sorted({str(r["method"]) for r in rows})
    ks = sorted({int(r["k"]) for r in rows})
    for method in methods:
        for k in ks:
            sub = sorted([r for r in rows if str(r["method"]) == method and int(r["k"]) == k], key=lambda r: int(r["N"]))
            if not sub:
                continue
            Ns = [int(r["N"]) for r in sub]
            axes[0].plot(Ns, [float(r["raw_s_worst"]) for r in sub], marker="o", label=f"raw s_worst {method} k={k}")
            axes[0].plot(Ns, [float(r["basis_inv_s"]) for r in sub], marker="s", linestyle="--", label=f"inv s {method} k={k}")
            axes[1].plot(Ns, [float(r["raw_q_worst"]) for r in sub], marker="o", label=f"raw q_worst {method} k={k}")
            axes[1].plot(Ns, [float(r["basis_inv_q"]) for r in sub], marker="s", linestyle="--", label=f"inv q {method} k={k}")

    axes[0].axhline(0.50, color="red", linestyle=":", linewidth=1.0)
    axes[1].axhline(0.50, color="red", linestyle=":", linewidth=1.0)
    axes[0].set_yscale("log")
    axes[1].set_yscale("log")
    axes[0].set_xscale("log", base=2)
    axes[1].set_xscale("log", base=2)
    axes[0].set_ylabel("simple residual")
    axes[1].set_ylabel("quadratic residual")
    axes[1].set_xlabel("N")
    axes[0].legend(loc="best", ncol=2, fontsize=8)
    axes[1].legend(loc="best", ncol=2, fontsize=8)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "su2_tt_neutral_basis_residuals.png", dpi=140)
    plt.close(fig)

    # Gram spectrum
    fig, ax = plt.subplots(figsize=(9, 6))
    for key, svals in spectra.items():
        method, k, N = key
        if svals.size == 0:
            continue
        x = np.arange(1, len(svals) + 1)
        ax.plot(x, svals, marker="o", label=f"{method} k={k} N={N}")
    ax.set_yscale("log")
    ax.set_xlabel("singular value index")
    ax.set_ylabel("sigma")
    ax.set_title("Neutral-sector Gram spectra")
    ax.legend(loc="best", fontsize=8)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "su2_tt_neutral_basis_gram_spectrum.png", dpi=140)
    plt.close(fig)


def _write_report(rows: list[dict]) -> None:
    artifact_rows = [
        r for r in rows
        if str(r["status_raw"]) == "FAIL" and str(r["status_basis_invariant"]) in {"PASS", "WARN"}
    ]
    basis_artifact = len(artifact_rows) > 0

    combo2_rows = [r for r in rows if str(r["worst_spectator"]) == "generic_neutral_quadratic_combo_2"]
    combo2_near = any(str(r["near_degenerate_flag"]) in {"DEGENERATE", "NEAR_DEGENERATE_DIAGNOSTIC"} for r in combo2_rows)

    gram_cond_vals = [float(r["gram_condition_number"]) for r in rows if np.isfinite(float(r["gram_condition_number"]))]
    gram_cond_text = "nan"
    if gram_cond_vals:
        gram_cond_text = f"min={min(gram_cond_vals):.6g}, max={max(gram_cond_vals):.6g}"

    recommend = "use both"
    if basis_artifact:
        recommend = "keep raw worst as strict gate, add basis-invariant residual as required diagnostic guard"

    lines = [
        "# SU(2) TT neutral basis audit",
        "",
        "## Direct answers",
        "",
        f"- Is the worst neutral spectator a basis-conditioning artifact? {'YES' if basis_artifact else 'NO'}",
        f"- Does the basis-invariant residual pass while the raw worst fails? {'YES' if basis_artifact else 'NO'}",
        f"- Is generic_neutral_quadratic_combo_2 near-degenerate? {'YES' if combo2_near else 'NO'}",
        f"- What is the Gram condition number? {gram_cond_text}",
        f"- Should the decisive gate use raw worst, basis-invariant residual, or both? {recommend}",
        "",
        "## Table",
        "",
        "| k | N | method | gram_cond | rank | raw_q_worst | raw_s_worst | inv_q | inv_s | worst_spectator | near_flag | raw_status | inv_status |",
        "|---:|---:|---|---:|---:|---:|---:|---:|---:|---|---|---|---|",
    ]

    for row in sorted(rows, key=lambda r: (str(r["method"]), int(r["k"]), int(r["N"]))):
        lines.append(
            f"| {row['k']} | {row['N']} | {row['method']} | {float(row['gram_condition_number']):.6g} | {int(row['gram_rank'])} | "
            f"{float(row['raw_q_worst']):.6g} | {float(row['raw_s_worst']):.6g} | {float(row['basis_inv_q']):.6g} | {float(row['basis_inv_s']):.6g} | "
            f"{row['worst_spectator']} | {row['near_degenerate_flag']} | {row['status_raw']} | {row['status_basis_invariant']} |"
        )

    (OUTPUT_DIR / "su2_tt_neutral_basis_audit_report.md").write_text("\n".join(lines))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--N", nargs="+", type=int, default=[512, 1024, 2048])
    parser.add_argument("--ks", nargs="+", type=int, default=[1, 2])
    parser.add_argument("--grid", type=str, default="six_default")
    parser.add_argument("--methods", nargs="+", default=["ordinary_lstsq", "virasoro_constrained", "ridge"])
    parser.add_argument("--regular-terms", type=int, default=0)
    parser.add_argument("--pinv-rcond", type=float, default=1.0e-10)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    ensure_output_dir()

    rows: list[dict] = []
    spectra: dict[tuple[str, int, int], np.ndarray] = {}

    for method in args.methods:
        for k in args.ks:
            for N in args.N:
                out = _gram_and_residuals(k, N, args.grid, method, int(args.regular_terms), float(args.pinv_rcond))
                rows.append(out["row"])
                spectra[(method, int(k), int(N))] = out["svals"]

    csv_write(OUTPUT_DIR / "su2_tt_neutral_basis_audit.csv", rows, FIELDS)
    _make_plots(rows, spectra)
    _write_report(rows)

    basis_pass = sum(1 for r in rows if str(r["status_basis_invariant"]) == "PASS")
    raw_pass = sum(1 for r in rows if str(r["status_raw"]) == "PASS")
    print_status_table("SU(2) TT neutral basis audit", [
        {"diagnostic": "rows", "value": len(rows), "status": "COMPLETE"},
        {"diagnostic": "raw_pass_rows", "value": raw_pass, "status": "COMPLETE" if raw_pass > 0 else "BLOCKED"},
        {"diagnostic": "basis_inv_pass_rows", "value": basis_pass, "status": "COMPLETE" if basis_pass > 0 else "BLOCKED"},
    ])

    print(f"Wrote {OUTPUT_DIR / 'su2_tt_neutral_basis_audit.csv'}")
    print(f"Wrote {OUTPUT_DIR / 'su2_tt_neutral_basis_audit_report.md'}")
    print(f"Wrote {OUTPUT_DIR / 'su2_tt_neutral_basis_residuals.png'}")
    print(f"Wrote {OUTPUT_DIR / 'su2_tt_neutral_basis_gram_spectrum.png'}")


if __name__ == "__main__":
    main()
