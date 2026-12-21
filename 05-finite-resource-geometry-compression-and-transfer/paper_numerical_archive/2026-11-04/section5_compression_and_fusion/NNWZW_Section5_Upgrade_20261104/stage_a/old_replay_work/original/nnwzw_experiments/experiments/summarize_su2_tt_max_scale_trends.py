"""Summarize per-method high-N trends from SU(2) TT max-scale outputs."""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

from nnwzw_experiments.diagnostics import OUTPUT_DIR, ensure_output_dir

METHODS = ["ordinary_lstsq", "ridge", "virasoro_constrained", "svd_truncated"]

SUMMARY_FIELDS = [
    "method",
    "k",
    "N",
    "central_rel",
    "cubic_abs",
    "q_median",
    "q_worst",
    "s_median",
    "s_worst",
    "condition_number",
    "fit_dof",
    "overall_status",
]


def _read_csv(path: Path) -> list[dict]:
    if not path.exists():
        raise FileNotFoundError(f"missing required input: {path}")
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def _safe_float(value: object) -> float:
    try:
        return float(value)
    except Exception:
        return np.nan


def _safe_int(value: object) -> int:
    try:
        return int(float(str(value)))
    except Exception:
        return -1


def _filter_main_rows(audit_rows: list[dict], grid: str, regular_terms: int) -> list[dict]:
    out: list[dict] = []
    for row in audit_rows:
        if str(row.get("offset_grid")) != grid:
            continue
        if _safe_int(row.get("regular_terms")) != regular_terms:
            continue
        method = str(row.get("jetfit_method"))
        if method not in METHODS:
            continue
        out.append({
            "method": method,
            "k": _safe_int(row.get("k")),
            "N": _safe_int(row.get("N")),
            "central_rel": _safe_float(row.get("central_rel")),
            "cubic_abs": _safe_float(row.get("cubic_abs")),
            "q_median": _safe_float(row.get("q_median")),
            "q_worst": _safe_float(row.get("q_worst")),
            "s_median": _safe_float(row.get("s_median")),
            "s_worst": _safe_float(row.get("s_worst")),
            "condition_number": _safe_float(row.get("condition_number")),
            "fit_dof": _safe_int(row.get("fit_dof")),
            "overall_status": str(row.get("overall_status", "UNKNOWN")),
        })
    return sorted(out, key=lambda r: (r["method"], r["k"], r["N"]))


def _write_summary_csv(rows: list[dict], path: Path) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=SUMMARY_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def _is_worsening(series: list[tuple[int, float]]) -> bool:
    finite = [(n, v) for n, v in series if np.isfinite(v)]
    if len(finite) < 2:
        return False
    return finite[-1][1] > finite[0][1] + 1.0e-6


def _is_near_old_band(values: list[float], lo: float = 0.13, hi: float = 0.16) -> bool:
    finite = [v for v in values if np.isfinite(v)]
    if not finite:
        return False
    med = float(np.median(finite))
    return lo <= med <= hi


def _monotone_violations(values: list[float]) -> int:
    finite = [v for v in values if np.isfinite(v)]
    if len(finite) < 3:
        return 0
    violations = 0
    diffs = [finite[i + 1] - finite[i] for i in range(len(finite) - 1)]
    for i in range(len(diffs) - 1):
        if diffs[i] == 0.0 or diffs[i + 1] == 0.0:
            continue
        if np.sign(diffs[i]) != np.sign(diffs[i + 1]):
            violations += 1
    return violations


def _plot_central(rows: list[dict], out_path: Path) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return

    ks = sorted({int(r["k"]) for r in rows})
    if not ks:
        return

    fig, axes = plt.subplots(len(ks), 1, figsize=(8, 4.0 * len(ks)), sharex=True)
    if len(ks) == 1:
        axes = [axes]

    for ax, k in zip(axes, ks):
        for method in METHODS:
            subset = sorted([r for r in rows if int(r["k"]) == k and r["method"] == method], key=lambda r: int(r["N"]))
            if not subset:
                continue
            ax.plot(
                [int(r["N"]) for r in subset],
                [_safe_float(r["central_rel"]) for r in subset],
                marker="o",
                label=method,
            )
        ax.axhline(0.10, color="red", linestyle="--", linewidth=1.0)
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_ylabel(f"central_rel (k={k})")
        ax.legend(loc="best")

    axes[-1].set_xlabel("N")
    fig.suptitle("SU(2) TT method comparison: central residual vs N")
    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def _plot_operator(rows: list[dict], out_path: Path) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return

    ks = sorted({int(r["k"]) for r in rows})
    if not ks:
        return

    fig, axes = plt.subplots(len(ks), 1, figsize=(9, 4.0 * len(ks)), sharex=True)
    if len(ks) == 1:
        axes = [axes]

    for ax, k in zip(axes, ks):
        for method in METHODS:
            subset = sorted([r for r in rows if int(r["k"]) == k and r["method"] == method], key=lambda r: int(r["N"]))
            if not subset:
                continue
            Ns = [int(r["N"]) for r in subset]
            q = [_safe_float(r["q_worst"]) for r in subset]
            s = [_safe_float(r["s_worst"]) for r in subset]
            ax.plot(Ns, q, marker="o", label=f"{method} q_worst")
            ax.plot(Ns, s, marker="s", linestyle="--", label=f"{method} s_worst")
        ax.axhline(0.50, color="red", linestyle=":", linewidth=1.0)
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_ylabel(f"operator residual (k={k})")
        ax.legend(loc="best", ncol=2, fontsize=8)

    axes[-1].set_xlabel("N")
    fig.suptitle("SU(2) TT method comparison: operator worst residuals vs N")
    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def _build_report(
    rows: list[dict],
    by_config_rows: list[dict],
    scaling_rows: list[dict],
    spectator_rows: list[dict],
    grid: str,
    regular_terms: int,
    out_path: Path,
) -> None:
    grouped: dict[tuple[str, int], list[dict]] = defaultdict(list)
    for row in rows:
        grouped[(str(row["method"]), int(row["k"]))].append(row)

    ridge_worsens = False
    all_worsen = True

    ordinary_values: list[float] = []
    method_worsen_flags: dict[str, list[bool]] = defaultdict(list)

    for (method, k), series in grouped.items():
        ordered = sorted(series, key=lambda r: int(r["N"]))
        trend = [(int(r["N"]), _safe_float(r["central_rel"])) for r in ordered]
        worsen = _is_worsening(trend)
        method_worsen_flags[method].append(worsen)
        if method == "ridge" and worsen:
            ridge_worsens = True
        if method == "ordinary_lstsq":
            ordinary_values.extend([_safe_float(r["central_rel"]) for r in ordered])

    ordinary_near_old = _is_near_old_band(ordinary_values)

    for method in METHODS:
        flags = method_worsen_flags.get(method, [])
        if flags and not all(flags):
            all_worsen = False

    selected = [r for r in by_config_rows if str(r.get("offset_grid")) == grid and _safe_int(r.get("regular_terms")) == regular_terms and str(r.get("selected_best")) == "YES"]
    selected_method = selected[0]["jetfit_method"] if selected else "none"

    max_n = max((int(r["N"]) for r in rows), default=-1)
    at_max = [r for r in rows if int(r["N"]) == max_n]
    best_c_method = None
    best_s_method = None
    if at_max:
        best_c_method = min(at_max, key=lambda r: _safe_float(r["central_rel"]))["method"]
        best_s_method = min(at_max, key=lambda r: _safe_float(r["s_worst"]))["method"]

    scoring_artifact = selected_method not in {best_c_method, best_s_method}

    channels = ["central_rel", "q_median", "q_worst", "s_median", "s_worst"]
    violation_totals: dict[str, int] = {c: 0 for c in channels}
    for (method, k), series in grouped.items():
        ordered = sorted(series, key=lambda r: int(r["N"]))
        for channel in channels:
            violation_totals[channel] += _monotone_violations([_safe_float(r[channel]) for r in ordered])
    least_monotone = max(channels, key=lambda c: violation_totals[c]) if rows else "unknown"

    lines = [
        "# SU(2) TT max-scale method trend summary",
        "",
        "## Scope",
        "",
        f"Filtered grid={grid}, regular_terms={regular_terms}.",
        "Methods compared: ordinary_lstsq, ridge, virasoro_constrained, svd_truncated.",
        "",
        "## Direct answers",
        "",
        f"- Does ridge uniquely worsen at high N? {'NO' if all_worsen else ('YES' if ridge_worsens else 'NO')}",
        f"- Does ordinary_lstsq remain near old central_rel ~0.13-0.16? {'YES' if ordinary_near_old else 'NO'}",
        f"- Do all methods worsen together? {'YES' if all_worsen else 'NO'}",
        f"- Is selected best config a scoring artifact? {'YES' if scoring_artifact else 'NO'}",
        f"- Which residual channel is least monotone across N? {least_monotone}",
        "",
        "## Method x k trend table",
        "",
        "| method | k | N_min | N_max | central(min) | central(max) | q_worst(max) | s_worst(max) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]

    for method in METHODS:
        for k in sorted({int(r["k"]) for r in rows}):
            series = sorted([r for r in rows if r["method"] == method and int(r["k"]) == k], key=lambda r: int(r["N"]))
            if not series:
                continue
            lines.append(
                f"| {method} | {k} | {series[0]['N']} | {series[-1]['N']} | "
                f"{_safe_float(series[0]['central_rel']):.6g} | {_safe_float(series[-1]['central_rel']):.6g} | "
                f"{max(_safe_float(r['q_worst']) for r in series):.6g} | {max(_safe_float(r['s_worst']) for r in series):.6g} |"
            )

    lines.extend([
        "",
        "## Existing scaling-fit hints",
        "",
        "| method | k | central alpha | q_worst alpha | s_worst alpha |",
        "|---|---:|---:|---:|---:|",
    ])
    scale_index: dict[tuple[str, int, str], float] = {}
    for row in scaling_rows:
        if str(row.get("offset_grid")) != grid:
            continue
        if _safe_int(row.get("regular_terms")) != regular_terms:
            continue
        method = str(row.get("jetfit_method"))
        if method not in METHODS:
            continue
        k = _safe_int(row.get("k"))
        metric = str(row.get("metric"))
        scale_index[(method, k, metric)] = _safe_float(row.get("alpha"))

    ks = sorted({int(r["k"]) for r in rows})
    for method in METHODS:
        for k in ks:
            lines.append(
                f"| {method} | {k} | {scale_index.get((method, k, 'central'), np.nan):.6g} | "
                f"{scale_index.get((method, k, 'q_worst'), np.nan):.6g} | "
                f"{scale_index.get((method, k, 's_worst'), np.nan):.6g} |"
            )

    worst_by_point = defaultdict(list)
    for row in spectator_rows:
        if str(row.get("grid")) != grid:
            continue
        if _safe_int(row.get("regular_terms")) != regular_terms:
            continue
        method = str(row.get("method"))
        if method not in METHODS:
            continue
        key = (method, _safe_int(row.get("k")), _safe_int(row.get("N")))
        worst_by_point[key].append(row)

    winner_counts: dict[str, int] = defaultdict(int)
    for vals in worst_by_point.values():
        finite = [v for v in vals if np.isfinite(_safe_float(v.get("s_rel")))]
        if not finite:
            continue
        worst = max(finite, key=lambda r: _safe_float(r.get("s_rel")))
        winner_counts[str(worst.get("spectator"))] += 1

    dominant = "none"
    if winner_counts:
        dominant = max(winner_counts.items(), key=lambda kv: kv[1])[0]

    lines.extend([
        "",
        "## Spectator note",
        "",
        f"Dominant worst spectator across method/k/N points: {dominant}",
    ])

    out_path.write_text("\n".join(lines))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--grid", required=True)
    parser.add_argument("--regular-terms", type=int, required=True)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    ensure_output_dir()

    audit_path = OUTPUT_DIR / "su2_sugawara_tt_max_scale_audit.csv"
    by_config_path = OUTPUT_DIR / "su2_sugawara_tt_max_scale_audit_by_config.csv"
    scaling_path = OUTPUT_DIR / "su2_sugawara_tt_max_scale_scaling.csv"
    spectator_scaling_path = OUTPUT_DIR / "su2_sugawara_tt_max_scale_spectator_scaling.csv"

    audit_rows = _read_csv(audit_path)
    by_config_rows = _read_csv(by_config_path)
    scaling_rows = _read_csv(scaling_path)
    spectator_rows = _read_csv(spectator_scaling_path)

    filtered = _filter_main_rows(audit_rows, args.grid, int(args.regular_terms))

    summary_csv = OUTPUT_DIR / "su2_tt_method_trend_summary.csv"
    central_png = OUTPUT_DIR / "su2_tt_method_comparison_central_vs_N.png"
    operator_png = OUTPUT_DIR / "su2_tt_method_comparison_operator_vs_N.png"
    report_md = OUTPUT_DIR / "su2_tt_method_trend_report.md"

    _write_summary_csv(filtered, summary_csv)
    _plot_central(filtered, central_png)
    _plot_operator(filtered, operator_png)
    _build_report(
        filtered,
        by_config_rows,
        scaling_rows,
        spectator_rows,
        args.grid,
        int(args.regular_terms),
        report_md,
    )

    print(f"Wrote {summary_csv}")
    print(f"Wrote {central_png}")
    print(f"Wrote {operator_png}")
    print(f"Wrote {report_md}")


if __name__ == "__main__":
    main()
