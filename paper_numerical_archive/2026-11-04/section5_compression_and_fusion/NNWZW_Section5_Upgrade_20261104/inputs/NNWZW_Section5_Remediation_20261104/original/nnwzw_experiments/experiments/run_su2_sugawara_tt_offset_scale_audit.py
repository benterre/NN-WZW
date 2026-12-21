"""Offset-scale SU(2) Sugawara TT audit with dilated offset grids."""

from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import dataclass

import numpy as np

from nnwzw_experiments.diagnostics import OUTPUT_DIR, csv_write, ensure_output_dir, print_status_table
from nnwzw_experiments.experiments import run_su2_sugawara_tt_operator_projection as tt_op
from nnwzw_experiments.tt_offsets import get_tt_offsets, grid_names

CONDITION_LIMIT = 1.0e12
NEAR_DEGENERATE_BAND = 1.0e-8
METHODS_DEFAULT = ["ordinary_lstsq", "virasoro_constrained", "ridge"]

ROW_FIELDS = [
    "seed",
    "N",
    "k",
    "grid",
    "scale",
    "method",
    "regular_terms",
    "n_offsets",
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
    "admissible",
    "overall_status",
]

CONFIG_FIELDS = [
    "grid",
    "scale",
    "method",
    "regular_terms",
    "n_offsets",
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
    "selected_best",
]

NEAR_DEG_FIELDS = [
    "spectator",
    "k",
    "N",
    "scale",
    "method",
    "abs_quadratic_target",
    "abs_simple_target",
    "q_rel",
    "s_rel",
    "near_degenerate_q",
    "near_degenerate_s",
]


@dataclass(frozen=True)
class ConfigKey:
    grid: str
    scale: float
    method: str
    regular_terms: int


def _safe_float(value: object) -> float:
    try:
        return float(value)
    except Exception:
        return np.nan


def _parse_ints(raw: list[str]) -> list[int]:
    return [int(x) for x in raw]


def _parse_floats(raw: list[str]) -> list[float]:
    return [float(x) for x in raw]


def _evaluate_point(
    seed: int,
    k: int,
    N: int,
    grid: str,
    scale: float,
    method: str,
    regular_terms: int,
    use_tail_controls: bool,
) -> tuple[dict, list[dict]]:
    offsets = np.array(get_tt_offsets(grid) * float(scale), dtype=complex)

    locations = tt_op._locations(offsets)
    local_locations = tt_op._local_locations(offsets)

    cov_corrected = tt_op._covariance(locations, N, 4096, seed, k, "corrected")
    local_cov_corrected = tt_op._covariance(local_locations, N, 4096, seed, k, "corrected")
    coeffs_corrected = tt_op._primitive_singular_coefficients(local_cov_corrected, local_locations)

    rows = tt_op._rows_for_setting(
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
    summary = tt_op._summarize(rows)[0]

    neg_controls_ok = True
    if use_tail_controls:
        cov_legacy = tt_op._covariance(locations, N, 4096, seed, k, "legacy")
        local_cov_legacy = tt_op._covariance(local_locations, N, 4096, seed, k, "legacy")
        coeffs_legacy = tt_op._primitive_singular_coefficients(local_cov_legacy, local_locations)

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
        legacy_sum = tt_op._summarize(legacy_rows)[0]
        no_norm_sum = tt_op._summarize(no_norm_rows)[0]
        neg_controls_ok = (
            str(legacy_sum.get("overall_status", "")) == "PASS_NEGATIVE_CONTROL"
            and str(no_norm_sum.get("overall_status", "")) == "PASS_NEGATIVE_CONTROL"
        )

    fit_dof = int(rows[0]["tt_degrees_of_freedom"])
    cond = _safe_float(rows[0]["tt_condition_number"])
    central = _safe_float(summary["central_charge_rel_error"])
    cubic = _safe_float(summary["cubic_abs_residual"])
    q_med = _safe_float(summary["median_quadratic_rel_error"])
    q_worst = _safe_float(summary["worst_quadratic_rel_error"])
    s_med = _safe_float(summary["median_simple_rel_error"])
    s_worst = _safe_float(summary["worst_simple_rel_error"])

    central_pass = np.isfinite(central) and np.isfinite(cubic) and central < 0.10 and cubic < 0.10
    quadratic_pass = np.isfinite(q_med) and np.isfinite(q_worst) and q_med < 0.20 and q_worst < 0.50
    simple_pass = np.isfinite(s_med) and np.isfinite(s_worst) and s_med < 0.20 and s_worst < 0.50

    admissible = bool(
        fit_dof > 0
        and np.isfinite(cond)
        and cond < CONDITION_LIMIT
        and all(np.isfinite(x) for x in [central, cubic, q_med, q_worst, s_med, s_worst])
        and neg_controls_ok
    )

    if central_pass and quadratic_pass and simple_pass and admissible:
        status = "PASS_FINITE_N_VIRASORO"
    elif fit_dof <= 0 or not np.isfinite(cond) or cond >= CONDITION_LIMIT:
        status = "BLOCKED_BY_FIT_CONDITIONING"
    elif not central_pass:
        status = "BLOCKED_BY_CENTRAL_POLE_EXTRACTION_PLATEAU"
    elif not simple_pass:
        status = "BLOCKED_BY_WORST_NEUTRAL_SPECTATOR"
    else:
        status = "BLOCKED_BY_OFFSET_SCALE_WINDOW"

    point = {
        "seed": seed,
        "N": N,
        "k": k,
        "grid": grid,
        "scale": float(scale),
        "method": method,
        "regular_terms": regular_terms,
        "n_offsets": len(offsets),
        "fit_dof": fit_dof,
        "condition_number": cond,
        "central_rel": central,
        "cubic_abs": cubic,
        "q_median": q_med,
        "q_worst": q_worst,
        "s_median": s_med,
        "s_worst": s_worst,
        "central_pass": "YES" if central_pass else "NO",
        "quadratic_pass": "YES" if quadratic_pass else "NO",
        "simple_pass": "YES" if simple_pass else "NO",
        "negative_controls_ok": "YES" if neg_controls_ok else "NO",
        "admissible": "YES" if admissible else "NO",
        "overall_status": status,
    }

    near_deg: list[dict] = []
    for row in rows:
        abs_q = _safe_float(row.get("quadratic_target_abs", np.nan))
        abs_s = _safe_float(row.get("simple_target_abs", np.nan))
        near_q = "DEGENERATE" if abs_q < tt_op.DEGENERATE_THRESHOLD else ("NEAR_DEGENERATE_DIAGNOSTIC" if abs_q < NEAR_DEGENERATE_BAND else "NO")
        near_s = "DEGENERATE" if abs_s < tt_op.DEGENERATE_THRESHOLD else ("NEAR_DEGENERATE_DIAGNOSTIC" if abs_s < NEAR_DEGENERATE_BAND else "NO")
        near_deg.append({
            "spectator": row.get("spectator", "unknown"),
            "k": k,
            "N": N,
            "scale": float(scale),
            "method": method,
            "abs_quadratic_target": abs_q,
            "abs_simple_target": abs_s,
            "q_rel": _safe_float(row.get("quadratic_rel_error", np.nan)),
            "s_rel": _safe_float(row.get("simple_rel_error", np.nan)),
            "near_degenerate_q": near_q,
            "near_degenerate_s": near_s,
        })

    return point, near_deg


def _rank_configs(rows: list[dict]) -> list[dict]:
    grouped: dict[ConfigKey, list[dict]] = defaultdict(list)
    for row in rows:
        key = ConfigKey(str(row["grid"]), float(row["scale"]), str(row["method"]), int(row["regular_terms"]))
        grouped[key].append(row)

    out: list[dict] = []
    for key, vals in grouped.items():
        cond = [_safe_float(v["condition_number"]) for v in vals]
        c = [_safe_float(v["central_rel"]) for v in vals]
        q_med = [_safe_float(v["q_median"]) for v in vals]
        q_worst = [_safe_float(v["q_worst"]) for v in vals]
        s_med = [_safe_float(v["s_median"]) for v in vals]
        s_worst = [_safe_float(v["s_worst"]) for v in vals]

        rejected = sum(1 for v in vals if str(v["admissible"]) != "YES")
        neg_ok = "YES" if all(str(v["negative_controls_ok"]) == "YES" for v in vals) else "NO"
        admissible = "YES" if rejected == 0 and neg_ok == "YES" else "NO"

        out.append({
            "grid": key.grid,
            "scale": key.scale,
            "method": key.method,
            "regular_terms": key.regular_terms,
            "n_offsets": int(vals[0]["n_offsets"]),
            "fit_dof": int(vals[0]["fit_dof"]),
            "max_condition_number": float(np.nanmax(cond)),
            "max_central_rel": float(np.nanmax(c)),
            "max_q_median": float(np.nanmax(q_med)),
            "max_q_worst": float(np.nanmax(q_worst)),
            "max_s_median": float(np.nanmax(s_med)),
            "max_s_worst": float(np.nanmax(s_worst)),
            "all_negative_controls_ok": neg_ok,
            "rejected_rows": rejected,
            "admissible_config": admissible,
            "selected_best": "NO",
        })

    out = sorted(
        out,
        key=lambda r: (
            r["admissible_config"] != "YES",
            int(r["rejected_rows"]),
            _safe_float(r["max_condition_number"]) >= CONDITION_LIMIT,
            _safe_float(r["max_central_rel"]),
            _safe_float(r["max_q_median"]),
            _safe_float(r["max_s_median"]),
            _safe_float(r["max_s_worst"]),
        ),
    )
    if out:
        out[0]["selected_best"] = "YES"
    return out


def _make_plots(rows: list[dict], config_rows: list[dict], grid: str) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return

    methods = sorted({str(r["method"]) for r in rows})
    scales = sorted({float(r["scale"]) for r in rows})
    Ns = sorted({int(r["N"]) for r in rows})
    max_n = max(Ns) if Ns else -1

    def _heat(metric: str, out_name: str, title: str, use_log: bool = False, label: str = "") -> None:
        mat = np.full((len(methods), len(scales)), np.nan)
        for i, method in enumerate(methods):
            for j, scale in enumerate(scales):
                vals = [
                    _safe_float(r[metric])
                    for r in rows
                    if str(r["method"]) == method and float(r["scale"]) == scale and int(r["N"]) == max_n
                ]
                vals = [v for v in vals if np.isfinite(v)]
                if vals:
                    mat[i, j] = float(np.nanmax(vals))

        disp = np.log10(mat) if use_log else mat
        fig, ax = plt.subplots(figsize=(10, 4.5))
        im = ax.imshow(disp, aspect="auto")
        ax.set_xticks(np.arange(len(scales)))
        ax.set_xticklabels([f"{s:.2f}" for s in scales], rotation=25, ha="right")
        ax.set_yticks(np.arange(len(methods)))
        ax.set_yticklabels(methods)
        ax.set_xlabel("offset scale")
        ax.set_ylabel("method")
        ax.set_title(title)
        cbar = fig.colorbar(im, ax=ax)
        cbar.set_label(label)
        fig.tight_layout()
        fig.savefig(OUTPUT_DIR / out_name, dpi=140)
        plt.close(fig)

    _heat("central_rel", "su2_tt_offset_scale_heatmap_central.png", f"max central_rel at N={max_n} ({grid})", False, "central_rel")
    _heat("s_worst", "su2_tt_offset_scale_heatmap_simple_worst.png", f"max s_worst at N={max_n} ({grid})", False, "s_worst")

    best = next((r for r in config_rows if str(r["selected_best"]) == "YES"), None)
    if best is None:
        return

    method = str(best["method"])
    scale_vals = sorted({float(r["scale"]) for r in rows if str(r["method"]) == method})
    n_vals = sorted({int(r["N"]) for r in rows if str(r["method"]) == method})
    cond_mat = np.full((len(n_vals), len(scale_vals)), np.nan)
    for i, n in enumerate(n_vals):
        for j, scale in enumerate(scale_vals):
            vals = [
                _safe_float(r["condition_number"])
                for r in rows
                if str(r["method"]) == method and int(r["N"]) == n and float(r["scale"]) == scale
            ]
            vals = [v for v in vals if np.isfinite(v) and v > 0.0]
            if vals:
                cond_mat[i, j] = np.log10(max(vals))

    fig, ax = plt.subplots(figsize=(10, 4.5))
    im = ax.imshow(cond_mat, aspect="auto")
    ax.set_xticks(np.arange(len(scale_vals)))
    ax.set_xticklabels([f"{s:.2f}" for s in scale_vals], rotation=25, ha="right")
    ax.set_yticks(np.arange(len(n_vals)))
    ax.set_yticklabels([str(n) for n in n_vals])
    ax.set_xlabel("offset scale")
    ax.set_ylabel("N")
    ax.set_title(f"log10(condition) for best method={method}")
    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label("log10(cond)")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "su2_tt_offset_scale_conditioning.png", dpi=140)
    plt.close(fig)


def _write_report(rows: list[dict], config_rows: list[dict], near_deg_rows: list[dict], grid: str) -> str:
    best = next((r for r in config_rows if str(r["selected_best"]) == "YES"), None)

    lines = [
        "# SU(2) Sugawara TT offset-scale audit",
        "",
        "## Scope",
        "",
        f"Grid: {grid}",
        "Main Virasoro-valid spectators only (runtime-controlled).",
        "",
        "## Configuration ranking",
        "",
        "| grid | scale | method | m | dof | max_cond | max_central | max_q_med | max_s_med | max_s_worst | neg_controls_ok | admissible |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---|---|",
    ]
    for row in config_rows:
        lines.append(
            f"| {row['grid']} | {float(row['scale']):.2f} | {row['method']} | {row['regular_terms']} | {row['fit_dof']} | "
            f"{float(row['max_condition_number']):.6g} | {float(row['max_central_rel']):.6g} | "
            f"{float(row['max_q_median']):.6g} | {float(row['max_s_median']):.6g} | {float(row['max_s_worst']):.6g} | "
            f"{row['all_negative_controls_ok']} | {row['admissible_config']} |"
        )

    has_central_basin = any(_safe_float(r["max_central_rel"]) < 0.10 for r in config_rows)
    lines.extend([
        "",
        "## Direct answers",
        "",
        f"- Is there an offset-scale basin with central_rel < 0.10? {'YES' if has_central_basin else 'NO'}",
    ])

    if best is not None:
        b_scale = float(best["scale"])
        b_method = str(best["method"])
        best_rows = [r for r in rows if str(r["method"]) == b_method and abs(float(r["scale"]) - b_scale) < 1.0e-12]

        stable = bool(best_rows) and all(_safe_float(r["central_rel"]) < 0.20 for r in best_rows)
        improves_worst = bool(best_rows) and max(_safe_float(r["s_worst"]) for r in best_rows) < 0.50
        cond_explains = any(_safe_float(r["condition_number"]) >= CONDITION_LIMIT for r in best_rows)

        neighbor = [
            r for r in rows
            if str(r["method"]) == b_method and abs(float(r["scale"]) - b_scale) <= 0.25
        ]
        high_n = [r for r in neighbor if int(r["N"]) >= 2048]
        low_n = [r for r in neighbor if int(r["N"]) <= 1024]
        high_med = float(np.nanmedian([_safe_float(r["central_rel"]) for r in high_n])) if high_n else np.nan
        low_med = float(np.nanmedian([_safe_float(r["central_rel"]) for r in low_n])) if low_n else np.nan
        high_n_helps = np.isfinite(high_med) and np.isfinite(low_med) and high_med < low_med

        lines.extend([
            f"- Is the best scale stable across N and k? {'YES' if stable else 'NO'}",
            f"- Does changing scale improve the worst spectator? {'YES' if improves_worst else 'NO'}",
            f"- Does conditioning explain the central-pole failure? {'YES' if cond_explains else 'NO'}",
            f"- Does high N help only at certain offset scales? {'YES' if high_n_helps else 'NO'}",
            f"- Best configuration: scale={b_scale:.3g}, method={b_method}",
        ])

    winner_counts: dict[str, int] = defaultdict(int)
    grouped: dict[tuple[int, int, float, str], list[dict]] = defaultdict(list)
    for row in near_deg_rows:
        key = (int(row["k"]), int(row["N"]), float(row["scale"]), str(row["method"]))
        grouped[key].append(row)
    for vals in grouped.values():
        finite = [v for v in vals if np.isfinite(_safe_float(v["s_rel"]))]
        if not finite:
            continue
        worst = max(finite, key=lambda r: _safe_float(r["s_rel"]))
        winner_counts[str(worst["spectator"])] += 1

    dominant = max(winner_counts.items(), key=lambda kv: kv[1])[0] if winner_counts else "none"
    if dominant == "generic_neutral_quadratic_combo_2":
        lines.extend([
            "",
            "## Near-degenerate spectator diagnostic",
            "",
            "| spectator | k | N | scale | method | abs_quadratic_target | abs_simple_target | q_rel | s_rel | near_degenerate_q | near_degenerate_s |",
            "|---|---:|---:|---:|---|---:|---:|---:|---:|---|---|",
        ])
        filtered = sorted(
            [r for r in near_deg_rows if str(r["spectator"]) == "generic_neutral_quadratic_combo_2"],
            key=lambda r: (str(r["method"]), int(r["k"]), int(r["N"]), float(r["scale"])),
        )
        for row in filtered:
            lines.append(
                f"| {row['spectator']} | {row['k']} | {row['N']} | {float(row['scale']):.2f} | {row['method']} | "
                f"{float(row['abs_quadratic_target']):.6g} | {float(row['abs_simple_target']):.6g} | "
                f"{float(row['q_rel']):.6g} | {float(row['s_rel']):.6g} | {row['near_degenerate_q']} | {row['near_degenerate_s']} |"
            )

    label = "BLOCKED_BY_OFFSET_SCALE_WINDOW"
    if any(str(r["overall_status"]) == "PASS_FINITE_N_VIRASORO" for r in rows):
        label = "PASS_FINITE_N_VIRASORO"
    elif all(_safe_float(r["central_rel"]) >= 0.10 for r in rows if np.isfinite(_safe_float(r["central_rel"]))):
        label = "BLOCKED_BY_CENTRAL_POLE_EXTRACTION_PLATEAU"
    elif all(_safe_float(r["s_worst"]) >= 0.50 for r in rows if np.isfinite(_safe_float(r["s_worst"]))):
        label = "BLOCKED_BY_WORST_NEUTRAL_SPECTATOR"
    elif any(_safe_float(r["condition_number"]) >= CONDITION_LIMIT or int(r["fit_dof"]) <= 0 for r in rows):
        label = "BLOCKED_BY_FIT_CONDITIONING"

    lines.extend(["", "## Final interpretation", "", label])
    (OUTPUT_DIR / "su2_tt_offset_scale_report.md").write_text("\n".join(lines))
    return label


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--N", nargs="+", required=True, help="List of widths")
    parser.add_argument("--grid", required=True, choices=grid_names())
    parser.add_argument("--scale-grid", nargs="+", required=True, help="Offset dilation factors")
    parser.add_argument("--methods", nargs="+", default=METHODS_DEFAULT)
    parser.add_argument("--regular-terms", type=int, default=0)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--ks", nargs="+", default=["1", "2"])
    parser.add_argument("--no-tail-controls", action="store_true", help="Skip negative control checks")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    ensure_output_dir()

    widths = _parse_ints(args.N)
    scales = _parse_floats(args.scale_grid)
    methods = [str(m) for m in args.methods]
    ks = _parse_ints(args.ks)
    use_tail_controls = not bool(args.no_tail_controls)

    rows: list[dict] = []
    near_deg_rows: list[dict] = []

    total = len(widths) * len(ks) * len(scales) * len(methods)
    done = 0
    checkpoint = max(1, total // 20)
    print("Running SU(2) TT offset-scale audit...")

    for N in widths:
        for k in ks:
            for scale in scales:
                for method in methods:
                    point, near_deg = _evaluate_point(
                        seed=int(args.seed),
                        k=int(k),
                        N=int(N),
                        grid=str(args.grid),
                        scale=float(scale),
                        method=str(method),
                        regular_terms=int(args.regular_terms),
                        use_tail_controls=use_tail_controls,
                    )
                    rows.append(point)
                    near_deg_rows.extend(near_deg)
                    done += 1
                    if done % checkpoint == 0 or done == total:
                        print(f"[offset-scale] progress {done}/{total} ({100.0 * done / total:.1f}%)", flush=True)

    config_rows = _rank_configs(rows)

    csv_write(OUTPUT_DIR / "su2_tt_offset_scale_audit.csv", rows, ROW_FIELDS)
    csv_write(OUTPUT_DIR / "su2_tt_offset_scale_by_config.csv", config_rows, CONFIG_FIELDS)
    csv_write(OUTPUT_DIR / "su2_tt_offset_scale_near_degenerate.csv", near_deg_rows, NEAR_DEG_FIELDS)

    _make_plots(rows, config_rows, str(args.grid))
    label = _write_report(rows, config_rows, near_deg_rows, str(args.grid))

    n_adm = sum(1 for r in config_rows if str(r["admissible_config"]) == "YES")
    print_status_table("SU(2) TT offset-scale audit", [
        {"diagnostic": "configurations_tested", "value": len(config_rows), "status": "COMPLETE"},
        {"diagnostic": "admissible_configurations", "value": n_adm, "status": "COMPLETE" if n_adm > 0 else "BLOCKED"},
        {"diagnostic": "final_interpretation", "value": label, "status": "COMPLETE"},
    ])

    print(f"Wrote {OUTPUT_DIR / 'su2_tt_offset_scale_audit.csv'}")
    print(f"Wrote {OUTPUT_DIR / 'su2_tt_offset_scale_by_config.csv'}")
    print(f"Wrote {OUTPUT_DIR / 'su2_tt_offset_scale_report.md'}")
    print(f"Wrote {OUTPUT_DIR / 'su2_tt_offset_scale_heatmap_central.png'}")
    print(f"Wrote {OUTPUT_DIR / 'su2_tt_offset_scale_heatmap_simple_worst.png'}")
    print(f"Wrote {OUTPUT_DIR / 'su2_tt_offset_scale_conditioning.png'}")


if __name__ == "__main__":
    main()
