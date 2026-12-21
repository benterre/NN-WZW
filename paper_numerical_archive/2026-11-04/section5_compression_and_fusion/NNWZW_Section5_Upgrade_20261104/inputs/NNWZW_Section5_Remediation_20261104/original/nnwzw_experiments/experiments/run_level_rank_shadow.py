"""Level-rank shadow diagnostic: U(2)_3 <-> U(3)_2 (SU shadow SU(2)_3 <-> SU(3)_2).

A first, representation-theoretic shadow of level-rank duality. It checks:

1. the exact Young-diagram transpose bijection and ``U(N)_K`` quantum dimensions
   under transpose;
2. the ``SU`` central-charge complement ``c(SU(2)_3) + c(SU(3)_2) = 5``;
3. (optional) a neural central-charge extraction, skipped when no shared
   extraction utility exists.

It is not a full neural proof of level-rank duality.
"""

from __future__ import annotations

import argparse
from types import SimpleNamespace

from nnwzw_experiments.diagnostics import (
    OUTPUT_DIR,
    add_common_args,
    csv_write,
    ensure_output_dir,
    print_status_table,
)
from nnwzw_experiments.level_rank import (
    partitions_in_box,
    quantum_dimension_u_level_rank,
    su_central_charge,
    transpose_partition,
)

QDIM_FIELDS = [
    "partition_u2_3",
    "partition_u3_2_transpose",
    "qdim_u2_3",
    "qdim_u3_2",
    "abs_error",
    "rel_error",
    "status",
]

CENTRAL_CHARGE_FIELDS = [
    "N",
    "k",
    "dual_N",
    "dual_k",
    "c_su_N_k",
    "c_su_dual",
    "sum_c",
    "target_sum",
    "abs_error",
    "status",
]

SUMMARY_FIELDS = [
    "test_name",
    "status",
    "max_abs_error",
    "max_rel_error",
    "notes",
]

QDIM_REL_TOL = 1.0e-10
CENTRAL_CHARGE_ABS_TOL = 1.0e-12

# No shared neural central-charge extraction utility exists in the suite.
NEURAL_EXTRACTION_STATUS = "SKIPPED_NO_SHARED_UTILITY"


def _fmt_partition(partition: tuple[int, ...]) -> str:
    return "(" + ",".join(str(p) for p in partition) + ")" if partition else "()"


def run_quantum_dimension_benchmark() -> tuple[list[dict], dict]:
    box_n, box_k = 2, 3
    partitions = partitions_in_box(box_n, box_k)
    dual_partitions = partitions_in_box(box_k, box_n)
    transposed = [transpose_partition(p) for p in partitions]
    bijection_ok = sorted(transposed) == sorted(dual_partitions) and len(set(transposed)) == len(transposed)

    rows = []
    max_abs = 0.0
    max_rel = 0.0
    for p in partitions:
        pt = transpose_partition(p)
        d1 = quantum_dimension_u_level_rank(p, 2, 3)
        d2 = quantum_dimension_u_level_rank(pt, 3, 2)
        abs_err = abs(d1 - d2)
        rel_err = abs_err / max(abs(d1), 1.0e-30)
        max_abs = max(max_abs, abs_err)
        max_rel = max(max_rel, rel_err)
        rows.append({
            "partition_u2_3": _fmt_partition(p),
            "partition_u3_2_transpose": _fmt_partition(pt),
            "qdim_u2_3": d1,
            "qdim_u3_2": d2,
            "abs_error": abs_err,
            "rel_error": rel_err,
            "status": "PASS" if rel_err < QDIM_REL_TOL else "FAIL",
        })
    overall = "PASS" if (bijection_ok and max_rel < QDIM_REL_TOL) else "FAIL"
    info = {
        "n_partitions": len(partitions),
        "bijection_ok": bijection_ok,
        "max_abs_error": max_abs,
        "max_rel_error": max_rel,
        "overall": overall,
    }
    return rows, info


def run_central_charge_benchmark() -> tuple[list[dict], dict]:
    N, k = 2, 3
    dual_N, dual_k = 3, 2
    c1 = su_central_charge(N, k)
    c2 = su_central_charge(dual_N, dual_k)
    target = N * k - 1  # = K*N - 1 = 5 for (2,3)
    abs_err = abs((c1 + c2) - target)
    status = "PASS" if abs_err < CENTRAL_CHARGE_ABS_TOL else "FAIL"
    rows = [{
        "N": N,
        "k": k,
        "dual_N": dual_N,
        "dual_k": dual_k,
        "c_su_N_k": c1,
        "c_su_dual": c2,
        "sum_c": c1 + c2,
        "target_sum": float(target),
        "abs_error": abs_err,
        "status": status,
    }]
    info = {"c1": c1, "c2": c2, "sum": c1 + c2, "target": target, "abs_error": abs_err, "overall": status}
    return rows, info


def run_experiment(args: argparse.Namespace | SimpleNamespace) -> dict:
    ensure_output_dir()

    qdim_rows, qdim_info = run_quantum_dimension_benchmark()
    cc_rows, cc_info = run_central_charge_benchmark()

    csv_write(OUTPUT_DIR / "level_rank_u2_3_u3_2_qdims.csv", qdim_rows, QDIM_FIELDS)
    csv_write(OUTPUT_DIR / "level_rank_u2_3_u3_2_central_charge.csv", cc_rows, CENTRAL_CHARGE_FIELDS)

    # Optional Sugawara central-charge shadow (B).
    cc_shadow = None
    cc_extraction_status = NEURAL_EXTRACTION_STATUS
    cc_extraction_notes = "no shared neural central-charge extraction utility available; not invented"
    if getattr(args, "include_central_charge", False):
        from nnwzw_experiments.experiments import run_level_rank_central_charge_shadow

        print("\n=== Sugawara central-charge shadow ===")
        cc_shadow = run_level_rank_central_charge_shadow.run_experiment(args)
        cc_extraction_status = cc_shadow["overall"]
        cc_extraction_notes = (
            f"SU(2)_3 numerical extraction {cc_shadow['su2_status']}; "
            f"SU(3)_2 SKIPPED_NO_FULL_SUGAWARA_READOUT; complement {cc_shadow['complement_status']}"
        )

    summary_rows = [
        {
            "test_name": "young_transpose_quantum_dimension",
            "status": qdim_info["overall"],
            "max_abs_error": qdim_info["max_abs_error"],
            "max_rel_error": qdim_info["max_rel_error"],
            "notes": f"{qdim_info['n_partitions']} partitions in 2x3 box; transpose bijection={qdim_info['bijection_ok']}",
        },
        {
            "test_name": "su_central_charge_complement",
            "status": cc_info["overall"],
            "max_abs_error": cc_info["abs_error"],
            "max_rel_error": cc_info["abs_error"] / abs(cc_info["target"]),
            "notes": f"c(SU(2)_3)={cc_info['c1']}, c(SU(3)_2)={cc_info['c2']}, sum={cc_info['sum']}, target={cc_info['target']}",
        },
        {
            "test_name": "neural_central_charge_extraction",
            "status": cc_extraction_status,
            "max_abs_error": float("nan"),
            "max_rel_error": float("nan"),
            "notes": cc_extraction_notes,
        },
    ]
    csv_write(OUTPUT_DIR / "level_rank_shadow_summary.csv", summary_rows, SUMMARY_FIELDS)

    _write_qdim_report(qdim_rows, qdim_info, cc_info)
    _write_shadow_report(summary_rows, qdim_info, cc_info, cc_shadow)

    status = [
        {"diagnostic": "qdim_transpose_max_rel_error", "value": qdim_info["max_rel_error"], "status": qdim_info["overall"]},
        {"diagnostic": "su_central_charge_complement_error", "value": cc_info["abs_error"], "status": cc_info["overall"]},
        {"diagnostic": "neural_central_charge_extraction", "value": cc_extraction_status, "status": "INFO"},
    ]
    print_status_table("Level-rank shadow diagnostic (U(2)_3 <-> U(3)_2)", status)
    print(f"Partitions checked: {qdim_info['n_partitions']}; transpose bijection: {qdim_info['bijection_ok']}")
    print(f"Max quantum-dimension relative error: {qdim_info['max_rel_error']:.3e}")
    print(f"Central-charge complement: {cc_info['c1']} + {cc_info['c2']} = {cc_info['sum']} (target {cc_info['target']}, error {cc_info['abs_error']:.3e})")
    print(f"Central-charge extraction shadow: {cc_extraction_status}")
    print(f"Wrote {OUTPUT_DIR / 'level_rank_u2_3_u3_2_qdims.csv'}")
    print(f"Wrote {OUTPUT_DIR / 'level_rank_u2_3_u3_2_central_charge.csv'}")
    print(f"Wrote {OUTPUT_DIR / 'level_rank_shadow_summary.csv'}")
    print(f"Wrote {OUTPUT_DIR / 'level_rank_u2_3_u3_2_report.md'}")
    print(f"Wrote {OUTPUT_DIR / 'level_rank_shadow_report.md'}")
    return {"qdim": qdim_rows, "central_charge": cc_rows, "summary": summary_rows, "status": status}


def _write_qdim_report(qdim_rows, qdim_info, cc_info) -> None:
    lines = [
        "# Level-rank quantum-dimension benchmark: U(2)_3 <-> U(3)_2",
        "",
        "Exact Young-diagram transpose benchmark. Partitions in the 2x3 box map",
        "bijectively to partitions in the 3x2 box under transpose, and the",
        "`U(N)_K` quantum dimensions agree under transpose (q-hook formula,",
        "`q = exp(pi i / (N+K))`, here `N+K = 5` on both sides).",
        "",
        f"Partitions in 2x3 box: `{qdim_info['n_partitions']}`. "
        f"Transpose bijection: **{qdim_info['bijection_ok']}**. "
        f"Max relative error: `{qdim_info['max_rel_error']:.3e}` "
        f"(PASS threshold `{QDIM_REL_TOL:g}`).",
        "",
        "| partition U(2)_3 | transpose -> U(3)_2 | qdim U(2)_3 | qdim U(3)_2 | rel_error | status |",
        "|---|---|---:|---:|---:|---|",
    ]
    for r in qdim_rows:
        lines.append(
            f"| `{r['partition_u2_3']}` | `{r['partition_u3_2_transpose']}` | "
            f"{r['qdim_u2_3']:.6f} | {r['qdim_u3_2']:.6f} | {r['rel_error']:.2e} | {r['status']} |"
        )
    lines += [
        "",
        "## SU central-charge complement",
        "",
        f"`c(SU(2)_3) = {cc_info['c1']}`, `c(SU(3)_2) = {cc_info['c2']}`, "
        f"sum = `{cc_info['sum']}`, target = `2*3 - 1 = {cc_info['target']}`, "
        f"abs error = `{cc_info['abs_error']:.3e}` (PASS threshold `{CENTRAL_CHARGE_ABS_TOL:g}`).",
        "",
        "## Fusion benchmark",
        "",
        "Full fusion-ring comparison is deferred to the next diagnostic; the",
        "current test checks transpose bijection, quantum dimensions, and",
        "central-charge complement.",
        "",
    ]
    (OUTPUT_DIR / "level_rank_u2_3_u3_2_report.md").write_text("\n".join(lines))


def _write_shadow_report(summary_rows, qdim_info, cc_info, cc_shadow=None) -> None:
    lines = [
        "# Level-rank shadow diagnostic report",
        "",
        "First low-rank level-rank shadow: `U(2)_3 <-> U(3)_2`, SU architecture",
        "shadow `SU(2)_3 <-> SU(3)_2`. This is a representation-theoretic shadow,",
        "not a full neural proof of level-rank duality.",
        "",
        "| test_name | status | max_abs_error | max_rel_error | notes |",
        "|---|---|---:|---:|---|",
    ]
    for r in summary_rows:
        abs_e = "nan" if r["max_abs_error"] != r["max_abs_error"] else f"{r['max_abs_error']:.3e}"
        rel_e = "nan" if r["max_rel_error"] != r["max_rel_error"] else f"{r['max_rel_error']:.3e}"
        lines.append(f"| {r['test_name']} | {r['status']} | {abs_e} | {rel_e} | {r['notes']} |")
    lines += [
        "",
        "## Interpretation",
        "",
        "- The transpose bijection and quantum-dimension agreement are exact",
        "  representation-theoretic facts (verified to numerical precision).",
        "- The SU central-charge complement `c(SU(2)_3) + c(SU(3)_2) = 5` holds",
        "  exactly.",
    ]
    if cc_shadow is None:
        lines += [
            f"- Neural central-charge extraction: **{NEURAL_EXTRACTION_STATUS}** "
            "(run with `--include-central-charge` for the Sugawara shadow).",
        ]
    else:
        lines += [
            f"- Sugawara central-charge shadow (`--include-central-charge`): "
            f"**{cc_shadow['overall']}**. SU(2)_3 numerical extraction "
            f"`{cc_shadow['su2_status']}` (current-bilinear `<TT>` fit, approximate); "
            "SU(3)_2 numerical extraction `SKIPPED_NO_FULL_SUGAWARA_READOUT`; "
            f"exact complement `{cc_shadow['complement_status']}`.",
        ]
    lines += [
        "",
        "Future extensions may compare fusion rings, modular data, and neural",
        "primary blocks.",
        "",
    ]
    (OUTPUT_DIR / "level_rank_shadow_report.md").write_text("\n".join(lines))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_args(parser)
    parser.add_argument("--include-central-charge", action="store_true",
                        help="Also run the Sugawara central-charge shadow (B).")
    return parser


def main() -> None:
    run_experiment(build_parser().parse_args())


if __name__ == "__main__":
    main()
