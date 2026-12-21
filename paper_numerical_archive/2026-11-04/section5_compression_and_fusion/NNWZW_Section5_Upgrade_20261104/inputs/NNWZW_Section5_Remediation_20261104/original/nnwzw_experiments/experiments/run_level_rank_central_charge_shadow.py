"""B2: level-rank central-charge shadow for SU(2)_3 and SU(3)_2.

Reports exact Sugawara central charges and, where a stress-tensor readout is
available, a numerical extraction from ``<T(z)T(w)> ~ (c/2)/(z-w)^4``.

- SU(2)_3: exact Sugawara reference + numerical current-bilinear extraction
  (approximate; omits the Wakimoto boson background-charge improvement term).
- SU(3)_2: exact Sugawara reference only; numerical extraction is reported as
  ``SKIPPED_NO_FULL_SUGAWARA_READOUT`` (no full SU(3) Sugawara stress tensor is
  implemented in the suite, and no fake neural data is invented).

Complement target: ``c(SU(2)_3) + c(SU(3)_2) = 2*3 - 1 = 5``.
"""

from __future__ import annotations

import argparse
from types import SimpleNamespace

import numpy as np

from nnwzw_experiments.central_charge import (
    extract_su2_central_charge_numerical,
    su_central_charge,
)
from nnwzw_experiments.diagnostics import (
    OUTPUT_DIR,
    add_common_args,
    csv_write,
    ensure_output_dir,
    print_status_table,
)

DETAIL_FIELDS = [
    "algebra",
    "N",
    "k",
    "c_exact",
    "c_extracted",
    "extraction_mode",
    "abs_error",
    "rel_error",
    "status",
    "notes",
]

COMPLEMENT_FIELDS = [
    "pair",
    "c_su2_3",
    "c_su3_2",
    "sum_c",
    "target_sum",
    "abs_error",
    "status",
]

EXTRACT_PASS_REL = 0.10
EXTRACT_WARN_REL = 0.30
COMPLEMENT_TOL = 0.05
SU3_EXTRACTION_STATUS = "SKIPPED_NO_FULL_SUGAWARA_READOUT"


def run_experiment(args: argparse.Namespace | SimpleNamespace) -> dict:
    ensure_output_dir()
    n_samples = 400000 if (getattr(args, "medium", False) or getattr(args, "full", False)) else 200000

    # SU(2)_3 exact reference + numerical extraction.
    su2 = extract_su2_central_charge_numerical(k=3, n_samples=n_samples, seed=getattr(args, "seed", 1234))
    su2_status = (
        "PASS" if su2["rel_error"] < EXTRACT_PASS_REL
        else ("WARN" if su2["rel_error"] < EXTRACT_WARN_REL else "FAIL")
    )

    # SU(3)_2 exact reference; numerical extraction skipped (no full readout).
    c_su3_exact = su_central_charge(3, 2)

    rows = [
        {
            "algebra": "SU(2)_3",
            "N": 2,
            "k": 3,
            "c_exact": su2["c_exact"],
            "c_extracted": su2["c_extracted"],
            "extraction_mode": su2["method"],
            "abs_error": su2["abs_error"],
            "rel_error": su2["rel_error"],
            "status": su2_status,
            "notes": su2["note"],
        },
        {
            "algebra": "SU(3)_2",
            "N": 3,
            "k": 2,
            "c_exact": c_su3_exact,
            "c_extracted": float("nan"),
            "extraction_mode": SU3_EXTRACTION_STATUS,
            "abs_error": float("nan"),
            "rel_error": float("nan"),
            "status": "SKIPPED",
            "notes": "no full SU(3) Sugawara stress-tensor readout; exact reference only",
        },
    ]
    csv_write(OUTPUT_DIR / "level_rank_central_charge_shadow.csv", rows, DETAIL_FIELDS)

    # Complement uses the exact reference values (the validated quantities).
    c2, c3 = su_central_charge(2, 3), su_central_charge(3, 2)
    target = 2 * 3 - 1
    comp_abs = abs((c2 + c3) - target)
    comp_status = "PASS" if comp_abs < COMPLEMENT_TOL else "FAIL"
    complement_rows = [{
        "pair": "SU(2)_3 <-> SU(3)_2",
        "c_su2_3": c2,
        "c_su3_2": c3,
        "sum_c": c2 + c3,
        "target_sum": float(target),
        "abs_error": comp_abs,
        "status": comp_status,
    }]
    csv_write(OUTPUT_DIR / "level_rank_central_charge_complement.csv", complement_rows, COMPLEMENT_FIELDS)

    # Overall: one side extracted, the other reference-only -> PARTIAL.
    overall = "PARTIAL"
    _write_report(rows, complement_rows[0], overall, su2_status)

    status = [
        {"diagnostic": "su2_3_central_charge_extraction", "value": su2["c_extracted"], "status": su2_status},
        {"diagnostic": "su3_2_central_charge_extraction", "value": SU3_EXTRACTION_STATUS, "status": "SKIPPED"},
        {"diagnostic": "central_charge_complement", "value": c2 + c3, "status": comp_status},
    ]
    print_status_table("Level-rank central-charge shadow (B)", status)
    print(f"SU(2)_3: c_exact={c2}, c_extracted={su2['c_extracted']:.4f} ({su2_status}, rel {su2['rel_error']:.3f})")
    print(f"SU(3)_2: c_exact={c3}, extraction={SU3_EXTRACTION_STATUS}")
    print(f"Complement: {c2} + {c3} = {c2 + c3} (target {target}, error {comp_abs:.1e}) -> {comp_status}")
    print(f"Overall central-charge shadow status: {overall}")
    print(f"Wrote {OUTPUT_DIR / 'level_rank_central_charge_shadow.csv'}")
    print(f"Wrote {OUTPUT_DIR / 'level_rank_central_charge_complement.csv'}")
    print(f"Wrote {OUTPUT_DIR / 'level_rank_central_charge_shadow_report.md'}")
    return {
        "rows": rows,
        "complement": complement_rows,
        "status": status,
        "overall": overall,
        "su2_status": su2_status,
        "complement_status": comp_status,
    }


def _write_report(rows, complement, overall, su2_status) -> None:
    lines = [
        "# Level-rank central-charge shadow report (B)",
        "",
        "Sugawara central charges for the `SU(2)_3 <-> SU(3)_2` level-rank pair.",
        "",
        "```text",
        "c(SU(N)_k) = k (N^2 - 1) / (k + N)",
        "c(SU(2)_3) = 9/5  = 1.8",
        "c(SU(3)_2) = 16/5 = 3.2",
        "c(SU(2)_3) + c(SU(3)_2) = 5 = 2*3 - 1",
        "```",
        "",
        "## Per-algebra central charge",
        "",
        "| algebra | c_exact | c_extracted | extraction_mode | rel_error | status |",
        "|---|---:|---:|---|---:|---|",
    ]
    for r in rows:
        c_ext = "nan" if r["c_extracted"] != r["c_extracted"] else f"{r['c_extracted']:.4f}"
        rel = "nan" if r["rel_error"] != r["rel_error"] else f"{r['rel_error']:.3f}"
        lines.append(f"| {r['algebra']} | {r['c_exact']} | {c_ext} | {r['extraction_mode']} | {rel} | {r['status']} |")
    lines += [
        "",
        "## Complement (exact reference values)",
        "",
        f"`c(SU(2)_3) + c(SU(3)_2) = {complement['sum_c']}`, target `{complement['target_sum']}`, "
        f"abs error `{complement['abs_error']:.1e}` -> **{complement['status']}**.",
        "",
        "## Status",
        "",
        f"- SU(2)_3 numerical extraction (current-bilinear `<TT>` fit): **{su2_status}** "
        "(approximate; omits the Wakimoto boson background-charge improvement term).",
        f"- SU(3)_2 numerical extraction: **{SU3_EXTRACTION_STATUS}** (no full SU(3) Sugawara "
        "stress-tensor readout; no fake neural data invented).",
        f"- Overall central-charge shadow: **{overall}** (one side numerically extracted, the other reference-only).",
        "- The exact Sugawara complement `c(SU(2)_3)+c(SU(3)_2)=5` is the validated quantity.",
        "",
    ]
    (OUTPUT_DIR / "level_rank_central_charge_shadow_report.md").write_text("\n".join(lines))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_args(parser)
    return parser


def main() -> None:
    run_experiment(build_parser().parse_args())


if __name__ == "__main__":
    main()
