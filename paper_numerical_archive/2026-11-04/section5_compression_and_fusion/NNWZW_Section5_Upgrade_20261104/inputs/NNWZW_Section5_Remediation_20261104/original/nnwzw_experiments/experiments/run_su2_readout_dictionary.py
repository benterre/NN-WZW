"""Enumerate the local SU(2) weight-one readout dictionary."""

from __future__ import annotations

import argparse

from nnwzw_experiments.diagnostics import OUTPUT_DIR, csv_write, ensure_output_dir, print_status_table
from nnwzw_experiments.readout_dictionary import (
    EXPECTED_SU2_WAKIMOTO_SUPPORT,
    WRONG_WEIGHT_CONTROLS,
    enumerate_su2_weight_one_dictionary,
)


FIELDS = ["monomial_id", "expression", "weight", "normal_ordered", "uses_derivative", "status"]


def run_experiment(args: argparse.Namespace | None = None) -> dict:
    del args
    ensure_output_dir()
    dictionary = enumerate_su2_weight_one_dictionary()
    expressions = {item.expression for item in dictionary}
    rows = []
    for item in dictionary:
        status = "PASS" if item.weight == 1 else "FAIL"
        rows.append({
            "monomial_id": item.monomial_id,
            "expression": item.expression,
            "weight": item.weight,
            "normal_ordered": item.normal_ordered,
            "uses_derivative": item.uses_derivative,
            "status": status,
        })
    missing = sorted(EXPECTED_SU2_WAKIMOTO_SUPPORT - expressions)
    wrong_included = sorted(expr for expr in WRONG_WEIGHT_CONTROLS if expr in expressions)
    dict_status = "PASS" if not missing and not wrong_included else "FAIL"
    csv_write(OUTPUT_DIR / "su2_readout_dictionary.csv", rows, FIELDS)
    _write_report(rows, missing, wrong_included, dict_status)
    status = [
        {"diagnostic": "su2_weight_one_dictionary", "value": len(rows), "status": dict_status},
        {"diagnostic": "expected_support_missing_count", "value": float(len(missing)), "status": "PASS" if not missing else "FAIL"},
        {"diagnostic": "wrong_weight_controls_included", "value": float(len(wrong_included)), "status": "PASS" if not wrong_included else "FAIL"},
    ]
    print_status_table("SU(2) readout dictionary", status)
    print(f"Wrote {OUTPUT_DIR / 'su2_readout_dictionary.csv'}")
    print(f"Wrote {OUTPUT_DIR / 'su2_readout_dictionary_report.md'}")
    return {"rows": rows, "status": status}


def _write_report(rows: list[dict], missing: list[str], wrong_included: list[str], dict_status: str) -> None:
    lines = [
        "# SU(2) readout dictionary report",
        "",
        f"Weight-one readouts found: `{len(rows)}`.",
        f"Dictionary status: **{dict_status}**.",
        "",
        "## Expected Wakimoto Support",
        "",
        f"Missing expected monomials: `{missing}`.",
        "",
        "## Wrong-Weight Controls",
        "",
        f"Wrong-weight controls included: `{wrong_included}`.",
        "",
        "| monomial_id | expression | weight | normal_ordered | uses_derivative |",
        "|---|---|---:|---|---|",
    ]
    for row in rows:
        lines.append(
            f"| {row['monomial_id']} | `{row['expression']}` | {row['weight']} | "
            f"{row['normal_ordered']} | {row['uses_derivative']} |"
        )
    lines.append("")
    (OUTPUT_DIR / "su2_readout_dictionary_report.md").write_text("\n".join(lines))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true", help="Accepted for command symmetry; enumeration is deterministic.")
    return parser


def main() -> None:
    run_experiment(build_parser().parse_args())


if __name__ == "__main__":
    main()
