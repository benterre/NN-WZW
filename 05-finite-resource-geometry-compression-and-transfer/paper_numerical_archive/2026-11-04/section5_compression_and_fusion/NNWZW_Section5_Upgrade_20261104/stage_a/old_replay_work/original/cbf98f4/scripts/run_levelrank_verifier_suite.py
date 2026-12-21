#!/usr/bin/env python3
"""Reproduce the baseline pre-discovery level-rank verifier examples.

Runs the representative certified C, odd-B/B, and resolved-B/D
correspondences through the unified ``verify_level_rank_pair`` entry point,
prints a compact per-layer gate table, and writes machine-readable JSON
summaries to ``results/pre_discovery_levelrank_verifiers/``.

No A/U-series baseline is bundled with this integration (only B, C, D
level-rank material was in scope for this branch -- see
docs/PRE_DISCOVERY_VERIFIER_INTEGRATION_AUDIT.md); that step is reported as
skipped rather than silently omitted.

Every number below is recomputed from the exact ported backends -- nothing
here reads a saved JSON as a substitute for recomputation.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from nnwzw.verifiers.levelrank import verify_level_rank_pair  # noqa: E402
from nnwzw.verifiers.result import LevelRankVerification  # noqa: E402

RESULTS_DIR = REPO_ROOT / "results" / "pre_discovery_levelrank_verifiers"

LAYERS = ("kinematic", "algebraic", "modular", "categorical", "bridge")


def _row(verification: LevelRankVerification) -> dict:
    table = verification.gate_table()
    return {"label": verification.label, **{layer: table.get(layer) for layer in LAYERS}}


def _print_table(rows: list[dict]) -> None:
    header = f"{'label':<28}" + "".join(f"{layer:>12}" for layer in LAYERS)
    print(header)
    print("-" * len(header))
    for row in rows:
        cells = []
        for layer in LAYERS:
            v = row[layer]
            cells.append(f"{'PASS' if v else ('FAIL' if v is False else '-'):>12}")
        print(f"{row['label']:<28}" + "".join(cells))


def main() -> int:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print("=== A/U-series baseline ===")
    print("SKIPPED: not in scope for this pre-discovery B/C/D integration branch.\n")

    print("=== C-type: (C_2)_3 <-> (C_3)_2 ===")
    c_result = verify_level_rank_pair(correspondence="C", n=2, k=3)
    (RESULTS_DIR / "c_type.json").write_text(json.dumps(c_result.to_dict(), indent=2) + "\n")
    print(f"passed={c_result.passed}\n")

    print("=== odd B/B: (B_2)_7 <-> (B_3)_5 ===")
    b_odd_result = verify_level_rank_pair(correspondence="B_odd", n=2, k=3)
    (RESULTS_DIR / "b_odd.json").write_text(json.dumps(b_odd_result.to_dict(), indent=2) + "\n")
    print(f"passed={b_odd_result.passed}\n")

    print("=== resolved B/D: (B_2)_6 <-> (D_3)_5 ===")
    bd_result = verify_level_rank_pair(
        correspondence="BD_resolved",
        b_rank=2,
        half_b_level=3,
        gates=("kinematic", "algebraic", "modular", "categorical", "bridge"),
    )
    (RESULTS_DIR / "bd_resolved.json").write_text(json.dumps(bd_result.to_dict(), indent=2) + "\n")
    print(f"passed={bd_result.passed}\n")

    rows = [_row(c_result), _row(b_odd_result), _row(bd_result)]
    print("=== summary ===")
    _print_table(rows)

    summary = {
        "au_baseline": "skipped (not in scope for this branch)",
        "rows": rows,
        "all_passed": all(r["categorical"] for r in rows),
    }
    (RESULTS_DIR / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"\nwrote {RESULTS_DIR}/{{summary,c_type,b_odd,bd_resolved}}.json")

    return 0 if summary["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
