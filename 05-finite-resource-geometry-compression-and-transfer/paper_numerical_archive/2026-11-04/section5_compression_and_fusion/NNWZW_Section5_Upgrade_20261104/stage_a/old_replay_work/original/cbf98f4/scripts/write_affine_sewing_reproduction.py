"""G3: run the affine-sewing reproduction in a clean process and record the result.

This is a SAME-AUTHOR reproducibility check.  It is not independent verification
and the artifact it writes says so.
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
P2E = ROOT / "level-rank-metric" / "phase2e_affine_sewing"
OUT = ROOT / "AFFINE_SEWING_REPRODUCTION.json"

TOLERANCES = {
    "su2_3_max_kz_series_residual": 1e-12,
    "su3_2_max_kz_series_residual": 1e-12,
    "monodromy_analytic_residual": 1e-12,
    "monodromy_arc_residual_1500_steps": 1e-10,
}
EXPECTED_EXPONENTS = {
    "su2_3": {"j=0": "-3/10", "j=1": "1/10"},
    "su3_2": {"3bar": "-4/15", "6": "2/15"},
}


def main():
    tmp = Path(tempfile.mkdtemp()) / "repro.json"
    env = dict(os.environ, PYTHONPATH=str(ROOT))
    t0 = time.time()
    proc = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "reproduce_affine_sewing.py"),
         "--compare", "--json", str(tmp)],
        cwd=str(ROOT), env=env, capture_output=True, text=True)
    wall = time.time() - t0
    if proc.returncode != 0 or not tmp.exists():
        raise SystemExit("reproduction failed:\n" + proc.stdout[-4000:] + proc.stderr[-4000:])
    rep = json.loads(tmp.read_text())

    verdicts = rep["verdicts"]
    # exponents
    exps_ok = all(rep[f"{s}_exponents"] == e for s, e in EXPECTED_EXPONENTS.items())
    from fractions import Fraction
    rel = {s: str(max(Fraction(v) for v in rep[f"{s}_exponents"].values())
                  - min(Fraction(v) for v in rep[f"{s}_exponents"].values()))
           for s in EXPECTED_EXPONENTS}
    # tolerance checks against the frozen artifacts
    frozen = json.loads((P2E / "AFFINE_SEWING_VERDICTS.json").read_text())
    pairing = json.loads((P2E / "level_rank_sewing.json").read_text())
    checks = []
    for side in ("su2_3", "su3_2"):
        got = rep[f"{side}_max_kz_series_residual"]
        want = frozen["max_kz_series_residual"][side]
        checks.append(dict(quantity=f"{side}_max_kz_series_residual", recomputed=got,
                           frozen=want, tolerance=TOLERANCES[f"{side}_max_kz_series_residual"],
                           within=bool(abs(got - want) <= TOLERANCES[f"{side}_max_kz_series_residual"])))
    frozen_tails = {(r["su2_channel"], r["su3_channel"]): r["series_relative_tail"]
                    for r in pairing["channel_pairs"] if r["is_expected_pair"]}
    for row in rep["pairing_channel_rows"]:
        if row["expected_pair"]:
            want = frozen_tails[(row["su2"], row["su3"])]
            checks.append(dict(quantity=f"pairing_tail_{row['su2']}_{row['su3']}",
                               recomputed=row["series_relative_tail"], frozen=want,
                               tolerance=1e-14,
                               within=bool(abs(row["series_relative_tail"] - want) <= 1e-14)))
    checks.append(dict(quantity="monodromy_analytic_residual",
                       recomputed=rep["monodromy_analytic_residual"],
                       frozen=pairing["monodromy_analytic"]["residual"],
                       tolerance=TOLERANCES["monodromy_analytic_residual"],
                       within=bool(abs(rep["monodromy_analytic_residual"]
                                       - pairing["monodromy_analytic"]["residual"])
                                   <= TOLERANCES["monodromy_analytic_residual"])))
    checks.append(dict(quantity="pairing_deviation_from_frozen_matrix",
                       recomputed=rep.get("recorded_pairing_deviation"),
                       frozen=0.0, tolerance=1e-12,
                       within=bool((rep.get("recorded_pairing_deviation") or 0.0) <= 1e-12)))

    all_ok = all(verdicts.values()) and exps_ok and all(c["within"] for c in checks)
    art = dict(
        generated=date.today().isoformat(),
        status="SELF_REPRODUCED" if all_ok else "SELF_REPRODUCTION_FAILED",
        independent_collaborator_status="PENDING",
        independence_note=("Same author, same code, clean process. This establishes "
                           "only that the recorded artifacts follow from the "
                           "committed library. It is NOT independent verification."),
        clean_process=True,
        wrote_into_frozen_directories=False,
        training_used=False,
        wall_seconds=wall,
        verdicts=verdicts,
        exponents={s: rep[f"{s}_exponents"] for s in EXPECTED_EXPONENTS},
        exponents_match_expected=exps_ok,
        relative_channel_exponent=rel,
        tolerance_checks=checks,
        singlet_projection_residual={
            s: rep[f"{s}_max_singlet_projection_residual"] for s in EXPECTED_EXPONENTS},
        null_states_match_singular_submodule=rep.get(
            "su2_3_null_states_match_singular_submodule"),
        frozen_chord_integrator=rep["monodromy_frozen_chord_integrator"],
        script_sha256=hashlib.sha256(
            (ROOT / "scripts" / "reproduce_affine_sewing.py").read_bytes()).hexdigest(),
        full_report=rep)
    OUT.write_text(json.dumps(art, indent=2, sort_keys=True, default=str) + "\n")
    print(json.dumps(dict(status=art["status"],
                          independent_collaborator_status=art["independent_collaborator_status"],
                          verdicts=verdicts,
                          relative_channel_exponent=rel,
                          tolerance_failures=[c["quantity"] for c in checks
                                              if not c["within"]],
                          wall_seconds=round(wall, 1)), indent=2))
    return art


if __name__ == "__main__":
    main()
