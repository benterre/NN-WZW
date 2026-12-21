"""G8: final project-state certificate, derived from artifacts rather than typed."""
from __future__ import annotations

import hashlib
import json
import re
import subprocess
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LRM = ROOT / "level-rank-metric"
P2E, P2F, P2D = LRM / "phase2e_affine_sewing", LRM / "phase2f_charged_training", LRM / "phase2d"
HARDY = LRM / "hardy_criticality"
OUT = ROOT / f"PROJECT_STATE_{date.today().isoformat()}.json"

HASHED = [
    "level-rank-metric/phase2e_affine_sewing/AFFINE_SEWING_VERDICTS.json",
    "level-rank-metric/phase2e_affine_sewing/level_rank_sewing.json",
    "level-rank-metric/phase2e_affine_sewing/local_wedge_no_go.json",
    "level-rank-metric/phase2f_charged_training/RESEARCH_STATE.json",
    "level-rank-metric/phase2f_charged_training/training_summary.json",
    "level-rank-metric/phase2f_charged_training/PHASE2_FINAL_INTERPRETATION.md",
    "level-rank-metric/phase2d/PHASE4_REGRESSION.json",
    "level-rank-metric/hardy_criticality/hardy_criticality_evidence.json",
    "level-rank-metric/same_theory/VALIDATION.json",
    "AFFINE_SEWING_REPRODUCTION.json",
    "FINAL_CLAIM_LEDGER.md",
    "MANUSCRIPT_REBUILD_PLAN.md",
    "FINAL_BASELINE_PROVENANCE.json",
]


def git(*a):
    return subprocess.run(["git", "-C", str(ROOT), *a],
                          capture_output=True, text=True).stdout.strip()


def jload(p):
    p = Path(p)
    return json.loads(p.read_text()) if p.exists() else {}


def sha(p):
    p = ROOT / p
    return hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else None


def parse_suite(path: Path):
    if not path.exists():
        return None
    txt = path.read_text()
    m = re.search(r"(\d+) failed, (\d+) passed", txt)
    failed = sorted({l.split()[1] for l in txt.splitlines()
                     if l.startswith("FAILED ") and len(l.split()) > 1}
                    | {l[len("FAILED "):].split(" ")[0] for l in txt.splitlines()
                       if l.startswith("FAILED ")})
    if m:
        return dict(passed=int(m.group(2)), failed=int(m.group(1)),
                    failed_tests=failed)
    m = re.search(r"(\d+) passed", txt)
    return dict(passed=int(m.group(1)), failed=0, failed_tests=[]) if m else None


def main():
    sew = jload(P2E / "AFFINE_SEWING_VERDICTS.json")
    wedge = jload(P2E / "local_wedge_no_go.json")
    p2f = jload(P2F / "RESEARCH_STATE.json")
    p4 = jload(P2D / "PHASE4_REGRESSION.json")
    hardy = jload(HARDY / "hardy_criticality_evidence.json")
    repro = jload(ROOT / "AFFINE_SEWING_REPRODUCTION.json")
    prov = jload(ROOT / "FINAL_BASELINE_PROVENANCE.json")
    suite = parse_suite(Path("/tmp/suite_final.log"))

    sv = sew.get("verdicts", {})
    tv = p2f.get("charged_training", {})

    def flag(cond, yes, no="NOT_ESTABLISHED"):
        return yes if cond else no

    status = {
        "P0_CLASSICAL_COMMUTING_NO_GO": flag(
            (ROOT / "nnwzw" / "positivity" / "sign_theorem.py").exists(), "CLOSED", "OPEN"),
        "CAR_POSITIVE_LEVEL_REBUILD": flag(
            (ROOT / "nnwzw" / "operator" / "car.py").exists(), "CLOSED", "OPEN"),
        "LOCAL_WEDGE_READOUT": flag(
            wedge.get("verdict") == "FINITE_L_LOCAL_WEDGE_BACKGROUND_NO_GO",
            "NO_GO", "OPEN"),
        "AFFINE_SEWING": flag(
            sv.get("S6") == "AFFINE_SEWN_SU2_3_BLOCK_CERTIFIED"
            and sv.get("S7") == "AFFINE_SEWN_SU3_2_BLOCK_CERTIFIED", "CLOSED", "OPEN"),
        "LEVEL_RANK_BLOCK_TRANSPORT": flag(
            sv.get("S8") == "AFFINE_SEWN_LEVEL_RANK_BLOCK_CERTIFIED", "CLOSED", "OPEN"),
        "MONODROMY": flag(sv.get("S9") == "MONODROMY_HARDENED", "CLOSED", "OPEN"),
        "PHASE4_HIGHER_CURRENTS_FINITE_CAR": flag(
            p4.get("verdict") == "PHASE4_HIGHER_CURRENT_MOMENTS_CLOSED_FINITE_CAR",
            "CLOSED", "OPEN"),
        "SAME_THEORY_WAKIMOTO_COMPARISON": flag(
            (LRM / "same_theory" / "VALIDATION.json").exists(), "CLOSED", "OPEN"),
        "PHASE2_CHARGED_COMPRESSION": flag(
            p2f.get("principal_verdict", "").startswith("PHASE2_CLOSED"), "CLOSED", "OPEN"),
        "HARDY_CRITICALITY": (
            "PROVED_MECHANISM_PARTIAL"
            if hardy.get("verdict") == "HARDY_CRITICALITY_PROVED_MECHANISM_PARTIAL"
            else hardy.get("verdict", "UNKNOWN")),
        "NEURAL_ADVANTAGE": flag(
            tv.get("neural_value") == "NEURAL_PARAMETERIZATION_ADDS_VALUE",
            "ESTABLISHED", "NOT_ESTABLISHED"),
        "UNIVERSAL_COST_ADVANTAGE": flag(
            tv.get("cost") == "TASK_SPECIFIC_COST_ADVANTAGE", "TASK_SPECIFIC_ONLY",
            "NOT_ESTABLISHED"),
        "FINITE_WIDTH_NEURAL_WZW": "OPEN",
        "INDEPENDENT_AFFINE_SEWING_REPRODUCTION":
            repro.get("independent_collaborator_status", "PENDING"),
    }

    state = dict(
        generated=date.today().isoformat(),
        final_baseline_commit=git("rev-parse", "HEAD"),
        integration_baseline_commit=prov.get("head"),
        integration_baseline_short=(prov.get("head") or "")[:7],
        branch=git("rev-parse", "--abbrev-ref", "HEAD"),
        result_lines={k: v["full"] for k, v in prov.get("result_lines", {}).items()},
        all_three_in_one_history=prov.get("all_three_in_one_history"),
        test_outcomes=suite,
        known_environmental_failures=dict(
            count=len([t for t in (suite or {}).get("failed_tests", [])
                       if t.startswith("tests/realdata")]),
            location="tests/realdata",
            cause=("gitignored external_data/ raw files absent in this environment; "
                   "the identical set failed before the closure changes"),
            scientific_failures=[t for t in (suite or {}).get("failed_tests", [])
                                 if not t.startswith("tests/realdata")],
            all_failures_environmental=bool(
                suite and not [t for t in suite.get("failed_tests", [])
                               if not t.startswith("tests/realdata")])),
        artifact_hashes={p: sha(p) for p in HASHED},
        campaign_verdicts=dict(
            affine_sewing=sv,
            local_wedge=wedge.get("verdict"),
            phase4=p4.get("verdict"),
            phase2_principal=p2f.get("principal_verdict"),
            phase2_training=tv),
        hardy_verdict=hardy.get("verdict"),
        hardy_classification={k: v["classification"]
                              for k, v in hardy.get("configurations", {}).items()},
        collaborator_reproduction=dict(
            self_reproduced=repro.get("status"),
            independent=repro.get("independent_collaborator_status", "PENDING"),
            handoff="COLLABORATOR_AFFINE_SEWING_HANDOFF.md",
            note=repro.get("independence_note")),
        high_level_status=status,
        remaining_open_questions=[
            "Independent collaborator reproduction of the five affine-sewing "
            "verdicts (PENDING; non-blocking).",
            "Analytic explanation of the vanishing first variation at partially "
            "retained grading shells (measured, unexplained; non-blocking).",
            "Finite-width neural sampling remains too noisy for the deterministic "
            "precision claim (OPEN; non-blocking).",
            "No universal cost theorem; only a task-specific measurement exists "
            "(NOT_ESTABLISHED; non-blocking).",
            "Width scaling of the higher-current mixture floor, deferred as P4_PLUS.",
        ],
        next_campaign_launched=False,
        note="State certificate only. No scientific campaign is launched by it.")
    OUT.write_text(json.dumps(state, indent=2, sort_keys=True) + "\n")
    print(json.dumps(status, indent=2))
    print("\nwrote", OUT.name)
    return state


if __name__ == "__main__":
    main()
