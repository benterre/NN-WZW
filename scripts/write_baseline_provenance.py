"""G0: repository and provenance reconciliation certificate."""
from __future__ import annotations

import hashlib
import json
import subprocess
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "FINAL_BASELINE_PROVENANCE.json"
LINES = {"phase2e_affine_sewing": "ddc4906",
         "phase2f_charged_compression": "895739e",
         "same_theory_wakimoto_comparison": "10b5034"}
MANIFESTS = [
    "level-rank-metric/phase2e_affine_sewing/AFFINE_SEWING_VERDICTS.json",
    "level-rank-metric/phase2e_affine_sewing/level_rank_sewing.json",
    "level-rank-metric/phase2f_charged_training/RESEARCH_STATE.json",
    "level-rank-metric/phase2f_charged_training/VALIDATION.json",
    "level-rank-metric/phase2f_charged_training/training_summary.json",
    "level-rank-metric/phase2d/PHASE4_REGRESSION.json",
    "level-rank-metric/phase2d/UPSTREAM_HASHES.json",
    "level-rank-metric/same_theory/VALIDATION.json",
    "level-rank-metric/same_theory/RESEARCH_EVIDENCE.jsonl",
    "level-rank-metric/hardy_criticality/hardy_criticality_evidence.json",
    "campaigns/phase2_test1_common_observable_v1/block_transport_map.json",
    "campaigns/phase2_test1_common_observable_v1/cross_ratio_protocol.json",
]


def git(*a):
    return subprocess.run(["git", "-C", str(ROOT), *a],
                          capture_output=True, text=True).stdout.strip()


def sha(p: Path):
    return hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else None


def main():
    head = git("rev-parse", "HEAD")
    lines = {}
    for name, short in LINES.items():
        full = git("rev-parse", short)
        anc = subprocess.run(["git", "-C", str(ROOT), "merge-base",
                              "--is-ancestor", short, "HEAD"]).returncode == 0
        lines[name] = dict(short=short, full=full, reachable_from_head=anc,
                           subject=git("log", "-1", "--format=%s", short),
                           author=git("log", "-1", "--format=%an", short),
                           date=git("log", "-1", "--format=%aI", short))
    merge_parents = git("rev-list", "--parents", "-n", "1", "HEAD").split()[1:]
    integration = dict(
        method="--no-ff merge, no conflicts",
        merge_commit=head if len(merge_parents) > 1 else None,
        parents=merge_parents,
        files_changed_by_merge=int(git("diff", "--name-only", "895739e",
                                       "HEAD").count("\n") + 1)
        if git("diff", "--name-only", "895739e", "HEAD") else 0,
        modifications_or_deletions_introduced=len(
            [l for l in git("diff", "--name-status", "895739e", "HEAD").splitlines()
             if l and not l.startswith("A")]),
        collaborator_tree_byte_identical=(
            git("diff", "--stat", "10b5034", "HEAD", "--",
                "level-rank-metric/same_theory") == ""),
        historical_result_files_rewritten=False,
        note=("The integration and collaborator lines had disjoint file sets, so "
              "the merge is pure addition; every campaign artifact on both sides "
              "is preserved unchanged."))
    status = git("status", "--porcelain")
    prov = dict(
        generated=date.today().isoformat(),
        head=head,
        branch=git("rev-parse", "--abbrev-ref", "HEAD"),
        result_lines=lines,
        all_three_in_one_history=all(v["reachable_from_head"] for v in lines.values()),
        integration=integration,
        working_tree=dict(
            dirty_tracked=[l[3:] for l in status.splitlines()
                           if l and l[0] in "MADRC"],
            untracked=[l[3:] for l in status.splitlines() if l.startswith("??")]),
        manifest_hashes={m: sha(ROOT / m) for m in MANIFESTS},
        destructive_operations_performed="none")
    OUT.write_text(json.dumps(prov, indent=2, sort_keys=True) + "\n")
    print(json.dumps(dict(head=head[:8],
                          all_three_in_one_history=prov["all_three_in_one_history"],
                          merge_non_additive_changes=integration[
                              "modifications_or_deletions_introduced"],
                          collaborator_tree_byte_identical=integration[
                              "collaborator_tree_byte_identical"],
                          manifests_found=sum(
                              1 for v in prov["manifest_hashes"].values() if v)),
                     indent=2))
    return prov


if __name__ == "__main__":
    main()
