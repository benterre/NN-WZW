#!/usr/bin/env python3
"""C1: build the RealData v1 frozen-artifact release manifest.

Records, for every load-bearing artifact: relative path, SHA-256, the git commit
that produced it, its gate, whether it is frozen, and whether it is canonical,
historical or a reproducibility sidecar.  Raw source-archive hashes recorded at
acquisition are carried through.

The manifest is a record, not an authority: the release verifier recomputes
every hash rather than trusting this file.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from nnwzw.levelrank import cli  # noqa: E402

CAMP = ROOT / "campaigns" / "wzw_realdata_benchmark_v1"

#: gate -> (kind, frozen, [relative paths under CAMP])
GATES = {
    "D0_D1_acquisition": ("canonical", True, [
        "hash_manifest.json", "raw_inventory.json", "acquisition_summary.json",
        "canonical_schema.json"]),
    "W0A_certification": ("canonical", True, [
        "su2_2_certification/su2_2_certification.json",
        "su2_2_certification/certification_detail.csv",
        "benchmark_freeze.json", "splits.json"]),
    "W1A": ("historical", True, [
        "w1a/w1a_results.json", "w1a/w1a_cells.csv", "w1a/w1a_effects.csv",
        "w1a/w1a_transfer.csv"]),
    "W1B": ("historical", True, [
        "w1b/theory_certificate.json", "w1b/w1b_results.json",
        "w1b/w1b_cells.csv", "w1b/w1b_effects.csv",
        "w1b/benchmark_X_theory_note.md"]),
    "T1": ("historical", True, [
        "t1/t1_results.json", "t1/t1_per_configuration.csv"]),
    "W2": ("canonical", True, [
        "w2/theory_certificate.json", "w2/w2_results.json", "w2/w2_cells.csv",
        "w2/w2_effects.csv", "w2/w2_beta_flow.csv"]),
    "W2R": ("canonical", True, [
        "w2r/w2r_results.json", "w2r/w2r_Ry_curves.csv",
        "w2r/w2r_local_training.csv", "w2r/R5_statistical_language.md",
        "w2r/R6_external_theory_note.md"]),
    "closure": ("canonical", True, [
        "FINAL_STATUS.md", "SPLIT_PROVENANCE.md", "FUTURE_REPLICATION.md"]),
    "W2R_sidecars": ("reproducibility-sidecar", False, [
        "w2r/sidecar_w1a/w1a_results.json", "w2r/sidecar_w1a/w1a_cells.csv",
        "w2r/sidecar_w1a/w1a_effects.csv", "w2r/sidecar_w1a/w1a_transfer.csv",
        "w2r/sidecar_w1b/w1b_results.json", "w2r/sidecar_w1b/w1b_cells.csv",
        "w2r/sidecar_w1b/w1b_effects.csv"]),
}

#: theory certificates that must precede their targets, by commit
THEORY_BEFORE_TARGET = [
    dict(gate="W1B-T0", certificate="w1b/theory_certificate.json",
         theory_commit_subject="W1B Gate T0", target_commit_subject="W1B:"),
    dict(gate="W2-T0", certificate="w2/theory_certificate.json",
         theory_commit_subject="W2 theory certificate",
         target_commit_subject="W2: SU(3)_2"),
]


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for c in iter(lambda: fh.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def git(*a) -> str:
    try:
        return subprocess.run(["git", *a], cwd=ROOT, capture_output=True,
                              text=True, check=True).stdout.strip()
    except Exception:  # noqa: BLE001
        return "unavailable"


def producing_commit(rel: str) -> dict:
    line = git("log", "-1", "--format=%H|%s", "--", f"campaigns/wzw_realdata_benchmark_v1/{rel}")
    if "|" in line:
        h, s = line.split("|", 1)
        return dict(commit=h[:12], subject=s)
    return dict(commit="uncommitted", subject=None)


def main(argv=None) -> int:
    parser = cli.build_parser("Build the RealData v1 release manifest.",
                              cli.EXACT_CHEAP, "campaigns/wzw_realdata_benchmark_v1")
    args = parser.parse_args(argv)
    started = cli.announce(args, "release manifest")

    entries, missing = [], []
    for gate, (kind, frozen, paths) in GATES.items():
        for rel in paths:
            p = CAMP / rel
            if not p.exists():
                missing.append(rel)
                continue
            entries.append(dict(
                path=f"campaigns/wzw_realdata_benchmark_v1/{rel}",
                sha256=sha256(p), bytes=p.stat().st_size, gate=gate,
                frozen=frozen, kind=kind, **producing_commit(rel)))

    raw = json.loads((CAMP / "hash_manifest.json").read_text())
    sources = [dict(dataset_id=r["dataset_id"], doi=r["doi"], url=r["url"],
                    access_date=r["access_date"], path=r["path"],
                    bytes=r["bytes"], sha256=r["sha256"], licence=r["licence"],
                    committed=False,
                    note="raw archive is gitignored; hash recorded at acquisition")
               for r in raw]

    manifest = dict(
        release="realdata_v1",
        campaign="campaigns/wzw_realdata_benchmark_v1",
        head_commit=git("rev-parse", "HEAD")[:12],
        branch=git("rev-parse", "--abbrev-ref", "HEAD"),
        n_artifacts=len(entries), missing=missing,
        artifacts=entries, raw_source_archives=sources,
        theory_before_target=THEORY_BEFORE_TARGET,
        verifier_recomputes_hashes=True,
        note=("this manifest is a record, not an authority; "
              "scripts/verify_realdata_release.py recomputes every hash"))
    payload = json.dumps(manifest, indent=2, sort_keys=True)
    (CAMP / "RELEASE_MANIFEST.json").write_text(payload + "\n")
    digest = hashlib.sha256(payload.encode()).hexdigest()
    (CAMP / "RELEASE_MANIFEST.sha256").write_text(digest + "\n")
    print(f"  artifacts {len(entries)} | missing {len(missing)}")
    print(f"  manifest sha256 {digest}")
    return cli.finish(not missing, started, f"{len(entries)} artifacts")


if __name__ == "__main__":
    raise SystemExit(main())
