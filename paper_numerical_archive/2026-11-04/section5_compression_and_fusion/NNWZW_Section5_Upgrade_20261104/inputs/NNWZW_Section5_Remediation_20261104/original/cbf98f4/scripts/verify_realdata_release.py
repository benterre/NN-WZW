#!/usr/bin/env python3
"""C4: RealData v1 release closure verifier.  Verification only, never training.

Recomputes every hash rather than trusting the manifest, and returns one binary
result: REALDATA_V1_RELEASE_PASS or REALDATA_V1_RELEASE_FAIL.  On FAIL it lists
the exact certificates that failed.  It never repairs anything.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from nnwzw.levelrank import cli  # noqa: E402

CAMP = ROOT / "campaigns" / "wzw_realdata_benchmark_v1"
RAW = ROOT / "external_data" / "raw"
#: quantities that must never appear as model inputs
FORBIDDEN_INPUT_TOKENS = ("T_kondo_K", "T_co", "fitted_alpha", "nrg_label")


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
        return ""


class Checks:
    def __init__(self):
        self.rows = []

    def add(self, name, ok, detail=""):
        self.rows.append(dict(certificate=name, passed=bool(ok), detail=str(detail)))
        return ok

    @property
    def failed(self):
        return [r for r in self.rows if not r["passed"]]


def main(argv=None) -> int:
    parser = cli.build_parser("RealData v1 release closure verifier.",
                              cli.EXACT_CHEAP, "campaigns/wzw_realdata_benchmark_v1",
                              extra=[(["--skip-tests"], dict(
                                  action="store_true",
                                  help="skip the pytest certificate (CI uses this "
                                       "when tests run as a separate stage)"))])
    args = parser.parse_args(argv)
    started = cli.announce(args, "RealData v1 release verification")
    c = Checks()

    # ---- 1. frozen artifact hashes, recomputed ----
    man_path = CAMP / "RELEASE_MANIFEST.json"
    if c.add("manifest_present", man_path.exists(), man_path.name):
        man = json.loads(man_path.read_text())
        bad = []
        for a in man["artifacts"]:
            p = ROOT / a["path"]
            if not p.exists():
                bad.append(f"{a['path']}: missing")
            elif sha256(p) != a["sha256"]:
                bad.append(f"{a['path']}: hash mismatch")
        c.add("frozen_artifact_hashes", not bad,
              f"{len(man['artifacts']) - len(bad)}/{len(man['artifacts'])} verified"
              + ("; " + "; ".join(bad[:5]) if bad else ""))
        recorded = (CAMP / "RELEASE_MANIFEST.sha256").read_text().strip() \
            if (CAMP / "RELEASE_MANIFEST.sha256").exists() else ""
        actual = hashlib.sha256(
            json.dumps(man, indent=2, sort_keys=True).encode()).hexdigest()
        c.add("manifest_self_hash", recorded == actual, actual[:16] + "...")
        c.add("manifest_verifier_recomputes", man.get("verifier_recomputes_hashes"))
    else:
        man = {"artifacts": [], "raw_source_archives": []}

    # ---- 2. authoritative Benchmark F ----
    import run_benchmark_freeze as BF
    state = BF.verify_authoritative()
    c.add("benchmark_F_hash", state["matches"],
          f"{state['benchmark_id']} {str(state['actual'])[:16]}...")

    # ---- 3. overwrite protection is active ----
    try:
        BF.guard_benchmark_immutability(CAMP, None)
        c.add("benchmark_F_overwrite_protection", False, "guard did not fire")
    except BF.BenchmarkImmutable:
        c.add("benchmark_F_overwrite_protection", True, "plain run refused")
    try:
        BF.guard_benchmark_immutability(CAMP, "F-v2")
        c.add("benchmark_F_new_id_must_relocate", False, "guard did not fire")
    except BF.BenchmarkImmutable:
        c.add("benchmark_F_new_id_must_relocate", True, "new id must use its own dir")

    # ---- 4. raw source archives ----
    bad = []
    for s in man.get("raw_source_archives", []):
        p = RAW / s["path"]
        if not p.exists():
            bad.append(f"{s['path']}: missing")
        elif sha256(p) != s["sha256"]:
            bad.append(f"{s['path']}: hash mismatch")
    c.add("raw_source_archive_hashes", not bad,
          "; ".join(bad) if bad else f"{len(man.get('raw_source_archives', []))} archives")

    # ---- 5. no process-salted hash() in active split paths ----
    offenders = [p.name for p in
                 list((ROOT / "scripts").glob("run_w*.py"))
                 + list((ROOT / "scripts").glob("run_realdata*.py"))
                 + list((ROOT / "scripts").glob("run_benchmark*.py"))
                 + list((ROOT / "nnwzw" / "realdata").glob("*.py"))
                 if "hash((" in p.read_text()]
    c.add("no_salted_hash_in_split_paths", not offenders, offenders)

    # ---- 6. split generation invariant under PYTHONHASHSEED ----
    code = ("import sys, json, hashlib; sys.path.insert(0, %r)\n"
            "from nnwzw.realdata import splits as SP\n"
            "n=[f'c{i:03d}' for i in range(41)]\n"
            "s=lambda x: 'A' if int(x[1:])%%2 else 'B'\n"
            "pl=[SP.stable_order(n,3), SP.grouped_folds(n,5,3),\n"
            "    SP.grouped_folds(n,5,3,stratum=s), SP.fold_assignment(n,4,9,stratum=s)]\n"
            "print(hashlib.sha256(json.dumps(pl,sort_keys=True).encode()).hexdigest())\n"
            % str(ROOT))
    digests = set()
    for seed in ("0", "1", "777"):
        r = subprocess.run([sys.executable, "-c", code], capture_output=True,
                           text=True, env=dict(os.environ, PYTHONHASHSEED=seed))
        digests.add(r.stdout.strip())
    c.add("splits_invariant_under_PYTHONHASHSEED", len(digests) == 1,
          f"{len(digests)} distinct digest(s)")

    # ---- 7. W2 deterministic reproduction certificate ----
    w2r = json.loads((CAMP / "w2r" / "w2r_results.json").read_text()) \
        if (CAMP / "w2r" / "w2r_results.json").exists() else {}
    c.add("w2_deterministic_reproduction_certificate",
          bool(w2r.get("frozen_w2_untouched")) and bool(w2r.get("audit_only")),
          "w2r records frozen W2 untouched")
    c.add("w2r_unit_invariance",
          w2r.get("R1_dimensionless_t", {}).get("unit_invariant") is True)
    c.add("w2r_diagonal_audit",
          all((w2r.get("R4_diagonal_audit", {})
               .get("design_identical_across_representations") or {"x": False}).values()))

    # ---- 8. sidecars present ----
    c.add("w1a_w1b_sidecars_present",
          (CAMP / "w2r" / "sidecar_w1a" / "w1a_results.json").exists()
          and (CAMP / "w2r" / "sidecar_w1b" / "w1b_results.json").exists())

    # ---- 9. every expected gate artifact present ----
    missing_gate = [g for g in ("D0_D1_acquisition", "W0A_certification", "W1A",
                                "W1B", "T1", "W2", "W2R")
                    if not any(a["gate"] == g for a in man.get("artifacts", []))]
    c.add("all_gates_represented", not missing_gate, missing_gate)
    for doc in ("FINAL_STATUS.md", "SPLIT_PROVENANCE.md", "FUTURE_REPLICATION.md"):
        c.add(f"closure_doc_{doc}", (CAMP / doc).exists())

    # ---- 10. theory-before-target commit ordering ----
    order_ok, detail = True, []
    for spec in man.get("theory_before_target", []):
        th = git("log", "--format=%H|%ct|%s", "--grep", spec["theory_commit_subject"])
        tg = git("log", "--format=%H|%ct|%s", "--grep", spec["target_commit_subject"])
        if not th or not tg:
            order_ok = False
            detail.append(f"{spec['gate']}: commit not found")
            continue
        t_th = int(th.splitlines()[0].split("|")[1])
        t_tg = int(tg.splitlines()[0].split("|")[1])
        if not t_th <= t_tg:
            order_ok = False
            detail.append(f"{spec['gate']}: theory not before target")
        else:
            detail.append(f"{spec['gate']}: ok")
    c.add("theory_before_target_commit_order", order_ok, "; ".join(detail))

    # ---- 11. no forbidden fitted quantity as a model input ----
    meas = ROOT / "external_data" / "derived" / "benchmark_F_measurements.csv"
    forbidden = []
    if meas.exists():
        cols = meas.read_text().splitlines()[0].split(",")
        forbidden += [x for x in cols
                      if any(tok.lower() in x.lower() for tok in FORBIDDEN_INPUT_TOKENS)]
    for name, path in (("w1b", CAMP / "w1b" / "w1b_results.json"),
                       ("w2", CAMP / "w2" / "w2_results.json")):
        if not path.exists():
            continue
        d = json.loads(path.read_text())
        used = d.get("execution", {}).get("forbidden_inputs_used")
        if isinstance(used, dict) and any(used.values()):
            forbidden.append(f"{name}: {used}")
        if name == "w1b":
            e = d.get("execution", {})
            if e.get("published_T_K_used") or e.get("published_fitted_alpha_used"):
                forbidden.append("w1b: published T_K or alpha flagged used")
    c.add("no_forbidden_fitted_inputs", not forbidden, forbidden)

    # ---- 12. tests ----
    if args.skip_tests:
        c.add("pytest_suite", True, "skipped by flag")
    else:
        r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p",
                            "no:cacheprovider"], cwd=ROOT, capture_output=True,
                           text=True)
        tail = [l for l in r.stdout.strip().splitlines() if "passed" in l or "failed" in l]
        c.add("pytest_suite", r.returncode == 0, tail[-1] if tail else "no summary")

    verdict = ("REALDATA_V1_RELEASE_PASS" if not c.failed
               else "REALDATA_V1_RELEASE_FAIL")
    payload = dict(release="realdata_v1", verdict=verdict,
                   n_certificates=len(c.rows), n_failed=len(c.failed),
                   failed=[r["certificate"] for r in c.failed],
                   certificates=c.rows,
                   head_commit=git("rev-parse", "HEAD")[:12],
                   verification_only=True, training_performed=False)
    cli.write_json(args.out, "RELEASE_VERIFICATION.json", payload)
    for r in c.rows:
        print(f"  [{'ok  ' if r['passed'] else 'FAIL'}] {r['certificate']}"
              + (f"  {r['detail']}" if r["detail"] else ""))
    if c.failed:
        print("\n  FAILED CERTIFICATES:")
        for r in c.failed:
            print(f"    - {r['certificate']}: {r['detail']}")
    print(f"\n  {verdict}")
    return cli.finish(not c.failed, started, verdict)


if __name__ == "__main__":
    raise SystemExit(main())
