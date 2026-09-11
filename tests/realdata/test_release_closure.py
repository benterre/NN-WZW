"""RealData v1 closure: immutability, manifest and release-verifier regressions."""
from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
CAMP = ROOT / "campaigns" / "wzw_realdata_benchmark_v1"
pytestmark = pytest.mark.skipif(not (CAMP / "RELEASE_MANIFEST.json").exists(),
                                reason="release manifest not built")


def load_manifest():
    return json.loads((CAMP / "RELEASE_MANIFEST.json").read_text())


# --- C0: Benchmark F immutability ---------------------------------------------

def test_authoritative_benchmark_hash_matches():
    import run_benchmark_freeze as BF
    s = BF.verify_authoritative()
    assert s["present"] and s["matches"], s
    assert s["benchmark_id"] == "F-v1"
    assert hashlib.sha256(
        (CAMP / "benchmark_freeze.json").read_bytes()).hexdigest() == s["expected"]


def test_plain_regeneration_of_benchmark_F_fails_loudly():
    import run_benchmark_freeze as BF
    with pytest.raises(BF.BenchmarkImmutable):
        BF.guard_benchmark_immutability(CAMP, None)


def test_overwrite_flag_alone_is_not_sufficient():
    """--overwrite must NOT unlock the frozen benchmark."""
    r = subprocess.run([sys.executable, "scripts/run_benchmark_freeze.py",
                        "--overwrite"], cwd=ROOT, capture_output=True, text=True)
    assert r.returncode != 0
    assert "BenchmarkImmutable" in r.stderr or "frozen" in r.stderr
    # and the file is untouched
    import run_benchmark_freeze as BF
    assert BF.verify_authoritative()["matches"]


def test_new_benchmark_id_must_be_written_elsewhere():
    import run_benchmark_freeze as BF
    with pytest.raises(BF.BenchmarkImmutable, match="own directory"):
        BF.guard_benchmark_immutability(CAMP, "F-v2")


def test_a_new_benchmark_id_can_be_minted_into_its_own_directory(tmp_path):
    r = subprocess.run([sys.executable, "scripts/run_benchmark_freeze.py",
                        "--new-benchmark-id", "F-v2", "--out", str(tmp_path)],
                       cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-400:]
    assert (tmp_path / "benchmark_freeze.json").exists()
    import run_benchmark_freeze as BF
    assert BF.verify_authoritative()["matches"], "frozen benchmark must be untouched"


def _flat(text: str) -> str:
    """Normalise for phrase matching: drop markdown blockquote markers and
    Python comment prefixes, then collapse whitespace.  Without this a test
    trips on its own source formatting rather than on the content."""
    import re
    text = re.sub(r"(?m)^\s*(?:>|#:|#)\s?", " ", text)
    return " ".join(text.split())


def test_historical_fold_draw_is_documented_as_provenance():
    src = _flat((ROOT / "scripts" / "run_benchmark_freeze.py").read_text())
    assert "frozen data provenance" in src
    note = _flat((CAMP / "SPLIT_PROVENANCE.md").read_text())
    assert "frozen data provenance" in note


# --- C1: manifest -------------------------------------------------------------

def test_manifest_covers_every_gate():
    gates = {a["gate"] for a in load_manifest()["artifacts"]}
    for g in ("D0_D1_acquisition", "W0A_certification", "W1A", "W1B", "T1",
              "W2", "W2R", "W2R_sidecars", "closure"):
        assert g in gates, g


def test_manifest_records_all_required_fields():
    for a in load_manifest()["artifacts"]:
        for f in ("path", "sha256", "commit", "gate", "frozen", "kind"):
            assert f in a and a[f] is not None, (a["path"], f)
        assert a["kind"] in ("canonical", "historical", "reproducibility-sidecar")
        assert len(a["sha256"]) == 64


def test_manifest_hashes_recompute_correctly():
    for a in load_manifest()["artifacts"]:
        p = ROOT / a["path"]
        assert p.exists(), a["path"]
        assert hashlib.sha256(p.read_bytes()).hexdigest() == a["sha256"], a["path"]


def test_sidecars_are_marked_not_frozen_and_historical_gates_are_frozen():
    m = load_manifest()
    for a in m["artifacts"]:
        if a["gate"] == "W2R_sidecars":
            assert a["frozen"] is False
            assert a["kind"] == "reproducibility-sidecar"
        if a["gate"] in ("W1A", "W1B", "T1"):
            assert a["frozen"] is True and a["kind"] == "historical"


def test_raw_source_archive_hashes_are_carried_and_correct():
    m = load_manifest()
    assert len(m["raw_source_archives"]) == 2
    for s in m["raw_source_archives"]:
        p = ROOT / "external_data" / "raw" / s["path"]
        assert p.exists(), s["path"]
        assert hashlib.sha256(p.read_bytes()).hexdigest() == s["sha256"]
        assert s["committed"] is False


# --- C3: claim ledger ---------------------------------------------------------

def test_final_status_separates_execution_from_interpretation():
    t = (CAMP / "FINAL_STATUS.md").read_text()
    assert "Execution status" in t and "Primary scientific claim" in t
    assert "Explicit non-claims" in t


def test_final_status_contains_the_primary_claim_verbatim():
    t = _flat((CAMP / "FINAL_STATUS.md").read_text())
    for frag in (
        "a relevant power-law scaling coordinate improves conductance-flow "
        "extrapolation relative to generic, global-symmetry and sign-flipped "
        "controls",
        "locally approximately 0.3–0.4",
        "compatible with the SU(3)_2 channel-sector prediction y = 2/5",
        "disappears and reverses away from the critical manifold",
        "do not robustly distinguish y = 2/5 from the SU(2)_3 wrong-sector "
        "value y = 3/5 under local-only training",
    ):
        assert frag in t, frag


def test_all_seven_non_claims_are_stated():
    t = _flat((CAMP / "FINAL_STATUS.md").read_text())
    for frag in ("No identification of the full SU(3)_2 current algebra",
                 "No unique experimental determination of y = 2/5",
                 "No device-population or generalisation claim",
                 "No global Fig. 6 performance advantage",
                 "No successful static-affine-descriptor result from W1A",
                 "No resolved 2CK asymptotic exponent",
                 "No independent experimental replication yet"):
        assert frag in t, frag


def test_diagonal_effect_is_retired_as_direct_evidence():
    t = _flat((CAMP / "FINAL_STATUS.md").read_text())
    assert "retired as direct WZW evidence" in t
    assert "bit-identical" in t
    assert "must not be quoted as a headline direct-feature effect" in t
    # but it is still preserved historically
    assert "remains in the historical tables" in t


def test_frozen_verdicts_are_unchanged_by_closure():
    assert json.loads((CAMP / "w2" / "w2_results.json").read_text())[
        "scientific_verdict"] == "CHANNEL_WZW_SIGNAL_LOCAL"
    assert json.loads((CAMP / "w1b" / "w1b_results.json").read_text())[
        "scientific_verdict"] == "BCFT_SIGNAL_PARTIAL"
    assert json.loads((CAMP / "w2r" / "w2r_results.json").read_text())[
        "robustness_qualifier"] == "LOCAL_SIGNAL_SENSITIVE"


# --- C2 / C5 ------------------------------------------------------------------

def test_split_provenance_note_covers_every_required_point():
    t = _flat((CAMP / "SPLIT_PROVENANCE.md").read_text())
    assert "salted per process" in t
    assert "were not regenerated" in t
    assert "W1B — stable" in t or "W1B - stable" in t
    assert "the label is fold-sensitive, the conclusion is not" in t
    assert "exactly invariant" in t
    assert "SHA-256" in t


def test_future_replication_lists_the_four_items():
    t = (CAMP / "FUTURE_REPLICATION.md").read_text()
    for frag in ("2015 charge-2CK", "KCuF3", "Pouse 2023",
                 "Discriminating y = 2/5 from y = 3/5"):
        assert frag in t, frag
    assert "not started" in t.lower()


# --- C4: verifier -------------------------------------------------------------

def test_release_verifier_passes_and_performs_no_training():
    p = CAMP / "RELEASE_VERIFICATION.json"
    assert p.exists(), "run scripts/verify_realdata_release.py"
    d = json.loads(p.read_text())
    assert d["verification_only"] and d["training_performed"] is False
    assert d["verdict"] in ("REALDATA_V1_RELEASE_PASS", "REALDATA_V1_RELEASE_FAIL")
    assert d["verdict"] == "REALDATA_V1_RELEASE_PASS", d["failed"]
    assert d["n_failed"] == 0


def test_release_verifier_checks_every_required_certificate():
    names = {c["certificate"] for c in
             json.loads((CAMP / "RELEASE_VERIFICATION.json").read_text())["certificates"]}
    for required in ("frozen_artifact_hashes", "benchmark_F_hash",
                     "benchmark_F_overwrite_protection", "raw_source_archive_hashes",
                     "no_salted_hash_in_split_paths",
                     "splits_invariant_under_PYTHONHASHSEED",
                     "w2_deterministic_reproduction_certificate",
                     "w1a_w1b_sidecars_present", "all_gates_represented",
                     "theory_before_target_commit_order",
                     "no_forbidden_fitted_inputs", "pytest_suite"):
        assert required in names, required


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def test_verifier_detects_a_corrupted_frozen_artifact(tmp_path):
    """The verifier must recompute hashes, not trust the manifest.

    The verifier WRITES RELEASE_VERIFICATION.json to --out, which defaults to the
    released campaign directory.  Every invocation here must therefore redirect
    --out to a temporary path: without it, running the test suite silently
    overwrote the frozen RealData v1 certification record, degrading its
    pytest_suite detail to "skipped by flag" and rewriting head_commit.
    """
    frozen = CAMP / "RELEASE_VERIFICATION.json"
    before = _sha256_file(frozen)
    out_corrupt = tmp_path / "corrupt"; out_corrupt.mkdir()
    out_restored = tmp_path / "restored"; out_restored.mkdir()
    victim = CAMP / "w2" / "w2_results.json"
    backup = tmp_path / "w2_results.json"
    shutil.copy2(victim, backup)
    try:
        victim.write_text(victim.read_text() + "\n")      # one byte changed
        r = subprocess.run([sys.executable, "scripts/verify_realdata_release.py",
                            "--skip-tests", "--out", str(out_corrupt)],
                           cwd=ROOT, capture_output=True, text=True)
        assert "REALDATA_V1_RELEASE_FAIL" in r.stdout
        assert "frozen_artifact_hashes" in r.stdout
    finally:
        shutil.copy2(backup, victim)
    r = subprocess.run([sys.executable, "scripts/verify_realdata_release.py",
                        "--skip-tests", "--out", str(out_restored)],
                       cwd=ROOT, capture_output=True, text=True)
    assert "REALDATA_V1_RELEASE_PASS" in r.stdout, "restore failed"
    assert _sha256_file(frozen) == before, (
        "the frozen RealData v1 certification record was modified by the test")
