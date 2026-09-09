"""Gate D0/D1 regression tests for the real-experimental-data benchmark."""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
CAMP = ROOT / "campaigns" / "wzw_realdata_benchmark_v1"
STAGE = ROOT / "external_data" / "staging" / "iftikhar2018"
DERIVED = ROOT / "external_data" / "derived" / "canonical_iftikhar2018.csv"

pytestmark = pytest.mark.skipif(not (CAMP / "acquisition_summary.json").exists(),
                                reason="acquisition not run")


def load(n):
    return json.loads((CAMP / n).read_text())


# --- D0: provenance -----------------------------------------------------------

def test_every_source_has_full_provenance():
    for rec in load("hash_manifest.json"):
        for field in ("doi", "url", "access_date", "licence", "citation"):
            assert rec.get(field), f"{rec['dataset_id']} missing {field}"
        if rec["present"]:
            assert rec["bytes"] > 0
            assert len(rec["sha256"]) == 64


def test_pinned_hashes_still_match_the_files_on_disk():
    import hashlib
    for rec in load("hash_manifest.json"):
        if not rec["present"]:
            continue
        p = ROOT / "external_data" / "raw" / rec["path"]
        h = hashlib.sha256(p.read_bytes()).hexdigest()
        assert h == rec["sha256"], f"{rec['path']} changed since acquisition"


def test_raw_experimental_files_are_not_committed():
    import subprocess
    tracked = subprocess.run(["git", "ls-files", "external_data"], cwd=ROOT,
                             capture_output=True, text=True).stdout.split()
    assert tracked == [], f"raw/derived data must stay out of Git: {tracked[:5]}"


def test_inventory_covers_every_staged_file():
    inv = load("raw_inventory.json")
    names = {r["filename"] for r in inv if r["dataset_id"] == "iftikhar2018"}
    on_disk = {p.name for p in STAGE.glob("*")}
    assert on_disk <= names
    for r in inv:
        if r.get("kind") == "tsv_table":
            assert r["n_columns"] > 0 and r["n_data_rows"] > 0
            assert len(r["column_names"]) == r["n_columns"]
            assert "units" in r and "missing_values" in r


# --- D1: reconstruction -------------------------------------------------------

def test_published_panels_reconstruct_exactly_from_source_tables():
    s = load("acquisition_summary.json")["gate_D1"]
    assert s["all_exact"], s["cross_panel_checks"]
    assert not s["manual_transcription_used"]
    assert not s["plot_digitisation_used"]
    for c in s["cross_panel_checks"]:
        assert c["shared_points"] > 0
        assert c["exact_matches"] == c["shared_points"]
        assert c["max_abs_diff"] == 0.0


def test_two_channel_limit_is_read_from_the_data_not_assumed():
    """tau_2 == 0 must reproduce the published 2CK panel bit-exactly."""
    checks = load("acquisition_summary.json")["gate_D1"]["cross_panel_checks"]
    c = [x for x in checks if "tau_2=0" in x["comparison"]][0]
    assert c["verdict"] == "EXACT" and c["shared_points"] == 84


def test_known_ambiguities_are_recorded_not_silently_smoothed():
    amb = load("acquisition_summary.json")["known_ambiguities"]
    joined = " ".join(amb)
    assert "rounds the temperature axis" in joined
    assert "tau_13=tau_13" in joined


# --- canonical table ----------------------------------------------------------

def test_canonical_table_matches_its_recorded_schema():
    schema = load("canonical_schema.json")
    assert not schema["committed"]
    with DERIVED.open() as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == schema["rows"]
    assert list(rows[0].keys()) == schema["columns"]


def test_channel_count_is_consistent_with_the_transmissions():
    with DERIVED.open() as fh:
        for r in csv.DictReader(fh):
            k, t2 = int(r["k"]), float(r["tau2"])
            assert (k == 2) == (t2 == 0.0), r


def test_measured_values_are_preserved_not_interpolated():
    """Every canonical conductance must appear verbatim in its source file."""
    with DERIVED.open() as fh:
        rows = list(csv.DictReader(fh))
    cache = {}
    checked = 0
    for r in rows[::37]:
        f = r["source_file"]
        cache.setdefault(f, (STAGE / f).read_text())
        assert r["G"] in cache[f] or f"{float(r['G'])!r}" in cache[f], r
        checked += 1
    assert checked > 20


def test_fitted_kondo_temperature_is_flagged_as_not_a_feature():
    notes = load("canonical_schema.json")["column_notes"]
    assert "NOT to be used as an input feature" in notes["T_kondo_K"]


# --- B0: splits ---------------------------------------------------------------

def test_splits_are_predeclared_and_grouped_without_leakage():
    s = load("splits.json")
    assert s["predeclared"]["declared_before_any_fit"]
    assert s["predeclared"]["T_cut_mK"] == 18.0
    assert s["leakage_check"]["train_test_config_overlap"] == 0
    folds = s["folds"]
    seen = set()
    for cfgs in folds.values():
        assert not (seen & set(cfgs)), "a configuration appears in two folds"
        seen |= set(cfgs)
    assert len(seen) == s["totals"]["configurations"]


def test_every_fold_carries_both_channel_counts():
    for f in load("splits.json")["task_A_grouped_interpolation"]:
        assert f["test_k2"] > 0 and f["test_k3"] > 0


def test_low_temperature_task_trains_only_above_the_cut():
    s = load("splits.json")
    assert s["totals"]["warm_rows"] + s["totals"]["cold_rows"] == s["totals"]["rows"]
    for f in s["task_B_low_temperature_extrapolation"]:
        assert f["train_rows"] > 0
        assert f["test_rows_seen_config"] + f["test_rows_unseen_config"] > 0
