"""W2R robustness/identifiability audit and deterministic-split regressions."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
W2R = ROOT / "campaigns" / "wzw_realdata_benchmark_v1" / "w2r"
pytestmark = pytest.mark.skipif(not (W2R / "w2r_results.json").exists(),
                                reason="W2R not run")


def load():
    return json.loads((W2R / "w2r_results.json").read_text())


# --- R0: deterministic splits -------------------------------------------------

def test_no_salted_hash_remains_in_the_real_data_campaign():
    """Python's hash() on str is salted per process; using it for folds made
    every run draw different splits."""
    for p in list((ROOT / "scripts").glob("run_w*.py")) + \
            list((ROOT / "scripts").glob("run_realdata*.py")) + \
            list((ROOT / "scripts").glob("run_benchmark*.py")) + \
            list((ROOT / "nnwzw" / "realdata").glob("*.py")):
        assert "hash((" not in p.read_text(), p.name


@pytest.mark.parametrize("seeds", [("0", "1", "12345")])
def test_every_split_is_byte_identical_across_PYTHONHASHSEED(seeds, tmp_path):
    code = (
        "import sys, json, hashlib; sys.path.insert(0, %r)\n"
        "from nnwzw.realdata import splits as SP\n"
        "names=[f'cfg_{i:03d}' for i in range(37)]\n"
        "strat=lambda n: 'A' if int(n[4:])%%3 else 'B'\n"
        "payload=[SP.stable_order(names,11),\n"
        "         SP.grouped_folds(names,5,11),\n"
        "         SP.grouped_folds(names,5,11,stratum=strat),\n"
        "         SP.fold_assignment(names,4,7,stratum=strat)]\n"
        "print(hashlib.sha256(json.dumps(payload,sort_keys=True).encode()).hexdigest())\n"
        % str(ROOT))
    digests = set()
    for s in seeds:
        env = dict(os.environ, PYTHONHASHSEED=s)
        r = subprocess.run([sys.executable, "-c", code], capture_output=True,
                           text=True, env=env, check=True)
        digests.add(r.stdout.strip())
    assert len(digests) == 1, digests


def test_sidecar_reproducibility_audits_exist_for_w1a_and_w1b():
    for name in ("sidecar_w1a/w1a_results.json", "sidecar_w1b/w1b_results.json"):
        assert (W2R / name).exists(), name


def test_frozen_w1a_w1b_w2_artifacts_were_not_overwritten():
    import subprocess as sp
    changed = sp.run(["git", "status", "--porcelain",
                      "campaigns/wzw_realdata_benchmark_v1/w1a",
                      "campaigns/wzw_realdata_benchmark_v1/w1b",
                      "campaigns/wzw_realdata_benchmark_v1/w2",
                      "campaigns/wzw_realdata_benchmark_v1/t1"],
                     cwd=ROOT, capture_output=True, text=True).stdout.strip()
    assert changed == "", changed


def test_w1b_load_bearing_conclusions_survive_deterministic_folds():
    frozen = json.loads((ROOT / "campaigns" / "wzw_realdata_benchmark_v1"
                         / "w1b" / "w1b_results.json").read_text())
    side = json.loads((W2R / "sidecar_w1b" / "w1b_results.json").read_text())
    assert frozen["scientific_verdict"] == side["scientific_verdict"]

    def count(d, arm, comp, want):
        def sg(e):
            lo, hi = e["ci95"]
            return -1 if hi < 0 else (1 if lo > 0 else 0)
        return sum(1 for e in d["effects"]
                   if e["split"] == "cold_seen_config" and e["arm"] == arm
                   and e["comparison"] == comp and sg(e) == want)
    # 2CK: BCFT significantly WORSE than AFFINE_LIO, in both
    assert count(frozen, "2CK", "BCFT_SELECTION - AFFINE_LIO", 1) == 4
    assert count(side, "2CK", "BCFT_SELECTION - AFFINE_LIO", 1) == 4


# --- R1: dimensionless t ------------------------------------------------------

def test_t_is_dimensionless_and_design_is_unit_invariant():
    r = load()["R1_dimensionless_t"]
    assert not r["dimensionful_temperature_used"]
    assert not r["representation_bug"] and not r["rerun_required"]
    assert r["log_t_is_log_of_ratio"]
    assert r["unit_invariant"]
    assert r["max_abs_design_difference_mK_vs_K"] < 1e-12


def test_t_reference_is_the_declared_cutoff():
    import run_w2_campaign as W2
    assert W2.T_REF_mK == 18.0 == W2.T_CUT_mK


# --- R2: identifiability profile ---------------------------------------------

def test_exponent_profile_is_labelled_non_confirmatory():
    r = load()["R2_exponent_profile"]
    assert r["status"].startswith("POST-HOC")
    assert r["not_a_pass_criterion"]
    assert r["y_grid"][0] == 0.0 and r["y_grid"][-1] == 1.0
    assert len(r["y_grid"]) == 21


def test_near_band_optimum_brackets_the_theory_value():
    r = load()["R2_exponent_profile"]
    for band in ("diagonal", "nearest_off_diagonal"):
        ci = r["argmin_bootstrap"][band]["cold_seen"]["ci95"]
        assert ci[0] <= 0.4 <= ci[1], (band, ci)


def test_far_band_disfavours_any_scaling_coordinate():
    r = load()["R2_exponent_profile"]
    assert r["classification_by_band"]["far"] == "EXPONENT_DISFAVORED"
    ci = r["argmin_bootstrap"]["far"]["cold_seen"]["ci95"]
    assert ci[1] < 0.4


# --- R3: local training -------------------------------------------------------

def test_local_training_universes_are_band_restricted():
    sizes = {e["universe"]: e["n_training_configs"] for e in load()["R3_local_training"]}
    assert sizes["A_diagonal_plus_nearest"] == 40      # 14 + 26
    assert sizes["B_plus_next_nearest"] == 64          # + 24


def test_wrong_sector_control_does_not_survive_local_training():
    """The decisive finding of R3, recorded so it cannot be quietly dropped."""
    by = load()["R3_by_control"]
    assert by["SPIN_WZW_WRONG_SECTOR"]["favouring_correct"] == 0
    assert by["SPIN_WZW_WRONG_SECTOR"]["against"] == 0
    # the shape-different controls do survive
    assert by["EXPONENT_SCRAMBLED"]["favouring_correct"] >= 2
    assert by["GENERIC"]["favouring_correct"] >= 2


def test_both_robustness_qualifiers_recorded_and_strict_one_reported():
    d = load()
    assert d["robustness_qualifier_by_declared_rule"]["value"] == "LOCAL_SIGNAL_ROBUST"
    assert d["robustness_qualifier_strict"]["value"] == "LOCAL_SIGNAL_SENSITIVE"
    assert d["robustness_qualifier"] == d["robustness_qualifier_strict"]["value"]
    assert "EITHER" in d["robustness_qualifier_by_declared_rule"]["caveat"]


# --- R4: diagonal audit -------------------------------------------------------

def test_diagonal_design_is_identical_across_all_representations():
    r = load()["R4_diagonal_audit"]
    assert r["delta_tau_is_zero_on_diagonal"]
    assert r["scaling_block_vanishes"]
    assert all(r["design_identical_across_representations"].values())
    assert all(v == 0.0 for v in r["max_design_difference_vs_correct"].values())
    assert "not from nonzero WZW features" in r["interpretation"]


# --- R5 / R6 ------------------------------------------------------------------

def test_statistical_language_note_forbids_device_generalisation():
    d = load()["R5_statistical_language"]
    assert d["not_independent_device_replications"]
    assert d["no_device_generalisation_claim"]
    note = (W2R / "R5_statistical_language.md").read_text()
    assert "not 210 independently fabricated devices" in note.replace("*", "")


def test_external_theory_note_is_interpretation_only():
    note = (W2R / "R6_external_theory_note.md").read_text()
    assert "No external curve" in note
    assert "training input" in note
    assert "does **not** license" in note


def test_original_w2_verdict_is_retained_unchanged():
    d = load()
    assert d["original_w2_verdict"] == "CHANNEL_WZW_SIGNAL_LOCAL"
    assert d["audit_only"] and d["frozen_w2_untouched"]
    assert not d["new_learner_or_target_introduced"]


def test_qualifiers_are_from_the_allowed_vocabularies():
    d = load()
    assert d["exponent_identifiability_qualifier"] in (
        "EXPONENT_LOCALLY_IDENTIFIED", "EXPONENT_LOCALLY_COMPATIBLE",
        "EXPONENT_NOT_IDENTIFIED", "EXPONENT_DISFAVORED")
    assert d["robustness_qualifier"] in (
        "LOCAL_SIGNAL_ROBUST", "LOCAL_SIGNAL_SENSITIVE",
        "LOCAL_SIGNAL_NOT_REPRODUCED")
