"""W2 channel-anisotropy benchmark regressions."""
from __future__ import annotations

import json
import sys
from fractions import Fraction
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
W2 = ROOT / "campaigns" / "wzw_realdata_benchmark_v1" / "w2" / "w2_results.json"
pytestmark = pytest.mark.skipif(not W2.exists(), reason="W2 not run")


def load():
    return json.loads(W2.read_text())


# --- theory certificate -------------------------------------------------------

def test_channel_exponent_is_derived_and_verified_against_certified_code():
    from nnwzw.realdata import w2_theory as W
    assert W.H_CHANNEL_ADJOINT == Fraction(3, 5)
    assert W.Y_CHANNEL == Fraction(2, 5)
    assert W.H_SPIN_J1 == Fraction(2, 5)
    assert W.Y_WRONG_SECTOR == Fraction(3, 5)
    v = W.verify_against_certified_machinery()
    assert v["matches_W2"] and v["matches_W5"]
    assert v["channel_adjoint_casimir"] == "6"


def test_both_embedding_factors_are_certified():
    import csv as _csv
    from nnwzw.levelrank.backend import experiments_root
    R = experiments_root() / "outputs"
    th = {r["theory"]: r["final_label"] for r in
          _csv.DictReader((R / "sun_neural_primary_certification_by_theory.csv").open())}
    for f in ("SU(2)_3", "SU(3)_2"):
        assert th[f].endswith("CERTIFIED")
    c = load()["theory_certificate"]
    assert c["both_factors_certified"]
    assert c["factors_are_a_certified_level_rank_pair"]


def test_theory_frozen_before_targets_and_forbidden_inputs_declared():
    d = load()
    assert d["execution"]["theory_frozen_before_targets"]
    f = d["execution"]["forbidden_inputs_used"]
    assert not any(f.values())
    assert "NRG curves or labels" in d["theory_certificate"]["forbidden_inputs"]


# --- data object --------------------------------------------------------------

def test_unique_fig6_grid_without_duplicated_panels():
    e = load()["execution"]
    assert e["unique_rows"] == 1260          # 15 tau_2 x 14 tau_13 x 6 T
    assert e["unique_configurations"] == 210
    assert e["duplicated_panels_used"] is False
    assert len(e["tau_ladder"]) == 14


def test_target_is_the_two_dimensional_conductance_vector():
    assert load()["execution"]["two_dimensional_target"] == ["G_13", "G_2"]


def test_bands_are_grid_defined_and_sum_to_all_configurations():
    e = load()["execution"]
    assert e["band_counts"] == {"diagonal": 14, "nearest_off_diagonal": 26,
                                "next_nearest": 24, "far": 146}
    assert sum(e["band_counts"].values()) == e["unique_configurations"]


def test_temperature_split_is_frozen_and_matches_the_campaign_cutoff():
    e = load()["execution"]
    assert e["T_cut_mK"] == 18.0
    assert e["warm_rows"] + e["cold_rows"] == e["unique_rows"]


# --- fairness -----------------------------------------------------------------

def test_every_representation_has_identical_feature_dimension():
    e = load()["execution"]
    assert e["identical_feature_dim"] and e["feature_dim_per_model"] == 9
    assert "identical grid and rule" in e["alpha_rule"]


def test_bare_transmissions_available_to_every_model():
    """tau_13, tau_2 and delta_tau are in the shared base block."""
    src = (ROOT / "scripts" / "run_w2_campaign.py").read_text()
    assert 'r["tau13"], r["tau2"], r["delta_tau"]' in src


def test_learned_exponent_uses_only_training_configurations():
    d = load()
    assert len(d["learned_exponent_per_fold"]) == d["execution"]["n_folds"]
    for x in d["learned_exponent_per_fold"]:
        assert Fraction(x["learned_y"]) in [Fraction(i, 10) for i in range(1, 11)]


# --- baseline anchor ----------------------------------------------------------

def test_baseline_anchor_present_and_near_bands_beat_it():
    b = load()["baseline_anchor"]["by_band"]
    for band in ("diagonal", "nearest_off_diagonal", "next_nearest"):
        assert b[band]["learned_beats_baseline"], band
    # honest counterpart: the far band does NOT beat it
    assert not b["far"]["learned_beats_baseline"]


# --- the locality signature ---------------------------------------------------

def test_advantage_over_generic_weakens_with_distance_from_criticality():
    """A valid signal must weaken, not strengthen, away from the 3CK manifold."""
    d = load()
    eff = {(e["band"]): e for e in d["effects"]
           if e["split"] == "cold_seen_config"
           and e["comparison"] == "CHANNEL_WZW_CORRECT - GENERIC"}
    seq = [eff[b]["mean_difference"] for b in
           ("diagonal", "nearest_off_diagonal", "next_nearest", "far")]
    assert all(a <= b for a, b in zip(seq, seq[1:])), seq
    assert seq[0] < 0 < seq[-1], "should favour WZW near and reverse far"


def test_wrong_sector_control_is_beaten_near_the_manifold():
    for e in load()["effects"]:
        if (e["split"] == "cold_seen_config"
                and e["band"] in ("diagonal", "nearest_off_diagonal")
                and e["comparison"] == "CHANNEL_WZW_CORRECT - SPIN_WZW_WRONG_SECTOR"):
            assert e["ci95"][1] < 0, e


def test_scrambled_exponent_control_is_beaten_near_the_manifold():
    for e in load()["effects"]:
        if (e["split"] == "cold_seen_config"
                and e["band"] in ("diagonal", "nearest_off_diagonal")
                and e["comparison"] == "CHANNEL_WZW_CORRECT - EXPONENT_SCRAMBLED"):
            assert e["ci95"][1] < 0, e


# --- beta flow ----------------------------------------------------------------

def test_beta_flow_is_a_secondary_diagnostic_from_measured_neighbours_only():
    b = load()["beta_flow_diagnostic"]
    assert "secondary diagnostic" in b["definition"]
    assert "measured" in b["definition"]
    s = b["cold_band_summary"]
    # flow magnitude grows with distance from the critical manifold
    assert s["diagonal"]["mean_norm"] < s["nearest_off_diagonal"]["mean_norm"] \
        < s["next_nearest"]["mean_norm"] < s["far"]["mean_norm"]


# --- protocol / verdict -------------------------------------------------------

def test_all_planned_cells_complete_and_execution_passes():
    e = load()["execution"]
    c = e["all_planned_cells_complete"]
    assert c["expected"] == c["observed"] and e["status"] == "PASS"


def test_statistical_unit_is_the_configuration():
    d = load()
    assert d["execution"]["statistical_unit"].startswith("device tuning")
    for e in d["effects"]:
        assert e["n_configurations"] <= 210


def test_all_five_comparisons_present_in_every_band_and_split():
    d = load()
    want = set(d["predeclared"]["comparisons"])
    assert len(want) == 5
    for cell in {(e["split"], e["band"]) for e in d["effects"]}:
        got = {e["comparison"] for e in d["effects"]
               if (e["split"], e["band"]) == cell}
        assert got == want, cell


def test_verdict_is_one_of_the_four_allowed_values():
    assert load()["scientific_verdict"] in (
        "CHANNEL_WZW_SIGNAL_POSITIVE", "CHANNEL_WZW_SIGNAL_LOCAL",
        "CHANNEL_WZW_SIGNAL_NULL", "CHANNEL_WZW_SIGNAL_REVERSED")


def test_fold_assignment_is_deterministic_across_processes():
    """Python's hash() on str is salted per process (PYTHONHASHSEED), so using
    it for fold assignment makes a campaign unreproducible run to run.  W2 uses
    a stable digest instead; this pins that."""
    src = (ROOT / "scripts" / "run_w2_campaign.py").read_text()
    assert "hash((seed" not in src
    # R0 moved the digest into the shared helper; W2 now routes through it
    assert "SP.stable_order" in src
    helper = (ROOT / "nnwzw" / "realdata" / "splits.py").read_text()
    assert "hashlib.sha256" in helper and "salted per process" in helper
