"""Gate W0A: frozen Benchmark F / Benchmark X regressions."""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
CAMP = ROOT / "campaigns" / "wzw_realdata_benchmark_v1"
FREEZE = CAMP / "benchmark_freeze.json"
MEAS = ROOT / "external_data" / "derived" / "benchmark_F_measurements.csv"
pytestmark = pytest.mark.skipif(not FREEZE.exists(), reason="freeze not run")


def load():
    return json.loads(FREEZE.read_text())


# --- regimes ------------------------------------------------------------------

def test_the_three_regimes_are_defined_and_distinct():
    d = load()["regime_definitions"]
    assert set(d) == {"2CK_SYMMETRIC_FIXEDPOINT_ARM",
                      "3CK_SYMMETRIC_FIXEDPOINT_ARM", "CROSSOVER_ASYMMETRIC"}
    assert "tau_2 = 0" in d["2CK_SYMMETRIC_FIXEDPOINT_ARM"]
    assert "crossover" in d["CROSSOVER_ASYMMETRIC"].lower()


def test_asymmetric_grid_is_not_called_a_fixed_point_sample():
    x = load()["benchmark_X"]
    assert "NOT independent realisations" in x["interpretation"]
    assert x["configurations"] == 182


def test_symmetric_arms_have_equal_and_small_tuning_counts():
    c = load()["regime_census"]
    assert c["2CK_SYMMETRIC_FIXEDPOINT_ARM"]["configurations"] == 14
    assert c["3CK_SYMMETRIC_FIXEDPOINT_ARM"]["configurations"] == 14


# --- deduplication ------------------------------------------------------------

def test_repeated_panel_measurements_are_collapsed_without_conflict():
    d = load()["deduplication"]
    assert d["collisions_collapsed"] > 0
    assert d["value_conflicts"] == [], d["value_conflicts"]


def test_benchmark_F_counts_unique_measurements_not_panel_repeats():
    bf = load()["benchmark_F"]
    assert bf["unique_measurements"] == 224
    assert bf["observations_per_arm"] == {
        "2CK_SYMMETRIC_FIXEDPOINT_ARM": 112,
        "3CK_SYMMETRIC_FIXEDPOINT_ARM": 112}
    with MEAS.open() as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 224
    keys = {(r["g_label"], r["tau1"], r["tau2"], r["T_canonical_mK"]) for r in rows}
    assert len(keys) == 224, "duplicate measurement survived into Benchmark F"


# --- observable consistency ---------------------------------------------------

def test_each_arm_uses_a_single_consistent_observable():
    bf = load()["benchmark_F"]
    assert bf["arms"] == {"2CK_SYMMETRIC_FIXEDPOINT_ARM": "G_13",
                          "3CK_SYMMETRIC_FIXEDPOINT_ARM": "G_123"}
    with MEAS.open() as fh:
        for r in csv.DictReader(fh):
            assert r["g_label"] == bf["arms"][r["regime"]]


def test_fig6_G13_rows_at_the_symmetric_3CK_tuning_are_excluded():
    ex = load()["benchmark_F"]["excluded_rows"]
    assert ex["count"] == 84
    assert "different observable" in ex["reason"]


# --- splits -------------------------------------------------------------------

def test_no_row_level_random_split_and_no_configuration_leakage():
    a = load()["leakage_audit"]
    assert a["no_row_level_random_split"]
    assert a["each_configuration_in_exactly_one_fold"]
    folds = load()["benchmark_F"]["folds"]
    seen = set()
    for cfgs in folds.values():
        assert not (seen & set(cfgs))
        seen |= set(cfgs)
    assert len(seen) == load()["benchmark_F"]["configurations"] == 28


def test_primary_task_trains_only_above_the_cut():
    bf = load()["benchmark_F"]
    assert load()["predeclared"]["T_cut_mK"] == 18.0
    assert bf["warm_observations"] + bf["cold_observations"] == bf["unique_measurements"]
    assert bf["warm_observations"] == 140 and bf["cold_observations"] == 84
    for f in bf["primary_task"]["folds"]:
        assert f["train_observations"] > 0
        assert f["test_cold_seen_config"] + f["test_cold_heldout_config"] > 0


def test_every_fold_holds_out_both_arms():
    for f in load()["benchmark_F"]["primary_task"]["folds"]:
        assert f["heldout_2CK"] > 0 and f["heldout_3CK"] > 0


# --- fair comparison / leakage ------------------------------------------------

def test_channel_count_is_shared_with_every_representation():
    c = load()["fair_comparison_contract"]
    assert "k" in c["shared_experimental_inputs"]
    for name in ("GENERIC", "GLOBAL_SU2"):
        assert "k" in c["representations"][name]["depends_on_k_only"]
    assert "no representation may win merely" in c["contract"]


def test_affine_representation_has_input_dependent_terms():
    ac = load()["fair_comparison_contract"]["representations"]["AFFINE_CORRECT"]
    assert ac["level_only_terms"] and ac["input_dependent_terms"]
    joined = " ".join(ac["input_dependent_terms"])
    assert "T" in joined and "tau" in joined


def test_global_su2_carries_no_level_dependent_terms():
    g = load()["fair_comparison_contract"]["representations"]["GLOBAL_SU2"]
    assert g["level_dependent_terms"] == []


def test_wrong_level_control_is_mandatory_and_swaps_k():
    w = load()["fair_comparison_contract"]["representations"]["AFFINE_WRONG_K"]
    assert w["mandatory"] and "k=2 <-> k=3" in w["swap"]


def test_analytic_exponent_is_quarantined_in_a_separate_baseline():
    a = load()["leakage_audit"]
    assert a["analytic_exponent_excluded_from_AFFINE_CORRECT"]
    assert a["cft_scaling_is_a_separate_baseline"]
    cft = load()["fair_comparison_contract"]["representations"]["CFT_SCALING"]
    assert cft["excluded_from_affine"]


def test_fitted_kondo_temperature_never_becomes_a_feature():
    assert load()["leakage_audit"]["fitted_T_kondo_excluded_from_features"]
    inputs = load()["fair_comparison_contract"]["shared_experimental_inputs"]
    assert not any("kondo" in s.lower() or "T_K" == s for s in inputs)


def test_no_hyperparameter_search_before_the_first_frozen_run():
    d = load()["fair_comparison_contract"]["downstream"]
    assert d["one_matched_small_architecture"]
    assert d["hyperparameter_search_before_first_frozen_run"] is False


# --- statistical unit / endpoints ---------------------------------------------

def test_statistical_unit_is_the_device_tuning():
    s = load()["statistical_unit"]
    assert s["primary_unit"] == "device tuning (configuration_id)"
    assert s["independent_units_total"] == 28
    assert s["independent_units_per_arm"] == {
        "2CK_SYMMETRIC_FIXEDPOINT_ARM": 14, "3CK_SYMMETRIC_FIXEDPOINT_ARM": 14}
    assert "never" in s["confidence_intervals"]
    assert len(s["predeclared_paired_comparisons"]) >= 3


def test_sample_efficiency_fractions_are_preserved_as_a_primary_endpoint():
    p = load()["predeclared"]
    assert p["subsample_fractions"] == [0.25, 0.50, 0.75, 1.00]
    assert p["sample_efficiency_is_a_primary_endpoint"]
    assert p["hypothesis_may_be_low_data_advantage_only"]


def test_nothing_was_trained_in_this_gate():
    assert load()["training_performed"] is False
    assert load()["benchmark_X"]["status"] == "FROZEN_NOT_TRAINED_IN_W0A"
