"""Tests for gauge-randomized certified alignment transfer."""
from __future__ import annotations
import csv, itertools, json, math, sys
from pathlib import Path
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
C = ROOT / "campaigns" / "level_rank_gauge_transfer_v1"
ATLAS = ROOT / "campaigns" / "level_rank_alignment_atlas_v1"
PAIRS = ["SU(2)_3 <-> SU(3)_2", "SU(2)_4 <-> SU(4)_2",
         "SU(2)_5 <-> SU(5)_2", "SU(3)_4 <-> SU(4)_3"]
LEARNABLE = ["SU(2)_5 <-> SU(5)_2", "SU(3)_4 <-> SU(4)_3"]
pytestmark = pytest.mark.skipif(not (C / "summary.json").exists(), reason="not run")


def load(n): return json.loads((C / n).read_text())
def rows(n):
    with (C / n).open() as fh: return list(csv.DictReader(fh))


# --- A/B. gauge covariance and invariance --------------------------------------

def test_gauge_covariance_holds_on_every_trial():
    inv = load("gauge_invariance.json")
    for p in PAIRS:
        assert inv[p]["covariance_failures"] == []
        assert inv[p]["all_gauges_covariant"]
    assert load("hypothesis_tests.json")["G1_gauge_covariance"]["status"] == "PASS"


def test_transformed_theta_is_the_conjugated_bridge():
    """Theta^sigma = sigma_R o Theta o sigma_L^-1, checked directly."""
    import run_gauge_transfer_v1 as G
    for label, L, R in G.PAIRS:
        pair = G.load_pair(label, L, R)
        Q, theta, ML, MR = pair["Q"], pair["theta"], pair["ML"], pair["MR"]
        import numpy as np
        trials = load("gauge_trials.json")[label]["trials"][:12]
        for sL, sR in trials:
            sL, sR = tuple(sL), tuple(sR)
            sLi, sRi = G.inv(sL), G.inv(sR)
            th = G.comp(sR, G.comp(theta, sLi))
            MLs = ML[np.ix_(sLi, sLi, sLi)]
            MRs = MR[np.ix_(sRi, sRi, sRi)]
            assert np.array_equal(MLs, MRs[np.ix_(th, th, th)])


def test_all_atlas_invariants_survive_every_gauge():
    inv = load("gauge_invariance.json")
    ax = {r["pair"]: r for r in csv.DictReader((ATLAS / "alignment_complexity.csv").open())}
    for p in PAIRS:
        assert inv[p]["invariance_failures"] == []
        assert inv[p]["all_invariants_preserved"]
        ref = inv[p]["reference"]
        assert ref["B"] == int(ax[p]["alignment_classes_B"])
        assert ref["m_star"] == int(ax[p]["m_star"])
        assert ref["aut_order"] == int(ax[p]["aut_order"])
        assert ref["H"] == pytest.approx(float(ax[p]["H_align_bits"]))


def test_calibration_survivor_trace_is_gauge_independent():
    inv = load("gauge_invariance.json")
    for p in PAIRS:
        assert inv[p]["greedy_survivor_trace_constant_over_gauges"]
        tr = inv[p]["greedy_survivor_trace_reference"]
        assert tr[-1] == 1 and all(b <= a for a, b in zip(tr, tr[1:]))


# --- C. ensemble ---------------------------------------------------------------

def test_gauge_ensemble_is_declared_and_not_biased_towards_the_canonical_labels():
    t = load("gauge_trials.json")
    for p in PAIRS:
        assert t[p]["canonical_gauge_forced"] is False
        assert t[p]["n_trials"] == len(t[p]["trials"])
        if t[p]["mode"] == "full_enumeration":
            assert t[p]["n_trials"] == t[p]["universe"]
        else:
            assert t[p]["n_trials"] >= 200
    assert t["SU(3)_4 <-> SU(4)_3"]["universe"] == 14400


# --- D/E. exact transport ------------------------------------------------------

def test_certified_is_exact_at_zero_target_calibration_in_every_gauge():
    r = [x for x in rows("exact_transport.csv") if x["method"] == "CERTIFIED"]
    assert r
    for x in r:
        assert float(x["pseudo_label_mae"]) == 0.0
        assert float(x["exact_transported_label_accuracy"]) == 1.0
        assert float(x["support_accuracy"]) == 1.0
        assert int(x["target_calibration_observations"]) == 0
        assert x["identified_mod_aut"] == "True"


def test_greedy_is_exact_by_m_star_and_not_before_on_average():
    g5 = load("hypothesis_tests.json")["G5_designed_calibration_advantage"]["per_pair"]
    for p in PAIRS:
        assert g5[p]["greedy_identified_rate_at_m_star"] == 1.0
        curve = g5[p]["greedy_rate_curve"]
        assert curve[str(0)] < 1.0


def test_exact_transport_metrics_equal_the_tensor_distortion():
    assert load("summary.json")["controls"]["8_exact_transport_agrees_with_tensor_distortion"]
    for x in rows("exact_transport.csv")[:500]:
        assert float(x["pseudo_label_mae"]) == pytest.approx(float(x["d1"]), abs=1e-12)


def test_blind_identity_matches_the_gauge_averaged_wrong_alignment_distribution():
    """The mission's structural claim, tested rather than assumed."""
    inv = load("gauge_invariance.json")
    for p in PAIRS[:3]:                       # exhaustive gauge group
        assert inv[p]["blind_identity_total_variation_from_uniform"] == 0.0
        assert inv[p]["blind_identity_mean_d1"] == pytest.approx(
            inv[p]["uniform_over_classes_mean_d1"], abs=1e-12)
        assert inv[p]["blind_identity_is_theta_rate"] == pytest.approx(
            inv[p]["blind_identity_theta_rate_expected_if_uniform"])
    p = PAIRS[3]                              # sampled gauge group
    assert abs(inv[p]["blind_identity_mean_d1"] - inv[p]["uniform_over_classes_mean_d1"]) < 0.05


def test_random_calibration_reproduces_the_atlas_curves():
    g5 = load("hypothesis_tests.json")["G5_designed_calibration_advantage"]
    for p in PAIRS:
        assert g5["per_pair"][p]["reproduces_atlas_curve"]
        assert g5["per_pair"][p]["max_abs_z_vs_atlas_curve"] <= g5["curve_comparison"][
            "z_critical_bonferroni_5pct"]


def test_unique_identification_is_kept_apart_from_lucky_selection():
    g5 = load("hypothesis_tests.json")["G5_designed_calibration_advantage"]["per_pair"]
    for p in PAIRS:
        uniq = g5[p]["random_unique_identification_curve"]
        sel = g5[p]["random_selected_is_theta_curve"]
        assert all(sel[m] >= uniq[m] - 1e-12 for m in uniq)
        assert uniq["0"] == 0.0


# --- F. learnability gate ------------------------------------------------------

def test_learnability_gate_is_pair_specific_and_uses_the_right_baseline():
    pl = load("pair_learnability.json")
    assert pl["threshold"] == 0.02
    verdicts = {k: v["verdict"] for k, v in pl["pairs"].items()}
    assert sorted(k for k, v in verdicts.items() if v == "LEARNABLE") == LEARNABLE
    for v in pl["pairs"].values():
        assert v["margin"] == pytest.approx(v["source_constant_baseline_mae"] - v["source_mae"])
        assert (v["verdict"] == "LEARNABLE") == (v["margin"] > 0.02)


def test_exact_results_cover_every_pair_including_the_unlearnable_ones():
    c = load("summary.json")["controls"]["10_skipped_neural_pairs_present_in_exact_results"]
    assert c["pass"]
    assert sorted(c["exact_pairs"]) == sorted(PAIRS)
    assert sorted(c["neural_pairs"]) == LEARNABLE


# --- G/H. neural transfer and hypotheses ---------------------------------------

def test_certified_beats_blind_identity_materially_on_learnable_pairs():
    g4 = load("hypothesis_tests.json")["G4_learned_transfer_advantage"]
    assert g4["status"] == "PASS"
    for p in LEARNABLE:
        v = g4["per_pair"][p]
        assert v["material"] and v["bootstrap_ci95"][0] >= 0.02
        assert v["certified_mae"] < v["blind_identity_mae"]
        assert v["other_methods"][f"GREEDY_0"] > v["other_methods"]["CERTIFIED"]


def test_greedy_at_m_star_matches_certified_downstream():
    g4 = load("hypothesis_tests.json")["G4_learned_transfer_advantage"]["per_pair"]
    for p in LEARNABLE:
        om = g4[p]["other_methods"]
        star = [k for k in om if k.startswith("GREEDY_") and k != "GREEDY_0"][0]
        assert om[star] == pytest.approx(om["CERTIFIED"], abs=1e-9)


def test_all_five_hypotheses_pass():
    h = load("summary.json")["hypotheses"]
    assert h == {"G1": "PASS", "G2": "PASS", "G3": "PASS", "G4": "PASS", "G5": "PASS"}


def test_G3_is_an_exact_semantic_result_not_a_learning_one():
    g3 = load("hypothesis_tests.json")["G3_zero_calibration_semantic_advantage"]
    assert g3["status"] == "PASS"
    for p in PAIRS:
        v = g3["per_pair"][p]
        assert v["certified"] == 0.0
        assert v["beats_blind"] and v["beats_wrong_random"]
        assert v["certified_calibration_observations"] == 0


# --- I. distortion-controlled --------------------------------------------------

def test_equal_distortion_classes_still_differ_downstream():
    s = load("summary.json")["pairs"]
    big = s["SU(3)_4 <-> SU(4)_3"]["distortion_controlled"]
    assert big["max_spread_at_identical_d1"] > 0.02
    assert s["SU(2)_5 <-> SU(5)_2"]["distortion_controlled"]["max_spread_at_identical_d1"] > 0.02


def test_d1_band_ordering_does_not_always_hold():
    s = load("summary.json")["pairs"]
    fails = [p for p in PAIRS if s[p]["distortion_controlled"]["d1_band_ordering_holds"] is False]
    assert fails, "the campaign must not claim d1 orders downstream error"
    assert "SU(3)_4 <-> SU(4)_3" in fails


def test_every_alignment_class_has_a_distortion_controlled_row():
    d = rows("distortion_controlled.csv")
    per = {}
    for r in d:
        per.setdefault(r["pair"], []).append(r)
    ax = {r["pair"]: r for r in csv.DictReader((ATLAS / "alignment_complexity.csv").open())}
    for p in PAIRS:
        assert len(per[p]) == int(ax[p]["alignment_classes_B"])
        assert sum(1 for r in per[p] if r["is_theta"] == "True") == 1


# --- J. controls ---------------------------------------------------------------

def test_identity_is_never_used_as_a_privileged_baseline():
    s = load("summary.json")
    assert s["identity_not_used_as_privileged_baseline"]
    c = s["controls"]["4_blind_identity_not_secretly_theta"]
    for p in PAIRS:
        assert c[p]["pass"]
        assert c[p]["coincidence_rate"] == pytest.approx(c[p]["expected_if_uniform"], abs=0.05)


def test_wrong_random_never_lands_on_theta():
    assert all(load("summary.json")["controls"]["5_wrong_random_excludes_theta_class"].values())


def test_calibration_reads_are_budgeted_and_audited():
    c = load("summary.json")["controls"]["6_calibration_never_reads_target_evaluation_labels"]
    assert all(c["oracle_reads_within_budget"].values())
    assert c["certified_reads_zero"]
    assert "CERTIFIED" in c["zero_read_methods"] and "BLIND_IDENTITY" in c["zero_read_methods"]
    for x in rows("exact_transport.csv"):
        assert int(x["target_calibration_observations"]) <= int(x["budget_m"])


def test_neural_gauge_lookup_is_verified_not_assumed():
    e = load("neural_gauge_lookup_check.json")
    for p in LEARNABLE:
        assert e[p]["checked"] >= 4 and e[p]["all_agree"]
    assert load("summary.json")["controls"]["11_neural_gauge_lookup_verified_explicitly"]["pass"]


def test_all_controls_pass_and_no_duality_claimed():
    s = load("summary.json")
    assert s["controls"]["all_controls_pass"]
    assert s["no_duality_claimed"]
