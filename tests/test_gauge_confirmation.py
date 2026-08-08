"""Tests for the final gauge-covariant transfer confirmation."""
from __future__ import annotations
import csv, json, math, sys
from pathlib import Path
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
C = ROOT / "campaigns" / "level_rank_gauge_transfer_confirmation_v1"
GAUGE = ROOT / "campaigns" / "level_rank_gauge_transfer_v1"
ATLAS = ROOT / "campaigns" / "level_rank_alignment_atlas_v1"
PAIRS = ["SU(5)_2 -> SU(2)_5", "SU(4)_3 -> SU(3)_4"]
METHODS = ["CERTIFIED", "BLIND_IDENTITY", "GREEDY_MSTAR", "WRONG_RANDOM"]
pytestmark = pytest.mark.skipif(not (C / "summary.json").exists(), reason="not run")


def load(n): return json.loads((C / n).read_text())
def rows(n):
    with (C / n).open() as fh: return list(csv.DictReader(fh))


# --- A. frozen quantities ------------------------------------------------------

def test_frozen_Q_and_m_star_are_reproduced_exactly():
    f = load("frozen_interface.json")
    assert f["SU(5)_2 -> SU(2)_5"]["Q"] == 3
    assert f["SU(5)_2 -> SU(2)_5"]["m_star"] == 2
    assert f["SU(4)_3 -> SU(3)_4"]["Q"] == 5
    assert f["SU(4)_3 -> SU(3)_4"]["m_star"] == 3


def test_theta_is_covariant_and_exact_at_zero_calibration():
    f = load("frozen_interface.json")
    for p in PAIRS:
        assert f[p]["theta_covariance_failures"] == 0
        assert f[p]["exact_transport_at_m0_mae"] == 0.0
        assert f[p]["gauge_invariance_from_5d025dc"]["all_gauges_covariant"]
        assert f[p]["gauge_invariance_from_5d025dc"]["all_invariants_preserved"]


def test_atlas_invariants_match_the_frozen_campaign():
    f = load("frozen_interface.json")
    ax = {r["pair"]: r for r in csv.DictReader((ATLAS / "alignment_complexity.csv").open())}
    for p, gl in zip(PAIRS, ["SU(2)_5 <-> SU(5)_2", "SU(3)_4 <-> SU(4)_3"]):
        assert f[p]["alignment_classes"] == int(ax[gl]["alignment_classes_B"])
        assert f[p]["m_star"] == int(ax[gl]["m_star"])
        assert f[p]["aut_order"] == int(ax[gl]["aut_order"])


def test_artifact_hashes_are_pinned_and_current():
    import hashlib
    f = load("frozen_interface.json")
    for p in PAIRS:
        for rel, h in f[p]["artifact_sha256"].items():
            base = ATLAS if rel.startswith("atlas/") else GAUGE
            path = base / rel.split("/", 1)[1]
            assert hashlib.sha256(path.read_bytes()).hexdigest() == h, rel


# --- B. model is frozen, not tuned ---------------------------------------------

def test_model_is_the_frozen_architecture_with_no_search():
    import run_level_rank_triple_learning_v1 as T
    m = load("manifest.json")["model"]
    assert m["encoder_width"] == T.H1_ and m["head_width"] == T.H2_
    assert m["epochs"] == T.EPOCHS and m["learning_rate"] == T.LR
    assert m["symmetric_triple_map"] and m["no_hyperparameter_search"]
    assert m["learned_adapter"] is False
    assert load("manifest.json")["declared_before_training"]["features"] == "full_local"


def test_symmetric_architecture_has_a_negligible_permutation_residual():
    for p in PAIRS:
        v = load("summary.json")["pairs"][p]["means"]
        for m in METHODS:
            assert v[m]["permutation_symmetry_residual"] < 1e-9


# --- C. repetitions and ensemble -----------------------------------------------

def test_repetition_counts_are_declared_and_realised():
    d = load("manifest.json")["declared_before_training"]
    assert d["split_seeds"] == [0, 1, 2, 3, 4] and d["init_seeds"] == [0, 1, 2, 3, 4]
    assert d["n_gauges_by_Q"] == {"3": 36, "5": 20}
    f = load("frozen_interface.json")
    r = rows("mlp_results.csv")
    for p in PAIRS:
        sub = [x for x in r if x["pair"] == p]
        n = f[p]["n_gauges_used"] * 25 * len(METHODS)
        assert len(sub) == n
        assert len({x["gauge"] for x in sub}) == f[p]["n_gauges_used"]
        assert len({x["split_seed"] for x in sub}) == 5
        assert len({x["init_seed"] for x in sub}) == 5


def test_gauge_ensemble_is_reused_from_the_frozen_campaign():
    src = json.loads((GAUGE / "gauge_trials.json").read_text())
    assert load("manifest.json")["gauge_ensemble_source"].endswith("gauge_trials.json")
    assert src["SU(3)_4 <-> SU(4)_3"]["canonical_gauge_forced"] is False


# --- D/E. methods and metrics --------------------------------------------------

def test_exactly_the_four_declared_methods_were_run():
    assert sorted({x["method"] for x in rows("mlp_results.csv")}) == sorted(METHODS)
    assert load("manifest.json")["declared_before_training"]["methods"] == METHODS


def test_all_primary_and_structural_metrics_are_present():
    r = rows("mlp_results.csv")[0]
    for f in ("target_mae", "target_rmse", "exact_rounded_accuracy", "support_accuracy",
              "pseudo_label_mae", "representative_variance", "permutation_symmetry_residual",
              "target_calibration_observations", "alignment_identified_mod_aut"):
        assert f in r


def test_certified_always_identifies_the_alignment_at_zero_cost():
    for x in rows("mlp_results.csv"):
        if x["method"] == "CERTIFIED":
            assert int(x["target_calibration_observations"]) == 0
            assert x["alignment_identified_mod_aut"] == "True"


# --- F. predeclared hypotheses -------------------------------------------------

def test_F1_certified_materially_beats_blind_identity():
    h = load("hypothesis_tests.json")["F1"]
    assert h["status"] == "PASS"
    for p in PAIRS:
        v = h["per_pair"][p]
        assert v["mean_difference"] > 0.02 and v["ci95"][0] > 0 and v["pass"]


def test_F2_certified_materially_beats_wrong_random():
    h = load("hypothesis_tests.json")["F2"]
    assert h["status"] == "PASS"
    for p in PAIRS:
        v = h["per_pair"][p]
        assert v["mean_difference"] > 0.02 and v["ci95"][0] > 0 and v["pass"]


def test_F3_greedy_at_m_star_is_equivalent_to_certified():
    h = load("hypothesis_tests.json")["F3"]
    assert h["declared_before_running"] and h["status"] == "PASS"
    for p in PAIRS:
        v = h["per_pair"][p]
        assert abs(v["mean_difference"]) <= 0.02
        assert v["ci95"][0] >= -0.02 and v["ci95"][1] <= 0.02
        assert v["identified_rate"] == 1.0


def test_F4_both_pairs_share_the_qualitative_ordering():
    h = load("hypothesis_tests.json")["F4"]
    assert h["status"] == "PASS"
    for p in PAIRS:
        m = h["per_pair"][p]["means"]
        assert m["CERTIFIED"] < m["BLIND_IDENTITY"] < m["WRONG_RANDOM"]
        assert abs(m["CERTIFIED"] - m["GREEDY_MSTAR"]) <= 0.02


def test_paired_effects_csv_matches_the_hypothesis_json():
    e = {(x["pair"], x["contrast"]): x for x in rows("paired_effects.csv")}
    h = load("hypothesis_tests.json")
    for p in PAIRS:
        assert float(e[(p, "BLIND_IDENTITY - CERTIFIED")]["mean"]) == pytest.approx(
            h["F1"]["per_pair"][p]["mean_difference"])
        assert float(e[(p, "WRONG_RANDOM - CERTIFIED")]["mean"]) == pytest.approx(
            h["F2"]["per_pair"][p]["mean_difference"])


# --- G. controls ---------------------------------------------------------------

def test_no_target_labels_leak_into_training_selection_or_alignment():
    c = load("summary.json")["controls"]["2_no_target_labels_in_training_selection_or_alignment"]
    assert c["pass"] and c["eval_excludes_calibration_triples"]
    assert "SOURCE" in c["teacher_labels"]
    assert "pseudo-labels" in c["student_labels"]
    for x in rows("mlp_results.csv"):
        if x["method"] != "GREEDY_MSTAR":
            assert int(x["target_calibration_observations"]) == 0


def test_greedy_spends_exactly_m_star_observations():
    c = load("summary.json")["controls"]["5_greedy_uses_exactly_m_star_observations"]
    ca = load("calibration_accounting.json")
    for p in PAIRS:
        assert c[p]["pass"] and c[p]["observed"] == [ca[p]["m_star"]]
        for x in rows("mlp_results.csv"):
            if x["pair"] == p and x["method"] == "GREEDY_MSTAR":
                assert int(x["target_calibration_observations"]) == ca[p]["m_star"]


def test_blind_identity_stays_convention_blind_and_wrong_random_avoids_theta():
    c = load("summary.json")["controls"]
    ca = load("calibration_accounting.json")
    for p in PAIRS:
        assert c["3_blind_identity_independent_of_canonical_labels"][p]["pass"]
        assert c["4_wrong_random_never_in_theta_class"][p]
        assert ca[p]["wrong_random_hit_theta"] == 0


def test_source_learner_beats_its_frozen_constant_baseline():
    c = load("summary.json")["controls"]["6_source_learner_beats_frozen_constant_baseline"]
    frozen = json.loads((GAUGE / "pair_learnability.json").read_text())["pairs"]
    for p, gl in zip(PAIRS, ["SU(2)_5 <-> SU(5)_2", "SU(3)_4 <-> SU(4)_3"]):
        assert c[p]["pass"] and c[p]["margin"] > 0.02
        assert c[p]["constant"] == pytest.approx(frozen[gl]["source_constant_baseline_mae"])


def test_paired_cells_share_splits_and_gauges():
    c = load("summary.json")["controls"]["7_same_splits_and_gauges_across_paired_methods"]
    assert c["pass"]
    assert c["paired_cells_per_contrast"] == c["expected"]


def test_no_reverse_or_canonical_label_analysis_was_introduced():
    c = load("summary.json")["controls"]["8_no_reverse_or_canonical_label_analysis_introduced"]
    assert c["pass"]
    assert sorted(c["methods_run"]) == sorted(METHODS)
    assert all(v is False for v in c["canonical_gauge_in_ensemble"].values())


def test_class_lookup_is_verified_by_an_explicit_relabelled_rerun():
    e = load("class_lookup_check.json")
    for p in PAIRS:
        assert e[p]["checked"] >= 4 and e[p]["all_agree"]
    assert all(load("summary.json")["controls"][
        "9_class_lookup_verified_by_explicit_relabelled_rerun"].values())


# --- H. stopping rule ----------------------------------------------------------

def test_stopping_rule_and_verdict_are_recorded():
    s = load("summary.json")
    assert s["final_learning_experiment"] and "no further" in s["stopping_rule"]
    assert s["verdict"] in ("PROMOTE_GAUGE_RANDOMIZED_LEARNING_RESULT",
                            "PAIR_SPECIFIC_EVIDENCE", "RETAIN_EXACT_RESULT_ONLY")
    assert s["controls"]["all_controls_pass"]
    assert s["no_duality_claimed"] and s["no_new_conceptual_claims"]
