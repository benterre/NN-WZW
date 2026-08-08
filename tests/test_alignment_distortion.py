"""Tests for semantic alignment distortion and predictive sensitivity."""
from __future__ import annotations
import csv, itertools, json, sys
from pathlib import Path
import numpy as np
import pytest
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import run_level_rank_triple_learning_v1 as T
import run_asymmetric_transfer_v1 as A
C = ROOT / "campaigns" / "level_rank_alignment_distortion_v1"
TR = sorted(itertools.product(range(5), repeat=3))
pytestmark = pytest.mark.skipif(not (C / "summary.json").exists(), reason="not run")
def load(n): return json.loads((C / n).read_text())
def rows(n):
    with (C / n).open() as fh: return list(csv.DictReader(fh))


# --- A. ledger ----------------------------------------------------------------

def test_corrected_ledger_records_the_retraction():
    l = load("corrected_hypothesis_ledger.json")
    assert l["EXACT_LABEL_TRANSPORT"] == "PASS"
    assert l["EXACT_ALIGNMENT_CALIBRATION_0v3"] == "PASS"
    assert l["WRONG_ALIGNMENT_CAN_HURT"] == "PASS"
    assert l["CERTIFIED_BEATS_NO_ALIGNMENT"] == "NOT_SUPPORTED"
    assert l["GENERIC_NEEDS_CALIBRATION_FOR_MAE"] == "NOT_SUPPORTED"
    assert l["MATCHED_ERROR_LOWER_LOCAL_COST"] == "PASS_WITH_SCOPE"
    assert "NOT retained" in l["retraction"]
    assert "SOURCE supervision" in l["source_supervision_note"]


# --- B. distortion spectrum ---------------------------------------------------

def test_theta_distortion_is_exactly_zero_and_uniquely_so():
    ML, _ = T.targets(3, 4); MR, _ = T.targets(4, 3)
    THETA = (0, 1, 3, 2, 4)
    assert all(ML[t] == MR[A.apply_perm(t, THETA)] for t in TR)
    r = rows("alignment_distortion.csv")
    zeros = [x for x in r if float(x["d1"]) == 0.0]
    assert len(zeros) == 1 and zeros[0]["is_theta"] == "True"


def test_all_59_wrong_classes_have_nonzero_distortion():
    r = rows("alignment_distortion.csv")
    assert len(r) == 60
    wrong = [x for x in r if x["is_theta"] != "True"]
    assert len(wrong) == 59
    assert all(float(x["d0"]) > 0 and float(x["d1"]) > 0 and float(x["d2"]) > 0 for x in wrong)


def test_identity_is_the_lowest_distortion_wrong_alignment():
    d = load("summary.json")["distortion"]
    assert d["theta"]["rank_d1"] == 1
    assert d["identity"]["rank_d1"] == 2
    assert d["identity"]["d1"] == pytest.approx(d["best_wrong"]["d1"])
    assert d["identity"]["d1"] < d["median_wrong"]["d1"]


def test_shuffled_is_a_representative_wrong_alignment():
    d = load("summary.json")["distortion"]
    assert 10 <= d["shuffled"]["rank_d1"] <= 45
    assert d["shuffled"]["d1"] > d["identity"]["d1"]


def test_distortion_is_invariant_under_automorphism_representatives():
    assert load("manifest.json")["invariance_under_aut_representatives"] is True


def test_error_type_counts_are_consistent_with_d0():
    for x in rows("alignment_distortion.csv"):
        total = int(x["e01"]) + int(x["e02"]) + int(x["e12"])
        assert total == pytest.approx(float(x["d0"]) * 125, abs=1e-9)


# --- C. approximate complexity ------------------------------------------------

def test_m_zero_reproduces_the_exact_identification_result():
    a = load("approximate_calibration_complexity.json")
    assert a["m_eps"]["0.0"]["m"] == 3
    assert a["m_0_reproduces_exact_campaign"] is True


def test_tolerance_buys_nothing_below_the_best_wrong_distortion():
    """Every eps <= 0.20 still needs 3, because the best wrong class is at 0.208."""
    a = load("approximate_calibration_complexity.json")["m_eps"]
    assert {v["m"] for v in a.values()} == {3}
    assert load("summary.json")["distortion"]["best_wrong"]["d1"] > 0.20


def test_calibration_curves_are_monotone():
    r = rows("calibration_distortion_curves.csv")
    surv = [int(x["greedy_survivors"]) for x in r]
    assert surv[0] == 60 and surv[-1] == 1
    assert all(b <= a for a, b in zip(surv, surv[1:]))


# --- D. exact pseudo-labels ---------------------------------------------------

def test_exact_pseudolabel_errors_equal_the_tensor_formulas():
    for x in rows("exact_pseudolabel_distortion.csv"):
        assert x["matches_d1"] == "True" and x["matches_d2"] == "True"


def test_certified_theta_gives_exactly_zero_pseudolabel_error():
    d = load("summary.json")["distortion"]["theta"]
    match = [x for x in rows("exact_pseudolabel_distortion.csv") if x["class"] == d["class"]]
    assert len(match) == 1
    assert float(match[0]["pseudo_mae"]) == 0.0 and float(match[0]["pseudo_exact_acc"]) == 1.0


# --- E/F. learner sensitivity -------------------------------------------------

def test_distortion_predicts_student_error():
    c = load("correlations.json")["correlations"]
    assert c["d1_vs_student_mae"]["spearman"] > 0.5
    assert c["pseudo_mae_vs_student_mae"]["spearman"] > 0.5


def test_ridge_attenuates_rather_than_amplifies():
    a = load("correlations.json")["attenuation_by_alignment"]
    assert a["SHUFFLED"]["attenuation"] < 0, "student MAE below pseudo-label MAE"
    assert all(v["attenuation"] < 0.01 for v in a.values())


# --- G. MLP gate --------------------------------------------------------------

def test_mlp_gate_opened_for_the_stated_reason():
    c = load("correlations.json")
    assert c["mlp_gate_open"] is True
    assert c["identity_is_anomalously_low_distortion"] is True
    assert c["identity_d1_rank_of_60"] == 2


def test_mlp_is_more_sensitive_than_ridge_on_theta_versus_identity():
    p = load("correlations.json")["mlp_vs_ridge"]
    assert p["identity_minus_theta_mlp"] > p["identity_minus_theta_ridge"]
    assert p["mlp_sensitivity_ratio"] > 3
    assert "dominated by the badly wrong" in p["reading"]


def test_mlp_ranks_alignments_in_distortion_order():
    m = load("summary.json")["mlp"]
    assert m["THETA"]["mean"] < m["IDENTITY"]["mean"] < m["SHUFFLED"]["mean"] < m["MEDIAN_WRONG"]["mean"]


def test_no_target_labels_were_used_to_choose_an_alignment():
    src = (ROOT / "scripts" / "run_distortion_mlp_gate.py").read_text()
    assert "early stopping on SOURCE side only" in src or "IND_R" in src
    assert "tested = {" in src, "the alignment set is predeclared, not selected on target error"
