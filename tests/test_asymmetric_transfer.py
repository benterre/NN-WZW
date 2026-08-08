"""Tests for the asymmetric level-rank label transport campaign."""
from __future__ import annotations
import csv, itertools, json, sys
from pathlib import Path
import numpy as np
import pytest
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import run_asymmetric_transfer_v1 as A
import run_level_rank_triple_learning_v1 as T
C = ROOT / "campaigns" / "level_rank_asymmetric_transfer_v1"
pytestmark = pytest.mark.skipif(not (C / "summary.json").exists(), reason="not run")
def load(n): return json.loads((C / n).read_text())


# --- A. frozen interface ------------------------------------------------------

def test_frozen_interface_gates_and_constants():
    f = load("frozen_interface.json")
    assert f["all_gates_pass"] and f["triple_relation_125_of_125"] is True
    assert f["theta"] == [0, 1, 3, 2, 4] and f["theta_is_involution"] is True
    assert f["aut_order"] == 2 and f["alignment_classes"] == 60
    assert f["minimum_calibration_size"] == 3
    assert f["mae_constant_baseline"] == 0.432
    assert f["predeclared_effect_threshold"] == 0.02


def test_corrected_baseline_is_not_the_old_mean_predictor():
    f = load("frozen_interface.json")
    assert f["mae_constant_baseline"] == pytest.approx(0.432)
    assert f["mae_constant_baseline"] != pytest.approx(0.4977, abs=1e-3)


# --- C. exact transport -------------------------------------------------------

def test_exact_transport_is_lossless_in_both_directions():
    ML, _ = T.targets(3, 4); MR, _ = T.targets(4, 3)
    for perm, src, tgt in ((A.TINV, MR, ML), (A.THETA, ML, MR)):
        assert all(tgt[A.apply_perm(t, perm)] == src[t] for t in A.TRIPLES)
    c = load("exact_transport_certificate.json")
    for d in c["directions"].values():
        assert d["mismatches"] == 0 and d["all_exact"] is True
        assert d["target_labels_needed"] == 0
    assert c["all_splits_label_identical"] is True
    assert c["certificate_not_a_learning_result"] is True


def test_theta_is_an_involution_and_non_identity():
    assert A.TINV == A.THETA
    assert A.THETA != (0, 1, 2, 3, 4)


# --- C1. calibration survivors reproduce the frozen campaign ------------------

def test_survivor_counts_match_the_frozen_alignment_campaign():
    s = load("calibration_survivors.json")
    assert s["alignment_classes"] == 60
    rows = {r["m"]: r for r in s["rows"]}
    assert rows[0]["greedy_survivors"] == 60
    assert rows[3]["greedy_identified"] is True
    assert rows[2]["greedy_identified"] is False
    assert rows[16]["random_identification_rate"] >= 0.95


def test_shuffled_bridge_is_not_theta_equivalent():
    assert load("calibration_survivors.json")["shuffle_is_theta_equivalent"] is False


# --- gates --------------------------------------------------------------------

def test_gate_c_passes_before_any_transfer_interpretation():
    assert load("hypothesis_tests.json")["gate_C"] == "PASS"


def test_gate_b_transport_signal_is_identified():
    h = load("hypothesis_tests.json")
    assert h["gate_B"] == "TRANSPORT_SIGNAL_IDENTIFIED"
    assert h["regimes"]["SHUFFLED_TRANSFER"]["mean"] > h["regimes"]["CERTIFIED_TRANSFER"]["mean"]


def test_teacher_gate_is_evaluated_per_run_not_only_on_the_mean():
    rows = list(csv.DictReader((C / "source_teacher_results.csv").open()))
    gates = {r["gate"] for r in rows}
    assert gates <= {"TEACHER_LEARNABLE", "TEACHER_NOT_LEARNABLE"}
    assert any(r["gate"] == "TEACHER_NOT_LEARNABLE" for r in rows), (
        "the per-run gate must be able to fire, and it does at low label fractions")


# --- H. hypotheses ------------------------------------------------------------

def test_all_four_hypotheses_have_verdicts_from_the_declared_vocabulary():
    h = load("hypothesis_tests.json")
    for k in ("H1", "H2", "H3", "H4"):
        assert h[k]["verdict"] in {"PASS", "NOT_SUPPORTED"}


def test_paired_tests_use_bootstrap_intervals_and_an_effect_threshold():
    h = load("hypothesis_tests.json")
    p = h["H1"]["paired_SHUF_minus_CERT"]
    assert "boot_ci95" in p and p["n"] >= 5
    assert h["predeclared_effect_threshold"] == 0.02


def test_h4_is_matched_error_at_lower_cost_not_lower_error():
    h = load("hypothesis_tests.json")["H4"]
    cost = h["cost"]
    assert cost["left_SU(3)_4"]["width"] == 8 and cost["right_SU(4)_3"]["width"] == 15
    assert cost["left_SU(3)_4"]["mults"] == 36 and cost["right_SU(4)_3"]["mults"] == 48
    assert cost["left_SU(3)_4"]["primitive"] == cost["right_SU(4)_3"]["primitive"] == 24


def test_h3_certified_uses_zero_target_labels():
    h = load("hypothesis_tests.json")["H3"]
    assert h["certified_target_labels"] == 0
    assert h["generic_calibration_needed"] == 3


# --- L. controls --------------------------------------------------------------

def test_mandatory_controls():
    c = load("hypothesis_tests.json")["controls"]
    assert c["exact_theta_transports_all_125"] is True
    assert c["bridge_is_non_identity"] is True
    assert c["shuffled_not_theta_equivalent"] is True
    assert c["survivors_reproduce_frozen_campaign"]["matches"] is True
    assert c["feature_leakage_audit"] == "PASS"
    assert c["reverse_direction_reported"] is True


def test_calibration_curve_is_written_and_monotone_in_survivors():
    rows = list(csv.DictReader((C / "calibration_curves.csv").open()))
    surv = [int(r["greedy_survivors"]) for r in rows]
    assert surv[0] == 60 and surv[-1] == 1
    assert all(b <= a for a, b in zip(surv, surv[1:]))


def test_neither_procedure_is_asserted_to_be_compression():
    """The word may appear only where the report explicitly declines it."""
    assert load("summary.json")["compression_wording_used"] is False
    text = " ".join((C / "report.md").read_text().lower().split())
    for asserting in ("is compression", "as compression", "achieves compression",
                      "demonstrates compression"):
        assert asserting not in text, asserting
    assert "called compression" in text, "the report should explicitly decline the word"
