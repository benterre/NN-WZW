"""Tests for the certified level-rank bridge learning experiment."""
from __future__ import annotations
import csv, json, sys
from pathlib import Path
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from nnwzw.bridge.learning import (BridgeMLP, exact_vector_accuracy, pair_features,
                                   relative_l1, ridge_fit, ridge_predict,
                                   round_half_away, support_accuracy)

CAMPAIGN = ROOT / "campaigns" / "level_rank_bridge_learning_v1"
pytestmark = pytest.mark.skipif(not (CAMPAIGN / "summary.json").exists(),
                                reason="campaign not yet run")
def load(n): return json.loads((CAMPAIGN / n).read_text())
def rows(n):
    with (CAMPAIGN / n).open() as fh: return list(csv.DictReader(fh))


# --- A. target audit ----------------------------------------------------------

def test_targets_are_not_one_hot_so_this_is_regression():
    audit = load("target_audit.json")
    for side in ("left", "right"):
        assert audit[side]["one_hot"] is False
        assert audit[side]["value_range"] == [0, 2]
        assert audit[side]["row_sums"] == [1, 2, 3, 4, 6]
    assert "never five-class classification" in audit["not_classification"]


def test_exact_target_counts_and_normalisation_injectivity():
    audit = load("target_audit.json")
    for side in ("left", "right"):
        assert audit[side]["ordered_pairs"] == 25
        assert audit[side]["distinct_exact_vectors"] == 15
        assert audit[side]["normalisation_collisions"] == 0
        assert audit[side]["rounding_residual"] < 1e-6
    assert audit["primary_target"].startswith("unnormalised")
    assert audit["targets_agree_under_certified_bijection"] is True
    assert audit["theta_is_not_the_identity"] is True
    assert audit["certified_theta"] == {"0": 0, "1": 1, "2": 3, "3": 2, "4": 4}


# --- rounding rule, declared before results -----------------------------------

def test_declared_rounding_rule():
    assert list(round_half_away(np.array([0.5, 1.5, 2.5, -0.5]))) == [1, 2, 3, -1]
    pred = np.array([[0.6, 1.4, -0.2, 0.0, 2.5]])
    assert exact_vector_accuracy(pred, np.array([[1, 1, 0, 0, 3]])) == 1.0
    assert exact_vector_accuracy(pred, np.array([[1, 1, 0, 0, 2]])) == 0.0
    assert support_accuracy(pred, np.array([[1, 1, 0, 0, 1]])) == 1.0


# --- B. pair dataset ----------------------------------------------------------

def test_pair_dataset_has_all_local_representative_pairs():
    audit = load("pair_dataset_audit.json")
    assert audit["sides"]["left"]["local_pairs_per_unit"] == [9]
    assert audit["sides"]["right"]["local_pairs_per_unit"] == [16]
    assert audit["sides"]["left"]["examples"] == 25 * 9
    assert audit["sides"]["right"]["examples"] == 25 * 16
    assert audit["matches_expected"] is True


def test_pair_map_is_symmetric_by_construction():
    a = np.array([[1.0, 2.0, 3.0]]); b = np.array([[0.5, -1.0, 4.0]])
    assert np.allclose(pair_features(a, b), pair_features(b, a))
    assert not np.allclose(pair_features(a, b, symmetric=False),
                           pair_features(b, a, symmetric=False))


# --- C. models ----------------------------------------------------------------

def test_ridge_recovers_an_exact_linear_map():
    rng = np.random.default_rng(0)
    x = rng.standard_normal((80, 6)); w = rng.standard_normal((6, 5))
    weights = ridge_fit(x, x @ w, alpha=1e-10)
    assert np.max(np.abs(ridge_predict(weights, x) - x @ w)) < 1e-6


def test_mlp_architecture_is_fixed_and_budgets_are_reported():
    dims = {"left": 7, "right": 8}
    plain, learned = BridgeMLP(dims, 0), BridgeMLP(dims, 0, adapter="learned")
    assert learned.parameter_count() - plain.parameter_count() == 25
    budget = load("hypothesis_tests.json")["controls"]["adapter_parameter_budget"]
    assert budget["difference"] == 25


# --- F/G. sweep completeness and metrics --------------------------------------

def test_sweep_covers_every_declared_cell():
    mlp = rows("mlp_results.csv")
    assert {r["feature"] for r in mlp} == {"minimal_local", "full_local"}
    assert {int(r["fraction"]) for r in mlp} == {20, 40, 60, 80, 100}
    assert {int(r["split_seed"]) for r in mlp} == set(range(5))
    assert {int(r["init_seed"]) for r in mlp} == set(range(5))
    assert {r["regime"] for r in mlp} == {"IND_L", "IND_R", "QUOT_L", "GEN_DUAL", "EXACT_DUAL"}


def test_full_fraction_is_labelled_training_reconstruction():
    for r in rows("mlp_results.csv"):
        assert (r["eval"] == "train_reconstruction") == (int(r["fraction"]) == 100)


def test_metrics_are_in_range():
    for r in rows("mlp_results.csv"):
        assert 0.0 <= float(r["exact"]) <= 1.0
        assert 0.0 <= float(r["support"]) <= 1.0
        assert float(r["mae"]) >= 0.0


# --- H. controls --------------------------------------------------------------

def test_symmetric_pair_map_control_behaves():
    c = load("hypothesis_tests.json")["controls"]["symmetric_pair_map_ablation"]
    assert c["symmetric_commutativity_residual"]["mean"] == 0.0
    assert c["asymmetric_commutativity_residual"]["mean"] > 0.0
    assert c["removing_symmetry_increases_residual"] is True


def test_representative_split_is_labelled_leakage_control_only():
    c = load("hypothesis_tests.json")["controls"]["representative_level_split"]
    assert c["label"] == "LEAKAGE_CONTROL"
    assert c["artificially_optimistic"] is True
    assert "never as a result" in c["note"]


def test_feature_leakage_control_still_passes():
    c = load("hypothesis_tests.json")["controls"]["target_feature_leakage"]
    assert c["banned_absent"] is True and c["status"] == "PASS"


def test_shuffled_bridge_control_is_reported_whatever_its_outcome():
    """The control exists to be able to fail; its verdict is recorded either way."""
    c = load("hypothesis_tests.json")["controls"]["shuffled_bridge_permutation"]
    assert "degrades" in c
    assert c["honest_mae"]["n"] >= 4 and c["shuffled_mae"]["n"] >= 4


def test_both_transfer_directions_are_reported():
    c = load("hypothesis_tests.json")["controls"]["reverse_direction"]
    assert len(c) == 2 and all(v["n"] > 0 for v in c.values())


# --- I. decision table --------------------------------------------------------

def test_hypotheses_use_disjoint_intervals_not_a_single_split():
    hyp = load("hypothesis_tests.json")
    assert "single split never decides" in hyp["declared_rule"]
    for key in ("H1_bridge_aware_improves_left", "H2_left_reaches_error_at_lower_cost",
                "H3_certified_beats_learned_alignment"):
        assert hyp[key]["verdict"] in {"PASS", "NOT_SUPPORTED"}
    for regime in ("IND_L", "IND_R", "QUOT_L", "GEN_DUAL", "EXACT_DUAL"):
        assert hyp[regime]["n"] >= 5 and hyp[regime]["ci95"] is not None


def test_resource_metrics_include_certified_costs():
    res = load("resource_metrics.json")
    cert = res["certified_local_current_cost"]
    assert cert["left_SU(3)_4"]["tensorized_multiplications"] == 36
    assert cert["right_SU(4)_3"]["tensorized_multiplications"] == 48
    assert cert["left_SU(3)_4"]["primitive_channels"] == cert["right_SU(4)_3"]["primitive_channels"] == 24
    assert res["mlp_trainable_parameters"] > 0 and res["measured_cpu_latency_seconds_per_pair"] > 0
