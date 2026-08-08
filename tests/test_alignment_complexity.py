"""Tests for the exact level-rank alignment complexity campaign."""
from __future__ import annotations
import itertools, json, sys
from pathlib import Path
import numpy as np
import pytest
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import run_level_rank_triple_learning_v1 as T

C = ROOT / "campaigns" / "level_rank_alignment_complexity_v1"
THETA = (0, 1, 3, 2, 4)
TRIPLES = list(itertools.product(range(5), repeat=3))
pytestmark = pytest.mark.skipif(not (C / "summary.json").exists(), reason="not run")
def load(n): return json.loads((C / n).read_text())


# --- A. corrected baseline ----------------------------------------------------

def test_mae_optimal_constant_is_the_median_not_the_mean():
    y = np.array([0]*72 + [1]*52 + [2], float)
    assert np.median(y) == 0.0
    assert float(np.mean(np.abs(y - np.median(y)))) == pytest.approx(0.432)
    assert float(np.mean(np.abs(y - y.mean()))) == pytest.approx(0.4977, abs=1e-3)
    # the median genuinely minimises MAE over every candidate constant
    grid = np.linspace(-0.5, 2.5, 601)
    best = grid[np.argmin([np.mean(np.abs(y - g)) for g in grid])]
    assert abs(best - np.median(y)) < 0.01


def test_learnability_verdict_uses_the_corrected_bar():
    d = load("corrected_learnability.json")
    assert d["baselines"]["mae_at_median"] == pytest.approx(0.432)
    assert "MSE-optimal but not" in d["baselines"]["previous_campaign_used"]
    assert d["verdict_against_correct_mae_baseline"] == "LOCAL_TASK_LEARNABLE"
    assert d["margin_vs_median_baseline"] > 0.02


def test_orbit_id_is_compared_with_a_matched_model():
    d = load("corrected_learnability.json")
    kinds = {r["kind"] for r in d["rows"]}
    assert kinds == {"LOCAL", "ORBIT_ID"}
    assert {r["model"] for r in d["rows"]} == {"mlp"}
    assert d["matched_model_mlp"]["ORBIT_ID"]["n"] == d["matched_model_mlp"]["LOCAL"]["n"]


def test_no_claim_that_local_beats_orbit_identities():
    d = load("corrected_learnability.json")
    assert "NOT claimed" in d["information_claim"]
    # under a matched model ORBIT_ID is in fact better
    assert d["matched_model_mlp"]["ORBIT_ID"]["mean"] < d["matched_model_mlp"]["LOCAL"]["mean"]
    assert d["paired_difference"]["significant"] is True


# --- B. automorphisms ---------------------------------------------------------

def test_automorphism_group_is_exact_and_order_two():
    ML, _ = T.targets(3, 4)
    aut = [p for p in itertools.permutations(range(5))
           if all(ML[(p[a], p[b], p[c])] == ML[(a, b, c)] for a, b, c in TRIPLES)]
    assert len(aut) == 2
    assert load("automorphism_group.json")["aut_left_order"] == 2


def test_alignment_counts_and_entropy():
    g = load("automorphism_group.json")
    assert g["distinguishable_alignments"] == 120 // g["aut_left_order"] == 60
    assert g["alignment_entropy_bits"] == pytest.approx(np.log2(60))


def test_left_and_right_groups_conjugate_through_theta():
    assert load("automorphism_group.json")["conjugate_through_theta"] is True


# --- C. minimum calibration ---------------------------------------------------

def test_certified_theta_satisfies_all_125_equations():
    ML, _ = T.targets(3, 4); MR, _ = T.targets(4, 3)
    assert all(ML[t] == MR[(THETA[t[0]], THETA[t[1]], THETA[t[2]])] for t in TRIPLES)


def test_canonical_minimum_set_is_a_hitting_set_of_size_three():
    m = load("minimum_calibration.json")
    assert m["minimum_calibration_size"] == 3
    chosen = [tuple(t) for t in m["canonical_minimum_set"]]
    assert len(chosen) == 3
    ML, _ = T.targets(3, 4); MR, _ = T.targets(4, 3)
    aut = [p for p in itertools.permutations(range(5))
           if all(ML[(p[a], p[b], p[c])] == ML[(a, b, c)] for a, b, c in TRIPLES)]
    theta_key = min(tuple(THETA[s[i]] for i in range(5)) for s in aut)
    seen = set()
    for p in itertools.permutations(range(5)):
        key = min(tuple(p[s[i]] for i in range(5)) for s in aut)
        if key in seen or key == theta_key: continue
        seen.add(key)
        dis = {t for t in TRIPLES if ML[t] != MR[(key[t[0]], key[t[1]], key[t[2]])]}
        assert set(chosen) & dis, f"{key} survives the calibration set"


def test_no_two_triples_suffice():
    m = load("minimum_calibration.json")
    assert m["minimum_calibration_size"] == 3
    curves = list(__import__("csv").DictReader((C / "random_alignment_curves.csv").open()))
    for row in curves:
        if int(row["m"]) < 3:
            assert float(row["p_unique"]) == 0.0


def test_remaining_classes_reach_zero():
    steps = load("minimum_calibration.json")["remaining_classes_after_each_triple"]
    assert [s["surviving_wrong_classes"] for s in steps][-1] == 0
    assert all(a["surviving_wrong_classes"] >= b["surviving_wrong_classes"]
               for a, b in zip(steps, steps[1:]))


# --- D/E. curves and greedy ---------------------------------------------------

def test_random_curve_is_monotone_and_needs_far_more_than_three():
    rows = list(__import__("csv").DictReader((C / "random_alignment_curves.csv").open()))
    p = [float(r["p_unique"]) for r in rows]
    assert p[0] == 0.0
    assert all(b >= a - 1e-9 for a, b in zip(p, p[1:]))
    m3 = next(float(r["p_unique"]) for r in rows if int(r["m"]) == 3)
    assert m3 < 0.05, "three random triples almost never identify the alignment"


def test_greedy_matches_the_optimum_here():
    g = load("greedy_alignment.json")
    assert g["greedy_size"] == g["optimal_size"] == 3
    assert g["random_m_for_95pct_unique"] > g["greedy_size"]
    assert "not a neural learning claim" in g["framing"]


# --- F. controls --------------------------------------------------------------

def test_all_controls():
    c = load("summary.json")["controls"]
    assert c["certified_theta_satisfies_all_125"] is True
    assert c["identity_fails_unless_equivalent"]["identity_satisfies"] is False
    assert c["identity_fails_unless_equivalent"]["identity_equivalent_to_theta"] is False
    for s in c["shuffled_nonequivalent_permutations_fail"].values():
        assert s["satisfies"] is False and s["equivalent_to_theta"] is False
    assert c["aut_groups_conjugate_through_theta"] is True
    for row in c["exact_vs_sampled_small_m"]:
        assert row["exact_p_unique"] == pytest.approx(row["sampled_p_unique"], abs=0.02)
    assert c["invariant_under_simultaneous_relabelling"]["aut_order_unchanged"] is True
