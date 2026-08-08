"""Tests for the certified level-rank alignment atlas."""
from __future__ import annotations
import csv, itertools, json, math, sys
from fractions import Fraction
from pathlib import Path
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
C = ROOT / "campaigns" / "level_rank_alignment_atlas_v1"
PAIRS = ["SU(2)_3 <-> SU(3)_2", "SU(2)_4 <-> SU(4)_2",
         "SU(2)_5 <-> SU(5)_2", "SU(3)_4 <-> SU(4)_3"]
SLUG = {p: p.replace(" <-> ", "__").replace("(", "").replace(")", "") for p in PAIRS}
pytestmark = pytest.mark.skipif(not (C / "summary.json").exists(), reason="atlas not run")


def load(n): return json.loads((C / n).read_text())
def rows(n):
    with (C / n).open() as fh: return list(csv.DictReader(fh))
def spectrum(p): return rows(f"distortion_spectra/{SLUG[p]}.csv")
def phases(p): return rows(f"epsilon_phase_diagrams/{SLUG[p]}.csv")


# --- A. only certified pairs, all gates ---------------------------------------

def test_every_atlas_pair_passes_all_four_certification_gates():
    cp = load("certified_pairs.json")
    assert {r["pair"] for r in cp["pairs"]} == set(PAIRS)
    for r in cp["pairs"]:
        assert r["affine_PASS"] and r["primary_alcove_CERTIFIED"]
        assert r["cominimal_map_well_defined"] and r["cominimal_map_bijective"]
        assert r["orbit_fusion_PASS"] and r["all_gates_PASS"]
        assert r["backend_final_label"].endswith("CERTIFIED")


def test_no_uncertified_pair_enters_the_atlas():
    assert load("summary.json")["controls"]["8_no_uncertified_pair_in_atlas"]["pass"]


def test_orbit_counts_are_read_not_assumed_and_match_on_both_sides():
    iface = load("semantic_interfaces.json")
    for p in PAIRS:
        v = iface[p]
        assert v["Q_L_equals_Q_R"]
        assert v["left"]["semantic_orbit_count"] == v["right"]["semantic_orbit_count"]
        assert v["fusion_tensor_entries"] == v["left"]["semantic_orbit_count"] ** 3
        assert sum(v["left"]["orbit_size_multiset"]) == v["left"]["local_primary_count"]
        assert sum(v["right"]["orbit_size_multiset"]) == v["right"]["local_primary_count"]


def test_simple_current_freeness_is_certified_not_assumed():
    """SU(2)_4 <-> SU(4)_2 has a fixed point; the atlas must record it."""
    iface = load("semantic_interfaces.json")
    nf = [p for p in PAIRS if not iface[p]["left"]["simple_current_action_free"]]
    assert nf == ["SU(2)_4 <-> SU(4)_2"]
    assert iface["SU(2)_4 <-> SU(4)_2"]["left"]["orbit_size_multiset"] == [1, 2, 2]
    assert iface["SU(2)_4 <-> SU(4)_2"]["right"]["orbit_size_multiset"] == [2, 4, 4]
    assert not load("summary.json")["family_statements"]["simple_current_action_free_everywhere"]


# --- B. exact tensor -----------------------------------------------------------

def test_rounding_is_checked_against_a_tolerance_before_integers_are_adopted():
    m = load("manifest.json")
    assert m["max_rounding_residual_over_all_pairs"] < m["rounding_tolerance"]
    assert m["max_rounding_residual_over_all_pairs"] < 1e-12
    for p in PAIRS:
        assert load("semantic_interfaces.json")[p]["all_coefficients_integral"]


def test_theta_intertwines_the_complete_tensor_on_every_pair():
    iface = load("semantic_interfaces.json")
    for p in PAIRS:
        assert iface[p]["theta_intertwine_mismatches"] == 0
    assert all(load("summary.json")["controls"]["1_theta_intertwines_full_tensor"].values())


# --- C/D. automorphisms and hypothesis space -----------------------------------

def test_automorphism_generators_are_independently_verified():
    a = load("automorphism_groups.json")
    for p in PAIRS:
        assert a[p]["generators_independently_verified"]
        assert a[p]["aut_left_order"] == a[p]["aut_right_order"]
        assert len(a[p]["aut_right_elements"]) == a[p]["aut_right_order"]


def test_left_and_right_automorphism_groups_are_conjugate_under_theta():
    a = load("automorphism_groups.json")
    assert all(a[p]["conjugate_under_theta"] for p in PAIRS)


def test_alignment_class_count_is_exactly_Q_factorial_over_aut():
    for r in rows("alignment_complexity.csv"):
        Q, aut, B = int(r["Q"]), int(r["aut_order"]), int(r["alignment_classes_B"])
        assert B == math.factorial(Q) // aut
        assert float(r["H_align_bits"]) == pytest.approx(math.log2(B))
        assert len(spectrum(r["pair"])) == B


def test_every_pair_has_nonzero_alignment_entropy():
    assert load("summary.json")["family_statements"]["every_pair_has_nonzero_alignment_entropy"]
    for r in rows("alignment_complexity.csv"):
        assert float(r["H_align_bits"]) > 0


# --- E. distortion spectrum ----------------------------------------------------

def test_theta_is_the_unique_zero_class_modulo_automorphisms():
    for p in PAIRS:
        zeros = [r for r in spectrum(p) if float(r["d1_float"]) == 0.0]
        assert len(zeros) == 1, f"{p}: {len(zeros)} zero classes"
        assert zeros[0]["is_theta"] == "True"
    assert load("summary.json")["family_statements"]["theta_uniquely_zero_modulo_automorphisms"]


def test_every_wrong_class_has_strictly_positive_distortion_in_all_three_metrics():
    for p in PAIRS:
        for r in spectrum(p):
            if r["is_theta"] == "True":
                continue
            assert float(r["d0_float"]) > 0 and float(r["d1_float"]) > 0
            assert float(r["d2_float"]) > 0


def test_distortion_is_invariant_across_class_representatives_and_relabelling():
    c = load("summary.json")["controls"]
    assert all(c["3_distortion_invariant_across_class_representatives"].values())
    for p in PAIRS:
        v = c["4_simultaneous_relabelling_invariance"][p]
        assert v["aut_order_invariant"] and v["n_classes_invariant"]
        assert v["distortion_spectrum_invariant"] and v["m_star_invariant"]


def test_identity_coincides_with_theta_on_the_three_SU2_pairs_only():
    s = load("summary.json")
    assert s["family_statements"]["identity_equals_theta_in"] == PAIRS[:3]
    assert s["pairs"]["SU(3)_4 <-> SU(4)_3"]["identity_equals_theta"] is False
    assert s["pairs"]["SU(3)_4 <-> SU(4)_3"]["identity_rank"] == 2


# --- F. exact identification complexity ----------------------------------------

def test_minimum_calibration_set_is_verified_and_impossibility_certified():
    cal = load("exact_calibration.json")
    hs = load("summary.json")["controls"]["6_hitting_set_certificate_independently_verified"]
    for p in PAIRS:
        assert len(cal[p]["canonical_minimum_calibration_set"]) == cal[p]["m_star"]
        assert cal[p]["survivors_after_canonical_set"] == 1
        assert hs[p]["canonical_set_hits_every_wrong_class"]
        assert hs[p]["survivors_is_exactly_theta"]
        assert hs[p]["no_set_of_size_m_minus_1_works"]


def test_every_pair_requires_at_least_one_calibration_observation():
    assert load("summary.json")["family_statements"]["every_pair_requires_nonzero_generic_calibration"]
    for r in rows("alignment_complexity.csv"):
        assert int(r["m_star"]) >= 1


def test_greedy_achieves_the_optimum_on_every_pair():
    assert load("summary.json")["family_statements"]["greedy_achieves_m_star_everywhere"]
    for r in rows("alignment_complexity.csv"):
        assert r["greedy_achieves_m_star"] == "True"


# --- G. epsilon phase diagram --------------------------------------------------

def test_phase_diagram_breakpoints_are_exactly_the_wrong_class_d1_levels():
    for p in PAIRS:
        levels = sorted({Fraction(r["d1"]) for r in spectrum(p) if r["is_theta"] != "True"})
        ph = phases(p)
        assert [Fraction(r["eps_lower"]) for r in ph] == [Fraction(0)] + levels
        assert ph[0]["eps_upper"] == str(levels[0])


def test_m_epsilon_is_nonincreasing_and_ends_at_zero():
    for p in PAIRS:
        ms = [int(r["m_eps"]) for r in phases(p)]
        assert all(b <= a for a, b in zip(ms, ms[1:])), f"{p}: {ms}"
        assert ms[0] == int([r for r in rows("alignment_complexity.csv")
                             if r["pair"] == p][0]["m_star"])
        assert ms[-1] == 0


def test_su34_phase_diagram_matches_and_sharpens_the_frozen_five_point_grid():
    p = "SU(3)_4 <-> SU(4)_3"
    ph = phases(p)
    below = [r for r in ph if float(r["eps_lower_float"]) <= 0.20]
    assert all(int(r["m_eps"]) == 3 for r in below)
    assert [r for r in spectrum(p) if r["is_theta"] != "True"][0]["d1"] == "26/125"
    assert float(ph[0]["eps_upper_float"]) == 0.208
    # the transition sits exactly at the best wrong d1, which the old grid missed
    assert int(ph[1]["m_eps"]) == 2
    assert load("exact_calibration.json")[p]["first_epsilon_transition"] == "26/125"


def test_task_tolerance_is_cheaper_than_exact_identification_on_three_pairs():
    s = load("summary.json")["family_statements"]
    assert s["task_tolerant_m_drops_below_m_star_in"] == [PAIRS[0], PAIRS[2], PAIRS[3]]


# --- H. random calibration -----------------------------------------------------

def test_random_curves_are_monotone_and_report_their_mode():
    for p in PAIRS:
        cur = [r for r in rows("random_calibration_curves.csv") if r["pair"] == p]
        pe = [float(r["p_exact_alignment"]) for r in cur]
        assert pe[0] == 0.0
        assert all(b >= a - 1e-9 for a, b in zip(pe, pe[1:])), f"{p}: {pe}"
        assert all(r["mode"] in ("exact", "monte_carlo") for r in cur)
        assert all(float(r["p_exact_ci95_lo"]) <= float(r["p_exact_alignment"])
                   <= float(r["p_exact_ci95_hi"]) + 1e-12 for r in cur)


def test_random_identification_is_far_more_expensive_than_optimal():
    for r in rows("alignment_complexity.csv"):
        if r["random_95pct_scale"]:
            assert int(r["random_95pct_scale"]) >= int(r["m_star"])


# --- I. capacity join ----------------------------------------------------------

def test_primitive_channels_are_2NK_and_swap_invariant():
    for r in rows("architecture_capacity_join.csv"):
        assert int(r["primitive_channels_2NK"]) == 2 * int(r["N"]) * int(r["K"])
    assert all(v["primitive_channels_equal"] for v in load("capacity_ratios.json")["ratios"].values())


def test_no_aggregate_capacity_scalar_is_invented():
    assert load("capacity_ratios.json")["no_aggregate_capacity_scalar"]


def test_lower_rank_side_is_the_cheaper_local_presentation_on_every_pair():
    r = load("capacity_ratios.json")["ratios"]
    for p in PAIRS:
        assert r[p]["cheaper_local_presentation"] == r[p]["lower_rank_side"]
        assert r[p]["current_width_ratio"] < 1 and r[p]["current_compute_ratio"] < 1
        assert r[p]["primary_presentation_ratio"] < 1


# --- K. downstream sanity ------------------------------------------------------

def test_ridge_check_skips_the_pair_that_is_too_small_and_says_why():
    rs = load("summary.json")["ridge_sanity"]
    assert list(rs["skips"]) == ["SU(2)_3 <-> SU(3)_2"]
    assert "semantic orbit triples" in rs["skips"]["SU(2)_3 <-> SU(3)_2"]
    assert rs["no_mlp"]


def test_zero_distortion_alignments_separate_from_wrong_ones_everywhere():
    for p, v in load("summary.json")["ridge_sanity"]["per_pair"].items():
        assert v["zero_vs_wrong_separated"], p


def test_d1_does_not_determine_downstream_error():
    """Classes tied at exactly equal d1 still differ downstream."""
    per = load("summary.json")["ridge_sanity"]["per_pair"]
    probe = per["SU(2)_5 <-> SU(5)_2"]["fixed_d1_probe"]
    assert probe["n_tied_classes"] >= 3
    assert probe["spread"] > 0.02, "spread must exceed the predeclared effect threshold"
    assert not per["SU(3)_4 <-> SU(4)_3"]["mae_preserves_d1_order"]


def test_uninterpretable_pair_is_flagged_by_the_learnability_gate():
    per = load("summary.json")["ridge_sanity"]["per_pair"]
    assert per["SU(2)_4 <-> SU(4)_2"]["theta_beats_constant_baseline"] is False
    assert per["SU(2)_5 <-> SU(5)_2"]["theta_beats_constant_baseline"] is True
    assert per["SU(3)_4 <-> SU(4)_3"]["theta_beats_constant_baseline"] is True


# --- L. controls and boundaries ------------------------------------------------

def test_su34_reproduces_commit_30e5caf():
    r = load("summary.json")["controls"]["5_reproduces_commit_30e5caf"]
    assert r["theta"] and r["B"] and r["identity_rank"] and r["identity_d1"]
    assert r["shuffled_d1"] and r["max_wrong_d1"] and r["m_star"]
    assert r["shuffled_rank_band"], r["shuffled_rank_band_value"]
    assert r["d1_multiset_matches_previous"]
    assert r["previous_csv_rows"] == 60


def test_all_controls_pass_and_nothing_is_called_neural():
    c = load("summary.json")["controls"]
    assert c["all_controls_pass"]
    assert c["7_no_backend_quantity_called_neural"]["pass"]
    assert c["7_no_backend_quantity_called_neural"]["offending_phrases"] == []


def test_no_duality_and_no_scaling_law_claimed():
    s = load("summary.json")
    assert s["no_duality_claimed"] and s["no_scaling_law_claimed_from_four_pairs"]
    text = (C / "report.md").read_text().lower() if (C / "report.md").exists() else ""
    for phrase in ("scaling law", "scales as", "extrapolat"):
        for line in text.splitlines():
            if phrase in line:
                assert any(n in line for n in ("not", "no ", "never", "cannot", "refus")), line
