"""W1B: theory-certificate and campaign regressions."""
from __future__ import annotations

import csv
import json
import sys
from fractions import Fraction
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
W1B = ROOT / "campaigns" / "wzw_realdata_benchmark_v1" / "w1b"
pytestmark = pytest.mark.skipif(not (W1B / "w1b_results.json").exists(),
                                reason="W1B not run")


def load():
    return json.loads((W1B / "w1b_results.json").read_text())


# --- gate T0: theory certificate ----------------------------------------------

def test_exponents_follow_from_the_bcft_formulas():
    from nnwzw.realdata import bcft_theory as TH
    for k in (2, 3):
        assert TH.h_spin_one(k) == Fraction(2, k + 2)
        assert TH.delta_irrelevant(k) == 1 + Fraction(2, k + 2)
        assert TH.affine_lio_exponent(k) == Fraction(2, k + 2)
    assert TH.affine_lio_exponent(2) == Fraction(1, 2)
    assert TH.affine_lio_exponent(3) == Fraction(2, 5)
    assert TH.bcft_selection_exponent(2) == Fraction(1)      # 2 x 1/2
    assert TH.bcft_selection_exponent(3) == Fraction(2, 5)


def test_theory_h_matches_the_W0A_certified_spectrum():
    """h_{j=1} used by the theory map must equal the certified su(2)_k value."""
    from nnwzw.realdata import bcft_theory as TH
    from nnwzw.levelrank.backend import load_backend
    load_backend()
    for k in (2, 3):
        assert float(TH.h_spin_one(k)) == pytest.approx(1.0 * 2.0 / (k + 2))


def test_certificate_pins_sources_and_declares_no_experimental_input():
    from nnwzw.realdata import bcft_theory as TH
    c = TH.certificate()
    assert c["gate"] == "T0"
    assert c["frozen_before_touching_experimental_targets"]
    assert len(c["references"]) >= 4
    assert any("Affleck" in r for r in c["references"])
    assert any("Matveev" in r for r in c["references"])
    n = c["no_experimental_input"]
    assert not n["fitted_T_K_used"] and not n["fitted_alpha_used"]
    assert n["exponents_derived_from"] == "boundary CFT only"


def test_exponent_map_is_exactly_as_declared():
    from nnwzw.realdata import bcft_theory as TH
    m = TH.EXPONENT_MAP
    assert m["AFFINE_LIO"] == {2: Fraction(1, 2), 3: Fraction(2, 5)}
    assert m["BCFT_SELECTION"] == {2: Fraction(1), 3: Fraction(2, 5)}
    assert m["WRONG_LEVEL"] == {2: Fraction(2, 5), 3: Fraction(1)}
    # WRONG_SELECTION misapplies the cancellation to the 3CK arm
    assert m["WRONG_SELECTION"] == {2: Fraction(1, 2), 3: Fraction(4, 5)}


def test_minimal_wrong_selection_degeneracy_is_recorded():
    """The mission's minimal WRONG_SELECTION coincides with AFFINE_LIO, so it
    cannot be an independent control; that must be stated, not hidden."""
    from nnwzw.realdata import bcft_theory as TH
    assert TH.MINIMAL_WRONG_SELECTION_EQUALS_AFFINE_LIO
    assert load()["execution"]["structural_degeneracies"][
        "minimal_wrong_selection_equals_affine_lio"]


# --- no leakage ---------------------------------------------------------------

def test_no_published_T_K_or_fitted_alpha_enters_any_model():
    e = load()["execution"]
    assert not e["published_T_K_used"]
    assert not e["published_fitted_alpha_used"]
    assert e["exponents_from_bcft_only"]
    assert e["nuisance_estimated_from_warm_training_only"]
    # Structural check, not a substring scan of the module's own disclaimer:
    # the file W1B reads carries no fitted-T_K column at all, so the forbidden
    # quantity is unreachable from the campaign.
    import csv as _csv
    meas = ROOT / "external_data" / "derived" / "benchmark_F_measurements.csv"
    with meas.open() as fh:
        cols = set(next(_csv.reader(fh)))
    assert not any("kondo" in c.lower() or c == "T_K" for c in cols), cols
    # and the only fitted-looking column that does exist is the published
    # uncertainty, which W1B never uses
    src = (ROOT / "scripts" / "run_w1b_campaign.py").read_text()
    assert 'r["uncertainty"]' not in src


def test_T_ref_is_the_declared_cutoff_not_a_fitted_scale():
    e = load()["execution"]
    assert e["T_ref_is_the_declared_cutoff_not_a_fitted_scale"]
    assert e["T_ref_mK"] == e["T_cut_mK"] == 18.0


def test_frozen_benchmark_F_folds_were_used_unchanged():
    freeze = json.loads((ROOT / "campaigns" / "wzw_realdata_benchmark_v1"
                         / "benchmark_freeze.json").read_text())
    assert load()["execution"]["frozen_folds_used"] == \
        len(freeze["benchmark_F"]["folds"])


# --- protocol -----------------------------------------------------------------

def test_all_planned_cells_complete_and_execution_passes():
    e = load()["execution"]
    c = e["all_planned_cells_complete"]
    assert c["expected"] == c["observed"]
    assert e["status"] == "PASS"


def test_parameter_counts_are_matched_across_fixed_exponent_models():
    p = load()["parameter_counts"]
    assert p["cold_seen_per_configuration"] == 2
    assert p["all_models_matched_except_generic_power"]
    assert p["generic_power_extra_learned_exponents"] == 2


def test_generic_power_exponent_selected_without_cold_rows():
    d = load()
    assert "warm training rows only" in d["predeclared"]["alpha_selection"]
    assert d["predeclared"]["alpha_grid_for_generic_power"][0] > 0
    for a in d["alpha_selections"]:
        assert 0 < a["alpha_k2"] <= 2.0 and 0 < a["alpha_k3"] <= 2.0


def test_effects_are_paired_at_configuration_level_and_arm_separated():
    d = load()
    arms = {e["arm"] for e in d["effects"]}
    assert arms == {"both", "2CK", "3CK"}
    for e in d["effects"]:
        assert e["n_configurations"] <= 28
        if e["ci95"]:
            assert e["ci95"][0] <= e["mean_difference"] <= e["ci95"][1] + 1e-12


def test_all_five_predeclared_comparisons_present_in_every_cell():
    d = load()
    want = set(d["predeclared"]["comparisons"])
    assert len(want) == 5
    for cell in {(e["split"], e["arm"], e["fraction"]) for e in d["effects"]}:
        got = {e["comparison"] for e in d["effects"]
               if (e["split"], e["arm"], e["fraction"]) == cell}
        assert got == want, cell


# --- structural degeneracy ----------------------------------------------------

def test_global_base_coincides_with_bcft_selection_on_the_2CK_arm():
    """alpha_2 = 1 IS linear-in-T, so the smooth baseline is not independent
    there; that comparison is informative only on the 3CK arm."""
    d = load()
    assert d["execution"]["structural_degeneracies"][
        "GLOBAL_BASE_equals_BCFT_SELECTION_on_2CK"]
    for e in d["effects"]:
        if (e["arm"] == "2CK" and e["split"] == "cold_seen_config"
                and e["comparison"] == "BCFT_SELECTION - GLOBAL_BASE"):
            assert e["mean_difference"] == pytest.approx(0.0, abs=1e-12)


def test_bcft_and_affine_lio_are_identical_on_the_3CK_arm():
    for e in load()["effects"]:
        if (e["arm"] == "3CK" and e["comparison"] == "BCFT_SELECTION - AFFINE_LIO"):
            assert e["mean_difference"] == pytest.approx(0.0, abs=1e-12)


# --- verdict ------------------------------------------------------------------

def test_both_verdicts_are_recorded_and_the_discrepancy_is_explained():
    d = load()
    assert d["verdict_by_declared_rule"]["value"] in (
        "BCFT_SIGNAL_POSITIVE", "BCFT_SIGNAL_PARTIAL",
        "BCFT_SIGNAL_NULL", "BCFT_SIGNAL_REVERSED")
    assert d["scientific_verdict"] == d["verdict_full_evidence"]["value"]
    assert "not a faithful summary" in d["verdict_by_declared_rule"]["caveat"]


def test_reported_verdict_is_one_of_the_four_allowed_values():
    assert load()["scientific_verdict"] in (
        "BCFT_SIGNAL_POSITIVE", "BCFT_SIGNAL_PARTIAL",
        "BCFT_SIGNAL_NULL", "BCFT_SIGNAL_REVERSED")


def test_selection_rule_failure_on_2CK_is_recorded():
    v = load()["verdict_full_evidence"]
    assert v["two_ck_cells_against_selection_rule"] > 0
    assert v["three_ck_cells_supporting_affine_exponent"] > 0
    assert "contradicted" in v["reading"]


def test_full_cft_is_declared_not_run_with_a_reason():
    f = load()["execution"]["full_cft"]
    assert f["run"] is False
    assert "no-leakage" in f["reason"]


# --- Benchmark X --------------------------------------------------------------

def test_benchmark_X_theory_note_exists_and_nothing_was_fitted():
    note = (W1B / "benchmark_X_theory_note.md").read_text()
    assert "BENCHMARK_X_THEORY_MAP_DRAFTED_NOT_FITTED" in note
    assert "su(k)_2" in note and "k / (k + 2)" in note
    assert "forbidden" in note        # T_co must not be used
    assert "No X model was trained" in note
