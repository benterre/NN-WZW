"""W1A frozen-campaign regressions."""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
W1A = ROOT / "campaigns" / "wzw_realdata_benchmark_v1" / "w1a"
pytestmark = pytest.mark.skipif(not (W1A / "w1a_results.json").exists(),
                                reason="W1A not run")


def load():
    return json.loads((W1A / "w1a_results.json").read_text())


# --- the guard that caught the missing intercept ------------------------------

def test_learned_models_beat_the_trivial_and_per_configuration_baselines():
    """Sanity anchor.

    A first run of this campaign standardised the projected design, which
    removes the constant column, and fitted ridge with no unpenalised
    intercept.  Every method then scored ~0.6 MAE on a target near 0.6 e^2/h --
    roughly 9x worse than a per-configuration constant -- and produced a
    spurious AFFINE_SIGNAL_POSITIVE verdict.  This test fails loudly if that
    class of bug returns.
    """
    b = load()["cold_set_baselines"]
    assert b["learned_beats_trivial_constant"]
    assert b["learned_beats_per_configuration_constant"]
    # the bug produced ~9x WORSE than this baseline; the fixed pipeline is
    # ~1.9x better.  A 0.75x margin catches that regression without sitting on
    # a knife edge.
    assert b["best_learned_cold_seen_row_mae"] < 0.75 * b[
        "predict_per_configuration_warm_median"]


# --- matched information ------------------------------------------------------

def test_all_methods_share_the_same_input_dimension_and_model_class():
    d = load()
    dims = d["feature_dimensions"]
    assert len({v["projected_input_dim"] for v in dims.values()}) == 1
    assert len({v["interaction_dim"] for v in dims.values()}) == 1
    assert len({v["descriptor_dim"] for v in dims.values()}) == 1
    mi = d["execution"]["matched_information"]
    assert mi["identical_model_class"] == "ridge regression"
    assert mi["k_supplied_to_every_representation"]
    assert mi["alpha_rule_identical_for_all_methods"]
    assert "k" in mi["shared_experimental_variables"]


def test_generic_has_rank_one_descriptors_and_the_others_rank_two():
    dims = load()["feature_dimensions"]
    assert dims["GENERIC"]["descriptor_rank_over_levels"] == 1
    for rep in ("GLOBAL_SU2", "AFFINE_CORRECT", "AFFINE_WRONG_K",
                "AFFINE_SCRAMBLED"):
        assert dims[rep]["descriptor_rank_over_levels"] == 2


def test_structured_representations_span_one_function_class():
    """With two levels and phi depending only on k, the matched-capacity
    controls differ from AFFINE_CORRECT only through ridge geometry.  This is
    recorded so no reader mistakes a null for a failed implementation."""
    fc = load()["execution"]["function_class_equivalence"]
    diffs = fc["max_abs_prediction_difference_vs_AFFINE_CORRECT_at_alpha_1e_10"]
    for rep in ("GLOBAL_SU2", "AFFINE_WRONG_K", "AFFINE_SCRAMBLED"):
        assert diffs[rep] < 1e-8, (rep, diffs[rep])
    assert diffs["GENERIC"] > 1e-4, "GENERIC should be strictly less expressive"


# --- representation contract --------------------------------------------------

def test_affine_descriptors_come_from_the_certified_backend():
    from nnwzw.realdata import representations as R
    from nnwzw.levelrank.backend import load_backend
    B = load_backend()
    for k in (2, 3):
        phi = R.affine_descriptors(k)
        d = B._load_theory(2, k)
        assert phi[0] == pytest.approx(3.0 * k / (k + 2.0))
        qd = sorted(float(d.qdim[p]) for p in d.parts)
        assert sorted(phi[1 + R.MAX_PRIMARIES:
                          1 + 2 * R.MAX_PRIMARIES][:len(qd)]) == pytest.approx(
            sorted(qd), abs=1e-9)


def test_global_su2_carries_no_affine_level_quantity():
    from nnwzw.realdata import representations as R
    for k in (2, 3):
        g = R.global_su2_descriptors(k)
        a = R.affine_descriptors(k)
        assert g[0] == 1.0, "no central charge slot in GLOBAL_SU2"
        # finite Casimir j(j+1), never divided by (k+2)
        js = [lam / 2.0 for lam in range(k + 1)]
        assert list(g[1:1 + len(js)]) == pytest.approx([j * (j + 1) for j in js])
        assert not np.allclose(g, a)


def test_global_su2_fusion_is_ordinary_cg_not_the_affine_truncation():
    """su(2)_k fusion adds j1+j2+j3 <= k, which finite Clebsch-Gordan lacks."""
    from nnwzw.realdata import representations as R
    k = 2
    off = 1 + 2 * R.MAX_PRIMARIES
    g = R.global_su2_descriptors(k)[off:].reshape((R.MAX_PRIMARIES,) * 3)
    a = R.affine_descriptors(k)[off:].reshape((R.MAX_PRIMARIES,) * 3)
    # j=1 x j=1 -> j=1 : allowed by finite CG, forbidden by su(2)_2 fusion
    assert g[2, 2, 2] == 1.0
    assert a[2, 2, 2] == 0.0


def test_wrong_k_is_exactly_a_level_swap():
    from nnwzw.realdata import representations as R
    t = R.build_descriptor_table()
    assert np.allclose(t["AFFINE_WRONG_K"][2], t["AFFINE_CORRECT"][3])
    assert np.allclose(t["AFFINE_WRONG_K"][3], t["AFFINE_CORRECT"][2])


def test_scramble_preserves_marginals_and_breaks_cross_level_association():
    from nnwzw.realdata import representations as R
    t = R.build_descriptor_table()
    a, s = t["AFFINE_CORRECT"], t["AFFINE_SCRAMBLED"]
    for k in (2, 3):
        assert np.allclose(np.sort(a[k]), np.sort(s[k])), "marginals must match"
        assert not np.allclose(a[k], s[k])
    # a single shared permutation would be absorbed by the linear model
    ca = a[2] @ a[3] / np.linalg.norm(a[2]) / np.linalg.norm(a[3])
    cs = s[2] @ s[3] / np.linalg.norm(s[2]) / np.linalg.norm(s[3])
    assert abs(ca - cs) > 1e-3, "scramble did not change the cross-level geometry"


# --- protocol -----------------------------------------------------------------

def test_ridge_only_and_no_search_beyond_the_declared_rule():
    p = load()["predeclared"]
    assert "ridge" in p["learner"].lower() and "no MLP" in p["learner"]
    assert p["subsample_unit"] == "configuration"
    assert p["fractions"] == [0.25, 0.50, 0.75, 1.00]
    assert "training configurations only" in p["alpha_rule"]


def test_no_leakage_and_frozen_splits_respected():
    e = load()["execution"]
    for v in e["no_leakage"].values():
        assert v
    import json as _j
    freeze = _j.loads((ROOT / "campaigns" / "wzw_realdata_benchmark_v1"
                       / "benchmark_freeze.json").read_text())
    assert e["frozen_splits_respected"]["T_cut_mK"] == \
        freeze["predeclared"]["T_cut_mK"]
    assert e["frozen_splits_respected"]["n_folds"] == \
        len(freeze["benchmark_F"]["folds"])


def test_all_planned_cells_complete_and_execution_passes():
    e = load()["execution"]
    c = e["all_planned_cells_complete"]
    assert c["expected"] == c["observed_alpha_cells"]
    assert e["status"] == "PASS"


def test_effects_are_paired_at_the_configuration_level():
    for e in load()["effects"]:
        assert e["n_configurations"] > 0
        assert e["n_configurations"] <= 28, "cannot exceed the 28 device tunings"
        assert e["ci95"][0] <= e["mean_difference"] <= e["ci95"][1] + 1e-12


def test_all_four_predeclared_comparisons_are_reported_everywhere():
    d = load()
    want = set(d["predeclared"]["comparisons"])
    assert len(want) == 4
    seen = {(e["task"], e["split"], e["fraction"]) for e in d["effects"]}
    for cell in seen:
        got = {e["comparison"] for e in d["effects"]
               if (e["task"], e["split"], e["fraction"]) == cell}
        assert got == want, cell


# --- verdict / diagnostics ----------------------------------------------------

def test_verdict_is_one_of_the_four_allowed_values():
    assert load()["scientific_verdict"] in (
        "AFFINE_SIGNAL_POSITIVE", "AFFINE_SIGNAL_MIXED",
        "AFFINE_SIGNAL_NULL", "AFFINE_SIGNAL_REVERSED")


def test_transfer_m0_degeneracy_is_recorded_not_reported_as_a_result():
    c = load()["transfer_caveat"]
    assert c["m0_is_degenerate"]
    assert c["m0_max_config_mae"] > 1e6
    assert 0 not in c["usable_m"]
    assert "forbids" in c["not_repaired_because"]


def test_uncertainty_weighting_is_sensitivity_only():
    assert load()["execution"]["no_leakage"]["uncertainties_used_only_for_sensitivity"]
    with (W1A / "w1a_cells.csv").open() as fh:
        rows = list(csv.DictReader(fh))
    assert {r["weighted"] for r in rows} == {"True", "False"}
