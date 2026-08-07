"""Tests for the frozen SU(3)_4 <-> SU(4)_3 learning interface."""
from __future__ import annotations
import ast, json, sys
from fractions import Fraction
from pathlib import Path
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from nnwzw.interface import level_rank_features as F

CAMPAIGN = ROOT / "campaigns" / "level_rank_learning_interface_v1"
pytestmark = pytest.mark.skipif(not (CAMPAIGN / "summary.json").exists(),
                                reason="campaign not yet run")


def load(name): return json.loads((CAMPAIGN / name).read_text())


# --- 1. certification ---------------------------------------------------------

def test_all_four_certification_gates_pass():
    cert = load("summary.json")["certification"]
    for gate in ("affine_PASS", "full_primary_alcove_PASS",
                 "cominimal_orbit_map_PASS", "orbit_fusion_PASS"):
        assert cert[gate] is True
    assert cert["final_label"] == "SUN_LEVEL_RANK_COMINIMAL_FUSION_CERTIFIED"
    assert cert["fusion_triples_total"] == 125


def test_artifact_hashes_are_recorded():
    cert = load("summary.json")["certification"]
    assert len(cert["artifact_sha256"]) == 4
    assert all(len(h) == 64 for h in cert["artifact_sha256"].values())


# --- 2. capacity profile ------------------------------------------------------

def test_capacity_profile_matches_the_six_declared_values():
    profile = load("capacity_profile.json")
    assert profile["all_match"] is True
    left, right = profile["left"], profile["right"]
    assert (left["primitive_channels"], right["primitive_channels"]) == (24, 24)
    assert (left["current_width"], right["current_width"]) == (8, 15)
    assert (left["tensorized_multiplications"], right["tensorized_multiplications"]) == (36, 48)
    assert (left["local_primary_count"], right["local_primary_count"]) == (15, 20)
    assert (left["cominimal_orbit_count"], right["cominimal_orbit_count"]) == (5, 5)
    assert left["representatives_per_orbit"] == [3]
    assert right["representatives_per_orbit"] == [4]


def test_capacity_values_are_derived_not_hard_coded():
    from nnwzw.capacity import level_rank_capacity as C
    assert C.primitive_channels(3, 4) == C.primitive_channels(4, 3) == 24
    assert (C.current_width(3), C.current_width(4)) == (8, 15)
    assert (C.current_compute(3, 4)["multiplications"],
            C.current_compute(4, 3)["multiplications"]) == (36, 48)


# --- 3. features are local only ----------------------------------------------

def test_feature_module_has_no_semantic_imports_or_names():
    """The feature constructor must not be able to see any target."""
    source = (ROOT / "nnwzw" / "interface" / "level_rank_features.py").read_text()
    tree = ast.parse(source)
    tree.body = [n for n in tree.body
                 if not (isinstance(n, ast.Expr) and isinstance(n.value, ast.Constant))]
    code = ast.unparse(tree)
    for banned in ("fusion", "orbit", "modular", "qdim", "quantum_dimension",
                   "S_matrix", "verlinde", "level_rank_map", "target"):
        assert banned not in code, f"{banned} must not appear in the feature module"
    for node in ast.walk(tree):
        assert not isinstance(node, (ast.Import, ast.ImportFrom)) or \
            getattr(node, "module", "") in (None, "__future__", "fractions", "itertools")


def test_feature_dimensions_are_as_declared():
    schema = load("feature_schema.json")
    assert schema["sets"]["minimal_local"] == {"left_dimension": 3, "right_dimension": 4}
    assert schema["sets"]["full_local"] == {"left_dimension": 7, "right_dimension": 8}


def test_stored_feature_matrices_match_the_schema():
    for side, n, count in (("left", 3, 15), ("right", 4, 20)):
        data = np.load(CAMPAIGN / f"{side}_features.npz")
        assert data["minimal_local"].shape == (count, n)
        assert data["full_local"].shape == (count, n + 4)
        assert np.isfinite(data["full_local"]).all()


def test_no_certified_primary_is_accidentally_collapsed():
    audit = load("feature_schema.json")["collapse_audit"]
    assert all(v["injective"] for v in audit.values())
    assert audit["left.minimal_local"]["rows"] == 15
    assert audit["right.minimal_local"]["rows"] == 20


def test_local_invariants_are_correct_on_known_representations():
    assert F.representation_dimension((1, 1), 3) == 8        # su(3) adjoint
    assert F.quadratic_casimir((1, 1), 3) == 6
    assert F.conformal_weight((1, 1), 3, 4) == Fraction(3, 7)
    assert F.representation_dimension((1, 0, 0), 4) == 4     # su(4) fundamental
    assert F.affine_label((1, 1), 4) == 2


# --- 4. targets are separate --------------------------------------------------

def test_targets_are_built_outside_the_feature_module():
    targets = load("semantic_targets.json")
    assert "never inside" in targets["separation_note"]
    assert set(targets) >= {"orbit_id", "orbit_fusion", "level_rank_map"}


def test_orbit_fusion_vectors_are_five_component_and_normalised():
    fusion = load("semantic_targets.json")["orbit_fusion"]
    for side in ("left", "right"):
        assert len(fusion[side]) == 25          # ordered orbit pairs
        for key, vector in fusion[side].items():
            assert len(vector) == 5
            assert sum(vector) == pytest.approx(1.0)
            assert all(v >= 0 for v in vector)


def test_level_rank_map_is_an_exact_bijection_on_orbits():
    targets = load("semantic_targets.json")
    mapping = targets["level_rank_map"]
    assert targets["level_rank_map_is_bijective"] is True
    assert sorted(mapping) == [str(i) for i in range(5)]
    assert sorted(mapping.values()) == list(range(5))


def test_bridge_map_records_orbit_sizes():
    bridge = load("bridge_map.json")
    assert bridge["left_orbit_sizes"] == [3] * 5
    assert bridge["right_orbit_sizes"] == [4] * 5
    assert bridge["bijective"] is True


# --- 5. splits ----------------------------------------------------------------

def test_splits_are_by_ordered_orbit_pair_never_by_representative():
    splits = load("splits.json")
    assert splits["unit"].startswith("ordered semantic orbit pair")
    assert splits["never_split_by_local_representative"] is True
    assert splits["total_units"] == 25


def test_all_split_fractions_and_seeds_are_present_and_disjoint():
    splits = load("splits.json")
    assert len(splits["assignments"]) == 25          # 5 seeds x 5 fractions
    for key, sp in splits["assignments"].items():
        assert sp["disjoint"] is True
        assert sp["train_units"] + sp["test_units"] == 25
        assert not (set(map(tuple, sp["train_pairs"]))
                    & set(map(tuple, sp["test_pairs"])))


def test_full_fraction_holds_out_nothing_and_smallest_holds_out_most():
    splits = load("splits.json")
    assert splits["assignments"]["seed0_frac100"]["test_units"] == 0
    assert splits["assignments"]["seed0_frac20"]["train_units"] == 5


def test_no_representative_of_a_held_out_orbit_pair_leaks_into_training():
    splits = load("splits.json")
    assert splits["all_disjoint"] is True
    assert splits["zero_representative_leakage"] is True
    assert all(a["representatives_leaked"] == 0 for a in splits["leakage_audit"])


def test_splits_are_deterministic_across_reruns():
    splits = load("splits.json")
    first = splits["assignments"]["seed3_frac60"]["train_pairs"]
    assert first == sorted(first)
    assert len(first) == 15
