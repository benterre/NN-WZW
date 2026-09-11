"""AG5: fixed-primitive-budget block, frozen-artifact guards and invariances."""
from __future__ import annotations

import csv
import hashlib
import importlib.util
import itertools
import json
from pathlib import Path

import numpy as np
import pytest

from nnwzw.geometry import architecture as ARCH
from nnwzw.geometry import contraction as CON
from nnwzw.geometry import semantic as SEM
from nnwzw.levelrank import backend as BK

ROOT = Path(__file__).resolve().parents[2]
AG = ROOT / "campaigns" / "architecture_geometry_v1"
AG5 = AG / "ag5"

_spec = importlib.util.spec_from_file_location(
    "ag5_runner", ROOT / "scripts" / "run_architecture_geometry_ag5.py")
RUN = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(RUN)


@pytest.fixture(scope="module")
def records():
    return {t: SEM.theory_semantic_record(*t) for t in RUN.B12}


# ------------------------------------------------ AG5.2 frozen block membership
def test_block_membership_is_exactly_the_declared_four_theories():
    assert RUN.B12 == ((2, 6), (6, 2), (3, 4), (4, 3))
    assert len(set(RUN.B12)) == 4


def test_every_block_member_has_primitive_budget_24():
    for n, k in RUN.B12:
        assert 2 * n * k == RUN.EXPECTED_BUDGET == 24


def test_block_has_exactly_six_edges_two_dual_four_control():
    edges = list(itertools.combinations(RUN.B12, 2))
    assert len(edges) == 6
    dual = [e for e in edges if RUN.is_b12_dual(*e)]
    ctrl = [e for e in edges if not RUN.is_b12_dual(*e)]
    assert len(dual) == 2 and len(ctrl) == 4
    assert set(dual) == {((2, 6), (6, 2)), ((3, 4), (4, 3))}


def test_dual_edge_labelling_matches_the_backend_certified_pairs():
    """(3,4)<->(4,3) is a frozen certified pair; (2,6)<->(6,2) is the new one."""
    certified = {(tuple(l), tuple(r)) for _, l, r in BK.CERTIFIED_PAIRS}
    assert ((3, 4), (4, 3)) in certified
    assert ((2, 6), (6, 2)) not in certified      # genuinely new, not pre-certified


def test_tolerance_is_declared_and_matches_the_frozen_ag4_value():
    assert RUN.SEM_TOLERANCE == 1e-10


# ------------------------------------------------ AG5.1 new theories
@pytest.mark.parametrize("n,k", RUN.NEW_THEORIES)
def test_new_theory_modular_data_is_consistent(n, k, records):
    chk = records[(n, k)]["checks"]
    assert chk["primary"]["s_unitary"]
    assert chk["primary"]["s_symmetric"]
    assert chk["primary"]["rows_sum_to_one"]
    assert chk["primary"]["nonnegative"]
    assert chk["orbit"]["rows_sum_to_one"]
    assert chk["orbit"]["max_row_sum_deviation"] < 1e-12


@pytest.mark.parametrize("n,k", RUN.NEW_THEORIES)
def test_new_theory_modular_probability_is_phase_invariant(n, k, records):
    md = records[(n, k)]["md"]
    for seed in range(5):
        s2 = SEM.phase_transform(md["S"], seed)
        assert np.allclose(np.abs(s2) ** 2, md["P"], atol=1e-12)
        assert not np.allclose(s2, md["S"])


def test_new_theories_have_matching_sector_counts_and_fixed_points(records):
    a, b = records[(2, 6)]["md"], records[(6, 2)]["md"]
    assert a["Q"] == b["Q"] == 4
    assert a["orbit_sizes"] == [2, 2, 2, 1]
    assert b["orbit_sizes"] == [6, 6, 6, 3]
    assert a["has_fixed_point"] and b["has_fixed_point"]
    # orbit-size measures coincide even though the orbits differ in size
    assert np.allclose(records[(2, 6)]["mu_orbit_size"],
                       records[(6, 2)]["mu_orbit_size"])


@pytest.mark.parametrize("n,k,rank", [(2, 6, 1), (6, 2, 5), (3, 4, 2), (4, 3, 3)])
def test_screening_ranks_match_the_predeclared_values(n, k, rank):
    assert CON.screening_split(n, k)["rank"] == rank == n - 1
    assert RUN.EXPECTED_SCREENING_RANK[(n, k)] == rank


def test_new_bridge_exists_and_intertwines_the_orbit_fusion_tensor():
    b = RUN.verify_new_bridge()
    assert b["theta_intertwines_orbit_fusion"]
    assert b["Q"] == 4
    assert b["max_rounding_residual"] < BK.ROUNDING_TOLERANCE


def test_new_bridge_is_not_inferred_from_semantic_distance():
    src = (ROOT / "scripts" / "run_architecture_geometry_ag5.py").read_text()
    fn = src.split("def verify_new_bridge")[1].split("\ndef ")[0]
    assert "BK.load_pair" in fn
    for forbidden in ("D_sem", "semantic_pair_distance", "argmin", "gromov"):
        assert forbidden not in fn, f"bridge appears derived via {forbidden}"
    assert RUN.verify_new_bridge()["theta_inferred_from_semantic_distance"] is False


# ------------------------------------------------ AG5.4 primary test
def test_equal_budget_separation_holds_with_the_declared_tolerance(records):
    dual, ctrl = [], []
    for a, b in itertools.combinations(RUN.B12, 2):
        d = CON.semantic_pair_distance(records[a], records[b])["D_sem_modular"]
        (dual if RUN.is_b12_dual(a, b) else ctrl).append(d)
    assert len(dual) == 2 and len(ctrl) == 4
    assert all(x <= RUN.SEM_TOLERANCE for x in dual)
    assert all(x > RUN.SEM_TOLERANCE for x in ctrl)
    assert min(ctrl) - max(dual) > 0


def test_both_dual_edges_are_locally_separated(records):
    """D_screening > 0 on both dual edges: they are NOT locally equivalent."""
    for a, b in RUN.B12_DUAL_EDGES:
        scr = CON.screening_pair_split(CON.screening_split(*a),
                                       CON.screening_split(*b))
        assert scr["SCREENING_FULL"] > 0
        assert scr["SCREENING_SHAPE"] > 0


def test_local_distance_is_not_a_duality_classifier(records):
    """A non-dual control must lie between the two dual edges in local distance."""
    loc = {}
    for a, b in itertools.combinations(RUN.B12, 2):
        scr = CON.screening_pair_split(CON.screening_split(*a),
                                       CON.screening_split(*b))
        loc[(a, b)] = scr["SCREENING_FULL"]
    dual = [v for e, v in loc.items() if RUN.is_b12_dual(*e)]
    ctrl = [v for e, v in loc.items() if not RUN.is_b12_dual(*e)]
    assert any(min(dual) < c < max(dual) for c in ctrl), \
        "local distances would separate dual from non-dual, contradicting AG5.5"


# ------------------------------------------------ invariance / no padding
@pytest.mark.parametrize("n,k", RUN.B12)
def test_semantic_distance_invariant_under_sector_relabelling(n, k, records):
    rng = np.random.default_rng(11)
    base = records[(n, k)]
    other = records[(3, 4)] if (n, k) != (3, 4) else records[(2, 6)]
    ref = CON.semantic_pair_distance(base, other)["D_sem_modular"]
    for _ in range(3):
        perm = rng.permutation(base["md"]["Q"])
        shuffled = dict(base)
        shuffled["d_intrinsic"] = base["d_intrinsic"][np.ix_(perm, perm)]
        shuffled["mu_orbit_size"] = base["mu_orbit_size"][perm]
        shuffled["orbit_qdim"] = dict(
            base["orbit_qdim"],
            orbit_qdim_share=list(np.array(
                base["orbit_qdim"]["orbit_qdim_share"])[perm]))
        got = CON.semantic_pair_distance(shuffled, other)["D_sem_modular"]
        assert abs(got - ref) < 1e-10


def test_no_hidden_padding_in_unequal_Q_distances(records):
    seen_unequal = False
    for a, b in itertools.combinations(RUN.B12, 2):
        r = CON.semantic_pair_distance(records[a], records[b])
        assert r["padding_applied"] is False
        assert r["solver_status"].startswith("EXACT")
        assert r["interior_beat_vertex"] is False
        if r["Q_a"] != r["Q_b"]:
            seen_unequal = True
    assert seen_unequal, "block should contain Q=4 vs Q=5 comparisons"


def test_no_new_metric_was_introduced():
    """AG5 must reuse the frozen AG4 definitions only."""
    src = (ROOT / "scripts" / "run_architecture_geometry_ag5.py").read_text()
    assert "def semantic_pair_distance" not in src
    assert "def screening_pair_split" not in src
    assert "def gromov_wasserstein" not in src
    assert "CON.semantic_pair_distance" in src
    assert "CON.screening_pair_split" in src


# ------------------------------------------------ frozen-artifact guards
def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def test_ag5_writes_only_inside_its_own_directory():
    assert AG5.is_dir()
    for p in AG5.iterdir():
        assert p.parent == AG5


def test_frozen_ag0_ag4_artifacts_present_and_verdicts_unchanged():
    for name in ("ARCHITECTURE_GEOMETRY_SPEC.md", "theory_fingerprints.json",
                 "current_geometry.csv", "current_pairwise_distances.csv",
                 "screening_geometry.csv", "screening_pairwise_distances.csv",
                 "tangent_geometry.json", "pairwise_atlas.csv", "SUMMARY.json"):
        assert (AG / name).exists(), name
    assert json.loads((AG / "tangent_geometry.json").read_text())["outcome"] \
        == "PTK_COLLAPSES_TO_PRIOR"
    ag4 = json.loads((AG / "ag4" / "SUMMARY.json").read_text())
    assert ag4["bridge_verdict"] == "SEMANTIC_BRIDGE_HELDOUT_PASS"
    assert ag4["contraction_verdict"] == "DUALITY_CONTRACTION_MIXED"
    assert ag4["n_pairs"] == 28
    for name in ("semantic_geometry.json", "semantic_pairwise_distances.csv",
                 "bridge_heldout_validation.csv", "screening_scale_shape.csv",
                 "contraction_atlas.csv", "matched_controls.json",
                 "AG4_STATUS.md"):
        assert (AG / "ag4" / name).exists(), name


def test_ag4_eight_theory_atlas_was_not_extended():
    """The frozen AG0 atlas must still contain exactly its original eight."""
    assert len(ARCH.ATLAS) == 8
    assert (2, 6) not in ARCH.ATLAS and (6, 2) not in ARCH.ATLAS
    rows = list(csv.DictReader((AG / "ag4" / "contraction_atlas.csv").open()))
    assert len(rows) == 28
    names = {r["theory_a"] for r in rows} | {r["theory_b"] for r in rows}
    assert "SU(2)_6" not in names and "SU(6)_2" not in names


def test_frozen_realdata_hashes_unchanged():
    man = json.loads((ROOT / "campaigns" / "wzw_realdata_benchmark_v1"
                      / "RELEASE_MANIFEST.json").read_text())
    bad = [a["path"] for a in man["artifacts"]
           if not (ROOT / a["path"]).exists()
           or _sha(ROOT / a["path"]) != a["sha256"]]
    assert not bad, bad


def test_ag5_artifacts_record_the_declared_verdicts():
    s = json.loads((AG5 / "SUMMARY.json").read_text())
    assert s["equal_budget_separation"] in (
        "EQUAL_BUDGET_SEPARATION_PASS", "EQUAL_BUDGET_SEPARATION_FAIL")
    assert s["primitive_budget_verdict"] in (
        "PRIMITIVE_BUDGET_CONFOUND_BROKEN", "PRIMITIVE_BUDGET_CONFOUND_PERSISTS")
    assert s["two_axis_verdict"] in (
        "TWO_AXIS_ARCHITECTURE_PICTURE_SUPPORTED",
        "TWO_AXIS_ARCHITECTURE_PICTURE_NOT_SUPPORTED")
    assert s["model_trained"] is False
    assert s["new_metric_introduced"] is False
    blk = json.loads((AG5 / "equal_budget_block.json").read_text())
    assert blk["declared_before_distances"] is True
    assert blk["all_equal_expected_budget"] is True
    assert len(blk["predeclared_dual_edges"]) == 2
    assert len(blk["predeclared_nondual_controls"]) == 4
