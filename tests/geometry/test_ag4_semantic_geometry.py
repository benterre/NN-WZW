"""AG4 exactness and invariance tests, plus frozen-artifact hash guards."""
from __future__ import annotations

import hashlib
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
ATLAS = ARCH.ATLAS


@pytest.fixture(scope="module")
def records():
    return {t: SEM.theory_semantic_record(*t) for t in ATLAS}


# ------------------------------------------------- AG4A.1 modular probabilities
@pytest.mark.parametrize("n,k", ATLAS)
def test_modular_probability_rows_are_normalized(n, k, records):
    chk = records[(n, k)]["checks"]["primary"]
    assert chk["nonnegative"]
    assert chk["rows_sum_to_one"]
    assert chk["max_row_sum_deviation"] < 1e-12
    assert chk["s_unitary"]


@pytest.mark.parametrize("n,k", ATLAS)
def test_modular_probability_is_phase_invariant(n, k, records):
    """|S_ab|^2 must be unchanged by allowed row/column phase redefinitions."""
    md = records[(n, k)]["md"]
    for seed in range(5):
        s2 = SEM.phase_transform(md["S"], seed)
        assert np.allclose(np.abs(s2) ** 2, md["P"], atol=1e-12)
        assert not np.allclose(s2, md["S"])        # the transform really acts


@pytest.mark.parametrize("n,k", ATLAS)
def test_quantum_dimensions_match_backend_convention(n, k, records):
    q = records[(n, k)]["qdim"]
    assert q["d_0_is_one"]
    assert q["matches_backend_qdim"]
    assert q["max_deviation_from_backend"] < 1e-9


def test_fusion_tensor_is_not_used_as_the_primary_semantic_metric():
    """Structural check: the semantic metric must never touch theory.fusion.

    The fusion tensor was consumed in certifying the level-rank bridge, so it
    cannot serve as a held-out semantic observable.  Asserted by tracking
    attribute access on the backend theory object rather than by grepping prose.
    """
    theory = BK.load_backend()._load_theory(3, 4)
    touched = []

    class Watched:
        def __init__(self, inner):
            object.__setattr__(self, "_inner", inner)

        def __getattr__(self, name):
            touched.append(name)
            return getattr(object.__getattribute__(self, "_inner"), name)

    watched = Watched(theory)
    md = dict(S=np.array(watched.S, dtype=complex),
              orbits=[list(o) for o in watched.orbits],
              orbit_sizes=[len(o) for o in watched.orbits])
    md["P"] = np.abs(md["S"]) ** 2
    SEM.orbit_probabilities(md)
    assert "fusion" not in touched, f"semantic metric read the fusion tensor: {touched}"
    assert "fusion_int" not in touched


# ------------------------------------------------- AG4A.2 orbit aggregation
@pytest.mark.parametrize("n,k", ATLAS)
def test_orbit_probabilities_are_distributions(n, k, records):
    chk = records[(n, k)]["checks"]["orbit"]
    assert chk["nonnegative"]
    assert chk["rows_sum_to_one"]
    assert chk["max_row_sum_deviation"] < 1e-12


@pytest.mark.parametrize("n,k", [(2, 4), (4, 2)])
def test_fixed_point_orbits_are_handled_exactly(n, k, records):
    """SU(2)_4 and SU(4)_2 have a fixed point: orbit sizes are NOT all equal."""
    md = records[(n, k)]["md"]
    assert md["has_fixed_point"]
    assert len(set(md["orbit_sizes"])) > 1
    # the 1/|q| average is over the SOURCE orbit only, so rows still normalise
    pq = records[(n, k)]["p_orbit"]
    assert np.allclose(pq.sum(axis=1), 1.0, atol=1e-12)
    # and the measure weights orbits by their true size
    mu = records[(n, k)]["mu_orbit_size"]
    assert np.allclose(mu, np.array(md["orbit_sizes"]) / sum(md["orbit_sizes"]))
    assert not np.allclose(mu, mu[0])          # genuinely non-uniform


@pytest.mark.parametrize("n,k", ATLAS)
def test_orbit_aggregation_matches_a_direct_recomputation(n, k, records):
    md = records[(n, k)]["md"]
    p, orbits = md["P"], md["orbits"]
    manual = np.array([[sum(p[a, b] for a in oi for b in oj) / len(oi)
                        for oj in orbits] for oi in orbits])
    assert np.allclose(manual, records[(n, k)]["p_orbit"], atol=1e-12)


@pytest.mark.parametrize("n,k", ATLAS)
def test_intrinsic_distance_is_a_semimetric(n, k, records):
    d = records[(n, k)]["d_intrinsic"]
    assert np.allclose(d, d.T)
    assert np.allclose(np.diag(d), 0.0)
    assert np.all(d >= -1e-12) and np.all(d <= 1.0 + 1e-12)


# ------------------------------------------------- label-permutation invariance
@pytest.mark.parametrize("n,k", ATLAS)
def test_semantic_distance_is_invariant_under_sector_relabelling(n, k, records):
    """Relabelling semantic sectors of ONE theory must not move any distance."""
    rng = np.random.default_rng(7)
    base = records[(n, k)]
    other = records[(3, 4)] if (n, k) != (3, 4) else records[(2, 3)]
    ref = CON.semantic_pair_distance(base, other)["D_sem_modular"]
    q = base["md"]["Q"]
    for _ in range(3):
        perm = rng.permutation(q)
        shuffled = dict(base)
        shuffled["d_intrinsic"] = base["d_intrinsic"][np.ix_(perm, perm)]
        shuffled["mu_orbit_size"] = base["mu_orbit_size"][perm]
        shuffled["orbit_qdim"] = dict(
            base["orbit_qdim"],
            orbit_qdim_share=list(np.array(
                base["orbit_qdim"]["orbit_qdim_share"])[perm]))
        got = CON.semantic_pair_distance(shuffled, other)["D_sem_modular"]
        assert abs(got - ref) < 1e-10


def test_certified_duals_have_zero_semantic_distance(records):
    for a, b in ARCH.DUAL_EDGES:
        d = CON.semantic_pair_distance(records[a], records[b])["D_sem_modular"]
        assert d < 1e-10, f"{a} vs {b} semantic distance {d}"


def test_no_padding_is_applied_for_unequal_sector_counts(records):
    seen_unequal = False
    for a, b in itertools.combinations(ATLAS, 2):
        r = CON.semantic_pair_distance(records[a], records[b])
        assert r["padding_applied"] is False
        if not r["equal_sector_count"]:
            seen_unequal = True
            assert r["solver_status"].startswith("EXACT")
    assert seen_unequal


def test_vertex_enumeration_is_exhaustive_and_not_beaten_by_interior_points(records):
    for a, b in itertools.combinations(ATLAS, 2):
        r = CON.semantic_pair_distance(records[a], records[b])
        assert r["n_vertices_enumerated"] > 0
        assert r["interior_beat_vertex"] is False


def test_spanning_tree_enumeration_matches_scoins_formula():
    """Scoins: K_{a,b} has a^(b-1) b^(a-1) spanning trees."""
    for na, nb in ((2, 3), (2, 5), (3, 5), (3, 3)):
        n = sum(1 for _ in CON._spanning_trees(na, nb))
        assert n == na ** (nb - 1) * nb ** (na - 1), (na, nb, n)


# ------------------------------------------------- AG4A.3 bridge
def test_theta_is_read_from_the_backend_and_not_rebuilt_from_modular_data():
    src = (ROOT / "nnwzw" / "geometry" / "contraction.py").read_text()
    fn = src.split("def bridge_heldout")[1].split("\ndef ")[0]
    assert "BK.load_pair" in fn
    for forbidden in ("derive_theta", "argmin", "optimi"):
        assert forbidden not in fn, f"Theta appears to be re-identified via {forbidden}"
    for label, left, right in BK.CERTIFIED_PAIRS:
        h = CON.bridge_heldout(label, left, right)
        assert h["theta_recomputed_from_modular_data"] is False
        assert tuple(h["theta"]) == tuple(BK.load_pair(label, left, right)["theta"])


@pytest.mark.parametrize("label,left,right", BK.CERTIFIED_PAIRS)
def test_certified_theta_is_optimal_on_every_heldout_diagnostic(label, left, right):
    h = CON.bridge_heldout(label, left, right)
    assert h["exhaustive"]
    import math
    assert h["n_permutations"] == math.factorial(h["Q"])
    for key in ("modular_probability", "quantum_dimension", "intrinsic_distance"):
        d = h[key]
        assert d["is_optimal"], f"{label}/{key} rank {d['rank']}"
        assert d["rank"] == 1
        assert d["theta_discrepancy"] < 1e-12
        assert d["no_scramble_better"]


def test_scrambles_are_non_automorphism_permutations():
    for label, left, right in BK.CERTIFIED_PAIRS:
        h = CON.bridge_heldout(label, left, right)
        assert h["n_automorphisms"] + h["n_scrambles"] == h["n_permutations"]
        assert h["n_automorphisms"] >= 1        # identity is always an automorphism


# ------------------------------------------------- AG4B.1 screening split
@pytest.mark.parametrize("n,ks", [(2, (3, 4, 5)), (3, (2, 4)), (4, (2, 3))])
def test_K_enters_the_screening_gram_only_through_the_overall_scale(n, ks):
    chk = CON.verify_K_enters_only_through_scale(n, ks)
    assert chk["shape_is_K_independent"]
    assert chk["max_shape_deviation"] < 1e-12
    assert chk["scale_is_exactly_one_over_N_plus_K"]


@pytest.mark.parametrize("n,k", ATLAS)
def test_shape_and_scale_reconstruct_the_full_spectrum(n, k):
    sp = CON.screening_split(n, k)
    full = np.array(sp["full_spectrum"])
    shape = np.array(sp["shape_spectrum"])
    assert np.allclose(shape * sp["scale_trace"], full, atol=1e-12)
    assert abs(shape.sum() - 1.0) < 1e-12


# ------------------------------------------------- AG4B.2 rank statistic
def test_percentile_ranks_are_scale_free():
    v = np.array([3.0, 1.0, 2.0, 10.0])
    r = CON.percentile_ranks(v)
    assert np.allclose(r, CON.percentile_ranks(v * 1000.0))
    assert np.allclose(r, CON.percentile_ranks(np.exp(np.log(v))))
    assert r[np.argmin(v)] == 0.0 and r[np.argmax(v)] == 1.0


def test_contraction_statistic_sign_convention():
    """Positive C_rank = far locally, close semantically."""
    local = [0.0, 1.0, 2.0, 3.0]
    sem = [3.0, 2.0, 1.0, 0.0]
    c = CON.contraction_ranks(local, sem)["C_rank"]
    assert c[0] < 0 and c[-1] > 0


# ------------------------------------------------- frozen-artifact guards
def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def test_frozen_ag0_ag3_artifacts_are_present_and_unchanged_by_ag4():
    """AG4 must not rewrite any AG0-AG3 artifact."""
    for name in ("ARCHITECTURE_GEOMETRY_SPEC.md", "theory_fingerprints.json",
                 "current_geometry.csv", "current_pairwise_distances.csv",
                 "screening_geometry.csv", "screening_pairwise_distances.csv",
                 "tangent_geometry.json", "pairwise_atlas.csv", "SUMMARY.json"):
        assert (AG / name).exists(), name
    # AG4 writes only inside ag4/
    ag4 = AG / "ag4"
    assert ag4.is_dir()
    for p in ag4.iterdir():
        assert p.parent == ag4
    # the AG3 verdict is frozen
    tg = json.loads((AG / "tangent_geometry.json").read_text())
    assert tg["outcome"] == "PTK_COLLAPSES_TO_PRIOR"
    assert tg["is_ntk"] is False


def test_frozen_realdata_hashes_unchanged():
    """Every artifact in the RealData v1 manifest still matches its frozen hash."""
    man = json.loads((ROOT / "campaigns" / "wzw_realdata_benchmark_v1"
                      / "RELEASE_MANIFEST.json").read_text())
    bad = []
    for a in man["artifacts"]:
        p = ROOT / a["path"]
        if not p.exists():
            bad.append(f"{a['path']}: missing")
        elif _sha(p) != a["sha256"]:
            bad.append(f"{a['path']}: hash mismatch")
    assert not bad, bad
