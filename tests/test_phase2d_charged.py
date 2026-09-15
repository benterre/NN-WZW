"""Phase 2d: charged vertices, branching, background obstruction, Phase 4 closure."""
from __future__ import annotations

import hashlib, json
from pathlib import Path

import numpy as np
import pytest

from nnwzw.blocks import charged as CH

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "level-rank-metric" / "phase2d"
UP = Path("/Users/brandonrobinson/Downloads/NN-WZW-main-2/level-rank-metric")


@pytest.fixture(scope="module")
def br():
    return CH.branching_projectors()


# ---------------- C1/C2 charged-sector CAR ----------------
def test_charged_sector_matrix_element_is_a_determinant():
    L = 8
    rng = np.random.default_rng(0)
    bra = CH.charge6_background(L, np.eye(L, dtype=complex)[0])
    kets = [rng.normal(size=L * 6) + 1j * rng.normal(size=L * 6) for _ in range(6)]
    m = np.array([[np.vdot(w, u) for u in kets] for w in bra])
    assert abs(CH.slater_amplitude(bra, kets) - np.linalg.det(m)) < 1e-10


def test_amplitude_is_antisymmetric_under_exchange_of_two_fermions():
    L = 8
    rng = np.random.default_rng(1)
    bra = CH.charge6_background(L, np.eye(L, dtype=complex)[0])
    kets = [rng.normal(size=L * 6) + 1j * rng.normal(size=L * 6) for _ in range(6)]
    a = CH.slater_amplitude(bra, kets)
    kets[0], kets[1] = kets[1], kets[0]
    assert abs(CH.slater_amplitude(bra, kets) + a) < 1e-10


def test_repeated_one_particle_vector_annihilates_the_amplitude():
    L = 8
    rng = np.random.default_rng(2)
    bra = CH.charge6_background(L, np.eye(L, dtype=complex)[0])
    v = rng.normal(size=L * 6) + 1j * rng.normal(size=L * 6)
    kets = [v, v] + [rng.normal(size=L * 6) + 1j * rng.normal(size=L * 6)
                     for _ in range(4)]
    assert abs(CH.slater_amplitude(bra, kets)) < 1e-10


def test_charge_conservation_background_has_exactly_six_covectors():
    bra = CH.charge6_background(10, np.eye(10, dtype=complex)[0])
    assert len(bra) == 6
    assert all(b.shape == (60,) for b in bra)


# ---------------- C4 branching ----------------
def test_lambda2_branching_dimensions_and_orthogonality(br):
    assert len(br["basis"]) == 15
    assert br["dim_triplet"] == 9 and br["dim_singlet"] == 6
    assert br["dim_triplet"] + br["dim_singlet"] == 15
    assert br["orthogonal"]
    assert br["completeness"] < 1e-10


def test_branch_projectors_are_hermitian_idempotent(br):
    for key in ("P_triplet", "P_singlet"):
        p = br[key]
        assert np.max(np.abs(p - p.conj().T)) < 1e-10
        assert np.max(np.abs(p @ p - p)) < 1e-10


def test_block_channel_dimensions_are_two():
    """The frozen fusion-channel count on each side is two."""
    from nnwzw.blocks import kz
    g2 = [kz.su2_generators(1)] * 2 + [kz.su2_generators(2)] * 2
    g3 = [kz.su3_generators(False)] * 2 + [kz.su3_generators(True)] * 2
    assert kz.kz_system(g2, [2, 2, 3, 3], 5.0)["dimension"] == 2
    assert kz.kz_system(g3, [3, 3, 3, 3], 5.0)["dimension"] == 2


# ---------------- C3 obstruction ----------------
def test_su6_invariant_background_must_be_a_product_subspace():
    """Schur: E = C^6 irreducible, so a 6-dim invariant subspace is psi (x) E."""
    L = 5
    gens = []
    for a in range(6):
        for b in range(a + 1, 6):
            m = np.zeros((6, 6), dtype=complex); m[a, b] = 1; m[b, a] = -1
            gens.append(m)
    psi = np.linalg.qr(np.random.default_rng(3).normal(size=(L, 1)))[0][:, 0]
    wp = np.array([np.kron(psi, np.eye(6)[a]) for a in range(6)]).T
    q, _ = np.linalg.qr(wp)
    p_prod = q @ q.conj().T
    for g in gens:
        gg = np.kron(np.eye(L), g)
        assert np.max(np.abs(gg @ p_prod - p_prod @ gg)) < 1e-10
    rng = np.random.default_rng(4)
    w = rng.normal(size=(L * 6, 6)) + 1j * rng.normal(size=(L * 6, 6))
    q2, _ = np.linalg.qr(w)
    p_rand = q2 @ q2.conj().T
    worst = max(float(np.max(np.abs(np.kron(np.eye(L), g) @ p_rand
                                    - p_rand @ np.kron(np.eye(L), g)))) for g in gens)
    assert worst > 1e-3          # a generic subspace is NOT invariant


def test_covariant_background_collapses_the_channels(br):
    """The recorded obstruction: F_P(x) = s(x) C, identical in both channels."""
    L, m = 16, 6
    p = CH.hardy_projector(L, m)
    bg = np.eye(L, dtype=complex)[0]
    basis = br["basis"]
    t, s = br["triplet_basis"], br["singlet_basis"]
    a1, a2 = np.eye(6, dtype=complex)[2], np.eye(6, dtype=complex)[5]

    def amp(x, b3, b4):
        z = [4.0, 1.0 / x, 1.6, 2.7]
        bra = CH.charge6_background(L, bg)
        tot = 0
        for c3, f3a, f3b in CH.lambda2_flavour_pair(b3, basis):
            for c4, f4a, f4b in CH.lambda2_flavour_pair(b4, basis):
                k = CH.one_particle_vectors([z[0], z[1], z[2], z[2], z[3], z[3]],
                                            [a1, a2, f3a, f3b, f4a, f4b], p, L)
                tot += c3 * c4 * CH.slater_amplitude(bra, k)
        return tot

    ratios = []
    for x in (0.2, 0.4, 0.6, 0.8):
        at, asg = amp(x, t[:, 0], t[:, 6]), amp(x, s[:, 0], s[:, 3])
        if abs(asg) > 1e-14:
            ratios.append(abs(at / asg))
    assert ratios, "both branches vanished; the probe is uninformative"
    assert max(ratios) - min(ratios) < 1e-8, "channels must collapse to one ratio"


def test_no_fitted_output_adapter_anywhere():
    src = (ROOT / "nnwzw" / "blocks" / "charged.py").read_text()
    for forbidden in ("lstsq", "curve_fit", "minimize", "adapter", "fit("):
        assert forbidden not in src


# ---------------- verdicts / artifacts ----------------
def test_phase2_verdict_is_ambiguous_and_no_training_claimed():
    s = json.loads((D / "RESEARCH_STATE.json").read_text())
    assert s["phase2_verdict"] == "CHARGED_BACKGROUND_AMBIGUOUS"
    assert s["training_run"] is False
    assert s["compression_claimed"] is False
    assert s["verdicts_are_separate"] is True
    for name in ("training_protocol.json", "duality_validation.json",
                 "canonical_validation.json"):
        assert json.loads((D / name).read_text())["status"] == "NOT_RUN"


def test_phase4_verdict_and_bounded_regression():
    s = json.loads((D / "RESEARCH_STATE.json").read_text())
    assert s["phase4_verdict"] == "PHASE4_HIGHER_CURRENT_MOMENTS_CLOSED_FINITE_CAR"
    r = json.loads((D / "PHASE4_REGRESSION.json").read_text())
    assert r["matched"] == r["files_checked"] == 47
    assert r["mismatched"] == 0 and r["missing"] == 0
    assert r["monte_carlo_regenerated"] is False


@pytest.mark.skipif(not UP.is_dir(), reason="upstream snapshot not mounted")
def test_upstream_phase2b_2c_artifacts_unmodified():
    rec = json.loads((D / "UPSTREAM_HASHES.json").read_text())
    bad = []
    for phase in ("phase2b", "phase2c"):
        for rel, want in rec.get(phase, {}).get("hashes", {}).items():
            p = UP / rel
            if not p.exists() or hashlib.sha256(p.read_bytes()).hexdigest() != want:
                bad.append(rel)
    assert not bad, bad[:5]


def test_frozen_repo_artifacts_untouched():
    t1 = json.loads((ROOT / "campaigns" / "phase2_test1_common_observable_v1"
                     / "SUMMARY.json").read_text())
    assert t1["O5"] == "FIRST_LEVEL_RANK_BLOCK_MAP_CERTIFIED"
    w = json.loads((ROOT / "campaigns" / "wzw_operator_rebuild_v1"
                    / "SUMMARY.json").read_text())
    assert w["R1"] == "FERMIONIC_AFFINE_SUN_K_CERTIFIED"
    p0 = json.loads((ROOT / "campaigns" / "positive_level_stochastic_v1"
                     / "SUMMARY.json").read_text())
    assert p0["P0C_status"] == "NO_POSITIVE_STOCHASTIC_COMPLETION_IN_TESTED_CLASS"
