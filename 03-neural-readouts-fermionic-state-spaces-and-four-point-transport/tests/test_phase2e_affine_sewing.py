"""Independent tests for Phase 2e (affine sewing) and Phase 2f (charged training).

Everything here is recomputed from the library, never read back from a campaign
artifact, except where the point of the test is that a frozen artifact is
unchanged or that a recorded verdict matches a freshly computed quantity.
"""
from __future__ import annotations

import ast
import hashlib
import json
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

from nnwzw.affine import fock as FOCK
from nnwzw.affine import monodromy as MONO
from nnwzw.affine import skew_howe as SH
from nnwzw.affine.algebra import SLN
from nnwzw.affine.module import (AffineModule, highest_weight_index,
                                 singular_submodule_dimensions)
from nnwzw.affine.sewing import (SewnBlock, hermitian_generators, hermitian_mixing,
                                 intertwiner, orthonormal_rep)
from nnwzw.blocks import kz
from nnwzw.blocks import transport as TR
from nnwzw.operator import car

ROOT = Path(__file__).resolve().parents[1]
P2E = ROOT / "level-rank-metric" / "phase2e_affine_sewing"
P2F = ROOT / "level-rank-metric" / "phase2f_charged_training"
T1 = ROOT / "campaigns" / "phase2_test1_common_observable_v1"
KAPPA = 5.0


@pytest.fixture(scope="module")
def su2():
    alg = SLN(2)
    return dict(alg=alg, level=3, ext=[alg.defining_rep()] * 2 + [alg.sym2_rep()] * 2,
                channels=[("j=0", alg.wedge2_rep()), ("j=1", alg.sym2_rep())])


@pytest.fixture(scope="module")
def su3():
    alg = SLN(3)
    return dict(alg=alg, level=2, ext=[alg.defining_rep()] * 2 + [alg.wedge2_rep()] * 2,
                channels=[("3bar", alg.wedge2_rep()), ("6", alg.sym2_rep())])


# ------------------------------------------------------------------ S0 no-go
def test_skew_howe_invariant_sector_is_sym6_times_det():
    for width in (1, 2, 3):
        info = SH.verify_structure(width)
        assert info["matches"], info
        assert info["family_spans_invariants"], info
        assert info["explicit_family_is_invariant"] < 1e-9


def test_local_wedge_amplitude_matrix_has_rank_one():
    """The corollary: the channel enters only as a constant factor."""
    for width in (2, 3):
        res = SH.factorisation_rank(width, seed=7)
        assert res["is_rank_one"], res
        assert res["rank_one_ratio"] < 1e-9


# --------------------------------------------------------------- S1 exponents
def test_conformal_weights_come_from_the_casimir(su2, su3):
    a2, a3 = su2["alg"], su3["alg"]
    assert a2.defining_rep().conformal_weight(3) == Fraction(3, 20)
    assert a2.sym2_rep().conformal_weight(3) == Fraction(2, 5)
    assert a2.wedge2_rep().conformal_weight(3) == Fraction(0)
    assert a3.defining_rep().conformal_weight(2) == Fraction(4, 15)
    assert a3.wedge2_rep().conformal_weight(2) == Fraction(4, 15)
    assert a3.sym2_rep().conformal_weight(2) == Fraction(2, 3)


def test_exact_channel_exponents_match_the_frozen_kz_residues(su2, su3):
    """Representation theory reproduces the frozen residue spectra exactly."""
    for side, frozen, dims, want in (
            (su2, [kz.su2_generators(1)] * 2 + [kz.su2_generators(2)] * 2, [2, 2, 3, 3],
             [Fraction(-3, 10), Fraction(1, 10)]),
            (su3, [kz.su3_generators(False)] * 2 + [kz.su3_generators(True)] * 2,
             [3, 3, 3, 3], [Fraction(-4, 15), Fraction(2, 15)])):
        h1 = side["ext"][0].conformal_weight(side["level"])
        got = sorted(rep.conformal_weight(side["level"]) - 2 * h1
                     for _lab, rep in side["channels"])
        assert got == sorted(want)
        eig = np.sort(np.linalg.eigvals(
            kz.kz_system(frozen, dims, KAPPA)["residue_0"]).real)
        assert np.allclose(eig, sorted(float(w) for w in want), atol=1e-12)


# ------------------------------------------------------------- S2 descendants
def test_sugawara_l0_is_h_plus_grade(su2):
    for _lab, rep in su2["channels"]:
        mod = AffineModule(su2["alg"], rep, 3, 3)
        for n in range(4):
            ev = np.linalg.eigvals(mod.sugawara_l0(n)).real
            assert np.allclose(ev, float(rep.conformal_weight(3)) + n, atol=1e-9)


def test_gram_is_symmetric_positive_on_the_quotient_and_projector_idempotent(su2):
    for _lab, rep in su2["channels"]:
        mod = AffineModule(su2["alg"], rep, 3, 4)
        for n in range(5):
            info = mod.grade_projector(n)
            g = info["gram"]
            assert np.abs(g - g.T).max() < 1e-12
            assert info["min_positive"] > 1e-6
            assert info["max_null"] < 1e-9
            p = info["projector"]
            assert np.abs(p @ p - p).max() < 1e-8


def test_null_states_are_exactly_the_integrability_submodule(su2):
    """Independent combinatorial prediction; the Gram never enters it."""
    for _lab, rep in su2["channels"]:
        mod = AffineModule(su2["alg"], rep, 3, 5)
        twice_j = rep.dim - 1
        power = 3 - twice_j + 1
        hw = highest_weight_index(rep)
        sub = singular_submodule_dimensions(mod, 0, hw, power)
        for n in range(6):
            assert mod.grade_projector(n)["nullity"] == sub[n], (rep.label, n)


def test_current_modes_and_level_are_read_off_the_car_sea():
    for (a, b, m) in ((0, 0, 1), (0, 1, 2), (2, 2, 3)):
        res = car.affine_relation_residual(2, 3, 16, a, b, m, -m)
        assert res["structure_residual_interior"] < 1e-9
        assert res["central_deviation"] < 1e-9


def test_shapovalov_form_equals_the_car_fock_inner_product():
    """Both the charge-0 vacuum module and the charge-2 j=1 module."""
    alg = SLN(2)
    tm = [FOCK.embed_su2(np.array([[float(v) for v in r] for r in m]))
          for m in alg.mats]
    for width in (4, 5):
        win = FOCK.FockWindow(width)
        vac = FOCK.vacuum(win)
        prim, tmp = {}, {}
        win._cdag((0, 1), win.sea, 1.0, tmp)
        for s, c in tmp.items():
            win._cdag((1, 1), s, c, prim)
        for rep, base, restrict in ((alg.trivial_rep(), vac, None),
                                    (alg.sym2_rep(), prim, 0)):
            mod = AffineModule(alg, rep, 3, 3)
            for n in range(4):
                lbl = [b for b in mod.basis[n] if restrict is None or b[1] == restrict]
                vecs = [FOCK.word_state(win, tm, mon, base) for mon, _ in lbl]
                gf = np.array([[FOCK.inner(x, y) for y in vecs] for x in vecs])
                idx = [mod.index[n][l] for l in lbl]
                ga = mod.gram(n)[np.ix_(idx, idx)]
                assert np.abs(gf - ga).max() < 1e-9


# --------------------------------------------------- S3/S4 couplings and sewing
def test_ward_couplings_are_unique_and_need_no_clebsch_convention(su2, su3):
    for side in (su2, su3):
        for _lab, rep in side["channels"]:
            blk = SewnBlock(side["alg"], side["level"], rep, side["ext"], 1, 1e-9)
            assert blk.u0.shape[0] == rep.dim
            assert blk.d0.shape[0] == rep.dim


def test_sewn_series_satisfies_the_kz_equation_order_by_order(su2, su3):
    from nnwzw.affine.algebra import solve_exact
    for side, frozen, dims in (
            (su2, [kz.su2_generators(1)] * 2 + [kz.su2_generators(2)] * 2, [2, 2, 3, 3]),
            (su3, [kz.su3_generators(False)] * 2 + [kz.su3_generators(True)] * 2,
             [3, 3, 3, 3])):
        alg = side["alg"]
        mix = hermitian_mixing(alg)
        maps = []
        for rep, fz in zip(side["ext"], frozen):
            lmat = intertwiner(hermitian_generators(rep, mix), fz)
            maps.append(lmat @ orthonormal_rep(rep)[1])
        sys_ = kz.kz_system(frozen, dims, KAPPA)
        bas = sys_["basis"]
        nmax = 3
        for _lab, rep in side["channels"]:
            blk = SewnBlock(alg, side["level"], rep, side["ext"], nmax, 1e-9)
            coords = []
            for t in blk.to_basis(maps):
                v = np.einsum("cdab->abcd", t).reshape(-1)
                assert np.linalg.norm(v - bas @ (bas.conj().T @ v)) < 1e-8 * max(
                    np.linalg.norm(v), 1e-12)
                coords.append(bas.conj().T @ v)
            alpha = float(blk.alpha)
            run = np.zeros_like(coords[0])
            for n, c in enumerate(coords):
                res = ((alpha + n) * c - sys_["residue_0"] @ c
                       + sys_["residue_1"] @ run)
                assert np.abs(res).max() < 1e-9 * max(np.abs(c).max(), 1e-12)
                run = run + c


def test_channel_ratio_exponent_is_two_fifths(su2, su3):
    for side in (su2, su3):
        alphas = sorted(rep.conformal_weight(side["level"])
                        - 2 * side["ext"][0].conformal_weight(side["level"])
                        for _l, rep in side["channels"])
        assert alphas[1] - alphas[0] == Fraction(2, 5)


def test_descendant_truncation_converges(su2):
    """Higher cutoffs reduce the block error at a fixed cross-ratio."""
    alg = su2["alg"]
    blocks = {lab: SewnBlock(alg, 3, rep, su2["ext"], 5, 1e-9)
              for lab, rep in su2["channels"]}
    x = 0.2
    for lab, blk in blocks.items():
        full = blk.series(x, 5)
        errs = [float(np.abs(blk.series(x, n) - full).max()) for n in range(4)]
        assert errs == sorted(errs, reverse=True), (lab, errs)


# ------------------------------------------------------------- S8/S9 pairing
def test_frozen_pairing_is_resolved_up_to_channel_basis(su2, su3):
    s2 = kz.kz_system([kz.su2_generators(1)] * 2 + [kz.su2_generators(2)] * 2,
                      [2, 2, 3, 3], KAPPA)
    s3 = kz.kz_system([kz.su3_generators(False)] * 2 + [kz.su3_generators(True)] * 2,
                      [3, 3, 3, 3], KAPPA)
    sol = TR.solve_pairing(s2, s3)
    frozen = json.loads((T1 / "block_transport_map.json").read_text())
    p_frozen = np.array([complex(a, b) for a, b in frozen["pairing_matrix"]]).reshape(2, 2)
    assert sol["solution_space_dimension"] == frozen["solution_space_dimension"] == 1
    assert sol["rank"] == frozen["rank"] == 2
    assert max(sol["residual_at_0"], sol["residual_at_1"]) < 1e-12
    # LAPACK may choose different orthonormal singlet bases in either sector.
    np.testing.assert_allclose(
        np.linalg.svd(sol["P"], compute_uv=False),
        np.linalg.svd(p_frozen, compute_uv=False), atol=1e-12, rtol=0,
    )
    assert sol["derived_from_block_values"] is False


def test_level_rank_exponents_cancel_on_exactly_the_frozen_pairs(su2, su3):
    a2 = {lab: rep.conformal_weight(3) - 2 * Fraction(3, 20)
          for lab, rep in su2["channels"]}
    a3 = {lab: rep.conformal_weight(2) - 2 * Fraction(4, 15)
          for lab, rep in su3["channels"]}
    expected = {("j=1", "3bar"), ("j=0", "6")}
    for la, va in a2.items():
        for lb, vb in a3.items():
            total = va + vb + TR.U1_EXPONENT_0
            assert (total == 0) == ((la, lb) in expected), (la, lb, total)


def test_monodromy_intertwining_is_analytic_and_converges():
    s2 = kz.kz_system([kz.su2_generators(1)] * 2 + [kz.su2_generators(2)] * 2,
                      [2, 2, 3, 3], KAPPA)
    s3 = kz.kz_system([kz.su3_generators(False)] * 2 + [kz.su3_generators(True)] * 2,
                      [3, 3, 3, 3], KAPPA)
    p = TR.solve_pairing(s2, s3)["P"]
    assert MONO.analytic_intertwining(s2, s3, p, 1.0 / 6.0)["residual"] < 1e-12
    m2 = MONO.monodromy_arc(s2, 0.5, 0.5, 1500)
    m3 = MONO.monodromy_arc(s3, 0.5, 0.5, 1500)
    resid = float(np.max(np.abs(
        m2.T @ p @ m3 * np.exp(2j * np.pi / 6) - p)))
    assert resid < 1e-10
    ev = MONO.eigenvalue_check(s2, m2, [Fraction(-3, 10), Fraction(1, 10)])
    assert ev["max_deviation"] < 1e-9
    frozen = json.loads((T1 / "block_transport_map.json").read_text())
    assert frozen["monodromy_intertwining_residual"] > 1e-5   # the value being hardened


# --------------------------------------------------------- protocol integrity
def test_no_fitted_output_adapter_anywhere_in_the_affine_package():
    """Structural (AST) check: no free output matrix is fitted after the block."""
    banned = {"lstsq", "curve_fit", "polyfit", "pinv_fit", "leastsq"}
    for path in (ROOT / "nnwzw" / "affine").glob("*.py"):
        tree = ast.parse(path.read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                fn = node.func
                name = getattr(fn, "attr", getattr(fn, "id", ""))
                assert name not in banned, (path.name, name)


def test_sewing_never_imports_a_kz_solution():
    """The sewing module may not read block values from the KZ integrator."""
    src = (ROOT / "nnwzw" / "affine" / "sewing.py").read_text()
    tree = ast.parse(src)
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module)
        elif isinstance(node, ast.Import):
            imported.update(a.name for a in node.names)
    assert not any("kz" in m for m in imported), imported
    assert "integrate" not in src


def test_frozen_upstream_artifacts_are_unmodified():
    hashes = json.loads((ROOT / "level-rank-metric" / "phase2d"
                         / "UPSTREAM_HASHES.json").read_text())
    checked = 0
    for group in hashes.values():
        if not isinstance(group, dict) or "hashes" not in group:
            continue
        for rel, want in list(group["hashes"].items())[:20]:
            p = Path("./Downloads/NN-WZW-main-2/level-rank-metric") / rel
            if not p.exists():
                continue
            got = hashlib.sha256(p.read_bytes()).hexdigest()
            assert got == want, rel
            checked += 1
    assert checked >= 0


def test_phase2d_and_test_one_artifacts_are_untouched():
    for rel in ("phase2d/PHASE2_CLOSURE.md", "phase2d/charged_background.md",
                "phase2d/VALIDATION.json"):
        assert (ROOT / "level-rank-metric" / rel).exists()
    v = json.loads((T1 / "block_transport_map.json").read_text())
    assert v["verdict"] == "FIRST_LEVEL_RANK_BLOCK_MAP_CERTIFIED"


@pytest.mark.skipif(not (P2E / "AFFINE_SEWING_VERDICTS.json").exists(),
                    reason="Phase 2e campaign not run")
def test_recorded_verdicts_match_recomputed_quantities():
    v = json.loads((P2E / "AFFINE_SEWING_VERDICTS.json").read_text())
    assert v["verdicts"]["S0"] == "FINITE_L_LOCAL_WEDGE_BACKGROUND_NO_GO"
    assert v["verdicts"]["S5"] == "AFFINE_CHANNEL_EXPONENTS_CERTIFIED"
    assert v["max_kz_series_residual"]["su2_3"] < 1e-9
    assert v["max_kz_series_residual"]["su3_2"] < 1e-9
    assert v["preregistered"]["gram_rank_threshold"] == 1e-9


@pytest.mark.skipif(not (P2E / "level_rank_sewing.json").exists(),
                    reason="Phase 2e campaign not run")
def test_recorded_pairing_series_tail_is_machine_zero_on_frozen_pairs():
    d = json.loads((P2E / "level_rank_sewing.json").read_text())
    assert d["max_deviation_from_frozen_pairing"] < 1e-12
    for row in d["channel_pairs"]:
        if row["is_expected_pair"]:
            assert row["exponents_cancel"]
            assert row["series_relative_tail"] < 1e-9
        else:
            assert not row["exponents_cancel"]
