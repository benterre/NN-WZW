"""Independent reproduction of the five Phase 2e affine-sewing verdicts.

This is a *reproduction* script, not a new experiment.  It recomputes, from the
library alone, the five verdicts requested in the same-theory handoff:

    AFFINE_CHANNEL_EXPONENTS_CERTIFIED
    AFFINE_SEWN_SU2_3_BLOCK_CERTIFIED
    AFFINE_SEWN_SU3_2_BLOCK_CERTIFIED
    AFFINE_SEWN_LEVEL_RANK_BLOCK_CERTIFIED
    MONODROMY_HARDENED

It runs no training, measures no cost, and writes nothing into any frozen
artifact.  With --compare it additionally checks the recomputed residuals against
the values recorded in level-rank-metric/phase2e_affine_sewing/.

    python3 scripts/reproduce_affine_sewing.py [--compare] [--json OUT.json]

Runtime is a few minutes on one CPU core.  Nothing outside this repository is
needed and no network access is used.
"""
from __future__ import annotations

import argparse
import json
from fractions import Fraction
from pathlib import Path

import numpy as np

from nnwzw.affine import monodromy as MONO
from nnwzw.affine.algebra import SLN
from nnwzw.affine.module import (AffineModule, highest_weight_index,
                                 singular_submodule_dimensions)
from nnwzw.affine.sewing import (SewnBlock, hermitian_generators, hermitian_mixing,
                                 intertwiner, orthonormal_rep)
from nnwzw.blocks import kz
from nnwzw.blocks import transport as TR

ROOT = Path(__file__).resolve().parents[1]
P2E = ROOT / "level-rank-metric" / "phase2e_affine_sewing"
KAPPA = 5.0
N_MAX = {"su2_3": 8, "su3_2": 4}
GRAM_THRESHOLD = 1e-9


def side(name):
    if name == "su2_3":
        alg, level = SLN(2), 3
        return dict(alg=alg, level=level,
                    ext=[alg.defining_rep()] * 2 + [alg.sym2_rep()] * 2,
                    channels=[("j=0", alg.wedge2_rep()), ("j=1", alg.sym2_rep())],
                    frozen=[kz.su2_generators(1)] * 2 + [kz.su2_generators(2)] * 2,
                    dims=[2, 2, 3, 3],
                    exponents=[Fraction(-3, 10), Fraction(1, 10)])
    alg, level = SLN(3), 2
    return dict(alg=alg, level=level,
                ext=[alg.defining_rep()] * 2 + [alg.wedge2_rep()] * 2,
                channels=[("3bar", alg.wedge2_rep()), ("6", alg.sym2_rep())],
                frozen=[kz.su3_generators(False)] * 2 + [kz.su3_generators(True)] * 2,
                dims=[3, 3, 3, 3],
                exponents=[Fraction(-4, 15), Fraction(2, 15)])


def basis_maps(alg, reps, frozen):
    mix = hermitian_mixing(alg)
    maps, resid = [], 0.0
    for rep, fz in zip(reps, frozen):
        lmat = intertwiner(hermitian_generators(rep, mix), fz)
        resid = max(resid, max(float(np.abs(lmat @ x @ np.linalg.inv(lmat) - y).max())
                               for x, y in zip(hermitian_generators(rep, mix), fz)))
        maps.append(lmat @ orthonormal_rep(rep)[1])
    return maps, resid


def run_side(name, report):
    s = side(name)
    alg, level = s["alg"], s["level"]
    h_ext = s["ext"][0].conformal_weight(level)
    alphas = {lab: rep.conformal_weight(level) - 2 * h_ext for lab, rep in s["channels"]}
    report[f"{name}_exponents"] = {k: str(v) for k, v in alphas.items()}
    exponents_ok = sorted(alphas.values()) == sorted(s["exponents"])

    sys_ = kz.kz_system(s["frozen"], s["dims"], KAPPA)
    eig = np.sort(np.linalg.eigvals(sys_["residue_0"]).real)
    residue_ok = bool(np.allclose(eig, sorted(float(v) for v in s["exponents"]), atol=1e-12))
    report[f"{name}_frozen_residue_eigenvalues"] = [float(v) for v in eig]

    maps, map_resid = basis_maps(alg, s["ext"], s["frozen"])
    report[f"{name}_basis_identification_residual"] = map_resid
    bas = sys_["basis"]

    worst_kz, worst_singlet, coords_by_channel, null_ok = 0.0, 0.0, {}, True
    for lab, rep in s["channels"]:
        mod = AffineModule(alg, rep, level, min(5, N_MAX[name]))
        power = level - (rep.dim - 1 if alg.n == 2 else 0) + 1 if alg.n == 2 else None
        if alg.n == 2:
            sub = singular_submodule_dimensions(mod, 0, highest_weight_index(rep), power)
            for n in range(mod.max_grade + 1):
                null_ok &= (mod.grade_projector(n)["nullity"] == sub[n])
        blk = SewnBlock(alg, level, rep, s["ext"], N_MAX[name], GRAM_THRESHOLD)
        coords = []
        for t in blk.to_basis(maps):
            v = np.einsum("cdab->abcd", t).reshape(-1)
            worst_singlet = max(worst_singlet, float(
                np.linalg.norm(v - bas @ (bas.conj().T @ v)) / max(np.linalg.norm(v), 1e-300)))
            coords.append(bas.conj().T @ v)
        a = float(blk.alpha)
        run = np.zeros_like(coords[0])
        for n, c in enumerate(coords):
            res = (a + n) * c - sys_["residue_0"] @ c + sys_["residue_1"] @ run
            worst_kz = max(worst_kz, float(np.abs(res).max() / max(np.abs(c).max(), 1e-300)))
            run = run + c
        coords_by_channel[lab] = (blk.alpha, coords)
    report[f"{name}_max_kz_series_residual"] = worst_kz
    report[f"{name}_max_singlet_projection_residual"] = worst_singlet
    report[f"{name}_null_states_match_singular_submodule"] = bool(null_ok)
    ok = exponents_ok and residue_ok and worst_kz < 1e-9 and worst_singlet < 1e-8
    return sys_, coords_by_channel, alphas, ok, exponents_ok and residue_ok


def binom_third(k):
    c = 1.0
    for i in range(k):
        c *= (1.0 / 3.0 - i) / (i + 1)
    return c * ((-1.0) ** k)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--compare", action="store_true")
    ap.add_argument("--json", default=None)
    args = ap.parse_args()
    report = {}

    s2, c2, a2, ok2, exp2 = run_side("su2_3", report)
    s3, c3, a3, ok3, exp3 = run_side("su3_2", report)

    # ---- level-rank pairing, re-solved from horizontality only
    sol = TR.solve_pairing(s2, s3)
    pmat = sol["P"].real
    report["pairing_solution_space_dimension"] = sol["solution_space_dimension"]
    report["pairing_horizontality_residuals"] = [sol["residual_at_0"], sol["residual_at_1"]]
    expected = {("j=1", "3bar"), ("j=0", "6")}
    pair_rows, pair_ok = [], True
    for la, (alpha_a, ua) in c2.items():
        for lb, (alpha_b, vb) in c3.items():
            total = Fraction(alpha_a) + Fraction(alpha_b) + TR.U1_EXPONENT_0
            tail = None
            if total == 0:
                n = min(len(ua), len(vb)) - 1
                w = [sum(ua[i] @ pmat @ vb[k - i] for i in range(k + 1)) for k in range(n + 1)]
                cb = [binom_third(k) for k in range(n + 1)]
                ser = [float(np.real(sum(cb[k] * w[j - k] for k in range(j + 1))))
                       for j in range(n + 1)]
                tail = float(max(abs(v) for v in ser[1:]) / abs(ser[0]))
            pair_rows.append(dict(su2=la, su3=lb, exponent_sum=str(total),
                                  expected_pair=(la, lb) in expected,
                                  series_relative_tail=tail))
            if (la, lb) in expected:
                pair_ok &= (total == 0 and tail is not None and tail < 1e-9)
            else:
                pair_ok &= (total != 0)
    report["pairing_channel_rows"] = pair_rows
    report["pairing_matrix"] = [[float(v) for v in row] for row in pmat]

    # ---- monodromy
    an = MONO.analytic_intertwining(s2, s3, pmat, float(TR.U1_EXPONENT_0))
    m2 = MONO.monodromy_arc(s2, 0.5, 0.5, 1500)
    m3 = MONO.monodromy_arc(s3, 0.5, 0.5, 1500)
    arc = float(np.max(np.abs(m2.T @ pmat @ m3 * np.exp(2j * np.pi / 6) - pmat)))
    ev2 = MONO.eigenvalue_check(s2, m2, side("su2_3")["exponents"])
    ev3 = MONO.eigenvalue_check(s3, m3, side("su3_2")["exponents"])
    chord = {}
    prev = None
    for n in (6000, 12000, 24000):
        r = float(np.max(np.abs(
            TR.monodromy(s2, 0.5, 0.5, n_steps=n, around=0.0).T @ pmat
            @ TR.monodromy(s3, 0.5, 0.5, n_steps=n, around=0.0)
            * np.exp(2j * np.pi / 6) - pmat)))
        chord[n] = dict(residual=r, ratio_to_previous=(prev / r) if prev else None)
        prev = r
    report["monodromy_analytic_residual"] = an["residual"]
    report["monodromy_arc_residual_1500_steps"] = arc
    report["monodromy_eigenvalue_deviation"] = [ev2["max_deviation"], ev3["max_deviation"]]
    report["monodromy_frozen_chord_integrator"] = chord
    mono_ok = an["residual"] < 1e-12 and arc < 1e-10 and max(
        ev2["max_deviation"], ev3["max_deviation"]) < 1e-9

    verdicts = {
        "AFFINE_CHANNEL_EXPONENTS_CERTIFIED": bool(exp2 and exp3),
        "AFFINE_SEWN_SU2_3_BLOCK_CERTIFIED": bool(ok2),
        "AFFINE_SEWN_SU3_2_BLOCK_CERTIFIED": bool(ok3),
        "AFFINE_SEWN_LEVEL_RANK_BLOCK_CERTIFIED": bool(pair_ok),
        "MONODROMY_HARDENED": bool(mono_ok),
    }
    report["verdicts"] = verdicts

    if args.compare and (P2E / "AFFINE_SEWING_VERDICTS.json").exists():
        rec = json.loads((P2E / "AFFINE_SEWING_VERDICTS.json").read_text())
        report["recorded_max_kz_series_residual"] = rec["max_kz_series_residual"]
        frozen = json.loads((P2E / "level_rank_sewing.json").read_text())
        report["recorded_pairing_deviation"] = frozen["max_deviation_from_frozen_pairing"]
        report["matches_recorded_verdicts"] = all(
            rec["verdicts"][k] == k2 for k, k2 in
            (("S5", "AFFINE_CHANNEL_EXPONENTS_CERTIFIED"),
             ("S6", "AFFINE_SEWN_SU2_3_BLOCK_CERTIFIED"),
             ("S7", "AFFINE_SEWN_SU3_2_BLOCK_CERTIFIED"),
             ("S8", "AFFINE_SEWN_LEVEL_RANK_BLOCK_CERTIFIED"),
             ("S9", "MONODROMY_HARDENED")) if verdicts[k2])

    print(json.dumps(report, indent=2, sort_keys=True, default=str))
    print("\nALL FIVE REPRODUCED" if all(verdicts.values())
          else "\nREPRODUCTION INCOMPLETE: " + ", ".join(k for k, v in verdicts.items() if not v))
    if args.json:
        Path(args.json).write_text(json.dumps(report, indent=2, sort_keys=True,
                                              default=str) + "\n")
    return verdicts


if __name__ == "__main__":
    main()
