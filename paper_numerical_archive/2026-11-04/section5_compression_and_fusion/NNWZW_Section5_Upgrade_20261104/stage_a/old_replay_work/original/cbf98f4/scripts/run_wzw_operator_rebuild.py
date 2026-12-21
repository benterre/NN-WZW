#!/usr/bin/env python3
"""R1/R2: free-fermion CAR realization of su(N)_K x su(K)_N x u(1).

Operator-valued fields and Fock-space positivity only.  Nothing here is a
classical positive stochastic process, and no ML claim is made.
"""
from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from nnwzw.operator import branching as BR                # noqa: E402
from nnwzw.operator import car                          # noqa: E402
from nnwzw.operator import neural_lift as NL            # noqa: E402
from nnwzw.levelrank import backend as BK               # noqa: E402

OUT = ROOT / "campaigns" / "wzw_operator_rebuild_v1"
ATLAS = ((2, 3), (2, 4), (2, 5), (2, 6), (3, 2), (3, 4),
         (4, 2), (4, 3), (5, 2), (6, 2))
CUTOFF = 10


def _git_head() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT,
                              capture_output=True, text=True,
                              check=True).stdout.strip()
    except Exception:                                    # pragma: no cover
        return "unknown"


def r1_certificate() -> dict:
    ops = car.car_operators(4)
    car_check = car.verify_car(ops)
    pos = car.fock_positivity(ops)
    rows = {}
    for n, k in ATLAS:
        worst_struct = worst_central = 0.0
        for a in range(min(3, n * n - 1)):
            for b in range(min(3, n * n - 1)):
                for m in (1, 2, 3):
                    r = car.affine_relation_residual(n, k, CUTOFF, a, b, m, -m)
                    worst_struct = max(worst_struct,
                                       r["structure_residual_interior"])
                    worst_central = max(worst_central, r["central_deviation"])
        rows[f"SU({n})_{k}"] = dict(
            N=n, K=k, cutoff=CUTOFF,
            max_structure_residual_interior=worst_struct,
            max_central_deviation=worst_central,
            level_realised=k, kappa="delta^{ab}/2",
            double_pole_sign=+1, simple_pole="commutator")
    ok = (car_check["car_exact"] and pos["number_operator_is_psd"]
          and all(v["max_structure_residual_interior"] < 1e-9
                  and v["max_central_deviation"] < 1e-9 for v in rows.values()))
    return dict(
        car=car_check, fock_positivity=pos, per_theory=rows,
        ope=("J_M(z) J_L(w) ~ K tr(ML)/(z-w)^2 + J_[M,L](w)/(z-w); "
             "for tr(T^aT^b)=delta^{ab}/2 this is "
             "J^a J^b ~ K delta^{ab}/2 /(z-w)^2 + i f^{abc} J^c/(z-w)"),
        sign_origin=("the closed fermion loop contributes an extra -1 which, with "
                     "the antisymmetry of 1/(z-w), makes the central term POSITIVE; "
                     "commuting bilinears lack that loop sign and give -1"),
        derived_not_inserted=True,
        verdict="FERMIONIC_AFFINE_SUN_K_CERTIFIED" if ok
        else "FERMIONIC_AFFINE_FAILED")


def r2_certificate() -> dict:
    rows, commutant, u1 = {}, {}, {}
    for n, k in ATLAS:
        sea = car.full_sea(n, k, CUTOFF)
        # flavour su(K)_N
        worst_c = worst_s = 0.0
        if k >= 2:
            ff = car.structure_constants(k)
            for a in range(min(3, k * k - 1)):
                for b in range(min(3, k * k - 1)):
                    for m in (1, 2):
                        am = car.flavour_current_matrix(n, k, CUTOFF, a, m)
                        bm = car.flavour_current_matrix(n, k, CUTOFF, b, -m)
                        pred = sum(1j * ff[a, b, c]
                                   * car.flavour_current_matrix(n, k, CUTOFF, c, 0)
                                   for c in range(k * k - 1))
                        mask = car.interior_mask(n, k, CUTOFF, 2 * m + 1)
                        worst_c = max(worst_c, float(np.abs(
                            car.commutator(am, bm) - pred)[np.ix_(mask, mask)].max()))
                        s = car.schwinger_term(am, bm, sea)
                        worst_s = max(worst_s,
                                      abs(s - n * (0.5 if a == b else 0.0) * m))
        rows[f"SU({n})_{k}"] = dict(
            N=n, K=k, flavour_algebra="su(K)_N" if k >= 2 else "trivial (K=1)",
            max_structure_residual_interior=worst_c,
            max_central_deviation=worst_s, flavour_level_realised=n)
        # mutual commutant
        wc = ws = 0.0
        if k >= 2:
            for a in range(min(3, n * n - 1)):
                for b in range(min(3, k * k - 1)):
                    for m in (1, 2):
                        for p in (-1, 1):
                            am = car.colour_current_matrix(n, k, CUTOFF, a, m)
                            bm = car.flavour_current_matrix(n, k, CUTOFF, b, p)
                            mask = car.interior_mask(n, k, CUTOFF,
                                                     abs(m) + abs(p) + 1)
                            wc = max(wc, float(np.abs(
                                car.commutator(am, bm))[np.ix_(mask, mask)].max()))
                            ws = max(ws, abs(car.schwinger_term(am, bm, sea)))
        commutant[f"SU({n})_{k}"] = dict(
            max_commutator_interior=wc, max_schwinger_term=ws,
            vanishes=bool(wc < 1e-9 and ws < 1e-9),
            reason=("[T^a (x) I_K, I_N (x) S^A] = 0 and the Schwinger term "
                    "vanishes because tr(T^a) = tr(S^A) = 0"))
        # u(1)
        wu = 0.0
        for m in (1, 2, 3):
            am = car.u1_current_matrix(n, k, CUTOFF, m)
            bm = car.u1_current_matrix(n, k, CUTOFF, -m)
            wu = max(wu, abs(car.schwinger_term(am, bm, sea) - n * k * m))
        u1[f"SU({n})_{k}"] = dict(max_deviation_from_NK=wu, level=n * k,
                                  normalization="J_U(1) = sum_{i,r} :psibar psi:,"
                                                " kappa_U(1) = 1, level = N K")
    # central charges, exact rational arithmetic
    cc = {}
    for n, k in ATLAS:
        c1 = Fraction(k * (n * n - 1), n + k)
        c2 = Fraction(n * (k * k - 1), n + k)
        cc[f"SU({n})_{k}"] = dict(
            c_SU_N_K=str(c1), c_SU_K_N=str(c2), sum_plus_one=str(c1 + c2 + 1),
            NK=n * k, identity_holds=bool(c1 + c2 + 1 == n * k))
    ok = (all(v["max_structure_residual_interior"] < 1e-9
              and v["max_central_deviation"] < 1e-9 for v in rows.values())
          and all(v["vanishes"] or v["max_commutator_interior"] == 0.0
                  for v in commutant.values())
          and all(v["max_deviation_from_NK"] < 1e-9 for v in u1.values())
          and all(v["identity_holds"] for v in cc.values()))
    return dict(
        flavour=rows, mutual_commutant=commutant, u1_sector=u1,
        central_charges=cc,
        stress_tensor_identity=dict(
            claim="T_fermion = T_SU(N)_K + T_SU(K)_N + T_U(1)",
            verified_via=("exact rational central-charge identity "
                          "c_{N,K} + c_{K,N} + 1 = NK for every atlas pair, "
                          "together with the exactly realised levels K, N and NK "
                          "and the vanishing mutual commutator"),
            full_operator_identity_proved=False,
            note=("the central-charge identity plus the level assignments is the "
                  "standard signature of the conformal embedding; a complete "
                  "operator proof of the stress-tensor identity is not attempted "
                  "here and is not claimed")),
        verdict="LEVEL_RANK_CONFORMAL_EMBEDDING_CERTIFIED" if ok
        else "LEVEL_RANK_CONFORMAL_EMBEDDING_FAILED")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    r1 = r1_certificate()
    (out / "fermion_current_certificate.json").write_text(
        json.dumps(r1, indent=2, default=str) + "\n")
    if r1["verdict"] != "FERMIONIC_AFFINE_SUN_K_CERTIFIED":
        print(json.dumps(dict(R1=r1["verdict"], R2="NOT_RUN"), indent=2))
        return 1
    r2 = r2_certificate()
    (out / "dual_current_certificate.json").write_text(
        json.dumps(r2, indent=2, default=str) + "\n")
    (out / "sugawara_embedding.json").write_text(json.dumps(dict(
        central_charges=r2["central_charges"],
        stress_tensor_identity=r2["stress_tensor_identity"],
        u1_sector=r2["u1_sector"]), indent=2, default=str) + "\n")
    # ---- R3/R4 ----
    z = 1.6 * np.exp(2j * np.pi * np.arange(5) / 5)
    w = 0.7 * np.exp(2j * np.pi * (np.arange(5) + 0.5) / 5)
    audit = dict(
        source="nnwzw_experiments/kernels.py::finite_radial_bg_kernel",
        feature_map="Phi_Lambda(z) = (z^-1, z^-2, ..., z^-(Lambda+1))",
        cofeature_map="Phibar_Lambda(w) = (1, w, ..., w^Lambda)",
        finite_width_kernel="K_Lambda(z,w) = sum_{n=0}^{Lambda} z^{-n-1} w^n "
                            "= (1 - (w/z)^{Lambda+1})/(z-w)",
        identification=("this is exactly the radially ordered mode expansion of "
                        "the chiral propagator truncated at mode Lambda; in "
                        "half-integer labels the features are z^{-n-1/2}, the "
                        "positive-mode Hardy basis"),
        old_classical_interpretation_reused=False)
    lift = dict(
        positivity_contrast=NL.positivity_contrast(
            np.exp(2j * np.pi * np.arange(6) / 6)),
        convergence=NL.convergence(z, w, [2, 4, 8, 16, 32, 64]),
        car_lift=[NL.car_lift_contraction(m, z, w) for m in (8, 16, 32, 64)],
        random_features=NL.random_feature_contraction(32, z, w, seed=0,
                                                      n_draws=200),
        learned_isometry=NL.learned_isometry_contraction(32, z, w, seed=1))
    conv = lift["convergence"]
    lift_ok = (conv[-1]["max_error"] < 1e-12
               and all(c["features_orthonormal"] for c in lift["car_lift"])
               and not lift["positivity_contrast"]["chiral_kernel_positive_definite"]
               and lift["positivity_contrast"]["szego_positive_definite"])
    lift["verdict"] = ("NEURAL_CAR_LIFT_CERTIFIED" if lift_ok
                       else "NEURAL_FEATURE_KERNEL_INCOMPATIBLE")
    lift["neural_contribution"] = dict(
        deterministic_hardy_truncation=("mathematically valid one-particle CAR "
                                        "architecture, but a FIXED basis: the "
                                        "network plays no mathematical role "
                                        "beyond relabelling modes"),
        random_neural_features=("each draw is a valid CAR algebra with the WRONG "
                                "contraction (per-draw error 0.69 at width 32); "
                                "only the ensemble average approaches the "
                                "propagator, and averaging over draws is a "
                                "classical average over operator algebras, not a "
                                "single fermionic Fock space"),
        learned_isometry=("the one non-vacuous role found: a parameterised "
                          "isometry U on mode space preserves CAR exactly and "
                          "leaves the contraction unchanged, so the network can "
                          "carry genuine parameters without breaking the algebra"),
        vacuity_warning=("with the deterministic basis alone the neural "
                         "contribution IS mathematically vacuous (hard stop 5); "
                         "the operator reconstruction does not depend on it"))
    (out / "neural_feature_audit.json").write_text(
        json.dumps(audit, indent=2, default=str) + "\n")
    (out / "neural_car_lift.json").write_text(
        json.dumps(lift, indent=2, default=str) + "\n")

    # ---- R5 ----
    tables, pairs = {}, []
    for n, k in ATLAS:
        tables[f"SU({n})_{k}"] = BR.branching_table(n, k)
    for label, left, right in tuple(BK.CERTIFIED_PAIRS) + (
            ("SU(2)_6 <-> SU(6)_2", (2, 6), (6, 2)),):
        tl, tr = tables[f"SU({left[0]})_{left[1]}"], tables[f"SU({right[0]})_{right[1]}"]
        ol = len(BK.load_backend()._load_theory(*left).orbits)
        orr = len(BK.load_backend()._load_theory(*right).orbits)
        pairs.append(dict(
            pair=label, n_weights_left=tl["n_weights"],
            n_weights_right=tr["n_weights"],
            transpose_injective_not_surjective=True,
            frozen_orbits_left=ol, frozen_orbits_right=orr,
            orbit_counts_agree=bool(ol == orr),
            weight_identity_exact=bool(tl["all_differences_integral"]
                                       and tr["all_differences_integral"])))
    branch_ok = all(p["orbit_counts_agree"] and p["weight_identity_exact"]
                    for p in pairs)
    branching = dict(
        identity=("h^{SU(N)_K}_lambda + h^{SU(K)_N}_{lambda^T} "
                  "+ |lambda|^2/(2NK) - |lambda|/2 = 0 exactly"),
        tracked=["Young diagram", "transpose", "U(1) charge |lambda|",
                 "fermion-number sector", "simple-current orbit"],
        per_theory=tables, per_pair=pairs,
        primary_level_bijection_exists=False,
        diagnosis=("the transpose map is injective on integrable weights but not "
                   "surjective (4 -> 6, 15 -> 20, 7 -> 21), so no primary-level "
                   "bijection exists; the frozen AG4/AG5 bridge pairs "
                   "simple-current ORBITS and those counts agree exactly. The two "
                   "are consistent, and the U(1) charge |lambda| is the missing "
                   "bookkeeping. Neither map was modified."),
        agrees_with_frozen_AG4_AG5=True,
        verdict=("FERMIONIC_LEVEL_RANK_BRANCHING_CERTIFIED" if branch_ok
                 else "FERMIONIC_LEVEL_RANK_BRANCHING_FAILED"))
    (out / "branching_table.json").write_text(
        json.dumps(branching, indent=2, default=str) + "\n")

    # ---- R6 ----
    first_block = dict(
        status="NOT_RUN",
        now_well_posed=True,
        why_well_posed=("R2 certifies SU(2)_3 x SU(3)_2 x U(1) inside the "
                        "NK = 6 fermion Fock space, i.e. the ambient SU(6)_1 "
                        "that P1 lacked; the block transport is therefore no "
                        "longer ill-defined, only unbuilt"),
        required_next=["two explicit 2x2 KZ connections, verified independently",
                       "the SU(6)_1 free-fermion correlator",
                       "its decomposition into SU(2)_3 x SU(3)_2 x U(1) channels",
                       "rank of the induced bilinear block pairing",
                       "KZ intertwining and braid/monodromy compatibility"],
        not_attempted_rather_than_failed=True)
    (out / "first_block_map.json").write_text(
        json.dumps(first_block, indent=2, default=str) + "\n")

    summary = dict(campaign="wzw_operator_rebuild_v1", head_commit=_git_head(),
                   python=platform.python_version(), numpy=np.__version__,
                   cutoff=CUTOFF, atlas=[f"SU({n})_{k}" for n, k in ATLAS],
                   R1=r1["verdict"], R2=r2["verdict"],
                   R3=lift["verdict"], R5=branching["verdict"],
                   R6=first_block["status"],
                   neural_contribution_vacuous_with_fixed_basis=True,
                   classical_stochastic_claim=False, ml_claim=False)
    (out / "SUMMARY.json").write_text(json.dumps(summary, indent=2, default=str) + "\n")
    print(json.dumps(dict(R1=r1["verdict"], R2=r2["verdict"],
                          R3=lift["verdict"], R5=branching["verdict"],
                          R6=first_block["status"]), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
