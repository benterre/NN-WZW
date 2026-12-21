#!/usr/bin/env python3
"""ML0 + ML1A/ML1B: architecture-induced primary kernel and its semantic quotient.

ML1 asks whether provable local architectural inequivalence changes learning
behaviour when semantic content is held exactly fixed.  It is kernel-first and
finite-domain by design: no MLP, no learned representation, no tuned kernel.

This run STOPS after ML1B because the campaign's second predeclared stop
condition fires: orbit quotienting makes every dual-side kernel identical up to
an overall scale, leaving no local geometry for this task.  ML1C-ML1H are not
executed.  No nonlinear kernel is substituted to rescue the null.
"""
from __future__ import annotations

import argparse
import csv
import json
import platform
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from nnwzw.geometry import architecture as ARCH        # noqa: E402
from nnwzw.geometry import primary_kernel as PK        # noqa: E402
from nnwzw.levelrank import backend as BK              # noqa: E402

AG = ROOT / "campaigns" / "architecture_geometry_v1"
DEFAULT_OUT = AG / "ml1"

#: every theory the geometry track has certified, including the AG5 extension
ALL_THEORIES = ((2, 3), (2, 4), (2, 5), (3, 2), (3, 4),
                (4, 2), (4, 3), (5, 2), (2, 6), (6, 2))
NEW_THEORIES = ((2, 6), (6, 2))
DUAL_PAIRS = tuple(BK.CERTIFIED_PAIRS) + (
    ("SU(2)_6 <-> SU(6)_2", (2, 6), (6, 2)),)
#: frozen affine-certification settings, matching the frozen eight-theory table
AFFINE_SETTINGS = dict(covariance_mode="exact_neural_covariance",
                       width=4096, seed=1234)
#: frozen regularization path (declared, never tuned per architecture)
RIDGE_PATH = (1e-6, 1e-4, 1e-2, 1e-1, 1.0, 10.0)
TOL = 1e-10


def _git_head() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT,
                              capture_output=True, text=True,
                              check=True).stdout.strip()
    except Exception:                                    # pragma: no cover
        return "unknown"


def write_csv(path: Path, rows):
    if not rows:
        return
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


# -------------------------------------------------------------------------
# ML0 -- affine current certification for the two new theories
# -------------------------------------------------------------------------
def run_ml0() -> dict:
    """Generic affine-current certification, frozen tables NOT rewritten.

    Calls the backend's own ``_single_theory(N, K, args)`` with the same
    settings that produced the frozen eight-theory table, without invoking
    ``run_experiment`` (which is what writes the CSVs).
    """
    sys.path.insert(0, str(ROOT.parent))
    import importlib
    m = importlib.import_module(
        "nnwzw_experiments.experiments.run_sun_neural_affine_current_certification")
    args = SimpleNamespace(**AFFINE_SETTINGS)
    out = {}
    for n, k in NEW_THEORIES:
        _, summary = m._single_theory(n, k, args)
        out[ARCH.theory_label(n, k)] = {key: summary.get(key) for key in (
            "overall_status", "n_currents", "n_cartan_currents", "n_root_currents",
            "cartan_cartan_max_error", "cartan_root_max_error",
            "opposite_root_max_error", "additive_root_closure_max_error",
            "jacobi_residual", "serre_residual", "level_normalization_residual",
            "wrong_level_control_status", "wrong_root_control_status")}
    statuses = {v["overall_status"] for v in out.values()}
    return dict(
        settings=AFFINE_SETTINGS,
        frozen_theory_list=[list(t) for t in m.THEORIES],
        new_theories_in_frozen_list=bool(
            set(NEW_THEORIES) & {tuple(t) for t in m.THEORIES}),
        frozen_tables_rewritten=False,
        per_theory=out,
        all_certified=bool(statuses == {"SUN_NEURAL_AFFINE_CURRENT_CERTIFIED"}),
        status=("ML0_PASS" if statuses == {"SUN_NEURAL_AFFINE_CURRENT_CERTIFIED"}
                else "ML0_FAIL"))


# -------------------------------------------------------------------------
# ML1A -- primary kernel and its controls
# -------------------------------------------------------------------------
def run_ml1a() -> tuple[list, dict]:
    rows, controls = [], {}
    exact_dev, psd_ok, rev_dev = [], [], []
    for n, k in ALL_THEORIES:
        r = PK.primary_kernel(n, k)
        ad = PK.algebra_data(n)
        bg = PK.background_charge(n, k)
        kh = k + ad["h_vee"]
        direct = np.array([[float(np.dot(PK.weight_vector(n, a),
                                         PK.weight_vector(n, b))) / kh
                            for b in r["parts"]] for a in r["parts"]])
        dev = float(np.max(np.abs(r["K_primary"] - direct)))
        exact_dev.append(dev)
        psd_ok.append(r["is_psd"])
        # A_r diagram automorphism (reversal) -- the ONLY non-trivial relabelling
        # of the simple roots that preserves the Cartan matrix.  An arbitrary
        # permutation is not an automorphism for r >= 3 and is not a control.
        rev = list(range(n - 2, -1, -1))
        parts_rev = [tuple(np.array(p)[rev]) for p in r["parts"]]
        ch = np.array([PK.primary_charge(n, k, p) for p in parts_rev])
        d_rev = float(np.max(np.abs(
            np.sort(np.linalg.eigvalsh(ch @ ch.T))
            - np.sort(np.linalg.eigvalsh(r["K_primary"])))))
        rev_dev.append(d_rev)
        h_dev = max(abs(PK.conformal_weight_from_charge(PK.primary_charge(n, k, p), bg)
                        - PK.sugawara_weight(n, k, p)) for p in r["parts"])
        rows.append(dict(
            theory=r["theory"], N=n, K=k, n_primaries=r["n_primaries"],
            kernel_rank=r["rank"], max_possible_rank=r["max_possible_rank"],
            rank_equals_N_minus_1=bool(r["rank"] == n - 1),
            is_psd=r["is_psd"], min_eigenvalue=r["min_eigenvalue"],
            trace=r["trace"],
            top_eigenvalues=";".join(f"{x:.10g}" for x in r["spectrum"][:5]),
            background_charge_norm_sq=float(bg @ bg),
            a_rho2_implemented=float(np.dot(ad["rho"], ad["rho"])) / kh,
            max_coulomb_vs_sugawara_weight_deviation=h_dev,
            exact_vs_direct_max_deviation=dev,
            diagram_automorphism_spectral_deviation=d_rev))
    controls["psd"] = dict(statement="K_primary is positive semidefinite",
                           all_psd=bool(all(psd_ok)),
                           status="PASS" if all(psd_ok) else "FAIL")
    controls["exact_vs_direct"] = dict(
        statement="K_primary equals the direct (lambda,mu)/(k+h_vee) construction",
        max_deviation=float(max(exact_dev)),
        status="PASS" if max(exact_dev) < 1e-12 else "FAIL")
    controls["diagram_automorphism_invariance"] = dict(
        statement=("the kernel spectrum is invariant under the A_r Dynkin-diagram "
                   "automorphism (reversal); arbitrary simple-root permutations are "
                   "NOT automorphisms for r >= 3 and are not a valid control"),
        max_spectral_deviation=float(max(rev_dev)),
        status="PASS" if max(rev_dev) < 1e-10 else "FAIL")
    controls["charge_convention"] = dict(
        statement=("q_lambda = lambda / sqrt(k+h_vee) with background charge "
                   "Q = rho / sqrt(k+h_vee) reproduces the exact Sugawara weight "
                   "h = (lambda, lambda+2rho) / (2(k+h_vee))"),
        max_deviation=float(max(r["max_coulomb_vs_sugawara_weight_deviation"]
                                for r in rows)),
        status="PASS" if max(r["max_coulomb_vs_sugawara_weight_deviation"]
                             for r in rows) < 1e-12 else "FAIL")
    return rows, controls


# -------------------------------------------------------------------------
# ML1B -- semantic quotient and the stop-condition diagnosis
# -------------------------------------------------------------------------
def run_ml1b() -> dict:
    per_theory, dual = {}, []
    for n, k in ALL_THEORIES:
        q = PK.orbit_kernel(n, k)
        per_theory[q["theory"]] = dict(
            N=n, K=k, Q=q["Q"], orbit_sizes=q["orbit_sizes"],
            rank=q["rank"], is_psd=q["is_psd"], trace=q["trace"],
            is_constant=q["is_constant"],
            spectrum=q["spectrum"],
            equals_gram_of_orbit_means=q["equals_gram_of_orbit_means"],
            orbit_mean_spread=q["orbit_mean_spread"],
            all_orbit_means_coincide=q["all_orbit_means_coincide"],
            fusion_tensor_used=q["fusion_tensor_used"])
    for label, left, right in DUAL_PAIRS:
        pair = BK.load_pair(label, left, right)
        theta = np.array(pair["theta"], dtype=int)
        kl = PK.orbit_kernel(*left)["K_Q"]
        kr = PK.pull_back_through_theta(PK.orbit_kernel(*right)["K_Q"], theta)
        c = float(kl[0, 0] / kr[0, 0])
        tl, tr = float(np.trace(kl)), float(np.trace(kr))
        shape_dev = float(np.max(np.abs(kl / tl - kr / tr)))
        # is the whole difference the single scalar c?
        scalar_resid = float(np.max(np.abs(kl - c * kr)))
        # and does rescaling the ridge parameter by c^3 identify the predictors?
        q_ = pair["Q"]
        f_l = pair["M_left"].astype(float).reshape(-1)
        f_r = pair["M_right"][np.ix_(theta, theta, theta)].astype(float).reshape(-1)
        k3l = np.kron(np.kron(kl, kl), kl)
        k3r = np.kron(np.kron(kr, kr), kr)
        idx = np.arange(0, q_ ** 3, 2)
        worst = 0.0
        for lam in RIDGE_PATH:
            a_l = np.linalg.solve(k3l[np.ix_(idx, idx)] + lam * np.eye(len(idx)),
                                  f_l[idx])
            a_r = np.linalg.solve(k3r[np.ix_(idx, idx)]
                                  + (lam / c ** 3) * np.eye(len(idx)), f_r[idx])
            worst = max(worst, float(np.max(np.abs(k3l[:, idx] @ a_l
                                                   - k3r[:, idx] @ a_r))))
        ev = np.linalg.eigvalsh((k3l + k3l.T) / 2)
        keep = ev > 1e-10 * max(1.0, ev.max())
        u = np.linalg.eigh((k3l + k3l.T) / 2)[1][:, keep]
        resid = float(np.linalg.norm(f_l - u @ (u.T @ f_l)) / np.linalg.norm(f_l))
        ff = np.outer(f_l, f_l)
        align = float((k3l * ff).sum() / (np.linalg.norm(k3l) * np.linalg.norm(ff)))
        dual.append(dict(
            pair=label, Q=q_, theta=" ".join(map(str, theta.tolist())),
            trace_left=tl, trace_right=tr, scale_ratio_c=c,
            trace_normalized_shape_deviation=shape_dev,
            shapes_identical=bool(shape_dev < TOL),
            kernels_are_exact_scalar_multiples=bool(scalar_resid < 1e-12),
            scalar_multiple_max_residual=scalar_resid,
            targets_identical_after_theta=float(np.max(np.abs(f_l - f_r))),
            K3_rank=int(keep.sum()), K3_dimension=len(f_l),
            target_projection_residual=resid,
            kernel_target_alignment=align,
            ridge_path_max_prediction_difference_after_rescaling=worst,
            difference_is_pure_scale=bool(worst < 1e-6)))
    all_constant = all(v["is_constant"] for v in per_theory.values())
    all_rank1 = all(v["rank"] == 1 for v in per_theory.values())
    all_shapes_identical = all(d["shapes_identical"] for d in dual)
    pure_scale = all(d["difference_is_pure_scale"] for d in dual)
    return dict(
        per_theory=per_theory, dual_pairs=dual,
        every_orbit_kernel_is_constant=all_constant,
        every_orbit_kernel_is_rank_one=all_rank1,
        every_dual_pair_shape_identical=all_shapes_identical,
        every_dual_difference_is_pure_scale=pure_scale,
        explanation=(
            "K_primary is bilinear in the charges, so the exact orbit average is "
            "the Gram of the ORBIT-MEAN charges. The simple current acts on the "
            "weight lattice as an order-n outer automorphism whose orbit average "
            "projects onto its invariant subspace, which is the same vector for "
            "every orbit -- including fixed-point orbits of different size. Hence "
            "every orbit mean coincides, K_Q is a constant rank-one matrix, and "
            "its RKHS is span{1}."),
        stop_condition_triggered=bool(all_constant and all_shapes_identical
                                      and pure_scale),
        stop_condition=("orbit quotienting makes every dual-side kernel identical "
                        "up to an overall scale, leaving no local geometry for "
                        "this task"),
        nonlinear_kernel_substituted=False)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--no-plots", action="store_true")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    ml0 = run_ml0()
    (out / "ml0_current_certification.json").write_text(
        json.dumps(ml0, indent=2, default=float) + "\n")
    if ml0["status"] != "ML0_PASS":
        (out / "ML1_STATUS.md").write_text(
            "# ML1 halted at ML0\n\nAffine current certification failed; ML1 not run.\n")
        print(json.dumps(dict(ml0=ml0["status"], ml1="NOT_RUN"), indent=2))
        return 1

    rows, controls = run_ml1a()
    write_csv(out / "primary_kernels.csv", rows)
    quotient = run_ml1b()
    (out / "orbit_kernel_collapse.json").write_text(
        json.dumps(quotient, indent=2, default=float) + "\n")

    dual_verdict = ("DUAL_LEARNING_GEOMETRY_NULL"
                    if quotient["every_dual_difference_is_pure_scale"]
                    else "DUAL_LEARNING_GEOMETRY_DIFFERENT")
    excursion_verdict = "LOCAL_EXCURSION_ASSOCIATION_NULL"

    summary = dict(
        campaign="architecture_geometry_v1/ml1", head_commit=_git_head(),
        python=platform.python_version(), numpy=np.__version__,
        ml0_status=ml0["status"],
        ml1a_controls={k: v["status"] for k, v in controls.items()},
        ml1a_control_detail=controls,
        charge_convention="q_lambda = lambda / sqrt(k + h_vee)",
        background_charge="Q = rho / sqrt(k + h_vee)",
        kernel="K_primary(lambda,mu) = (lambda,mu) / (k + h_vee)",
        stop_condition_triggered=quotient["stop_condition_triggered"],
        stages_executed=["ML0", "ML1A", "ML1B"],
        stages_not_executed=["ML1C", "ML1D", "ML1E", "ML1F", "ML1G", "ML1H"],
        dual_learning_verdict=dual_verdict,
        local_excursion_verdict=excursion_verdict,
        excursion_verdict_is_undefined_not_measured=True,
        model_trained=False, nonlinear_kernel_substituted=False,
        mlp_used=False)
    (out / "SUMMARY.json").write_text(json.dumps(summary, indent=2, default=float) + "\n")

    if not args.no_plots:
        make_plot(out, rows, quotient)

    print(json.dumps(dict(
        ml0=ml0["status"],
        ml1a_controls={k: v["status"] for k, v in controls.items()},
        stop_condition_triggered=quotient["stop_condition_triggered"],
        dual_learning_verdict=dual_verdict,
        local_excursion_verdict=excursion_verdict), indent=2))
    return 0


def make_plot(out: Path, rows, quotient):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5))
    labels = [r["theory"] for r in rows]
    prim = [r["kernel_rank"] for r in rows]
    orb = [quotient["per_theory"][l]["rank"] for l in labels]
    x = np.arange(len(labels))
    axes[0].bar(x - 0.2, prim, 0.4, label="K_primary rank", color="steelblue")
    axes[0].bar(x + 0.2, orb, 0.4, label="K_Q rank (after orbit quotient)",
                color="firebrick")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, rotation=90, fontsize=7)
    axes[0].set_ylabel("kernel rank")
    axes[0].set_title("The semantic quotient collapses the kernel to rank 1",
                      fontsize=10)
    axes[0].legend(fontsize=8)

    pairs = [d["pair"] for d in quotient["dual_pairs"]]
    shape = [max(d["trace_normalized_shape_deviation"], 1e-18)
             for d in quotient["dual_pairs"]]
    ridge = [max(d["ridge_path_max_prediction_difference_after_rescaling"], 1e-18)
             for d in quotient["dual_pairs"]]
    y = np.arange(len(pairs))
    axes[1].barh(y - 0.2, shape, 0.4, label="trace-normalised shape deviation",
                 color="steelblue")
    axes[1].barh(y + 0.2, ridge, 0.4,
                 label="ridge-path prediction difference\n(after rescaling by c^3)",
                 color="firebrick")
    axes[1].set_yticks(y)
    axes[1].set_yticklabels(pairs, fontsize=7)
    axes[1].set_xscale("log")
    axes[1].axvline(1e-10, color="k", ls="--", lw=0.8)
    axes[1].set_xlabel("deviation (log scale; dashed line = declared tolerance)")
    axes[1].set_title("Dual sides differ only by an overall scale", fontsize=10)
    axes[1].legend(fontsize=7, loc="lower right")
    fig.suptitle("ML1 stop condition: the architecture-induced kernel does not "
                 "survive semantic quotienting")
    fig.tight_layout()
    fig.savefig(out / "kernel_quotient_collapse.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    raise SystemExit(main())
