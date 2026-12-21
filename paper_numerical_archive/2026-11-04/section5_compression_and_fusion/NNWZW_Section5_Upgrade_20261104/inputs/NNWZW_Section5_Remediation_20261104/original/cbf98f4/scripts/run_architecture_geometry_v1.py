#!/usr/bin/env python3
"""Architecture-geometry v1 (AG0-AG3): observable-space metrics for WZW architectures.

Computes, for the frozen eight-theory atlas, the current-prior geometry (AG1),
the convention-explicit bosonic screening geometry (AG2), and the prior tangent
kernel feasibility prototype (AG3), together with **all 28** pairwise theory
comparisons -- certified level-rank edges and non-dual controls alike.

No model is trained here and no semantic-contraction claim is made.
"""
from __future__ import annotations

import argparse
import csv
import itertools
import json
import platform
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from nnwzw.geometry import architecture as ARCH   # noqa: E402
from nnwzw.geometry import current as CUR         # noqa: E402
from nnwzw.geometry import distances as DIST      # noqa: E402
from nnwzw.geometry import screening as SCR       # noqa: E402
from nnwzw.geometry import tangent as TAN         # noqa: E402

DEFAULT_OUT = ROOT / "campaigns" / "architecture_geometry_v1"
#: AG3 is a feasibility prototype: two certified duals plus one non-dual control.
PTK_THEORIES = ((2, 3), (3, 2), (2, 5))
PTK_CONTROL = (2, 5)


def _git_head() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT,
                              capture_output=True, text=True,
                              check=True).stdout.strip()
    except Exception:                                    # pragma: no cover
        return "unknown"


def is_dual_edge(a, b) -> bool:
    return ((a, b) in ARCH.DUAL_EDGES) or ((b, a) in ARCH.DUAL_EDGES)


# --------------------------------------------------------------------------
# AG0 / AG1 / AG2 / AG3 assembly
# --------------------------------------------------------------------------
def build_fingerprints() -> dict:
    points = ARCH.probe_grid()
    out = {}
    for n, k in ARCH.ATLAS:
        rec = ARCH.architecture_record(n, k)
        rec["simple_current_orbits"] = ARCH.simple_current_orbits(n, k)
        out[ARCH.theory_label(n, k)] = rec
    return out


def build_current(points, lambdas):
    reports, mats = {}, {}
    for n, k in ARCH.ATLAS:
        rep = CUR.kernel_report(n, k, points, ARCH.EPSILON, lambdas)
        c_raw, c_norm, _ = CUR.analytic_kernels(n, k, points, ARCH.EPSILON)
        reports[(n, k)] = rep
        mats[(n, k)] = {"raw": c_raw, "norm": c_norm}
    return reports, mats


def build_screening():
    return {(n, k): SCR.screening_report(n, k) for n, k in ARCH.ATLAS}


def build_tangent() -> dict:
    per = {}
    for n, k in PTK_THEORIES:
        rep = TAN.ptk_report(n, k)
        rep["role"] = ("non_dual_control" if (n, k) == PTK_CONTROL
                       else "certified_level_rank_partner")
        per[ARCH.theory_label(n, k)] = rep
    outcomes = {r["outcome"] for r in per.values()}
    return dict(
        xi_interpretation=TAN.XI_KIND,
        object_name="PRIOR TANGENT KERNEL (Jacobian Gram)",
        is_ntk=False,
        why_not_ntk=("the current sector contains no trainable parameters; xi is the "
                     "primitive Gaussian free-field coordinate, so the Jacobian Gram "
                     "is a prior object, not a training-dynamics object"),
        neural_tangent_hierarchy_used=False,
        analytic_relation="Theta = 2 * C_raw exactly (holomorphic + antiholomorphic halves)",
        theories=per,
        outcome=(outcomes.pop() if len(outcomes) == 1 else "MIXED"),
        stop_reason=("PTK is a scalar multiple of the prior covariance in this sector; "
                     "per the gate instruction this is reported as a structural result "
                     "and no higher-order diagnostics were added"))


# --------------------------------------------------------------------------
# Controls
# --------------------------------------------------------------------------
def run_controls(fps, cur_reports, cur_mats, scr_reports, pairs) -> dict:
    ctrl = {}

    # (1) primitive-budget: every certified level-rank pair has identical 2NK
    budget = []
    for a, b in ARCH.DUAL_EDGES:
        pa = fps[ARCH.theory_label(*a)]["primitive_channels"]
        pb = fps[ARCH.theory_label(*b)]["primitive_channels"]
        budget.append(dict(pair=f"{ARCH.theory_label(*a)}|{ARCH.theory_label(*b)}",
                           budget_a=pa, budget_b=pb, equal=bool(pa == pb)))
    ctrl["primitive_budget"] = dict(
        statement="every certified level-rank pair has identical 2NK",
        per_edge=budget,
        status="PASS" if all(e["equal"] for e in budget) else "FAIL")

    # (2) current-normalization: the intensive spectral shape collapses for EVERY
    # pair, not merely for pairs sharing N.  C_norm = (1/2) I_(N^2-1) (x) H_eps has
    # the eigenvalues of H_eps/2 with uniform multiplicity N^2-1, so the mean-one
    # normalised spectral measure is the measure of H_eps/2 for every theory in the
    # atlas: independent of K (removed by J/sqrt(K)) and of N (a pure multiplicity).
    intens = [p["current_intensive_distance"] for p in pairs]
    same_n = [p["current_intensive_distance"] for p in pairs if p["N_a"] == p["N_b"]]
    diff_n = [p["current_intensive_distance"] for p in pairs if p["N_a"] != p["N_b"]]
    ctrl["current_normalization"] = dict(
        statement=("after J/sqrt(K) the intensive (mean-one normalised) current "
                   "spectral shape is identical for EVERY pair in the atlas, for both "
                   "equal and differing N; multiplicity is extensive, not intensive"),
        max_intensive_distance_all_pairs=float(max(intens)),
        max_intensive_distance_equal_N=float(max(same_n)) if same_n else None,
        max_intensive_distance_differing_N=float(max(diff_n)) if diff_n else None,
        n_pairs_equal_N=len(same_n), n_pairs_differing_N=len(diff_n),
        estimator=("exact step-CDF W1; quantile matching between order statistics of "
                   "differing sample sizes produces a spurious ~1e-2 residual here"),
        status="PASS" if max(intens) < 1e-10 else "FAIL")

    # (3) extensive-current: level-rank pairs with N != K keep rank/multiplicity separation
    ext = []
    for a, b in ARCH.DUAL_EDGES:
        p = next(x for x in pairs
                 if {x["theory_a"], x["theory_b"]}
                 == {ARCH.theory_label(*a), ARCH.theory_label(*b)})
        ext.append(dict(pair=f"{p['theory_a']}|{p['theory_b']}",
                        n_equals_k=bool(a[0] == a[1]),
                        current_dimension_difference=p["current_dimension_difference"],
                        rank_separated=bool(p["current_dimension_difference"] != 0),
                        extensive_distance=p["current_extensive_distance"]))
    consistent = all((p["current_extensive_distance"] > 1e-8)
                     == (p["current_dimension_difference"] != 0) for p in pairs)
    ctrl["extensive_current"] = dict(
        statement=("certified level-rank pairs with N != K retain current "
                   "multiplicity/rank separation in the extensive sector, and across "
                   "all 28 pairs the extensive distance is non-zero exactly when the "
                   "current dimensions differ"),
        per_edge=ext,
        extensive_nonzero_iff_dimension_differs=bool(consistent),
        status="PASS" if (consistent
                          and all(e["rank_separated"] and e["extensive_distance"] > 0
                                  for e in ext if not e["n_equals_k"])) else "FAIL")

    # (4) screening: SU(N)_K vs SU(K)_N generally differ in screening rank/spectrum
    scr = []
    for a, b in ARCH.DUAL_EDGES:
        ra, rb = scr_reports[a], scr_reports[b]
        scr.append(dict(pair=f"{ra['theory']}|{rb['theory']}",
                        rank_a=ra["screening_rank"], rank_b=rb["screening_rank"],
                        denominator_a=ra["denominator"], denominator_b=rb["denominator"],
                        # h_vee is derived numerically from the root-sum identity,
                        # so N+K is only float-exact to ~1e-15
                        same_denominator=bool(np.isclose(ra["denominator"],
                                                         rb["denominator"], atol=1e-9)),
                        ranks_differ=bool(ra["screening_rank"] != rb["screening_rank"])))
    ctrl["screening"] = dict(
        statement=("for N != K the dual partners share the denominator N+K but differ "
                   "in screening rank and spectrum"),
        per_edge=scr,
        status="PASS" if all(e["same_denominator"] and e["ranks_differ"]
                             for e in scr) else "FAIL")

    # (5) basis invariance
    inv = []
    for n, k in ARCH.ATLAS:
        lab = ARCH.theory_label(n, k)
        c = cur_mats[(n, k)]["raw"]
        dim, m = n * n - 1, ARCH.PROBE_POINTS
        base = DIST.spectrum(c)
        for name, mat in (
                ("perm_primitive_channels",
                 ARCH.perm_primitive_channels(c, dim, m)),
                ("perm_current_generators",
                 ARCH.perm_current_generators(c, dim, m)),
                ("unitary_generator_basis",
                 ARCH.unitary_generator_basis(c, dim, m))):
            ev = DIST.spectrum(mat)
            inv.append(dict(theory=lab, transform=name,
                            max_spectral_deviation=float(np.max(np.abs(ev - base))),
                            invariant=bool(np.allclose(ev, base, atol=1e-8))))
        scaled = DIST.spectrum(ARCH.global_normalization(c))
        inv.append(dict(theory=lab, transform="global_normalization_then_renormalize",
                        max_spectral_deviation=float(np.max(np.abs(
                            scaled / scaled.sum() - base / base.sum()))),
                        invariant=bool(np.allclose(scaled / scaled.sum(),
                                                   base / base.sum(), atol=1e-12))))
        g = np.array(scr_reports[(n, k)]["gram"])
        gp = ARCH.perm_simple_roots(g)
        inv.append(dict(theory=lab, transform="perm_simple_roots",
                        max_spectral_deviation=float(np.max(np.abs(
                            DIST.spectrum(gp) - DIST.spectrum(g)))),
                        invariant=bool(np.allclose(DIST.spectrum(gp),
                                                   DIST.spectrum(g), atol=1e-10))))
    ctrl["basis_invariance"] = dict(
        statement=("declared invariants are unchanged by channel permutation, current "
                   "generator permutation, unitary generator basis change, simple-root "
                   "permutation, and global current rescaling followed by renormalization"),
        checks=inv,
        n_checks=len(inv),
        status="PASS" if all(c["invariant"] for c in inv) else "FAIL")

    # (6) exact vs numerical
    exact = []
    for n, k in ARCH.ATLAS:
        rep = cur_reports[(n, k)]
        s = scr_reports[(n, k)]
        exact.append(dict(
            theory=rep["theory"],
            current_analytic_vs_constructor=rep["analytic_matches_constructor"],
            kronecker_certificate_deviation=rep["kronecker_certificate"]["max_abs_deviation"],
            current_analytic_checks=all(rep["analytic_checks"].values()),
            screening_gram_is_cartan_over_N_plus_K=s["gram_is_cartan_over_N_plus_K"],
            cartan_spectrum_matches_analytic=s["cartan_spectrum_matches_analytic"],
            h_vee_equals_N=s["h_vee_equals_N"]))
    ok = all(e["current_analytic_vs_constructor"] < 1e-10
             and e["kronecker_certificate_deviation"] < 1e-10
             and e["current_analytic_checks"]
             and e["screening_gram_is_cartan_over_N_plus_K"]
             and e["cartan_spectrum_matches_analytic"]
             and e["h_vee_equals_N"] for e in exact)
    ctrl["exact_vs_numerical"] = dict(
        statement="every closed-form expression agrees with its numerical construction",
        per_theory=exact, status="PASS" if ok else "FAIL")
    return ctrl


# --------------------------------------------------------------------------
# Pairwise atlas -- all 28 unordered pairs
# --------------------------------------------------------------------------
def build_pairs(fps, cur_reports, cur_mats, scr_reports, lambdas):
    rows = []
    for a, b in itertools.combinations(ARCH.ATLAS, 2):
        la, lb = ARCH.theory_label(*a), ARCH.theory_label(*b)
        cp = CUR.intensive_extensive_pair(cur_reports[a], cur_reports[b], lambdas,
                                          cur_mats[a], cur_mats[b])
        sp = SCR.screening_pair(scr_reports[a], scr_reports[b])
        rows.append(dict(
            theory_a=la, theory_b=lb, N_a=a[0], K_a=a[1], N_b=b[0], K_b=b[1],
            relation=("certified_level_rank_edge" if is_dual_edge(a, b)
                      else "non_dual_control"),
            primitive_budget_difference=(fps[la]["primitive_channels"]
                                         - fps[lb]["primitive_channels"]),
            current_dimension_difference=(fps[la]["current_dimension"]
                                          - fps[lb]["current_dimension"]),
            current_intensive_distance=cp["intensive_normalized_spectral_W1"],
            current_extensive_distance=cp["extensive_spectral_W1_norm"],
            current_extensive_distance_raw=cp["extensive_spectral_W1_raw"],
            current_rank_difference=cp["rank_difference"],
            current_trace_difference_norm=cp["trace_difference_norm"],
            current_trace_difference_raw=cp["trace_difference_raw"],
            bures_equal_dimension=cp["equal_dimension"],
            bures_is_canonical=cp["bures_is_canonical"],
            bures_norm=cp.get("bures_norm", cp.get("bures_norm_zero_padded")),
            bures_raw=cp.get("bures_raw", cp.get("bures_raw_zero_padded")),
            D_eff_raw=cp["D_eff_raw"],
            D_eff_norm=cp["D_eff_norm"],
            D_eff_raw_intensive=cp["D_eff_raw_intensive"],
            D_eff_norm_intensive=cp["D_eff_norm_intensive"],
            screening_spectral_distance=sp["extensive_spectral_W1"],
            screening_intensive_spectral_distance=sp["intensive_spectral_W1"],
            screening_rank_difference=sp["rank_difference"],
            screening_trace_difference=sp["trace_difference"],
            screening_bures_is_canonical=sp["bures_is_canonical"],
            # AG3 closed as a structural collapse: the PTK induces no independent
            # distance, so the column records that rather than a fabricated number.
            tangent_distance="PTK_COLLAPSES_TO_PRIOR:2x_current_extensive_distance"))
    return rows


# --------------------------------------------------------------------------
# Plots
# --------------------------------------------------------------------------
def make_plots(out: Path, cur_reports, scr_reports, pairs, lambdas):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = [ARCH.theory_label(*t) for t in ARCH.ATLAS]

    # normalized current spectra
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for n, k in ARCH.ATLAS:
        ev = np.array(cur_reports[(n, k)]["norm"]["top_eigenvalues"])
        ax.plot(np.arange(1, len(ev) + 1), ev / ev.sum(), marker="o", ms=3,
                label=ARCH.theory_label(n, k))
    ax.set_yscale("log"); ax.set_xlabel("eigenvalue index")
    ax.set_ylabel("trace-normalized eigenvalue")
    ax.set_title("Normalized current spectra (C_norm), leading eigenvalues")
    ax.legend(fontsize=7, ncol=2); fig.tight_layout()
    fig.savefig(out / "current_spectra_normalized.png", dpi=150); plt.close(fig)

    # extensive and intensive d_eff
    for tag, title, div in (("extensive", "Extensive d_eff(lambda)", False),
                            ("intensive", "Intensive d_eff(lambda) / (N^2-1)", True)):
        fig, ax = plt.subplots(figsize=(7, 4.5))
        for n, k in ARCH.ATLAS:
            c = np.array(cur_reports[(n, k)]["norm"]["d_eff"])
            if div:
                c = c / (n * n - 1)
            ax.plot(lambdas, c, marker="o", ms=2.5, label=ARCH.theory_label(n, k))
        ax.set_xscale("log"); ax.set_xlabel("lambda"); ax.set_ylabel("d_eff")
        ax.set_title(title); ax.legend(fontsize=7, ncol=2); fig.tight_layout()
        fig.savefig(out / f"d_eff_{tag}.png", dpi=150); plt.close(fig)

    # screening spectra
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for n, k in ARCH.ATLAS:
        ev = np.array(scr_reports[(n, k)]["spectrum"])
        ax.plot(np.arange(1, len(ev) + 1), ev, marker="s", ms=4,
                label=f"{ARCH.theory_label(n, k)} (rank {len(ev)})")
    ax.set_xlabel("eigenvalue index"); ax.set_ylabel("eigenvalue of A_(N-1)/(N+K)")
    ax.set_title("Screening Gram spectra")
    ax.legend(fontsize=7, ncol=2); fig.tight_layout()
    fig.savefig(out / "screening_spectra.png", dpi=150); plt.close(fig)

    # heatmaps
    keys = [("current_intensive_distance", "Current intensive distance"),
            ("current_extensive_distance", "Current extensive distance"),
            ("D_eff_norm", "D_eff (normalized kernel, extensive)"),
            ("screening_spectral_distance", "Screening spectral distance")]
    fig, axes = plt.subplots(2, 2, figsize=(11, 9))
    idx = {l: i for i, l in enumerate(labels)}
    for ax, (key, title) in zip(axes.ravel(), keys):
        m = np.zeros((len(labels), len(labels)))
        for p in pairs:
            i, j = idx[p["theory_a"]], idx[p["theory_b"]]
            m[i, j] = m[j, i] = p[key]
        im = ax.imshow(m, cmap="viridis")
        ax.set_xticks(range(len(labels))); ax.set_yticks(range(len(labels)))
        ax.set_xticklabels(labels, rotation=90, fontsize=7)
        ax.set_yticklabels(labels, fontsize=7)
        ax.set_title(title, fontsize=9)
        # box the certified level-rank edges
        for p in pairs:
            if p["relation"] == "certified_level_rank_edge":
                i, j = idx[p["theory_a"]], idx[p["theory_b"]]
                for (r, c) in ((i, j), (j, i)):
                    ax.add_patch(plt.Rectangle((c - .5, r - .5), 1, 1,
                                               fill=False, ec="red", lw=1.6))
        fig.colorbar(im, ax=ax, fraction=0.046)
    fig.suptitle("Pairwise architecture distances (red = certified level-rank edge)")
    fig.tight_layout()
    fig.savefig(out / "pairwise_distance_heatmaps.png", dpi=150); plt.close(fig)


def write_csv(path: Path, rows):
    if not rows:
        return
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--no-plots", action="store_true")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    lambdas = ARCH.LAMBDA_GRID
    points = ARCH.probe_grid()

    fps = build_fingerprints()
    cur_reports, cur_mats = build_current(points, lambdas)
    scr_reports = build_screening()
    pairs = build_pairs(fps, cur_reports, cur_mats, scr_reports, lambdas)
    tangent = build_tangent()
    controls = run_controls(fps, cur_reports, cur_mats, scr_reports, pairs)

    gates = dict(
        AG0="PASS" if all(fps[l]["generator_normalization_verified"]
                          for l in fps) else "FAIL",
        AG1="PASS" if (controls["exact_vs_numerical"]["status"] == "PASS"
                       and controls["current_normalization"]["status"] == "PASS"
                       and controls["extensive_current"]["status"] == "PASS") else "FAIL",
        AG2="PASS" if (controls["screening"]["status"] == "PASS"
                       and controls["basis_invariance"]["status"] == "PASS") else "FAIL",
        AG3=tangent["outcome"])

    (out / "theory_fingerprints.json").write_text(json.dumps(dict(
        conventions=dict(
            probe_grid=ARCH.PROBE_GRID_DEFINITION,
            epsilon=ARCH.EPSILON,
            current_normalization=ARCH.CURRENT_NORMALIZATION,
            lambda_grid=[float(x) for x in lambdas],
            screening_convention=SCR.screening_report(2, 3)["convention"]),
        theories=fps), indent=2) + "\n")

    write_csv(out / "current_geometry.csv", [
        dict(theory=cur_reports[t]["theory"], N=t[0], K=t[1],
             current_dimension=cur_reports[t]["current_dimension"],
             matrix_dimension=cur_reports[t]["raw"]["matrix_dimension"],
             rank_raw=cur_reports[t]["raw"]["numerical_rank"],
             trace_raw=cur_reports[t]["raw"]["trace"],
             frobenius_raw=cur_reports[t]["raw"]["frobenius"],
             spectral_entropy_raw=cur_reports[t]["raw"]["spectral_entropy"],
             effective_rank_raw=cur_reports[t]["raw"]["effective_rank"],
             rank_norm=cur_reports[t]["norm"]["numerical_rank"],
             trace_norm=cur_reports[t]["norm"]["trace"],
             frobenius_norm=cur_reports[t]["norm"]["frobenius"],
             spectral_entropy_norm=cur_reports[t]["norm"]["spectral_entropy"],
             effective_rank_norm=cur_reports[t]["norm"]["effective_rank"],
             top_eigenvalue_norm=cur_reports[t]["norm"]["top_eigenvalues"][0],
             analytic_matches_constructor=cur_reports[t]["analytic_matches_constructor"],
             kronecker_certificate_deviation=(
                 cur_reports[t]["kronecker_certificate"]["max_abs_deviation"]))
        for t in ARCH.ATLAS])

    cur_pair_keys = ["theory_a", "theory_b", "relation", "current_dimension_difference",
                     "current_intensive_distance", "current_extensive_distance",
                     "current_extensive_distance_raw", "current_rank_difference",
                     "current_trace_difference_norm", "current_trace_difference_raw",
                     "bures_equal_dimension", "bures_is_canonical", "bures_norm",
                     "bures_raw", "D_eff_raw", "D_eff_norm", "D_eff_raw_intensive",
                     "D_eff_norm_intensive"]
    write_csv(out / "current_pairwise_distances.csv",
              [{k: p[k] for k in cur_pair_keys} for p in pairs])

    write_csv(out / "screening_geometry.csv", [
        dict(theory=scr_reports[t]["theory"], N=t[0], K=t[1],
             screening_rank=scr_reports[t]["screening_rank"],
             screening_count=scr_reports[t]["screening_count"],
             boson_rank=scr_reports[t]["boson_rank"],
             positive_root_count=scr_reports[t]["positive_root_count"],
             dual_coxeter=scr_reports[t]["dual_coxeter"],
             denominator=scr_reports[t]["denominator"],
             trace=scr_reports[t]["trace"], frobenius=scr_reports[t]["frobenius"],
             spectrum=";".join(f"{x:.12g}" for x in scr_reports[t]["spectrum"]),
             trace_normalized_spectrum=";".join(
                 f"{x:.12g}" for x in scr_reports[t]["trace_normalized_spectrum"]),
             spectral_entropy=scr_reports[t]["spectral_entropy"],
             effective_rank=scr_reports[t]["effective_rank"],
             gram_is_cartan_over_N_plus_K=scr_reports[t]["gram_is_cartan_over_N_plus_K"],
             cartan_spectrum_matches_analytic=(
                 scr_reports[t]["cartan_spectrum_matches_analytic"]),
             screening_incidence_status=scr_reports[t]["screening_incidence_status"])
        for t in ARCH.ATLAS])

    scr_pair_keys = ["theory_a", "theory_b", "relation", "screening_rank_difference",
                     "screening_trace_difference", "screening_spectral_distance",
                     "screening_intensive_spectral_distance",
                     "screening_bures_is_canonical"]
    write_csv(out / "screening_pairwise_distances.csv",
              [{k: p[k] for k in scr_pair_keys} for p in pairs])

    (out / "tangent_geometry.json").write_text(json.dumps(tangent, indent=2) + "\n")
    write_csv(out / "pairwise_atlas.csv", pairs)

    summary = dict(
        campaign="architecture_geometry_v1",
        head_commit=_git_head(),
        python=platform.python_version(), numpy=np.__version__,
        atlas=[ARCH.theory_label(*t) for t in ARCH.ATLAS],
        certified_level_rank_edges=[f"{ARCH.theory_label(*a)}|{ARCH.theory_label(*b)}"
                                    for a, b in ARCH.DUAL_EDGES],
        n_pairs=len(pairs),
        n_dual_edges=sum(1 for p in pairs
                         if p["relation"] == "certified_level_rank_edge"),
        gates=gates, controls=controls,
        model_trained=False, semantic_contraction_claimed=False,
        composite_metric_constructed=False,
        note=("this pass does not claim that dual pairs are locally closest; it only "
              "shows that the metrics expose distinct layers of architecture geometry"))
    (out / "SUMMARY.json").write_text(json.dumps(summary, indent=2) + "\n")

    if not args.no_plots:
        make_plots(out, cur_reports, scr_reports, pairs, lambdas)

    print(json.dumps(dict(gates=gates, n_pairs=len(pairs),
                          controls={k: v["status"] for k, v in controls.items()}),
                     indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
