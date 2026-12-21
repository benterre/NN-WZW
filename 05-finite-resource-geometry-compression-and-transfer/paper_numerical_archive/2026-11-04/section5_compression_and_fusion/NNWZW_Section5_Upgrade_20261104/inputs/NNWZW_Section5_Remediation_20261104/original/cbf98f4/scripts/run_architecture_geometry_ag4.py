#!/usr/bin/env python3
"""AG4: semantic/modular geometry (AG4A) and local-to-semantic contraction (AG4B).

Asks whether certified level-rank partners that are locally distinct in
Wakimoto/screening geometry become unusually close under an independently defined
semantic geometry.  No model is trained.  The AG0-AG3 artifacts are read-only.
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

from nnwzw.geometry import architecture as ARCH      # noqa: E402
from nnwzw.geometry import contraction as CON        # noqa: E402
from nnwzw.geometry import semantic as SEM           # noqa: E402
from nnwzw.levelrank import backend as BK            # noqa: E402

DEFAULT_OUT = ROOT / "campaigns" / "architecture_geometry_v1" / "ag4"


def _git_head() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT,
                              capture_output=True, text=True,
                              check=True).stdout.strip()
    except Exception:                                    # pragma: no cover
        return "unknown"


def is_dual(a, b) -> bool:
    return ((a, b) in ARCH.DUAL_EDGES) or ((b, a) in ARCH.DUAL_EDGES)


def write_csv(path: Path, rows):
    if not rows:
        return
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


# --------------------------------------------------------------------------
def build_semantic(out: Path):
    recs, payload = {}, {}
    for n, k in ARCH.ATLAS:
        r = SEM.theory_semantic_record(n, k)
        recs[(n, k)] = r
        md = r["md"]
        # phase invariance of |S|^2 under allowed row/column phase changes
        phase_dev = max(
            float(np.max(np.abs(np.abs(SEM.phase_transform(md["S"], s)) ** 2
                                - md["P"])))
            for s in range(4))
        payload[md["theory"]] = dict(
            N=md["N"], K=md["K"], n_primaries=md["n_primaries"], Q=md["Q"],
            orbit_sizes=md["orbit_sizes"], has_fixed_point=md["has_fixed_point"],
            simple_current_order=md["simple_current_order"],
            primary_checks=r["checks"]["primary"],
            orbit_checks=r["checks"]["orbit"],
            phase_invariance_max_deviation=phase_dev,
            phase_invariant=bool(phase_dev < 1e-12),
            quantum_dimensions=r["qdim"],
            orbit_quantum_dimension=r["orbit_qdim"],
            measure_orbit_size=[float(x) for x in r["mu_orbit_size"]],
            measure_uniform=[float(x) for x in r["mu_uniform"]],
            p_orbit=[[float(x) for x in row] for row in r["p_orbit"]],
            d_intrinsic=[[float(x) for x in row] for row in r["d_intrinsic"]])
    return recs, payload


def build_bridge(out: Path):
    rows, detail = [], {}
    for label, left, right in BK.CERTIFIED_PAIRS:
        h = CON.bridge_heldout(label, left, right)
        detail[label] = h
        for key in ("modular_probability", "quantum_dimension", "intrinsic_distance"):
            d = h[key]
            rows.append(dict(
                pair=label, Q=h["Q"], theta=" ".join(map(str, h["theta"])),
                theta_is_identity=h["theta_is_identity"],
                diagnostic=key,
                theta_discrepancy=d["theta_discrepancy"],
                theta_rank=d["rank"], n_candidate_permutations=d["n_candidates"],
                theta_is_optimal=d["is_optimal"],
                n_tied_with_theta=d["n_tied_with_theta"],
                best_discrepancy=d["best_discrepancy"],
                median_discrepancy=d["median_discrepancy"],
                worst_discrepancy=d["worst_discrepancy"],
                n_automorphisms=h["n_automorphisms"],
                n_scrambles=d["n_scrambles"],
                n_scrambles_strictly_better=d["n_scrambles_strictly_better"],
                n_scrambles_tied=d["n_scrambles_tied"],
                no_scramble_better=d["no_scramble_better"],
                beats_every_scramble=d["beats_every_scramble"],
                observable_degenerate=d["observable_degenerate"],
                scramble_control_vacuous=d["vacuous_no_scrambles"],
                exhaustive_search=h["exhaustive"],
                theta_recomputed_from_modular_data=False))
    return rows, detail


def build_screening_split():
    splits = {t: CON.screening_split(*t) for t in ARCH.ATLAS}
    checks = {}
    for n in (2, 3, 4):
        ks = [k for (nn, k) in ARCH.ATLAS if nn == n]
        if len(ks) > 1:
            checks[f"N={n}"] = CON.verify_K_enters_only_through_scale(n, ks)
    return splits, checks


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--no-plots", action="store_true")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    # ---- AG4A ----
    recs, sem_payload = build_semantic(out)
    bridge_rows, bridge_detail = build_bridge(out)
    splits, k_scale_checks = build_screening_split()

    # ---- pairwise: semantic + screening split ----
    pairs = []
    for a, b in itertools.combinations(ARCH.ATLAS, 2):
        la, lb = ARCH.theory_label(*a), ARCH.theory_label(*b)
        sem = CON.semantic_pair_distance(recs[a], recs[b])
        scr = CON.screening_pair_split(splits[a], splits[b])
        pairs.append(dict(
            theory_a=la, theory_b=lb, N_a=a[0], K_a=a[1], N_b=b[0], K_b=b[1],
            relation="certified_level_rank_edge" if is_dual(a, b) else "non_dual_control",
            Q_a=sem["Q_a"], Q_b=sem["Q_b"],
            equal_sector_count=sem["equal_sector_count"],
            primitive_budget_a=2 * a[0] * a[1], primitive_budget_b=2 * b[0] * b[1],
            equal_primitive_budget=bool(2 * a[0] * a[1] == 2 * b[0] * b[1]),
            N_plus_K_a=a[0] + a[1], N_plus_K_b=b[0] + b[1],
            equal_N_plus_K=bool(a[0] + a[1] == b[0] + b[1]),
            D_sem_modular=sem["D_sem_modular"],
            D_sem_modular_uniform=sem["D_sem_modular_uniform"],
            D_sem_qdim=sem["D_sem_qdim"],
            solver_status=sem["solver_status"],
            n_vertices_enumerated=sem["n_vertices_enumerated"],
            interior_beat_vertex=sem["interior_beat_vertex"],
            padding_applied=sem["padding_applied"],
            SCREENING_FULL=scr["SCREENING_FULL"],
            SCREENING_SHAPE=scr["SCREENING_SHAPE"],
            SCREENING_SHAPE_intensive=scr["SCREENING_SHAPE_intensive"],
            SCREENING_SCALE=scr["SCREENING_SCALE"],
            SCREENING_SCALE_per_generator=scr["SCREENING_SCALE_per_generator"],
            screening_rank_difference=scr["rank_difference"]))

    # ---- AG4B.2 contraction ranks ----
    sem_vals = [p["D_sem_modular"] for p in pairs]
    for local_key, tag in (("SCREENING_FULL", "full"), ("SCREENING_SHAPE", "shape"),
                           ("SCREENING_SCALE", "scale")):
        cr = CON.contraction_ranks([p[local_key] for p in pairs], sem_vals)
        for i, p in enumerate(pairs):
            p[f"R_local_{tag}"] = float(cr["R_local"][i])
            p[f"R_sem"] = float(cr["R_sem"][i])
            p[f"C_rank_{tag}"] = float(cr["C_rank"][i])

    dual_idx = [i for i, p in enumerate(pairs)
                if p["relation"] == "certified_level_rank_edge"]
    ctrl_idx = [i for i, p in enumerate(pairs) if i not in dual_idx]

    # ---- AG4B.3 controls ----
    controls = {}
    controls["bridge_scramble"] = dict(
        statement=("certified Theta should not be beaten by any non-automorphism "
                   "scramble on held-out modular semantic geometry"),
        per_pair={lbl: {k: dict(
            theta_rank=h[k]["rank"], n_candidates=h[k]["n_candidates"],
            no_scramble_better=h[k]["no_scramble_better"],
            n_scrambles=h[k]["n_scrambles"],
            n_scrambles_tied=h[k]["n_scrambles_tied"],
            vacuous=h[k]["vacuous_no_scrambles"])
            for k in ("modular_probability", "quantum_dimension",
                      "intrinsic_distance")}
            for lbl, h in bridge_detail.items()},
        status="PASS" if all(
            h[k]["no_scramble_better"] for h in bridge_detail.values()
            for k in ("modular_probability", "quantum_dimension",
                      "intrinsic_distance")) else "FAIL")

    # exact enumeration over all C(28,4) four-edge subsets
    for tag in ("full", "shape"):
        vals = np.array([p[f"C_rank_{tag}"] for p in pairs])
        observed = float(vals[dual_idx].mean())
        subsets = np.array([vals[list(c)].mean()
                            for c in itertools.combinations(range(len(pairs)), 4)])
        controls[f"pair_label_permutation_{tag}"] = dict(
            statement=("exact enumeration of all C(28,4) four-edge subsets; "
                       "descriptive only -- edges share theories, so these are "
                       "not independent draws and no iid p-value is claimed"),
            observed_mean_C_rank=observed,
            n_subsets=int(subsets.size),
            n_subsets_at_least_as_extreme=int(np.sum(subsets >= observed - 1e-12)),
            exact_percentile=float(np.mean(subsets < observed - 1e-12)),
            subset_mean=float(subsets.mean()), subset_max=float(subsets.max()),
            observed_is_maximum=bool(observed >= subsets.max() - 1e-12),
            iid_significance_claimed=False)

    def stratum(name, selector, tag):
        idx = [i for i, p in enumerate(pairs) if selector(p)]
        c = [i for i in idx if i not in dual_idx]
        d = [i for i in idx if i in dual_idx]
        vals = np.array([p[f"C_rank_{tag}"] for p in pairs])
        return dict(stratum=name, n_pairs=len(idx), n_dual=len(d), n_control=len(c),
                    dual_mean_C_rank=float(vals[d].mean()) if d else None,
                    control_mean_C_rank=float(vals[c].mean()) if c else None,
                    dual_min_C_rank=float(vals[d].min()) if d else None,
                    control_max_C_rank=float(vals[c].max()) if c else None,
                    separated=bool(d and c and vals[d].min() > vals[c].max()),
                    controls_exist=bool(c))

    for tag in ("full", "shape"):
        rk = {}
        for rd in sorted({abs(p["screening_rank_difference"]) for p in pairs}):
            rk[f"|drank|={rd}"] = stratum(
                f"|screening rank difference| = {rd}",
                lambda p, rd=rd: abs(p["screening_rank_difference"]) == rd, tag)
        controls[f"rank_difference_match_{tag}"] = dict(
            statement="compare certified edges with controls at equal screening-rank difference",
            strata=rk)
        controls[f"N_plus_K_match_{tag}"] = dict(
            statement="compare certified edges with non-dual pairs having equal N+K",
            equal_N_plus_K=stratum("equal N+K", lambda p: p["equal_N_plus_K"], tag),
            pairs_equal_N_plus_K=[f"{p['theory_a']}|{p['theory_b']}"
                                  + ("  [DUAL]" if p["relation"].startswith("certified")
                                     else "  [control]")
                                  for p in pairs if p["equal_N_plus_K"]])
        qs = {}
        for q in sorted({p["Q_a"] for p in pairs} | {p["Q_b"] for p in pairs}):
            qs[f"Q={q}"] = stratum(f"both sectors Q={q}",
                                   lambda p, q=q: p["Q_a"] == q and p["Q_b"] == q, tag)
        controls[f"orbit_count_match_{tag}"] = dict(
            statement="compare within semantic-sector-count strata, especially Q=3",
            strata=qs)

    eq_budget = [p for p in pairs if p["equal_primitive_budget"]]
    controls["primitive_budget_confound"] = dict(
        statement=("within this eight-theory atlas the certified level-rank pairs "
                   "are EXACTLY the equal-2NK pairs, so AG4 cannot by itself "
                   "disentangle duality from this structural selection property"),
        n_equal_budget_pairs=len(eq_budget),
        equal_budget_pairs=[f"{p['theory_a']}|{p['theory_b']}" for p in eq_budget],
        equal_budget_set_equals_certified_set=bool(
            {f"{p['theory_a']}|{p['theory_b']}" for p in eq_budget}
            == {f"{p['theory_a']}|{p['theory_b']}" for p in pairs
                if p["relation"] == "certified_level_rank_edge"}),
        confound_unresolved=True)

    # ---- AG4B.4 verdicts ----
    bridge_pass = controls["bridge_scramble"]["status"] == "PASS"
    all_optimal = all(h[k]["is_optimal"] for h in bridge_detail.values()
                      for k in ("modular_probability", "quantum_dimension",
                                "intrinsic_distance"))
    bridge_verdict = ("SEMANTIC_BRIDGE_HELDOUT_PASS" if (bridge_pass and all_optimal)
                      else "SEMANTIC_BRIDGE_HELDOUT_NULL")

    cvals = np.array([p["C_rank_full"] for p in pairs])
    svals = np.array([p["C_rank_shape"] for p in pairs])
    dual_pos_full = bool(np.all(cvals[dual_idx] > 0))
    dual_pos_shape = bool(np.all(svals[dual_idx] > 0))
    # A stratum can only test the hypothesis when it contains BOTH a certified
    # edge and at least one control; strata with no dual edge (|drank|=0) or no
    # control (Q=2, Q=5) are uninformative and must not count either way.
    def _informative(st):
        return bool(st["n_dual"] and st["n_control"])

    tested, failed = [], []
    for group in ("rank_difference_match_full", "orbit_count_match_full"):
        for name, st in controls[group]["strata"].items():
            if _informative(st):
                tested.append(f"{group}:{name}")
                if not st["separated"]:
                    failed.append(f"{group}:{name}")
    nk_st = controls["N_plus_K_match_full"]["equal_N_plus_K"]
    if _informative(nk_st):
        tested.append("N_plus_K_match_full")
        if not nk_st["separated"]:
            failed.append("N_plus_K_match_full")
    survives = not failed
    controls["matched_control_summary"] = dict(
        statement=("a stratum tests the hypothesis only if it holds both a certified "
                   "edge and a control; uninformative strata are excluded"),
        informative_strata=tested, n_informative=len(tested),
        strata_failing_separation=failed, all_informative_strata_separated=survives)
    if dual_pos_full and dual_pos_shape and survives:
        contraction_verdict = "DUALITY_CONTRACTION_PRESENT"
    elif np.all(cvals[dual_idx] < 0):
        contraction_verdict = "DUALITY_CONTRACTION_REVERSED"
    elif dual_pos_full or dual_pos_shape:
        contraction_verdict = "DUALITY_CONTRACTION_MIXED"
    else:
        contraction_verdict = "DUALITY_CONTRACTION_NULL"

    # ---- write artifacts ----
    (out / "semantic_geometry.json").write_text(json.dumps(dict(
        primary_metric="modular probability p_a(b) = |S_ab|^2",
        fusion_tensor_used_as_primary_metric=False,
        fusion_exclusion_reason=("the fusion tensor was already consumed in "
                                 "certifying the level-rank bridge, so it cannot "
                                 "serve as a held-out semantic observable"),
        sector_quotient="frozen simple-current orbits; orbit sizes not assumed equal",
        intrinsic_distance="Hellinger between orbit probability rows",
        theories=sem_payload), indent=2) + "\n")

    sem_keys = ["theory_a", "theory_b", "relation", "Q_a", "Q_b",
                "equal_sector_count", "D_sem_modular", "D_sem_modular_uniform",
                "D_sem_qdim", "solver_status", "n_vertices_enumerated",
                "interior_beat_vertex", "padding_applied"]
    write_csv(out / "semantic_pairwise_distances.csv",
              [{k: p[k] for k in sem_keys} for p in pairs])
    write_csv(out / "bridge_heldout_validation.csv", bridge_rows)
    write_csv(out / "screening_scale_shape.csv", [
        dict(theory=splits[t]["theory"], N=t[0], K=t[1], rank=splits[t]["rank"],
             denominator=splits[t]["denominator"],
             scale_trace=splits[t]["scale_trace"],
             scale_per_generator=splits[t]["scale_per_generator"],
             full_spectrum=";".join(f"{x:.12g}" for x in splits[t]["full_spectrum"]),
             shape_spectrum=";".join(f"{x:.12g}" for x in splits[t]["shape_spectrum"]))
        for t in ARCH.ATLAS])
    write_csv(out / "contraction_atlas.csv", pairs)
    (out / "matched_controls.json").write_text(
        json.dumps(controls, indent=2, default=float) + "\n")

    summary = dict(
        campaign="architecture_geometry_v1/ag4", head_commit=_git_head(),
        python=platform.python_version(), numpy=np.__version__,
        n_pairs=len(pairs), n_dual_edges=len(dual_idx),
        bridge_verdict=bridge_verdict,
        contraction_verdict=contraction_verdict,
        verdicts_are_independent=True,
        K_enters_only_through_screening_scale=k_scale_checks,
        dual_C_rank_full=[float(cvals[i]) for i in dual_idx],
        dual_C_rank_shape=[float(svals[i]) for i in dual_idx],
        dual_semantic_distances=[pairs[i]["D_sem_modular"] for i in dual_idx],
        control_min_semantic_distance=float(min(pairs[i]["D_sem_modular"]
                                                for i in ctrl_idx)),
        model_trained=False,
        controls={k: (v.get("status") or "REPORTED") for k, v in controls.items()})
    (out / "SUMMARY.json").write_text(json.dumps(summary, indent=2, default=float) + "\n")

    if not args.no_plots:
        make_plots(out, pairs, bridge_detail, dual_idx)

    print(json.dumps(dict(bridge_verdict=bridge_verdict,
                          contraction_verdict=contraction_verdict,
                          n_pairs=len(pairs),
                          dual_C_rank_full=summary["dual_C_rank_full"],
                          bridge_scramble=controls["bridge_scramble"]["status"]),
                     indent=2))
    return 0


def make_plots(out: Path, pairs, bridge_detail, dual_idx):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = [ARCH.theory_label(*t) for t in ARCH.ATLAS]
    idx = {l: i for i, l in enumerate(labels)}

    def heat(ax, key, title):
        m = np.zeros((len(labels), len(labels)))
        for p in pairs:
            i, j = idx[p["theory_a"]], idx[p["theory_b"]]
            m[i, j] = m[j, i] = p[key]
        im = ax.imshow(m, cmap="viridis")
        ax.set_xticks(range(len(labels))); ax.set_yticks(range(len(labels)))
        ax.set_xticklabels(labels, rotation=90, fontsize=7)
        ax.set_yticklabels(labels, fontsize=7)
        ax.set_title(title, fontsize=10)
        for p in pairs:
            if p["relation"] == "certified_level_rank_edge":
                i, j = idx[p["theory_a"]], idx[p["theory_b"]]
                for (r, c) in ((i, j), (j, i)):
                    ax.add_patch(plt.Rectangle((c - .5, r - .5), 1, 1,
                                               fill=False, ec="red", lw=1.8))
        return im

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    im0 = heat(axes[0], "SCREENING_FULL", "Local screening distance (FULL)")
    fig.colorbar(im0, ax=axes[0], fraction=0.046)
    im1 = heat(axes[1], "D_sem_modular", "Semantic distance (bridge-free GW)")
    fig.colorbar(im1, ax=axes[1], fraction=0.046)
    fig.suptitle("Local vs semantic geometry (red = certified level-rank edge)")
    fig.tight_layout(); fig.savefig(out / "local_vs_semantic_heatmaps.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 6))
    for p in pairs:
        dual = p["relation"] == "certified_level_rank_edge"
        ax.scatter(p["R_local_full"], p["R_sem"],
                   c="red" if dual else "steelblue", s=90 if dual else 40,
                   marker="D" if dual else "o", zorder=3 if dual else 2,
                   edgecolors="k" if dual else "none", linewidths=0.7)
        if dual:
            ax.annotate(f"{p['theory_a']}|{p['theory_b']}",
                        (p["R_local_full"], p["R_sem"]), fontsize=7,
                        xytext=(4, 4), textcoords="offset points")
    ax.plot([0, 1], [0, 1], "k--", lw=0.8, label="no rank shift")
    ax.set_xlabel("R_local  (screening FULL; 0 = closest)")
    ax.set_ylabel("R_sem  (semantic; 0 = closest)")
    ax.set_title("Local vs semantic percentile rank\nred diamonds = certified level-rank edges")
    ax.legend(fontsize=8); fig.tight_layout()
    fig.savefig(out / "rank_scatter_local_vs_semantic.png", dpi=150); plt.close(fig)

    order = np.argsort([-p["C_rank_full"] for p in pairs])
    fig, ax = plt.subplots(figsize=(10, 6))
    names = [f"{pairs[i]['theory_a']}|{pairs[i]['theory_b']}" for i in order]
    vals = [pairs[i]["C_rank_full"] for i in order]
    cols = ["red" if pairs[i]["relation"] == "certified_level_rank_edge"
            else "steelblue" for i in order]
    ax.barh(range(len(order)), vals, color=cols)
    ax.set_yticks(range(len(order))); ax.set_yticklabels(names, fontsize=7)
    ax.invert_yaxis(); ax.axvline(0, color="k", lw=0.8)
    ax.set_xlabel("C_rank = R_local - R_sem   (positive = far locally, close semantically)")
    ax.set_title("Contraction statistic, all 28 edges (red = certified level-rank)")
    fig.tight_layout(); fig.savefig(out / "c_rank_all_edges.png", dpi=150); plt.close(fig)

    fig, axes = plt.subplots(1, len(bridge_detail), figsize=(4.2 * len(bridge_detail), 4))
    for ax, (lbl, h) in zip(np.atleast_1d(axes), bridge_detail.items()):
        keys = ("modular_probability", "quantum_dimension", "intrinsic_distance")
        width = 0.26
        for oi, key in enumerate(keys):
            d = h[key]
            ax.bar(oi, d["median_discrepancy"], width, color="steelblue",
                   label="median permutation" if oi == 0 else None)
            ax.bar(oi + width, d["worst_discrepancy"], width, color="lightsteelblue",
                   label="worst permutation" if oi == 0 else None)
            ax.bar(oi + 2 * width, max(d["theta_discrepancy"], 1e-17), width,
                   color="red", label="certified Theta" if oi == 0 else None)
        ax.set_yscale("log")
        ax.set_xticks(np.arange(len(keys)) + width)
        ax.set_xticklabels(["modular\nprob", "quantum\ndim", "intrinsic\ndist"],
                           fontsize=7)
        ax.set_title(f"{lbl}\nTheta rank 1 / {h['modular_probability']['n_candidates']}",
                     fontsize=8)
        ax.set_ylabel("held-out discrepancy")
    np.atleast_1d(axes)[0].legend(fontsize=7)
    fig.suptitle("Certified Theta against exhaustive semantic permutations")
    fig.tight_layout(); fig.savefig(out / "bridge_permutation_ranks.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    raise SystemExit(main())
