#!/usr/bin/env python3
"""Exact level-rank alignment complexity for SU(3)_4 <-> SU(4)_3."""
from __future__ import annotations
import csv, itertools, json, subprocess, sys, time
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import run_level_rank_triple_learning_v1 as T

OUT = ROOT / "campaigns" / "level_rank_alignment_complexity_v1"
THETA = (0, 1, 3, 2, 4)
TRIPLES = list(itertools.product(range(5), repeat=3))
PERMS = list(itertools.permutations(range(5)))

def w(n, p): (OUT / n).write_text(json.dumps(p, indent=2, default=str) + "\n")

def main() -> int:
    t0 = time.time(); OUT.mkdir(parents=True, exist_ok=True)
    ML, resL = T.targets(3, 4)
    MR, resR = T.targets(4, 3)

    # ---- A. corrected learnability baseline ----
    y = np.array([ML[t] for t in TRIPLES], float)
    median, mean = float(np.median(y)), float(y.mean())
    baselines = {
        "counts": {"0": 72, "1": 52, "2": 1},
        "mae_optimal_constant_is_the_median": median,
        "mae_at_median": float(np.mean(np.abs(y - median))),
        "mse_optimal_constant_is_the_mean": mean,
        "mae_at_mean": float(np.mean(np.abs(y - mean))),
        "rmse_at_mean": float(np.sqrt(np.mean((y - mean) ** 2))),
        "previous_campaign_used": ("the mean (0.4981), which is MSE-optimal but not "
                                   "MAE-optimal; the correct MAE bar is the median "
                                   "at 0.432"),
    }
    # matched-model ORBIT_ID: same MLP + symmetric triple map as LOCAL
    data, _t, _r = {}, None, None
    for s in T.SIDES: data[s], _t, _r = T.build(s)
    orbit_data = {}
    for side in T.SIDES:
        d = data[side]["full_local"]
        oh = [np.eye(5)[np.array([u[i] for u in d["units"]])] for i in range(3)]
        orbit_data[side] = {"full_local": {"units": d["units"], "z": oh, "y": d["y"],
                                           "pid": d["pid"], "n_primaries": 5}}
    splits = T.make_splits()
    rows = []
    for kind, src in (("LOCAL", data), ("ORBIT_ID", orbit_data)):
        dims = {s: src[s]["full_local"]["z"][0].shape[1] for s in T.SIDES}
        for seed in T.SPLIT_SEEDS:
            for frac in T.FRACTIONS:
                sp = splits[f"seed{seed}_frac{frac}"]
                for init in T.INIT_SEEDS:
                    m = T.train("IND_L", src, set(sp["train"]), dims, 1000*seed+init, "full_local")
                    r = T.evaluate(m, src, set(sp["test"]), "left", "full_local")
                    rows.append({"kind": kind, "model": "mlp", "split_seed": seed,
                                 "fraction": frac, "init_seed": init, **r})
    def agg(kind):
        v = np.array([r["mae"] for r in rows if r["kind"] == kind])
        return {"mean": float(v.mean()), "ci95": float(1.96*v.std(ddof=1)/np.sqrt(v.size)),
                "n": int(v.size)}
    local_m, orbit_m = agg("LOCAL"), agg("ORBIT_ID")
    paired = np.array([r["mae"] for r in rows if r["kind"] == "LOCAL"]) - \
             np.array([r["mae"] for r in rows if r["kind"] == "ORBIT_ID"])
    pd_ = {"mean_diff_LOCAL_minus_ORBIT": float(paired.mean()),
           "ci95": float(1.96*paired.std(ddof=1)/np.sqrt(paired.size)),
           "significant": bool(abs(paired.mean()) > 1.96*paired.std(ddof=1)/np.sqrt(paired.size))}
    verdict = ("LOCAL_TASK_LEARNABLE"
               if local_m["mean"] + 0.02 < baselines["mae_at_median"]
               else "LOCAL_TASK_NOT_LEARNABLE")
    w("corrected_learnability.json", {
        "baselines": baselines, "matched_model_mlp": {"LOCAL": local_m, "ORBIT_ID": orbit_m},
        "paired_difference": pd_,
        "verdict_against_correct_mae_baseline": verdict,
        "margin_vs_median_baseline": baselines["mae_at_median"] - local_m["mean"],
        "information_claim": ("NOT claimed: with the model class matched, LOCAL and "
                              "ORBIT_ID are compared on equal footing and no claim is "
                              "made that local features carry more target information "
                              "than orbit identities"),
        "rows": rows})
    print(f"A: MAE bar {baselines['mae_at_median']:.4f} (median) not {baselines['mae_at_mean']:.4f} (mean); "
          f"LOCAL {local_m['mean']:.4f} ORBIT_ID {orbit_m['mean']:.4f} -> {verdict}", flush=True)

    # ---- B. automorphisms ----
    def aut(M):
        return [p for p in PERMS if all(M[(p[a], p[b], p[c])] == M[(a, b, c)] for a, b, c in TRIPLES)]
    autL, autR = aut(ML), aut(MR)
    th = THETA
    conj = sorted(tuple(th[p[[th.index(i) for i in range(5)][j]]] for j in range(5)) for p in autL)
    # sigma -> Theta sigma Theta^{-1}
    tinv = [th.index(i) for i in range(5)]
    conj = sorted(tuple(th[p[tinv[j]]] for j in range(5)) for p in autL)
    group = {"aut_left_order": len(autL), "aut_right_order": len(autR),
             "aut_left": [list(p) for p in autL], "aut_right": [list(p) for p in autR],
             "conjugate_through_theta": sorted(map(list, conj)) == sorted(map(list, autR)),
             "distinguishable_alignments": 120 // len(autL),
             "alignment_entropy_bits": float(np.log2(120 / len(autL)))}
    w("automorphism_group.json", group)
    print(f"B: |Aut| = {len(autL)}; distinguishable alignments {group['distinguishable_alignments']}; "
          f"entropy {group['alignment_entropy_bits']:.4f} bits; conjugate {group['conjugate_through_theta']}", flush=True)

    # ---- C. disagreement sets and exact hitting set ----
    def compose(p, q): return tuple(p[q[i]] for i in range(5))
    classes = {}
    for p in PERMS:
        key = min(compose(p, s) for s in autL)      # right coset representative
        classes.setdefault(key, []).append(p)
    theta_key = min(compose(THETA, s) for s in autL)
    D = {}
    for key in classes:
        d = frozenset(t for t in TRIPLES if ML[t] != MR[(key[t[0]], key[t[1]], key[t[2]])])
        D[key] = d
    wrong = {k: v for k, v in D.items() if k != theta_key}
    empties = [k for k, v in wrong.items() if not v]
    def hitting_set(sets, universe, cap=8):
        best = None
        items = sorted(universe)
        for size in range(0, cap + 1):
            for combo in itertools.combinations(items, size):
                s = set(combo)
                if all(s & d for d in sets):
                    return list(combo), size
            if best: break
        return None, None
    canonical, msize = hitting_set(list(wrong.values()), TRIPLES)
    minima = None
    if msize is not None and msize <= 3:
        minima = sum(1 for combo in itertools.combinations(sorted(TRIPLES), msize)
                     if all(set(combo) & d for d in wrong.values()))
    remaining = []
    chosen = list(canonical or [])
    alive = set(wrong)
    for t in chosen:
        alive = {k for k in alive if t not in wrong[k]}
        remaining.append({"triple": list(t), "surviving_wrong_classes": len(alive)})
    w("permutation_disagreement_sets.json", {
        "total_permutations": 120, "alignment_classes": len(classes),
        "theta_class_representative": list(theta_key),
        "theta_disagreement_size": len(D[theta_key]),
        "wrong_classes": len(wrong),
        "wrong_classes_with_empty_disagreement": [list(k) for k in empties],
        "disagreement_sizes": sorted({len(v) for v in wrong.values()}),
        "min_disagreement_size": min((len(v) for v in wrong.values()), default=None)})
    w("minimum_calibration.json", {
        "minimum_calibration_size": msize,
        "canonical_minimum_set": [list(t) for t in (canonical or [])],
        "number_of_minimum_sets": minima,
        "remaining_classes_after_each_triple": remaining,
        "method": "exact branch-free enumeration by increasing cardinality (hitting set)"})
    print(f"C: {len(classes)} alignment classes, {len(wrong)} wrong; minimum calibration {msize}", flush=True)

    # ---- D. random curves ----
    rng = np.random.default_rng(20260808)
    curves = []
    for m in range(0, 21):
        if m == 0:
            surv = [len(wrong) + 1] * 1000
        else:
            n_draw = 10000
            surv = []
            for _ in range(n_draw):
                pick = set(map(tuple, np.array(TRIPLES)[rng.choice(125, m, replace=False)].tolist()))
                surv.append(1 + sum(1 for k in wrong if not (pick & wrong[k])))
        a = np.array(surv, float)
        curves.append({"m": m, "p_unique": float(np.mean(a == 1)),
                       "median_surviving": float(np.median(a)),
                       "mean_surviving": float(a.mean()),
                       "lo95": float(np.percentile(a, 2.5)),
                       "hi95": float(np.percentile(a, 97.5)), "samples": len(a)})
        if curves[-1]["p_unique"] == 1.0 and m >= 3: break
    with (OUT / "random_alignment_curves.csv").open("w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(curves[0])); wr.writeheader(); wr.writerows(curves)
    print(f"D: P(unique) at m=1..5: {[round(c['p_unique'],3) for c in curves[1:6]]}", flush=True)

    # ---- E. greedy ----
    alive = set(wrong); order = []
    while alive:
        best_t, best_kill = None, -1
        for t in sorted(TRIPLES):
            kill = sum(1 for k in alive if t in wrong[k])
            if kill > best_kill: best_t, best_kill = t, kill
        alive = {k for k in alive if best_t not in wrong[k]}
        order.append({"triple": list(best_t), "killed": best_kill, "remaining": len(alive)})
        if len(order) > 20: break
    exp_random = next((c["m"] for c in curves if c["p_unique"] >= 0.95), None)
    w("greedy_alignment.json", {
        "greedy_sequence": order, "greedy_size": len(order),
        "optimal_size": msize,
        "random_m_for_95pct_unique": exp_random,
        "comparison": {"optimal": msize, "greedy": len(order), "random_95pct": exp_random},
        "framing": ("this is alignment sample complexity -- how many semantic "
                    "observations pin Theta modulo Aut(M) -- and is not a neural "
                    "learning claim")})
    print(f"E: greedy {len(order)} vs optimal {msize} vs random-95% {exp_random}", flush=True)

    # ---- F. controls ----
    def sat(p): return all(ML[t] == MR[(p[t[0]], p[t[1]], p[t[2]])] for t in TRIPLES)
    ident_equiv = min(compose((0,1,2,3,4), s) for s in autL) == theta_key
    shuffles = [(1,2,0,4,3), (0,2,1,3,4), (4,3,2,1,0)]
    relabel = (2,0,1,4,3)
    ML2 = {(relabel[a], relabel[b], relabel[c]): ML[(a,b,c)] for a,b,c in TRIPLES}
    MR2 = {(relabel[a], relabel[b], relabel[c]): MR[(a,b,c)] for a,b,c in TRIPLES}
    aut2 = [p for p in PERMS if all(ML2[(p[a],p[b],p[c])] == ML2[(a,b,c)] for a,b,c in TRIPLES)]
    exact_small = []
    for m in (1, 2):
        tot = 0; uniq = 0
        for combo in itertools.combinations(sorted(TRIPLES), m):
            tot += 1
            if all(set(combo) & wrong[k] for k in wrong): uniq += 1
        exact_small.append({"m": m, "exact_p_unique": uniq / tot,
                            "sampled_p_unique": next(c["p_unique"] for c in curves if c["m"] == m)})
    controls = {
        "certified_theta_satisfies_all_125": sat(THETA),
        "identity_fails_unless_equivalent": {"identity_satisfies": sat((0,1,2,3,4)),
                                             "identity_equivalent_to_theta": ident_equiv},
        "shuffled_nonequivalent_permutations_fail": {
            str(s): {"satisfies": sat(s),
                     "equivalent_to_theta": min(compose(s, a) for a in autL) == theta_key}
            for s in shuffles},
        "aut_groups_conjugate_through_theta": group["conjugate_through_theta"],
        "exact_vs_sampled_small_m": exact_small,
        "invariant_under_simultaneous_relabelling": {
            "aut_order_unchanged": len(aut2) == len(autL),
            "relabelling": list(relabel)},
    }
    summary = {"campaign_id": "level_rank_alignment_complexity_v1",
               "runtime_seconds": round(time.time()-t0, 2),
               "corrected_mae_baseline": baselines["mae_at_median"],
               "learnability_verdict": verdict,
               "local_vs_orbit_matched_model": {"LOCAL": local_m, "ORBIT_ID": orbit_m,
                                                "paired": pd_},
               "aut_order": len(autL),
               "distinguishable_alignments": group["distinguishable_alignments"],
               "alignment_entropy_bits": group["alignment_entropy_bits"],
               "minimum_calibration_size": msize,
               "canonical_minimum_set": [list(t) for t in (canonical or [])],
               "greedy_size": len(order), "random_m_for_95pct": exp_random,
               "controls": controls, "no_duality_claimed": True,
               "not_a_neural_learning_claim": True}
    w("summary.json", summary)
    w("manifest.json", {"campaign_id": "level_rank_alignment_complexity_v1",
                        "theta": list(THETA), "Q": 5,
                        "max_verlinde_rounding_residual": max(resL, resR),
                        "engine_commit": subprocess.run(["git","rev-parse","HEAD"],cwd=ROOT,
                                                        capture_output=True,text=True).stdout.strip()})
    print("F controls:", {k: v for k, v in controls.items() if isinstance(v, bool)}, flush=True)
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
