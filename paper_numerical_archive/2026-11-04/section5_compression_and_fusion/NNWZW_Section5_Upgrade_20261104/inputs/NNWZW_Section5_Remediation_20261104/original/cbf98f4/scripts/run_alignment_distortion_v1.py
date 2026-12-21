#!/usr/bin/env python3
"""Semantic alignment distortion and predictive sensitivity."""
from __future__ import annotations
import csv, itertools, json, subprocess, sys, time
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parent.parent
for p in (ROOT, ROOT / "scripts"): sys.path.insert(0, str(p))
import run_level_rank_triple_learning_v1 as T
import run_asymmetric_transfer_v1 as A
OUT = ROOT / "campaigns" / "level_rank_alignment_distortion_v1"
THETA, SHUF, IDENT = (0, 1, 3, 2, 4), (1, 2, 0, 4, 3), (0, 1, 2, 3, 4)
TR = sorted(itertools.product(range(5), repeat=3)); PERMS = list(itertools.permutations(range(5)))
EPS = [0.0, 0.02, 0.05, 0.10, 0.20]
MAE_CONST, EFFECT = 0.432, 0.02
ap = A.apply_perm
def w(n, p): (OUT / n).write_text(json.dumps(p, indent=2, default=str) + "\n")

def main() -> int:
    t0 = time.time(); OUT.mkdir(parents=True, exist_ok=True)
    ML, _ = T.targets(3, 4); MR, _ = T.targets(4, 3)
    aut = [p for p in PERMS if all(ML[ap(t, p)] == ML[t] for t in TR)]
    cls = lambda p: min(tuple(p[s[i]] for i in range(5)) for s in aut)
    classes = sorted({cls(p) for p in PERMS})
    theta_c, shuf_c, ident_c = cls(THETA), cls(SHUF), cls(IDENT)

    # ---- A. corrected ledger ----
    w("corrected_hypothesis_ledger.json", {
        "EXACT_LABEL_TRANSPORT": "PASS",
        "EXACT_ALIGNMENT_CALIBRATION_0v3": "PASS",
        "WRONG_ALIGNMENT_CAN_HURT": "PASS",
        "CERTIFIED_BEATS_NO_ALIGNMENT": "NOT_SUPPORTED",
        "GENERIC_NEEDS_CALIBRATION_FOR_MAE": "NOT_SUPPORTED",
        "MATCHED_ERROR_LOWER_LOCAL_COST": "PASS_WITH_SCOPE",
        "retraction": ("the previous H3 PASS is NOT retained under its "
                       "predictive-error reading; it holds only as a statement "
                       "about target label/calibration cost"),
        "source_supervision_note": ("certified transfer consumes ZERO target "
                                    "labels and zero target calibration, but it "
                                    "still consumes SOURCE supervision -- it is "
                                    "label-free only on the target side")})

    # ---- B. distortion spectrum ----
    def dist(pi):
        d = np.array([ML[t] - MR[ap(t, pi)] for t in TR], float)
        a, b = np.array([ML[t] for t in TR]), np.array([MR[ap(t, pi)] for t in TR])
        return {"d0": float(np.mean(d != 0)), "d1": float(np.mean(np.abs(d))),
                "d2": float(np.sqrt(np.mean(d ** 2))),
                "false_zero": int(np.sum((a != 0) & (b == 0))),
                "false_nonzero": int(np.sum((a == 0) & (b != 0))),
                "e01": int(np.sum(((a == 0) & (b == 1)) | ((a == 1) & (b == 0)))),
                "e02": int(np.sum(((a == 0) & (b == 2)) | ((a == 2) & (b == 0)))),
                "e12": int(np.sum(((a == 1) & (b == 2)) | ((a == 2) & (b == 1))))}
    D = {k: dist(k) for k in classes}
    order = {m: {k: i + 1 for i, k in enumerate(sorted(classes, key=lambda x: D[x][m]))}
             for m in ("d0", "d1", "d2")}
    rows = [{"class": str(list(k)), **D[k],
             **{f"rank_{m}": order[m][k] for m in ("d0", "d1", "d2")},
             "is_theta": k == theta_c, "is_identity": k == ident_c,
             "is_shuffled": k == shuf_c} for k in classes]
    with (OUT / "alignment_distortion.csv").open("w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0])); wr.writeheader(); wr.writerows(rows)
    inv_ok = all(dist(cls(compose)) == D[cls(compose)]
                 for compose in [tuple(theta_c[s[i]] for i in range(5)) for s in aut])
    wrong = sorted([k for k in classes if k != theta_c], key=lambda k: D[k]["d1"])
    best_w, med_w, worst_w = wrong[0], wrong[len(wrong) // 2], wrong[-1]
    greedy = [tuple(x["triple"]) for x in json.loads(
        (ROOT / "campaigns/level_rank_alignment_complexity_v1/greedy_alignment.json").read_text())["greedy_sequence"]]
    consistent = {k: {t for t in TR if ML[t] == MR[ap(t, k)]} for k in classes}
    surv = lambda cal: [k for k in classes if all(t in consistent[k] for t in cal)]
    greedy_canon = {m: min(surv(greedy[:m])) for m in (0, 1, 2)}

    # ---- C. approximate calibration complexity ----
    def worst_d1(cal): return max(D[k]["d1"] for k in surv(cal))
    m_eps = {}
    for e in EPS:
        found = None
        for size in range(0, 5):
            for combo in itertools.combinations(TR, size):
                if worst_d1(list(combo)) <= e + 1e-12:
                    found = {"m": size, "example": [list(x) for x in combo]}; break
            if found: break
        m_eps[str(e)] = found or {"m": None, "example": None}
    curves = []
    rng = np.random.default_rng(20260808)
    for m in range(0, 17):
        g = surv(greedy[:m] + [t for t in TR if t not in greedy][:max(0, m - len(greedy))])
        rs = []
        for s in range(200):
            r = np.random.default_rng(3000 + s)
            cal = [TR[i] for i in r.choice(125, m, replace=False)] if m else []
            sv = surv(cal); rs.append((max(D[k]["d1"] for k in sv), float(np.mean([D[k]["d1"] for k in sv])), len(sv)))
        rs = np.array(rs)
        curves.append({"m": m, "greedy_survivors": len(g),
                       "greedy_worst_d1": max(D[k]["d1"] for k in g),
                       "greedy_mean_d1": float(np.mean([D[k]["d1"] for k in g])),
                       "random_worst_d1": float(rs[:, 0].mean()),
                       "random_mean_d1": float(rs[:, 1].mean()),
                       "random_mean_survivors": float(rs[:, 2].mean())})
    with (OUT / "calibration_distortion_curves.csv").open("w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(curves[0])); wr.writeheader(); wr.writerows(curves)
    w("approximate_calibration_complexity.json", {
        "definition": "m_eps = min |C| such that every surviving class has d1 <= eps",
        "m_eps": m_eps, "m_0_reproduces_exact_campaign": m_eps["0.0"]["m"] == 3,
        "distinguishes": ("exact identification complexity (eps=0) from "
                          "task-tolerant approximate alignment complexity")})

    # ---- D. exact pseudo-label distortion ----
    ex_rows = []
    for k in classes:
        pl = np.array([MR[ap(t, k)] for t in TR], float)
        y = np.array([ML[t] for t in TR], float)
        ex_rows.append({"class": str(list(k)), "pseudo_mae": float(np.mean(np.abs(pl - y))),
                        "pseudo_rmse": float(np.sqrt(np.mean((pl - y) ** 2))),
                        "pseudo_exact_acc": float(np.mean(pl == y)),
                        "support_acc": float(np.mean((pl > 0.5) == (y > 0.5))),
                        "matches_d1": abs(float(np.mean(np.abs(pl - y))) - D[k]["d1"]) < 1e-12,
                        "matches_d2": abs(float(np.sqrt(np.mean((pl - y) ** 2))) - D[k]["d2"]) < 1e-12})
    with (OUT / "exact_pseudolabel_distortion.csv").open("w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(ex_rows[0])); wr.writeheader(); wr.writerows(ex_rows)

    # ---- E/F. learned pseudo-labels and ridge student ----
    data = {}
    for s in T.SIDES: data[s], _a, _b = T.build(s)
    splits = T.make_splits()
    ds, dt = data["right"]["full_local"], data["left"]["full_local"]
    Xs, Xt = T.triple_map(*ds["z"]), T.triple_map(*dt["z"])
    tested = {"THETA": theta_c, "IDENTITY": ident_c, "SHUFFLED": shuf_c,
              "BEST_WRONG": best_w, "MEDIAN_WRONG": med_w, "WORST_WRONG": worst_w}
    learn_rows, sens_rows = [], []
    for seed in T.SPLIT_SEEDS:
        for frac in A.FRACTIONS:
            sp = splits[f"seed{seed}_frac{frac}"]
            str_u = {ap(tuple(u), THETA) for u in sp["train"]}
            mtr = np.array([u in str_u for u in ds["units"]])
            mu, sd = Xs[mtr].mean(0), Xs[mtr].std(0) + 1e-12
            wt = A.ridge_fit((Xs[mtr] - mu) / sd, ds["y"][mtr])
            pa = A.ridge_pred(wt, (Xs - mu) / sd)
            idx = {}
            for i, u in enumerate(ds["units"]): idx.setdefault(u, []).append(i)
            pseudo = {u: float(pa[idx[u]].mean()) for u in TR}
            tgt_test = sorted({ap(tuple(u), THETA) for u in sp["test"]})
            for nm, k in tested.items():
                pl = np.array([pseudo[ap(t, k)] for t in TR], float)
                ye = np.array([ML[t] for t in TR], float)
                pmae = float(np.mean(np.abs(pl - ye)))
                learn_rows.append({"alignment": nm, "class": str(list(k)), "split_seed": seed,
                                   "fraction": frac, "d1": D[k]["d1"],
                                   "pseudo_mae": pmae,
                                   "pseudo_rmse": float(np.sqrt(np.mean((pl - ye) ** 2)))})
                ylab = np.array([pseudo[ap(u, k)] for u in dt["units"]])
                mu2, sd2 = Xt.mean(0), Xt.std(0) + 1e-12
                wt2 = A.ridge_fit((Xt - mu2) / sd2, ylab)
                pr = A.ridge_pred(wt2, (Xt - mu2) / sd2)
                sc, _ = A.semantic_scores(pr, dt["units"], ML, tgt_test)
                sens_rows.append({"alignment": nm, "class": str(list(k)), "split_seed": seed,
                                  "fraction": frac, "d0": D[k]["d0"], "d1": D[k]["d1"],
                                  "d2": D[k]["d2"], "pseudo_mae": pmae,
                                  "student_mae": sc["mae"], "student_rmse": sc["rmse"],
                                  "student_exact": sc["exact"], "student_support": sc["support"],
                                  "attenuation": sc["mae"] - pmae})
    for nm, rr in (("learned_pseudolabel_results.csv", learn_rows),
                   ("ridge_sensitivity.csv", sens_rows)):
        with (OUT / nm).open("w", newline="") as fh:
            wr = csv.DictWriter(fh, fieldnames=list(rr[0])); wr.writeheader(); wr.writerows(rr)

    def corr(xs, ys):
        x, y = np.array(xs, float), np.array(ys, float)
        pear = float(np.corrcoef(x, y)[0, 1])
        rx, ry = np.argsort(np.argsort(x)), np.argsort(np.argsort(y))
        return {"pearson": pear, "spearman": float(np.corrcoef(rx, ry)[0, 1])}
    cors = {f"{a}_vs_student_mae": corr([r[a] for r in sens_rows], [r["student_mae"] for r in sens_rows])
            for a in ("d0", "d1", "d2", "pseudo_mae")}
    atten = {nm: {"pseudo": float(np.mean([r["pseudo_mae"] for r in sens_rows if r["alignment"] == nm])),
                  "student": float(np.mean([r["student_mae"] for r in sens_rows if r["alignment"] == nm])),
                  "attenuation": float(np.mean([r["attenuation"] for r in sens_rows if r["alignment"] == nm]))}
             for nm in tested}
    material = any(a["attenuation"] < -EFFECT for a in atten.values())
    identity_anomalous = order["d1"][ident_c] <= 3
    gate_g = material or identity_anomalous
    w("correlations.json", {"correlations": cors, "attenuation_by_alignment": atten,
                            "ridge_materially_attenuates": material,
                            "identity_is_anomalously_low_distortion": identity_anomalous,
                            "identity_d1_rank_of_60": order["d1"][ident_c],
                            "mlp_gate_open": gate_g})
    w("_ctx.json", {"tested": {k: list(v) for k, v in tested.items()},
                    "gate_g": gate_g, "runtime": round(time.time() - t0, 2),
                    "D": {str(list(k)): D[k] for k in classes},
                    "ranks": {str(list(k)): order["d1"][k] for k in classes},
                    "theta": list(theta_c), "identity": list(ident_c), "shuffled": list(shuf_c),
                    "best": list(best_w), "median": list(med_w), "worst": list(worst_w),
                    "greedy_canon": {str(m): list(v) for m, v in greedy_canon.items()},
                    "m_eps": m_eps, "inv_ok": inv_ok})
    print(f"B: Theta rank {order['d1'][theta_c]}, identity rank {order['d1'][ident_c]}, "
          f"SHUFFLED rank {order['d1'][shuf_c]} of 60", flush=True)
    print(f"C: m_eps {{e: v['m'] for ...}} = " + str({k: v['m'] for k, v in m_eps.items()}), flush=True)
    print(f"F: attenuation {{nm: round(a['attenuation'],4)}} = " +
          str({k: round(v['attenuation'], 4) for k, v in atten.items()}), flush=True)
    print(f"   corr d1 vs student MAE: {cors['d1_vs_student_mae']}", flush=True)
    print(f"G gate open: {gate_g} (identity rank {order['d1'][ident_c]})", flush=True)
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
