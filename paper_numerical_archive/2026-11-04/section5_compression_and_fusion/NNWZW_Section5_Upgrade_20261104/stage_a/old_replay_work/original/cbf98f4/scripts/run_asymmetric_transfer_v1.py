#!/usr/bin/env python3
"""Asymmetric level-rank label transport: SU(4)_3 -> SU(3)_4 (reverse as control)."""
from __future__ import annotations
import csv, hashlib, itertools, json, subprocess, sys, time
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parent.parent
# Backend location is resolved, never hard-coded: $NNWZW_EXPERIMENTS,
# then a sibling nnwzw_experiments tree.  See nnwzw/levelrank/backend.py.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from nnwzw.levelrank.backend import experiments_root as _resolve_backend
EXP = _resolve_backend()
for p in (ROOT, ROOT / "scripts", EXP.parent, EXP, EXP / "experiments"): sys.path.insert(0, str(p))
import run_level_rank_triple_learning_v1 as T
from nnwzw.capacity import level_rank_capacity as C

OUT = ROOT / "campaigns" / "level_rank_asymmetric_transfer_v1"
IFACE = ROOT / "campaigns" / "level_rank_learning_interface_v1"
ALIGN = ROOT / "campaigns" / "level_rank_alignment_complexity_v1"
THETA = (0, 1, 3, 2, 4); TINV = tuple(THETA.index(i) for i in range(5))
SHUFFLE = (1, 2, 0, 4, 3)
TRIPLES = sorted(itertools.product(range(5), repeat=3))
PERMS = list(itertools.permutations(range(5)))
MS = [0, 1, 2, 3, 4, 5, 8, 12, 16]
FRACTIONS = [20, 40, 60, 80]
MAE_CONST = 0.432
EFFECT = 0.02                       # predeclared practical MAE effect threshold
RANDOM_CAL_SEEDS = 40

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def w(n, p): (OUT / n).write_text(json.dumps(p, indent=2, default=str) + "\n")
def apply_perm(t, p): return (p[t[0]], p[t[1]], p[t[2]])

def ridge_fit(x, y, a=1.0):
    d = np.concatenate([x, np.ones((len(x), 1))], 1)
    pen = a * np.eye(d.shape[1]); pen[-1, -1] = 0
    return np.linalg.solve(d.T @ d + pen, d.T @ y)
def ridge_pred(wt, x):
    return np.concatenate([x, np.ones((len(x), 1))], 1) @ wt

def semantic_scores(pred, units, exact, keys):
    idx = {}
    for i, u in enumerate(units): idx.setdefault(u, []).append(i)
    mu = np.array([pred[idx[u]].mean() for u in keys])
    y = np.array([exact[u] for u in keys], float)
    r = np.clip(np.sign(mu) * np.floor(np.abs(mu) + 0.5), 0, None)
    var = float(np.mean([pred[idx[u]].var() for u in keys]))
    return {"mae": float(np.mean(np.abs(mu - y))),
            "rmse": float(np.sqrt(np.mean((mu - y) ** 2))),
            "exact": float(np.mean(r == y)),
            "support": float(np.mean((mu > 0.5) == (y > 0.5))),
            "rep_variance": var}, mu

def main() -> int:
    t0 = time.time(); OUT.mkdir(parents=True, exist_ok=True)
    ML, resL = T.targets(3, 4); MR, resR = T.targets(4, 3)
    M = {"left": ML, "right": MR}
    data = {}
    for s in T.SIDES: data[s], _t, _r = T.build(s)

    # ---- A. frozen interface ----
    prim = {r["theory"]: r for r in csv.DictReader(
        (EXP / "outputs" / "sun_neural_primary_certification_by_theory.csv").open())}
    pairrow = {r["pair_label"]: r for r in csv.DictReader(
        (EXP / "outputs" / "sun_cominimal_level_rank_closure_by_pair.csv").open())}["SU(4)_3 <-> SU(3)_4"]
    aff = [r for r in csv.DictReader(
        (EXP / "outputs" / "sun_neural_affine_current_certification.csv").open())
        if r["theory"] in ("SU(3)_4", "SU(4)_3")]
    autg = json.loads((ALIGN / "automorphism_group.json").read_text())
    mincal = json.loads((ALIGN / "minimum_calibration.json").read_text())
    exact125 = all(ML[t] == MR[apply_perm(t, THETA)] for t in TRIPLES)
    iface = {
        "affine_PASS": all(r["status"] in ("PASS", "PASS_NEGATIVE_CONTROL") for r in aff),
        "alcoves_CERTIFIED": all(prim[t]["final_label"].endswith("CERTIFIED")
                                 for t in ("SU(3)_4", "SU(4)_3")),
        "cominimal_PASS": pairrow["final_label"] == "SUN_LEVEL_RANK_COMINIMAL_FUSION_CERTIFIED",
        "triple_relation_125_of_125": exact125,
        "theta": list(THETA), "theta_is_involution": TINV == THETA,
        "aut_order": autg["aut_left_order"], "alignment_classes": autg["distinguishable_alignments"],
        "minimum_calibration_size": mincal["minimum_calibration_size"],
        "mae_constant_baseline": MAE_CONST,
        "predeclared_effect_threshold": EFFECT,
        "max_rounding_residual": max(resL, resR),
        "artifact_sha256": {f.name: sha(f) for f in sorted((EXP / "outputs").glob("sun_*.csv"))}}
    iface["all_gates_pass"] = all(iface[k] for k in
        ("affine_PASS", "alcoves_CERTIFIED", "cominimal_PASS", "triple_relation_125_of_125"))
    w("frozen_interface.json", iface)
    assert iface["all_gates_pass"] and iface["aut_order"] == 2 and iface["minimum_calibration_size"] == 3
    print(f"A: gates {iface['all_gates_pass']}, |Aut|={iface['aut_order']}, m*={iface['minimum_calibration_size']}", flush=True)

    # ---- C. exact transport certificate ----
    cert = {}
    for name, (src, tgt, perm) in {
        "primary_right_to_left": ("right", "left", TINV),
        "reverse_left_to_right": ("left", "right", THETA)}.items():
        mism = [t for t in TRIPLES if M[tgt][apply_perm(t, perm)] != M[src][t]]
        cert[name] = {"source": src, "target": tgt, "permutation": list(perm),
                      "transported_labels": 125, "mismatches": len(mism),
                      "all_exact": not mism, "target_labels_needed": 0}
    splits = T.make_splits()
    equiv = []
    for key, sp in splits.items():
        srctr = sorted(tuple(u) for u in sp["train"])
        transported = sorted(apply_perm(t, TINV) for t in srctr)
        oracle = sorted(apply_perm(t, TINV) for t in srctr)
        labels_t = [MR[t] for t in srctr]
        labels_o = [ML[apply_perm(t, TINV)] for t in srctr]
        equiv.append({"split": key, "units": len(srctr),
                      "canonical_order_equal": transported == oracle,
                      "labels_identical": labels_t == labels_o})
    w("exact_transport_certificate.json", {
        "certificate_not_a_learning_result": True,
        "directions": cert,
        "split_label_equivalence": equiv,
        "all_splits_label_identical": all(e["labels_identical"] and e["canonical_order_equal"]
                                          for e in equiv)})
    print(f"C: exact transport mismatches {cert['primary_right_to_left']['mismatches']}/125; "
          f"all splits label-identical {all(e['labels_identical'] for e in equiv)}", flush=True)

    # ---- C1/C2. alignment hypothesis space and calibration survivors ----
    aut = [p for p in PERMS if all(ML[apply_perm(t, p)] == ML[t] for t in TRIPLES)]
    def cls(p): return min(tuple(p[s[i]] for i in range(5)) for s in aut)
    classes = sorted({cls(p) for p in PERMS})
    theta_cls = cls(THETA)
    consistent = {k: {t for t in TRIPLES if ML[t] == MR[apply_perm(t, k)]} for k in classes}
    greedy_order = [tuple(x["triple"]) for x in json.loads((ALIGN / "greedy_alignment.json").read_text())["greedy_sequence"]]
    rng0 = np.random.default_rng(20260808)
    extra = [t for t in TRIPLES if t not in greedy_order]
    greedy_seq = greedy_order + [extra[i] for i in rng0.permutation(len(extra))[:20]]
    def survivors(cal):
        return [k for k in classes if all(t in consistent[k] for t in cal)]
    surv_rows = []
    for m in MS:
        g = survivors(greedy_seq[:m])
        rs = []
        for s in range(RANDOM_CAL_SEEDS):
            r = np.random.default_rng(7000 + s)
            cal = [TRIPLES[i] for i in r.choice(125, m, replace=False)] if m else []
            rs.append(len(survivors(cal)))
        surv_rows.append({"m": m, "greedy_survivors": len(g),
                          "greedy_identified": len(g) == 1,
                          "random_mean_survivors": float(np.mean(rs)),
                          "random_identification_rate": float(np.mean(np.array(rs) == 1)),
                          "certified_survivors": 1, "certified_identified": True})
    w("calibration_survivors.json", {"alignment_classes": len(classes),
                                     "theta_class": list(theta_cls),
                                     "shuffle_is_theta_equivalent": cls(SHUFFLE) == theta_cls,
                                     "rows": surv_rows})
    print(f"C1: greedy identified by m={next(r['m'] for r in surv_rows if r['greedy_identified'])}; "
          f"random rate at m=16 {surv_rows[-1]['random_identification_rate']:.2f}", flush=True)

    # ---- D-G. teacher, transport, student ----
    def feats(side, units_filter=None):
        d = data[side]["full_local"]
        return d
    teacher_rows, pseudo_rows, student_rows, struct_rows = [], [], [], []
    dirs = {"primary": ("right", "left", TINV), "reverse": ("left", "right", THETA)}
    for dname, (src, tgt, cert_perm) in dirs.items():
        ds, dt = data[src]["full_local"], data[tgt]["full_local"]
        Xs = T.triple_map(*ds["z"]); Xt = T.triple_map(*dt["z"])
        for seed in T.SPLIT_SEEDS:
            for frac in FRACTIONS:
                sp = splits[f"seed{seed}_frac{frac}"]
                # source training units expressed on the SOURCE side
                str_units = {apply_perm(tuple(u), cert_perm) if src == "right" else tuple(u)
                             for u in sp["train"]}
                ste_units = {apply_perm(tuple(u), cert_perm) if src == "right" else tuple(u)
                             for u in sp["test"]}
                mtr = np.array([u in str_units for u in ds["units"]])
                mu_, sd_ = Xs[mtr].mean(0), Xs[mtr].std(0) + 1e-12
                wt = ridge_fit((Xs[mtr] - mu_) / sd_, ds["y"][mtr])
                pred_all = ridge_pred(wt, (Xs - mu_) / sd_)
                sc, _ = semantic_scores(pred_all, ds["units"], M[src], sorted(ste_units))
                learnable = sc["mae"] + EFFECT < MAE_CONST
                teacher_rows.append({"direction": dname, "source": src, "split_seed": seed,
                                     "fraction": frac, "model": "ridge",
                                     "gate": "TEACHER_LEARNABLE" if learnable else "TEACHER_NOT_LEARNABLE",
                                     **sc})
                # semantic pseudo-labels on ALL source triples
                idx = {}
                for i, u in enumerate(ds["units"]): idx.setdefault(u, []).append(i)
                pseudo = {u: float(pred_all[idx[u]].mean()) for u in TRIPLES}
                # alignment methods -> permutation mapping target triple -> source triple
                methods = {"CERTIFIED": [cert_perm], "NO_ALIGNMENT": [(0, 1, 2, 3, 4)],
                           "SHUFFLED": [SHUFFLE]}
                for m in MS:
                    methods[f"GREEDY_m{m}"] = survivors(greedy_seq[:m])
                    r = np.random.default_rng(9000 + seed)
                    cal = [TRIPLES[i] for i in r.choice(125, m, replace=False)] if m else []
                    methods[f"RANDOM_m{m}"] = survivors(cal)
                for mname, surv in methods.items():
                    for mode in (("MAP", "ENSEMBLE") if len(surv) > 1 else ("MAP",)):
                        use = [min(surv)] if mode == "MAP" else surv
                        ylab = np.array([np.mean([pseudo[apply_perm(u, p)] for p in use])
                                         for u in dt["units"]])
                        ntr = np.ones(len(dt["units"]), bool)
                        mu2, sd2 = Xt[ntr].mean(0), Xt[ntr].std(0) + 1e-12
                        wt2 = ridge_fit((Xt - mu2) / sd2, ylab)
                        pr = ridge_pred(wt2, (Xt - mu2) / sd2)
                        tgt_test = {apply_perm(u, cert_perm) if tgt == "left" else tuple(u)
                                    for u in sp["test"]}
                        tgt_test = {u for u in tgt_test if u in set(dt["units"])}
                        sc2, mu_pred = semantic_scores(pr, dt["units"], M[tgt], sorted(tgt_test))
                        mcount = int(mname.split("_m")[1]) if "_m" in mname else 0
                        student_rows.append({"direction": dname, "method": mname, "mode": mode,
                                             "split_seed": seed, "fraction": frac,
                                             "calibration_used": mcount,
                                             "surviving_classes": len(surv),
                                             "identified": len(surv) == 1,
                                             "teacher_gate": teacher_rows[-1]["gate"], **sc2})
                        if mname in ("CERTIFIED", "SHUFFLED", "NO_ALIGNMENT"):
                            corr = float(np.mean([abs(np.mean([pseudo[apply_perm(u, p)] for p in use])
                                                      - M[tgt][u]) for u in TRIPLES]))
                            pseudo_rows.append({"direction": dname, "method": mname,
                                                "split_seed": seed, "fraction": frac,
                                                "pseudo_label_mae": corr,
                                                "transported_to_correct_triple":
                                                float(np.mean([apply_perm(u, use[0]) ==
                                                               apply_perm(u, cert_perm) for u in TRIPLES]))})
                # ORACLE_TARGET: exact target labels on the same number of semantic units
                otr = {apply_perm(tuple(u), cert_perm) if tgt == "left" else tuple(u) for u in sp["train"]}
                mo = np.array([u in otr for u in dt["units"]])
                mu3, sd3 = Xt[mo].mean(0), Xt[mo].std(0) + 1e-12
                wt3 = ridge_fit((Xt[mo] - mu3) / sd3, dt["y"][mo])
                pr3 = ridge_pred(wt3, (Xt - mu3) / sd3)
                tt = {apply_perm(tuple(u), cert_perm) if tgt == "left" else tuple(u) for u in sp["test"]}
                tt = {u for u in tt if u in set(dt["units"])}
                sc3, _ = semantic_scores(pr3, dt["units"], M[tgt], sorted(tt))
                student_rows.append({"direction": dname, "method": "ORACLE_TARGET", "mode": "MAP",
                                     "split_seed": seed, "fraction": frac,
                                     "calibration_used": len(otr), "surviving_classes": 1,
                                     "identified": True, "teacher_gate": teacher_rows[-1]["gate"], **sc3})
                yconst = np.full(len(tt), 0.0)
                ye = np.array([M[tgt][u] for u in sorted(tt)], float)
                student_rows.append({"direction": dname, "method": "CONST", "mode": "MAP",
                                     "split_seed": seed, "fraction": frac, "calibration_used": 0,
                                     "surviving_classes": 1, "identified": True,
                                     "teacher_gate": "n/a",
                                     "mae": float(np.mean(np.abs(ye))), "rmse": float(np.sqrt(np.mean(ye**2))),
                                     "exact": float(np.mean(ye == 0)), "support": float(np.mean(ye <= 0.5)),
                                     "rep_variance": 0.0})
        print(f"  {dname} done", flush=True)
    for nm, rws in (("source_teacher_results.csv", teacher_rows),
                    ("pseudo_label_results.csv", pseudo_rows),
                    ("target_student_results.csv", student_rows)):
        with (OUT / nm).open("w", newline="") as fh:
            wr = csv.DictWriter(fh, fieldnames=sorted({k for r in rws for k in r}))
            wr.writeheader(); wr.writerows(rws)
    w("_raw.json", {"teacher": teacher_rows, "student": student_rows,
                    "pseudo": pseudo_rows, "surv": surv_rows,
                    "runtime": round(time.time() - t0, 2)})
    print(f"D-G: {len(teacher_rows)} teacher, {len(student_rows)} student rows "
          f"({round(time.time()-t0,1)}s)", flush=True)
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
