#!/usr/bin/env python3
"""Part G: MLP sensitivity to exact alignment (gate opened by identity's rank)."""
from __future__ import annotations
import csv, json, sys, time
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parent.parent
for p in (ROOT, ROOT / "scripts"): sys.path.insert(0, str(p))
import run_level_rank_triple_learning_v1 as T
import run_asymmetric_transfer_v1 as A
OUT = ROOT / "campaigns" / "level_rank_alignment_distortion_v1"
FRACTIONS, INITS = [40, 60, 80], [0, 1, 2]

def main() -> int:
    t0 = time.time()
    ctx = json.loads((OUT / "_ctx.json").read_text())
    if not ctx["gate_g"]:
        (OUT / "mlp_sensitivity.csv").write_text("gate_closed\n"); return 0
    ML, _ = T.targets(3, 4); MR, _ = T.targets(4, 3)
    tested = {"THETA": tuple(ctx["theta"]), "IDENTITY": tuple(ctx["identity"]),
              "SHUFFLED": tuple(ctx["shuffled"]), "MEDIAN_WRONG": tuple(ctx["median"])}
    data = {}
    for s in T.SIDES: data[s], _a, _b = T.build(s)
    splits = T.make_splits()
    ds, dt = data["right"]["full_local"], data["left"]["full_local"]
    dims = {s: data[s]["full_local"]["z"][0].shape[1] for s in T.SIDES}
    rows = []
    for seed in T.SPLIT_SEEDS:
        for frac in FRACTIONS:
            sp = splits[f"seed{seed}_frac{frac}"]
            str_u = {A.apply_perm(tuple(u), tuple(ctx["theta"])) for u in sp["train"]}
            tgt_test = sorted({A.apply_perm(tuple(u), tuple(ctx["theta"])) for u in sp["test"]})
            for init in INITS:
                # source teacher: MLP, early stopping on SOURCE side only
                tm = T.train("IND_R", data, {tuple(u) for u in sp["train"]}, dims,
                             1000 * seed + init, "full_local")
                _e, _q, _h, pa = tm.fwd(ds["z"], "right")
                idx = {}
                for i, u in enumerate(ds["units"]): idx.setdefault(u, []).append(i)
                pseudo = {u: float(pa[idx[u]].mean()) for u in sorted(idx)}
                for nm, perm in tested.items():
                    ylab = np.array([pseudo[A.apply_perm(u, perm)] for u in dt["units"]])
                    sm = T.MLP(dims, 5000 + 1000 * seed + init, symmetric=True)
                    st = {k: (np.zeros_like(v), np.zeros_like(v)) for k, v in sm.p.items()}
                    for ep in range(T.EPOCHS):
                        e, q, h, out = sm.fwd(dt["z"], "left")
                        g = {k: np.zeros_like(v) for k, v in sm.p.items()}
                        T.back(sm, dt["z"], "left", 2 * (out - ylab) / len(ylab), g, e, q, h)
                        for k in sm.p:
                            m_, v_ = st[k]; m_ = .9 * m_ + .1 * g[k]; v_ = .999 * v_ + .001 * g[k] ** 2
                            st[k] = (m_, v_)
                            sm.p[k] -= T.LR * (m_ / (1 - .9 ** (ep + 1))) / (np.sqrt(v_ / (1 - .999 ** (ep + 1))) + 1e-8)
                    _e2, _q2, _h2, pr = sm.fwd(dt["z"], "left")
                    sc, _ = A.semantic_scores(pr, dt["units"], ML, tgt_test)
                    pl = np.array([pseudo[A.apply_perm(t, perm)] for t in sorted(ML)], float)
                    ye = np.array([ML[t] for t in sorted(ML)], float)
                    pmae = float(np.mean(np.abs(pl - ye)))
                    rows.append({"alignment": nm, "class": str(list(perm)),
                                 "d1": ctx["D"][str(list(min(
                                     tuple(perm[s2[i]] for i in range(5))
                                     for s2 in [(0,1,2,3,4)])))]["d1"] if False else
                                 ctx["D"].get(str(list(perm)), {}).get("d1"),
                                 "split_seed": seed, "fraction": frac, "init_seed": init,
                                 "pseudo_mae": pmae, "student_mae": sc["mae"],
                                 "student_rmse": sc["rmse"], "student_exact": sc["exact"],
                                 "attenuation": sc["mae"] - pmae})
        print(f"  seed {seed} done ({time.time()-t0:.0f}s)", flush=True)
    with (OUT / "mlp_sensitivity.csv").open("w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0])); wr.writeheader(); wr.writerows(rows)
    agg = {}
    for nm in tested:
        v = np.array([r["student_mae"] for r in rows if r["alignment"] == nm])
        agg[nm] = {"mean": float(v.mean()), "ci95": float(1.96 * v.std(ddof=1) / np.sqrt(v.size)),
                   "n": int(v.size)}
    ridge = list(csv.DictReader((OUT / "ridge_sensitivity.csv").open()))
    ragg = {nm: float(np.mean([float(r["student_mae"]) for r in ridge if r["alignment"] == nm]))
            for nm in tested}
    spread = lambda d: max(d.values()) - min(d.values())
    out = {"mlp": agg, "ridge_same_alignments": ragg,
           "mlp_spread": spread({k: v["mean"] for k, v in agg.items()}),
           "ridge_spread": spread(ragg),
           "mlp_more_sensitive_than_ridge":
               spread({k: v["mean"] for k, v in agg.items()}) > spread(ragg)}
    (OUT / "_mlp.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=1), flush=True)
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
