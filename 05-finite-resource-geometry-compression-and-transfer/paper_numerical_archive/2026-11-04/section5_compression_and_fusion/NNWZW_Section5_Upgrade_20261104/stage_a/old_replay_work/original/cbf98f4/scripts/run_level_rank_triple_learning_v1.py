#!/usr/bin/env python3
"""Orbit-triple bridge learning on SU(3)_4 <-> SU(4)_3, with strict gates."""
from __future__ import annotations
import csv, itertools, json, subprocess, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
# Backend location is resolved, never hard-coded: $NNWZW_EXPERIMENTS,
# then a sibling nnwzw_experiments tree.  See nnwzw/levelrank/backend.py.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from nnwzw.levelrank.backend import experiments_root as _resolve_backend
EXP = _resolve_backend()
for p in (ROOT, EXP.parent, EXP, EXP / "experiments"): sys.path.insert(0, str(p))
from nnwzw.capacity import level_rank_capacity as C
import run_sun_cominimal_level_rank_closure as BACKEND

SRC = ROOT / "campaigns" / "level_rank_learning_interface_v1"
OUT = ROOT / "campaigns" / "level_rank_triple_learning_v1"
SIDES = {"left": (3, 4), "right": (4, 3)}
THETA = {0: 0, 1: 1, 2: 3, 3: 2, 4: 4}
SHUFFLE = {0: 1, 1: 2, 2: 0, 3: 4, 4: 3}          # fixed nontrivial wrong permutation
FEATURES = ["minimal_local", "full_local"]
FRACTIONS = [20, 40, 60, 80]
SPLIT_SEEDS = [0, 1, 2, 3, 4]
INIT_SEEDS = [0, 1, 2]
H1_, H2_, EPOCHS, LR, BRIDGE_W, ALPHA = 24, 32, 500, 0.02, 0.5, 1.0

def w(n, p): (OUT / n).write_text(json.dumps(p, indent=2, default=str) + "\n")

def triple_map(z1, z2, z3):
    return np.concatenate([z1 + z2 + z3, z1*z2 + z1*z3 + z2*z3, z1*z2*z3], axis=-1)

def targets(n, k):
    d = BACKEND._load_theory(n, k); o = len(d.orbits); t = {}; res = 0.0
    for a, b, c in itertools.product(range(o), repeat=3):
        v = BACKEND._orbit_multiplicity(d.fusion, d.orbits, a, b, c)
        r = int(round(v)); res = max(res, abs(v - r)); t[(a, b, c)] = r
    return t, res

def build(side):
    n, k = SIDES[side]
    tgt, res = targets(n, k)
    feats = np.load(SRC / f"{side}_features.npz")
    schema = json.loads((SRC / "feature_schema.json").read_text())
    orbit_of = {int(i): int(o) for i, o in json.loads(
        (SRC / "semantic_targets.json").read_text())["orbit_id"][side].items()}
    reps = {}
    for r in schema["rows"][side]: reps.setdefault(orbit_of[r["index"]], []).append(r["index"])
    out = {}
    for name in FEATURES:
        m = feats[name]; units, z, y, pid = [], [[], [], []], [], [[], [], []]
        for (a, b, c), v in tgt.items():
            for i in reps[a]:
                for j in reps[b]:
                    for l in reps[c]:
                        units.append((a, b, c))
                        for s, idx in enumerate((i, j, l)):
                            z[s].append(m[idx]); pid[s].append(idx)
                        y.append(v)
        out[name] = {"units": units, "z": [np.array(x, float) for x in z],
                     "y": np.array(y, float), "pid": [np.array(x) for x in pid],
                     "n_primaries": m.shape[0]}
    return out, tgt, res

def onehot(idx, size): 
    m = np.zeros((len(idx), size)); m[np.arange(len(idx)), idx] = 1.0; return m

class MLP:
    def __init__(self, dims, seed, symmetric=True, adapter=False):
        rng = np.random.default_rng(seed); self.symmetric = symmetric
        sc = lambda a, b: rng.standard_normal((a, b)) * np.sqrt(2.0 / (a + b))
        self.p = {}
        for s, d in dims.items():
            self.p[f"W1_{s}"] = sc(d, H1_); self.p[f"b1_{s}"] = np.zeros(H1_)
        width = 3 * H1_
        self.p["W2"] = sc(width, H2_); self.p["b2"] = np.zeros(H2_)
        self.p["W3"] = sc(H2_, 1); self.p["b3"] = np.zeros(1)
        if adapter: self.p["P"] = 0.01 * rng.standard_normal((5, 5))
    def enc(self, x, s): return np.tanh(x @ self.p[f"W1_{s}"] + self.p[f"b1_{s}"])
    def fwd(self, z, s):
        e = [self.enc(x, s) for x in z]
        q = triple_map(*e) if self.symmetric else np.concatenate(e, axis=-1)
        h = np.tanh(q @ self.p["W2"] + self.p["b2"])
        return e, q, h, (h @ self.p["W3"] + self.p["b3"]).ravel()
    def count(self): return int(sum(v.size for v in self.p.values()))

def back(model, z, s, dout, g, e, q, h):
    dout = dout.reshape(-1, 1)
    g["W3"] += h.T @ dout; g["b3"] += dout.sum(0)
    dh = (dout @ model.p["W3"].T) * (1 - h**2)
    g["W2"] += q.T @ dh; g["b2"] += dh.sum(0)
    dq = dh @ model.p["W2"].T; m = e[0].shape[1]
    if model.symmetric:
        d1, d2, d3 = dq[:, :m], dq[:, m:2*m], dq[:, 2*m:]
        de = [d1 + d2*(e[1]+e[2]) + d3*e[1]*e[2],
              d1 + d2*(e[0]+e[2]) + d3*e[0]*e[2],
              d1 + d2*(e[0]+e[1]) + d3*e[0]*e[1]]
    else:
        de = [dq[:, :m], dq[:, m:2*m], dq[:, 2*m:]]
    for x, ei, dei in zip(z, e, de):
        dpre = dei * (1 - ei**2)
        g[f"W1_{s}"] += x.T @ dpre; g[f"b1_{s}"] += dpre.sum(0)

def means(pred, units, keys):
    idx = {}
    for i, u in enumerate(units): idx.setdefault(u, []).append(i)
    return np.array([pred[idx[u]].mean() if u in idx else 0.0 for u in keys]), idx

def train(regime, data, train_units, dims, seed, feat, sym=True):
    adapter = regime == "GEN_DUAL"
    model = MLP(dims, seed, symmetric=sym, adapter=adapter)
    st = {k: (np.zeros_like(v), np.zeros_like(v)) for k, v in model.p.items()}
    use = ["left"] if regime in ("IND_L",) else (["right"] if regime == "IND_R" else ["left", "right"])
    perm = {"EXACT_DUAL": THETA, "SHUFFLED_DUAL": SHUFFLE}.get(regime)
    masks = {s: np.array([u in train_units for u in data[s][feat]["units"]]) for s in use}
    gradnorm = 0.0
    for ep in range(EPOCHS):
        g = {k: np.zeros_like(v) for k, v in model.p.items()}
        cache = {}
        for s in use:
            d = data[s][feat]; m = masks[s]
            z = [x[m] for x in d["z"]]; y = d["y"][m]
            e, q, h, out = model.fwd(z, s)
            back(model, z, s, 2*(out - y)/len(y), g, e, q, h)
            cache[s] = (out, [u for u, kp in zip(d["units"], m) if kp], z, e, q, h)
        if regime in ("GEN_DUAL", "EXACT_DUAL", "SHUFFLED_DUAL") and len(cache) == 2:
            keys = sorted(train_units)
            ml, il = means(cache["left"][0], cache["left"][1], keys)
            if perm is not None:
                rkeys = [tuple(perm[x] for x in u) for u in keys]
                mr, ir = means(cache["right"][0], cache["right"][1], rkeys)
                diff = ml - mr
            else:
                allk = sorted(set(cache["right"][1]))
                mrall, ir = means(cache["right"][0], cache["right"][1], allk)
                P = np.exp(model.p["P"]); P /= P.sum(1, keepdims=True)
                pos = {u: i for i, u in enumerate(allk)}
                Wt = np.zeros((len(keys), len(allk)))
                for i, (a, b, c) in enumerate(keys):
                    for (a2, b2, c2), j in pos.items():
                        Wt[i, j] = P[a, a2]*P[b, b2]*P[c, c2]
                Wt /= Wt.sum(1, keepdims=True) + 1e-12
                mr = Wt @ mrall; rkeys = allk; diff = ml - mr
            base = BRIDGE_W * 2.0 / len(keys)
            gradnorm = max(gradnorm, float(np.abs(base * diff).max()))
            for s_, sgn, uk in (("left", 1.0, keys), ("right", -1.0, rkeys)):
                out_, units_, z_, e_, q_, h_ = cache[s_]
                idx_ = il if s_ == "left" else ir
                dout_ = np.zeros_like(out_)
                if s_ == "left":
                    for row, u in enumerate(uk):
                        mem = idx_.get(u, [])
                        if mem: dout_[mem] += sgn*base*diff[row]/len(mem)
                else:
                    coeff = diff if perm is not None else (diff @ Wt)
                    for row, u in enumerate(uk):
                        mem = idx_.get(u, [])
                        if mem: dout_[mem] += sgn*base*coeff[row]/len(mem)
                back(model, z_, s_, dout_, g, e_, q_, h_)
            if adapter: g["P"] += 1e-3 * model.p["P"]
        for k in model.p:
            m_, v_ = st[k]; m_ = 0.9*m_ + 0.1*g[k]; v_ = 0.999*v_ + 0.001*g[k]**2
            st[k] = (m_, v_)
            model.p[k] -= LR*(m_/(1-0.9**(ep+1)))/(np.sqrt(v_/(1-0.999**(ep+1)))+1e-8)
    model.bridge_gradnorm = gradnorm
    return model

def metrics(pred, y):
    r = np.clip(np.sign(pred)*np.floor(np.abs(pred)+0.5), 0, None)
    return {"mae": float(np.mean(np.abs(pred-y))),
            "rmse": float(np.sqrt(np.mean((pred-y)**2))),
            "exact": float(np.mean(r == y)),
            "support": float(np.mean((pred > 0.5) == (y > 0.5)))}

def evaluate(model, data, units, side, feat):
    d = data[side][feat]
    m = np.array([u in units for u in d["units"]])
    if not m.any(): return None
    z = [x[m] for x in d["z"]]; y = d["y"][m]
    _e, _q, _h, pred = model.fwd(z, side)
    ul = [u for u, kp in zip(d["units"], m) if kp]
    mu, idx = means(pred, ul, sorted(set(ul)))
    _e2, _q2, _h2, sw = model.fwd([z[1], z[0], z[2]], side)
    return {**metrics(pred, y),
            "rep_variance": float(np.mean([pred[idx[u]].var() for u in sorted(set(ul))])),
            "perm_residual": float(np.mean(np.abs(pred - sw)))}


def make_splits():
    """Split by semantic triple only, enforcing every orbit label appears in train."""
    all_units = [tuple(u) for u in itertools.product(range(5), repeat=3)]
    out = {}
    for seed in SPLIT_SEEDS:
        rng = np.random.default_rng(500 + seed)
        for frac in FRACTIONS:
            take = int(round(frac / 100 * len(all_units)))
            for _ in range(200):
                order = rng.permutation(len(all_units))
                tr = [all_units[i] for i in order[:take]]
                if len({x for u in tr for x in u}) == 5: break
            te = [u for u in all_units if u not in set(tr)]
            out[f"seed{seed}_frac{frac}"] = {"train": tr, "test": te,
                                             "coverage": sorted({x for u in tr for x in u})}
    return out

def ridge(x, y, alpha=ALPHA):
    d = np.concatenate([x, np.ones((x.shape[0], 1))], axis=1)
    pen = alpha*np.eye(d.shape[1]); pen[-1, -1] = 0
    return np.linalg.solve(d.T @ d + pen, d.T @ y)

def ridge_pred(wt, x):
    return np.concatenate([x, np.ones((x.shape[0], 1))], axis=1) @ wt

def baseline_inputs(kind, data, side, feat, mask):
    d = data[side][feat]
    if kind == "LOCAL":
        return triple_map(*[x[mask] for x in d["z"]])
    if kind == "ORBIT_ID":
        u = [u for u, k in zip(d["units"], mask) if k]
        oh = [onehot(np.array([x[s] for x in u]), 5) for s in range(3)]
        return triple_map(*oh)
    oh = [onehot(x[mask], d["n_primaries"]) for x in d["pid"]]
    return triple_map(*oh)

def main() -> int:
    t0 = time.time(); OUT.mkdir(parents=True, exist_ok=True); log = []
    def p(m): print(m, flush=True); log.append(m)
    data, tgt, res = {}, {}, {}
    for s in SIDES: data[s], tgt[s], res[s] = build(s)
    ok = all(tgt["left"][(a, b, c)] == tgt["right"][(THETA[a], THETA[b], THETA[c])]
             for a, b, c in itertools.product(range(5), repeat=3))
    import collections
    counts = collections.Counter(tgt["left"].values())
    w("target_audit.json", {
        "semantic_triples": 125, "theta": THETA,
        "theta_relation_holds_on_all_125": ok,
        "distinct_values": sorted(counts), "value_counts": dict(counts),
        "nonzero": sum(v for k, v in counts.items() if k),
        "sparsity_zero_fraction": counts[0] / 125,
        "max_verlinde_rounding_residual": max(res.values()),
        "ground_truth": "exact integers"})
    p(f"A: Theta relation on all 125 = {ok}; values {dict(counts)}; residual {max(res.values()):.1e}")
    w("triple_dataset_audit.json", {
        "left_examples": len(data["left"]["full_local"]["units"]),
        "right_examples": len(data["right"]["full_local"]["units"]),
        "expected": {"left": 125*27, "right": 125*64},
        "matches": (len(data["left"]["full_local"]["units"]) == 3375
                    and len(data["right"]["full_local"]["units"]) == 8000),
        "mean_predictor_mae_left": float(np.mean(np.abs(
            data["left"]["full_local"]["y"] - data["left"]["full_local"]["y"].mean()))),
        "split_unit": "semantic triple only"})
    splits = make_splits()

    # ---- C. learnability gate ----
    orows = []
    for feat in FEATURES:
        for seed in SPLIT_SEEDS:
            for frac in FRACTIONS:
                sp = splits[f"seed{seed}_frac{frac}"]
                tr, te = set(sp["train"]), set(sp["test"])
                for side in SIDES:
                    d = data[side][feat]
                    mtr = np.array([u in tr for u in d["units"]])
                    mte = np.array([u in te for u in d["units"]])
                    for kind in ("ORBIT_ID", "PRIMARY_ID", "LOCAL"):
                        xtr = baseline_inputs(kind, data, side, feat, mtr)
                        mu, sd = xtr.mean(0), xtr.std(0) + 1e-12
                        wt = ridge((xtr - mu)/sd, d["y"][mtr])
                        xte = (baseline_inputs(kind, data, side, feat, mte) - mu)/sd
                        pred = ridge_pred(wt, xte)
                        orows.append({"model": "ridge", "kind": kind, "feature": feat,
                                      "side": side, "split_seed": seed, "fraction": frac,
                                      **metrics(pred, d["y"][mte])})
                    base = d["y"][mtr].mean()
                    orows.append({"model": "mean", "kind": "CONSTANT", "feature": feat,
                                  "side": side, "split_seed": seed, "fraction": frac,
                                  **metrics(np.full(mte.sum(), base), d["y"][mte])})
    dims = {s: data[s]["full_local"]["z"][0].shape[1] for s in SIDES}
    for seed in SPLIT_SEEDS:
        for frac in FRACTIONS:
            sp = splits[f"seed{seed}_frac{frac}"]
            for init in INIT_SEEDS:
                m = train("IND_L", data, set(sp["train"]), dims, 1000*seed+init, "full_local")
                r = evaluate(m, data, set(sp["test"]), "left", "full_local")
                orows.append({"model": "mlp", "kind": "LOCAL", "feature": "full_local",
                              "side": "left", "split_seed": seed, "fraction": frac, **r})
    with (OUT/"oracle_results.csv").open("w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=sorted({k for r in orows for k in r}))
        wr.writeheader(); wr.writerows(orows)
    def agg(**f):
        v = [r["mae"] for r in orows if all(r.get(k) == vv for k, vv in f.items())]
        a = np.array(v)
        return {"mean": float(a.mean()), "ci95": float(1.96*a.std(ddof=1)/np.sqrt(a.size)),
                "n": int(a.size)} if a.size > 1 else {"mean": float(a.mean()), "ci95": None, "n": int(a.size)}
    const = agg(kind="CONSTANT", side="left")
    local_r = agg(kind="LOCAL", side="left", model="ridge")
    local_m = agg(kind="LOCAL", side="left", model="mlp")
    orbit = agg(kind="ORBIT_ID", side="left", model="ridge")
    prim = agg(kind="PRIMARY_ID", side="left", model="ridge")
    best_local = min(local_r["mean"], local_m["mean"])
    learnable = best_local + 0.02 < const["mean"] - (const["ci95"] or 0)
    gate = "LOCAL_TASK_LEARNABLE" if learnable else "LOCAL_TASK_NOT_LEARNABLE"
    w("local_results.csv", {}) if False else None
    with (OUT/"local_results.csv").open("w", newline="") as fh:
        rowsl = [r for r in orows if r["kind"] in ("LOCAL", "CONSTANT")]
        wr = csv.DictWriter(fh, fieldnames=sorted({k for r in rowsl for k in r}))
        wr.writeheader(); wr.writerows(rowsl)
    p(f"C: CONSTANT {const['mean']:.4f} | ORBIT_ID {orbit['mean']:.4f} | "
      f"PRIMARY_ID {prim['mean']:.4f} | LOCAL ridge {local_r['mean']:.4f} "
      f"mlp {local_m['mean']:.4f} -> {gate}")
    w("_gate.json", {"gate": gate, "CONSTANT": const, "ORBIT_ID": orbit,
                     "PRIMARY_ID": prim, "LOCAL_ridge": local_r, "LOCAL_mlp": local_m,
                     "rule": "LOCAL must beat CONSTANT by >0.02 MAE below its lower CI",
                     "log": log, "runtime": round(time.time()-t0, 2)})
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
