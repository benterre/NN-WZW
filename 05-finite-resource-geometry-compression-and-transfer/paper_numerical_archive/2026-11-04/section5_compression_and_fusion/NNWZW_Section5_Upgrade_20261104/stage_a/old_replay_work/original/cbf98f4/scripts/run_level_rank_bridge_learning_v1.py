#!/usr/bin/env python3
"""Certified level-rank bridge learning on SU(3)_4 <-> SU(4)_3."""
from __future__ import annotations
import csv, hashlib, json, subprocess, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
# Backend location is resolved, never hard-coded: $NNWZW_EXPERIMENTS,
# then a sibling nnwzw_experiments tree.  See nnwzw/levelrank/backend.py.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from nnwzw.levelrank.backend import experiments_root as _resolve_backend
EXP = _resolve_backend()
for p in (ROOT, EXP.parent, EXP, EXP / "experiments"): sys.path.insert(0, str(p))
from nnwzw.bridge.learning import (BridgeMLP, component_mae, exact_vector_accuracy,
                                   pair_features, relative_l1, ridge_fit,
                                   ridge_predict, support_accuracy)
import run_sun_cominimal_level_rank_closure as BACKEND

SRC = ROOT / "campaigns" / "level_rank_learning_interface_v1"
OUT = ROOT / "campaigns" / "level_rank_bridge_learning_v1"
SIDES = {"left": (3, 4), "right": (4, 3)}
FEATURE_SETS = ["minimal_local", "full_local"]
FRACTIONS = [20, 40, 60, 80, 100]
SPLIT_SEEDS = [0, 1, 2, 3, 4]
INIT_SEEDS = [0, 1, 2, 3, 4]
RIDGE_ALPHA = 1.0
EPOCHS, LR, CONSISTENCY_W, BRIDGE_W = 400, 0.03, 0.3, 0.3

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def git(*a):
    try: return subprocess.run(["git",*a],cwd=ROOT,capture_output=True,text=True,check=True).stdout.strip()
    except Exception: return "unavailable"
def w(n,p): (OUT/n).write_text(json.dumps(p,indent=2,default=str)+"\n")

# ---------- data ----------
def exact_targets(n, k):
    d = BACKEND._load_theory(n, k)
    orbits = len(d.orbits)
    out, maxres = {}, 0.0
    for a in range(orbits):
        for b in range(orbits):
            raw = [BACKEND._orbit_multiplicity(d.fusion, d.orbits, a, b, c) for c in range(orbits)]
            rounded = [int(round(x)) for x in raw]
            maxres = max(maxres, max(abs(x - r) for x, r in zip(raw, rounded)))
            out[(a, b)] = rounded
    return out, d, maxres

def build_side(side):
    n, k = SIDES[side]
    targets, theory, res = exact_targets(n, k)
    feats = np.load(SRC / f"{side}_features.npz")
    schema = json.loads((SRC / "feature_schema.json").read_text())
    rows = schema["rows"][side]
    orbit_of = {int(i): int(o) for i, o in
                json.loads((SRC / "semantic_targets.json").read_text())["orbit_id"][side].items()}
    reps = {}
    for r in rows: reps.setdefault(orbit_of[r["index"]], []).append(r["index"])
    data = {}
    for name in FEATURE_SETS:
        matrix = feats[name]
        units, xa, xb, y = [], [], [], []
        for (a, b), target in targets.items():
            for i in reps[a]:
                for j in reps[b]:
                    units.append((a, b)); xa.append(matrix[i]); xb.append(matrix[j]); y.append(target)
        data[name] = {"units": units, "xa": np.array(xa, float),
                      "xb": np.array(xb, float), "y": np.array(y, float)}
    return data, targets, reps, res

# ---------- MLP training ----------
def forward_all(model, xa, xb, side):
    za, zb = model.encode(xa, side), model.encode(xb, side)
    p = pair_features(za, zb, model.symmetric)
    h = np.tanh(p @ model.params["W2"] + model.params["b2"])
    return za, zb, p, h, h @ model.params["W3"] + model.params["b3"]

def backward(model, xa, xb, side, dout, grads, za, zb, p, h):
    grads["W3"] += h.T @ dout; grads["b3"] += dout.sum(0)
    dh = (dout @ model.params["W3"].T) * (1 - h ** 2)
    grads["W2"] += p.T @ dh; grads["b2"] += dh.sum(0)
    dp = dh @ model.params["W2"].T
    if model.symmetric:
        m = za.shape[1]
        d1, d2, d3 = dp[:, :m], dp[:, m:2*m], dp[:, 2*m:]
        dza = d1 + d2 * zb + d3 * np.sign(za - zb)
        dzb = d1 + d2 * za - d3 * np.sign(za - zb)
    else:
        m = za.shape[1]; dza, dzb = dp[:, :m], dp[:, m:]
    for z, dz, x in ((za, dza, xa), (zb, dzb, xb)):
        dpre = dz * (1 - z ** 2)
        grads[f"W1_{side}"] += x.T @ dpre; grads[f"b1_{side}"] += dpre.sum(0)

def unit_means(pred, units, keys):
    idx = {u: [] for u in keys}
    for i, u in enumerate(units): idx.setdefault(u, []).append(i)
    return np.array([pred[idx[u]].mean(0) if idx.get(u) else np.zeros(5) for u in keys]), idx

# The certified orbit bijection is NOT the identity: Theta = (0,1,3,2,4).
# f_L(u)_c = f_R(Theta u)_{Theta c}, so the bridge needs both the unit
# correspondence and the component permutation Q[c, Theta c] = 1.
def certified_theta():
    b = json.loads((SRC / "bridge_map.json").read_text())["orbit_map_left_to_right"]
    theta = {int(k): int(v) for k, v in b.items()}
    q = np.zeros((5, 5))
    for c, tc in theta.items(): q[c, tc] = 1.0
    return theta, q


def train_mlp(regime, sets, train_units, dims, seed, feature):
    model = BridgeMLP(dims, seed, symmetric=True,
                      adapter="learned" if regime == "GEN_DUAL" else "none")
    state = {k: (np.zeros_like(v), np.zeros_like(v)) for k, v in model.params.items()}
    use = ["left"] if regime in ("IND_L", "QUOT_L") else (
        ["right"] if regime == "IND_R" else ["left", "right"])
    masks = {}
    for s in use:
        d = sets[s][feature]
        masks[s] = np.array([u in train_units for u in d["units"]])
    for epoch in range(EPOCHS):
        grads = {k: np.zeros_like(v) for k, v in model.params.items()}
        loss = 0.0
        cache = {}
        for s in use:
            d = sets[s][feature]; m = masks[s]
            xa, xb, y = d["xa"][m], d["xb"][m], d["y"][m]
            if not len(xa): continue
            za, zb, p, h, out = forward_all(model, xa, xb, s)
            resid = out - y
            loss += float(np.mean(resid ** 2))
            backward(model, xa, xb, s, 2 * resid / len(xa), grads, za, zb, p, h)
            cache[s] = (out, [u for u, keep in zip(d["units"], m) if keep], xa, xb, za, zb, p, h)
        if regime == "QUOT_L" and "left" in cache:
            out, units, xa, xb, za, zb, p, h = cache["left"]
            means, idx = unit_means(out, units, sorted(set(units)))
            lookup = {u: means[i] for i, u in enumerate(sorted(set(units)))}
            dev = out - np.array([lookup[u] for u in units])
            loss += CONSISTENCY_W * float(np.mean(dev ** 2))
            backward(model, xa, xb, "left", CONSISTENCY_W * 2 * dev / len(out),
                     grads, za, zb, p, h)
        if regime in ("GEN_DUAL", "EXACT_DUAL") and len(cache) == 2:
            theta, qmat = certified_theta()
            keys = sorted(train_units)
            rkeys = [(theta[a], theta[b]) for a, b in keys]
            ml, il = unit_means(cache["left"][0], cache["left"][1], keys)
            mr, ir = unit_means(cache["right"][0], cache["right"][1], rkeys)
            proj = model.params["P"] if regime == "GEN_DUAL" else qmat
            diff = ml - mr @ proj.T
            loss += BRIDGE_W * float(np.mean(diff ** 2))
            # The bridge term must reach the shared parameters, not just the
            # adapter: without this the two dual regimes collapse onto plain
            # joint training and the bridge is never actually tested.
            base = BRIDGE_W * 2.0 / (len(keys) * 5)
            for s_, sign, mat in (("left", 1.0, None), ("right", -1.0, proj)):
                out_, units_, xa_, xb_, za_, zb_, p_, h_ = cache[s_]
                idx_ = il if s_ == "left" else ir
                unit_keys = keys if s_ == "left" else rkeys
                dout_ = np.zeros_like(out_)
                for row, u in enumerate(unit_keys):
                    members = idx_.get(u, [])
                    if not members:
                        continue
                    contrib = diff[row] if mat is None else diff[row] @ mat
                    dout_[members] += sign * base * contrib / len(members)
                backward(model, xa_, xb_, s_, dout_, grads, za_, zb_, p_, h_)
            if regime == "GEN_DUAL":
                grads["P"] += BRIDGE_W * (-2 / (len(keys) * 5)) * diff.T @ mr
        for k in model.params:
            g = grads[k]
            m_, v_ = state[k]
            m_ = 0.9 * m_ + 0.1 * g
            v_ = 0.999 * v_ + 0.001 * g ** 2
            state[k] = (m_, v_)
            bias1 = 1 - 0.9 ** (epoch + 1); bias2 = 1 - 0.999 ** (epoch + 1)
            model.params[k] -= LR * (m_ / bias1) / (np.sqrt(v_ / bias2) + 1e-8)
    return model

def evaluate(model, sets, units, side, feature):
    d = sets[side][feature]
    mask = np.array([u in units for u in d["units"]])
    if not mask.any(): return None
    xa, xb, y = d["xa"][mask], d["xb"][mask], d["y"][mask]
    pred = model.forward(xa, xb, side)
    ul = [u for u, keep in zip(d["units"], mask) if keep]
    means, idx = unit_means(pred, ul, sorted(set(ul)))
    variance = float(np.mean([pred[idx[u]].var(0).mean() for u in sorted(set(ul))]))
    swapped = model.forward(xb, xa, side)
    return {"exact": exact_vector_accuracy(pred, y), "mae": component_mae(pred, y),
            "rel_l1": relative_l1(pred, y), "support": support_accuracy(pred, y),
            "rep_variance": variance,
            "commutativity_residual": float(np.mean(np.abs(pred - swapped)))}

def main() -> int:
    t0 = time.time(); OUT.mkdir(parents=True, exist_ok=True); log = []
    def p(m): print(m, flush=True); log.append(m)

    sets, targets, reps, residuals = {}, {}, {}, {}
    for side in SIDES:
        sets[side], targets[side], reps[side], residuals[side] = build_side(side)
    splits = json.loads((SRC / "splits.json").read_text())
    bridge = json.loads((SRC / "bridge_map.json").read_text())

    # ---- A. target audit ----
    audit = {}
    for side in SIDES:
        exact = {f"{a},{b}": v for (a, b), v in targets[side].items()}
        vectors = [tuple(v) for v in exact.values()]
        norm = [tuple(round(x / sum(v), 12) for x in v) if sum(v) else tuple(v) for v in vectors]
        flat = [x for v in vectors for x in v]
        audit[side] = {
            "ordered_pairs": len(vectors),
            "distinct_exact_vectors": len(set(vectors)),
            "value_range": [min(flat), max(flat)],
            "row_sums": sorted(set(sum(v) for v in vectors)),
            "sparsity_mean_nonzero": float(np.mean([sum(1 for x in v if x) for v in vectors])),
            "one_hot": all(sum(v) == 1 and max(v) == 1 for v in vectors),
            "distinct_after_l1_normalisation": len(set(norm)),
            "normalisation_collisions": len(set(vectors)) - len(set(norm)),
            "rounding_residual": residuals[side],
            "exact_vectors": exact}
    audit["primary_target"] = "unnormalised exact integer vector"
    audit["why"] = ("L1 normalisation is injective here (0 collisions), but the "
                    "unnormalised vector carries the row sum as well, which ranges "
                    "over {1,2,3,4,6}; it is therefore the primary target.")
    audit["not_classification"] = ("targets are not one-hot, so this is multi-output "
                                   "regression and never five-class classification")
    audit["left_and_right_target_sets_identical"] = (
        sorted(map(tuple, targets["left"].values())) == sorted(map(tuple, targets["right"].values())))
    w("target_audit.json", audit)
    p(f"A: {audit['left']['distinct_exact_vectors']} distinct exact vectors, "
      f"one-hot={audit['left']['one_hot']}, collisions={audit['left']['normalisation_collisions']}")

    # ---- B. pair datasets ----
    ds = {"expected_local_pairs": {"left": 9, "right": 16}, "sides": {}}
    for side in SIDES:
        d = sets[side][FEATURE_SETS[0]]
        counts = {}
        for u in d["units"]: counts[u] = counts.get(u, 0) + 1
        ds["sides"][side] = {"examples": len(d["units"]), "semantic_units": len(counts),
                             "local_pairs_per_unit": sorted(set(counts.values())),
                             "feature_dims": {n: sets[side][n]["xa"].shape[1] for n in FEATURE_SETS}}
    ds["matches_expected"] = (ds["sides"]["left"]["local_pairs_per_unit"] == [9]
                              and ds["sides"]["right"]["local_pairs_per_unit"] == [16])
    ds["standardisation"] = "fit on training rows only, per split, per side, per feature set"
    w("pair_dataset_audit.json", ds)
    p(f"B: left {ds['sides']['left']['examples']} examples, right "
      f"{ds['sides']['right']['examples']}; per-unit {ds['sides']['left']['local_pairs_per_unit']}"
      f"/{ds['sides']['right']['local_pairs_per_unit']}")

    # ---- C/D/F. sweep ----
    ridge_rows, mlp_rows, struct_rows = [], [], []
    for feature in FEATURE_SETS:
        dims = {s: sets[s][feature]["xa"].shape[1] for s in SIDES}
        for seed in SPLIT_SEEDS:
            for frac in FRACTIONS:
                key = f"seed{seed}_frac{frac}"
                sp = splits["assignments"][key]
                train_units = {tuple(x) for x in sp["train_pairs"]}
                test_units = {tuple(x) for x in sp["test_pairs"]}
                evalset = test_units if test_units else train_units
                regime_eval = "train_reconstruction" if not test_units else "held_out"
                # ridge, per side, standardised on train only
                for side in SIDES:
                    d = sets[side][feature]
                    m = np.array([u in train_units for u in d["units"]])
                    xtr = pair_features(d["xa"][m], d["xb"][m])
                    mu, sd = xtr.mean(0), xtr.std(0) + 1e-12
                    weights = ridge_fit((xtr - mu) / sd, d["y"][m], RIDGE_ALPHA)
                    me = np.array([u in evalset for u in d["units"]])
                    xev = (pair_features(d["xa"][me], d["xb"][me]) - mu) / sd
                    pred, y = ridge_predict(weights, xev), d["y"][me]
                    ridge_rows.append({"feature": feature, "side": side, "split_seed": seed,
                                       "fraction": frac, "eval": regime_eval,
                                       "exact": exact_vector_accuracy(pred, y),
                                       "mae": component_mae(pred, y),
                                       "rel_l1": relative_l1(pred, y),
                                       "support": support_accuracy(pred, y)})
                for regime in ("IND_L", "IND_R", "QUOT_L", "GEN_DUAL", "EXACT_DUAL"):
                    for init in INIT_SEEDS:
                        model = train_mlp(regime, sets, train_units, dims,
                                          1000 * seed + init, feature)
                        for side in (("right",) if regime == "IND_R" else ("left", "right")):
                            r = evaluate(model, sets, evalset, side, feature)
                            if r is None: continue
                            mlp_rows.append({"feature": feature, "regime": regime,
                                             "eval_side": side, "split_seed": seed,
                                             "init_seed": init, "fraction": frac,
                                             "eval": regime_eval, **r})
                            if side == "left":
                                struct_rows.append({"feature": feature, "regime": regime,
                                                    "split_seed": seed, "init_seed": init,
                                                    "fraction": frac,
                                                    "commutativity_residual": r["commutativity_residual"],
                                                    "rep_variance": r["rep_variance"]})
        p(f"  swept {feature}")

    for name, rows in (("ridge_results.csv", ridge_rows), ("mlp_results.csv", mlp_rows),
                       ("structural_metrics.csv", struct_rows)):
        with (OUT / name).open("w", newline="") as fh:
            wr = csv.DictWriter(fh, fieldnames=list(rows[0])); wr.writeheader(); wr.writerows(rows)
    p(f"C/D/F: {len(ridge_rows)} ridge rows, {len(mlp_rows)} mlp rows")
    w("_rows.json", {"ridge": ridge_rows, "mlp": mlp_rows, "struct": struct_rows,
                     "bridge": bridge, "log": log, "runtime": round(time.time()-t0, 2)})
    p(f"sweep done ({round(time.time()-t0,1)}s)")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
