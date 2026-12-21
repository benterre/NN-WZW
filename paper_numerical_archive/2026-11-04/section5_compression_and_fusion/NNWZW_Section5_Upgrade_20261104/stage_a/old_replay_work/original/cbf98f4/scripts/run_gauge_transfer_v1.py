#!/usr/bin/env python3
"""Gauge-randomized certified alignment transfer.

Independently relabels the semantic sectors on the two sides of every certified
level-rank pair and re-runs the alignment experiment in the randomized gauge.
The certified bridge must transform covariantly and stay exact at zero target
calibration; every generic method must infer the relabelled correspondence from
semantic calibration data.  No new duality claim.

DEPRECATED ENTRY POINT -- use ``scripts/run_level_rank_gauge_transfer.py`` instead.

Retained as the frozen campaign driver: the canonical runner imports it and
the published results were produced by it.  It is no longer the
collaborator-facing interface and has no argument parsing.
"""
from __future__ import annotations
import csv, hashlib, itertools, json, math, random, sys, time
from fractions import Fraction
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
for p in (ROOT, ROOT / "scripts"):
    sys.path.insert(0, str(p))
import run_level_rank_alignment_atlas_v1 as A

OUT = ROOT / "campaigns" / "level_rank_gauge_transfer_v1"
ATLAS = ROOT / "campaigns" / "level_rank_alignment_atlas_v1"
PAIRS = A.PAIRS
EFFECT = 0.02                    # predeclared practical MAE threshold
GAUGE_SEED = 20260809
Q5_TRIALS = 200                  # deterministic independent trials when Q! is large
FULL_ENUM_LIMIT = 1296           # enumerate all (sigma_L, sigma_R) below this
NEURAL_GAUGE_TRIALS = 40         # gauges carried into the ridge stage
RANDOM_MIN_DRAWS = 2000          # pooled random calibration draws per budget
RANDOM_MIN_REPEATS = 25
RIDGE_SEEDS = [0, 1, 2, 3, 4]
RIDGE_FRACTIONS = [40, 60, 80, 100]


def w(name, payload): (OUT / name).write_text(json.dumps(payload, indent=2, default=str) + "\n")
def comp(p, q): return tuple(p[q[i]] for i in range(len(q)))       # p o q
def inv(p): return tuple(p.index(i) for i in range(len(p)))
def canon(pi, aut): return min(comp(s, pi) for s in aut)


# --------------------------------------------------------------------------
# exact hitting-set machinery (numpy; exhaustive rejection below the witness)
# --------------------------------------------------------------------------

def greedy_cols(D):
    n, T = D.shape
    rem = np.ones(n, bool); cols = []
    while rem.any():
        counts = D[rem].sum(0)
        j = int(np.argmax(counts))
        if counts[j] == 0:
            raise RuntimeError("disagreement sets do not cover")
        cols.append(j); rem = rem & ~D[:, j]
    return cols


def min_hit(D, witness):
    """Exact minimum hitting set.

    ``witness`` is any valid cover (greedy).  Every strictly smaller size is
    enumerated exhaustively and rejected, so the returned value is certified,
    not merely an upper bound.
    """
    n, T = D.shape
    rejected = {}
    if n == 0:
        return 0, [], rejected
    ub = len(witness)
    for m in range(1, ub):
        if m == 1:
            hit = D.all(0)
            if hit.any():
                return 1, [int(np.argmax(hit))], rejected
            rejected[1] = T
        elif m == 2:
            for i in range(T):
                rest = ~D[:, i]
                if not rest.any():
                    return 1, [i], rejected
                ok = D[rest].all(0)
                if ok.any():
                    return 2, [i, int(np.argmax(ok))], rejected
            rejected[2] = T * (T - 1) // 2
        elif m == 3:
            for i in range(T):
                r1 = ~D[:, i]
                if not r1.any():
                    return 1, [i], rejected
                s1 = D[r1]
                for j in range(i + 1, T):
                    r2 = ~s1[:, j]
                    if not r2.any():
                        return 2, [i, j], rejected
                    ok = s1[r2].all(0)
                    if ok.any():
                        return 3, [i, j, int(np.argmax(ok))], rejected
            rejected[3] = math.comb(T, 3)
        else:
            raise RuntimeError(f"witness of size {ub} exceeds the exhaustive cap")
    return ub, list(witness), rejected


# --------------------------------------------------------------------------
# per-pair frozen data, recomputed from the backend
# --------------------------------------------------------------------------

def load_pair(label, L, R):
    import run_sun_cominimal_level_rank_closure as BACKEND
    l, r = BACKEND._load_theory(*L), BACKEND._load_theory(*R)
    MLf, resid_L = A.exact_tensor(l)
    MRf, resid_R = A.exact_tensor(r)
    Q = len(l.orbits)
    assert Q == len(r.orbits)
    assert all(v.denominator == 1 for v in list(MLf.values()) + list(MRf.values()))
    TRI = sorted(itertools.product(range(Q), repeat=3))
    ML = np.zeros((Q, Q, Q), np.int64); MR = np.zeros((Q, Q, Q), np.int64)
    for t in TRI:
        ML[t] = int(MLf[t]); MR[t] = int(MRf[t])
    theta = A.derive_theta(l, r, R)
    assert np.array_equal(ML, MR[np.ix_(theta, theta, theta)])
    return dict(label=label, L=L, R=R, Q=Q, TRI=TRI, ML=ML, MR=MR, theta=theta,
                left=l, right=r, MLf=MLf, MRf=MRf,
                max_rounding_residual=max(resid_L, resid_R))


def analyse(ML, MR, Q):
    """Automorphisms, alignment classes, distortion and calibration structure of
    one (possibly relabelled) tensor pair.  Computed from scratch every time."""
    perms = list(itertools.permutations(range(Q)))
    autL = [p for p in perms if np.array_equal(ML[np.ix_(p, p, p)], ML)]
    autR = [p for p in perms if np.array_equal(MR[np.ix_(p, p, p)], MR)]
    keys = sorted({canon(pi, autR) for pi in perms})
    cls = {}
    T = Q ** 3
    for k in keys:
        d = (ML - MR[np.ix_(k, k, k)]).reshape(-1)
        cls[k] = {"d0": Fraction(int((d != 0).sum()), T),
                  "d1": Fraction(int(np.abs(d).sum()), T),
                  "d2sq": Fraction(int((d * d).sum()), T),
                  "mask": (d != 0)}
    wrong = sorted((k for k in keys if cls[k]["d1"] != 0),
                   key=lambda k: (cls[k]["d1"], cls[k]["d0"], k))
    D = np.array([cls[k]["mask"] for k in wrong], bool) if wrong else np.zeros((0, T), bool)
    g = greedy_cols(D) if wrong else []
    m_star, cal, rejected = min_hit(D, g)
    return {"autL": autL, "autR": autR, "keys": keys, "classes": cls, "wrong": wrong,
            "B": len(keys), "H": math.log2(len(keys)), "D": D, "greedy": g,
            "m_star": m_star, "cal": cal, "rejected": rejected}


def phase_diagram(an, TRI):
    cls, wrong, D = an["classes"], an["wrong"], an["D"]
    levels = sorted({cls[k]["d1"] for k in wrong})
    out = []
    for i, lo in enumerate([Fraction(0)] + levels):
        hi = levels[i] if i < len(levels) else None
        if hi is None:
            out.append({"eps_lower": lo, "eps_upper": None, "m_eps": 0}); continue
        keep = [j for j, k in enumerate(wrong) if cls[k]["d1"] >= hi]
        sub = D[keep]
        g = greedy_cols(sub) if len(keep) else []
        m, cs, _ = min_hit(sub, g)
        surv = [k for k in an["keys"] if not any(cls[k]["mask"][c] for c in cs)]
        out.append({"eps_lower": lo, "eps_upper": hi, "m_eps": m,
                    "calibration_set": [TRI[c] for c in cs],
                    "worst_surviving_d1": max((cls[k]["d1"] for k in surv), default=Fraction(0))})
    return out


# --------------------------------------------------------------------------
# calibration oracle -- the only channel through which any generic method may
# see target-side semantic values, and it logs every read
# --------------------------------------------------------------------------

class CalibrationOracle:
    def __init__(self, ML, budget):
        self._ML = ML; self.budget = budget; self.reads = []
    def observe(self, t):
        if len(self.reads) >= self.budget:
            raise RuntimeError("calibration budget exceeded")
        self.reads.append(t)
        return int(self._ML[t])


def survivors_from(oracle, MR, keys, cls, cols_tri):
    alive = list(keys)
    for t in cols_tri:
        v = oracle.observe(t)
        alive = [k for k in alive if int(MR[(k[t[0]], k[t[1]], k[t[2]])]) == v]
    return alive


def pick(alive):
    """Deterministic survivor choice: lexicographically smallest class key.
    Never looks at any error, so no target evaluation label can enter."""
    return min(alive)


# --------------------------------------------------------------------------
# gauge ensemble
# --------------------------------------------------------------------------

def gauge_ensemble(Q, seed):
    perms = list(itertools.permutations(range(Q)))
    n = len(perms) ** 2
    if n <= FULL_ENUM_LIMIT:
        trials = [(a, b) for a in perms for b in perms]
        mode = "full_enumeration"
    else:
        rng = random.Random(seed)
        trials = [(perms[rng.randrange(len(perms))], perms[rng.randrange(len(perms))])
                  for _ in range(Q5_TRIALS)]
        mode = "deterministic_random_sample"
    return trials, mode, n


def support_acc(ML, MR, pi):
    a = (ML.reshape(-1) > 0); b = (MR[np.ix_(pi, pi, pi)].reshape(-1) > 0)
    return float((a == b).mean())


def exact_metrics(ML, MR, pi, cls_entry):
    return {"exact_transported_label_accuracy": float(1 - cls_entry["d0"]),
            "pseudo_label_mae": float(cls_entry["d1"]),
            "pseudo_label_rmse": math.sqrt(float(cls_entry["d2sq"])),
            "support_accuracy": support_acc(ML, MR, pi)}


# --------------------------------------------------------------------------
# frozen ridge pipeline, cached per ORIGINAL alignment class
# --------------------------------------------------------------------------

def rows_canonical(orbits, feats, M, Q):
    """Triple rows in an order fixed by the PRIMARY indices, not by the orbit
    labels, so a semantic relabelling permutes labels without reshuffling the
    training rows.  Splits are then identical across gauges as well as methods."""
    units, prim, ys = [], [], []
    for (a, b, c) in sorted(itertools.product(range(Q), repeat=3)):
        for i in orbits[a]:
            for j in orbits[b]:
                for l in orbits[c]:
                    units.append((a, b, c)); prim.append((i, j, l)); ys.append(float(M[(a, b, c)]))
    order = sorted(range(len(prim)), key=lambda x: prim[x])
    units = [units[x] for x in order]
    z = [np.array([feats[prim[x][s]] for x in order], float) for s in range(3)]
    X = np.concatenate([z[0] + z[1] + z[2],
                        z[0] * z[1] + z[0] * z[2] + z[1] * z[2],
                        z[0] * z[1] * z[2]], axis=1)
    return units, X, np.array([ys[x] for x in order], float)


def ridge_cache(pair, an0):
    """Gauge-averaged neural transfer only depends on the induced original
    alignment class, so every class is fitted once and looked up per trial.
    The identity used for the lookup is verified separately in the controls."""
    L, R, Q, TRI = pair["L"], pair["R"], pair["Q"], pair["TRI"]
    fl = A.side_features(*L, pair["left"])
    frr = A.side_features(*R, pair["right"])
    uL, XL, yL = rows_canonical(pair["left"].orbits, fl, pair["MLf"], Q)
    uR, XR, yR = rows_canonical(pair["right"].orbits, frr, pair["MRf"], Q)
    exactL = {t: float(pair["ML"][t]) for t in TRI}
    exactR = {t: float(pair["MR"][t]) for t in TRI}
    # MAE-optimal constant predictor is the median; its score is the MAE it
    # attains, not the median value itself
    medL = float(np.median([exactL[t] for t in TRI]))
    medR = float(np.median([exactR[t] for t in TRI]))
    constL = float(np.mean([abs(medL - exactL[t]) for t in TRI]))
    constR = float(np.mean([abs(medR - exactR[t]) for t in TRI]))
    teach, src = {}, []
    for seed in RIDGE_SEEDS:
        rng = np.random.default_rng(seed)
        for frac in RIDGE_FRACTIONS:
            nR = max(4, int(round(len(XR) * frac / 100)))
            pick_ = rng.choice(len(XR), nR, replace=False)
            wt = A.ridge_fit(XR[pick_], yR[pick_])
            hatR = A.unit_means(A.ridge_pred(wt, XR), uR, TRI)
            teach[(seed, frac)] = (hatR, rng.choice(len(XL), max(4, int(round(len(XL) * frac / 100))),
                                                    replace=False))
            src.append({"seed": seed, "fraction_pct": frac,
                        "source_mae": float(np.mean([abs(hatR[t] - exactR[t]) for t in TRI])),
                        "source_const_mae": constR})
    cache = {}
    for k in an0["keys"]:
        vals = []
        for seed in RIDGE_SEEDS:
            for frac in RIDGE_FRACTIONS:
                hatR, pk = teach[(seed, frac)]
                pl = {t: hatR[(k[t[0]], k[t[1]], k[t[2]])] for t in TRI}
                ypl = np.array([pl[u] for u in uL], float)
                st = A.ridge_fit(XL[pk], ypl[pk])
                mu = A.unit_means(A.ridge_pred(st, XL), uL, TRI)
                vals.append(float(np.mean([abs(mu[t] - exactL[t]) for t in TRI])))
        cache[k] = float(np.mean(vals))
    src_mae = float(np.mean([s["source_mae"] for s in src]))
    return {"cache": cache, "source_mae": src_mae, "source_const_mae": constR,
            "source_beats_const_by": constR - src_mae,
            "learnable": (constR - src_mae) > EFFECT,
            "target_const_mae": constL, "source_rows": src}


def ridge_explicit(pair, sigma_L, sigma_R, pi_s):
    """Run the pipeline in the relabelled coordinates directly, for the control
    that the cached original-class lookup is not an assumption."""
    L, R, Q, TRI = pair["L"], pair["R"], pair["Q"], pair["TRI"]
    sLi, sRi = inv(sigma_L), inv(sigma_R)
    MLs = {t: Fraction(int(pair["ML"][(sLi[t[0]], sLi[t[1]], sLi[t[2]])])) for t in TRI}
    MRs = {t: Fraction(int(pair["MR"][(sRi[t[0]], sRi[t[1]], sRi[t[2]])])) for t in TRI}

    class Relabelled:
        def __init__(self, data, sigma):
            self.orbits = [None] * len(data.orbits)
            for o, orb in enumerate(data.orbits):
                self.orbits[sigma[o]] = orb
    fl = A.side_features(*L, pair["left"]); frr = A.side_features(*R, pair["right"])
    uL, XL, _ = rows_canonical(Relabelled(pair["left"], sigma_L).orbits, fl, MLs, Q)
    uR, XR, yR = rows_canonical(Relabelled(pair["right"], sigma_R).orbits, frr, MRs, Q)
    exactL = {t: float(MLs[t]) for t in TRI}
    vals = []
    for seed in RIDGE_SEEDS:
        rng = np.random.default_rng(seed)
        for frac in RIDGE_FRACTIONS:
            nR = max(4, int(round(len(XR) * frac / 100)))
            pk = rng.choice(len(XR), nR, replace=False)
            hatR = A.unit_means(A.ridge_pred(A.ridge_fit(XR[pk], yR[pk]), XR), uR, TRI)
            pl = {t: hatR[(pi_s[t[0]], pi_s[t[1]], pi_s[t[2]])] for t in TRI}
            ypl = np.array([pl[u] for u in uL], float)
            pk2 = rng.choice(len(XL), max(4, int(round(len(XL) * frac / 100))), replace=False)
            mu = A.unit_means(A.ridge_pred(A.ridge_fit(XL[pk2], ypl[pk2]), XL), uL, TRI)
            vals.append(float(np.mean([abs(mu[t] - exactL[t]) for t in TRI])))
    return float(np.mean(vals))


# --------------------------------------------------------------------------
# driver
# --------------------------------------------------------------------------

def run() -> int:
    t0 = time.time(); OUT.mkdir(parents=True, exist_ok=True)
    atlas_cx = {r["pair"]: r for r in csv.DictReader((ATLAS / "alignment_complexity.csv").open())}
    log = []
    def p(m): print(m, flush=True); log.append(m)

    trials_out, invar_out, exact_rows, calib_rows = {}, {}, [], []
    explicit_out = {}
    neural_rows, dctrl_rows, learn_out, per_pair = [], [], {}, {}

    for label, L, R in PAIRS:
        pair = load_pair(label, L, R)
        Q, TRI, ML, MR, theta = pair["Q"], pair["TRI"], pair["ML"], pair["MR"], pair["theta"]
        an0 = analyse(ML, MR, Q)
        ph0 = phase_diagram(an0, TRI)
        theta_key0 = canon(theta, an0["autR"])
        ax = atlas_cx[label]
        atlas_match = {
            "B": an0["B"] == int(ax["alignment_classes_B"]),
            "m_star": an0["m_star"] == int(ax["m_star"]),
            "aut_order": len(an0["autR"]) == int(ax["aut_order"]),
            "min_wrong_d1": str(an0["classes"][an0["wrong"][0]]["d1"]) == ax["min_wrong_d1"],
            "max_wrong_d1": str(an0["classes"][an0["wrong"][-1]]["d1"]) == ax["max_wrong_d1"],
        }
        assert all(atlas_match.values()), (label, atlas_match)
        ref = {"aut_order": len(an0["autR"]), "B": an0["B"], "H": an0["H"],
               "m_star": an0["m_star"],
               "wrong_d1_multiset": sorted(str(an0["classes"][k]["d1"]) for k in an0["wrong"]),
               "phase": [(str(x["eps_lower"]), x["m_eps"]) for x in ph0]}

        ref_trace = []
        for m in range(0, an0["m_star"] + 1):
            cols = [TRI[c] for c in an0["greedy"][:m]]
            ref_trace.append(len([k for k in an0["keys"]
                                  if all(int(pair["MR"][(k[t[0]], k[t[1]], k[t[2]])])
                                         == int(pair["ML"][t]) for t in cols)]))
        m95 = int(ax["random_95pct_scale"]) if ax["random_95pct_scale"] else an0["m_star"]
        trials, mode, universe = gauge_ensemble(Q, GAUGE_SEED + Q)
        # budgets run past the atlas 95% scale so the crossing is observable
        rand_budgets = [m for m in range(0, m95 + 4) if m <= Q ** 3]
        repeats = max(RANDOM_MIN_REPEATS, -(-RANDOM_MIN_DRAWS // len(trials)))
        rc = ridge_cache(pair, an0)
        learn_out[label] = {
            "source_theory": f"SU({R[0]})_{R[1]}", "source_mae": rc["source_mae"],
            "source_constant_baseline_mae": rc["source_const_mae"],
            "margin": rc["source_beats_const_by"], "threshold": EFFECT,
            "verdict": "LEARNABLE" if rc["learnable"] else "PAIR_NOT_LEARNABLE"}
        p(f"  {label}: {len(trials)} gauges ({mode}, universe {universe}); "
          f"source {rc['source_mae']:.4f} vs const {rc['source_const_mae']:.4f} -> "
          f"{learn_out[label]['verdict']}")

        inv_fail, cov_fail, blind_classes, method_acc = [], [], [], {}
        greedy_traces, oracle_reads, wrong_is_theta, rand_acc = [], [], 0, {}
        neural_gauges = trials[:NEURAL_GAUGE_TRIALS]
        for ti, (sL, sR) in enumerate(trials):
            sLi, sRi = inv(sL), inv(sR)
            MLs = ML[np.ix_(sLi, sLi, sLi)]
            MRs = MR[np.ix_(sRi, sRi, sRi)]
            th_s = comp(sR, comp(theta, sLi))
            # A: covariance, exactly, on every entry
            if not np.array_equal(MLs, MRs[np.ix_(th_s, th_s, th_s)]):
                cov_fail.append(ti)
            if th_s != comp(sR, comp(theta, inv(sL))):
                cov_fail.append(ti)
            an = analyse(MLs, MRs, Q)
            got = {"aut_order": len(an["autR"]), "B": an["B"], "H": an["H"],
                   "m_star": an["m_star"],
                   "wrong_d1_multiset": sorted(str(an["classes"][k]["d1"]) for k in an["wrong"])}
            if Q <= 3 or ti < 25:
                got["phase"] = [(str(x["eps_lower"]), x["m_eps"])
                                for x in phase_diagram(an, TRI)]
            if any(got[k] != ref[k] for k in got):
                inv_fail.append(ti)

            th_key = canon(th_s, an["autR"])
            ident_key = canon(tuple(range(Q)), an["autR"])
            # the original-coordinate class that BLIND_IDENTITY actually picks
            # in this gauge: sigma_R^-1 o id o sigma_L
            blind_classes.append((canon(comp(sRi, sL), an0["autR"]), ident_key == th_key))
            rng = random.Random(GAUGE_SEED * 7 + ti)
            greedy_tri = [TRI[c] for c in an["greedy"]]

            def emit(method, key, m, reads, n_surv=None):
                e = exact_metrics(MLs, MRs, key, an["classes"][key])
                row = {"pair": label, "trial": ti, "method": method, "budget_m": m,
                       "class": str(list(key)), "d0": float(an["classes"][key]["d0"]),
                       "d1": float(an["classes"][key]["d1"]),
                       # two distinct notions, kept apart: the alignment is
                       # *uniquely identified* when calibration leaves one
                       # surviving class (the atlas quantity); the *selected*
                       # class may still be Theta by luck among several
                       "n_surviving_classes": n_surv if n_surv is not None else an["B"],
                       "uniquely_identified": (n_surv == 1) if n_surv is not None else False,
                       "identified_mod_aut": key == th_key,
                       "target_calibration_observations": reads, **e}
                exact_rows.append(row)
                method_acc.setdefault((method, m), []).append(row)
                return row

            emit("CERTIFIED", th_key, 0, 0, n_surv=1)      # supplied, not inferred
            emit("BLIND_IDENTITY", ident_key, 0, 0)
            trace = []
            for m in range(0, an["m_star"] + 1):
                o = CalibrationOracle(MLs, m)
                alive = survivors_from(o, MRs, an["keys"], an["classes"], greedy_tri[:m])
                trace.append(len(alive))
                oracle_reads.append((f"GREEDY_{m}", m, len(o.reads), o.reads == greedy_tri[:m]))
                emit(f"GREEDY_{m}", pick(alive), m, len(o.reads), n_surv=len(alive))
            greedy_traces.append(trace)
            for m in rand_budgets:
                for rep in range(repeats):
                    o = CalibrationOracle(MLs, m)
                    cols = rng.sample(TRI, m)
                    alive = survivors_from(o, MRs, an["keys"], an["classes"], cols)
                    key = pick(alive)
                    rand_acc.setdefault(m, []).append(
                        (key == th_key, float(an["classes"][key]["d1"]),
                         float(1 - an["classes"][key]["d0"]),
                         support_acc(MLs, MRs, key), len(o.reads), len(alive) == 1,
                         len(alive)))
                    if rep == 0:
                        emit(f"RANDOM_{m}", key, m, len(o.reads), n_surv=len(alive))
            wr = rng.choice(an["wrong"])
            if wr == th_key:
                wrong_is_theta += 1
            emit("WRONG_RANDOM", wr, 0, 0)

            if rc["learnable"] and ti < NEURAL_GAUGE_TRIALS:
                sel = {"CERTIFIED": th_key, "BLIND_IDENTITY": ident_key,
                       "GREEDY_0": None, f"GREEDY_{an['m_star']}": None,
                       "WRONG_RANDOM": wr}
                o = CalibrationOracle(MLs, 0)
                sel["GREEDY_0"] = pick(survivors_from(o, MRs, an["keys"], an["classes"], []))
                o = CalibrationOracle(MLs, an["m_star"])
                sel[f"GREEDY_{an['m_star']}"] = pick(survivors_from(
                    o, MRs, an["keys"], an["classes"], greedy_tri))
                for name, key in sel.items():
                    orig = canon(comp(sRi, comp(key, sL)), an0["autR"])
                    neural_rows.append({
                        "pair": label, "trial": ti, "method": name,
                        "class_gauged": str(list(key)), "class_original": str(list(orig)),
                        "d1": float(an["classes"][key]["d1"]),
                        "student_mae": rc["cache"][orig],
                        "target_const_mae": rc["target_const_mae"]})

        # verify the cached-original-class lookup against an explicit run of the
        # whole pipeline in the relabelled coordinates
        explicit = []
        if rc["learnable"]:
            for ti, (sL, sR) in enumerate(trials[:3]):
                sLi, sRi = inv(sL), inv(sR)
                MRs = MR[np.ix_(sRi, sRi, sRi)]
                anx = analyse(ML[np.ix_(sLi, sLi, sLi)], MRs, Q)
                for pi_s in (canon(comp(sR, comp(theta, sLi)), anx["autR"]),
                             canon(tuple(range(Q)), anx["autR"])):
                    orig = canon(comp(sRi, comp(pi_s, sL)), an0["autR"])
                    explicit.append({"trial": ti, "class_gauged": str(list(pi_s)),
                                     "class_original": str(list(orig)),
                                     "explicit": ridge_explicit(pair, sL, sR, pi_s),
                                     "cached": rc["cache"][orig]})
            for e in explicit:
                e["agrees"] = abs(e["explicit"] - e["cached"]) < 1e-9
        explicit_out[label] = {"checked": len(explicit), "rows": explicit,
                               "all_agree": all(e["agrees"] for e in explicit)
                               if explicit else None}

        trials_out[label] = {"mode": mode, "seed": GAUGE_SEED + Q, "universe": universe,
                             "random_calibration_repeats_per_gauge": repeats,
                             "random_budgets": rand_budgets,
                             "n_trials": len(trials),
                             "canonical_gauge_included": (tuple(range(Q)), tuple(range(Q))) in trials,
                             "canonical_gauge_forced": False,
                             "trials": [[list(a), list(b)] for a, b in trials]}
        n = len(trials)
        bk = [k for k, _ in blind_classes]
        blind_counts = {str(list(k)): bk.count(k) for k in an0["keys"]}
        uni = n / an0["B"]
        tv = 0.5 * sum(abs(blind_counts[str(list(k))] - uni) for k in an0["keys"]) / n
        blind_theta_rate = sum(1 for _, isth in blind_classes if isth) / n
        blind_d1 = [float(an0["classes"][k]["d1"]) for k in bk]
        all_d1 = [float(an0["classes"][k]["d1"]) for k in an0["keys"]]
        invar_out[label] = {
            "reference": {k: v for k, v in ref.items() if k != "wrong_d1_multiset"},
            "wrong_d1_multiset_size": len(ref["wrong_d1_multiset"]),
            "covariance_failures": cov_fail, "invariance_failures": inv_fail,
            "phase_recomputed_from_scratch_on": (len(trials) if Q <= 3 else 25),
            "all_gauges_covariant": not cov_fail, "all_invariants_preserved": not inv_fail,
            "blind_identity_induced_original_class_counts": blind_counts,
            "blind_identity_total_variation_from_uniform": tv,
            "blind_identity_expected_count_per_class": uni,
            "blind_identity_is_theta_rate": blind_theta_rate,
            "blind_identity_theta_rate_expected_if_uniform": 1.0 / an0["B"],
            "blind_identity_mean_d1": float(np.mean(blind_d1)),
            "uniform_over_classes_mean_d1": float(np.mean(all_d1)),
            "greedy_survivor_trace_reference": ref_trace,
            "greedy_survivor_trace_constant_over_gauges": all(
                x == ref_trace for x in greedy_traces),
            "wrong_random_hit_theta_count": wrong_is_theta,
            "oracle_reads_within_budget": all(r[2] <= r[1] and r[3] for r in oracle_reads),
            "blind_identity_mean_d1_matches_uniform": abs(
                float(np.mean(blind_d1)) - float(np.mean(all_d1))) < 1e-9
            if mode == "full_enumeration" else abs(
                float(np.mean(blind_d1)) - float(np.mean(all_d1))) < 0.05,
        }
        per_pair[label] = {"Q": Q, "B": an0["B"], "m_star": an0["m_star"], "m95": m95,
                           "rand_pooled": {m: [float(np.mean([a[5] for a in acc])), len(acc),
                                               float(np.mean([a[0] for a in acc]))]
                                           for m, acc in sorted(rand_acc.items())},
                           "an0": an0, "ph0": ph0, "rc": rc, "trials": trials,
                           "theta_key0": theta_key0, "n": n}

        for m, acc in sorted(rand_acc.items()):
            idf = [a[0] for a in acc]
            calib_rows.append({
                "pair": label, "method": "RANDOM_POOLED", "budget_m": m, "n_gauges": len(acc),
                "unique_identification_rate": float(np.mean([a[5] for a in acc])),
                "mean_surviving_classes": float(np.mean([a[6] for a in acc])),
                "mean_d1": float(np.mean([a[1] for a in acc])),
                "mean_exact_accuracy": float(np.mean([a[2] for a in acc])),
                "mean_support_accuracy": float(np.mean([a[3] for a in acc])),
                "identified_rate": float(np.mean(idf)),
                "mean_target_calibration_observations": float(np.mean([a[4] for a in acc]))})
        for (method, m), rows in sorted(method_acc.items()):
            calib_rows.append({
                "pair": label, "method": method, "budget_m": m, "n_gauges": len(rows),
                "mean_d1": float(np.mean([r["d1"] for r in rows])),
                "mean_exact_accuracy": float(np.mean([r["exact_transported_label_accuracy"]
                                                      for r in rows])),
                "mean_support_accuracy": float(np.mean([r["support_accuracy"] for r in rows])),
                "unique_identification_rate": float(np.mean([r["uniquely_identified"]
                                                             for r in rows])),
                "mean_surviving_classes": float(np.mean([r["n_surviving_classes"] for r in rows])),
                "identified_rate": float(np.mean([r["identified_mod_aut"] for r in rows])),
                "mean_target_calibration_observations": float(np.mean(
                    [r["target_calibration_observations"] for r in rows]))})
        p(f"    covariance failures {len(cov_fail)}; invariance failures {len(inv_fail)}; "
          f"blind-identity TV from uniform {tv:.4f}")
    return (per_pair, trials_out, invar_out, exact_rows, calib_rows, neural_rows,
            dctrl_rows, learn_out, explicit_out, log, t0)


def boot_ci(x, seed=11, n=4000):
    x = np.asarray(x, float)
    rng = np.random.default_rng(seed)
    m = np.array([rng.choice(x, len(x), replace=True).mean() for _ in range(n)])
    return float(x.mean()), [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def finalize(per_pair, trials_out, invar_out, exact_rows, calib_rows, neural_rows,
             learn_out, explicit_out, log, t0):
    def cw(name, rows, fields):
        with (OUT / name).open("w", newline="") as fh:
            wr = csv.DictWriter(fh, fields); wr.writeheader(); wr.writerows(rows)

    # ---- I. distortion-controlled comparison (exact d1 bands, cached MAE) ----
    dctrl, bands = [], {}
    for label, _, _ in PAIRS:
        pp = per_pair[label]; an0 = pp["an0"]; rc = pp["rc"]
        wrong = an0["wrong"]
        for k in an0["keys"]:
            dctrl.append({"pair": label, "class": str(list(k)),
                          "is_theta": k == pp["theta_key0"],
                          "d1": float(an0["classes"][k]["d1"]),
                          "d0": float(an0["classes"][k]["d0"]),
                          "student_mae": rc["cache"][k],
                          "learnable_pair": rc["learnable"]})
        if not wrong:
            continue
        sel = {"LOW": wrong[0], "MEDIAN": wrong[len(wrong) // 2], "HIGH": wrong[-1]}
        lv = {}
        for v in sorted({an0["classes"][k]["d1"] for k in wrong}):
            tied = [k for k in wrong if an0["classes"][k]["d1"] == v]
            if len(tied) >= 2:
                lv[str(v)] = {"n_classes": len(tied),
                              "student_mae": [rc["cache"][k] for k in tied],
                              "spread": max(rc["cache"][k] for k in tied)
                                        - min(rc["cache"][k] for k in tied)}
        bands[label] = {
            "learnable_pair": rc["learnable"],
            "bands": {n: {"class": str(list(k)), "d1": float(an0["classes"][k]["d1"]),
                          "student_mae": rc["cache"][k]} for n, k in sel.items()},
            "theta_student_mae": rc["cache"][pp["theta_key0"]],
            "identical_d1_groups": lv,
            "max_spread_at_identical_d1": max((g["spread"] for g in lv.values()), default=0.0),
            "d1_band_ordering_holds": (rc["cache"][sel["LOW"]] <= rc["cache"][sel["MEDIAN"]]
                                       <= rc["cache"][sel["HIGH"]]),
        }

    # ---- H. hypotheses ----
    G1 = {"status": "PASS" if all(v["all_gauges_covariant"] for v in invar_out.values()) else "FAIL",
          "covariance_failures": {k: len(v["covariance_failures"]) for k, v in invar_out.items()},
          "total_gauge_trials": sum(v["n_trials"] for v in trials_out.values()),
          "note": "exact certificate on every Q^3 tensor entry of every trial"}

    g2 = {}
    for label, _, _ in PAIRS:
        v = invar_out[label]
        exact_uniform = trials_out[label]["mode"] == "full_enumeration"
        g2[label] = {"total_variation_from_uniform": v["blind_identity_total_variation_from_uniform"],
                     "blind_is_theta_rate": v["blind_identity_is_theta_rate"],
                     "expected_if_uniform": v["blind_identity_theta_rate_expected_if_uniform"],
                     "blind_mean_d1": v["blind_identity_mean_d1"],
                     "uniform_mean_d1": v["uniform_over_classes_mean_d1"],
                     "matches_uniform": v["blind_identity_mean_d1_matches_uniform"],
                     "exhaustive_gauge_group": exact_uniform}
    G2 = {"status": "PASS" if all(x["matches_uniform"] for x in g2.values()) else "NOT_SUPPORTED",
          "per_pair": g2,
          "mechanism": ("under independent sigma_L, sigma_R the blind-identity alignment is "
                        "sigma_R^-1 sigma_L, which is uniform on S_Q; the ensemble confirms it")}

    g3 = {}
    for label, _, _ in PAIRS:
        rows = [r for r in exact_rows if r["pair"] == label]
        def mean(mname): return float(np.mean([r["pseudo_label_mae"] for r in rows
                                               if r["method"] == mname]))
        g3[label] = {"certified": mean("CERTIFIED"), "blind_identity": mean("BLIND_IDENTITY"),
                     "wrong_random": mean("WRONG_RANDOM"),
                     "certified_calibration_observations": 0}
        g3[label]["beats_blind"] = g3[label]["certified"] < g3[label]["blind_identity"]
        g3[label]["beats_wrong_random"] = g3[label]["certified"] < g3[label]["wrong_random"]
    G3 = {"status": "PASS" if all(x["beats_blind"] and x["beats_wrong_random"]
                                  for x in g3.values()) else "NOT_SUPPORTED",
          "per_pair": g3, "note": "exact semantic-label result, no learner involved"}

    g4 = {}
    for label, _, _ in PAIRS:
        if not per_pair[label]["rc"]["learnable"]:
            g4[label] = {"skipped": "PAIR_NOT_LEARNABLE"}; continue
        rows = [r for r in neural_rows if r["pair"] == label]
        by = {}
        for r in rows:
            by.setdefault(r["method"], {})[r["trial"]] = r["student_mae"]
        cert = by["CERTIFIED"]; blind = by["BLIND_IDENTITY"]
        diff = [blind[t] - cert[t] for t in sorted(cert)]
        m, ci = boot_ci(diff)
        g4[label] = {"n_gauges": len(diff),
                     "certified_mae": float(np.mean(list(cert.values()))),
                     "blind_identity_mae": float(np.mean(list(blind.values()))),
                     "mean_difference": m, "bootstrap_ci95": ci,
                     "threshold": EFFECT, "material": ci[0] >= EFFECT,
                     "other_methods": {k: float(np.mean(list(v.values())))
                                       for k, v in by.items()}}
    live = [v for v in g4.values() if "skipped" not in v]
    G4 = {"status": ("PASS" if live and all(v["material"] for v in live) else "NOT_SUPPORTED"),
          "per_pair": g4,
          "note": "evaluated only on pairs that pass the pair-specific learnability gate"}

    g5 = {}
    for label, _, _ in PAIRS:
        pp = per_pair[label]
        rows = [r for r in calib_rows if r["pair"] == label]
        gm = {r["budget_m"]: r["unique_identification_rate"] for r in rows
              if r["method"].startswith("GREEDY")}
        rp = pp["rand_pooled"]
        rm = {m: v[0] for m, v in rp.items()}          # unique-identification rate
        rsel = {m: v[2] for m, v in rp.items()}        # selected class happened to be Theta
        def lo95(m):
            q, n = rp[m][0], rp[m][1]
            return q - 1.96 * math.sqrt(max(q * (1 - q), 0.0) / n)
        first95 = next((m for m in sorted(rm) if lo95(m) >= 0.95), None)
        arows = {int(r["m"]): r for r in
                 csv.DictReader((ATLAS / "random_calibration_curves.csv").open())
                 if r["pair"] == label}
        atlas_curve = {m: float(r["p_exact_alignment"]) for m, r in arows.items()}
        dev = {m: abs(rm[m] - atlas_curve[m]) for m in rm if m in atlas_curve}
        # two-sample z against the atlas curve, which is itself sampled where it
        # says monte_carlo; Bonferroni-corrected across every point compared
        zs = {}
        for m in dev:
            n1 = rp[m][1]
            n0 = int(arows[m]["samples"]) if arows[m]["mode"] == "monte_carlo" else float("inf")
            pb = (rm[m] * n1 + atlas_curve[m] * (n0 if n0 != float("inf") else n1)) / (
                n1 + (n0 if n0 != float("inf") else n1))
            se = math.sqrt(max(pb * (1 - pb), 1e-9) * (1 / n1 + (0.0 if n0 == float("inf")
                                                                else 1 / n0)))
            zs[m] = dev[m] / se if se > 0 else 0.0
        g5[label] = {"m_star": pp["m_star"], "greedy_identified_rate_at_m_star": gm[pp["m_star"]],
                     "greedy_rate_curve": gm, "random_unique_identification_curve": rm,
                     "random_selected_is_theta_curve": rsel,
                     "random_draws_per_budget": {m: v[1] for m, v in rp.items()},
                     "random_identified_rate_at_m_star": rm.get(pp["m_star"]),
                     "random_first_m_at_95pct": first95, "atlas_95pct_scale": pp["m95"],
                     "max_deviation_from_atlas_curve": max(dev.values()),
                     "max_abs_z_vs_atlas_curve": max(zs.values()),
                     "n_points_compared": len(zs),
                     "reproduces_atlas_curve": None,   # filled in after Bonferroni
                     "greedy_exact_at_m_star": gm[pp["m_star"]] == 1.0,
                     "random_worse_at_m_star": rm[pp["m_star"]] < 1.0,
                     "random_needs_more": (first95 is None or first95 > pp["m_star"])}
    # Bonferroni across every (pair, budget) point compared
    npts = sum(v["n_points_compared"] for v in g5.values())
    from statistics import NormalDist
    zcrit = NormalDist().inv_cdf(1 - 0.05 / (2 * npts))
    for v in g5.values():
        v["z_critical_bonferroni_5pct"] = zcrit
        v["reproduces_atlas_curve"] = v["max_abs_z_vs_atlas_curve"] <= zcrit
    G5 = {"status": "PASS" if all(v["greedy_exact_at_m_star"] and v["random_needs_more"]
                                  and v["random_worse_at_m_star"] and v["reproduces_atlas_curve"]
                                  for v in g5.values()) else "FAIL",
          "curve_comparison": {"n_points": npts, "z_critical_bonferroni_5pct": zcrit,
                               "test": "two-sample z on the unique-identification rate"},
          "per_pair": g5}

    # ---- J. controls ----
    ctrl = {
        "1_transformed_theta_intertwines_every_relabelled_tensor":
            {k: v["all_gauges_covariant"] for k, v in invar_out.items()},
        "2_transformed_theta_equals_sigmaR_theta_sigmaL_inverse":
            {k: not v["covariance_failures"] for k, v in invar_out.items()},
        "3_atlas_invariants_unchanged_under_every_gauge":
            {k: v["all_invariants_preserved"] for k, v in invar_out.items()},
        "4_blind_identity_not_secretly_theta": {
            k: {"coincidence_rate": v["blind_identity_is_theta_rate"],
                "expected_if_uniform": v["blind_identity_theta_rate_expected_if_uniform"],
                "pass": abs(v["blind_identity_is_theta_rate"]
                            - v["blind_identity_theta_rate_expected_if_uniform"]) < 0.05}
            for k, v in invar_out.items()},
        "5_wrong_random_excludes_theta_class":
            {k: v["wrong_random_hit_theta_count"] == 0 for k, v in invar_out.items()},
        "6_calibration_never_reads_target_evaluation_labels": {
            "oracle_reads_within_budget": {k: v["oracle_reads_within_budget"]
                                           for k, v in invar_out.items()},
            "zero_read_methods": sorted({r["method"] for r in exact_rows
                                         if r["target_calibration_observations"] == 0}),
            "certified_reads_zero": all(r["target_calibration_observations"] == 0
                                        for r in exact_rows if r["method"] == "CERTIFIED"),
            "selection_rule": "lexicographically smallest surviving class; no error is consulted"},
        "7_survivor_counts_reproduce_the_atlas_after_relabelling":
            {k: v["greedy_survivor_trace_constant_over_gauges"] for k, v in invar_out.items()},
        "8_exact_transport_agrees_with_tensor_distortion": all(
            abs(r["pseudo_label_mae"] - r["d1"]) < 1e-12
            and abs(r["exact_transported_label_accuracy"] - (1 - r["d0"])) < 1e-12
            for r in exact_rows),
        "9_learnability_gate_is_pair_specific": {
            "verdicts": {k: v["verdict"] for k, v in learn_out.items()},
            "pass": len({v["verdict"] for v in learn_out.values()}) > 1},
        "10_skipped_neural_pairs_present_in_exact_results": {
            "exact_pairs": sorted({r["pair"] for r in exact_rows}),
            "neural_pairs": sorted({r["pair"] for r in neural_rows}),
            "pass": sorted({r["pair"] for r in exact_rows}) == sorted(p for p, _, _ in PAIRS)},
        "11_neural_gauge_lookup_verified_explicitly": {
            "note": "beyond the ten required: the cached original-class lookup used for "
                    "gauge-averaged neural transfer is re-derived by running the whole "
                    "pipeline in relabelled coordinates",
            **{k: v["all_agree"] for k, v in explicit_out.items() if v["all_agree"] is not None},
            "pass": all(v["all_agree"] for v in explicit_out.values()
                        if v["all_agree"] is not None)},
    }
    def ok(x):
        if isinstance(x, bool): return x
        if isinstance(x, dict):
            return all(ok(v) for k, v in x.items()
                       if k in ("pass",) or isinstance(v, (bool, dict)))
        return True
    ctrl["all_controls_pass"] = all(ok(v) for v in ctrl.values())

    # ---- outputs ----
    w("gauge_trials.json", trials_out)
    w("neural_gauge_lookup_check.json", explicit_out)
    w("gauge_invariance.json", invar_out)
    w("pair_learnability.json", {"threshold": EFFECT, "rule":
                                 "frozen architecture-native source task must beat its own "
                                 "task-specific MAE-optimal constant predictor by > 0.02",
                                 "pairs": learn_out})
    cw("exact_transport.csv", exact_rows, list(exact_rows[0].keys()))
    cw("calibration_results.csv", calib_rows, list(calib_rows[0].keys()))
    if neural_rows:
        cw("neural_transfer.csv", neural_rows, list(neural_rows[0].keys()))
    else:
        cw("neural_transfer.csv", [], ["pair", "trial", "method", "class_gauged",
                                       "class_original", "d1", "student_mae", "target_const_mae"])
    cw("distortion_controlled.csv", dctrl, list(dctrl[0].keys()))
    w("hypothesis_tests.json", {"G1_gauge_covariance": G1,
                                "G2_canonical_label_artifact_removed": G2,
                                "G3_zero_calibration_semantic_advantage": G3,
                                "G4_learned_transfer_advantage": G4,
                                "G5_designed_calibration_advantage": G5})
    w("summary.json", {
        "campaign_id": "level_rank_gauge_transfer_v1", "runtime_seconds": time.time() - t0,
        "pairs": {label: {
            "Q": per_pair[label]["Q"], "alignment_classes": per_pair[label]["B"],
            "m_star": per_pair[label]["m_star"], "atlas_95pct_scale": per_pair[label]["m95"],
            "gauges": trials_out[label]["n_trials"], "gauge_mode": trials_out[label]["mode"],
            "gauge_universe": trials_out[label]["universe"],
            "certified_pseudo_mae": G3["per_pair"][label]["certified"],
            "blind_identity_pseudo_mae": G3["per_pair"][label]["blind_identity"],
            "wrong_random_pseudo_mae": G3["per_pair"][label]["wrong_random"],
            "greedy_identified_at_m_star": G5["per_pair"][label]["greedy_identified_rate_at_m_star"],
            "random_first_m_at_95pct": G5["per_pair"][label]["random_first_m_at_95pct"],
            "learnability": learn_out[label]["verdict"],
            "neural": G4["per_pair"][label],
            "distortion_controlled": bands.get(label),
        } for label, _, _ in PAIRS},
        "hypotheses": {"G1": G1["status"], "G2": G2["status"], "G3": G3["status"],
                       "G4": G4["status"], "G5": G5["status"]},
        "controls": ctrl, "no_duality_claimed": True,
        "identity_not_used_as_privileged_baseline": True,
        "progress_log": log})
    w("manifest.json", {
        "campaign_id": "level_rank_gauge_transfer_v1", "base_commit": "1eb521e",
        "atlas_campaign": "campaigns/level_rank_alignment_atlas_v1",
        "gauge_group": "S_Q x S_Q acting independently on the two semantic sectors",
        "gauge_seed": GAUGE_SEED, "full_enumeration_limit": FULL_ENUM_LIMIT,
        "trials_when_sampled": Q5_TRIALS, "neural_gauge_trials": NEURAL_GAUGE_TRIALS,
        "effect_threshold_mae": EFFECT,
        "ridge_settings": {"seeds": RIDGE_SEEDS, "fractions": RIDGE_FRACTIONS,
                           "features": "full_local", "no_mlp": True,
                           "row_order": "by primary index, so gauges do not reshuffle splits"},
        "random_calibration": {"min_pooled_draws_per_budget": RANDOM_MIN_DRAWS,
                               "min_repeats_per_gauge": RANDOM_MIN_REPEATS},
        "identity_is_not_a_privileged_baseline": True})
    return ctrl, {"G1": G1, "G2": G2, "G3": G3, "G4": G4, "G5": G5}, bands


def main() -> int:
    (per_pair, trials_out, invar_out, exact_rows, calib_rows, neural_rows,
     dctrl_rows, learn_out, explicit_out, log, t0) = run()
    ctrl, H, bands = finalize(per_pair, trials_out, invar_out, exact_rows, calib_rows,
                              neural_rows, learn_out, explicit_out, log, t0)
    print(f"  hypotheses: " + ", ".join(f"{k}={v['status']}" for k, v in H.items()), flush=True)
    print(f"  controls all pass: {ctrl['all_controls_pass']}", flush=True)
    print(f"  runtime {time.time()-t0:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
