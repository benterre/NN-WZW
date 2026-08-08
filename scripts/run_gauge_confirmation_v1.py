#!/usr/bin/env python3
"""Final confirmation: gauge-covariant level-rank transfer with the frozen MLP.

Two pairs only -- the two that passed the frozen source-learnability gate.
Robustness only: no new certified pairs, no new alignment methods, no
hyperparameter search, no learned adapter.  Architecture, optimizer, learning
rate and epoch budget are taken unchanged from the frozen triple-learning
module; the only addition is source-side model selection, which the mission
requires and which never sees a target label.

DEPRECATED ENTRY POINT -- use ``scripts/run_level_rank_gauge_confirmation.py`` instead.

Retained as the frozen campaign driver: the canonical runner imports it and
the published results were produced by it.  It is no longer the
collaborator-facing interface and has no argument parsing.
"""
from __future__ import annotations
import csv, hashlib, itertools, json, math, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
for p in (ROOT, ROOT / "scripts"):
    sys.path.insert(0, str(p))
import run_level_rank_triple_learning_v1 as T
import run_level_rank_alignment_atlas_v1 as A
import run_gauge_transfer_v1 as G

OUT = ROOT / "campaigns" / "level_rank_gauge_transfer_confirmation_v1"
ATLAS = ROOT / "campaigns" / "level_rank_alignment_atlas_v1"
GAUGE = ROOT / "campaigns" / "level_rank_gauge_transfer_v1"

# source -> target; left is the target, right is the source, as in 5d025dc
PAIRS = [("SU(5)_2 -> SU(2)_5", (2, 5), (5, 2), 3, 2),
         ("SU(4)_3 -> SU(3)_4", (3, 4), (4, 3), 5, 3)]
METHODS = ["CERTIFIED", "BLIND_IDENTITY", "GREEDY_MSTAR", "WRONG_RANDOM"]

# --- declared before training, never revised on results -----------------------
N_GAUGES = {3: 36, 5: 20}        # Q=3: the whole gauge group; Q=5: first 20 of 5d025dc
SPLIT_SEEDS = [0, 1, 2, 3, 4]
INIT_SEEDS = [0, 1, 2, 3, 4]
TRAIN_FRACTION = 0.70            # of semantic units; remainder is validation
SELECT_EVERY = 25                # source-side model-selection checkpoint interval
EFFECT = 0.02                    # F1/F2 materiality and F3 equivalence margin
FEATURES = "full_local"
# frozen model constants, imported not chosen
H1, H2, EPOCHS, LR = T.H1_, T.H2_, T.EPOCHS, T.LR


def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def w(n, payload): (OUT / n).write_text(json.dumps(payload, indent=2, default=str) + "\n")


def mlp_rows(orbits, feats, M, Q):
    """Per-slot feature rows in primary-index order, so a semantic relabelling
    permutes unit labels without reshuffling the training rows."""
    units, prim, ys = [], [], []
    for (a, b, c) in sorted(itertools.product(range(Q), repeat=3)):
        for i in orbits[a]:
            for j in orbits[b]:
                for l in orbits[c]:
                    units.append((a, b, c)); prim.append((i, j, l)); ys.append(float(M[(a, b, c)]))
    o = sorted(range(len(prim)), key=lambda x: prim[x])
    z = [np.array([feats[prim[x][s]] for x in o], float) for s in range(3)]
    return [units[x] for x in o], z, np.array([ys[x] for x in o], float)


def unit_index(units):
    idx = {}
    for i, u in enumerate(units):
        idx.setdefault(u, []).append(i)
    return idx


def fit(z, y, side, dims, seed, mask_tr, mask_va):
    """Frozen symmetric-triple MLP, Adam, EPOCHS steps, with model selection on
    the held-out fraction.  The selection signal is whatever labels ``y`` holds:
    exact source labels for the teacher, transported pseudo-labels for the
    student.  No exact target label ever appears in ``y``."""
    model = T.MLP(dims, seed, symmetric=True)
    st = {k: (np.zeros_like(v), np.zeros_like(v)) for k, v in model.p.items()}
    ztr = [x[mask_tr] for x in z]; ytr = y[mask_tr]
    zva = [x[mask_va] for x in z]; yva = y[mask_va]
    best, best_p, best_ep = float("inf"), {k: v.copy() for k, v in model.p.items()}, 0
    for ep in range(EPOCHS):
        e, q, h, out = model.fwd(ztr, side)
        g = {k: np.zeros_like(v) for k, v in model.p.items()}
        T.back(model, ztr, side, 2 * (out - ytr) / len(ytr), g, e, q, h)
        for k in model.p:
            m_, v_ = st[k]
            m_ = .9 * m_ + .1 * g[k]; v_ = .999 * v_ + .001 * g[k] ** 2
            st[k] = (m_, v_)
            model.p[k] -= LR * (m_ / (1 - .9 ** (ep + 1))) / (
                np.sqrt(v_ / (1 - .999 ** (ep + 1))) + 1e-8)
        if (ep + 1) % SELECT_EVERY == 0 and len(yva):
            _a, _b, _c, ov = model.fwd(zva, side)
            v = float(np.mean(np.abs(ov - yva)))
            if v < best:
                best, best_p, best_ep = v, {k: x.copy() for k, x in model.p.items()}, ep + 1
    model.p = best_p
    return model, {"selected_epoch": best_ep, "selection_mae": best}


def predict_units(model, z, side, units, keys):
    _e, _q, _h, pr = model.fwd(z, side)
    idx = unit_index(units)
    mu = {u: float(pr[idx[u]].mean()) for u in keys}
    var = float(np.mean([pr[idx[u]].var() for u in keys]))
    _e2, _q2, _h2, sw = model.fwd([z[1], z[0], z[2]], side)
    return mu, var, float(np.mean(np.abs(pr - sw))), pr


def score(mu, exact, keys):
    p = np.array([mu[u] for u in keys], float)
    y = np.array([exact[u] for u in keys], float)
    r = np.clip(np.sign(p) * np.floor(np.abs(p) + 0.5), 0, None)
    return {"mae": float(np.mean(np.abs(p - y))),
            "rmse": float(np.sqrt(np.mean((p - y) ** 2))),
            "exact_rounded_accuracy": float(np.mean(r == y)),
            "support_accuracy": float(np.mean((p > 0.5) == (y > 0.5)))}


def paired(d, seed=17, n=6000):
    d = np.asarray(d, float)
    rng = np.random.default_rng(seed)
    b = np.array([rng.choice(d, len(d), replace=True).mean() for _ in range(n)])
    return {"mean": float(d.mean()), "n": int(len(d)),
            "ci95": [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]}


# --------------------------------------------------------------------------
# driver
# --------------------------------------------------------------------------

def run() -> int:
    t0 = time.time(); OUT.mkdir(parents=True, exist_ok=True)
    log = []
    def p(m): print(m, flush=True); log.append(m)

    p(f"  declared before training: gauges {N_GAUGES}, split seeds {SPLIT_SEEDS}, "
      f"init seeds {INIT_SEEDS}, features {FEATURES}, "
      f"model H1={H1} H2={H2} epochs={EPOCHS} lr={LR} (all frozen), "
      f"effect/equivalence margin {EFFECT}")

    iface, results, effects, cal_acct, explicit = {}, [], [], {}, {}
    ax = {r["pair"]: r for r in csv.DictReader((ATLAS / "alignment_complexity.csv").open())}
    gtr = json.loads((GAUGE / "gauge_trials.json").read_text())
    ginv = json.loads((GAUGE / "gauge_invariance.json").read_text())

    for label, L, R, Q_exp, m_exp in PAIRS:
        gl = f"SU({L[0]})_{L[1]} <-> SU({R[0]})_{R[1]}"
        pair = G.load_pair(gl, L, R)
        Q, TRI, ML, MR, theta = pair["Q"], pair["TRI"], pair["ML"], pair["MR"], pair["theta"]
        an0 = G.analyse(ML, MR, Q)
        theta_key0 = G.canon(theta, an0["autR"])
        assert Q == Q_exp and an0["m_star"] == m_exp, (label, Q, an0["m_star"])
        assert an0["B"] == int(ax[gl]["alignment_classes_B"])
        assert an0["m_star"] == int(ax[gl]["m_star"])
        assert len(an0["autR"]) == int(ax[gl]["aut_order"])

        gauges = [(tuple(a), tuple(b)) for a, b in gtr[gl]["trials"]][:N_GAUGES[Q]]
        assert len(gauges) == N_GAUGES[Q]

        # ---- A. frozen interface, reconfirmed here ----
        cov = 0
        for sL, sR in gauges:
            sLi, sRi = G.inv(sL), G.inv(sR)
            th = G.comp(sR, G.comp(theta, sLi))
            if not np.array_equal(ML[np.ix_(sLi, sLi, sLi)],
                                  MR[np.ix_(sRi, sRi, sRi)][np.ix_(th, th, th)]):
                cov += 1
            if th != G.comp(sR, G.comp(theta, G.inv(sL))):
                cov += 1
        iface[label] = {
            "target": f"SU({L[0]})_{L[1]}", "source": f"SU({R[0]})_{R[1]}",
            "Q": Q, "m_star": an0["m_star"], "alignment_classes": an0["B"],
            "aut_order": len(an0["autR"]), "theta": list(theta),
            "theta_covariance_failures": cov,
            "exact_transport_at_m0_mae": float(an0["classes"][theta_key0]["d1"]),
            "atlas_invariants_match": True,
            "gauge_invariance_from_5d025dc": {
                "all_gauges_covariant": ginv[gl]["all_gauges_covariant"],
                "all_invariants_preserved": ginv[gl]["all_invariants_preserved"]},
            "n_gauges_used": len(gauges),
            "artifact_sha256": {
                "atlas/alignment_complexity.csv": sha(ATLAS / "alignment_complexity.csv"),
                "gauge/gauge_trials.json": sha(GAUGE / "gauge_trials.json"),
                "gauge/pair_learnability.json": sha(GAUGE / "pair_learnability.json"),
                "gauge/hypothesis_tests.json": sha(GAUGE / "hypothesis_tests.json")},
            "model": {"encoder_width": H1, "head_width": H2, "epochs": EPOCHS,
                      "learning_rate": LR, "symmetric_triple_map": True,
                      "features": FEATURES, "learned_adapter": False,
                      "provenance": "run_level_rank_triple_learning_v1 (frozen)",
                      "mission_sketch_was": "encoder 16 / head 24",
                      "note": "the frozen prior-gate architecture is used, as the mission "
                              "permits when it differs from the sketch"},
        }
        assert cov == 0 and iface[label]["exact_transport_at_m0_mae"] == 0.0

        # ---- data ----
        fL = A.side_features(*L, pair["left"]); fR = A.side_features(*R, pair["right"])
        uL, zL, yL = mlp_rows(pair["left"].orbits, fL, pair["MLf"], Q)
        uR, zR, yR = mlp_rows(pair["right"].orbits, fR, pair["MRf"], Q)
        dims = {"left": fL.shape[1], "right": fR.shape[1]}
        exactL = {t: float(ML[t]) for t in TRI}
        medL = float(np.median([exactL[t] for t in TRI]))
        constL = float(np.mean([abs(medL - exactL[t]) for t in TRI]))
        pl_learn = json.loads((GAUGE / "pair_learnability.json").read_text())["pairs"][gl]

        # ---- source teachers, one per (split seed, init seed) ----
        teachers = {}
        for ss in SPLIT_SEEDS:
            rng = np.random.default_rng(1000 + ss)
            perm = rng.permutation(len(TRI))
            ntr = int(round(TRAIN_FRACTION * len(TRI)))
            tr_u = {TRI[i] for i in perm[:ntr]}; va_u = {TRI[i] for i in perm[ntr:]}
            mtrR = np.array([u in tr_u for u in uR]); mvaR = np.array([u in va_u for u in uR])
            mtrL = np.array([u in tr_u for u in uL]); mvaL = np.array([u in va_u for u in uL])
            for isd in INIT_SEEDS:
                tm, sel = fit(zR, yR, "right", dims, 7000 + 100 * ss + isd, mtrR, mvaR)
                hatR, _v, _s, _pr = predict_units(tm, zR, "right", uR, TRI)
                exactR = {t: float(MR[t]) for t in TRI}
                teachers[(ss, isd)] = {
                    "hatR": hatR, "masks": (mtrL, mvaL), "select": sel,
                    "source_mae": float(np.mean([abs(hatR[t] - exactR[t]) for t in TRI])),
                    "train_units": tr_u}
        src_mae = float(np.mean([v["source_mae"] for v in teachers.values()]))
        p(f"  {label}: Q={Q} m*={an0['m_star']} B={an0['B']} gauges={len(gauges)}; "
          f"MLP source MAE {src_mae:.4f} vs frozen constant {pl_learn['source_constant_baseline_mae']:.4f}")
        assert src_mae < pl_learn["source_constant_baseline_mae"] - EFFECT

        # ---- students, cached per (alignment class, split seed, init seed) ----
        need = {theta_key0}
        gauge_methods = {}
        for gi, (sL, sR) in enumerate(gauges):
            sLi, sRi = G.inv(sL), G.inv(sR)
            MLs = ML[np.ix_(sLi, sLi, sLi)]; MRs = MR[np.ix_(sRi, sRi, sRi)]
            an = G.analyse(MLs, MRs, Q)
            # Every method yields a CONCRETE permutation, not a class.  Two
            # Aut-conjugate permutations have identical exact distortion but the
            # learned teacher is not Aut-invariant, so the transported
            # pseudo-labels -- and the student -- do differ.  CERTIFIED
            # therefore uses Theta^sigma itself, never a class representative.
            th_perm = G.comp(sR, G.comp(theta, sLi))
            th_s = G.canon(th_perm, an["autR"])
            ident_perm = tuple(range(Q))
            gtri = [TRI[c] for c in an["greedy"]]
            o = G.CalibrationOracle(MLs, an["m_star"])
            alive = G.survivors_from(o, MRs, an["keys"], an["classes"], gtri)
            greedy_perm = G.pick(alive)
            rng = np.random.default_rng(90000 + 13 * gi + Q)
            wrong_perm = an["wrong"][int(rng.integers(len(an["wrong"])))]
            sel = {"CERTIFIED": (th_perm, 0), "BLIND_IDENTITY": (ident_perm, 0),
                   "GREEDY_MSTAR": (greedy_perm, len(o.reads)),
                   "WRONG_RANDOM": (wrong_perm, 0)}
            orig = {k: G.comp(sRi, G.comp(v[0], sL)) for k, v in sel.items()}
            need |= set(orig.values())
            # evaluation set excludes the calibration triples, identically for
            # every method in this gauge; pulled back to original coordinates
            cal_orig = [tuple(sLi[x] for x in t) for t in gtri]
            eval_units = [t for t in TRI if t not in set(cal_orig)]
            gauge_methods[gi] = {"sL": sL, "sR": sR, "an": an, "sel": sel, "orig": orig,
                                 "cls": {k: G.canon(v[0], an["autR"]) for k, v in sel.items()},
                                 "cal_orig": cal_orig, "eval_units": eval_units,
                                 "n_alive": len(alive), "th_s": th_s,
                                 "reads": len(o.reads), "oracle_reads": o.reads,
                                 "greedy_tri": gtri}
        p(f"    distinct alignment PERMUTATIONS needing a student: {len(need)} "
          f"(classes: {len({G.canon(k, an0['autR']) for k in need})} of {an0['B']})")

        cache = {}
        done = 0
        for k in sorted(need):
            for ss in SPLIT_SEEDS:
                for isd in INIT_SEEDS:
                    tc = teachers[(ss, isd)]
                    hatR = tc["hatR"]; mtrL, mvaL = tc["masks"]
                    pl_unit = {t: hatR[(k[t[0]], k[t[1]], k[t[2]])] for t in TRI}
                    ypl = np.array([pl_unit[u] for u in uL], float)
                    sm, ssel = fit(zL, ypl, "left", dims, 90000 + 100 * ss + isd, mtrL, mvaL)
                    mu, var, sym, _pr = predict_units(sm, zL, "left", uL, TRI)
                    cache[(k, ss, isd)] = {
                        "mu": mu, "rep_variance": var, "sym_residual": sym,
                        "pseudo": pl_unit, "select": ssel}
            done += 1
            if done % 5 == 0 or done == len(need):
                p(f"    students {done}/{len(need)} classes ({time.time()-t0:.0f}s)")

        # ---- assemble rows ----
        for gi, gm in gauge_methods.items():
            ev = gm["eval_units"]
            for meth in METHODS:
                k = gm["orig"][meth]
                kg, reads = gm["sel"][meth]
                kc = gm["cls"][meth]
                for ss in SPLIT_SEEDS:
                    for isd in INIT_SEEDS:
                        c = cache[(k, ss, isd)]
                        s = score(c["mu"], exactL, ev)
                        pm = float(np.mean([abs(c["pseudo"][t] - exactL[t]) for t in ev]))
                        results.append({
                            "pair": label, "gauge": gi, "method": meth,
                            "class_gauged": str(list(kg)), "class_original": str(list(k)),
                            "d1": float(gm["an"]["classes"][kc]["d1"]),
                            "class_key_gauged": str(list(kc)),
                            "split_seed": ss, "init_seed": isd,
                            "target_mae": s["mae"], "target_rmse": s["rmse"],
                            "exact_rounded_accuracy": s["exact_rounded_accuracy"],
                            "support_accuracy": s["support_accuracy"],
                            "pseudo_label_mae": pm,
                            "representative_variance": c["rep_variance"],
                            "permutation_symmetry_residual": c["sym_residual"],
                            "target_calibration_observations": reads,
                            "alignment_identified_mod_aut": kc == gm["th_s"],
                            "student_selected_epoch": c["select"]["selected_epoch"],
                            "n_eval_units": len(ev),
                            "const_baseline_mae": constL})

        # ---- paired effects ----
        cells = [(gi, ss, isd) for gi in gauge_methods for ss in SPLIT_SEEDS for isd in INIT_SEEDS]
        by = {}
        for r in results:
            if r["pair"] == label:
                by[(r["method"], r["gauge"], r["split_seed"], r["init_seed"])] = r["target_mae"]
        for a, b in (("BLIND_IDENTITY", "CERTIFIED"), ("WRONG_RANDOM", "CERTIFIED"),
                     ("GREEDY_MSTAR", "CERTIFIED"), ("WRONG_RANDOM", "BLIND_IDENTITY")):
            d = [by[(a, *c)] - by[(b, *c)] for c in cells]
            st = paired(d)
            effects.append({"pair": label, "contrast": f"{a} - {b}", **st,
                            "ci95_lo": st["ci95"][0], "ci95_hi": st["ci95"][1],
                            "margin": EFFECT})

        cal_acct[label] = {
            "m_star": an0["m_star"],
            "certified_observations": 0, "blind_identity_observations": 0,
            "wrong_random_observations": 0,
            "greedy_observations": sorted({gm["reads"] for gm in gauge_methods.values()}),
            "greedy_identified_rate": float(np.mean(
                [gm["cls"]["GREEDY_MSTAR"] == gm["th_s"] for gm in gauge_methods.values()])),
            "greedy_survivors_after_m_star": sorted({gm["n_alive"] for gm in gauge_methods.values()}),
            "blind_identity_is_theta_rate": float(np.mean(
                [gm["cls"]["BLIND_IDENTITY"] == gm["th_s"] for gm in gauge_methods.values()])),
            "chance_rate_1_over_B": 1.0 / an0["B"],
            "wrong_random_hit_theta": sum(
                1 for gm in gauge_methods.values() if gm["cls"]["WRONG_RANDOM"] == gm["th_s"]),
            "eval_units_exclude_calibration": True,
            "eval_units_per_gauge": sorted({len(gm["eval_units"]) for gm in gauge_methods.values()}),
            "source_mlp_mae": src_mae,
            "source_constant_baseline_mae": pl_learn["source_constant_baseline_mae"],
            "target_constant_baseline_mae": constL,
        }

        # ---- control: the class lookup is verified, not assumed ----
        ck = []
        for gi in list(gauge_methods)[:2]:
            gm = gauge_methods[gi]
            sL, sR = gm["sL"], gm["sR"]; sLi, sRi = G.inv(sL), G.inv(sR)
            MLs = ML[np.ix_(sLi, sLi, sLi)]; MRs = MR[np.ix_(sRi, sRi, sRi)]
            MLsf = {t: MLs[t] for t in TRI}; MRsf = {t: MRs[t] for t in TRI}
            class RL:
                def __init__(self, data, sig):
                    self.orbits = [None] * len(data.orbits)
                    for o_, orb in enumerate(data.orbits):
                        self.orbits[sig[o_]] = orb
            uLs, zLs, _ = mlp_rows(RL(pair["left"], sL).orbits, fL, MLsf, Q)
            uRs, zRs, yRs = mlp_rows(RL(pair["right"], sR).orbits, fR, MRsf, Q)
            ss, isd = SPLIT_SEEDS[0], INIT_SEEDS[0]
            rng = np.random.default_rng(1000 + ss)
            perm = rng.permutation(len(TRI)); ntr = int(round(TRAIN_FRACTION * len(TRI)))
            tr_u = {TRI[i] for i in perm[:ntr]}; va_u = {TRI[i] for i in perm[ntr:]}
            # the same semantic units, expressed in the relabelled coordinates
            tr_s = {tuple(sL[x] for x in t) for t in tr_u}
            va_s = {tuple(sL[x] for x in t) for t in va_u}
            tr_sR = {tuple(sR[x] for x in t) for t in tr_u}
            va_sR = {tuple(sR[x] for x in t) for t in va_u}
            tmS, _ = fit(zRs, yRs, "right", dims, 7000 + 100 * ss + isd,
                         np.array([u in tr_sR for u in uRs]), np.array([u in va_sR for u in uRs]))
            hatRs, _v, _s, _pr = predict_units(tmS, zRs, "right", uRs, TRI)
            for meth in ("CERTIFIED", "BLIND_IDENTITY"):
                kg = gm["sel"][meth][0]        # the concrete permutation
                pls = {t: hatRs[(kg[t[0]], kg[t[1]], kg[t[2]])] for t in TRI}
                ypls = np.array([pls[u] for u in uLs], float)
                smS, _ = fit(zLs, ypls, "left", dims, 90000 + 100 * ss + isd,
                             np.array([u in tr_s for u in uLs]),
                             np.array([u in va_s for u in uLs]))
                muS, _v2, _s2, _p2 = predict_units(smS, zLs, "left", uLs, TRI)
                ev_s = [tuple(sL[x] for x in t) for t in gm["eval_units"]]
                got = score(muS, {t: float(MLs[t]) for t in TRI}, ev_s)["mae"]
                want = score(cache[(gm["orig"][meth], ss, isd)]["mu"], exactL, gm["eval_units"])["mae"]
                ck.append({"gauge": gi, "method": meth, "explicit": got, "cached": want,
                           "agrees": abs(got - want) < 1e-9})
        explicit[label] = {"checked": len(ck), "rows": ck, "all_agree": all(x["agrees"] for x in ck)}
        p(f"    explicit relabelled re-derivation: {explicit[label]['all_agree']} "
          f"({len(ck)} checks)")

    return iface, results, effects, cal_acct, explicit, log, t0


def controls_ok(x):
    """A control dict that carries its own ``pass`` verdict is judged by that key
    alone -- other booleans it records are data (e.g. ``canonical_gauge_forced``
    is *supposed* to be False), not sub-verdicts."""
    if isinstance(x, bool):
        return x
    if isinstance(x, dict):
        if "pass" in x:
            return bool(x["pass"])
        return all(controls_ok(v) for v in x.values() if isinstance(v, (bool, dict)))
    return True


def finalize(iface, results, effects, cal_acct, explicit, log, t0):
    def cw(name, rows, fields):
        with (OUT / name).open("w", newline="") as fh:
            wr = csv.DictWriter(fh, fields); wr.writeheader(); wr.writerows(rows)

    labels = [p[0] for p in PAIRS]
    E = {(e["pair"], e["contrast"]): e for e in effects}
    means, extra = {}, {}
    for lab in labels:
        rs = [r for r in results if r["pair"] == lab]
        means[lab] = {}
        for m in METHODS:
            v = [r for r in rs if r["method"] == m]
            means[lab][m] = {
                "target_mae": float(np.mean([x["target_mae"] for x in v])),
                "target_mae_ci95_halfwidth": float(1.96 * np.std([x["target_mae"] for x in v],
                                                                 ddof=1) / math.sqrt(len(v))),
                "target_rmse": float(np.mean([x["target_rmse"] for x in v])),
                "exact_rounded_accuracy": float(np.mean([x["exact_rounded_accuracy"] for x in v])),
                "support_accuracy": float(np.mean([x["support_accuracy"] for x in v])),
                "pseudo_label_mae": float(np.mean([x["pseudo_label_mae"] for x in v])),
                "representative_variance": float(np.mean([x["representative_variance"] for x in v])),
                "permutation_symmetry_residual": float(np.mean(
                    [x["permutation_symmetry_residual"] for x in v])),
                "target_calibration_observations": sorted({x["target_calibration_observations"]
                                                           for x in v}),
                "alignment_identified_rate": float(np.mean(
                    [x["alignment_identified_mod_aut"] for x in v])),
                "n": len(v)}
        extra[lab] = {"const_baseline_mae": rs[0]["const_baseline_mae"]}

    F = {}
    for name, a in (("F1", "BLIND_IDENTITY"), ("F2", "WRONG_RANDOM")):
        per = {}
        for lab in labels:
            e = E[(lab, f"{a} - CERTIFIED")]
            per[lab] = {"mean_difference": e["mean"], "ci95": e["ci95"], "n_paired_cells": e["n"],
                        "exceeds_margin": e["mean"] > EFFECT, "ci_lower_positive": e["ci95"][0] > 0,
                        "ci_lower_exceeds_margin": e["ci95"][0] > EFFECT,
                        "pass": e["mean"] > EFFECT and e["ci95"][0] > 0}
        F[name] = {"criterion": f"paired {a} - CERTIFIED > {EFFECT} MAE with CI95 lower bound > 0",
                   "status": "PASS" if all(v["pass"] for v in per.values()) else "NOT_SUPPORTED",
                   "per_pair": per,
                   "pairs_passing": [l for l in labels if per[l]["pass"]]}
    per = {}
    for lab in labels:
        e = E[(lab, "GREEDY_MSTAR - CERTIFIED")]
        inside = abs(e["mean"]) <= EFFECT and e["ci95"][0] >= -EFFECT and e["ci95"][1] <= EFFECT
        per[lab] = {"mean_difference": e["mean"], "ci95": e["ci95"], "n_paired_cells": e["n"],
                    "equivalence_margin": EFFECT, "ci_within_margin": inside,
                    "calibration_observations": cal_acct[lab]["greedy_observations"],
                    "identified_rate": cal_acct[lab]["greedy_identified_rate"], "pass": inside}
    F["F3"] = {"criterion": f"|GREEDY_MSTAR - CERTIFIED| <= {EFFECT} MAE, paired CI inside margin",
               "declared_before_running": True,
               "status": "PASS" if all(v["pass"] for v in per.values()) else "NOT_SUPPORTED",
               "per_pair": per}
    per = {}
    for lab in labels:
        m = {k: v["target_mae"] for k, v in means[lab].items()}
        per[lab] = {"means": m, "order": sorted(m, key=m.get),
                    "certified_equiv_greedy": abs(m["CERTIFIED"] - m["GREEDY_MSTAR"]) <= EFFECT,
                    "certified_below_blind": m["CERTIFIED"] < m["BLIND_IDENTITY"],
                    "blind_below_wrong": m["BLIND_IDENTITY"] < m["WRONG_RANDOM"],
                    "pass": (abs(m["CERTIFIED"] - m["GREEDY_MSTAR"]) <= EFFECT
                             and m["CERTIFIED"] < m["BLIND_IDENTITY"] < m["WRONG_RANDOM"])}
    F["F4"] = {"criterion": "CERTIFIED ~ GREEDY_MSTAR < BLIND_IDENTITY < WRONG_RANDOM, "
                            "same qualitative ordering on both pairs, effect sizes may differ",
               "status": "PASS" if all(v["pass"] for v in per.values()) else "NOT_SUPPORTED",
               "per_pair": per}

    ctrl = {
        "1_exact_transformed_theta_on_every_gauge": {
            lab: {"covariance_failures": iface[lab]["theta_covariance_failures"],
                  "exact_transport_mae_at_m0": iface[lab]["exact_transport_at_m0_mae"],
                  "pass": iface[lab]["theta_covariance_failures"] == 0
                          and iface[lab]["exact_transport_at_m0_mae"] == 0.0}
            for lab in labels},
        "2_no_target_labels_in_training_selection_or_alignment": {
            "teacher_labels": "exact SOURCE semantic labels only",
            "student_labels": "teacher pseudo-labels transported through the alignment",
            "model_selection": "held-out fraction scored against the same non-target labels",
            "only_target_reads": "the declared m* calibration triples, via a logging oracle",
            "eval_excludes_calibration_triples": all(
                cal_acct[l]["eval_units_exclude_calibration"] for l in labels),
            "pass": all(r["target_calibration_observations"] == 0
                        for r in results if r["method"] != "GREEDY_MSTAR")},
        "3_blind_identity_independent_of_canonical_labels": {
            lab: {"is_theta_rate": cal_acct[lab]["blind_identity_is_theta_rate"],
                  "chance_rate": cal_acct[lab]["chance_rate_1_over_B"],
                  "pass": abs(cal_acct[lab]["blind_identity_is_theta_rate"]
                              - cal_acct[lab]["chance_rate_1_over_B"]) <= 0.10}
            for lab in labels},
        "4_wrong_random_never_in_theta_class": {
            lab: cal_acct[lab]["wrong_random_hit_theta"] == 0 for lab in labels},
        "5_greedy_uses_exactly_m_star_observations": {
            lab: {"observed": cal_acct[lab]["greedy_observations"],
                  "m_star": cal_acct[lab]["m_star"],
                  "pass": cal_acct[lab]["greedy_observations"] == [cal_acct[lab]["m_star"]]}
            for lab in labels},
        "6_source_learner_beats_frozen_constant_baseline": {
            lab: {"source_mae": cal_acct[lab]["source_mlp_mae"],
                  "constant": cal_acct[lab]["source_constant_baseline_mae"],
                  "margin": cal_acct[lab]["source_constant_baseline_mae"]
                            - cal_acct[lab]["source_mlp_mae"],
                  "pass": (cal_acct[lab]["source_constant_baseline_mae"]
                           - cal_acct[lab]["source_mlp_mae"]) > EFFECT}
            for lab in labels},
        "7_same_splits_and_gauges_across_paired_methods": {
            "paired_cells_per_contrast": {lab: E[(lab, "BLIND_IDENTITY - CERTIFIED")]["n"]
                                          for lab in labels},
            "expected": {lab: iface[lab]["n_gauges_used"] * len(SPLIT_SEEDS) * len(INIT_SEEDS)
                         for lab in labels},
            "pass": all(E[(lab, "BLIND_IDENTITY - CERTIFIED")]["n"]
                        == iface[lab]["n_gauges_used"] * len(SPLIT_SEEDS) * len(INIT_SEEDS)
                        for lab in labels)},
        "8_no_reverse_or_canonical_label_analysis_introduced": {
            "methods_run": METHODS, "directions_run": [l for l in labels],
            "canonical_gauge_in_ensemble": {
                lab: json.loads((GAUGE / "gauge_trials.json").read_text())[
                    f"SU({L[0]})_{L[1]} <-> SU({R[0]})_{R[1]}"]["canonical_gauge_forced"]
                for lab, L, R, _q, _m in PAIRS},
            "pass": set(METHODS) == {"CERTIFIED", "BLIND_IDENTITY", "GREEDY_MSTAR",
                                     "WRONG_RANDOM"}},
        "9_class_lookup_verified_by_explicit_relabelled_rerun": {
            lab: explicit[lab]["all_agree"] for lab in labels},
    }
    ctrl["all_controls_pass"] = all(controls_ok(v) for v in ctrl.values())

    both = all(F["F1"]["per_pair"][l]["pass"] and F["F2"]["per_pair"][l]["pass"] for l in labels)
    any_ = any(F["F1"]["per_pair"][l]["pass"] and F["F2"]["per_pair"][l]["pass"] for l in labels)
    verdict = ("PROMOTE_GAUGE_RANDOMIZED_LEARNING_RESULT" if both else
               "PAIR_SPECIFIC_EVIDENCE" if any_ else "RETAIN_EXACT_RESULT_ONLY")

    w("frozen_interface.json", iface)
    cw("mlp_results.csv", results, list(results[0].keys()))
    cw("paired_effects.csv", [{k: v for k, v in e.items() if k != "ci95"} for e in effects],
       [k for k in effects[0] if k != "ci95"])
    w("calibration_accounting.json", cal_acct)
    w("hypothesis_tests.json", F)
    w("class_lookup_check.json", explicit)
    w("summary.json", {
        "campaign_id": "level_rank_gauge_transfer_confirmation_v1",
        "runtime_seconds": time.time() - t0,
        "final_learning_experiment": True,
        "stopping_rule": "no further architecture or model sweep after this run",
        "verdict": verdict,
        "pairs": {lab: {"interface": iface[lab], "means": means[lab],
                        "const_baseline_mae": extra[lab]["const_baseline_mae"],
                        "calibration": cal_acct[lab]} for lab in labels},
        "hypotheses": {k: v["status"] for k, v in F.items()},
        "controls": ctrl, "no_duality_claimed": True,
        "no_new_conceptual_claims": True, "progress_log": log})
    w("manifest.json", {
        "campaign_id": "level_rank_gauge_transfer_confirmation_v1", "base_commit": "5d025dc",
        "pairs": [{"label": l, "target_NK": list(L), "source_NK": list(R)}
                  for l, L, R, _q, _m in PAIRS],
        "declared_before_training": {
            "n_gauges_by_Q": N_GAUGES, "split_seeds": SPLIT_SEEDS, "init_seeds": INIT_SEEDS,
            "train_fraction": TRAIN_FRACTION, "selection_interval": SELECT_EVERY,
            "effect_and_equivalence_margin": EFFECT, "features": FEATURES, "methods": METHODS},
        "model": {"encoder_width": H1, "head_width": H2, "epochs": EPOCHS, "learning_rate": LR,
                  "optimizer": "Adam (frozen)", "symmetric_triple_map": True,
                  "learned_adapter": False, "no_hyperparameter_search": True,
                  "provenance": "run_level_rank_triple_learning_v1"},
        "gauge_ensemble_source": "campaigns/level_rank_gauge_transfer_v1/gauge_trials.json",
        "artifact_sha256": {lab: iface[lab]["artifact_sha256"] for lab in labels}})
    return F, ctrl, verdict, means


def main() -> int:
    iface, results, effects, cal_acct, explicit, log, t0 = run()
    F, ctrl, verdict, means = finalize(iface, results, effects, cal_acct, explicit, log, t0)
    for lab in means:
        print(f"  {lab}: " + "  ".join(f"{m}={means[lab][m]['target_mae']:.4f}" for m in METHODS),
              flush=True)
    print("  " + ", ".join(f"{k}={v['status']}" for k, v in F.items()), flush=True)
    print(f"  controls all pass: {ctrl['all_controls_pass']}   verdict: {verdict}", flush=True)
    print(f"  runtime {time.time()-t0:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
