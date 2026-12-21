#!/usr/bin/env python3
"""Certified level-rank alignment atlas: exact semantic-alignment audit over
every level-rank pair whose neural affine/primary sides and cominimal bridge
are already certified in the frozen backend.

Parts A-J are exact combinatorics on the frozen orbit-fusion tensors.  Part K
is a cheap ridge sanity check only, run after everything exact is settled.
Nothing here trains a new neural sweep and nothing here is called neural.

DEPRECATED ENTRY POINT -- use ``scripts/run_level_rank_alignment_atlas.py`` instead.

Retained as the frozen campaign driver: the canonical runner imports it and
the published results were produced by it.  It is no longer the
collaborator-facing interface and has no argument parsing.
"""
from __future__ import annotations
import csv, hashlib, itertools, json, math, random, subprocess, sys, time
from fractions import Fraction
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
# Backend location is resolved, never hard-coded: $NNWZW_EXPERIMENTS,
# then a sibling nnwzw_experiments tree.  See nnwzw/levelrank/backend.py.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from nnwzw.levelrank.backend import experiments_root as _resolve_backend
EXP = _resolve_backend()
for p in (ROOT, EXP.parent, EXP, EXP / "experiments"):
    sys.path.insert(0, str(p))
from nnwzw.interface.level_rank_features import FEATURE_SETS
from nnwzw.capacity import level_rank_capacity as C
import run_sun_cominimal_level_rank_closure as BACKEND

OUT = ROOT / "campaigns" / "level_rank_alignment_atlas_v1"
CAP = ROOT / "campaigns" / "level_rank_capacity_v1"
ARTIFACTS = ["sun_neural_primary_certification_by_theory.csv",
             "sun_cominimal_level_rank_closure_by_pair.csv",
             "sun_neural_affine_current_certification.csv"]

# The four pairs whose BOTH sides and whose cominimal bridge are certified.
# left = lower-rank side as written in the mission; right = its dual.
PAIRS = [("SU(2)_3 <-> SU(3)_2", (2, 3), (3, 2)),
         ("SU(2)_4 <-> SU(4)_2", (2, 4), (4, 2)),
         ("SU(2)_5 <-> SU(5)_2", (2, 5), (5, 2)),
         ("SU(3)_4 <-> SU(4)_3", (3, 4), (4, 3))]

ROUND_TOL = 1e-6          # certified tolerance for the Verlinde rounding check
EXACT_LIMIT = 400_000     # enumerate subsets exactly below this many
MC_SAMPLES = 20_000
MC_SEED = 20260808
REPORT_EPS = [0.05, 0.10, 0.20, 0.30]   # reporting grid for part H only
RIDGE_FRACTIONS = [40, 60, 80, 100]
RIDGE_SEEDS = [0, 1, 2, 3, 4]
RIDGE_ALPHA = 1.0
MIN_SEMANTIC_UNITS = 27   # part-K skip criterion
MIN_WRONG_CLASSES = 3     # part-K skip criterion


def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def w(name, payload): (OUT / name).write_text(json.dumps(payload, indent=2, default=str) + "\n")
def ap(t, p): return (p[t[0]], p[t[1]], p[t[2]])
def fr(x): return f"{x.numerator}/{x.denominator}"


# --------------------------------------------------------------------------
# A. certification
# --------------------------------------------------------------------------

def certify():
    by_theory = {r["theory"]: r for r in csv.DictReader((EXP / "outputs" / ARTIFACTS[0]).open())}
    by_pair = {r["pair_label"]: r for r in csv.DictReader((EXP / "outputs" / ARTIFACTS[1]).open())}
    affine = list(csv.DictReader((EXP / "outputs" / ARTIFACTS[2]).open()))
    ok_status = ("PASS", "PASS_NEGATIVE_CONTROL")
    rows = []
    for label, L, R in PAIRS:
        tl, tr = f"SU({L[0]})_{L[1]}", f"SU({R[0]})_{R[1]}"
        # the backend writes the pair label dual-first
        pk = f"{tr} <-> {tl}"
        pr = by_pair.get(pk) or by_pair.get(f"{tl} <-> {tr}")
        aff = {t: [r for r in affine if r["theory"] == t] for t in (tl, tr)}
        rows.append({
            "pair": label, "left_theory": tl, "right_theory": tr,
            "left_NK": list(L), "right_NK": list(R),
            "backend_pair_key": pk,
            "affine_PASS": all(bool(aff[t]) and all(r["status"] in ok_status for r in aff[t])
                               for t in (tl, tr)),
            "affine_rows": {t: len(aff[t]) for t in (tl, tr)},
            "primary_alcove_CERTIFIED": all(
                by_theory[t]["final_label"].endswith("CERTIFIED")
                and int(by_theory[t]["n_weights_tested"]) == int(by_theory[t]["n_primary_readouts_implemented"])
                for t in (tl, tr)),
            "primary_labels": {t: by_theory[t]["final_label"] for t in (tl, tr)},
            "weights_tested": {t: int(by_theory[t]["n_weights_tested"]) for t in (tl, tr)},
            "cominimal_map_well_defined": pr["orbit_map_well_defined"] == "True",
            "cominimal_map_bijective": pr["orbit_map_bijective"] == "True",
            "orbit_fusion_PASS": pr["fusion_status"] == "PASS" and int(pr["fusion_mismatches"]) == 0,
            "fusion_triples_total": int(pr["fusion_triples_total"]),
            "backend_final_label": pr["final_label"],
            "simple_current_orders": [int(pr["simple_current_A_order"]), int(pr["simple_current_B_order"])],
        })
        r = rows[-1]
        r["all_gates_PASS"] = all(r[k] for k in ("affine_PASS", "primary_alcove_CERTIFIED",
                                                 "cominimal_map_well_defined",
                                                 "cominimal_map_bijective", "orbit_fusion_PASS"))
    return rows, {a: sha(EXP / "outputs" / a) for a in ARTIFACTS}


# --------------------------------------------------------------------------
# B. exact semantic tensor
# --------------------------------------------------------------------------

def exact_tensor(d):
    """Exact orbit-fusion tensor as Fractions, with the rounding residual.

    The backend's Verlinde fusion is float.  We check every entry against its
    nearest integer, record the worst residual, and only then adopt the integer
    tensor.  Orbit multiplicities are then exact rationals; integrality is
    verified, never assumed (the simple-current action is not free everywhere).
    """
    resid = float(np.max(np.abs(d.fusion - np.rint(d.fusion))))
    F = np.rint(d.fusion).astype(np.int64)
    Q = len(d.orbits)
    T = {}
    for a, b, c in itertools.product(range(Q), repeat=3):
        s = int(F[np.ix_(d.orbits[a], d.orbits[b], d.orbits[c])].sum())
        T[(a, b, c)] = Fraction(s, len(d.orbits[a]) * len(d.orbits[b]))
    return T, resid


def derive_theta(l, r, R):
    om = {}
    for oid, orbit in enumerate(l.orbits):
        rep = l.parts[orbit[0]]
        canonical, _ = BACKEND._canonicalize_transpose_to_su_weight(rep, R[0])
        key = BACKEND._pad_full(canonical, R[0] - 1)
        t = r.idx.get(key)
        if t is None:
            t = r.idx.get(tuple(x for x in canonical if x > 0))
        om[oid] = int(r.orbit_of[t]) if t is not None else None
    return tuple(om[i] for i in range(len(l.orbits)))


# --------------------------------------------------------------------------
# C-E. automorphisms, alignment classes, distortion
# --------------------------------------------------------------------------

def automorphisms(M, Q, TRI):
    return [p for p in itertools.permutations(range(Q)) if all(M[ap(t, p)] == M[t] for t in TRI)]


def group_generators(G, Q):
    """A small generating set, independently verified to regenerate exactly G.

    The returned group is never trusted: the span of the generators is closed
    under composition from scratch and compared with G as a set.
    """
    ident = tuple(range(Q))
    gens = []
    for g in sorted(G):
        if g == ident or g in _span(gens, Q):
            continue
        gens.append(g)
        if len(_span(gens, Q)) == len(G):
            break
    return gens, _span(gens, Q) == set(G)


def _span(gens, Q):
    ident = tuple(range(Q))
    span = {ident}; frontier = [ident]
    while frontier:
        x = frontier.pop()
        for h in gens:
            y = tuple(h[x[i]] for i in range(Q))
            if y not in span:
                span.add(y); frontier.append(y)
    return span


def distortion(ML, MR, pi, TRI, Q):
    n = Q ** 3
    diffs = [ML[t] - MR[ap(t, pi)] for t in TRI]
    d0 = Fraction(sum(1 for x in diffs if x != 0), n)
    d1 = Fraction(sum(abs(x) for x in diffs), n)
    d2sq = Fraction(sum(x * x for x in diffs), n)
    return {"d0": d0, "d1": d1, "d2sq": d2sq, "d2": math.sqrt(float(d2sq)),
            "disagree": frozenset(t for t, x in zip(TRI, diffs) if x != 0)}


# --------------------------------------------------------------------------
# F. exact identification complexity (hitting set)
# --------------------------------------------------------------------------

def min_hitting_set(sets, universe, cap=6):
    """Exhaustive minimum hitting set, with independent impossibility proof at
    every smaller size (the enumeration at m-1 IS the certificate)."""
    if not sets:
        return 0, (), 1, {}
    infeasible = {}
    for m in range(1, cap + 1):
        found, count, first = False, 0, None
        for combo in itertools.combinations(universe, m):
            cs = set(combo)
            if all(cs & s for s in sets):
                count += 1
                if first is None:
                    first = combo
                found = True
        if found:
            return m, first, count, infeasible
        infeasible[m] = int(math.comb(len(universe), m))
    raise RuntimeError("no hitting set within cap")


def greedy_hitting_set(sets, universe):
    remaining = list(sets); chosen = []
    while remaining:
        best = max(universe, key=lambda t: (sum(1 for s in remaining if t in s), tuple(-x for x in t)))
        hit = sum(1 for s in remaining if best in s)
        if hit == 0:
            break
        chosen.append(best)
        remaining = [s for s in remaining if best not in s]
    return chosen


def survivors(classes, C_):
    """Classes consistent with exact observation of M_L on the triples in C_."""
    return [k for k, v in classes.items() if not (v["disagree"] & set(C_))]


# --------------------------------------------------------------------------
# G. exact epsilon phase diagram
# --------------------------------------------------------------------------

def phase_diagram(classes, TRI, cap=6):
    """m_eps as an exact piecewise-constant function of eps.

    m_eps can change only when eps crosses a distinct wrong-class d1 value, so
    the breakpoints are exactly those values.  On [d_i, d_{i+1}) the classes
    that must be eliminated are those with d1 >= d_{i+1}.
    """
    wrong = {k: v for k, v in classes.items() if v["d1"] != 0}
    D = sorted({v["d1"] for v in wrong.values()})
    bounds = [Fraction(0)] + D
    out = []
    for i, lo in enumerate(bounds):
        hi = D[i] if i < len(D) else None       # interval [lo, hi)
        must = [v["disagree"] for k, v in wrong.items() if (hi is not None and v["d1"] >= hi)]
        if hi is None:
            m, cset, count = 0, (), 1
        else:
            m, cset, count, _ = min_hitting_set(must, TRI, cap=cap)
        surv = survivors(classes, cset)
        worst = max((classes[k]["d1"] for k in surv), default=Fraction(0))
        out.append({"eps_lower": lo, "eps_upper": hi, "m_eps": m,
                    "canonical_calibration_set": list(cset),
                    "n_classes_needing_elimination": len(must),
                    "n_surviving_classes": len(surv),
                    "worst_surviving_d1": worst})
    return out, D


# --------------------------------------------------------------------------
# H. random calibration
# --------------------------------------------------------------------------

def random_curve(classes, TRI, m, rng):
    n = int(math.comb(len(TRI), m))
    exact_mode = n <= EXACT_LIMIT
    it = itertools.combinations(TRI, m) if exact_mode else (
        tuple(rng.sample(TRI, m)) for _ in range(MC_SAMPLES))
    tot = n if exact_mode else MC_SAMPLES
    n_ident = 0; surv_counts = []; worst_vals = []; eps_hits = {e: 0 for e in REPORT_EPS}
    for combo in it:
        s = set(combo)
        surv = [k for k, v in classes.items() if not (v["disagree"] & s)]
        surv_counts.append(len(surv))
        if len(surv) == 1:
            n_ident += 1
        wd = max(float(classes[k]["d1"]) for k in surv)
        worst_vals.append(wd)
        for e in REPORT_EPS:
            if wd <= e:
                eps_hits[e] += 1
    p = n_ident / tot
    half = 1.96 * math.sqrt(max(p * (1 - p), 0.0) / tot) if not exact_mode else 0.0
    return {"m": m, "mode": "exact" if exact_mode else "monte_carlo", "samples": tot,
            "p_exact_alignment": p,
            "p_exact_ci95_lo": max(0.0, p - half), "p_exact_ci95_hi": min(1.0, p + half),
            "mean_surviving_classes": float(np.mean(surv_counts)),
            "median_surviving_classes": float(np.median(surv_counts)),
            "expected_worst_surviving_d1": float(np.mean(worst_vals)),
            **{f"p_worst_d1_le_{e}": eps_hits[e] / tot for e in REPORT_EPS}}


# --------------------------------------------------------------------------
# K. cheap ridge cross-pair sanity check
# --------------------------------------------------------------------------

def side_features(n, k, data, name="full_local"):
    fn = FEATURE_SETS[name]
    rows = []
    for part in data.parts:
        dynkin = BACKEND._pad_full(part, n - 1)
        padded = list(dynkin) + [0]
        rows.append(tuple(padded[j] - padded[j + 1] for j in range(n - 1)))
    return np.array([fn(r, n, k) for r in rows], float)


def triple_rows(data, feats, M, Q):
    reps = {o: list(orb) for o, orb in enumerate(data.orbits)}
    units, z, y = [], [[], [], []], []
    for (a, b, c) in sorted(itertools.product(range(Q), repeat=3)):
        for i in reps[a]:
            for j in reps[b]:
                for l in reps[c]:
                    units.append((a, b, c))
                    for s, idx in enumerate((i, j, l)):
                        z[s].append(feats[idx])
                    y.append(float(M[(a, b, c)]))
    z = [np.array(x, float) for x in z]
    X = np.concatenate([z[0] + z[1] + z[2],
                        z[0] * z[1] + z[0] * z[2] + z[1] * z[2],
                        z[0] * z[1] * z[2]], axis=1)
    return units, X, np.array(y, float)


def ridge_fit(x, y, a=RIDGE_ALPHA):
    d = np.concatenate([x, np.ones((len(x), 1))], 1)
    pen = a * np.eye(d.shape[1]); pen[-1, -1] = 0
    return np.linalg.solve(d.T @ d + pen, d.T @ y)


def ridge_pred(wt, x):
    return np.concatenate([x, np.ones((len(x), 1))], 1) @ wt


def unit_means(pred, units, keys):
    idx = {}
    for i, u in enumerate(units):
        idx.setdefault(u, []).append(i)
    return {u: float(pred[idx[u]].mean()) for u in keys}


# --------------------------------------------------------------------------
# driver
# --------------------------------------------------------------------------

def main() -> int:
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "distortion_spectra").mkdir(exist_ok=True)
    (OUT / "epsilon_phase_diagrams").mkdir(exist_ok=True)
    log = []
    def p(m): print(m, flush=True); log.append(m)

    # ---- A ----
    cert_rows, hashes = certify()
    for r in cert_rows:
        p(f"  [{'ok' if r['all_gates_PASS'] else 'FAIL'}] {r['pair']}  "
          f"affine {r['affine_PASS']}  alcoves {r['primary_alcove_CERTIFIED']}  "
          f"cominimal {r['cominimal_map_well_defined'] and r['cominimal_map_bijective']}  "
          f"fusion {r['orbit_fusion_PASS']}")
    if not all(r["all_gates_PASS"] for r in cert_rows):
        w("summary.json", {"verdict": "CERTIFICATION_FAILED", "certified_pairs": cert_rows})
        return 1

    atlas = {}
    for label, L, R in PAIRS:
        l, r = BACKEND._load_theory(*L), BACKEND._load_theory(*R)
        ML, resid_L = exact_tensor(l)
        MR, resid_R = exact_tensor(r)
        QL, QR = len(l.orbits), len(r.orbits)
        assert QL == QR, f"{label}: Q_L != Q_R"
        Q = QL
        TRI = sorted(itertools.product(range(Q), repeat=3))
        max_resid = max(resid_L, resid_R)
        assert max_resid < ROUND_TOL, f"{label}: Verlinde rounding residual {max_resid}"
        theta = derive_theta(l, r, R)
        intertwines = sum(1 for t in TRI if ML[t] != MR[ap(t, theta)])

        # ---- C ----
        autL, autR = automorphisms(ML, Q, TRI), automorphisms(MR, Q, TRI)
        genL, okL = group_generators(autL, Q)
        genR, okR = group_generators(autR, Q)
        tinv = tuple(theta.index(i) for i in range(Q))
        conj = {tuple(theta[s[tinv[i]]] for i in range(Q)) for s in autL} == set(autR)
        aut_orbits = []
        seen = set()
        for i in range(Q):
            if i in seen: continue
            o = sorted({s[i] for s in autL}); aut_orbits.append(o); seen |= set(o)

        # ---- D/E ----
        classes = {}
        members = {}
        for pi in itertools.permutations(range(Q)):
            key = min(tuple(s[pi[i]] for i in range(Q)) for s in autR)
            members.setdefault(key, []).append(pi)
        for key in members:
            classes[key] = distortion(ML, MR, key, TRI, Q)
        B = math.factorial(Q) // len(autR)
        assert len(classes) == B
        H = math.log2(B)
        zero = [k for k, v in classes.items() if v["d1"] == 0]
        assert len(zero) == 1 and zero[0] == min(tuple(s[theta[i]] for i in range(Q)) for s in autR), \
            f"{label}: zero class not uniquely Theta: {zero}"
        ident = tuple(range(Q))
        ident_key = min(tuple(s[ident[i]] for i in range(Q)) for s in autR)
        order = sorted(classes, key=lambda k: (classes[k]["d1"], classes[k]["d0"], k))
        # d1 ties are genuine, so a single rank index is an artefact of the
        # tie-break.  Report the closed band [lo, hi] that the class shares.
        alld1 = [classes[k]["d1"] for k in classes]
        rank_lo = {k: 1 + sum(1 for x in alld1 if x < classes[k]["d1"]) for k in classes}
        rank_hi = {k: sum(1 for x in alld1 if x <= classes[k]["d1"]) for k in classes}
        rank = rank_lo
        wrong = [k for k in order if classes[k]["d1"] != 0]
        wd1 = [classes[k]["d1"] for k in wrong]

        # ---- F ----
        m_star, cset, n_min_sets, infeasible = min_hitting_set(
            [classes[k]["disagree"] for k in wrong], TRI)
        greedy = greedy_hitting_set([classes[k]["disagree"] for k in wrong], TRI)
        assert len(survivors(classes, cset)) == 1
        assert len(survivors(classes, greedy)) == 1

        # ---- G ----
        phases, Dvals = phase_diagram(classes, TRI)

        # ---- H ----
        rng = random.Random(MC_SEED + Q)
        curve, m95 = [], None
        for m in range(0, min(len(TRI), 24) + 1):
            row = random_curve(classes, TRI, m, rng) if m else {
                "m": 0, "mode": "exact", "samples": 1, "p_exact_alignment": float(B == 1),
                "p_exact_ci95_lo": float(B == 1), "p_exact_ci95_hi": float(B == 1),
                "mean_surviving_classes": float(B), "median_surviving_classes": float(B),
                "expected_worst_surviving_d1": float(max(wd1)) if wd1 else 0.0,
                **{f"p_worst_d1_le_{e}": float((max(wd1) if wd1 else 0) <= e) for e in REPORT_EPS}}
            curve.append(row)
            if m95 is None and row["p_exact_ci95_lo"] >= 0.95:
                m95 = m
            if row["p_exact_alignment"] >= 0.999 and m >= m_star + 2:
                break

        atlas[label] = dict(
            L=L, R=R, Q=Q, TRI=TRI, ML=ML, MR=MR, theta=theta, tinv=tinv,
            intertwine_mismatches=intertwines, max_rounding_residual=max_resid,
            integral=all(v.denominator == 1 for v in list(ML.values()) + list(MR.values())),
            P_L=len(l.parts), P_R=len(r.parts),
            orbit_sizes_L=sorted(len(o) for o in l.orbits),
            orbit_sizes_R=sorted(len(o) for o in r.orbits),
            free_L=len({len(o) for o in l.orbits}) == 1 and len(l.orbits[0]) == L[0],
            free_R=len({len(o) for o in r.orbits}) == 1 and len(r.orbits[0]) == R[0],
            autL=autL, autR=autR, genL=genL, genR=genR, gen_ok=(okL and okR),
            aut_conjugate=conj, aut_orbits=aut_orbits,
            classes=classes, members=members, B=B, H=H, rank=rank, rank_hi=rank_hi, order=order,
            wrong=wrong, ident_key=ident_key, theta_key=zero[0],
            m_star=m_star, cal_set=cset, n_min_sets=n_min_sets, infeasible=infeasible,
            greedy=greedy, phases=phases, Dvals=Dvals, curve=curve, m95=m95,
            left=l, right=r)
        p(f"  {label}: Q={Q} |Aut|={len(autR)} B={B} H={H:.4f} "
          f"m*={m_star} greedy={len(greedy)} idrank={rank[ident_key]} "
          f"wrong d1 [{float(min(wd1)):.4f},{float(max(wd1)):.4f}]" if wd1 else f"  {label}: single class")

    # ---- I. join with the frozen capacity audit ----
    costs = {(r["N"], r["K"]): r for r in json.loads((CAP / "architecture_costs.json").read_text())["rows"]}
    eff = {(r["N"], r["K"]): r for r in json.loads((CAP / "effective_dimension.json").read_text())["rows"]}
    cap_rows = []
    for label, L, R in PAIRS:
        a = atlas[label]
        for side, (n, k), P, Q in (("left", L, a["P_L"], a["Q"]), ("right", R, a["P_R"], a["Q"])):
            c = costs[(n, k)]
            cap_rows.append({
                "pair": label, "side": side, "theory": f"SU({n})_{k}", "N": n, "K": k,
                "primitive_channels_2NK": C.primitive_channels(n, k),
                "current_width": C.current_width(n, "su"),
                "tensorized_current_multiplications": C.current_compute(n, k)["multiplications"],
                "local_primary_count": P, "semantic_orbit_count": Q,
                "frozen_capacity_certified_here": c["certified_here"],
                "kernel_effective_dimension": json.dumps(eff[(n, k)]["effective_dimension"]),
                "kernel_rank": eff[(n, k)]["rank"],
            })
    ratios = {}
    for label, L, R in PAIRS:
        a = atlas[label]
        wl, wr = C.current_width(L[0], "su"), C.current_width(R[0], "su")
        ml, mr = C.current_compute(*L)["multiplications"], C.current_compute(*R)["multiplications"]
        ratios[label] = {
            "primitive_channels_equal": C.primitive_channels(*L) == C.primitive_channels(*R),
            "current_width_left_over_right": f"{wl}/{wr}",
            "current_width_ratio": wl / wr,
            "current_compute_left_over_right": f"{ml}/{mr}",
            "current_compute_ratio": ml / mr,
            "primary_presentation_left_over_right": f"{a['P_L']}/{a['P_R']}",
            "primary_presentation_ratio": a["P_L"] / a["P_R"],
            "cheaper_local_presentation": ("left" if (wl < wr and ml < mr and a["P_L"] < a["P_R"])
                                           else "right" if (wr < wl and mr < ml and a["P_R"] < a["P_L"])
                                           else "mixed"),
            "lower_rank_side": "left" if L[0] < R[0] else "right",
        }
    return atlas, cert_rows, hashes, cap_rows, ratios, log, t0


# --------------------------------------------------------------------------
# K. cheap ridge cross-pair sanity check (after A-J only)
# --------------------------------------------------------------------------

def ridge_sanity(atlas):
    """Same fixed ridge teacher/student pipeline as the frozen transfer
    campaign, run per pair for Theta / identity / median wrong / worst wrong.

    Skip criterion: fewer than MIN_SEMANTIC_UNITS orbit triples, or fewer than
    MIN_WRONG_CLASSES wrong alignment classes -- in either case the regression
    or the ordering question is not meaningful.
    """
    rows, skips = [], {}
    for label, L, R in PAIRS:
        a = atlas[label]
        Q, TRI = a["Q"], a["TRI"]
        n_wrong = len(a["wrong"])
        if Q ** 3 < MIN_SEMANTIC_UNITS or n_wrong < MIN_WRONG_CLASSES:
            skips[label] = (f"skipped: {Q**3} semantic orbit triples "
                            f"(< {MIN_SEMANTIC_UNITS}) or {n_wrong} wrong classes "
                            f"(< {MIN_WRONG_CLASSES})")
            continue
        sel = {"THETA": a["theta_key"], "IDENTITY": a["ident_key"],
               "MEDIAN_WRONG": a["wrong"][len(a["wrong"]) // 2],
               "WORST_WRONG": a["wrong"][-1]}
        # every class tied at the maximum d1: a fixed-distortion probe that
        # asks whether d1 alone determines downstream error
        top = a["classes"][a["wrong"][-1]]["d1"]
        tied = [k for k in a["wrong"] if a["classes"][k]["d1"] == top]
        for i, k in enumerate(tied):
            sel[f"MAXD1_TIE_{i}"] = k
        fl = side_features(*L, a["left"])
        frr = side_features(*R, a["right"])
        uL, XL, yL = triple_rows(a["left"], fl, a["ML"], Q)
        uR, XR, yR = triple_rows(a["right"], frr, a["MR"], Q)
        exactL = {t: float(a["ML"][t]) for t in TRI}
        const = float(np.median([exactL[t] for t in TRI]))
        for seed in RIDGE_SEEDS:
            rng = np.random.default_rng(seed)
            for frac in RIDGE_FRACTIONS:
                nR = max(4, int(round(len(XR) * frac / 100)))
                pick = rng.choice(len(XR), nR, replace=False)
                teacher = ridge_fit(XR[pick], yR[pick])
                hatR = unit_means(ridge_pred(teacher, XR), uR, sorted(set(uR)))
                # one student split per (seed, fraction), shared by every
                # alignment, so the comparison is paired
                nL = max(4, int(round(len(XL) * frac / 100)))
                pk2 = rng.choice(len(XL), nL, replace=False)
                for name, pi in sel.items():
                    pl = {t: hatR[ap(t, pi)] for t in TRI}
                    ypl = np.array([pl[u] for u in uL], float)
                    student = ridge_fit(XL[pk2], ypl[pk2])
                    mu = unit_means(ridge_pred(student, XL), uL, TRI)
                    rows.append({
                        "pair": label, "alignment": name, "class": str(pi),
                        "seed": seed, "fraction_pct": frac,
                        "d0": float(a["classes"][pi]["d0"]),
                        "d1": float(a["classes"][pi]["d1"]),
                        "d2": a["classes"][pi]["d2"],
                        "pseudo_mae": float(np.mean([abs(pl[t] - exactL[t]) for t in TRI])),
                        "student_mae": float(np.mean([abs(mu[t] - exactL[t]) for t in TRI])),
                        "const_baseline_mae": float(np.mean([abs(const - exactL[t]) for t in TRI])),
                    })
    return rows, skips


# --------------------------------------------------------------------------
# outputs
# --------------------------------------------------------------------------

def write_all(atlas, cert_rows, hashes, cap_rows, ratios, ridge_rows, skips, log, t0):
    def cw(name, rows, fields):
        with (OUT / name).open("w", newline="") as fh:
            wr = csv.DictWriter(fh, fields); wr.writeheader(); wr.writerows(rows)

    w("certified_pairs.json", {"gates_required": ["affine_PASS", "primary_alcove_CERTIFIED",
                                                  "cominimal_map_well_defined",
                                                  "cominimal_map_bijective", "orbit_fusion_PASS"],
                               "artifact_sha256": hashes, "pairs": cert_rows})

    iface = {}
    for label, L, R in PAIRS:
        a = atlas[label]
        iface[label] = {
            "left": {"theory": f"SU({L[0]})_{L[1]}", "local_primary_count": a["P_L"],
                     "semantic_orbit_count": a["Q"], "orbit_size_multiset": a["orbit_sizes_L"],
                     "simple_current_action_free": a["free_L"]},
            "right": {"theory": f"SU({R[0]})_{R[1]}", "local_primary_count": a["P_R"],
                      "semantic_orbit_count": a["Q"], "orbit_size_multiset": a["orbit_sizes_R"],
                      "simple_current_action_free": a["free_R"]},
            "Q_L_equals_Q_R": True,
            "fusion_tensor_entries": a["Q"] ** 3,
            "coefficient_domain": "Fraction (exact); integrality verified, not assumed",
            "all_coefficients_integral": a["integral"],
            "max_verlinde_rounding_residual": a["max_rounding_residual"],
            "rounding_tolerance": ROUND_TOL,
            "distinct_values_left": sorted({str(v) for v in a["ML"].values()}),
            "distinct_values_right": sorted({str(v) for v in a["MR"].values()}),
            "theta": list(a["theta"]),
            "theta_is_identity_permutation": a["theta"] == tuple(range(a["Q"])),
            "theta_intertwine_mismatches": a["intertwine_mismatches"],
        }
    w("semantic_interfaces.json", iface)

    w("automorphism_groups.json", {
        label: {"Q": atlas[label]["Q"],
                "aut_left_order": len(atlas[label]["autL"]),
                "aut_right_order": len(atlas[label]["autR"]),
                "aut_left_elements": [list(x) for x in atlas[label]["autL"]],
                "aut_right_elements": [list(x) for x in atlas[label]["autR"]],
                "generators_left": [list(x) for x in atlas[label]["genL"]],
                "generators_right": [list(x) for x in atlas[label]["genR"]],
                "generators_independently_verified": atlas[label]["gen_ok"],
                "aut_left_orbit_structure": atlas[label]["aut_orbits"],
                "conjugate_under_theta": atlas[label]["aut_conjugate"]}
        for label, _, _ in PAIRS})

    cw("alignment_complexity.csv", [{
        "pair": label, "Q": atlas[label]["Q"],
        "aut_order": len(atlas[label]["autR"]),
        "alignment_classes_B": atlas[label]["B"],
        "H_align_bits": atlas[label]["H"],
        "n_wrong_classes": len(atlas[label]["wrong"]),
        "min_wrong_d1": fr(min((atlas[label]["classes"][k]["d1"] for k in atlas[label]["wrong"]),
                               default=Fraction(0))),
        "median_wrong_d1": fr(sorted(atlas[label]["classes"][k]["d1"]
                                     for k in atlas[label]["wrong"])[len(atlas[label]["wrong"]) // 2])
        if atlas[label]["wrong"] else "0",
        "max_wrong_d1": fr(max((atlas[label]["classes"][k]["d1"] for k in atlas[label]["wrong"]),
                               default=Fraction(0))),
        "identity_rank": atlas[label]["rank"][atlas[label]["ident_key"]],
        "identity_rank_hi": atlas[label]["rank_hi"][atlas[label]["ident_key"]],
        "identity_d1": fr(atlas[label]["classes"][atlas[label]["ident_key"]]["d1"]),
        "identity_equals_theta": atlas[label]["ident_key"] == atlas[label]["theta_key"],
        "theta_rank": atlas[label]["rank"][atlas[label]["theta_key"]],
        "theta_d1": fr(atlas[label]["classes"][atlas[label]["theta_key"]]["d1"]),
        "m_star": atlas[label]["m_star"],
        "greedy_length": len(atlas[label]["greedy"]),
        "greedy_achieves_m_star": len(atlas[label]["greedy"]) == atlas[label]["m_star"],
        "n_minimum_calibration_sets": atlas[label]["n_min_sets"],
        "random_95pct_scale": atlas[label]["m95"],
    } for label, _, _ in PAIRS],
        ["pair", "Q", "aut_order", "alignment_classes_B", "H_align_bits", "n_wrong_classes",
         "min_wrong_d1", "median_wrong_d1", "max_wrong_d1", "identity_rank", "identity_rank_hi",
         "identity_d1",
         "identity_equals_theta", "theta_rank", "theta_d1", "m_star", "greedy_length",
         "greedy_achieves_m_star", "n_minimum_calibration_sets", "random_95pct_scale"])

    slug = {label: label.replace(" <-> ", "__").replace("(", "").replace(")", "")
            for label, _, _ in PAIRS}
    for label, _, _ in PAIRS:
        a = atlas[label]
        rows = []
        for k in a["order"]:
            v = a["classes"][k]
            rows.append({"pair": label, "class": str(list(k)), "rank_d1": a["rank"][k],
                         "rank_d1_hi": a["rank_hi"][k],
                         "d0": fr(v["d0"]), "d0_float": float(v["d0"]),
                         "d1": fr(v["d1"]), "d1_float": float(v["d1"]),
                         "d2_squared": fr(v["d2sq"]), "d2_float": v["d2"],
                         "n_disagreements": len(v["disagree"]),
                         "is_theta": k == a["theta_key"], "is_identity": k == a["ident_key"],
                         "class_size": len(a["members"][k])})
        cw(f"distortion_spectra/{slug[label]}.csv", rows,
           ["pair", "class", "rank_d1", "rank_d1_hi", "d0", "d0_float", "d1", "d1_float", "d2_squared",
            "d2_float", "n_disagreements", "is_theta", "is_identity", "class_size"])
        cw(f"epsilon_phase_diagrams/{slug[label]}.csv",
           [{"pair": label, "eps_lower": fr(x["eps_lower"]),
             "eps_lower_float": float(x["eps_lower"]),
             "eps_upper": fr(x["eps_upper"]) if x["eps_upper"] is not None else "inf",
             "eps_upper_float": float(x["eps_upper"]) if x["eps_upper"] is not None else "inf",
             "m_eps": x["m_eps"],
             "canonical_calibration_set": str([list(t) for t in x["canonical_calibration_set"]]),
             "n_classes_needing_elimination": x["n_classes_needing_elimination"],
             "n_surviving_classes": x["n_surviving_classes"],
             "worst_surviving_d1": fr(x["worst_surviving_d1"]),
             "worst_surviving_d1_float": float(x["worst_surviving_d1"])} for x in a["phases"]],
           ["pair", "eps_lower", "eps_lower_float", "eps_upper", "eps_upper_float", "m_eps",
            "canonical_calibration_set", "n_classes_needing_elimination",
            "n_surviving_classes", "worst_surviving_d1", "worst_surviving_d1_float"])

    w("exact_calibration.json", {
        label: {"m_star": atlas[label]["m_star"],
                "canonical_minimum_calibration_set": [list(t) for t in atlas[label]["cal_set"]],
                "n_minimum_sets": atlas[label]["n_min_sets"],
                "impossibility_certificate": {
                    "method": "exhaustive enumeration of every subset of each smaller size",
                    "subsets_checked_and_rejected": atlas[label]["infeasible"]},
                "greedy_calibration_set": [list(t) for t in atlas[label]["greedy"]],
                "greedy_length": len(atlas[label]["greedy"]),
                "greedy_achieves_optimum": len(atlas[label]["greedy"]) == atlas[label]["m_star"],
                "survivors_after_canonical_set": 1,
                "first_epsilon_transition": next(
                    (fr(x["eps_lower"]) for x in atlas[label]["phases"][1:]), None),
                "first_epsilon_transition_float": next(
                    (float(x["eps_lower"]) for x in atlas[label]["phases"][1:]), None),
                "m_after_first_transition": (atlas[label]["phases"][1]["m_eps"]
                                             if len(atlas[label]["phases"]) > 1 else None)}
        for label, _, _ in PAIRS})

    cal_fields = ["pair", "m", "mode", "samples", "p_exact_alignment", "p_exact_ci95_lo",
                  "p_exact_ci95_hi", "mean_surviving_classes", "median_surviving_classes",
                  "expected_worst_surviving_d1"] + [f"p_worst_d1_le_{e}" for e in REPORT_EPS]
    cw("random_calibration_curves.csv",
       [{"pair": label, **row} for label, _, _ in PAIRS for row in atlas[label]["curve"]],
       cal_fields)

    cw("architecture_capacity_join.csv", cap_rows, list(cap_rows[0].keys()))
    w("capacity_ratios.json", {"no_aggregate_capacity_scalar": True, "ratios": ratios})

    if ridge_rows:
        cw("ridge_crosspair_sanity.csv", ridge_rows, list(ridge_rows[0].keys()))
    else:
        cw("ridge_crosspair_sanity.csv", [], ["pair", "alignment", "class", "seed",
                                              "fraction_pct", "d0", "d1", "d2", "pseudo_mae",
                                              "student_mae", "const_baseline_mae"])
    return slug


# --------------------------------------------------------------------------
# L. controls
# --------------------------------------------------------------------------

def relabel_check(a):
    """Control 4: simultaneous semantic relabelling of both sides leaves every
    atlas quantity invariant."""
    Q, TRI = a["Q"], a["TRI"]
    rho = tuple((i + 1) % Q for i in range(Q))
    rinv = tuple(rho.index(i) for i in range(Q))
    ML2 = {t: a["ML"][ap(t, rinv)] for t in TRI}
    MR2 = {t: a["MR"][ap(t, rinv)] for t in TRI}
    aut2 = automorphisms(MR2, Q, TRI)
    cls2 = {}
    for pi in itertools.permutations(range(Q)):
        key = min(tuple(s[pi[i]] for i in range(Q)) for s in aut2)
        cls2.setdefault(key, None)
    spec2 = sorted((distortion(ML2, MR2, k, TRI, Q)["d0"],
                    distortion(ML2, MR2, k, TRI, Q)["d1"],
                    distortion(ML2, MR2, k, TRI, Q)["d2sq"]) for k in cls2)
    spec1 = sorted((a["classes"][k]["d0"], a["classes"][k]["d1"], a["classes"][k]["d2sq"])
                   for k in a["classes"])
    wrong2 = [distortion(ML2, MR2, k, TRI, Q)["disagree"] for k in cls2
              if distortion(ML2, MR2, k, TRI, Q)["d1"] != 0]
    m2, _, _, _ = min_hitting_set(wrong2, TRI)
    return {"relabelling": list(rho), "aut_order_invariant": len(aut2) == len(a["autR"]),
            "n_classes_invariant": len(cls2) == a["B"],
            "distortion_spectrum_invariant": spec1 == spec2,
            "m_star_invariant": m2 == a["m_star"]}


def controls(atlas, cert_rows, ridge_rows):
    c = {}
    c["1_theta_intertwines_full_tensor"] = {
        label: atlas[label]["intertwine_mismatches"] == 0 for label, _, _ in PAIRS}
    c["2_aut_groups_conjugate_under_theta"] = {
        label: atlas[label]["aut_conjugate"] for label, _, _ in PAIRS}
    inv = {}
    for label, _, _ in PAIRS:
        a = atlas[label]
        ok = True
        for key, mem in a["members"].items():
            ref = a["classes"][key]
            for pi in mem:
                d = distortion(a["ML"], a["MR"], pi, a["TRI"], a["Q"])
                if (d["d0"], d["d1"], d["d2sq"]) != (ref["d0"], ref["d1"], ref["d2sq"]):
                    ok = False
        inv[label] = ok
    c["3_distortion_invariant_across_class_representatives"] = inv
    c["4_simultaneous_relabelling_invariance"] = {
        label: relabel_check(atlas[label]) for label, _, _ in PAIRS}

    # 5. reproduce commit 30e5caf for SU(3)_4 <-> SU(4)_3
    prev = ROOT / "campaigns" / "level_rank_alignment_distortion_v1" / "alignment_distortion.csv"
    a = atlas["SU(3)_4 <-> SU(4)_3"]
    shuf = (1, 2, 0, 4, 3)
    shuf_key = min(tuple(s[shuf[i]] for i in range(5)) for s in a["autR"])
    repro = {"theta": list(a["theta"]) == [0, 1, 3, 2, 4], "B": a["B"] == 60,
             "identity_rank": a["rank"][a["ident_key"]] == 2,
             "identity_d1": float(a["classes"][a["ident_key"]]["d1"]) == 0.208,
             "shuffled_rank_band": [a["rank"][shuf_key], a["rank_hi"][shuf_key]] == [25, 28],
             "shuffled_rank_band_value": [a["rank"][shuf_key], a["rank_hi"][shuf_key]],
             "shuffled_d1": float(a["classes"][shuf_key]["d1"]) == 0.528,
             "max_wrong_d1": float(a["classes"][a["wrong"][-1]]["d1"]) == 0.608,
             "m_star": a["m_star"] == 3}
    if prev.exists():
        old = {r["class"]: float(r["d1"]) for r in csv.DictReader(prev.open())}
        new = {str(tuple(k)): float(v["d1"]) for k, v in a["classes"].items()}
        repro["previous_csv_rows"] = len(old)
        repro["d1_multiset_matches_previous"] = (sorted(round(x, 12) for x in old.values())
                                                 == sorted(round(x, 12) for x in new.values()))
    c["5_reproduces_commit_30e5caf"] = repro

    hs = {}
    for label, _, _ in PAIRS:
        a = atlas[label]
        sets = [a["classes"][k]["disagree"] for k in a["wrong"]]
        hs[label] = {
            "canonical_set_hits_every_wrong_class": all(set(a["cal_set"]) & s for s in sets),
            "survivors_is_exactly_theta": survivors(a["classes"], a["cal_set"]) == [a["theta_key"]],
            "smaller_sizes_exhaustively_rejected": a["infeasible"],
            "no_set_of_size_m_minus_1_works": all(
                not all(set(cb) & s for s in sets)
                for cb in itertools.combinations(a["TRI"], max(a["m_star"] - 1, 0)))
            if a["m_star"] >= 1 else True}
    c["6_hitting_set_certificate_independently_verified"] = hs

    src = (ROOT / "scripts" / "run_level_rank_alignment_atlas_v1.py").read_text()
    import ast as _ast
    tree = _ast.parse(src)
    for node in _ast.walk(tree):
        if isinstance(node, (_ast.FunctionDef, _ast.Module, _ast.ClassDef)):
            b = node.body
            if b and isinstance(b[0], _ast.Expr) and isinstance(b[0].value, _ast.Constant):
                b[0].value.value = ""
    stripped = _ast.unparse(tree)
    # built at runtime so the detector's own literals cannot trip it
    probes = ["neural " + s for s in ("tensor", "fusion", "orbit", "alignment",
                                      "distortion", "duality", "primary sector is")]
    low = stripped.lower()
    bad = [s for s in probes if s in low]
    c["7_no_backend_quantity_called_neural"] = {"offending_phrases": bad,
                                                "probes_checked": len(probes),
                                                "pass": not bad,
                                                "note": ("'neural affine/primary certification' "
                                                         "names a frozen backend artifact and is "
                                                         "quoted, never asserted of a tensor")}
    certified = {r["pair"] for r in cert_rows if r["all_gates_PASS"]}
    c["8_no_uncertified_pair_in_atlas"] = {
        "atlas_pairs": sorted(atlas), "certified_pairs": sorted(certified),
        "pass": set(atlas) <= certified and len(atlas) == len(PAIRS)}

    def ok(x):
        if isinstance(x, bool): return x
        if isinstance(x, dict):
            return all(ok(v) for k, v in x.items()
                       if k not in ("offending_phrases", "note", "atlas_pairs",
                                    "certified_pairs", "smaller_sizes_exhaustively_rejected",
                                    "relabelling", "previous_csv_rows", "probes_checked",
                                    "shuffled_rank_band_value"))
        if isinstance(x, list): return True
        return True
    c["all_controls_pass"] = all(ok(v) for k, v in c.items())
    return c


def run() -> int:
    atlas, cert_rows, hashes, cap_rows, ratios, log, t0 = main()
    ridge_rows, skips = ridge_sanity(atlas)
    print(f"  part K: {len(ridge_rows)} ridge rows; skipped {list(skips)}", flush=True)
    ctrl = controls(atlas, cert_rows, ridge_rows)
    print(f"  controls all pass: {ctrl['all_controls_pass']}", flush=True)
    write_all(atlas, cert_rows, hashes, cap_rows, ratios, ridge_rows, skips, log, t0)

    # ordering sanity for part K
    MAIN = ["THETA", "IDENTITY", "MEDIAN_WRONG", "WORST_WRONG"]
    order_ok = {}
    for label in sorted({r["pair"] for r in ridge_rows}):
        sub = [r for r in ridge_rows if r["pair"] == label]
        agg, d1s = {}, {}
        for r in sub:
            agg.setdefault(r["alignment"], []).append(r["student_mae"])
            d1s[r["alignment"]] = r["d1"]
        means = {k: float(np.mean(v)) for k, v in agg.items()}
        names = sorted(MAIN, key=lambda k: d1s[k])
        # fixed-distortion probe: every class tied at the maximum wrong d1
        tie = sorted(k for k in means if k.startswith("MAXD1_TIE"))
        tie_vals = [means[k] for k in tie]
        order_ok[label] = {
            "mean_student_mae": {k: means[k] for k in MAIN}, "d1": {k: d1s[k] for k in MAIN},
            "mean_pseudo_mae": {k: float(np.mean([r["pseudo_mae"] for r in sub
                                                  if r["alignment"] == k])) for k in MAIN},
            "const_baseline_mae": sub[0]["const_baseline_mae"],
            "d1_order": names,
            # learnability gate: if even the certified alignment cannot beat the
            # MAE-optimal constant predictor, this pair's downstream ordering
            # carries no information and is not interpreted
            "theta_beats_constant_baseline": means["THETA"] < sub[0]["const_baseline_mae"],
            "mae_preserves_d1_order": all(means[names[i]] <= means[names[i + 1]] + 1e-12
                                          for i in range(len(names) - 1)),
            "zero_vs_wrong_separated": (max(means[k] for k in names[:2])
                                        < min(means[k] for k in names[2:]) - 1e-12),
            "fixed_d1_probe": {"d1": d1s[tie[0]] if tie else None, "n_tied_classes": len(tie),
                               "student_mae": tie_vals,
                               "spread": (max(tie_vals) - min(tie_vals)) if tie else 0.0}}

    summary = {
        "campaign_id": "level_rank_alignment_atlas_v1",
        "runtime_seconds": time.time() - t0,
        "pairs": {label: {
            "Q": atlas[label]["Q"],
            "aut_order": len(atlas[label]["autR"]),
            "alignment_classes": atlas[label]["B"],
            "H_align_bits": atlas[label]["H"],
            "theta": list(atlas[label]["theta"]),
            "theta_is_identity_permutation": atlas[label]["theta"] == tuple(range(atlas[label]["Q"])),
            "wrong_d1_min": fr(min(atlas[label]["classes"][k]["d1"] for k in atlas[label]["wrong"])),
            "wrong_d1_median": fr(sorted(atlas[label]["classes"][k]["d1"]
                                         for k in atlas[label]["wrong"])[len(atlas[label]["wrong"]) // 2]),
            "wrong_d1_max": fr(max(atlas[label]["classes"][k]["d1"] for k in atlas[label]["wrong"])),
            "identity_rank": atlas[label]["rank"][atlas[label]["ident_key"]],
        "identity_rank_hi": atlas[label]["rank_hi"][atlas[label]["ident_key"]],
            "identity_equals_theta": atlas[label]["ident_key"] == atlas[label]["theta_key"],
            "m_star": atlas[label]["m_star"],
            "greedy_length": len(atlas[label]["greedy"]),
            "first_eps_transition": next((fr(x["eps_lower"]) for x in atlas[label]["phases"][1:]), None),
            "m_after_first_transition": (atlas[label]["phases"][1]["m_eps"]
                                         if len(atlas[label]["phases"]) > 1 else None),
            "random_95pct_scale": atlas[label]["m95"],
            "cheaper_local_presentation": ratios[label]["cheaper_local_presentation"],
            "lower_rank_side": ratios[label]["lower_rank_side"],
            "simple_current_free": [atlas[label]["free_L"], atlas[label]["free_R"]],
        } for label, _, _ in PAIRS},
        "family_statements": {
            "every_pair_has_nonzero_alignment_entropy": all(atlas[l]["H"] > 0 for l, _, _ in PAIRS),
            "every_pair_requires_nonzero_generic_calibration": all(
                atlas[l]["m_star"] >= 1 for l, _, _ in PAIRS),
            "theta_uniquely_zero_modulo_automorphisms": all(
                sum(1 for k in atlas[l]["classes"] if atlas[l]["classes"][k]["d1"] == 0) == 1
                for l, _, _ in PAIRS),
            "identity_equals_theta_in": [l for l, _, _ in PAIRS
                                         if atlas[l]["ident_key"] == atlas[l]["theta_key"]],
            "greedy_achieves_m_star_everywhere": all(
                len(atlas[l]["greedy"]) == atlas[l]["m_star"] for l, _, _ in PAIRS),
            "task_tolerant_m_drops_below_m_star_in": [
                l for l, _, _ in PAIRS
                if len(atlas[l]["phases"]) > 1 and atlas[l]["phases"][1]["m_eps"] < atlas[l]["m_star"]],
            "lower_rank_side_cheaper_everywhere": all(
                ratios[l]["cheaper_local_presentation"] == ratios[l]["lower_rank_side"]
                for l, _, _ in PAIRS),
            "simple_current_action_free_everywhere": all(
                atlas[l]["free_L"] and atlas[l]["free_R"] for l, _, _ in PAIRS),
        },
        "ridge_sanity": {"no_mlp": True, "skips": skips, "skip_criterion":
                         f"Q^3 < {MIN_SEMANTIC_UNITS} semantic orbit triples, or "
                         f"< {MIN_WRONG_CLASSES} wrong alignment classes",
                         "per_pair": order_ok},
        "controls": ctrl,
        "no_duality_claimed": True,
        "no_scaling_law_claimed_from_four_pairs": True,
        "progress_log": log,
    }
    w("summary.json", summary)
    w("manifest.json", {
        "campaign_id": "level_rank_alignment_atlas_v1",
        "base_commit": "30e5caf",
        "pairs": [{"label": l, "left_NK": list(L), "right_NK": list(R)} for l, L, R in PAIRS],
        "backend_artifact_sha256": hashes,
        "frozen_capacity_campaign": "campaigns/level_rank_capacity_v1",
        "coefficient_domain": "exact Fraction after a certified integer-rounding check",
        "rounding_tolerance": ROUND_TOL,
        "max_rounding_residual_over_all_pairs": max(
            atlas[l]["max_rounding_residual"] for l, _, _ in PAIRS),
        "exact_subset_enumeration_limit": EXACT_LIMIT,
        "monte_carlo": {"samples": MC_SAMPLES, "seed": MC_SEED},
        "ridge_settings": {"alpha": RIDGE_ALPHA, "fractions": RIDGE_FRACTIONS,
                           "seeds": RIDGE_SEEDS, "features": "full_local",
                           "no_mlp": True, "no_new_training_sweep": True},
    })
    print(f"  wrote {OUT}  runtime {time.time()-t0:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(run())
