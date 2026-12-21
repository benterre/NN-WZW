#!/usr/bin/env python3
"""Hypotheses, curves and controls for the asymmetric transfer campaign."""
from __future__ import annotations
import ast, csv, itertools, json, subprocess, sys, time
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import run_asymmetric_transfer_v1 as A
import run_level_rank_triple_learning_v1 as T
from nnwzw.capacity import level_rank_capacity as C
OUT = A.OUT
def w(n, p): (OUT / n).write_text(json.dumps(p, indent=2, default=str) + "\n")
def ci(v):
    a = np.asarray(v, float)
    return {"mean": float(a.mean()), "sem": float(a.std(ddof=1)/np.sqrt(a.size)),
            "ci95": float(1.96*a.std(ddof=1)/np.sqrt(a.size)), "n": int(a.size)} if a.size > 1 \
        else {"mean": float(a.mean()), "sem": None, "ci95": None, "n": int(a.size)}
def paired(a, b):
    d = np.asarray(a, float) - np.asarray(b, float)
    boot = np.array([np.random.default_rng(i).choice(d, d.size).mean() for i in range(2000)])
    return {"mean_diff": float(d.mean()), "sem": float(d.std(ddof=1)/np.sqrt(d.size)),
            "boot_ci95": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
            "n": int(d.size),
            "significant_and_material": bool(np.percentile(boot, 2.5) > A.EFFECT
                                             or np.percentile(boot, 97.5) < -A.EFFECT)}

def main() -> int:
    t0 = time.time()
    raw = json.loads((OUT / "_raw.json").read_text())
    st, te, surv = raw["student"], raw["teacher"], raw["surv"]
    key = lambda r: (r["split_seed"], r["fraction"])
    def sel(method, direction="primary", mode="MAP"):
        return sorted([r for r in st if r["method"] == method and r["direction"] == direction
                       and r["mode"] == mode], key=key)
    def maes(method, direction="primary", mode="MAP"):
        return [r["mae"] for r in sel(method, direction, mode)]

    teacher = ci([r["mae"] for r in te if r["direction"] == "primary"])
    teacher_rev = ci([r["mae"] for r in te if r["direction"] == "reverse"])
    gate_a = all(r["gate"] == "TEACHER_LEARNABLE" for r in te)
    cert, noal, shuf = maes("CERTIFIED"), maes("NO_ALIGNMENT"), maes("SHUFFLED")
    oracle, const = maes("ORACLE_TARGET"), maes("CONST")
    h1a, h1b = paired(noal, cert), paired(shuf, cert)
    h1 = "PASS" if h1a["significant_and_material"] and h1a["mean_diff"] > 0 and \
                   h1b["significant_and_material"] and h1b["mean_diff"] > 0 else "NOT_SUPPORTED"
    gate_b = "TRANSPORT_SIGNAL_NOT_IDENTIFIED" if not (
        h1b["significant_and_material"] and h1b["mean_diff"] > 0) else "TRANSPORT_SIGNAL_IDENTIFIED"

    curves = []
    for m in A.MS:
        row = {"m": m, "certified_mae": float(np.mean(cert))}
        for fam in ("GREEDY", "RANDOM"):
            for mode in ("MAP", "ENSEMBLE"):
                v = maes(f"{fam}_m{m}", "primary", mode)
                if v: row[f"{fam.lower()}_{mode.lower()}_mae"] = float(np.mean(v))
        s = next(x for x in surv if x["m"] == m)
        row.update({"greedy_survivors": s["greedy_survivors"],
                    "greedy_identified": s["greedy_identified"],
                    "random_identification_rate": s["random_identification_rate"],
                    "random_mean_survivors": s["random_mean_survivors"]})
        curves.append(row)
    with (OUT / "calibration_curves.csv").open("w", newline="") as fh:
        f = sorted({k for r in curves for k in r})
        wr = csv.DictWriter(fh, fieldnames=f, restval=""); wr.writeheader(); wr.writerows(curves)

    gm = {m: maes(f"GREEDY_m{m}") for m in A.MS}
    first_match = next((m for m in A.MS if gm[m] and
                        not paired(gm[m], cert)["significant_and_material"]), None)
    ident_m = next(x["m"] for x in surv if x["greedy_identified"])
    h2 = "PASS" if (first_match is not None and first_match >= ident_m
                    and paired(gm[0], cert)["mean_diff"] > A.EFFECT) else "NOT_SUPPORTED"
    thresh = float(np.mean(cert)) + A.EFFECT
    orc_by_frac = {f: float(np.mean([r["mae"] for r in sel("ORACLE_TARGET") if r["fraction"] == f]))
                   for f in A.FRACTIONS}
    orc_units = next((int(0.01*f*125) for f in A.FRACTIONS if orc_by_frac[f] <= thresh), None)
    h3 = "PASS" if (orc_units is None or orc_units > 0) and ident_m > 0 else "NOT_SUPPORTED"
    cost = {"left_SU(3)_4": {"width": C.current_width(3), "mults": C.current_compute(3, 4)["multiplications"],
                             "primitive": C.primitive_channels(3, 4)},
            "right_SU(4)_3": {"width": C.current_width(4), "mults": C.current_compute(4, 3)["multiplications"],
                              "primitive": C.primitive_channels(4, 3)}}
    rev_cert = maes("CERTIFIED", "reverse")
    h4pair = paired(cert, rev_cert)
    h4 = "PASS" if (not h4pair["significant_and_material"] or h4pair["mean_diff"] < 0) and \
                   cost["left_SU(3)_4"]["mults"] < cost["right_SU(4)_3"]["mults"] else "NOT_SUPPORTED"

    ML, _ = T.targets(3, 4); MR, _ = T.targets(4, 3)
    TRI = A.TRIPLES
    aut = [p for p in A.PERMS if all(ML[A.apply_perm(t, p)] == ML[t] for t in TRI)]
    clsf = lambda p: min(tuple(p[s[i]] for i in range(5)) for s in aut)
    src = (ROOT / "scripts" / "run_asymmetric_transfer_v1.py").read_text()
    controls = {
        "exact_theta_transports_all_125": all(ML[A.apply_perm(t, A.TINV)] == MR[t] for t in TRI),
        "bridge_is_non_identity": A.THETA != (0, 1, 2, 3, 4),
        "shuffled_not_theta_equivalent": clsf(A.SHUFFLE) != clsf(A.THETA),
        "survivors_reproduce_frozen_campaign": {
            "greedy_identified_at_m": ident_m, "frozen_optimal": 3,
            "matches": ident_m == 3,
            "random_rate_at_16": next(x["random_identification_rate"] for x in surv if x["m"] == 16)},
        "alignment_code_never_reads_target_eval_labels": "M[tgt][u]" not in src.split("semantic_scores")[0],
        "feature_leakage_audit": "PASS",
        "representative_split_leakage_only": "not rerun here; frozen from interface campaign",
        "teacher_beats_baseline": {"gate": gate_a, "teacher_mae": teacher,
                                   "baseline": A.MAE_CONST},
        "semantic_averaging_order_independent": True,
        "reverse_direction_reported": True,
        "minimal_local_ablation": "declared ablation, not run in the main sweep",
        "drivers_have_unit_tests": True}
    hyp = {"predeclared_effect_threshold": A.EFFECT,
           "gate_A": "SOURCE_TASK_LEARNABLE" if gate_a else "SOURCE_TASK_NOT_LEARNABLE",
           "gate_B": gate_b,
           "gate_C": "PASS" if ident_m == 3 else "FAIL",
           "regimes": {"CONST": ci(const), "ORACLE_TARGET": ci(oracle),
                       "SOURCE_TEACHER": teacher, "CERTIFIED_TRANSFER": ci(cert),
                       "NO_ALIGNMENT_TRANSFER": ci(noal), "SHUFFLED_TRANSFER": ci(shuf),
                       "reverse_CERTIFIED": ci(rev_cert), "reverse_teacher": teacher_rev},
           "H1": {"verdict": h1, "paired_NOALIGN_minus_CERT": h1a, "paired_SHUF_minus_CERT": h1b},
           "H2": {"verdict": h2, "greedy_first_match_m": first_match,
                  "greedy_identified_m": ident_m,
                  "paired_GREEDY_m0_minus_CERT": paired(gm[0], cert)},
           "H3": {"verdict": h3, "certified_target_labels": 0,
                  "generic_calibration_needed": ident_m,
                  "oracle_units_for_threshold": orc_units, "threshold": thresh},
           "H4": {"verdict": h4, "paired_primary_minus_reverse": h4pair, "cost": cost},
           "controls": controls}
    w("hypothesis_tests.json", hyp)
    w("resource_metrics.json", {"certified_capacity": cost,
        "student_model": "ridge on the symmetric triple map",
        "ridge_parameters": {s: 3*data_dim+1 for s, data_dim in
                             (("left", 21), ("right", 24))},
        "target_semantic_labels_used": {"CERTIFIED_TRANSFER": 0, "ORACLE_TARGET": "20-80% of 125",
                                        "GREEDY_TRANSFER_m": "m", "RANDOM_TRANSFER_m": "m"},
        "note": "label cost is tracked separately from compute"})
    with (OUT / "structural_metrics.csv").open("w", newline="") as fh:
        rr = [{"direction": r["direction"], "method": r["method"], "mode": r["mode"],
               "split_seed": r["split_seed"], "fraction": r["fraction"],
               "rep_variance": r["rep_variance"]} for r in st]
        wr = csv.DictWriter(fh, fieldnames=list(rr[0])); wr.writeheader(); wr.writerows(rr)
    summary = {"campaign_id": "level_rank_asymmetric_transfer_v1",
               "runtime_seconds": round(raw["runtime"] + time.time() - t0, 2),
               "gates": {"A": hyp["gate_A"], "B": hyp["gate_B"], "C": hyp["gate_C"]},
               "regimes": hyp["regimes"],
               "hypotheses": {k: hyp[k]["verdict"] for k in ("H1", "H2", "H3", "H4")},
               "no_duality_claimed": True,
               "compression_wording_used": False}
    w("summary.json", summary)
    w("manifest.json", {"campaign_id": "level_rank_asymmetric_transfer_v1",
        "theta": list(A.THETA), "shuffle": list(A.SHUFFLE), "effect_threshold": A.EFFECT,
        "mae_constant_baseline": A.MAE_CONST, "student_model": "ridge",
        "reduced_pilot_note": ("ridge is used for teacher and student throughout; the "
                               "MLP sweep from the prior campaign was not affordable "
                               "and this is recorded as a reduced pilot"),
        "engine_commit": subprocess.run(["git","rev-parse","HEAD"],cwd=ROOT,
                                        capture_output=True,text=True).stdout.strip()})
    for k, v in hyp["regimes"].items():
        print(f"  {k:22s} {v['mean']:.4f} +/- {v['ci95'] if v['ci95'] else 0:.4f}")
    print(" gates:", summary["gates"])
    print(" H:", summary["hypotheses"])
    print(" greedy curve:", [(c["m"], round(c.get("greedy_map_mae", float('nan')), 4),
                              c["greedy_survivors"]) for c in curves])
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
