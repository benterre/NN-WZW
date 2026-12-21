#!/usr/bin/env python3
"""T1: direct low-temperature exponent audit.  No machine learning.

Asks one question: is W1B's 2CK mismatch explained by having fitted an
asymptotic law outside its asymptotic temperature window?

W1B trained on T >= 18 mK.  This audit uses ONLY the three coldest Benchmark F
temperatures -- 7.899, 9.464, 12.052 mK -- and never touches T >= 18 mK.

Fixed-point conductances are independently predicted theory values taken from
the cited sources, not fitted to these measurements:

    G_2CK = e^2/h                     Furusaki & Matveev, PRB 52, 16676 (1995)
    G_3CK = 2 sin^2(pi/5) e^2/h       Yi & Kane, PRB 57, R5579 (1998)
                                      ~ 0.690983, quoted as the predicted 3CK
                                      fixed point in Iftikhar et al. (2018)

Both follow the pattern G_NCK = 2 sin^2(pi/(N+2)) e^2/h.

Predicted asymptotic approach laws, also from the cited theory:
    Delta G ~ T      for 2CK   (Furusaki & Matveev; Mitchell 2016; Landau 2017)
    Delta G ~ T^2/5  for 3CK   (Affleck & Ludwig 1993; Cox & Zawadowski 1998)

The effective exponent

    alpha_eff(Ti, Tj) = log[dG(Tj)/dG(Ti)] / log(Tj/Ti)

is independent of T_K by construction -- any multiplicative scale cancels in the
ratio -- so no Kondo temperature is used, fitted or otherwise.
"""
from __future__ import annotations

import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import brentq

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from nnwzw.levelrank import cli  # noqa: E402

DERIVED = ROOT / "external_data" / "derived"

COLD_mK = [7.899, 9.464, 12.052]
WARM_EXCLUDED_ABOVE_mK = 18.0
G_STAR = {2: 2 * math.sin(math.pi / 4) ** 2,      # 1.0
          3: 2 * math.sin(math.pi / 5) ** 2}      # 0.690983...
PREDICTED_ALPHA = {2: 1.0, 3: 0.4}
CONTROLS = {2: {"bcft_selection_alpha_1": 1.0, "affine_lio_alpha_1_2": 0.5},
            3: {"affine_lio_alpha_2_5": 0.4, "wrong_alpha_1": 1.0,
                "wrong_alpha_4_5": 0.8}}
#: selection criterion quoted by the source paper for its own exponent figure
SOURCE_PROXIMITY_CRITERION = 0.25
BOOTSTRAP = 10000
SEED = 20260909


def load_cold():
    with (DERIVED / "benchmark_F_measurements.csv").open() as fh:
        rows = list(csv.DictReader(fh))
    out = []
    for r in rows:
        T = float(r["T_canonical_mK"])
        if T >= WARM_EXCLUDED_ABOVE_mK:
            continue
        if not any(abs(T - c) < 1e-6 for c in COLD_mK):
            continue
        out.append(dict(cfg=r["configuration_id"], k=int(r["k"]),
                        tau=float(r["tau1"]), T=T, G=float(r["G"])))
    return out


def three_point_alpha(Ts, Gs):
    """G*-free effective exponent.

    With G(T) = G* + A T^alpha and three temperatures there are three unknowns,
    so alpha is determined algebraically without assuming any fixed point:

        (G2 - G1) / (G3 - G2) = (T2^a - T1^a) / (T3^a - T2^a)
    """
    (t1, t2, t3), (g1, g2, g3) = Ts, Gs
    lhs = (g2 - g1) / (g3 - g2) if abs(g3 - g2) > 1e-15 else None
    if lhs is None or lhs <= 0:
        return None

    def f(a):
        num, den = t2 ** a - t1 ** a, t3 ** a - t2 ** a
        if abs(den) < 1e-300:
            return 1e6
        return num / den - lhs
    lo, hi = 1e-4, 6.0
    try:
        if f(lo) * f(hi) > 0:
            return None
        return float(brentq(f, lo, hi, xtol=1e-10))
    except (ValueError, ZeroDivisionError):
        return None


def boot_ci(vals, seed=SEED, n=BOOTSTRAP):
    v = np.asarray([x for x in vals if x is not None and np.isfinite(x)], float)
    if len(v) < 2:
        return dict(n=len(v), median=None, mean=None, ci95=None)
    rng = np.random.default_rng(seed)
    b = np.array([rng.choice(v, len(v), replace=True).mean() for _ in range(n)])
    return dict(n=int(len(v)), median=float(np.median(v)), mean=float(v.mean()),
                ci95=[float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))],
                iqr=[float(np.percentile(v, 25)), float(np.percentile(v, 75))])


def main(argv=None) -> int:
    parser = cli.build_parser("T1 low-temperature exponent audit (no ML).",
                              cli.EXACT_CHEAP,
                              "campaigns/wzw_realdata_benchmark_v1/t1")
    args = parser.parse_args(argv)
    started = cli.announce(args, "T1 exponent audit")
    if cli.guard_output(args, "t1_results.json"):
        return 0
    rows = load_cold()
    assert {r["T"] for r in rows} == set(COLD_mK)

    by_cfg = defaultdict(list)
    for r in rows:
        by_cfg[r["cfg"]].append(r)

    per_config, pair_alphas = [], defaultdict(lambda: defaultdict(list))
    for cfg, rs in sorted(by_cfg.items()):
        rs = sorted(rs, key=lambda r: r["T"])
        if len(rs) != 3:
            continue
        k = rs[0]["k"]
        gstar = G_STAR[k]
        Ts = [r["T"] for r in rs]
        Gs = [r["G"] for r in rs]
        dG = [abs(g - gstar) for g in Gs]
        proximity = abs(Gs[0] - gstar) / gstar          # |1 - G/G*| at coldest T
        near = proximity < SOURCE_PROXIMITY_CRITERION
        pw = {}
        for i, j in ((0, 1), (1, 2), (0, 2)):
            if dG[i] > 0 and dG[j] > 0:
                a = math.log(dG[j] / dG[i]) / math.log(Ts[j] / Ts[i])
                pw[f"{Ts[i]}->{Ts[j]}"] = a
                pair_alphas[k][f"{Ts[i]}->{Ts[j]}"].append((a, near))
        free = three_point_alpha(Ts, Gs)
        rec = dict(configuration_id=cfg, k=k, tau=rs[0]["tau"],
                   G_star_used=gstar, G_cold=Gs, delta_G=dG,
                   proximity_to_fixed_point=proximity,
                   within_source_criterion=bool(near),
                   pairwise_alpha=pw,
                   alpha_mean_pairwise=float(np.mean(list(pw.values()))) if pw else None,
                   alpha_three_point_Gstar_free=free)
        per_config.append(rec)

    def summarise(k, key, near_only):
        vals = [c[key] for c in per_config
                if c["k"] == k and (c["within_source_criterion"] or not near_only)
                and c.get(key) is not None]
        return boot_ci(vals)

    dists = {}
    for k in (2, 3):
        dists[f"k{k}"] = dict(
            all_tunings=dict(
                pairwise_mean=summarise(k, "alpha_mean_pairwise", False),
                three_point_Gstar_free=summarise(k, "alpha_three_point_Gstar_free",
                                                 False)),
            within_source_criterion=dict(
                n_tunings=sum(1 for c in per_config
                              if c["k"] == k and c["within_source_criterion"]),
                pairwise_mean=summarise(k, "alpha_mean_pairwise", True),
                three_point_Gstar_free=summarise(k, "alpha_three_point_Gstar_free",
                                                 True)),
            predicted_alpha=PREDICTED_ALPHA[k],
            controls=CONTROLS[k])

    def compare(k, near_only=True):
        s = dists[f"k{k}"]["within_source_criterion" if near_only
                           else "all_tunings"]["pairwise_mean"]
        out = {}
        if s["ci95"]:
            lo, hi = s["ci95"]
            for name, a in CONTROLS[k].items():
                out[name] = dict(alpha=a, inside_ci95=bool(lo <= a <= hi),
                                 distance_from_mean=float(s["mean"] - a))
        return out

    verdicts = {f"k{k}": compare(k) for k in (2, 3)}

    # Does the cold window recover the published ordering that W1B's warm
    # window did not?
    k2 = dists["k2"]["within_source_criterion"]["pairwise_mean"]
    k3 = dists["k3"]["within_source_criterion"]["pairwise_mean"]
    cold_supports_2ck_alpha1 = bool(
        k2["ci95"] and abs(k2["mean"] - 1.0) < abs(k2["mean"] - 0.5))
    cold_supports_3ck_alpha25 = bool(
        k3["ci95"] and abs(k3["mean"] - 0.4) < abs(k3["mean"] - 1.0))
    if cold_supports_2ck_alpha1:
        status = "ASYMPTOTIC_WINDOW_MISMATCH"
        reading = ("the cold window recovers the published 2CK exponent that "
                   "the W1B warm window did not, so the W1B 2CK result is a "
                   "window effect, not a contradiction of the BCFT selection rule")
    else:
        status = "COLD_WINDOW_ALSO_DISAGREES"
        reading = ("the cold window does not recover alpha_2 = 1 either, so the "
                   "W1B 2CK mismatch is not explained by the fitting window "
                   "alone on this data")

    payload = dict(
        campaign="t1_low_temperature_exponent_audit", machine_learning_used=False,
        temperatures_mK=COLD_mK, warm_rows_used=False,
        fixed_points=dict(
            formula="G_NCK = 2 sin^2(pi/(N+2)) e^2/h",
            G_2CK=G_STAR[2], G_3CK=G_STAR[3],
            provenance=("independently predicted theory values quoted from the "
                        "cited sources, not fitted to these measurements"),
            sources=["Furusaki & Matveev, Phys. Rev. B 52, 16676 (1995) -- "
                     "G_2CK = e^2/h",
                     "Yi & Kane, Phys. Rev. B 57, R5579 (1998) -- "
                     "G_3CK = 2 sin^2(pi/5) e^2/h",
                     "quoted as the predicted fixed points in Iftikhar et al., "
                     "Science 360, 1315 (2018), supplementary text"]),
        predicted_laws=dict(
            k2="Delta G ~ T (Furusaki & Matveev; Mitchell 2016; Landau 2017)",
            k3="Delta G ~ T^{2/5} (Affleck & Ludwig 1993; Cox & Zawadowski 1998)"),
        T_K_used=False,
        alpha_is_T_K_free="any multiplicative scale cancels in the log-ratio",
        source_proximity_criterion=dict(
            value=SOURCE_PROXIMITY_CRITERION,
            note="|1 - G/G*| < 0.25 at the coldest temperature; the same "
                 "criterion the source paper states for its own exponent figure"),
        three_point_estimator_caveat=dict(
            usable=False,
            reason=("solving three unknowns (G*, A, alpha) from three noisy "
                    "points is ill-conditioned: it converged for only 6-8 of 14 "
                    "2CK tunings and 1-3 of 14 3CK tunings, and returned "
                    "alpha ~ 2.5-3.0, far from any candidate. Reported for "
                    "completeness; the G*-based pairwise estimator is the one "
                    "the conclusion rests on")),
        alpha_eff_drifts_with_window=dict(
            w1b_warm_window_learned_alpha_k2="~0.05-0.20 (18-75 mK)",
            t1_cold_window_alpha_k2="~0.69 (7.9-12.1 mK)",
            note=("the 2CK effective exponent rises substantially as T falls, "
                  "which is a genuine window effect, but at 7.9-12.1 mK it has "
                  "reached only ~0.69 and alpha = 1 remains outside the 95% CI")),
        distributions=dists, control_comparison=verdicts,
        cold_supports_2CK_alpha_1=cold_supports_2ck_alpha1,
        cold_supports_3CK_alpha_2_5=cold_supports_3ck_alpha25,
        w1b_window_status=status, reading=reading,
        per_configuration=per_config)
    cli.write_json(args.out, "t1_results.json", payload)
    flat = [{k: (json.dumps(v) if isinstance(v, (list, dict)) else v)
             for k, v in c.items()} for c in per_config]
    cli.write_csv(args.out, "t1_per_configuration.csv", flat, list(flat[0]))

    for k in (2, 3):
        d = dists[f"k{k}"]["within_source_criterion"]
        s, f = d["pairwise_mean"], d["three_point_Gstar_free"]
        print(f"  k={k} (near fixed point, n={d['n_tunings']}): "
              f"alpha_eff mean {s['mean']:.3f} CI {s['ci95']} | "
              f"G*-free {f['mean'] if f['mean'] is None else round(f['mean'],3)}"
              f"  predicted {PREDICTED_ALPHA[k]}")
    print(f"  status: {status}")
    return cli.finish(True, started, status)


if __name__ == "__main__":
    raise SystemExit(main())
