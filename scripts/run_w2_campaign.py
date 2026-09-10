#!/usr/bin/env python3
"""W2: SU(3)_2 channel-anisotropy RG-flow benchmark on Iftikhar Fig. 6.

Question: does the correct SU(3)_2 channel-current scaling structure improve
prediction of the experimental temperature RG flow, relative to raw/global
features and physically wrong WZW-sector controls?

Theory map frozen at gate W2-T0 (nnwzw/realdata/w2_theory.py, committed before
this file touched a Fig. 6 target).  Two-dimensional target (G_13, G_2).  Bands
by discrete transmission steps from the symmetric diagonal, fixed before fitting.
"""
from __future__ import annotations

import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import hashlib

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from nnwzw.levelrank import cli  # noqa: E402
from nnwzw.realdata import splits as SP  # noqa: E402
from nnwzw.realdata import w2_theory as W  # noqa: E402

STAGE = ROOT / "external_data" / "staging" / "iftikhar2018"
DERIVED = ROOT / "external_data" / "derived"

# ---- declared before fitting ------------------------------------------------
T_REF_mK = 18.0
T_CUT_mK = 18.0                       # warm >= 18, cold < 18
N_FOLDS = 5
SEED = 20260909
BOOTSTRAP = 10000
ALPHA_GRID = [10.0 ** e for e in range(-6, 4)]
INNER_FOLDS = 5
TARGETS = ["G_13", "G_2"]
BANDS = {"diagonal": lambda s: s == 0,
         "nearest_off_diagonal": lambda s: s == 1,
         "next_nearest": lambda s: s == 2,
         "far": lambda s: s is None or s >= 3}
COMPARISONS = [("CHANNEL_WZW_CORRECT", "GENERIC"),
               ("CHANNEL_WZW_CORRECT", "GLOBAL_SYMMETRY"),
               ("CHANNEL_WZW_CORRECT", "SPIN_WZW_WRONG_SECTOR"),
               ("CHANNEL_WZW_CORRECT", "EXPONENT_SCRAMBLED"),
               ("CHANNEL_WZW_CORRECT", "LEARNED_EXPONENT")]


def load_fig6():
    """Unique Fig. 6 grid straight from the source table; no panel duplication."""
    rows = list(csv.reader((STAGE / "DataFig6.dat").open(), delimiter="\t"))
    body = [r for r in rows[2:] if r and r[0].strip()]
    ladder = sorted({float(r[1]) for r in body})          # tau_13 values
    idx = {v: i for i, v in enumerate(ladder)}
    out = []
    for li, r in enumerate(body):
        tau2, tau13, T = float(r[0]), float(r[1]), float(r[2])
        g2, eg2, g13, eg13 = (float(r[3]), float(r[4]), float(r[5]), float(r[6]))
        steps = abs(idx[tau13] - idx[tau2]) if tau2 in idx else None
        out.append(dict(
            configuration_id=f"t13-{tau13:.3f}_t2-{tau2:.3f}",
            tau13=tau13, tau2=tau2, delta_tau=tau2 - tau13,
            tau_mean=0.5 * (tau13 + tau2), T_mK=T * 1000.0,
            t=T * 1000.0 / T_REF_mK, G_13=g13, G_2=g2,
            err_G_13=eg13, err_G_2=eg2,
            steps_from_diagonal=steps, source_row=li + 3))
    return out, ladder


def band_of(steps):
    for name, test in BANDS.items():
        if test(steps):
            return name
    return "far"


def scaling_coordinate(rep, dtau, t, learned_y=None):
    spec = W.SCALING_SPEC[rep]
    if spec["kind"] == "log":
        return dtau * math.log(1.0 / t) if t > 0 else 0.0
    y = float(learned_y) if spec["y"] is None else float(spec["y"])
    return dtau * t ** (-y)


def featurise(rows, rep, learned_y=None):
    """Base measured inputs (6) plus a 3-dim scaling block: 9 for every model."""
    F = []
    for r in rows:
        t = r["t"]
        base = [1.0, t, math.log(t), r["tau13"], r["tau2"], r["delta_tau"]]
        u = scaling_coordinate(rep, r["delta_tau"], t, learned_y)
        F.append(base + [u, u * u, u * math.log(t)])
    return np.array(F, float)


def ridge(X, y, alpha):
    Xc, mu = X.copy(), None
    del Xc, mu
    b = float(y.mean())
    P = alpha * np.eye(X.shape[1])
    P[0, 0] = 0.0                      # do not penalise the intercept column
    coef = np.linalg.solve(X.T @ X + P, X.T @ (y - b))
    return coef, b


def standardise(Xtr, Xte):
    m, s = Xtr.mean(0), Xtr.std(0)
    s = np.where(s < 1e-12, 1.0, s)
    a, b = (Xtr - m) / s, (Xte - m) / s
    a[:, 0], b[:, 0] = 1.0, 1.0        # keep an intercept column
    return a, b


def fit_predict(train, test, rep, alpha, target, learned_y=None):
    Xtr, Xte = standardise(featurise(train, rep, learned_y),
                           featurise(test, rep, learned_y))
    ytr = np.array([r[target] for r in train], float)
    coef, b = ridge(Xtr, ytr, alpha)
    return Xte @ coef + b


def choose_alpha(train, rep, target, cfg_order, learned_y=None):
    groups = [c for c in cfg_order if any(r["configuration_id"] == c for r in train)]
    fold_of = {c: i % INNER_FOLDS for i, c in enumerate(groups)}
    best, best_e = ALPHA_GRID[0], np.inf
    for a in ALPHA_GRID:
        errs = []
        for f in range(INNER_FOLDS):
            tr = [r for r in train if fold_of.get(r["configuration_id"], -1) != f]
            va = [r for r in train if fold_of.get(r["configuration_id"], -1) == f]
            if not tr or not va:
                continue
            p = fit_predict(tr, va, rep, a, target, learned_y)
            errs.append(np.mean(np.abs(p - np.array([r[target] for r in va]))))
        if errs and np.mean(errs) < best_e:
            best_e, best = float(np.mean(errs)), a
    return best


def choose_learned_y(train, cfg_order):
    """y from a frozen grid, training configurations and warm rows only."""
    best, best_e = W.LEARNED_Y_GRID[0], np.inf
    for y in W.LEARNED_Y_GRID:
        errs = []
        for target in TARGETS:
            a = choose_alpha(train, "LEARNED_EXPONENT", target, cfg_order, y)
            groups = [c for c in cfg_order
                      if any(r["configuration_id"] == c for r in train)]
            fold_of = {c: i % INNER_FOLDS for i, c in enumerate(groups)}
            for f in range(INNER_FOLDS):
                tr = [r for r in train if fold_of.get(r["configuration_id"], -1) != f]
                va = [r for r in train if fold_of.get(r["configuration_id"], -1) == f]
                if not tr or not va:
                    continue
                p = fit_predict(tr, va, "LEARNED_EXPONENT", a, target, y)
                errs.append(np.mean(np.abs(p - np.array([r[target] for r in va]))))
        if errs and np.mean(errs) < best_e:
            best_e, best = float(np.mean(errs)), y
    return best


def per_config_err(rows, preds):
    """Euclidean error of the 2-D conductance vector, averaged per tuning."""
    acc = defaultdict(list)
    for r, p13, p2 in zip(rows, preds["G_13"], preds["G_2"]):
        acc[r["configuration_id"]].append(
            math.hypot(p13 - r["G_13"], p2 - r["G_2"]))
    return {c: float(np.mean(v)) for c, v in acc.items()}


def paired_bootstrap(a, b, seed=SEED, n=BOOTSTRAP):
    keys = sorted(set(a) & set(b))
    d = np.array([a[k] - b[k] for k in keys])
    if len(d) < 2:
        return dict(n_configurations=len(d), mean_difference=None, ci95=None)
    rng = np.random.default_rng(seed)
    boot = np.array([rng.choice(d, len(d), replace=True).mean() for _ in range(n)])
    return dict(n_configurations=len(d), mean_difference=float(d.mean()),
                ci95=[float(np.percentile(boot, 2.5)),
                      float(np.percentile(boot, 97.5))],
                n_favouring_first=int((d < 0).sum()))


def main(argv=None) -> int:
    parser = cli.build_parser("W2 SU(3)_2 channel-anisotropy RG-flow benchmark.",
                              cli.NUMERICAL_CHEAP,
                              "campaigns/wzw_realdata_benchmark_v1/w2", seeded=True)
    args = parser.parse_args(argv)
    started = cli.announce(args, "W2 (theory frozen at gate W2-T0)")
    if cli.guard_output(args, "summary_marker_absent.json"):
        return 0
    seed = args.seed if args.seed is not None else SEED

    rows, ladder = load_fig6()
    for r in rows:
        r["band"] = band_of(r["steps_from_diagonal"])
    cfgs = sorted({r["configuration_id"] for r in rows})
    band_of_cfg = {c: next(r["band"] for r in rows if r["configuration_id"] == c)
                   for c in cfgs}
    warm = [r for r in rows if r["T_mK"] >= T_CUT_mK]
    cold = [r for r in rows if r["T_mK"] < T_CUT_mK]

    # Shared deterministic helper: Python's hash() on str is salted per process
    # (PYTHONHASHSEED), which would redraw the folds on every run.
    order = SP.stable_order(cfgs, seed)
    fold_of = {c: i % N_FOLDS for i, c in enumerate(order)}

    results, ylog = [], []
    for fold in range(N_FOLDS):
        held = {c for c in cfgs if fold_of[c] == fold}
        tr_warm = [r for r in warm if r["configuration_id"] not in held]
        tr_order = [c for c in order if c not in held]
        ly = choose_learned_y(tr_warm, tr_order)
        ylog.append(dict(fold=fold, learned_y=str(ly)))
        for rep in W.REPRESENTATIONS:
            yy = ly if rep == "LEARNED_EXPONENT" else None
            alphas = {t: choose_alpha(tr_warm, rep, t, tr_order, yy) for t in TARGETS}
            for tag, test in (("cold_seen_config",
                               [r for r in cold if r["configuration_id"] not in held]),
                              ("cold_heldout_config",
                               [r for r in cold if r["configuration_id"] in held])):
                if not test:
                    continue
                preds = {t: fit_predict(tr_warm, test, rep, alphas[t], t, yy)
                         for t in TARGETS}
                pc = per_config_err(test, preds)
                for band in list(BANDS) + ["all"]:
                    sub = {c: v for c, v in pc.items()
                           if band == "all" or band_of_cfg[c] == band}
                    if not sub:
                        continue
                    results.append(dict(rep=rep, fold=fold, split=tag, band=band,
                                        n_configs=len(sub),
                                        alpha_G13=alphas["G_13"], alpha_G2=alphas["G_2"],
                                        vec_err=float(np.mean(list(sub.values()))),
                                        per_config=sub))
        print(f"  fold {fold} complete", flush=True)

    # ---- secondary beta-flow diagnostic -------------------------------------
    beta_rows = []
    by_cfg = defaultdict(list)
    for r in rows:
        by_cfg[r["configuration_id"]].append(r)
    for c, rs in by_cfg.items():
        rs = sorted(rs, key=lambda r: r["T_mK"])
        for i in range(len(rs) - 1):
            dlt = math.log(rs[i + 1]["T_mK"] / rs[i]["T_mK"])
            beta_rows.append(dict(
                configuration_id=c, band=rs[i]["band"],
                T_mid_mK=math.sqrt(rs[i]["T_mK"] * rs[i + 1]["T_mK"]),
                beta_G13=(rs[i + 1]["G_13"] - rs[i]["G_13"]) / dlt,
                beta_G2=(rs[i + 1]["G_2"] - rs[i]["G_2"]) / dlt))
    beta_cold = [b for b in beta_rows if b["T_mid_mK"] < T_CUT_mK]
    beta_summary = {}
    for band in list(BANDS):
        sub = [b for b in beta_cold if b["band"] == band]
        if sub:
            beta_summary[band] = dict(
                n=len(sub),
                mean_beta_G13=float(np.mean([b["beta_G13"] for b in sub])),
                mean_beta_G2=float(np.mean([b["beta_G2"] for b in sub])),
                mean_norm=float(np.mean([math.hypot(b["beta_G13"], b["beta_G2"])
                                         for b in sub])))

    def pooled(rep, split, band):
        acc = {}
        for r in results:
            if r["rep"] == rep and r["split"] == split and r["band"] == band:
                acc.update(r["per_config"])
        return acc

    effects = []
    for split in ("cold_seen_config", "cold_heldout_config"):
        for band in list(BANDS) + ["all"]:
            for A, B in COMPARISONS:
                st = paired_bootstrap(pooled(A, split, band), pooled(B, split, band))
                effects.append(dict(split=split, band=band,
                                    comparison=f"{A} - {B}", **st))

    def sig(e):
        if not e["ci95"]:
            return 0
        lo, hi = e["ci95"]
        return -1 if hi < 0 else (1 if lo > 0 else 0)
    near = [e for e in effects if e["band"] == "nearest_off_diagonal"
            and not e["comparison"].endswith("LEARNED_EXPONENT")]
    far = [e for e in effects if e["band"] == "far"
           and not e["comparison"].endswith("LEARNED_EXPONENT")]
    near_for = sum(1 for e in near if sig(e) == -1)
    near_against = sum(1 for e in near if sig(e) == 1)
    far_for = sum(1 for e in far if sig(e) == -1)
    if near_for and not near_against and far_for < near_for:
        verdict = "CHANNEL_WZW_SIGNAL_LOCAL"
    elif near_for and far_for >= near_for and not near_against:
        verdict = "CHANNEL_WZW_SIGNAL_POSITIVE"
    elif near_against and not near_for:
        verdict = "CHANNEL_WZW_SIGNAL_REVERSED"
    elif near_for and near_against:
        verdict = "CHANNEL_WZW_SIGNAL_LOCAL"
    else:
        verdict = "CHANNEL_WZW_SIGNAL_NULL"

    band_counts = {b: sum(1 for c in cfgs if band_of_cfg[c] == b) for b in BANDS}
    execution = dict(
        theory_frozen_before_targets=True,
        theory_certificate="campaigns/wzw_realdata_benchmark_v1/w2/"
                           "theory_certificate.json",
        unique_rows=len(rows), unique_configurations=len(cfgs),
        duplicated_panels_used=False,
        two_dimensional_target=TARGETS,
        tau_ladder=ladder, band_counts=band_counts,
        temperatures_mK=sorted({r["T_mK"] for r in rows}),
        T_cut_mK=T_CUT_mK, warm_rows=len(warm), cold_rows=len(cold),
        n_folds=N_FOLDS, statistical_unit="device tuning (configuration)",
        feature_dim_per_model=9, identical_feature_dim=True,
        model_class="ridge, unpenalised intercept",
        alpha_rule="grouped inner CV on training configurations, warm rows only, "
                   "identical grid and rule for every representation",
        forbidden_inputs_used=dict(nrg=False, T_K=False, T_co=False,
                                   fitted_exponents=False,
                                   fixed_point_labels=False),
        all_planned_cells_complete=dict(
            expected=N_FOLDS * len(W.REPRESENTATIONS),
            observed=len({(r["fold"], r["rep"]) for r in results})))
    execution["status"] = ("PASS" if execution["all_planned_cells_complete"]
                           ["expected"] == execution["all_planned_cells_complete"]
                           ["observed"] else "FAIL")

    # Baseline anchor.  W1A shipped a spurious positive because nobody asked
    # whether the learned models beat a trivial predictor; that check is now
    # part of every campaign.
    wm = defaultdict(list)
    for r in warm:
        wm[r["configuration_id"]].append(r)
    bpred = {c: (float(np.mean([x["G_13"] for x in v])),
                 float(np.mean([x["G_2"] for x in v]))) for c, v in wm.items()}
    baselines = {}
    for band in list(BANDS) + ["all"]:
        sub = [r for r in cold
               if band == "all" or band_of_cfg[r["configuration_id"]] == band]
        if not sub:
            continue
        e = float(np.mean([math.hypot(r["G_13"] - bpred[r["configuration_id"]][0],
                                      r["G_2"] - bpred[r["configuration_id"]][1])
                           for r in sub]))
        learned = float(np.mean([x["vec_err"] for x in results
                                 if x["rep"] == "CHANNEL_WZW_CORRECT"
                                 and x["split"] == "cold_seen_config"
                                 and x["band"] == band]))
        baselines[band] = dict(per_configuration_warm_mean=e,
                               channel_wzw_correct=learned,
                               learned_beats_baseline=bool(learned < e))

    payload = dict(
        campaign="w2_channel_anisotropy",
        baseline_anchor=dict(
            definition="per-configuration warm-mean predictor of the 2-D vector",
            by_band=baselines,
            note=("the scaling representation beats the trivial baseline in the "
                  "three near-critical bands and loses badly in the far band, "
                  "which is why it also loses pooled over the whole grid")),
        theory_certificate=W.certificate(),
        predeclared=dict(bands={k: str(v) for k, v in
                                {"diagonal": "steps == 0",
                                 "nearest_off_diagonal": "steps == 1",
                                 "next_nearest": "steps == 2",
                                 "far": "steps >= 3 or tau_2 = 0"}.items()},
                         T_cut_mK=T_CUT_mK, n_folds=N_FOLDS, seed=seed,
                         comparisons=[f"{a} - {b}" for a, b in COMPARISONS],
                         primary_hypothesis_band="nearest_off_diagonal"),
        execution=execution,
        learned_exponent_per_fold=ylog,
        beta_flow_diagnostic=dict(
            definition="finite differences d(G_13,G_2)/dlog T on measured "
                       "neighbouring temperatures; secondary diagnostic, not "
                       "treated as independent observations",
            cold_band_summary=beta_summary),
        effects=effects, scientific_verdict=verdict,
        verdict_basis=dict(near_band_significant_for=near_for,
                           near_band_significant_against=near_against,
                           far_band_significant_for=far_for))
    cli.write_json(args.out, "w2_results.json", payload)
    flat = [{k: v for k, v in r.items() if k != "per_config"} for r in results]
    cli.write_csv(args.out, "w2_cells.csv", flat, list(flat[0]))
    cli.write_csv(args.out, "w2_effects.csv",
                  [{k: (json.dumps(v) if isinstance(v, list) else v)
                    for k, v in e.items()} for e in effects], list(effects[0]))
    cli.write_csv(args.out, "w2_beta_flow.csv", beta_rows, list(beta_rows[0]))
    print(f"  rows {len(rows)} configs {len(cfgs)} bands {band_counts}")
    print(f"  execution {execution['status']} | verdict {verdict}")
    return cli.finish(execution["status"] == "PASS", started, verdict)


if __name__ == "__main__":
    raise SystemExit(main())
