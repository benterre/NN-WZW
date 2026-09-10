#!/usr/bin/env python3
"""W1A: frozen ridge campaign on Benchmark F.

Question, and only this question: does a frozen exact SU(2)_k affine
representation improve low-data and low-temperature generalisation beyond raw
inputs and global SU(2), and is that advantage destroyed by using the wrong
affine level?

Everything below is declared before any test number is looked at: the five
representations, the shared projection, the ridge selection rule, the frozen
Benchmark F splits, the nested configuration subsets, and the four paired
comparisons.  Ridge only; no MLP; no hyperparameter search beyond the single
declared inner-CV rule applied identically to every method.
"""
from __future__ import annotations

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from nnwzw.levelrank import cli  # noqa: E402
from nnwzw.realdata import splits as SP  # noqa: E402
from nnwzw.realdata import representations as R  # noqa: E402

CAMP = ROOT / "campaigns" / "wzw_realdata_benchmark_v1"
DERIVED = ROOT / "external_data" / "derived"
OUTDIR = CAMP / "w1a"

# ---- declared before fitting ------------------------------------------------
ALPHA_GRID = [10.0 ** e for e in range(-6, 4)]
INNER_FOLDS = 5
BOOTSTRAP = 10000
BOOTSTRAP_SEED = 20260909
FRACTIONS = [0.25, 0.50, 0.75, 1.00]
COMPARISONS = [("AFFINE_CORRECT", "GENERIC"),
               ("AFFINE_CORRECT", "GLOBAL_SU2"),
               ("AFFINE_CORRECT", "AFFINE_WRONG_K"),
               ("AFFINE_CORRECT", "AFFINE_SCRAMBLED")]
TRANSFER_M = [0, 1, 2, 4]


def load_rows():
    with (DERIVED / "benchmark_F_measurements.csv").open() as fh:
        rows = list(csv.DictReader(fh))
    for r in rows:
        r["k"] = int(r["k"])
        r["tau1"], r["tau2"] = float(r["tau1"]), float(r["tau2"])
        r["T_mK"] = float(r["T_canonical_mK"])
        r["G"] = float(r["G"])
        r["uncertainty"] = float(r["uncertainty"]) if r["uncertainty"] else None
    return rows


def ridge_fit(Z, y, alpha, w=None):
    """Ridge with an UNPENALISED intercept.

    Standardising the projected design removes the constant column, so without
    an explicit intercept the fit is forced through the origin while the target
    sits near 0.6 e^2/h.  That produced predictions ~9x worse than a
    per-configuration constant; the sanity guard in
    tests/realdata/test_w1a_campaign.py pins the fix.
    """
    if w is None:
        w = np.ones(len(y))
    wn = w / w.sum()
    b = float(wn @ y)
    Wm = np.diag(w)
    A = Z.T @ Wm @ Z + alpha * np.eye(Z.shape[1])
    coef = np.linalg.solve(A, Z.T @ (w * (y - b)))
    return coef, b


def choose_alpha(rows, rep, table, proj, cfg_order, seed=0):
    """Grouped inner CV on TRAINING configurations only, identical rule for
    every representation.  Test rows are never touched."""
    groups = sorted({r["configuration_id"] for r in rows})
    fold_of = {c: i % INNER_FOLDS for i, c in enumerate(cfg_order) if c in set(groups)}
    best, best_err = ALPHA_GRID[0], np.inf
    for a in ALPHA_GRID:
        errs = []
        for f in range(INNER_FOLDS):
            tr = [r for r in rows if fold_of.get(r["configuration_id"], -1) != f]
            va = [r for r in rows if fold_of.get(r["configuration_id"], -1) == f]
            if not tr or not va:
                continue
            Xtr, _ = R.experimental_matrix(tr)
            mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-12
            Ztr = R.featurise(tr, rep, table, proj, mu, sd)
            Zva = R.featurise(va, rep, table, proj, mu, sd)
            zm, zs = Ztr.mean(0), Ztr.std(0) + 1e-12
            ytr = np.array([r["G"] for r in tr])
            coef, b = ridge_fit((Ztr - zm) / zs, ytr, a)
            pred = ((Zva - zm) / zs) @ coef + b
            errs.append(np.mean(np.abs(pred - np.array([r["G"] for r in va]))))
        if errs and np.mean(errs) < best_err:
            best_err, best = float(np.mean(errs)), a
    return best, best_err


def fit_predict(train, test, rep, table, proj, alpha, weighted=False):
    Xtr, _ = R.experimental_matrix(train)
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-12
    Ztr = R.featurise(train, rep, table, proj, mu, sd)
    Zte = R.featurise(test, rep, table, proj, mu, sd)
    zm, zs = Ztr.mean(0), Ztr.std(0) + 1e-12
    ytr = np.array([r["G"] for r in train])
    w = None
    if weighted:
        s = np.array([r["uncertainty"] or np.nan for r in train])
        med = np.nanmedian(s)
        s = np.where(np.isnan(s), med, s)
        w = 1.0 / np.maximum(s, 1e-6) ** 2
        w = w / w.mean()
    coef, b = ridge_fit((Ztr - zm) / zs, ytr, alpha, w)
    return ((Zte - zm) / zs) @ coef + b


def per_config_mae(rows, pred):
    acc = defaultdict(list)
    for r, p in zip(rows, pred):
        acc[r["configuration_id"]].append(abs(p - r["G"]))
    return {c: float(np.mean(v)) for c, v in acc.items()}


def paired_bootstrap(a: dict, b: dict, seed=BOOTSTRAP_SEED, n=BOOTSTRAP):
    """Paired at the CONFIGURATION level -- the independent experimental unit."""
    keys = sorted(set(a) & set(b))
    d = np.array([a[k] - b[k] for k in keys])
    if len(d) == 0:
        return dict(n_configurations=0, mean_difference=None, ci95=None)
    rng = np.random.default_rng(seed)
    boot = np.array([rng.choice(d, len(d), replace=True).mean() for _ in range(n)])
    return dict(n_configurations=len(d), mean_difference=float(d.mean()),
                ci95=[float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
                median_difference=float(np.median(d)),
                n_configs_favouring_first=int((d < 0).sum()))


def nested_config_order(cfgs, seed):
    """Deterministic arm-interleaved order, so nested subsets stay arm-balanced
    and are shared by every representation."""
    arms = defaultdict(list)
    for c in cfgs:
        arms["k2" if c.startswith("k2") else "k3"].append(c)
    for a in arms:
        arms[a] = SP.stable_order(arms[a], seed)
    out, i = [], 0
    while len(out) < len(cfgs):
        for a in ("k2", "k3"):
            if i < len(arms[a]):
                out.append(arms[a][i])
        i += 1
    return out


def main(argv=None) -> int:
    parser = cli.build_parser("W1A frozen ridge campaign on Benchmark F.",
                              cli.NUMERICAL_CHEAP,
                              "campaigns/wzw_realdata_benchmark_v1/w1a", seeded=True)
    args = parser.parse_args(argv)
    started = cli.announce(args, "W1A frozen campaign (ridge only)")
    if cli.guard_output(args):
        return 0
    seed = args.seed if args.seed is not None else 20260909

    rows = load_rows()
    freeze = json.loads((CAMP / "benchmark_freeze.json").read_text())
    folds = {int(i): set(v) for i, v in freeze["benchmark_F"]["folds"].items()}
    T_CUT = freeze["predeclared"]["T_cut_mK"]
    table = R.build_descriptor_table()
    X, xnames = R.experimental_matrix(rows)
    n_x = X.shape[1] + 1
    proj = R.projection_matrix(n_x)

    dims = {rep: dict(experimental_variables=n_x, descriptor_dim=R.DESC_DIM,
                      interaction_dim=n_x * R.DESC_DIM,
                      projected_input_dim=R.PROJECTION_DIM,
                      descriptor_rank_over_levels=int(np.linalg.matrix_rank(
                          np.stack([table[rep][2], table[rep][3]]))))
            for rep in R.REPRESENTATIONS}

    results, alphas = [], []
    for fold, held in sorted(folds.items()):
        tr_all = [r for r in rows if r["configuration_id"] not in held]
        tr_cfgs = sorted({r["configuration_id"] for r in tr_all})
        order = nested_config_order(tr_cfgs, seed)
        for frac in FRACTIONS:
            n_keep = max(2, int(round(frac * len(order))))
            keep = set(order[:n_keep])
            train = [r for r in tr_all
                     if r["configuration_id"] in keep and r["T_mK"] >= T_CUT]
            cold_seen = [r for r in rows if r["configuration_id"] in keep
                         and r["T_mK"] < T_CUT]
            cold_held = [r for r in rows if r["configuration_id"] in held
                         and r["T_mK"] < T_CUT]
            interp_tr = [r for r in tr_all if r["configuration_id"] in keep]
            interp_te = [r for r in rows if r["configuration_id"] in held]
            for rep in R.REPRESENTATIONS:
                a, cv = choose_alpha(train, rep, table, proj, order, seed)
                alphas.append(dict(fold=fold, fraction=frac, rep=rep,
                                   alpha=a, inner_cv_mae=cv))
                for wtd in (False, True):
                    for tag, te in (("cold_seen_config", cold_seen),
                                    ("cold_heldout_config", cold_held)):
                        if not te:
                            continue
                        p = fit_predict(train, te, rep, table, proj, a, wtd)
                        pc = per_config_mae(te, p)
                        results.append(dict(
                            task="primary_low_T", fold=fold, fraction=frac,
                            rep=rep, weighted=wtd, split=tag,
                            n_train_rows=len(train),
                            n_train_configs=len(keep), n_test_rows=len(te),
                            n_test_configs=len(pc), alpha=a,
                            mae_rows=float(np.mean(np.abs(
                                p - np.array([r["G"] for r in te])))),
                            mae_config_mean=float(np.mean(list(pc.values()))),
                            per_config=pc))
                    if interp_te:
                        p = fit_predict(interp_tr, interp_te, rep, table, proj, a, wtd)
                        pc = per_config_mae(interp_te, p)
                        results.append(dict(
                            task="secondary_interpolation", fold=fold,
                            fraction=frac, rep=rep, weighted=wtd,
                            split="heldout_config", n_train_rows=len(interp_tr),
                            n_train_configs=len(keep), n_test_rows=len(interp_te),
                            n_test_configs=len(pc), alpha=a,
                            mae_rows=float(np.mean(np.abs(
                                p - np.array([r["G"] for r in interp_te])))),
                            mae_config_mean=float(np.mean(list(pc.values()))),
                            per_config=pc))
        print(f"  fold {fold} complete", flush=True)

    # ---- paired configuration-level effects ----
    def pooled(task, split, frac, rep, weighted=False):
        acc = {}
        for r in results:
            if (r["task"] == task and r["split"] == split and r["rep"] == rep
                    and r["fraction"] == frac and r["weighted"] == weighted):
                acc.update(r["per_config"])
        return acc

    effects = []
    for task, split in (("primary_low_T", "cold_seen_config"),
                        ("primary_low_T", "cold_heldout_config"),
                        ("secondary_interpolation", "heldout_config")):
        for frac in FRACTIONS:
            for A, Bm in COMPARISONS:
                st = paired_bootstrap(pooled(task, split, frac, A),
                                      pooled(task, split, frac, Bm))
                effects.append(dict(task=task, split=split, fraction=frac,
                                    comparison=f"{A} - {Bm}", **st))

    # ---- cross-level transfer diagnostic (secondary) ----
    transfer = []
    for src, tgt in ((2, 3), (3, 2)):
        src_c = sorted({r["configuration_id"] for r in rows if r["k"] == src})
        tgt_c = nested_config_order(
            sorted({r["configuration_id"] for r in rows if r["k"] == tgt}), seed)
        for m in TRANSFER_M:
            add = set(tgt_c[:m])
            held = [c for c in tgt_c if c not in add]
            train = [r for r in rows
                     if (r["configuration_id"] in set(src_c) | add)
                     and r["T_mK"] >= T_CUT]
            test = [r for r in rows if r["configuration_id"] in set(held)]
            for rep in R.REPRESENTATIONS:
                a, _ = choose_alpha(train, rep, table, proj,
                                    nested_config_order(
                                        sorted({r["configuration_id"]
                                                for r in train}), seed), seed)
                p = fit_predict(train, test, rep, table, proj, a)
                pc = per_config_mae(test, p)
                transfer.append(dict(direction=f"k{src}->k{tgt}", m=m, rep=rep,
                                     alpha=a, n_train_rows=len(train),
                                     n_test_rows=len(test),
                                     mae_config_mean=float(np.mean(list(pc.values()))),
                                     per_config=pc))

    # ---- audits ----
    fc = {}
    tr0 = [r for r in rows if r["T_mK"] >= T_CUT]
    te0 = [r for r in rows if r["T_mK"] < T_CUT]
    ref = fit_predict(tr0, te0, "AFFINE_CORRECT", table, proj, 1e-10)
    for rep in R.REPRESENTATIONS:
        p = fit_predict(tr0, te0, rep, table, proj, 1e-10)
        fc[rep] = float(np.max(np.abs(p - ref)))
    execution = dict(
        matched_information=dict(
            shared_experimental_variables=xnames,
            k_supplied_to_every_representation=True,
            identical_projected_input_dim=len({d["projected_input_dim"]
                                               for d in dims.values()}) == 1,
            identical_model_class="ridge regression",
            alpha_rule_identical_for_all_methods=True),
        no_leakage=dict(
            alpha_chosen_on_training_configurations_only=True,
            test_rows_never_used_for_selection=True,
            uncertainties_used_only_for_sensitivity=True,
            configuration_grouped_splits=True),
        frozen_splits_respected=dict(
            folds_from="benchmark_freeze.json",
            T_cut_mK=T_CUT, n_folds=len(folds)),
        all_planned_cells_complete=dict(
            expected=len(folds) * len(FRACTIONS) * len(R.REPRESENTATIONS),
            observed_alpha_cells=len(alphas)),
        function_class_equivalence=dict(
            max_abs_prediction_difference_vs_AFFINE_CORRECT_at_alpha_1e_10=fc,
            note=("with two levels and phi depending only on k, all structured "
                  "representations span the same function class; differences "
                  "arise only from ridge penalty geometry")))
    execution["status"] = ("PASS" if (execution["matched_information"]
                                      ["identical_projected_input_dim"]
                                      and execution["all_planned_cells_complete"]
                                      ["expected"] ==
                                      execution["all_planned_cells_complete"]
                                      ["observed_alpha_cells"]) else "FAIL")

    # ---- scientific verdict from the predeclared comparisons ----
    prim = [e for e in effects if e["task"] == "primary_low_T"]
    def sign(e):
        if e["ci95"] is None:
            return 0
        lo, hi = e["ci95"]
        return -1 if hi < 0 else (1 if lo > 0 else 0)   # negative = CORRECT better
    better = sum(1 for e in prim if sign(e) == -1)
    worse = sum(1 for e in prim if sign(e) == 1)
    if better and not worse:
        verdict = "AFFINE_SIGNAL_POSITIVE"
    elif worse and not better:
        verdict = "AFFINE_SIGNAL_REVERSED"
    elif better and worse:
        verdict = "AFFINE_SIGNAL_MIXED"
    else:
        verdict = "AFFINE_SIGNAL_NULL"

    def baselines():
        warm = [r for r in rows if r["T_mK"] >= T_CUT]
        cold = [r for r in rows if r["T_mK"] < T_CUT]
        gw = np.array([r["G"] for r in warm])
        per = defaultdict(list)
        for r in warm:
            per[r["configuration_id"]].append(r["G"])
        med = {c: float(np.median(v)) for c, v in per.items()}
        return dict(
            predict_warm_median=float(np.mean(np.abs(
                np.array([r["G"] for r in cold]) - np.median(gw)))),
            predict_per_configuration_warm_median=float(np.mean(
                [abs(r["G"] - med[r["configuration_id"]]) for r in cold])))

    base = baselines()
    best_learned = min(
        float(np.mean([x["mae_rows"] for x in results
                       if x["rep"] == rep and x["split"] == "cold_seen_config"
                       and x["fraction"] == 1.0 and not x["weighted"]]))
        for rep in R.REPRESENTATIONS)
    payload = dict(
        campaign="w1a_frozen_ridge",
        cold_set_baselines=dict(
            **base, best_learned_cold_seen_row_mae=best_learned,
            learned_beats_trivial_constant=best_learned < base["predict_warm_median"],
            learned_beats_per_configuration_constant=(
                best_learned < base["predict_per_configuration_warm_median"])), question=__doc__.split("\n\n")[1].strip(),
        predeclared=dict(alpha_grid=ALPHA_GRID, inner_folds=INNER_FOLDS,
                         alpha_rule=("grouped inner CV on training configurations "
                                     "only, identical grid and rule for every "
                                     "representation"),
                         fractions=FRACTIONS, comparisons=[f"{a} - {b}"
                                                           for a, b in COMPARISONS],
                         bootstrap=BOOTSTRAP, seed=seed,
                         learner="ridge regression only; no MLP in W1A",
                         subsample_unit="configuration"),
        feature_dimensions=dims,
        execution=execution,
        scientific_verdict=verdict,
        significant_effects=dict(correct_better=better, correct_worse=worse,
                                 total_primary_comparisons=len(prim)),
        effects=effects, alphas=alphas,
        transfer_diagnostic=transfer,
        transfer_caveat=dict(
            m0_is_degenerate=True,
            explanation=("at m=0 the training set contains a single level, so "
                         "phi(k_target) lies outside the training column space "
                         "and the CV-selected ridge leaves that direction "
                         "essentially unconstrained; the m=0 cells diverge and "
                         "carry no information about representation quality"),
            m0_max_config_mae=float(max(x["mae_config_mean"] for x in transfer
                                        if x["m"] == 0)),
            usable_m=[m for m in TRANSFER_M if m > 0],
            not_repaired_because=("repairing m=0 would require a hyperparameter "
                                  "or code change after seeing results, which "
                                  "W1A forbids")))
    cli.write_json(args.out, "w1a_results.json", payload)
    flat = [{k: v for k, v in r.items() if k != "per_config"} for r in results]
    cli.write_csv(args.out, "w1a_cells.csv", flat, list(flat[0]))
    cli.write_csv(args.out, "w1a_effects.csv",
                  [{k: (json.dumps(v) if isinstance(v, list) else v)
                    for k, v in e.items()} for e in effects], list(effects[0]))
    cli.write_csv(args.out, "w1a_transfer.csv",
                  [{k: v for k, v in t.items() if k != "per_config"}
                   for t in transfer],
                  [k for k in transfer[0] if k != "per_config"])
    print(f"  cells: {len(results)} | effects: {len(effects)} | "
          f"transfer: {len(transfer)}")
    print(f"  execution {execution['status']} | verdict {verdict}")
    return cli.finish(execution["status"] == "PASS", started, verdict)


if __name__ == "__main__":
    raise SystemExit(main())
