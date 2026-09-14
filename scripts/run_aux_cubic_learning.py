#!/usr/bin/env python3
"""AUX-CUBIC-LEARN: a finite-prior discrimination benchmark.

NOT WZW-PHYSICAL.  P0 established that the auxiliary sampler used here does not
realise the certified positive-level affine current algebra: it carries the
opposite double-pole sign, it is not projectively consistent, and its law is not
fixed by the holomorphic moments.  This benchmark is therefore a statement about
two *auxiliary positive priors*, nothing more.

The only permitted claim: a symmetry-informed cubic statistic can provide
finite-sample predictive information for distinguishing the auxiliary positive
priors where generic polynomial features fail to exploit the signal efficiently.

It is NOT conformal-block learning, level-rank learning, WZW compression, or
physical current classification.
"""
from __future__ import annotations

import argparse
import csv
import itertools
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from nnwzw.geometry import higher_moments as HM          # noqa: E402
from nnwzw.positivity import sign_theorem as ST          # noqa: E402

OUT = ROOT / "campaigns" / "aux_cubic_learning_v1"
N_COLOUR = 2
PROBES = np.exp(2j * np.pi * np.arange(3) / 3)
CASES = ((1, 8), (2, 3))
TRAIN_SIZES = (50, 100, 200, 500, 1000, 2000, 5000)
N_TEST = 40000
N_POP = 400000
SEEDS = (11, 22, 33, 44, 55)


def sample_currents(n, k, n_draws, seed, batch=20000):
    """Normalised currents J_hat at the frozen probes; one row per prior draw."""
    a = HM.propagator_matrix(PROBES)
    t = HM.generators(n)
    dim, m = len(t), len(PROBES)
    rng = np.random.default_rng(seed)
    out = np.empty((n_draws, dim, m), dtype=complex)
    done = 0
    while done < n_draws:
        b = min(batch, n_draws - done)
        eta = (rng.normal(size=(b, k, n, m)) + 1j * rng.normal(size=(b, k, n, m))) \
            / np.sqrt(2)
        psi = np.einsum("mp,bcjp->bcjm", a, eta)
        out[done:done + b] = np.einsum("bcim,Aij,bcjm->bAm", eta.conj(), t,
                                       psi) / np.sqrt(k)
        done += b
    return out


def realify(j):
    return np.concatenate([j.real.reshape(len(j), -1),
                           j.imag.reshape(len(j), -1)], axis=1)


def cubic_statistic(j):
    """The symmetry-defined statistic: the f^{abc} contraction at three probes.

    Its population mean is proportional to K^{-1/2}; it is the unique cubic
    invariant the AG6 analysis identifies, not a feature chosen after looking at
    the data.
    """
    f = ST.structure_constants(N_COLOUR)
    a = HM.propagator_matrix(PROBES)
    probe = a[0, 1] * a[1, 2] * a[2, 0]
    val = np.einsum("abc,na,nb,nc->n", f, j[:, :, 0], j[:, :, 1], j[:, :, 2],
                    optimize=True)
    return np.real(val / (1j * probe)).reshape(-1, 1)


def poly_features(x, degree=3):
    """All monomials of degree <= `degree` in the raw realified coordinates."""
    cols = [np.ones((len(x), 1)), x]
    if degree >= 2:
        idx = list(itertools.combinations_with_replacement(range(x.shape[1]), 2))
        cols.append(np.stack([x[:, i] * x[:, j] for i, j in idx], axis=1))
    if degree >= 3:
        idx = list(itertools.combinations_with_replacement(range(x.shape[1]), 3))
        cols.append(np.stack([x[:, i] * x[:, j] * x[:, l] for i, j, l in idx],
                             axis=1))
    return np.concatenate(cols, axis=1)


def fit_eval(xtr, ytr, xte, yte):
    mu, sd = xtr.mean(0), xtr.std(0) + 1e-12
    clf = LogisticRegression(max_iter=4000, C=1.0)
    clf.fit((xtr - mu) / sd, ytr)
    return float(clf.score((xte - mu) / sd, yte))


def population_optimum(ka, kb):
    """High-precision estimate of the Bayes accuracy using the cubic statistic.

    Not closed-form: the statistic's exact law is not elementary, so this is a
    large-sample estimate with a binomial standard error, reported as such.
    """
    sa = cubic_statistic(sample_currents(N_COLOUR, ka, N_POP, seed=901)).ravel()
    sb = cubic_statistic(sample_currents(N_COLOUR, kb, N_POP, seed=902)).ravel()
    lo = min(sa.min(), sb.min())
    hi = max(sa.max(), sb.max())
    bins = np.linspace(lo, hi, 601)
    ha, _ = np.histogram(sa, bins=bins, density=True)
    hb, _ = np.histogram(sb, bins=bins, density=True)
    width = bins[1] - bins[0]
    overlap = float(np.sum(np.minimum(ha, hb)) * width)
    acc = 1.0 - 0.5 * overlap
    return dict(bayes_accuracy_estimate=acc,
                overlap=overlap, n_per_class=N_POP,
                standard_error=float(np.sqrt(acc * (1 - acc) / (2 * N_POP))),
                closed_form=False)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    sizes = TRAIN_SIZES[:4] if args.quick else TRAIN_SIZES
    n_test = 8000 if args.quick else N_TEST

    rows, pop = [], {}
    for ka, kb in CASES:
        pop[f"K={ka} vs K={kb}"] = population_optimum(ka, kb)
        te_a = sample_currents(N_COLOUR, ka, n_test, seed=7001)
        te_b = sample_currents(N_COLOUR, kb, n_test, seed=7002)
        xte_raw = np.vstack([realify(te_a), realify(te_b)])
        xte_cub = np.vstack([cubic_statistic(te_a), cubic_statistic(te_b)])
        yte = np.r_[np.zeros(len(te_a)), np.ones(len(te_b))]
        for n_tr in sizes:
            for seed in SEEDS:
                tr_a = sample_currents(N_COLOUR, ka, n_tr, seed=seed * 10 + 1)
                tr_b = sample_currents(N_COLOUR, kb, n_tr, seed=seed * 10 + 2)
                ytr = np.r_[np.zeros(n_tr), np.ones(n_tr)]
                str_tr = np.vstack([cubic_statistic(tr_a), cubic_statistic(tr_b)])
                acc_cub = fit_eval(str_tr, ytr, xte_cub, yte)
                # declared secondary arm: the invariant AND its square.  The two
                # classes differ in the whole distribution of S, not only in its
                # mean, and a single-feature logistic rule is monotone in S and so
                # cannot express a non-monotone likelihood ratio.
                acc_cub2 = fit_eval(np.concatenate([str_tr, str_tr ** 2], axis=1),
                                    ytr,
                                    np.concatenate([xte_cub, xte_cub ** 2], axis=1),
                                    yte)
                acc_gen = fit_eval(poly_features(np.vstack([realify(tr_a),
                                                            realify(tr_b)])),
                                   ytr, poly_features(xte_raw), yte)
                acc_lin = fit_eval(np.vstack([realify(tr_a), realify(tr_b)]),
                                   ytr, xte_raw, yte)
                rows.append(dict(case=f"K={ka} vs K={kb}", K_a=ka, K_b=kb,
                                 n_train_per_class=n_tr, seed=seed,
                                 acc_symmetry_cubic=acc_cub,
                                 acc_symmetry_cubic_plus_square=acc_cub2,
                                 acc_generic_poly3=acc_gen,
                                 acc_linear_raw=acc_lin))
    with (out / "aux_cubic_learning_results.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    curves = {}
    for case in sorted({r["case"] for r in rows}):
        cur = []
        for n_tr in sizes:
            sub = [r for r in rows if r["case"] == case
                   and r["n_train_per_class"] == n_tr]
            cur.append(dict(
                n_train_per_class=n_tr,
                cubic_mean=float(np.mean([r["acc_symmetry_cubic"] for r in sub])),
                cubic_std=float(np.std([r["acc_symmetry_cubic"] for r in sub], ddof=1)),
                cubic_sq_mean=float(np.mean([r["acc_symmetry_cubic_plus_square"]
                                             for r in sub])),
                cubic_sq_std=float(np.std([r["acc_symmetry_cubic_plus_square"]
                                           for r in sub], ddof=1)),
                generic_mean=float(np.mean([r["acc_generic_poly3"] for r in sub])),
                generic_std=float(np.std([r["acc_generic_poly3"] for r in sub], ddof=1)),
                linear_mean=float(np.mean([r["acc_linear_raw"] for r in sub]))))
        curves[case] = cur

    summary = dict(
        benchmark="AUX-CUBIC-LEARN",
        physical_status="NOT_WZW_PHYSICAL",
        why=("P0 established that this auxiliary sampler carries the opposite "
             "affine double-pole sign, is not projectively consistent, and is not "
             "identified by its holomorphic moments"),
        permitted_claim=("a symmetry-informed cubic statistic can provide "
                         "finite-sample predictive information for distinguishing "
                         "the auxiliary positive priors where generic polynomial "
                         "features fail to exploit the signal efficiently"),
        forbidden_claims=["conformal-block learning", "level-rank learning",
                          "WZW compression", "physical current classification"],
        n_colour=N_COLOUR, probes=[[z.real, z.imag] for z in PROBES],
        population_optimum=pop, learning_curves=curves,
        n_test_per_class=n_test, seeds=list(SEEDS))
    (out / "SUMMARY.json").write_text(json.dumps(summary, indent=2, default=float) + "\n")
    print(json.dumps({k: dict(bayes=round(v["bayes_accuracy_estimate"], 4))
                      for k, v in pop.items()}, indent=2))
    for case, cur in curves.items():
        print(f"\n{case}")
        for c in cur:
            print("  n=%5d  cubic %.4f+-%.4f  cubic+sq %.4f+-%.4f  "
                  "generic-poly3 %.4f+-%.4f  linear %.4f"
                  % (c["n_train_per_class"], c["cubic_mean"], c["cubic_std"],
                     c["cubic_sq_mean"], c["cubic_sq_std"],
                     c["generic_mean"], c["generic_std"], c["linear_mean"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
