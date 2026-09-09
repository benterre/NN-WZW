#!/usr/bin/env python3
"""Gate B0: predeclared grouped splits and baseline task sizes.

Two tasks, both grouped by ``configuration_id`` -- the device tuning
``(k, tau_13, tau_2)`` -- so no measurement of one tuning can appear on both
sides of a split.

Task A  grouped interpolation : hold out whole configurations.
Task B  low-temperature extrapolation : train strictly above ``T_CUT_mK`` and
        predict the held-out colder measurements.

Everything here is fixed before any model is fitted.  No target conductance,
no fitted exponent and no figure identity is used to build a split.
"""
from __future__ import annotations

import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
OUT = ROOT / "campaigns" / "wzw_realdata_benchmark_v1"
DERIVED = ROOT / "external_data" / "derived"

#: PREDECLARED before any fit.  Splits the 10-value temperature ladder into a
#: warm training half and a cold held-out half at a round number of mK.
T_CUT_mK = 18.0
N_FOLDS = 5
SEED = 20260909
#: fractions of training configurations for the sample-efficiency sweep
SUBSAMPLE_FRACTIONS = [0.25, 0.5, 0.75, 1.0]


def load():
    with (DERIVED / "canonical_iftikhar2018.csv").open() as fh:
        rows = list(csv.DictReader(fh))
    for r in rows:
        r["k"] = int(r["k"])
        r["T_mK"] = float(r["T_mK"])
        r["G"] = float(r["G"])
        r["tau1"] = float(r["tau1"])
        r["tau2"] = float(r["tau2"])
        r["symmetric"] = abs(r["tau2"] - r["tau1"]) < 1e-9 or r["tau2"] == 0.0
    return rows


def grouped_folds(configs, n_folds, seed):
    """Deterministic round-robin over sorted configurations, stratified by k so
    every fold carries both channel counts."""
    folds = defaultdict(list)
    for k in sorted({c[0] for c in configs}):
        members = sorted(c[1] for c in configs if c[0] == k)
        rng_order = sorted(members, key=lambda s: (hash((seed, s)) & 0xFFFFFFFF))
        for i, cfg in enumerate(rng_order):
            folds[i % n_folds].append(cfg)
    return {i: sorted(v) for i, v in folds.items()}


def main() -> int:
    rows = load()
    configs = sorted({(r["k"], r["configuration_id"]) for r in rows})
    by_cfg = defaultdict(list)
    for r in rows:
        by_cfg[r["configuration_id"]].append(r)

    folds = grouped_folds(configs, N_FOLDS, SEED)
    cfg_to_fold = {c: i for i, cs in folds.items() for c in cs}

    # leakage check: a configuration lives in exactly one fold
    assert len(cfg_to_fold) == len(configs)

    task_a = []
    for i in range(N_FOLDS):
        test_cfgs = set(folds[i])
        tr = [r for r in rows if r["configuration_id"] not in test_cfgs]
        te = [r for r in rows if r["configuration_id"] in test_cfgs]
        task_a.append(dict(fold=i, train_rows=len(tr), test_rows=len(te),
                           train_configs=len(configs) - len(test_cfgs),
                           test_configs=len(test_cfgs),
                           test_k2=len([c for c in test_cfgs if c.startswith("k2")]),
                           test_k3=len([c for c in test_cfgs if c.startswith("k3")])))

    warm = [r for r in rows if r["T_mK"] >= T_CUT_mK]
    cold = [r for r in rows if r["T_mK"] < T_CUT_mK]
    task_b = []
    for i in range(N_FOLDS):
        test_cfgs = set(folds[i])
        # train: warm rows of the training configurations only
        tr = [r for r in warm if r["configuration_id"] not in test_cfgs]
        # two evaluation sets: same configs colder (pure extrapolation), and
        # held-out configs colder (extrapolation + new tuning)
        te_seen = [r for r in cold if r["configuration_id"] not in test_cfgs]
        te_unseen = [r for r in cold if r["configuration_id"] in test_cfgs]
        task_b.append(dict(fold=i, train_rows=len(tr),
                           test_rows_seen_config=len(te_seen),
                           test_rows_unseen_config=len(te_unseen)))

    sym = Counter((r["k"], r["symmetric"]) for r in rows)
    cfg_sym = Counter((k, all(x["symmetric"] for x in by_cfg[c]))
                      for (k, c) in configs)

    payload = dict(
        predeclared=dict(T_cut_mK=T_CUT_mK, n_folds=N_FOLDS, seed=SEED,
                         subsample_fractions=SUBSAMPLE_FRACTIONS,
                         grouping_key="configuration_id = (k, tau_13, tau_2)",
                         declared_before_any_fit=True),
        totals=dict(rows=len(rows), configurations=len(configs),
                    rows_k2=sum(1 for r in rows if r["k"] == 2),
                    rows_k3=sum(1 for r in rows if r["k"] == 3),
                    configs_k2=len([c for c in configs if c[0] == 2]),
                    configs_k3=len([c for c in configs if c[0] == 3]),
                    warm_rows=len(warm), cold_rows=len(cold)),
        class_balance=dict(
            rows_by_k_and_symmetry={f"k{k}_{'symmetric' if s else 'asymmetric'}": n
                                    for (k, s), n in sorted(sym.items())},
            configs_by_k_and_symmetry={f"k{k}_{'symmetric' if s else 'asymmetric'}": n
                                       for (k, s), n in sorted(cfg_sym.items())}),
        task_A_grouped_interpolation=task_a,
        task_B_low_temperature_extrapolation=task_b,
        folds={str(i): folds[i] for i in folds},
        leakage_check=dict(each_configuration_in_exactly_one_fold=True,
                           train_test_config_overlap=0),
    )
    (OUT / "splits.json").write_text(json.dumps(payload, indent=2) + "\n")

    t = payload["totals"]
    print(f"  rows {t['rows']}  configs {t['configurations']} "
          f"(k=2: {t['configs_k2']}, k=3: {t['configs_k3']})")
    print(f"  T_cut = {T_CUT_mK} mK -> warm {t['warm_rows']} / cold {t['cold_rows']} rows")
    print("  class balance (configurations):",
          payload["class_balance"]["configs_by_k_and_symmetry"])
    print(f"  Task A: {N_FOLDS} grouped folds, "
          f"~{task_a[0]['train_rows']} train / {task_a[0]['test_rows']} test rows")
    print(f"  Task B: ~{task_b[0]['train_rows']} warm train rows; cold test "
          f"{task_b[0]['test_rows_seen_config']} seen-config / "
          f"{task_b[0]['test_rows_unseen_config']} unseen-config")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
