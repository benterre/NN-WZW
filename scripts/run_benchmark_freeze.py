#!/usr/bin/env python3
"""Gate W0A parts 2-9: freeze Benchmark F and Benchmark X.

Benchmark F -- fixed-point universality, the primary benchmark.  Compares the
two *symmetric* arms only:

    2CK_SYMMETRIC_FIXEDPOINT_ARM  (tau_2 = 0,        observable G_13)
    3CK_SYMMETRIC_FIXEDPOINT_ARM  (tau_2 = tau_13,   observable G_123)

Two things are handled explicitly because getting either wrong would inflate the
apparent sample size:

1. **Deduplication.**  The published panels overlap bit-exactly (Fig2A = Fig4A =
   Fig6|tau_2=0, and Fig2B = Fig4B), so the same physical measurement appears up
   to three times in the canonical table.  Rows are collapsed on
   ``(observable, tau_1, tau_2, T)`` after mapping Fig6's rounded temperature
   axis onto the precise one.
2. **Observable consistency.**  Fig6 reports G_13 even at the symmetric
   three-channel tuning, which is *not* the same observable as Fig2B's G_123.
   Those rows are excluded from Benchmark F and reported separately rather than
   being silently mixed into the 3CK arm.

Benchmark X -- the asymmetric Fig6 grid ``(T, tau_13, tau_2) -> G_13`` -- is
frozen as a future benchmark and is NOT trained here.  It is an RG crossover
surface, not a collection of exact SU(2)_3 fixed-point samples.

Nothing is fitted in this file.
"""
from __future__ import annotations

import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from nnwzw.levelrank import cli  # noqa: E402
from nnwzw.realdata import splits as SP  # noqa: E402
from nnwzw.realdata import iftikhar2018 as I  # noqa: E402

CAMP = ROOT / "campaigns" / "wzw_realdata_benchmark_v1"

#: Benchmark F is IMMUTABLE.  Its committed fold realisation is frozen data
#: provenance: the historical generator used Python's process-salted hash(), so a
#: deterministic regeneration (correct though it now is) yields a DIFFERENT and
#: equally valid fold draw.  W1A, W1B and every frozen verdict were computed
#: against the committed draw, so replacing it would silently invalidate them.
#: Changing the split is allowed only by minting a NEW benchmark id.
BENCHMARK_ID = "F-v1"
AUTHORITATIVE_SHA256 = ("26038f051571902a3e8dcd4f31200534"
                        "ea7c5486de605a1b42a63f07e80c62d0")


def authoritative_path() -> Path:
    return CAMP / "benchmark_freeze.json"


def verify_authoritative() -> dict:
    """Recompute the frozen Benchmark F hash; never trusts a recorded value."""
    import hashlib
    p = authoritative_path()
    if not p.exists():
        return dict(present=False, matches=False, benchmark_id=BENCHMARK_ID,
                    expected=AUTHORITATIVE_SHA256, actual=None)
    actual = hashlib.sha256(p.read_bytes()).hexdigest()
    return dict(present=True, matches=actual == AUTHORITATIVE_SHA256,
                benchmark_id=BENCHMARK_ID, expected=AUTHORITATIVE_SHA256,
                actual=actual)


class BenchmarkImmutable(RuntimeError):
    """Raised when a run would replace the frozen Benchmark F definition."""


def guard_benchmark_immutability(out_dir, new_benchmark_id=None) -> None:
    """Refuse to replace the authoritative Benchmark F.

    ``--overwrite`` deliberately does NOT unlock this: a changed split is a new
    scientific object, so it must be given its own benchmark id and written
    somewhere else.
    """
    target = Path(out_dir) / "benchmark_freeze.json"
    if target.resolve() != authoritative_path().resolve():
        return
    if not target.exists():
        return
    state = verify_authoritative()
    if new_benchmark_id and new_benchmark_id != BENCHMARK_ID:
        raise BenchmarkImmutable(
            f"benchmark id {new_benchmark_id!r} must be written to its own "
            f"directory, not over {BENCHMARK_ID}; pass --out "
            f"campaigns/wzw_realdata_benchmark_{new_benchmark_id}")
    raise BenchmarkImmutable(
        f"Benchmark {BENCHMARK_ID} is frozen and will not be regenerated "
        f"(sha256 {state['actual'][:16]}...).\n"
        "  --overwrite is NOT sufficient: the historical fold draw is frozen "
        "data provenance and every W1A/W1B verdict depends on it.\n"
        "  To introduce a changed split, mint a new id: "
        "--new-benchmark-id F-v2 --out campaigns/wzw_realdata_benchmark_F-v2")
DERIVED = ROOT / "external_data" / "derived"

# ---- predeclared, before any fit ------------------------------------------
T_CUT_mK = 18.0
N_FOLDS = 5
SEED = 20260909
SUBSAMPLE_FRACTIONS = [0.25, 0.50, 0.75, 1.00]
T_MATCH_REL = 0.02          # Fig6 rounds its temperature axis
ARMS = {I.REGIME_2CK: "G_13", I.REGIME_3CK: "G_123"}


def load_rows():
    with (DERIVED / "canonical_iftikhar2018.csv").open() as fh:
        rows = list(csv.DictReader(fh))
    for r in rows:
        r["k"] = int(r["k"])
        r["T_K"] = float(r["T_K"])
        r["T_mK"] = float(r["T_mK"])
        r["tau1"], r["tau2"] = float(r["tau1"]), float(r["tau2"])
        r["G"] = float(r["G"])
        r["uncertainty"] = float(r["uncertainty"]) if r["uncertainty"] else None
    return rows


def canonical_temperatures(rows):
    """The precise temperature ladder, taken from the panels that publish it."""
    return sorted({r["T_K"] for r in rows if r["panel"] in ("2A", "2B", "4A", "4B")})


def canonicalise_T(t, ladder):
    for c in ladder:
        if abs(c - t) / c <= T_MATCH_REL:
            return c
    return t


def deduplicate(rows, ladder):
    """Collapse the bit-exact panel repeats; prefer a row carrying an error bar."""
    best, collisions, conflicts = {}, 0, []
    for r in rows:
        key = (r["g_label"], round(r["tau1"], 4), round(r["tau2"], 4),
               round(canonicalise_T(r["T_K"], ladder), 9))
        if key in best:
            collisions += 1
            prev = best[key]
            if abs(prev["G"] - r["G"]) > 1e-12:
                conflicts.append(dict(key=[str(x) for x in key],
                                      a=prev["G"], b=r["G"],
                                      a_src=prev["source_file"], b_src=r["source_file"]))
            if prev["uncertainty"] is None and r["uncertainty"] is not None:
                best[key] = r
        else:
            best[key] = r
    out = list(best.values())
    for r in out:
        r["T_canonical_K"] = canonicalise_T(r["T_K"], ladder)
        r["T_canonical_mK"] = r["T_canonical_K"] * 1000.0
    return out, collisions, conflicts


def grouped_folds(cfgs_by_arm, n_folds, seed):
    """Deterministic, stratified by arm so every fold holds out both."""
    folds = defaultdict(list)
    for arm in sorted(cfgs_by_arm):
        members = SP.stable_order(cfgs_by_arm[arm], seed)
        for i, cfg in enumerate(members):
            folds[i % n_folds].append(cfg)
    return {i: sorted(v) for i, v in folds.items()}


def affine_feature_spec():
    """Frozen specification of the four representations for W1.

    The contract that matters: every representation receives the same
    experimentally available scalars, including the integer ``k``.  The affine
    representation must therefore earn any advantage through terms that vary
    with ``(T, tau)``, not through knowing ``k`` -- which everyone knows.
    """
    return dict(
        shared_experimental_inputs=["T_mK", "tau_13", "tau_2", "k"],
        contract=("k is supplied to GENERIC and GLOBAL_SU2 as well as to the "
                  "affine learners; no representation may win merely by having "
                  "access to the integer k"),
        representations=dict(
            GENERIC=dict(features=["T_mK", "log T", "tau_13", "tau_2", "k"],
                         depends_on_k_only=["k"], depends_on_inputs=["T", "tau"]),
            GLOBAL_SU2=dict(
                description="finite-dimensional SU(2) representation structure "
                            "only; no affine level enters",
                features=["shared inputs",
                          "Casimir j(j+1) of the impurity spin-1/2",
                          "dim(2j+1) for the finite SU(2) irreps",
                          "Clebsch-Gordan multiplicities of spin-1/2 x spin-1/2"],
                depends_on_k_only=["k"],
                depends_on_inputs=["T", "tau"],
                level_dependent_terms=[]),
            AFFINE_CORRECT=dict(
                description="certified su(2)_k current-algebra data at the "
                            "physical channel number (k=2 -> SU(2)_2 certified "
                            "in this gate, k=3 -> SU(2)_3 already certified)",
                level_only_terms=[
                    "conformal weights h_j = j(j+1)/(k+2) of the integrable primaries",
                    "central charge c = 3k/(k+2)",
                    "number of integrable primaries k+1",
                    "quantum dimensions from the Kac-Peterson S matrix",
                    "fusion multiplicities N_{ij}^l of su(2)_k"],
                input_dependent_terms=[
                    "x = log(T / T_ref) folded against each h_j: "
                    "T^{2h_j} style scaling coordinates evaluated at the measured T",
                    "tau-dependent boundary-coupling coordinate g(tau_13, tau_2) "
                    "entering the same primary channels",
                    "per-primary channel weights w_j(tau) built from the fusion "
                    "multiplicities contracted with the measured transmissions"],
                note=("the level-only terms are constants within an arm, so they "
                      "cannot by themselves separate temperatures or tunings; the "
                      "inductive bias lives in how the input-dependent terms are "
                      "organised by the primary/fusion structure")),
            AFFINE_WRONG_K=dict(
                description="identical construction at the wrong level, global "
                            "SU(2) preserved",
                swap="k=2 <-> k=3 on the fixed-point benchmark",
                mandatory=True),
            CFT_SCALING=dict(
                description="separate future baseline for analytic predictions "
                            "that explicitly use known asymptotic exponents",
                excluded_from_affine=True,
                reason=("encoding the measured low-temperature conductance "
                        "exponent as a feature would test knowledge of the "
                        "answer, not a representational inductive bias")),
        ),
        downstream=dict(one_matched_small_architecture=True,
                        hyperparameter_search_before_first_frozen_run=False),
    )


def main(argv=None) -> int:
    parser = cli.build_parser(
        "Freeze Benchmark F (fixed-point) and Benchmark X (RG crossover).",
        cli.EXACT_CHEAP, "campaigns/wzw_realdata_benchmark_v1", seeded=True,
        extra=[(["--new-benchmark-id"], dict(
            default=None,
            help="mint a NEW benchmark id; required to introduce a changed "
                 "split. --overwrite alone will not replace the frozen one"))])
    args = parser.parse_args(argv)
    guard_benchmark_immutability(args.out, args.new_benchmark_id)
    Path(args.out).mkdir(parents=True, exist_ok=True)
    DERIVED.mkdir(parents=True, exist_ok=True)
    started = cli.announce(args, "benchmark freeze (no training)")
    seed = args.seed if args.seed is not None else SEED

    rows = load_rows()
    ladder = canonical_temperatures(rows)
    dedup, collisions, conflicts = deduplicate(rows, ladder)

    # ---- regime census on deduplicated measurements ----
    census = {}
    for reg in (I.REGIME_2CK, I.REGIME_3CK, I.REGIME_CROSSOVER):
        sub = [r for r in dedup if r["regime"] == reg]
        by_obs = Counter(r["g_label"] for r in sub)
        census[reg] = dict(
            unique_measurements=len(sub),
            configurations=len({r["configuration_id"] for r in sub}),
            observables=dict(by_obs),
            temperatures_mK=sorted({round(r["T_canonical_mK"], 3) for r in sub}),
            n_temperatures=len({round(r["T_canonical_mK"], 3) for r in sub}))

    # ---- Benchmark F ----
    fixed = [r for r in dedup
             if r["regime"] in ARMS and r["g_label"] == ARMS[r["regime"]]]
    excluded = [r for r in dedup
                if r["regime"] in ARMS and r["g_label"] != ARMS[r["regime"]]]
    cfgs_by_arm = defaultdict(set)
    for r in fixed:
        cfgs_by_arm[r["regime"]].add(r["configuration_id"])
    folds = grouped_folds(cfgs_by_arm, N_FOLDS, seed)

    warm = [r for r in fixed if r["T_canonical_mK"] >= T_CUT_mK]
    cold = [r for r in fixed if r["T_canonical_mK"] < T_CUT_mK]
    primary_task, secondary_task = [], []
    for i in range(N_FOLDS):
        held = set(folds[i])
        tr_w = [r for r in warm if r["configuration_id"] not in held]
        primary_task.append(dict(
            fold=i,
            train_observations=len(tr_w),
            train_configurations=len({r["configuration_id"] for r in tr_w}),
            test_cold_seen_config=len([r for r in cold
                                       if r["configuration_id"] not in held]),
            test_cold_heldout_config=len([r for r in cold
                                          if r["configuration_id"] in held]),
            heldout_configurations=len(held),
            heldout_2CK=len([c for c in held if c.startswith("k2")]),
            heldout_3CK=len([c for c in held if c.startswith("k3")])))
        tr = [r for r in fixed if r["configuration_id"] not in held]
        te = [r for r in fixed if r["configuration_id"] in held]
        secondary_task.append(dict(fold=i, train_observations=len(tr),
                                   test_observations=len(te),
                                   train_configurations=len(
                                       {r["configuration_id"] for r in tr}),
                                   test_configurations=len(held)))

    # ---- Benchmark X (frozen, not trained) ----
    xrows = [r for r in dedup if r["regime"] == I.REGIME_CROSSOVER]
    bench_x = dict(
        status="FROZEN_NOT_TRAINED_IN_W0A",
        mapping="(T, tau_13, tau_2) -> G_13",
        interpretation=("RG crossover surface between the 2CK and 3CK fixed "
                        "points; NOT independent realisations of the symmetric "
                        "SU(2)_3 fixed point"),
        unique_measurements=len(xrows),
        configurations=len({r["configuration_id"] for r in xrows}),
        tau_13_levels=sorted({round(r["tau1"], 4) for r in xrows}),
        tau_2_levels=sorted({round(r["tau2"], 4) for r in xrows}),
        temperatures_mK=sorted({round(r["T_canonical_mK"], 3) for r in xrows}),
        grid_shape=[len({round(r["tau2"], 4) for r in xrows}),
                    len({round(r["tau1"], 4) for r in xrows}),
                    len({round(r["T_canonical_mK"], 3) for r in xrows})],
        observable="G_13 (channel 1&3 conductance, retained even when tau_2>0)")

    # ---- leakage audit ----
    seen = set()
    dup_fold = False
    for cs in folds.values():
        if seen & set(cs):
            dup_fold = True
        seen |= set(cs)
    leak = dict(
        no_row_level_random_split=True,
        grouping_key="configuration_id = (k, tau_13, tau_2)",
        each_configuration_in_exactly_one_fold=not dup_fold,
        duplicate_measurements_collapsed=collisions,
        duplicate_value_conflicts=len(conflicts),
        observable_mixing_prevented=True,
        excluded_symmetric_3CK_G13_rows=len(excluded),
        fitted_T_kondo_excluded_from_features=True,
        analytic_exponent_excluded_from_AFFINE_CORRECT=True,
        cft_scaling_is_a_separate_baseline=True)

    payload = dict(
        campaign="wzw_realdata_benchmark_v1",
        predeclared=dict(T_cut_mK=T_CUT_mK, n_folds=N_FOLDS, seed=seed,
                         subsample_fractions=SUBSAMPLE_FRACTIONS,
                         declared_before_any_fit=True,
                         sample_efficiency_is_a_primary_endpoint=True,
                         hypothesis_may_be_low_data_advantage_only=True),
        regime_definitions={
            I.REGIME_2CK: "tau_2 = 0, channels 1 and 3 symmetric; observable G_13",
            I.REGIME_3CK: (f"|tau_2 - tau_13| <= {I.TAU_TOL} (source precision); "
                           "observable G_123"),
            I.REGIME_CROSSOVER: "every other Fig.6 tuning; RG crossover surface"},
        deduplication=dict(collisions_collapsed=collisions,
                           value_conflicts=conflicts,
                           temperature_ladder_K=ladder,
                           fig6_temperature_match_rel=T_MATCH_REL),
        regime_census=census,
        benchmark_F=dict(
            status="FROZEN",
            arms=ARMS,
            unique_measurements=len(fixed),
            configurations=sum(len(v) for v in cfgs_by_arm.values()),
            configurations_per_arm={k: len(v) for k, v in cfgs_by_arm.items()},
            observations_per_arm={k: len([r for r in fixed if r["regime"] == k])
                                  for k in ARMS},
            temperatures_mK=sorted({round(r["T_canonical_mK"], 3) for r in fixed}),
            warm_observations=len(warm), cold_observations=len(cold),
            primary_task=dict(
                description="train T >= 18 mK, predict measured G at T < 18 mK",
                folds=primary_task),
            secondary_task=dict(
                description="grouped interpolation over held-out device tunings",
                folds=secondary_task),
            folds={str(i): folds[i] for i in folds},
            excluded_rows=dict(
                count=len(excluded),
                reason=("Fig6 reports G_13 at the symmetric 3-channel tuning, "
                        "a different observable from Fig2B's G_123; kept out of "
                        "the 3CK arm rather than mixed in"))),
        benchmark_X=bench_x,
        fair_comparison_contract=affine_feature_spec(),
        statistical_unit=dict(
            primary_unit="device tuning (configuration_id)",
            independent_units_total=sum(len(v) for v in cfgs_by_arm.values()),
            independent_units_per_arm={k: len(v) for k, v in cfgs_by_arm.items()},
            repeated_measurements=("rows at several temperatures from one tuning "
                                   "are repeated measurements of one unit"),
            confidence_intervals=("configuration-level paired comparisons; never "
                                  "treat rows as independent samples"),
            predeclared_paired_comparisons=[
                "AFFINE_CORRECT vs GENERIC", "AFFINE_CORRECT vs GLOBAL_SU2",
                "AFFINE_CORRECT vs AFFINE_WRONG_K",
                "AFFINE_CORRECT vs CFT_SCALING"]),
        leakage_audit=leak,
        training_performed=False)

    cli.write_json(args.out, "benchmark_freeze.json", payload)
    fields = ["configuration_id", "regime", "g_label", "k", "tau1", "tau2",
              "T_canonical_mK", "G", "uncertainty", "source_file", "source_row"]
    cli.write_csv(DERIVED, "benchmark_F_measurements.csv",
                  [{k: r.get(k) for k in fields} for r in sorted(
                      fixed, key=lambda r: (r["regime"], r["tau1"],
                                            r["T_canonical_mK"]))], fields)

    print(f"  deduplicated {collisions} repeated measurements "
          f"({len(conflicts)} value conflicts)")
    for reg, c in census.items():
        print(f"  {reg:32s} {c['configurations']:3d} tunings  "
              f"{c['unique_measurements']:4d} obs  {c['n_temperatures']} T  "
              f"{dict(c['observables'])}")
    bf = payload["benchmark_F"]
    print(f"  Benchmark F: {bf['configurations']} tunings "
          f"{bf['observations_per_arm']}, {bf['unique_measurements']} obs, "
          f"warm {bf['warm_observations']} / cold {bf['cold_observations']}")
    print(f"  Benchmark X: grid {bench_x['grid_shape']} = "
          f"{bench_x['unique_measurements']} obs, FROZEN NOT TRAINED")
    ok = (not dup_fold and not conflicts)
    return cli.finish(ok, started, "frozen; no training performed")


if __name__ == "__main__":
    raise SystemExit(main())
