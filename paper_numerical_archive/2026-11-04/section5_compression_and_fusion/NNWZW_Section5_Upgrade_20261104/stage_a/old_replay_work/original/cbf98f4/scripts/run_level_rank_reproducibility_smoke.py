#!/usr/bin/env python3
"""Fast exact reproducibility check -- the recommended first command.

Verifies the structural backbone of every final claim without any neural
retraining: certified pairs load, capacity laws hold, Theta intertwines each
semantic tensor, Aut(M) and the alignment quotient reproduce, m* reproduces as
1, 1, 2, 3, and the semantic gauge acts covariantly leaving every atlas
invariant fixed.

Runtime is seconds.
"""
from __future__ import annotations

import sys
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from nnwzw.capacity import level_rank_capacity as capacity
from nnwzw.levelrank import alignment as al
from nnwzw.levelrank import backend as bk
from nnwzw.levelrank import cli

#: Frozen structural reference values.  These are asserted against values
#: recomputed from the backend; they are documentation of the expected result,
#: never a substitute for computing it.
REFERENCE = {
    "SU(2)_3 <-> SU(3)_2": dict(Q=2, aut=1, classes=2, m_star=1,
                                d1_min="3/4", d1_max="3/4", free=True),
    "SU(2)_4 <-> SU(4)_2": dict(Q=3, aut=1, classes=6, m_star=1,
                                d1_min="4/9", d1_max="26/27", free=False),
    "SU(2)_5 <-> SU(5)_2": dict(Q=3, aut=1, classes=6, m_star=2,
                                d1_min="2/27", d1_max="14/27", free=True),
    "SU(3)_4 <-> SU(4)_3": dict(Q=5, aut=2, classes=60, m_star=3,
                                d1_min="26/125", d1_max="76/125", free=True),
}
GAUGE_TRIALS = 24


def main(argv=None) -> int:
    parser = cli.build_parser(
        "Fast exact reproducibility check over all four certified pairs.",
        cli.EXACT_CHEAP, "campaigns/level_rank_reproducibility_smoke", seeded=True)
    args = parser.parse_args(argv)
    started = cli.announce(args, "level-rank reproducibility smoke")
    if cli.guard_output(args):
        return 0
    seed = args.seed if args.seed is not None else 20260809

    checks, failures, rows = [], [], []

    def check(name, ok, detail=""):
        checks.append({"check": name, "pass": bool(ok), "detail": detail})
        if not ok:
            failures.append(f"{name}: {detail}")
        return ok

    # capacity laws -- independent of any pair
    for n, k in ((2, 3), (3, 2), (3, 4), (4, 3), (5, 2), (2, 5)):
        check(f"capacity_primitive_2NK_SU({n})_{k}",
              capacity.primitive_channels(n, k) == 2 * n * k)
        check(f"capacity_current_width_SU({n})_{k}",
              capacity.current_width(n, "su") == n * n - 1)
        check(f"capacity_mult_N2K_SU({n})_{k}",
              capacity.current_compute(n, k)["multiplications"] == n * n * k)
    for (nl, kl), (nr, kr) in (((2, 3), (3, 2)), ((3, 4), (4, 3))):
        check(f"capacity_primitive_swap_invariant_{nl}{kl}",
              capacity.primitive_channels(nl, kl) == capacity.primitive_channels(nr, kr))
        check(f"capacity_width_not_swap_invariant_{nl}{kl}",
              capacity.current_width(nl, "su") != capacity.current_width(nr, "su"))

    certified = {r["pair"]: r for r in bk.certification_rows(args.experiments_root)}
    for label, left_nk, right_nk in bk.CERTIFIED_PAIRS:
        ref = REFERENCE[label]
        check(f"{label}: certification gates", certified[label]["all_gates_PASS"])
        pair = bk.load_pair(label, left_nk, right_nk, args.experiments_root)
        info = al.analyse(pair["M_left"], pair["M_right"])
        theta_key = al.canonical_class(pair["theta"], info["aut_right"])
        wrong_d1 = [info["classes"][k]["d1"] for k in info["wrong"]]

        check(f"{label}: Q", pair["Q"] == ref["Q"], f"{pair['Q']} vs {ref['Q']}")
        check(f"{label}: theta intertwines whole tensor",
              info["classes"][theta_key]["d1"] == 0)
        check(f"{label}: theta uniquely zero",
              sum(1 for k in info["keys"] if info["classes"][k]["d1"] == 0) == 1)
        check(f"{label}: |Aut(M)|", len(info["aut_right"]) == ref["aut"],
              f"{len(info['aut_right'])} vs {ref['aut']}")
        check(f"{label}: Aut conjugate under theta",
              {al.compose(pair["theta"], al.compose(s, al.invert(pair["theta"])))
               for s in info["aut_left"]} == set(info["aut_right"]))
        check(f"{label}: alignment classes", info["n_classes"] == ref["classes"],
              f"{info['n_classes']} vs {ref['classes']}")
        check(f"{label}: m*", info["m_star"] == ref["m_star"],
              f"{info['m_star']} vs {ref['m_star']}")
        check(f"{label}: wrong d1 range",
              str(wrong_d1[0]) == ref["d1_min"] and str(wrong_d1[-1]) == ref["d1_max"],
              f"{wrong_d1[0]}..{wrong_d1[-1]} vs {ref['d1_min']}..{ref['d1_max']}")
        check(f"{label}: simple-current freeness",
              pair["simple_current_free_left"] == ref["free"])
        check(f"{label}: coefficients integral", pair["all_coefficients_integral"])

        # semantic gauge: covariance and invariance of every atlas quantity
        trials, mode, universe = al.gauge_ensemble(pair["Q"], seed, n_sampled=GAUGE_TRIALS)
        if mode != "full_enumeration":
            trials = trials[:GAUGE_TRIALS]
        cov_fail = inv_fail = 0
        spectrum = sorted((info["classes"][k]["d0"], info["classes"][k]["d1"],
                           info["classes"][k]["d2sq"]) for k in info["keys"])
        for sigma_l, sigma_r in trials:
            formula, intertwines, _th = al.verify_gauge_covariance(
                pair["M_left"], pair["M_right"], pair["theta"], sigma_l, sigma_r)
            if not (formula and intertwines):
                cov_fail += 1
            gauged = al.analyse(al.relabel(pair["M_left"], sigma_l),
                                al.relabel(pair["M_right"], sigma_r))
            got = sorted((gauged["classes"][k]["d0"], gauged["classes"][k]["d1"],
                          gauged["classes"][k]["d2sq"]) for k in gauged["keys"])
            if (len(gauged["aut_right"]) != len(info["aut_right"])
                    or gauged["n_classes"] != info["n_classes"]
                    or gauged["m_star"] != info["m_star"] or got != spectrum):
                inv_fail += 1
        check(f"{label}: gauge covariance ({len(trials)} gauges, {mode})", cov_fail == 0,
              f"{cov_fail} failures")
        check(f"{label}: gauge invariants preserved", inv_fail == 0, f"{inv_fail} failures")

        rows.append({
            "pair": label, "Q": pair["Q"], "aut_order": len(info["aut_right"]),
            "alignment_classes": info["n_classes"],
            "H_align_bits": round(info["H_align"], 6),
            "m_star": info["m_star"], "greedy_length": len(info["greedy"]),
            "wrong_d1_min": str(wrong_d1[0]), "wrong_d1_max": str(wrong_d1[-1]),
            "identity_is_theta": al.canonical_class(al.identity(pair["Q"]),
                                                    info["aut_right"]) == theta_key,
            "simple_current_free": pair["simple_current_free_left"],
            "gauges_tested": len(trials), "gauge_mode": mode, "gauge_universe": universe,
        })

    su34 = next(r for r in rows if r["pair"] == "SU(3)_4 <-> SU(4)_3")
    check("SU(3)_4 <-> SU(4)_3 has 60 alignment classes", su34["alignment_classes"] == 60)
    check("m* over the family is 1,1,2,3",
          [r["m_star"] for r in rows] == [1, 1, 2, 3])

    cli.write_csv(args.out, "smoke_structure.csv", rows)
    cli.write_json(args.out, "summary.json", {
        "campaign_id": "level_rank_reproducibility_smoke",
        "cost_class": cli.EXACT_CHEAP, "seed": seed,
        "n_checks": len(checks), "n_failures": len(failures),
        "all_pass": not failures, "failures": failures,
        "pairs": rows, "checks": checks,
        "backend_artifact_sha256": bk.artifact_hashes(args.experiments_root),
    })
    for f in failures:
        cli.fail(f)
    return cli.finish(not failures, started,
                      f"{len(checks) - len(failures)}/{len(checks)} exact checks passed")


if __name__ == "__main__":
    raise SystemExit(main())
