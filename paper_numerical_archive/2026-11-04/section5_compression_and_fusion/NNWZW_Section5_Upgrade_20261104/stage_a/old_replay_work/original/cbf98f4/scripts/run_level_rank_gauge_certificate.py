#!/usr/bin/env python3
"""Exact semantic-gauge covariance certificate.

Relabels the semantic sectors of the two theories independently,

    M_L^sigma(a,b,c) = M_L(sigma_L^-1 a, sigma_L^-1 b, sigma_L^-1 c)

and likewise on the right, and requires -- on every tensor entry of every
tested gauge -- both

    Theta^sigma = sigma_R Theta sigma_L^-1        (the formula)
    M_L^sigma(t) = M_R^sigma(Theta^sigma t)       (the intertwining)

checked separately.  It then recomputes |Aut(M)|, the alignment-class count,
H_align, m*, the wrong-class distortion multiset and the m_eps phase diagram
from scratch in the relabelled coordinates and requires exact equality with the
canonical-gauge values.

Full gauge enumeration is used whenever the gauge group is small (Q <= 3); for
Q = 5 the default is a deterministic sample, with --full-enumeration available.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from nnwzw.levelrank import alignment as al
from nnwzw.levelrank import backend as bk
from nnwzw.levelrank import cli

FROZEN_SEED = 20260809


def main(argv=None) -> int:
    parser = cli.build_parser(
        "Exact gauge-covariance certificate over the certified pairs.",
        cli.FINITE_ENUMERATION, "campaigns/level_rank_gauge_certificate", seeded=True,
        extra=[(["--gauges"], dict(type=int, default=200,
                                   help="sampled gauges per pair when not enumerating")),
               (["--full-enumeration"], dict(action="store_true",
                                              help="enumerate the whole gauge group even "
                                                   "for Q=5 (14400 gauges; minutes)"))])
    args = parser.parse_args(argv)
    started = cli.announce(args, "level-rank gauge covariance certificate")
    if cli.guard_output(args):
        return 0
    seed = args.seed if args.seed is not None else FROZEN_SEED

    limit = 10 ** 9 if args.full_enumeration else 1296
    rows, phase_rows, failures = [], [], []
    trials_record = {}

    for label, left_nk, right_nk in bk.CERTIFIED_PAIRS:
        pair = bk.load_pair(label, left_nk, right_nk, args.experiments_root)
        info = al.analyse(pair["M_left"], pair["M_right"])
        reference = {
            "aut_order": len(info["aut_right"]),
            "n_classes": info["n_classes"],
            "H_align": round(info["H_align"], 12),
            "m_star": info["m_star"],
            "spectrum": sorted((info["classes"][k]["d0"], info["classes"][k]["d1"],
                                info["classes"][k]["d2sq"]) for k in info["keys"]),
            "phase": [(str(r["eps_lower"]), r["m_eps"])
                      for r in al.epsilon_phase_diagram(info, pair["triples"])],
        }
        trials, mode, universe = al.gauge_ensemble(
            pair["Q"], seed + pair["Q"], n_sampled=args.gauges, full_enum_limit=limit)
        cov_formula = cov_intertwine = inv = 0
        for i, (sigma_l, sigma_r) in enumerate(trials):
            formula, intertwines, _ = al.verify_gauge_covariance(
                pair["M_left"], pair["M_right"], pair["theta"], sigma_l, sigma_r)
            cov_formula += not formula
            cov_intertwine += not intertwines
            gauged = al.analyse(al.relabel(pair["M_left"], sigma_l),
                                al.relabel(pair["M_right"], sigma_r))
            got = {
                "aut_order": len(gauged["aut_right"]),
                "n_classes": gauged["n_classes"],
                "H_align": round(gauged["H_align"], 12),
                "m_star": gauged["m_star"],
                "spectrum": sorted((gauged["classes"][k]["d0"], gauged["classes"][k]["d1"],
                                    gauged["classes"][k]["d2sq"]) for k in gauged["keys"]),
            }
            # the phase diagram is the costliest invariant; recompute it on a
            # declared subsample and the whole ensemble when enumeration is cheap
            if pair["Q"] <= 3 or i < 25:
                got["phase"] = [(str(r["eps_lower"]), r["m_eps"])
                                for r in al.epsilon_phase_diagram(gauged, pair["triples"])]
            if any(got[k] != reference[k] for k in got):
                inv += 1
        ok = cov_formula == 0 and cov_intertwine == 0 and inv == 0
        if not ok:
            failures.append(f"{label}: formula {cov_formula}, intertwine {cov_intertwine}, "
                            f"invariants {inv}")
        rows.append({
            "pair": label, "Q": pair["Q"], "gauges": len(trials), "gauge_mode": mode,
            "gauge_universe": universe,
            "theta_formula_failures": cov_formula,
            "theta_intertwine_failures": cov_intertwine,
            "invariant_failures": inv,
            "aut_order": reference["aut_order"], "alignment_classes": reference["n_classes"],
            "H_align_bits": reference["H_align"], "m_star": reference["m_star"],
            "phase_recomputed_on": len(trials) if pair["Q"] <= 3 else min(25, len(trials)),
            "certificate": "PASS" if ok else "FAIL",
        })
        trials_record[label] = {"mode": mode, "seed": seed + pair["Q"], "universe": universe,
                                "n_trials": len(trials),
                                "canonical_gauge_forced": False}
        for r in al.epsilon_phase_diagram(info, pair["triples"]):
            phase_rows.append({
                "pair": label,
                "eps_lower": str(r["eps_lower"]),
                "eps_lower_float": float(r["eps_lower"]),
                "eps_upper": str(r["eps_upper"]) if r["eps_upper"] is not None else "inf",
                "m_eps": r["m_eps"],
                "calibration_set": str([list(t) for t in r["calibration_set"]]),
                "worst_surviving_d1": str(r["worst_surviving_d1"]),
            })
        print(f"  {label}: {len(trials)} gauges ({mode}) -> {rows[-1]['certificate']}",
              flush=True)

    cli.write_csv(args.out, "gauge_certificate.csv", rows)
    cli.write_csv(args.out, "epsilon_phase_diagram.csv", phase_rows)
    cli.write_json(args.out, "gauge_trials.json", trials_record)
    cli.write_json(args.out, "summary.json", {
        "campaign_id": "level_rank_gauge_certificate",
        "cost_class": cli.FINITE_ENUMERATION, "seed": seed,
        "full_enumeration": bool(args.full_enumeration),
        "all_pass": not failures, "failures": failures, "pairs": rows,
        "backend_artifact_sha256": bk.artifact_hashes(args.experiments_root),
    })
    for f in failures:
        cli.fail(f)
    total = sum(r["gauges"] for r in rows)
    return cli.finish(not failures, started,
                      f"{len(rows)} pairs certified over {total} semantic gauges")


if __name__ == "__main__":
    raise SystemExit(main())
