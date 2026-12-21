#!/usr/bin/env python3
"""Gate W0A part 1: certify SU(2)_2 with the frozen generic machinery.

SU(2)_2 is the affine algebra the two-channel charge-Kondo arm needs.  It was
absent from the eight theories the frozen suite covers, so it is certified here
using *exactly* the same implementations, tolerances and covariance settings --
this driver imports the frozen certification functions and calls them at
``(N, K) = (2, 2)``.  There is no SU(2)_2-specific mathematics anywhere in this
file; if the shared implementation is wrong, this run is wrong too, which is the
point.

The frozen backend's own output CSVs are NOT regenerated: their SHA-256 hashes
are pinned by the level-rank campaigns, and re-running the backend suite would
invalidate them.  Results land in this campaign's directory instead.

Scope: certifying SU(2)_2 says nothing about any level-rank family claim.  It is
here only so the real-data current-algebra benchmark has a certified k=2 arm.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from nnwzw.levelrank import cli  # noqa: E402
from nnwzw.levelrank.backend import experiments_root, load_backend  # noqa: E402

TARGET = (2, 2)
#: theories already certified by the frozen suite, used as the reference standard
REFERENCE = [(2, 3), (2, 4), (2, 5)]


def _import_frozen():
    root = experiments_root()
    for p in (root.parent, root, root / "experiments"):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))
    import run_sun_neural_affine_current_certification as affine
    import run_sun_neural_primary_certification as primary
    return affine, primary


def affine_certification(affine, N, K, args):
    rows, summary = affine._single_theory(N, K, args)
    return rows, summary


def primary_certification(primary, N, K):
    rows, summary, modules = primary._certify_theory(N, K)
    return rows, summary, modules


def backend_certification(N, K):
    """Kac-Peterson modular data, Verlinde properties, alcove, simple currents."""
    B = load_backend()
    d = B._load_theory(N, K)
    diag = dict(d.backend_diag)
    fusion = np.asarray(d.fusion)
    fint = np.rint(fusion)
    # integrable alcove for SU(2)_K is exactly lambda_1 = 0..K, i.e. j = 0..K/2
    expected_alcove = [(j,) for j in range(K + 1)]
    alcove_ok = list(d.parts) == expected_alcove
    spins = [f"{j}/2" if j % 2 else str(j // 2) for j in range(K + 1)]
    return dict(
        theory=f"SU({N})_{K}", N=N, K=K,
        n_primaries=len(d.parts),
        primaries=[list(p) for p in d.parts],
        primary_spins_j=spins,
        alcove_matches_integrable_set=alcove_ok,
        backend_status=d.backend_status,
        unitarity_max_error=diag["unitarity_max_error"],
        integrality_max_error=diag["integrality_max_error"],
        associativity_max_error=diag["associativity_max_error"],
        nonneg_min_value=diag["nonneg_min_value"],
        fusion_is_integral=bool(np.max(np.abs(fusion - fint)) < 1e-9),
        fusion_max_integrality_residual=float(np.max(np.abs(fusion - fint))),
        fusion_min_entry=float(fusion.min()),
        fusion_nonnegative=bool(fusion.min() > -1e-9),
        quantum_dimensions={str(k): float(v) for k, v in d.qdim.items()},
        simple_current_index=d.simple_current_index,
        simple_current_order=d.simple_current_order,
        orbits=[list(o) for o in d.orbits],
        fusion_tensor=fint.astype(int).tolist(),
    )


def main(argv=None) -> int:
    parser = cli.build_parser(
        "Certify SU(2)_2 with the frozen generic WZW certification machinery.",
        cli.NUMERICAL_CHEAP,
        "campaigns/wzw_realdata_benchmark_v1/su2_2_certification", seeded=True,
        extra=[(["--width"], dict(type=int, default=4096,
                                  help="neural readout width (frozen default)")),
               (["--covariance-mode"], dict(default="exact_neural_covariance",
                                            help="frozen default")),
               (["--reference"], dict(action="store_true",
                                      help="also re-certify SU(2)_3/4/5 to show "
                                           "the standards are identical"))])
    args = parser.parse_args(argv)
    started = cli.announce(args, "SU(2)_2 certification")
    if cli.guard_output(args):
        return 0
    seed = args.seed if args.seed is not None else 1234
    aargs = SimpleNamespace(covariance_mode=args.covariance_mode,
                            width=args.width, seed=seed)

    affine, primary = _import_frozen()
    print(f"  shared tolerances: affine PASS_TOL={affine.PASS_TOL:g} "
          f"primary PASS_TOL={primary.PASS_TOL:g}")
    print(f"  covariance={aargs.covariance_mode} width={aargs.width} seed={aargs.seed}")

    theories = [TARGET] + (REFERENCE if args.reference else [])
    results, detail_rows = {}, []
    for (N, K) in theories:
        label = f"SU({N})_{K}"
        arows, asum = affine_certification(affine, N, K, aargs)
        prows, psum, _mods = primary_certification(primary, N, K)
        back = backend_certification(N, K)
        detail_rows += [dict(gate="affine", **r) for r in arows]
        detail_rows += [dict(gate="primary", **r) for r in prows]
        results[label] = dict(affine=asum, primary=psum, backend=back)
        astat = asum["overall_status"]
        pstat = psum["final_label"]
        print(f"  {label}: affine {astat} | primary {pstat} | backend "
              f"{back['backend_status']} ({back['n_primaries']} primaries "
              f"j={','.join(back['primary_spins_j'])})")

    tgt = results[f"SU({TARGET[0]})_{TARGET[1]}"]
    a, p, b = tgt["affine"], tgt["primary"], tgt["backend"]
    gates = {
        "affine_current_ope_closes_at_level_k": (
            a["overall_status"] == "SUN_NEURAL_AFFINE_CURRENT_CERTIFIED"),
        "primary_sector_certified": p["final_label"].endswith("CERTIFIED"),
        "all_integrable_primaries_covered": (
            int(p["n_weights_tested"]) == int(p["n_primary_readouts_implemented"])
            == b["n_primaries"] == TARGET[1] + 1),
        "alcove_is_the_integrable_set": b["alcove_matches_integrable_set"],
        "backend_modular_data_pass": b["backend_status"] == "PASS",
        "verlinde_integral": b["fusion_is_integral"],
        "verlinde_nonnegative": b["fusion_nonnegative"],
        # A negative control is certified by FAILING its target; the frozen
        # suite records that outcome as PASS_NEGATIVE_CONTROL, so the correct
        # check is equality with the frozen convention, not a "FAIL" prefix.
        "negative_controls_fail_normally": (
            a["wrong_level_control_status"] == "PASS_NEGATIVE_CONTROL"
            and a["wrong_root_control_status"] == "PASS_NEGATIVE_CONTROL"
            and p["negative_controls_status"] == "PASS_NEGATIVE_CONTROL"),
    }
    verdict = "SU2_2_CERTIFIED" if all(gates.values()) else "SU2_2_NOT_CERTIFIED"

    payload = dict(
        campaign="wzw_realdata_benchmark_v1/su2_2_certification",
        target=f"SU({TARGET[0]})_{TARGET[1]}",
        purpose=("certified k=2 arm for the real-data charge-Kondo benchmark; "
                 "NOT a level-rank family claim"),
        machinery=dict(
            affine_module="run_sun_neural_affine_current_certification",
            primary_module="run_sun_neural_primary_certification",
            backend_module="run_sun_cominimal_level_rank_closure",
            one_off_implementation=False,
            frozen_backend_outputs_regenerated=False,
            affine_pass_tol=affine.PASS_TOL, primary_pass_tol=primary.PASS_TOL,
            covariance_mode=aargs.covariance_mode, width=aargs.width, seed=aargs.seed),
        gates=gates, verdict=verdict,
        negative_control_convention=(
            "controls are certified by failing their target; the frozen suite "
            "records that as PASS_NEGATIVE_CONTROL"),
        results=results)
    cli.write_json(args.out, "su2_2_certification.json", payload)
    if detail_rows:
        keys = sorted({k for r in detail_rows for k in r})
        cli.write_csv(args.out, "certification_detail.csv",
                      [{k: r.get(k) for k in keys} for r in detail_rows], keys)
    for g, ok in gates.items():
        if not ok:
            cli.fail(f"gate failed: {g}")
    return cli.finish(all(gates.values()), started, verdict)


if __name__ == "__main__":
    raise SystemExit(main())
