#!/usr/bin/env python3
"""Final MLP confirmation of gauge-covariant level-rank transfer.

EXPENSIVE.  The frozen run took ~2906 s on the original environment; treat that
as provenance, not a guaranteed runtime.

Runs exactly four methods -- CERTIFIED, BLIND_IDENTITY, GREEDY_MSTAR,
WRONG_RANDOM -- on the two pairs that passed the frozen source-learnability
gate, under a deterministic gauge ensemble, with the previously frozen
symmetric-triple MLP.  No hyperparameter search; the architecture is read from
the frozen triple-learning module rather than restated.

Use --smoke for a reduced deterministic run (one gauge, one seed pair) that
exercises the whole code path in ~1 minute without reproducing the reported
numbers.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from nnwzw.levelrank import cli
from nnwzw.levelrank.models import frozen_mlp_config

CAMPAIGN = "level_rank_gauge_transfer_confirmation_v1"


def main(argv=None) -> int:
    parser = cli.build_parser(
        "Final MLP confirmation on the two learnable pairs.",
        cli.TRAINING_EXPENSIVE, f"campaigns/{CAMPAIGN}", seeded=True,
        extra=[(["--smoke"], dict(action="store_true",
                                   help="reduced deterministic run: 1 gauge, 1 split seed, "
                                        "1 init seed; exercises the path, does not "
                                        "reproduce the reported numbers"))])
    args = parser.parse_args(argv)
    started = cli.announce(args, "final gauge-covariant MLP confirmation")
    cfg = frozen_mlp_config()
    print(f"  frozen model: encoder {cfg['encoder_width']} / head {cfg['head_width']}, "
          f"{cfg['epochs']} epochs, lr {cfg['learning_rate']}, no search")
    print(f"  config source: {cfg['provenance']}")

    root = Path(__file__).resolve().parent.parent
    frozen = root / "campaigns" / CAMPAIGN / "summary.json"
    if not args.smoke:
        if frozen.exists() and args.skip_existing:
            print(f"  [skip-existing] {frozen} already present; nothing to do")
            return cli.finish(True, started, "frozen results retained")
        if frozen.exists() and not args.overwrite:
            raise SystemExit(
                f"refusing to overwrite frozen results in campaigns/{CAMPAIGN}\n"
                "  this is the expensive final confirmation (~2906 s on the original\n"
                "  environment); pass --overwrite to regenerate, --skip-existing to keep,\n"
                "  or --smoke for a reduced deterministic run")

    import run_gauge_confirmation_v1 as driver

    if args.smoke:
        driver.SPLIT_SEEDS = [0]
        driver.INIT_SEEDS = [0]
        driver.N_GAUGES = {3: 1, 5: 1}
        driver.OUT = Path(args.out)
        print("  [smoke] 1 gauge, 1 split seed, 1 init seed -- reduced, not the "
              "reported result")
        iface, results, effects, cal, explicit, log, t0 = driver.run()
        F, ctrl, verdict, means = driver.finalize(iface, results, effects, cal,
                                                  explicit, log, t0)
        # Controls 3 and 8 are statements about the gauge *ensemble* (blind
        # identity coincides with Theta only at chance 1/B; the canonical gauge
        # is not preferentially included).  A single-gauge smoke run cannot
        # satisfy them, and neither can the predeclared effect sizes.  The smoke
        # criterion is therefore the structural controls plus the hypothesis
        # machinery running to completion.
        ENSEMBLE_ONLY = {"3_blind_identity_independent_of_canonical_labels",
                         "8_no_reverse_or_canonical_label_analysis_introduced"}
        from nnwzw.levelrank.cli import EXACT_CHEAP  # noqa: F401  (import check)
        structural = {k: v for k, v in ctrl.items()
                      if k not in ENSEMBLE_ONLY and k != "all_controls_pass"}
        ok = all(driver.controls_ok(v) for v in structural.values())
        for pair, m in means.items():
            print(f"  {pair}: " + "  ".join(f"{k}={v['target_mae']:.4f}"
                                            for k, v in m.items()))
        print(f"  structural controls: {sum(driver.controls_ok(v) for v in structural.values())}"
              f"/{len(structural)} pass "
              f"(ensemble-only controls {sorted(ENSEMBLE_ONLY)} not applicable at 1 gauge)")
        print("  reduced run: MAE values are NOT the reported result")
        return cli.finish(ok, started,
                          f"smoke path exercised, structural controls pass={ok}")

    driver.OUT = Path(args.out)
    code = driver.main()
    return cli.finish(code == 0, started, str(args.out))


if __name__ == "__main__":
    raise SystemExit(main())
