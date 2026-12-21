#!/usr/bin/env python3
"""Gauge-randomized certified alignment transfer (exact transport plus ridge).

Runs CERTIFIED / BLIND_IDENTITY / GREEDY_m / RANDOM_m / WRONG_RANDOM under independent semantic relabellings, first as exact label transport and then through the frozen ridge pipeline on the pairs that pass the source-learnability gate.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from nnwzw.levelrank import cli

CAMPAIGN = "level_rank_gauge_transfer_v1"
DRIVER = "run_gauge_transfer_v1"


def main(argv=None) -> int:
    parser = cli.build_parser("Gauge-randomized certified alignment transfer (exact transport plus ridge).", cli.NUMERICAL_CHEAP, f"campaigns/{CAMPAIGN}", seeded=True)
    args = parser.parse_args(argv)
    started = cli.announce(args, "gauge-randomized transfer")
    if Path(args.out).resolve() != (Path(__file__).resolve().parent.parent
                                    / "campaigns" / CAMPAIGN):
        print(f"  note: the frozen campaign driver writes to campaigns/{CAMPAIGN};")
        print(f"        results will be copied to {args.out} on completion")
    frozen = Path(__file__).resolve().parent.parent / "campaigns" / CAMPAIGN / "summary.json"
    if frozen.exists() and args.skip_existing:
        print(f"  [skip-existing] {frozen} already present; nothing to do")
        return cli.finish(True, started, "frozen results retained")
    if frozen.exists() and not args.overwrite:
        raise SystemExit(
            f"refusing to overwrite frozen results in campaigns/{CAMPAIGN}\n"
            f"  pass --overwrite to regenerate them, or --skip-existing to keep them")
    module = __import__(DRIVER)
    code = module.run() if hasattr(module, "run") else module.main()
    out = Path(args.out)
    src = Path(__file__).resolve().parent.parent / "campaigns" / CAMPAIGN
    if out.resolve() != src.resolve():
        import shutil
        shutil.copytree(src, out, dirs_exist_ok=True)
    return cli.finish(code == 0, started, f"campaigns/{CAMPAIGN}")


if __name__ == "__main__":
    raise SystemExit(main())
