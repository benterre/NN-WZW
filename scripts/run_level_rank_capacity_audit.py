#!/usr/bin/env python3
"""Architecture-native capacity audit for the certified level-rank pairs.

Records primitive channels 2NK, su(N) current width N^2-1 and current-evaluation cost N^2 K, plus the kernel factorisation and effective-dimension profiles. The primitive count is level-rank swap invariant; the local current width and evaluation cost are not. No aggregate capacity scalar is formed.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from nnwzw.levelrank import cli

CAMPAIGN = "level_rank_capacity_v1"
DRIVER = "run_level_rank_capacity_v1"


def main(argv=None) -> int:
    parser = cli.build_parser("Architecture-native capacity audit for the certified level-rank pairs.", cli.NUMERICAL_CHEAP, f"campaigns/{CAMPAIGN}", seeded=False)
    args = parser.parse_args(argv)
    started = cli.announce(args, "level-rank capacity audit")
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
