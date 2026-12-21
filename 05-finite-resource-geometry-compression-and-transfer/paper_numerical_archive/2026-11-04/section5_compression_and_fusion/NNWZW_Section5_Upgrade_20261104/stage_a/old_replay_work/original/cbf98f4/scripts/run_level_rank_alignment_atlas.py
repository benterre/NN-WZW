#!/usr/bin/env python3
"""Exact four-pair semantic-alignment atlas.

Certifies each pair, builds exact orbit-fusion tensors, computes Aut(M), the alignment quotient S_Q/Aut(M), the full distortion spectrum, exact alignment-identification complexity m*, the task-tolerant m_eps phase diagram, calibration curves and the architecture-capacity join. A cheap ridge cross-pair sanity check runs last.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from nnwzw.levelrank import cli

CAMPAIGN = "level_rank_alignment_atlas_v1"
DRIVER = "run_level_rank_alignment_atlas_v1"


def main(argv=None) -> int:
    parser = cli.build_parser("Exact four-pair semantic-alignment atlas.", cli.FINITE_ENUMERATION, f"campaigns/{CAMPAIGN}", seeded=False)
    args = parser.parse_args(argv)
    started = cli.announce(args, "level-rank alignment atlas")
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
