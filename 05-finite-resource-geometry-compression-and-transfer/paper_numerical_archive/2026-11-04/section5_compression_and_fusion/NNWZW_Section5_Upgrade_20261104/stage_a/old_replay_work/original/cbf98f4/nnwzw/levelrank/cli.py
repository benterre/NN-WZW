"""Shared command-line scaffolding for the level-rank runners.

Every promoted runner declares its cost class up front, takes an output
directory and (where stochastic) a seed, refuses to overwrite frozen results
unless told to, prints a one-line final status, and returns nonzero when a
certification or control fails.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

#: Cost classes shown in --help and printed at start-up.
EXACT_CHEAP = "EXACT / CHEAP"
FINITE_ENUMERATION = "FINITE ENUMERATION"
NUMERICAL_CHEAP = "NUMERICAL / CHEAP"
TRAINING_EXPENSIVE = "TRAINING / EXPENSIVE"


def build_parser(description: str, cost: str, default_out: str,
                 seeded: bool = False, extra=None) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=f"[{cost}] {description}",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        epilog="See docs/LEVEL_RANK_REPRODUCIBILITY.md for the full workflow.")
    parser.add_argument("--out", type=Path, default=Path(default_out),
                        help="output directory for generated artifacts")
    parser.add_argument("--experiments-root", default=None,
                        help="path to the nnwzw_experiments backend tree "
                             "(default: $NNWZW_EXPERIMENTS, then a sibling directory)")
    parser.add_argument("--skip-existing", action="store_true",
                        help="exit successfully if the output directory already "
                             "holds a complete summary.json")
    parser.add_argument("--overwrite", action="store_true",
                        help="permit writing into a non-empty output directory")
    if seeded:
        parser.add_argument("--seed", type=int, default=None,
                            help="master seed; default is the frozen campaign seed")
    for args, kwargs in (extra or []):
        parser.add_argument(*args, **kwargs)
    parser.set_defaults(_cost=cost)
    return parser


def guard_output(args, frozen_marker: str = "summary.json") -> bool:
    """Return True if the runner should exit early under ``--skip-existing``.

    Refuses to write into a directory that already contains results unless
    ``--overwrite`` or ``--skip-existing`` was given, so frozen campaign outputs
    are never silently clobbered.
    """
    out = Path(args.out)
    existing = out / frozen_marker
    if existing.exists():
        if args.skip_existing:
            print(f"  [skip-existing] {existing} already present; nothing to do")
            return True
        if not args.overwrite:
            raise SystemExit(
                f"refusing to overwrite existing results in {out}\n"
                f"  pass --overwrite to replace them, --skip-existing to keep them,\n"
                f"  or --out <dir> to write somewhere else")
    out.mkdir(parents=True, exist_ok=True)
    return False


def announce(args, name: str) -> float:
    print(f"[{args._cost}] {name}")
    print(f"  output: {Path(args.out).resolve()}")
    return time.time()


def finish(ok: bool, started: float, message: str) -> int:
    status = "OK" if ok else "FAILED"
    print(f"  {status}  {message}  ({time.time() - started:.1f}s)", flush=True)
    return 0 if ok else 1


def write_json(out_dir, name: str, payload) -> None:
    Path(out_dir, name).write_text(json.dumps(payload, indent=2, default=str) + "\n")


def write_csv(out_dir, name: str, rows, fields=None) -> None:
    import csv
    path = Path(out_dir, name)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = fields or (list(rows[0]) if rows else [])
    with path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fields)
        writer.writeheader()
        writer.writerows(rows)


def fail(message: str) -> None:
    print(f"  ERROR: {message}", file=sys.stderr)
