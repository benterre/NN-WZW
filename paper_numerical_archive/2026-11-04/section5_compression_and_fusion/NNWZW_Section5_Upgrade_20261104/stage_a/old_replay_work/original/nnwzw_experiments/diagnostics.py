"""Output, CLI, and status-table helpers for the new experiment suite."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Iterable

import numpy as np


PACKAGE_ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = PACKAGE_ROOT / "outputs"


def ensure_output_dir() -> Path:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    return OUTPUT_DIR


def csv_write(path: Path, rows: list[dict], fieldnames: list[str] | None = None) -> None:
    """Write rows to CSV, preserving requested field order."""

    path.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        keys: list[str] = []
        for row in rows:
            for key in row:
                if key not in keys:
                    keys.append(key)
        fieldnames = keys
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(_csv_safe_row(row))


def _csv_safe_row(row: dict) -> dict:
    safe = {}
    for key, value in row.items():
        if isinstance(value, complex):
            safe[key] = f"{value.real:.12g}{value.imag:+.12g}j"
        elif isinstance(value, float):
            safe[key] = f"{value:.12g}"
        elif isinstance(value, np.floating):
            safe[key] = f"{float(value):.12g}"
        else:
            safe[key] = value
    return safe


def parse_int_list(raw: str) -> list[int]:
    return [int(part.strip()) for part in raw.split(",") if part.strip()]


def add_common_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--quick", action="store_true", help="Run a small reproducible sweep.")
    parser.add_argument("--medium", action="store_true", help="Run the medium diagnostic sweep.")
    parser.add_argument("--full", action="store_true", help="Run the larger reproducibility sweep.")
    parser.add_argument("--backend", choices=["gaussian_reference", "finite_features"], default="finite_features")
    parser.add_argument("--cutoff", choices=["hard", "smooth"], default="smooth")
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--seeds", type=str, default=None, help="Comma-separated seed override.")
    parser.add_argument("--widths", type=str, default=None, help="Comma-separated width override.")
    parser.add_argument("--ks", type=str, default=None, help="Comma-separated level override.")


def resolve_sweep(args: argparse.Namespace) -> tuple[list[int], list[int], list[int], int, int]:
    """Return widths, levels, seeds, n_samples, n_points."""

    if args.widths:
        widths = parse_int_list(args.widths)
    elif args.full:
        widths = [64, 128, 256, 512, 1024]
    elif args.medium:
        widths = [64, 128, 256, 512]
    else:
        widths = [64, 128]

    if args.ks:
        ks = parse_int_list(args.ks)
    elif args.full:
        ks = [1, 2, 4, 6]
    elif args.medium:
        ks = [1, 2]
    else:
        ks = [1, 2]

    if getattr(args, "seeds", None):
        seeds = parse_int_list(args.seeds)
    elif args.medium or args.full:
        seeds = [1234, 2027, 2028]
    else:
        seeds = [args.seed]

    if args.full:
        n_samples = 768
    elif args.medium:
        n_samples = 512
    else:
        n_samples = 128

    n_points = 18 if args.full else 10
    return widths, ks, seeds, n_samples, n_points


def verdict_from_residual(value: float, pass_at: float, warn_at: float) -> str:
    if not np.isfinite(value):
        return "FAIL"
    if value <= pass_at:
        return "PASS"
    if value <= warn_at:
        return "WARN"
    return "FAIL"


def print_status_table(title: str, rows: Iterable[dict]) -> None:
    rows = list(rows)
    print("")
    print(title)
    print("-" * max(72, len(title)))
    print(f"{'diagnostic':<42} {'value':>14} {'status':>10}")
    print("-" * max(72, len(title)))
    for row in rows:
        value = row.get("value", "")
        if isinstance(value, float):
            value_text = f"{value:.4g}"
        else:
            value_text = str(value)
        print(f"{row.get('diagnostic', ''):<42} {value_text:>14} {row.get('status', ''):>10}")
    print("-" * max(72, len(title)))
