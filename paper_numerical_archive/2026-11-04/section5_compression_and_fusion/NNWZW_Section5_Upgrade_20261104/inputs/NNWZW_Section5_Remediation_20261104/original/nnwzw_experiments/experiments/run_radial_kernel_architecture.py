"""Architecture-first tests for generic radial singular kernels."""

from __future__ import annotations

import argparse
from types import SimpleNamespace

import numpy as np

from nnwzw_experiments.diagnostics import OUTPUT_DIR, add_common_args, csv_write, ensure_output_dir, print_status_table
from nnwzw_experiments.radial_kernels import K_s_empirical, K_s_target, sample_radial_modes


FIELDS = ["seed", "N", "s", "u", "v", "z", "w", "empirical", "target", "abs_error", "rel_error", "status"]
S_VALUES = [1.0, 2.0]
WIDTHS = [64, 128, 256, 512, 1024]
SEEDS = [1234, 2027, 2028]
U_DEFAULT = 0.96
V_DEFAULT = 0.12
M_MAX_DEFAULT = 4096
POINTS = [
    (1.0 + 0.10j, 0.82 + 0.082j),
    (1.0 - 0.07j, 0.88 - 0.0616j),
    (1.0 + 0.04j, 0.91 + 0.0364j),
    (1.0 - 0.02j, 0.94 - 0.0188j),
]


def _status(rel: float) -> str:
    if not np.isfinite(rel):
        return "FAIL"
    if rel < 0.10:
        return "PASS"
    if rel < 0.30:
        return "WARN"
    return "FAIL"


def _widths(args: argparse.Namespace | SimpleNamespace) -> list[int]:
    if getattr(args, "widths", None):
        return [int(p) for p in str(args.widths).split(",") if p.strip()]
    return WIDTHS


def _seeds(args: argparse.Namespace | SimpleNamespace) -> list[int]:
    if getattr(args, "seeds", None):
        return [int(p) for p in str(args.seeds).split(",") if p.strip()]
    return SEEDS


def run_experiment(args: argparse.Namespace | SimpleNamespace) -> dict:
    ensure_output_dir()
    widths = _widths(args)
    seeds = _seeds(args)
    u = float(getattr(args, "u", U_DEFAULT))
    v = float(getattr(args, "v", V_DEFAULT))
    m_max = int(getattr(args, "m_max", M_MAX_DEFAULT))
    rows = []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        for s in S_VALUES:
            for N in widths:
                modes = sample_radial_modes(rng, s, u, v, N, m_max)
                for z, w in POINTS:
                    empirical = K_s_empirical(z, w, modes, s, u, v, m_max)
                    target = K_s_target(z, w, s, u, v)
                    abs_error = abs(empirical - target)
                    rel_error = abs_error / (abs(target) + 1.0e-15)
                    rows.append({
                        "seed": seed,
                        "N": N,
                        "s": s,
                        "u": u,
                        "v": v,
                        "z": z,
                        "w": w,
                        "empirical": empirical,
                        "target": target,
                        "abs_error": abs_error,
                        "rel_error": rel_error,
                        "status": _status(rel_error),
                    })

    csv_write(OUTPUT_DIR / "radial_kernel_architecture.csv", rows, FIELDS)
    largest = max(widths)
    status_rows = []
    for s in S_VALUES:
        rels = [row["rel_error"] for row in rows if row["s"] == s and row["N"] == largest]
        median_rel = float(np.median(rels))
        status_rows.append({"diagnostic": f"radial_kernel_s{s:g}_median_rel", "value": median_rel, "status": _status(median_rel)})
    _write_report(rows, widths, seeds, u, v, m_max, status_rows)
    print_status_table("Radial singular-kernel architecture tests", status_rows)
    print(f"Wrote {OUTPUT_DIR / 'radial_kernel_architecture.csv'}")
    print(f"Wrote {OUTPUT_DIR / 'radial_kernel_architecture_report.md'}")
    return {"rows": rows, "status": status_rows}


def _write_report(rows: list[dict], widths: list[int], seeds: list[int], u: float, v: float, m_max: int, status_rows: list[dict]) -> None:
    lines = [
        "# Radial singular-kernel architecture report",
        "",
        f"Endpoint regulator: `u={u}`, `v={v}`, `m_max={m_max}`.",
        f"Widths: `{widths}`. Seeds: `{seeds}`.",
        "",
        "The empirical estimator samples the binomial/Pochhammer coefficient distribution and evaluates `Z_s mean(z^-s (w/z)^m)`.",
        "",
        "| s | largest_N_median_rel_error | status |",
        "|---:|---:|---|",
    ]
    for row in status_rows:
        s_text = row["diagnostic"].split("_s", 1)[1].split("_", 1)[0]
        lines.append(f"| {s_text} | {row['value']:.6g} | {row['status']} |")
    lines.extend([
        "",
        f"`s=1` pass separately: `{next(r['status'] for r in status_rows if r['diagnostic'] == 'radial_kernel_s1_median_rel') == 'PASS'}`.",
        f"`s=2` pass separately: `{next(r['status'] for r in status_rows if r['diagnostic'] == 'radial_kernel_s2_median_rel') == 'PASS'}`.",
        "",
        "The logarithmic boson is treated as the `s -> 0` primitive whose derivatives produce the `s=2` current kernel; it is not sampled in this first radial module.",
        "",
    ])
    (OUTPUT_DIR / "radial_kernel_architecture_report.md").write_text("\n".join(lines))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_args(parser)
    parser.add_argument("--u", type=float, default=U_DEFAULT)
    parser.add_argument("--v", type=float, default=V_DEFAULT)
    parser.add_argument("--m-max", type=int, default=M_MAX_DEFAULT)
    return parser


def main() -> None:
    run_experiment(build_parser().parse_args())


if __name__ == "__main__":
    main()
