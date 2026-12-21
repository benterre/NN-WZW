"""Stage KZ-1: finite-dimensional KZ connection flatness.

Builds four spin-1/2 tensor factors with basis ordering ``(Phi_+, Phi_-)`` and
the metric-raised Cartan-Weyl two-site Casimir

    Omega_ij = 2 t3_i t3_j + t+_i t-_j + t-_i t+_j .

For fixed noncolliding points it forms the KZ connection

    A_i(z) = sum_{j != i} Omega_ij / (z_i - z_j)

and evaluates the flatness residual

    F_ij = d_i A_j - d_j A_i - (1/K) [A_i, A_j] .

For a Casimir-type symmetric invariant two-tensor the infinitesimal braid
relations give both ``d_i A_j - d_j A_i = 0`` and ``[A_i, A_j] = 0`` exactly, so
the flatness residual must sit near numerical precision. A large residual means
the Omega operator convention is wrong.
"""

from __future__ import annotations

import argparse
from types import SimpleNamespace

import numpy as np

from nnwzw_experiments.diagnostics import (
    OUTPUT_DIR,
    add_common_args,
    csv_write,
    ensure_output_dir,
    print_status_table,
)
from nnwzw_experiments.experiments.run_su2_kz_residual import (
    DEFAULT_OMEGA_CONVENTION,
    OMEGA_CONVENTIONS,
    omega_matrices_for_convention,
)


DETAIL_FIELDS = [
    "seed",
    "k",
    "point_set",
    "omega_convention",
    "K",
    "derivative_method",
    "flatness_residual_abs",
    "flatness_residual_rel",
    "max_commutator_norm",
    "max_derivative_norm",
    "status",
]

# Named noncolliding point configurations in the complex plane.
POINT_SETS: dict[str, np.ndarray] = {
    "asymmetric_line": np.array([-0.72 - 0.18j, -0.24 + 0.21j, 0.31 - 0.08j, 0.83 + 0.17j], dtype=complex),
    "unit_arc": np.exp(1j * np.array([0.25, 1.1, 2.4, 3.7])),
    "real_spread": np.array([-1.3, -0.4, 0.5, 1.6], dtype=complex),
}

FLATNESS_PASS_ABS = 1.0e-8
FLATNESS_WARN_ABS = 1.0e-4


def build_connection(z: np.ndarray, omegas: dict[tuple[int, int], np.ndarray]) -> list[np.ndarray]:
    """A_i(z) = sum_{j != i} Omega_ij / (z_i - z_j)."""

    dim = omegas[(0, 1)].shape[0]
    connection = []
    for i in range(4):
        acc = np.zeros((dim, dim), dtype=complex)
        for j in range(4):
            if i == j:
                continue
            acc += omegas[(i, j)] / (z[i] - z[j])
        connection.append(acc)
    return connection


def _connection_at(z: np.ndarray, omegas: dict[tuple[int, int], np.ndarray], index: int) -> np.ndarray:
    dim = omegas[(0, 1)].shape[0]
    acc = np.zeros((dim, dim), dtype=complex)
    i = index
    for j in range(4):
        if i == j:
            continue
        acc += omegas[(i, j)] / (z[i] - z[j])
    return acc


def derivative_difference(
    z: np.ndarray,
    omegas: dict[tuple[int, int], np.ndarray],
    i: int,
    j: int,
    method: str,
    fd_step: float,
) -> np.ndarray:
    """d_i A_j - d_j A_i."""

    if method == "analytic":
        # d_{z_i} A_j has a single surviving term Omega_ji / (z_i - z_j)^2,
        # and d_{z_j} A_i = Omega_ij / (z_i - z_j)^2; these cancel for symmetric
        # Omega. Returned explicitly to expose the exact-cancellation structure.
        di_Aj = omegas[(j, i)] / (z[i] - z[j]) ** 2
        dj_Ai = omegas[(i, j)] / (z[i] - z[j]) ** 2
        return di_Aj - dj_Ai
    if method == "finite_difference":
        zp = np.array(z, copy=True)
        zm = np.array(z, copy=True)
        zp[i] += fd_step
        zm[i] -= fd_step
        di_Aj = (_connection_at(zp, omegas, j) - _connection_at(zm, omegas, j)) / (2.0 * fd_step)
        zp = np.array(z, copy=True)
        zm = np.array(z, copy=True)
        zp[j] += fd_step
        zm[j] -= fd_step
        dj_Ai = (_connection_at(zp, omegas, i) - _connection_at(zm, omegas, i)) / (2.0 * fd_step)
        return di_Aj - dj_Ai
    raise ValueError(f"unknown derivative method: {method}")


def flatness_diagnostics(
    z: np.ndarray,
    k: int,
    omega_convention: str,
    method: str,
    fd_step: float,
) -> dict:
    K = float(k) + 2.0
    omegas = omega_matrices_for_convention(omega_convention, "polynomial")
    connection = build_connection(z, omegas)
    connection_scale = max(float(np.linalg.norm(A)) for A in connection)

    max_residual = 0.0
    max_commutator = 0.0
    max_derivative = 0.0
    for i in range(4):
        for j in range(i + 1, 4):
            deriv_diff = derivative_difference(z, omegas, i, j, method, fd_step)
            commutator = connection[i] @ connection[j] - connection[j] @ connection[i]
            residual = deriv_diff - commutator / K
            max_residual = max(max_residual, float(np.linalg.norm(residual)))
            max_commutator = max(max_commutator, float(np.linalg.norm(commutator)))
            max_derivative = max(max_derivative, float(np.linalg.norm(deriv_diff)))

    rel = max_residual / (connection_scale + 1.0e-30)
    return {
        "K": K,
        "flatness_residual_abs": max_residual,
        "flatness_residual_rel": rel,
        "max_commutator_norm": max_commutator,
        "max_derivative_norm": max_derivative,
    }


def _status(residual_abs: float) -> str:
    if not np.isfinite(residual_abs):
        return "FAIL"
    if residual_abs <= FLATNESS_PASS_ABS:
        return "PASS"
    if residual_abs <= FLATNESS_WARN_ABS:
        return "WARN"
    return "FAIL"


def run_experiment(args: argparse.Namespace | SimpleNamespace) -> dict:
    ensure_output_dir()
    seed = getattr(args, "seed", 1234)
    omega_convention = getattr(args, "omega_convention", DEFAULT_OMEGA_CONVENTION)
    method = getattr(args, "derivative", "finite_difference")
    fd_step = getattr(args, "finite_difference_step", 1.0e-4)
    if getattr(args, "ks", None):
        ks = [int(part) for part in str(args.ks).split(",") if part.strip()]
    elif getattr(args, "full", False) or getattr(args, "medium", False):
        ks = [1, 2, 4]
    else:
        ks = [1, 2]

    rng = np.random.default_rng(seed)
    rows = []
    for point_set_name, base_points in POINT_SETS.items():
        jitter = 0.01 * (rng.standard_normal(4) + 1j * rng.standard_normal(4))
        z = base_points + jitter
        for k in ks:
            diag = flatness_diagnostics(z, k, omega_convention, method, fd_step)
            status = _status(diag["flatness_residual_abs"])
            rows.append({
                "seed": seed,
                "k": k,
                "point_set": point_set_name,
                "omega_convention": omega_convention,
                "K": diag["K"],
                "derivative_method": method,
                "flatness_residual_abs": diag["flatness_residual_abs"],
                "flatness_residual_rel": diag["flatness_residual_rel"],
                "max_commutator_norm": diag["max_commutator_norm"],
                "max_derivative_norm": diag["max_derivative_norm"],
                "status": status,
            })

    csv_path = OUTPUT_DIR / "su2_kz_connection_flatness.csv"
    csv_write(csv_path, rows, DETAIL_FIELDS)
    _write_report(rows, omega_convention, method)

    worst_abs = max(row["flatness_residual_abs"] for row in rows)
    overall = _status(worst_abs)
    status = [{
        "diagnostic": "kz_connection_flatness_residual_abs",
        "value": worst_abs,
        "status": overall,
    }]
    print_status_table("SU(2) KZ connection flatness (Stage KZ-1)", status)
    if overall != "PASS":
        print("WARNING: KZ connection flatness residual is not near precision; the Omega convention may be wrong.")
    print(f"Wrote {csv_path}")
    print(f"Wrote {OUTPUT_DIR / 'su2_kz_connection_flatness_report.md'}")
    return {"rows": rows, "status": status, "overall": overall}


def _write_report(rows: list[dict], omega_convention: str, method: str) -> None:
    worst_abs = max(row["flatness_residual_abs"] for row in rows)
    overall = _status(worst_abs)
    lines = [
        "# SU(2) KZ connection flatness report (Stage KZ-1)",
        "",
        "Finite-dimensional flatness of the KZ connection on four spin-1/2 factors,",
        "basis ordering `(Phi_+, Phi_-)`.",
        "",
        "```text",
        "Omega_ij = 2 t3_i t3_j + t+_i t-_j + t-_i t+_j",
        "A_i(z)   = sum_{j != i} Omega_ij / (z_i - z_j)",
        "F_ij     = d_i A_j - d_j A_i - (1/K) [A_i, A_j]",
        "```",
        "",
        f"Default omega convention: `{omega_convention}`. Derivative method: `{method}`.",
        f"Pass threshold (abs): `{FLATNESS_PASS_ABS:g}`; warn threshold (abs): `{FLATNESS_WARN_ABS:g}`.",
        "",
        "| seed | k | point_set | omega_convention | K | derivative | flatness_abs | flatness_rel | max_commutator | max_derivative | status |",
        "|---:|---:|---|---|---:|---|---:|---:|---:|---:|---|",
    ]
    for row in rows:
        lines.append(
            f"| {row['seed']} | {row['k']} | {row['point_set']} | {row['omega_convention']} | "
            f"{row['K']:.4g} | {row['derivative_method']} | {row['flatness_residual_abs']:.3e} | "
            f"{row['flatness_residual_rel']:.3e} | {row['max_commutator_norm']:.3e} | "
            f"{row['max_derivative_norm']:.3e} | {row['status']} |"
        )
    lines.extend([
        "",
        f"Overall Stage KZ-1 status: **{overall}**.",
        "",
        "Interpretation: the Casimir two-tensor satisfies the infinitesimal braid",
        "relations, so both the curl `d_i A_j - d_j A_i` and the commutator",
        "`[A_i, A_j]` vanish identically. A residual far from precision would mean",
        "the Omega operator convention (or its tensor embedding) is wrong.",
        "",
    ])
    (OUTPUT_DIR / "su2_kz_connection_flatness_report.md").write_text("\n".join(lines))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_args(parser)
    parser.add_argument("--finite-difference-step", type=float, default=1.0e-4)
    parser.add_argument("--derivative", choices=["finite_difference", "analytic"], default="finite_difference")
    parser.add_argument("--omega-convention", choices=OMEGA_CONVENTIONS, default=DEFAULT_OMEGA_CONVENTION)
    return parser


def main() -> None:
    run_experiment(build_parser().parse_args())


if __name__ == "__main__":
    main()
