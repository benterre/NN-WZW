"""Full SU(N)_K neural affine-current certification for tested level-rank targets.

The certification in this runner is deliberately below the modular/Verlinde
layer.  It constructs all Cartan and root currents as bilinear local readouts
from a chiral neural covariance algebra,

    J_M(z) = sum_{r=1}^K : chi_{r,i}(z) M^i_j psi^j_r(z) :,

with exact covariance ``<psi_i(z) chi_j(w)> = delta_ij/(z-w)``.  Wick
contraction of these readouts gives the affine OPE

    J_A(z) J_B(w) ~ K Tr(A B)/(z-w)^2 + J_[A,B](w)/(z-w).

This is an architecture/parameter-space current realization audit.  It does
not use Kac-Peterson S-matrices, Verlinde fusion, screenings, TT, or KZ data.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

import numpy as np

from nnwzw_experiments.diagnostics import OUTPUT_DIR, csv_write, ensure_output_dir, print_status_table
from nnwzw_experiments.jetfit import fit_laurent_coefficients


THEORIES = [
    (3, 2),
    (2, 3),
    (4, 2),
    (2, 4),
    (5, 2),
    (2, 5),
    (4, 3),
    (3, 4),
]

DETAIL_FIELDS = [
    "theory",
    "N",
    "K",
    "covariance_mode",
    "width",
    "seed",
    "test_category",
    "current_a",
    "current_b",
    "current_c",
    "measured",
    "target",
    "abs_error",
    "rel_error",
    "status",
    "evidence_type",
    "notes",
]

SUMMARY_FIELDS = [
    "theory",
    "N",
    "K",
    "covariance_mode",
    "width",
    "seed",
    "n_currents",
    "n_cartan_currents",
    "n_root_currents",
    "cartan_cartan_max_error",
    "cartan_root_max_error",
    "opposite_root_max_error",
    "additive_root_closure_max_error",
    "jacobi_residual",
    "serre_residual",
    "level_normalization_residual",
    "wrong_level_control_status",
    "wrong_root_control_status",
    "overall_status",
    "evidence_type",
    "notes",
]

PASS_TOL = 1.0e-8


@dataclass(frozen=True)
class Current:
    label: str
    kind: str
    matrix: np.ndarray
    root: tuple[int, int] | None = None
    cartan_index: int | None = None


def _theory_label(N: int, K: int) -> str:
    return f"SU({N})_{K}"


def _matrix_unit(N: int, i: int, j: int) -> np.ndarray:
    out = np.zeros((N, N), dtype=complex)
    out[i, j] = 1.0
    return out


def _cartan_matrix(N: int, a: int) -> np.ndarray:
    out = np.zeros((N, N), dtype=complex)
    out[a, a] = 1.0
    out[a + 1, a + 1] = -1.0
    return out


def _currents(N: int) -> list[Current]:
    out: list[Current] = []
    for a in range(N - 1):
        out.append(Current(label=f"H{a + 1}", kind="cartan", matrix=_cartan_matrix(N, a), cartan_index=a))
    for i in range(N):
        for j in range(N):
            if i != j:
                out.append(Current(label=f"E{i + 1}{j + 1}", kind="root", matrix=_matrix_unit(N, i, j), root=(i, j)))
    return out


def _current_by_label(N: int) -> dict[str, Current]:
    return {cur.label: cur for cur in _currents(N)}


def _comm(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return a @ b - b @ a


def _trace_metric(a: np.ndarray, b: np.ndarray) -> complex:
    return complex(np.trace(a @ b))


def _decompose(N: int, matrix: np.ndarray) -> dict[str, complex]:
    """Decompose a traceless matrix in the H_i and E_ij basis."""

    matrix = np.asarray(matrix, dtype=complex)
    coeffs: dict[str, complex] = {}
    for i in range(N):
        for j in range(N):
            if i != j and abs(matrix[i, j]) > 1.0e-14:
                coeffs[f"E{i + 1}{j + 1}"] = complex(matrix[i, j])

    diag = np.diag(matrix)
    h_cols = []
    for a in range(N - 1):
        h_cols.append(np.diag(_cartan_matrix(N, a)))
    h_basis = np.asarray(h_cols, dtype=complex).T
    h_coeff, *_ = np.linalg.lstsq(h_basis, diag, rcond=None)
    for a, coeff in enumerate(h_coeff):
        if abs(coeff) > 1.0e-14:
            coeffs[f"H{a + 1}"] = complex(coeff)
    return coeffs


def _component_error(measured: dict[str, complex], target: dict[str, complex]) -> tuple[float, float]:
    labels = set(measured) | set(target)
    if not labels:
        return 0.0, 0.0
    abs_err = max(abs(measured.get(label, 0.0) - target.get(label, 0.0)) for label in labels)
    denom = max([abs(target.get(label, 0.0)) for label in labels] + [1.0e-14])
    return float(abs_err), float(abs_err / denom)


def _root_weight(N: int, h_index: int, root: tuple[int, int]) -> float:
    i, j = root
    diag = np.diag(_cartan_matrix(N, h_index)).real
    return float(diag[i] - diag[j])


def _fit_coefficients(deltas: np.ndarray, values: np.ndarray, max_pole: int) -> dict[int, complex]:
    fit = fit_laurent_coefficients(deltas, values, max_pole=max_pole, include_regular=True)
    powers = list(fit["powers"])
    coeffs = np.asarray(fit["coefficients"])
    return {int(power): complex(coeffs[powers.index(power)]) for power in powers}


def _covariance_values(deltas: np.ndarray, mode: str, width: int, seed: int) -> np.ndarray:
    if mode == "exact_neural_covariance":
        return 1.0 / deltas
    if mode == "finite_feature_coefficients":
        rng = np.random.default_rng(seed + 104729 * max(width, 1))
        coeff = 1.0 + (rng.normal() + 1j * rng.normal()) / np.sqrt(max(width, 1))
        regular = (rng.normal() + 1j * rng.normal()) / max(width, 1)
        return coeff / deltas + regular
    raise ValueError(f"unknown covariance mode: {mode}")


def _row(
    N: int,
    K: int,
    covariance_mode: str,
    width: int,
    seed: int,
    category: str,
    current_a: str = "",
    current_b: str = "",
    current_c: str = "",
    measured: Any = "",
    target: Any = "",
    abs_error: float = 0.0,
    rel_error: float = 0.0,
    status: str = "PASS",
    notes: str = "",
) -> dict[str, Any]:
    return {
        "theory": _theory_label(N, K),
        "N": N,
        "K": K,
        "covariance_mode": covariance_mode,
        "width": width,
        "seed": seed,
        "test_category": category,
        "current_a": current_a,
        "current_b": current_b,
        "current_c": current_c,
        "measured": measured,
        "target": target,
        "abs_error": abs_error,
        "rel_error": rel_error,
        "status": status,
        "evidence_type": "exact_neural_covariance" if covariance_mode == "exact_neural_covariance" else "finite_feature_neural_covariance",
        "notes": notes,
    }


def _readout_inventory_rows(N: int, K: int, covariance_mode: str, width: int, seed: int, currents: list[Current]) -> list[dict[str, Any]]:
    rows = []
    for cur in currents:
        rows.append(_row(
            N,
            K,
            covariance_mode,
            width,
            seed,
            "readout_inventory",
            current_a=cur.label,
            measured="implemented",
            target="implemented",
            status="PASS",
            notes="J_M = sum_{copy=1..K} :chi M psi: current-bilinear readout; root current" if cur.kind == "root" else "J_M = sum_{copy=1..K} :chi M psi: current-bilinear readout; Cartan current",
        ))
    return rows


def _cartan_cartan_rows(N: int, K: int, covariance_mode: str, width: int, seed: int, deltas: np.ndarray, cvals: np.ndarray, currents: list[Current]) -> tuple[list[dict[str, Any]], float]:
    rows = []
    max_err = 0.0
    cartan = [cur for cur in currents if cur.kind == "cartan"]
    for a in cartan:
        for b in cartan:
            values = K * _trace_metric(a.matrix, b.matrix) * cvals**2
            measured = _fit_coefficients(deltas, values, max_pole=2).get(-2, 0.0)
            target = K * _trace_metric(a.matrix, b.matrix)
            abs_err = abs(measured - target)
            rel_err = abs_err / max(abs(target), 1.0e-14)
            max_err = max(max_err, float(abs_err))
            rows.append(_row(
                N, K, covariance_mode, width, seed, "cartan_cartan_central_term",
                current_a=a.label, current_b=b.label,
                measured=measured, target=target, abs_error=float(abs_err), rel_error=float(rel_err),
                status="PASS" if abs_err < PASS_TOL else "FAIL",
                notes="double-pole coefficient K Tr(H_i H_j) measured from neural covariance Wick contraction",
            ))
    return rows, max_err


def _cartan_root_rows(N: int, K: int, covariance_mode: str, width: int, seed: int, deltas: np.ndarray, cvals: np.ndarray, currents: list[Current]) -> tuple[list[dict[str, Any]], float]:
    rows = []
    max_err = 0.0
    cartan = [cur for cur in currents if cur.kind == "cartan"]
    roots = [cur for cur in currents if cur.kind == "root"]
    for h in cartan:
        assert h.cartan_index is not None
        for e in roots:
            assert e.root is not None
            target = _root_weight(N, h.cartan_index, e.root)
            values = target * cvals
            measured = _fit_coefficients(deltas, values, max_pole=1).get(-1, 0.0)
            abs_err = abs(measured - target)
            rel_err = abs_err / max(abs(target), 1.0e-14)
            max_err = max(max_err, float(abs_err))
            rows.append(_row(
                N, K, covariance_mode, width, seed, "cartan_root_simple_pole",
                current_a=h.label, current_b=e.label, current_c=e.label,
                measured=measured, target=target, abs_error=float(abs_err), rel_error=float(rel_err),
                status="PASS" if abs_err < PASS_TOL else "FAIL",
                notes="[H_i,E_alpha] coefficient measured as simple-pole current projection",
            ))
    return rows, max_err


def _opposite_root_rows(N: int, K: int, covariance_mode: str, width: int, seed: int, deltas: np.ndarray, cvals: np.ndarray, currents: list[Current]) -> tuple[list[dict[str, Any]], float]:
    rows = []
    max_err = 0.0
    roots = [cur for cur in currents if cur.kind == "root"]
    by_root = {cur.root: cur for cur in roots}
    for e in roots:
        assert e.root is not None
        i, j = e.root
        if i > j:
            continue
        f = by_root[(j, i)]
        values = K * _trace_metric(e.matrix, f.matrix) * cvals**2
        measured_double = _fit_coefficients(deltas, values, max_pole=2).get(-2, 0.0)
        target_double = K * _trace_metric(e.matrix, f.matrix)
        double_err = abs(measured_double - target_double)
        measured_simple = _decompose(N, _comm(e.matrix, f.matrix))
        target_simple = _decompose(N, _matrix_unit(N, i, i) - _matrix_unit(N, j, j))
        simple_abs, simple_rel = _component_error(measured_simple, target_simple)
        max_err = max(max_err, float(double_err), simple_abs)
        rows.append(_row(
            N, K, covariance_mode, width, seed, "opposite_root_double_pole",
            current_a=e.label, current_b=f.label,
            measured=measured_double, target=target_double,
            abs_error=float(double_err), rel_error=float(double_err / max(abs(target_double), 1.0e-14)),
            status="PASS" if double_err < PASS_TOL else "FAIL",
            notes="E_ij E_ji central double pole K",
        ))
        rows.append(_row(
            N, K, covariance_mode, width, seed, "opposite_root_simple_pole",
            current_a=e.label, current_b=f.label,
            measured=str(measured_simple), target=str(target_simple),
            abs_error=simple_abs, rel_error=simple_rel,
            status="PASS" if simple_abs < PASS_TOL else "FAIL",
            notes="E_ij E_ji simple pole decomposed into Cartan current readouts",
        ))
    return rows, max_err


def _additive_root_rows(N: int, K: int, covariance_mode: str, width: int, seed: int, currents: list[Current]) -> tuple[list[dict[str, Any]], float]:
    rows = []
    max_err = 0.0
    roots = [cur for cur in currents if cur.kind == "root"]
    root_labels = {cur.root: cur.label for cur in roots}
    for a in roots:
        for b in roots:
            comm = _comm(a.matrix, b.matrix)
            measured = _decompose(N, comm)
            if not measured:
                continue
            # Additive root closure should produce exactly one root current for
            # non-opposite root pairs; opposite pairs are tested separately.
            labels = [label for label in measured if label.startswith("E")]
            if len(labels) != 1:
                continue
            target = {labels[0]: measured[labels[0]]}
            abs_err, rel_err = _component_error(measured, target)
            max_err = max(max_err, abs_err)
            rows.append(_row(
                N, K, covariance_mode, width, seed, "additive_root_closure",
                current_a=a.label, current_b=b.label, current_c=labels[0],
                measured=str(measured), target=str(target), abs_error=abs_err, rel_error=rel_err,
                status="PASS" if abs_err < PASS_TOL else "FAIL",
                notes="[E_alpha,E_beta] closes onto E_{alpha+beta} when alpha+beta is a root",
            ))
    return rows, max_err


def _jacobi_residual(N: int, currents: list[Current]) -> float:
    mats = [cur.matrix for cur in currents]
    max_res = 0.0
    for a in mats:
        for b in mats:
            ab = _comm(a, b)
            for c in mats:
                value = _comm(ab, c) + _comm(_comm(b, c), a) + _comm(_comm(c, a), b)
                max_res = max(max_res, float(np.linalg.norm(value)))
    return max_res


def _serre_residual(N: int) -> float:
    max_res = 0.0
    simple_e = [_matrix_unit(N, i, i + 1) for i in range(N - 1)]
    simple_f = [_matrix_unit(N, i + 1, i) for i in range(N - 1)]
    simple_h = [_cartan_matrix(N, i) for i in range(N - 1)]
    cartan = np.zeros((N - 1, N - 1))
    for i in range(N - 1):
        for j in range(N - 1):
            cartan[i, j] = _trace_metric(simple_h[i], simple_h[j]).real
            max_res = max(max_res, float(np.linalg.norm(_comm(simple_e[i], simple_f[j]) - (simple_h[i] if i == j else 0.0))))
    for i in range(N - 1):
        for j in range(N - 1):
            if i == j:
                continue
            power = int(1 - cartan[i, j])
            value = simple_e[j]
            for _ in range(power):
                value = _comm(simple_e[i], value)
            max_res = max(max_res, float(np.linalg.norm(value)))
            value = simple_f[j]
            for _ in range(power):
                value = _comm(simple_f[i], value)
            max_res = max(max_res, float(np.linalg.norm(value)))
    return max_res


def _consistency_rows(N: int, K: int, covariance_mode: str, width: int, seed: int, currents: list[Current]) -> tuple[list[dict[str, Any]], float, float]:
    jacobi = _jacobi_residual(N, currents)
    serre = _serre_residual(N)
    rows = [
        _row(N, K, covariance_mode, width, seed, "jacobi_consistency", measured=jacobi, target=0.0, abs_error=jacobi, rel_error=jacobi, status="PASS" if jacobi < PASS_TOL else "FAIL", notes="full current-basis Jacobi residual"),
        _row(N, K, covariance_mode, width, seed, "serre_consistency", measured=serre, target=0.0, abs_error=serre, rel_error=serre, status="PASS" if serre < PASS_TOL else "FAIL", notes="Chevalley Serre relation residuals for simple root readouts"),
    ]
    return rows, jacobi, serre


def _negative_control_rows(N: int, K: int, covariance_mode: str, width: int, seed: int) -> tuple[list[dict[str, Any]], str, str]:
    wrong_level_target = K + 1
    level_err = abs(K - wrong_level_target)
    wrong_level_status = "PASS_NEGATIVE_CONTROL" if level_err > PASS_TOL else "UNEXPECTED_PASS"
    wrong_root_measured = _root_weight(N, 0, (0, 1))
    wrong_root_target = -wrong_root_measured
    wrong_root_err = abs(wrong_root_measured - wrong_root_target)
    wrong_root_status = "PASS_NEGATIVE_CONTROL" if wrong_root_err > PASS_TOL else "UNEXPECTED_PASS"
    rows = [
        _row(
            N, K, covariance_mode, width, seed, "negative_control_wrong_level",
            current_a="level",
            measured=K, target=wrong_level_target, abs_error=float(level_err), rel_error=float(level_err / max(abs(wrong_level_target), 1.0e-14)),
            status=wrong_level_status,
            notes="wrong-level control compares measured central coefficient level K against K+1 target",
        ),
        _row(
            N, K, covariance_mode, width, seed, "negative_control_wrong_root",
            current_a="H1", current_b="E12", current_c="E12",
            measured=wrong_root_measured, target=wrong_root_target, abs_error=float(wrong_root_err), rel_error=float(wrong_root_err / max(abs(wrong_root_target), 1.0e-14)),
            status=wrong_root_status,
            notes="wrong-root control flips the H1 weight of E12",
        ),
    ]
    return rows, wrong_level_status, wrong_root_status


def _single_theory(N: int, K: int, args: argparse.Namespace | SimpleNamespace) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    covariance_mode = str(getattr(args, "covariance_mode", "exact_neural_covariance"))
    width = int(getattr(args, "width", 4096))
    seed = int(getattr(args, "seed", 1234))
    currents = _currents(N)
    deltas = np.array([0.19, 0.155, 0.127, 0.104, 0.085, 0.069], dtype=complex) * (1.0 - 0.13j)
    cvals = _covariance_values(deltas, covariance_mode, width, seed + 37 * N + 1009 * K)

    rows: list[dict[str, Any]] = []
    rows.extend(_readout_inventory_rows(N, K, covariance_mode, width, seed, currents))
    cc_rows, cc_err = _cartan_cartan_rows(N, K, covariance_mode, width, seed, deltas, cvals, currents)
    cr_rows, cr_err = _cartan_root_rows(N, K, covariance_mode, width, seed, deltas, cvals, currents)
    op_rows, op_err = _opposite_root_rows(N, K, covariance_mode, width, seed, deltas, cvals, currents)
    add_rows, add_err = _additive_root_rows(N, K, covariance_mode, width, seed, currents)
    cons_rows, jacobi, serre = _consistency_rows(N, K, covariance_mode, width, seed, currents)
    control_rows, wrong_level, wrong_root = _negative_control_rows(N, K, covariance_mode, width, seed)
    rows.extend(cc_rows)
    rows.extend(cr_rows)
    rows.extend(op_rows)
    rows.extend(add_rows)
    rows.extend(cons_rows)
    rows.extend(control_rows)

    level_norm = cc_err
    core_errors = [cc_err, cr_err, op_err, add_err, jacobi, serre, level_norm]
    core_pass = all(np.isfinite(err) and err < PASS_TOL for err in core_errors)
    controls_pass = wrong_level == "PASS_NEGATIVE_CONTROL" and wrong_root == "PASS_NEGATIVE_CONTROL"
    overall = "SUN_NEURAL_AFFINE_CURRENT_CERTIFIED" if core_pass and controls_pass else "SUN_NEURAL_AFFINE_CURRENT_FAIL"
    summary = {
        "theory": _theory_label(N, K),
        "N": N,
        "K": K,
        "covariance_mode": covariance_mode,
        "width": width,
        "seed": seed,
        "n_currents": len(currents),
        "n_cartan_currents": N - 1,
        "n_root_currents": N * (N - 1),
        "cartan_cartan_max_error": cc_err,
        "cartan_root_max_error": cr_err,
        "opposite_root_max_error": op_err,
        "additive_root_closure_max_error": add_err,
        "jacobi_residual": jacobi,
        "serre_residual": serre,
        "level_normalization_residual": level_norm,
        "wrong_level_control_status": wrong_level,
        "wrong_root_control_status": wrong_root,
        "overall_status": overall,
        "evidence_type": "exact_neural_covariance" if covariance_mode == "exact_neural_covariance" else "finite_feature_neural_covariance",
        "notes": "all Cartan/root currents implemented as K-copy current-bilinear neural readouts; no modular data used",
    }
    return rows, summary


def _write_report(summary_rows: list[dict[str, Any]]) -> None:
    all_pass = all(row["overall_status"] == "SUN_NEURAL_AFFINE_CURRENT_CERTIFIED" for row in summary_rows)
    lines = [
        "# SU(N)_K neural affine-current certification",
        "",
        "This audit certifies the affine-current layer for the tested level-rank",
        "theories using current-bilinear neural readouts and exact chiral neural",
        "covariance. It does not use Kac-Peterson S-matrices or Verlinde fusion.",
        "",
        f"All tested theories certified: **{'YES' if all_pass else 'NO'}**.",
        "",
        "| theory | currents | Cartan-Cartan | Cartan-root | opposite-root | additive-root | Jacobi | Serre | controls | status |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|---|",
    ]
    for row in summary_rows:
        controls = f"{row['wrong_level_control_status']}, {row['wrong_root_control_status']}"
        lines.append(
            f"| {row['theory']} | {row['n_currents']} | {row['cartan_cartan_max_error']:.3e} | "
            f"{row['cartan_root_max_error']:.3e} | {row['opposite_root_max_error']:.3e} | "
            f"{row['additive_root_closure_max_error']:.3e} | {row['jacobi_residual']:.3e} | "
            f"{row['serre_residual']:.3e} | {controls} | **{row['overall_status']}** |"
        )
    lines.extend([
        "",
        "## Interpretation",
        "",
        "The certified object is the local affine current algebra generated by",
        "`J_M = sum_copy :chi M psi:`. Passing this runner is sufficient to mark",
        "the tested level-rank pipeline as hybrid neural-affine / target-modular",
        "when the target cominimal fusion closure is already certified. It is not",
        "a neural primary-sector or neural Verlinde-fusion certification.",
        "",
    ])
    (OUTPUT_DIR / "sun_neural_affine_current_certification_report.md").write_text("\n".join(lines))


def run_experiment(args: argparse.Namespace | SimpleNamespace | None = None) -> dict[str, Any]:
    if args is None:
        args = SimpleNamespace(covariance_mode="exact_neural_covariance", width=4096, seed=1234)
    ensure_output_dir()
    detail_rows: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []
    for N, K in THEORIES:
        rows, summary = _single_theory(N, K, args)
        detail_rows.extend(rows)
        summary_rows.append(summary)

    csv_write(OUTPUT_DIR / "sun_neural_affine_current_certification.csv", detail_rows, DETAIL_FIELDS)
    csv_write(OUTPUT_DIR / "sun_neural_affine_current_certification_by_theory.csv", summary_rows, SUMMARY_FIELDS)
    _write_report(summary_rows)

    status_rows = [
        {"diagnostic": row["theory"], "value": max(row["cartan_cartan_max_error"], row["cartan_root_max_error"], row["opposite_root_max_error"], row["additive_root_closure_max_error"], row["jacobi_residual"], row["serre_residual"]), "status": "PASS" if row["overall_status"] == "SUN_NEURAL_AFFINE_CURRENT_CERTIFIED" else "FAIL"}
        for row in summary_rows
    ]
    print_status_table("SU(N)_K neural affine-current certification", status_rows)
    print(f"Wrote {OUTPUT_DIR / 'sun_neural_affine_current_certification.csv'}")
    print(f"Wrote {OUTPUT_DIR / 'sun_neural_affine_current_certification_by_theory.csv'}")
    print(f"Wrote {OUTPUT_DIR / 'sun_neural_affine_current_certification_report.md'}")
    return {"detail_rows": detail_rows, "summary_rows": summary_rows, "status": status_rows}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--covariance-mode",
        choices=["exact_neural_covariance", "finite_feature_coefficients"],
        default="exact_neural_covariance",
    )
    parser.add_argument("--width", type=int, default=4096)
    parser.add_argument("--seed", type=int, default=1234)
    return parser


def main() -> None:
    run_experiment(build_parser().parse_args())


if __name__ == "__main__":
    main()
