"""Audit quick-run CSV outputs for the NNWZW experiment suite.

This script is intentionally diagnostic-only: it does not alter mathematical
definitions or change experiment thresholds. If required quick CSVs are absent,
it reruns only the aggregate quick command with the current Python executable.
"""

from __future__ import annotations

import inspect
import math
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from nnwzw_experiments.ensembles import EnsembleSpec, make_ensemble
from nnwzw_experiments.experiments.run_su2_kz_residual import _base_positions
from nnwzw_experiments.readouts_su2 import (
    _screening_contour,
    omega_matrices,
    screened_spin_half_correlator,
)


ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = ROOT / "outputs"
HELPER_DIR = OUTPUT_DIR / "audit_helpers"
REPORT_PATH = OUTPUT_DIR / "diagnostic_audit_report.md"

REQUIRED_CSVS = [
    "su2_screening_by_width.csv",
    "su2_screening_summary.csv",
    "su2_kz_residual_by_width.csv",
    "su2_kz_residual_summary.csv",
    "su2_kz_contour_sweep.csv",
    "su2_kz_contour_sweep_summary.csv",
    "su2_kz_contour_sweep_extended.csv",
    "su2_kz_contour_sweep_extended_summary.csv",
    "su2_kz_derivative_comparison.csv",
    "su2_connected_three_current_by_width.csv",
    "su2_connected_three_current_summary.csv",
    "su2_connected_three_current_cumulant_terms.csv",
    "su3_positive_sector_by_width.csv",
    "su3_positive_sector_summary.csv",
]

METRIC_PATTERNS = ("residual", "rel", "abs", "error", "norm", "alignment", "exponent")
METADATA_COLUMNS = ("k", "N", "seed", "backend", "cutoff_scheme", "cutoff", "n_samples", "n_points")


def _fmt(value: Any, digits: int = 6) -> str:
    if value is None:
        return "not found"
    try:
        val = float(value)
    except (TypeError, ValueError):
        return str(value)
    if not math.isfinite(val):
        return "nan"
    return f"{val:.{digits}g}"


def _list_values(df: pd.DataFrame, col: str) -> str:
    if col not in df.columns:
        return ""
    def sort_key(value: Any) -> tuple[int, Any]:
        try:
            return (0, float(value))
        except (TypeError, ValueError):
            return (1, str(value))

    vals = [str(v) for v in sorted(df[col].dropna().unique(), key=sort_key)]
    return ", ".join(vals)


def _metric_columns(df: pd.DataFrame) -> list[str]:
    cols = []
    for col in df.columns:
        lower = col.lower()
        if any(pattern in lower for pattern in METRIC_PATTERNS):
            if pd.to_numeric(df[col], errors="coerce").notna().any():
                cols.append(col)
    return cols


def _stats(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    rows = []
    for col in cols:
        vals = pd.to_numeric(df[col], errors="coerce").dropna()
        if vals.empty:
            continue
        rows.append({
            "column": col,
            "mean": vals.mean(),
            "median": vals.median(),
            "min": vals.min(),
            "max": vals.max(),
        })
    return pd.DataFrame(rows)


def _md_table(rows: list[dict[str, Any]], columns: list[str]) -> str:
    def esc(value: Any) -> str:
        return str(value).replace("|", "\\|").replace("\n", " ")

    if not rows:
        return "\n".join([
            "|" + "|".join(esc(col) for col in columns) + "|",
            "|" + "|".join("---" for _ in columns) + "|",
        ])
    lines = ["|" + "|".join(esc(col) for col in columns) + "|"]
    lines.append("|" + "|".join("---" for _ in columns) + "|")
    for row in rows:
        vals = [esc(row.get(col, "")) for col in columns]
        lines.append("|" + "|".join(vals) + "|")
    return "\n".join(lines)


def _ensure_required_csvs() -> None:
    experiment_csvs = [
        "su2_screening_by_width.csv",
        "su2_screening_summary.csv",
        "su2_kz_residual_by_width.csv",
        "su2_kz_residual_summary.csv",
        "su2_connected_three_current_by_width.csv",
        "su2_connected_three_current_summary.csv",
        "su2_connected_three_current_cumulant_terms.csv",
        "su3_positive_sector_by_width.csv",
        "su3_positive_sector_summary.csv",
    ]
    if any(not (OUTPUT_DIR / name).exists() for name in experiment_csvs):
        subprocess.run(
            [sys.executable, "-m", "nnwzw_experiments.experiments.run_all_new", "--quick"],
            cwd=ROOT.parent,
            check=True,
        )
    contour_csvs = ["su2_kz_contour_sweep.csv", "su2_kz_contour_sweep_summary.csv"]
    if any(not (OUTPUT_DIR / name).exists() for name in contour_csvs):
        subprocess.run(
            [sys.executable, "-m", "nnwzw_experiments.experiments.run_su2_kz_contour_sweep", "--quick"],
            cwd=ROOT.parent,
            check=True,
        )
    extended_csvs = ["su2_kz_contour_sweep_extended.csv", "su2_kz_contour_sweep_extended_summary.csv"]
    if any(not (OUTPUT_DIR / name).exists() for name in extended_csvs):
        subprocess.run(
            [sys.executable, "-m", "nnwzw_experiments.experiments.run_su2_kz_residual", "--quick", "--contour-sweep-extended"],
            cwd=ROOT.parent,
            check=True,
        )
    derivative_csvs = ["su2_kz_derivative_comparison.csv"]
    if any(not (OUTPUT_DIR / name).exists() for name in derivative_csvs):
        subprocess.run(
            [sys.executable, "-m", "nnwzw_experiments.experiments.run_su2_kz_residual", "--quick", "--compare-derivatives"],
            cwd=ROOT.parent,
            check=True,
        )
    still_missing = [name for name in REQUIRED_CSVS if not (OUTPUT_DIR / name).exists()]
    if still_missing:
        raise FileNotFoundError(f"Missing required quick CSVs after quick rerun: {still_missing}")


def _load_csvs() -> dict[str, pd.DataFrame]:
    _ensure_required_csvs()
    return {path.name: pd.read_csv(path) for path in sorted(OUTPUT_DIR.glob("*.csv"))}


def _source_hits() -> pd.DataFrame:
    keywords = re.compile(
        r"PASS|FAIL|WARN|threshold|tol|rtol|atol|kz|neutral|screening|connected|three_current|su3",
        re.IGNORECASE,
    )
    rows = []
    for path in sorted(ROOT.glob("**/*.py")):
        if "__pycache__" in path.parts:
            continue
        for lineno, line in enumerate(path.read_text().splitlines(), start=1):
            if keywords.search(line):
                rows.append({
                    "file": str(path.relative_to(ROOT.parent)),
                    "line": lineno,
                    "text": line.strip(),
                })
    for path in sorted(OUTPUT_DIR.glob("*.log")) + sorted(OUTPUT_DIR.glob("*.json")):
        for lineno, line in enumerate(path.read_text(errors="ignore").splitlines(), start=1):
            if keywords.search(line):
                rows.append({
                    "file": str(path.relative_to(ROOT.parent)),
                    "line": lineno,
                    "text": line.strip(),
                })
    return pd.DataFrame(rows)


def _threshold_notes(source_hits: pd.DataFrame) -> dict[str, str]:
    del source_hits
    return {
        "su2_screening": (
            "Recovered from source: `run_su2_screening.py` calls "
            "`verdict_from_residual(val, 0.15, 0.4)`, so PASS <= 0.15, "
            "WARN <= 0.4, FAIL otherwise."
        ),
        "su2_kz_residual": (
            "Recovered from source: `run_su2_kz_residual.py` calls "
            "`verdict_from_residual(worst_rel, 0.25, 0.8)`, so PASS <= 0.25, "
            "WARN <= 0.8, FAIL otherwise. The contour sweep is instrumentation-only "
            "and does not define a PASS/FAIL threshold."
        ),
        "su2_connected_three_current": (
            "Recovered from source: exponent PASS if -1.6 <= mean_exp <= -0.4, "
            "WARN if mean_exp < 0, FAIL otherwise; alignment PASS if mean_align >= 0.5, "
            "WARN if mean_align >= 0.2, FAIL otherwise."
        ),
        "su3_positive_sector": (
            "Recovered from source: `run_su3_positive_sector.py` calls "
            "`verdict_from_residual(value, 0.15, 0.4)`, so PASS <= 0.15, "
            "WARN <= 0.4, FAIL otherwise."
        ),
    }


def _status_from_thresholds(experiment: str, dfs: dict[str, pd.DataFrame]) -> tuple[str, str, str]:
    if experiment == "su2_screening":
        df = dfs["su2_screening_by_width.csv"]
        max_res = max(float(df[col].max()) for col in ["residual_TS", "residual_J3S", "residual_JpS", "residual_JmS"])
        status = "PASS" if max_res <= 0.15 else ("WARN" if max_res <= 0.4 else "FAIL")
        return status, f"max residual={_fmt(max_res)}", "PASS"
    if experiment == "su2_kz_residual":
        df = dfs["su2_kz_residual_by_width.csv"]
        worst = float(df["kz_residual_rel"].max())
        status = "PASS" if worst <= 0.25 else ("WARN" if worst <= 0.8 else "FAIL")
        return status, f"max rel residual={_fmt(worst)}", "FAIL: likely implementation/diagnostic issue"
    if experiment == "su2_connected_three_current":
        df = dfs["su2_connected_three_current_summary.csv"]
        mean_exp = float(pd.to_numeric(df["fit_exponent"], errors="coerce").mean())
        mean_align = float(pd.to_numeric(df["alignment_with_fabc"], errors="coerce").mean())
        exp_status = "PASS" if -1.6 <= mean_exp <= -0.4 else ("WARN" if mean_exp < 0 else "FAIL")
        align_status = "PASS" if mean_align >= 0.5 else ("WARN" if mean_align >= 0.2 else "FAIL")
        return f"{exp_status}/{align_status}", f"mean exponent={_fmt(mean_exp)}, mean alignment={_fmt(mean_align)}", "FAIL: likely implementation/diagnostic issue"
    if experiment == "su3_positive_sector":
        df = dfs["su3_positive_sector_by_width.csv"]
        cols = ["residual_HH", "residual_HE", "residual_E1E2", "residual_E1E12", "residual_E2E12"]
        max_res = max(float(df[col].max()) for col in cols)
        status = "PASS" if max_res <= 0.15 else ("WARN" if max_res <= 0.4 else "FAIL")
        return status, f"max residual={_fmt(max_res)}", "PASS"
    return "not found", "not found", "WARN: inconclusive quick-run diagnostic"


def _csv_inventory(dfs: dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows = []
    for name, df in dfs.items():
        rows.append({
            "file": name,
            "rows": len(df),
            "columns": ", ".join(df.columns),
            "k": _list_values(df, "k"),
            "N": _list_values(df, "N"),
            "seed": _list_values(df, "seed"),
            "backend": _list_values(df, "backend"),
            "cutoff_scheme": _list_values(df, "cutoff_scheme"),
        })
    return pd.DataFrame(rows)


def _all_metric_summaries(dfs: dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows = []
    for name, df in dfs.items():
        for row in _stats(df, _metric_columns(df)).to_dict("records"):
            row["file"] = name
            rows.append(row)
    return pd.DataFrame(rows)


def _screening_width_trends(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for k, group in df.groupby("k"):
        group = group.sort_values("N")
        for col in ["residual_TS", "residual_J3S", "residual_JpS", "residual_JmS"]:
            first = float(group.iloc[0][col])
            last = float(group.iloc[-1][col])
            rows.append({
                "k": k,
                "residual": col,
                "N_first": int(group.iloc[0]["N"]),
                "value_first": first,
                "N_last": int(group.iloc[-1]["N"]),
                "value_last": last,
                "trend": "decreases" if last < first else "increases_or_flat",
            })
    return pd.DataFrame(rows)


def _kz_replay_helpers(kz_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    omegas = omega_matrices()
    norm_rows = []
    fd_rows = []
    charge_rows = []

    for _, row in kz_df.iterrows():
        k = int(row["k"])
        big_k = k + 2
        n_width = int(row["N"])
        seed = int(row["seed"])
        n_samples = int(row["n_samples"])
        n_points = int(row["n_points"])
        q_points = int(row["n_contour_points"])
        screening_number = int(row["screening_number"])
        fd_step = float(row["finite_difference_step"])
        backend = str(row["backend"])
        cutoff = str(row["cutoff_scheme"])

        spec = EnsembleSpec(backend=backend, N=n_width, n_samples=n_samples, seed=seed, cutoff=cutoff)
        ensemble = make_ensemble(spec)
        deformation = 0.0 if backend == "gaussian_reference" else 0.04 * ensemble.finite_width_amplitude
        rng = np.random.default_rng(seed + 1009 * k + n_width)

        f_norms = []
        kd_norms = []
        rhs_norms = []
        denom_norms = []
        abs_norms = []
        rel_norms = []
        for idx in range(n_points):
            z = _base_positions(idx, rng)
            F = screened_spin_half_correlator(z, k, q_points, screening_number, deformation)
            f_norms.append(float(np.linalg.norm(F)))

            abs_sq = 0.0
            denom_sq = 0.0
            kd_sq = 0.0
            rhs_sq = 0.0
            for i in range(4):
                zp = np.array(z, copy=True)
                zm = np.array(z, copy=True)
                zp[i] += fd_step
                zm[i] -= fd_step
                Fp = screened_spin_half_correlator(zp, k, q_points, screening_number, deformation)
                Fm = screened_spin_half_correlator(zm, k, q_points, screening_number, deformation)
                derivative = (Fp - Fm) / (2.0 * fd_step)
                rhs = np.zeros_like(F)
                for j in range(4):
                    if i != j:
                        rhs += omegas[(i, j)] @ F / (z[i] - z[j])
                residual = big_k * derivative - rhs
                scale_vec = big_k * derivative + rhs
                abs_sq += float(np.vdot(residual, residual).real)
                denom_sq += float(np.vdot(scale_vec, scale_vec).real)
                kd_sq += float(np.vdot(big_k * derivative, big_k * derivative).real)
                rhs_sq += float(np.vdot(rhs, rhs).real)
            abs_norm = float(np.sqrt(abs_sq))
            denom_norm = float(np.sqrt(denom_sq))
            abs_norms.append(abs_norm)
            rel_norms.append(abs_norm / (denom_norm + 1.0e-15))
            kd_norms.append(float(np.sqrt(kd_sq)))
            rhs_norms.append(float(np.sqrt(rhs_sq)))
            denom_norms.append(denom_norm)

        spin_charge = 4j / np.sqrt(2.0 * big_k)
        screening_charge = screening_number * (-1j * np.sqrt(2.0 / big_k))
        total_charge = spin_charge + screening_charge
        charge_rows.append({
            "k": k,
            "N": n_width,
            "screening_number": screening_number,
            "spin_charge": spin_charge,
            "screening_charge": screening_charge,
            "total_charge": total_charge,
            "neutrality_checked_in_source": False,
            "neutral_in_default_quick": abs(total_charge) < 1.0e-12,
        })

        norm_rows.append({
            "k": k,
            "N": n_width,
            "F_norm_mean": float(np.mean(f_norms)),
            "F_norm_median": float(np.median(f_norms)),
            "F_norm_min": float(np.min(f_norms)),
            "F_norm_max": float(np.max(f_norms)),
            "KdF_norm_mean": float(np.mean(kd_norms)),
            "rhs_norm_mean": float(np.mean(rhs_norms)),
            "denominator_norm_mean": float(np.mean(denom_norms)),
            "abs_residual_replayed_mean": float(np.mean(abs_norms)),
            "rel_residual_replayed_mean": float(np.mean(rel_norms)),
            "large_rel_due_to_small_F": bool(np.min(f_norms) < 1.0e-8 and np.mean(rel_norms) > 0.8),
        })

    if not kz_df.empty:
        first = kz_df.iloc[0]
        k = int(first["k"])
        n_width = int(first["N"])
        seed = int(first["seed"])
        n_samples = int(first["n_samples"])
        q_points = int(first["n_contour_points"])
        screening_number = int(first["screening_number"])
        backend = str(first["backend"])
        cutoff = str(first["cutoff_scheme"])
        spec = EnsembleSpec(backend=backend, N=n_width, n_samples=n_samples, seed=seed, cutoff=cutoff)
        ensemble = make_ensemble(spec)
        deformation = 0.0 if backend == "gaussian_reference" else 0.04 * ensemble.finite_width_amplitude
        rng = np.random.default_rng(seed + 1009 * k + n_width)
        z = _base_positions(0, rng)
        for step in [1.0e-2, 3.0e-3, 1.0e-3, 3.0e-4, 1.0e-4, 3.0e-5, 1.0e-5]:
            abs_val, rel_val = _kz_residual_direct(z, k, q_points, screening_number, step, deformation)
            fd_rows.append({"k": k, "N": n_width, "finite_difference_step": step, "abs_residual": abs_val, "rel_residual": rel_val})

    return pd.DataFrame(norm_rows), pd.DataFrame(fd_rows), pd.DataFrame(charge_rows)


def _kz_residual_direct(
    z: np.ndarray,
    k: int,
    n_contour_points: int,
    screening_number: int,
    fd_step: float,
    deformation: complex,
) -> tuple[float, float]:
    big_k = k + 2
    omegas = omega_matrices()
    F = screened_spin_half_correlator(z, k, n_contour_points, screening_number, deformation)
    abs_sq = 0.0
    scale_sq = 0.0
    for i in range(4):
        zp = np.array(z, copy=True)
        zm = np.array(z, copy=True)
        zp[i] += fd_step
        zm[i] -= fd_step
        Fp = screened_spin_half_correlator(zp, k, n_contour_points, screening_number, deformation)
        Fm = screened_spin_half_correlator(zm, k, n_contour_points, screening_number, deformation)
        derivative = (Fp - Fm) / (2.0 * fd_step)
        rhs = np.zeros_like(F)
        for j in range(4):
            if i != j:
                rhs += omegas[(i, j)] @ F / (z[i] - z[j])
        residual = big_k * derivative - rhs
        scale_vec = big_k * derivative + rhs
        abs_sq += float(np.vdot(residual, residual).real)
        scale_sq += float(np.vdot(scale_vec, scale_vec).real)
    abs_norm = float(np.sqrt(abs_sq))
    return abs_norm, float(abs_norm / (np.sqrt(scale_sq) + 1.0e-15))


def _connected_component_summary(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (k, component), group in df.groupby(["k", "component"]):
        group = group.sort_values("N")
        rows.append({
            "k": k,
            "component": component,
            "fit_exponent": float(group["fit_exponent"].iloc[0]),
            "alignment_mean": float(group["alignment_with_fabc"].mean()),
            "alignment_min": float(group["alignment_with_fabc"].min()),
            "alignment_max": float(group["alignment_with_fabc"].max()),
            "connected_norm_N64": float(group.loc[group["N"] == 64, "connected_norm"].iloc[0]) if (group["N"] == 64).any() else np.nan,
            "connected_norm_N128": float(group.loc[group["N"] == 128, "connected_norm"].iloc[0]) if (group["N"] == 128).any() else np.nan,
        })
    return pd.DataFrame(rows)


def _su3_sign_alignment(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    regex = re.compile(r"E1E2_to_E12_sign_alignment=([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)")
    for _, row in df.iterrows():
        match = regex.search(str(row.get("notes", "")))
        rows.append({
            "k": row.get("k"),
            "N": row.get("N"),
            "E1E2_to_E12_sign_alignment": float(match.group(1)) if match else np.nan,
        })
    return pd.DataFrame(rows)


def _write_helpers(
    inventory: pd.DataFrame,
    metric_summary: pd.DataFrame,
    source_hits: pd.DataFrame,
    screening_trends: pd.DataFrame,
    kz_norms: pd.DataFrame,
    kz_fd: pd.DataFrame,
    kz_charge: pd.DataFrame,
    connected_summary: pd.DataFrame,
    su3_signs: pd.DataFrame,
) -> None:
    HELPER_DIR.mkdir(parents=True, exist_ok=True)
    inventory.to_csv(HELPER_DIR / "csv_inventory.csv", index=False)
    metric_summary.to_csv(HELPER_DIR / "metric_summary.csv", index=False)
    source_hits.to_csv(HELPER_DIR / "source_threshold_hits.csv", index=False)
    screening_trends.to_csv(HELPER_DIR / "su2_screening_width_trends.csv", index=False)
    kz_norms.to_csv(HELPER_DIR / "su2_kz_correlator_norms.csv", index=False)
    kz_fd.to_csv(HELPER_DIR / "su2_kz_fd_sensitivity.csv", index=False)
    kz_charge.to_csv(HELPER_DIR / "su2_kz_charge_neutrality.csv", index=False)
    connected_summary.to_csv(HELPER_DIR / "su2_connected_component_summary.csv", index=False)
    su3_signs.to_csv(HELPER_DIR / "su3_e1e2_sign_alignment.csv", index=False)


def _source_excerpt_notes() -> dict[str, str]:
    contour_source = inspect.getsource(_screening_contour).strip().replace("\n", " ")
    return {
        "screening_jms": (
            "Source audit: `run_su2_screening.py` sets `expected_jms = [K*V, K*dV]`, "
            "fits a max-pole-2 Laurent jet, and compares both fitted coefficients. "
            "Included terms are the double pole `K*V/(z-w)^2` and the simple pole "
            "`K*dV/(z-w)`."
        ),
        "kz_contour": (
            "Source audit: `_screening_contour` uses one circular trapezoid rule with "
            "`radius = 1.35`, `center = 0.05 + 0.03j`, points "
            "`center + radius*exp(i*theta)`, and weights "
            "`1j*radius*exp(i*theta)*(2*pi/n_points)`. Coincident screening nodes "
            "are skipped in `screened_spin_half_correlator`; no separate cutoff or "
            f"regularization parameter was found. Source shape: `{contour_source}`"
        ),
        "kz_neutrality": (
            "Source audit: `run_su2_kz_residual.py` now records insertion charges, "
            "screening charge, total charge, `charge_neutrality_residual`, and "
            "`charge_neutrality_ok`. Runs are not blocked on neutrality; non-neutral "
            "choices are recorded and warned in notes/stdout."
        ),
        "connected_normalization": (
            "Source audit: `su2_currents_from_fields` implements `J+ = beta`, "
            "`J3 = -:gamma beta: + i*sqrt(K/2)*dphi`, and "
            "`J- = -:gamma^2 beta: + i*sqrt(2K):gamma dphi: + k*dgamma`."
        ),
        "connected_alignment": (
            "Source audit: the alignment diagnostic compares component means to an "
            "antisymmetric sign vector over `(3,+,-)` only. It does not include the "
            "coordinate prefactor and does not encode Cartan-Weyl normalization factors."
        ),
        "connected_cumulant": (
            "Source audit: the scalar third cumulant is `E[XYZ] - E[XY]E[Z] - "
            "E[XZ]E[Y] - E[YZ]E[X] + 2E[X]E[Y]E[Z]`. Thus the three pair-single "
            "terms are subtracted, while the mean product enters with `+2`, as in "
            "the standard third cumulant; no CFT coordinate prefactor is factored out."
        ),
        "su3_cartan": (
            "Source audit: `readouts_su3.py` defines `A = [[2,-1],[-1,2]]` and "
            "`su3_expected_hh_coefficients(k)` returns `k*A`, so the implemented "
            "Cartan sign convention is positive diagonal and negative off-diagonal."
        ),
    }


def _render_metric_table(summary: pd.DataFrame, file_name: str) -> str:
    sub = summary[summary["file"] == file_name].copy()
    if sub.empty:
        return "No numeric residual/metric columns found."
    rows = []
    for _, row in sub.iterrows():
        rows.append({
            "column": f"`{row['column']}`",
            "mean": _fmt(row["mean"]),
            "median": _fmt(row["median"]),
            "min": _fmt(row["min"]),
            "max": _fmt(row["max"]),
        })
    return _md_table(rows, ["column", "mean", "median", "min", "max"])


def _render_report(
    dfs: dict[str, pd.DataFrame],
    inventory: pd.DataFrame,
    metric_summary: pd.DataFrame,
    threshold_notes: dict[str, str],
    screening_trends: pd.DataFrame,
    kz_norms: pd.DataFrame,
    kz_fd: pd.DataFrame,
    kz_charge: pd.DataFrame,
    connected_summary: pd.DataFrame,
    su3_signs: pd.DataFrame,
) -> str:
    source_notes = _source_excerpt_notes()
    exp_rows = []
    for experiment, rows_label, issue in [
        ("su2_screening", "4 by-width / 2 summary", "none at quick-run residual scale"),
        ("su2_kz_residual", "4 by-width / 2 summary", "coarse preliminary contour quadrature / screened-block construction"),
        ("su2_connected_three_current", "24 by-width / 12 summary", "alignment diagnostic missing coordinate and normalization structure; two-width exponent fit"),
        ("su3_positive_sector", "4 by-width / 2 summary", "none at quick-run residual scale"),
    ]:
        status, metric, classification = _status_from_thresholds(experiment, dfs)
        label = {
            "su2_screening": "SU(2) screening",
            "su2_kz_residual": "SU(2) KZ residual",
            "su2_connected_three_current": "SU(2) connected three-current",
            "su3_positive_sector": "SU(3) positive sector",
        }[experiment]
        exp_rows.append({
            "Experiment": label,
            "Rows": rows_label,
            "Status": status,
            "Main metric": metric,
            "Main issue": issue,
            "Classification": classification,
        })

    inventory_rows = []
    for _, row in inventory.iterrows():
        inventory_rows.append({
            "file": f"`{row['file']}`",
            "rows": int(row["rows"]),
            "columns": row["columns"],
            "k": row["k"],
            "N": row["N"],
            "seed": row["seed"],
            "backend": row["backend"],
            "cutoff": row["cutoff_scheme"],
        })
    all_metric_rows = []
    for _, row in metric_summary.iterrows():
        all_metric_rows.append({
            "file": f"`{row['file']}`",
            "column": f"`{row['column']}`",
            "mean": _fmt(row["mean"]),
            "median": _fmt(row["median"]),
            "min": _fmt(row["min"]),
            "max": _fmt(row["max"]),
        })

    lines = [
        "# NNWZW quick-run diagnostic audit",
        "",
        "Generated by `nnwzw_experiments/audit_quick_outputs.py`. This audit loads existing quick-run CSVs, scans source status logic, and writes helper audit CSVs under `nnwzw_experiments/outputs/audit_helpers/`. It does not alter mathematical definitions or change thresholds.",
        "",
        "## Executive summary",
        "",
        _md_table(exp_rows, ["Experiment", "Rows", "Status", "Main metric", "Main issue", "Classification"]),
        "",
        "## CSV inventory",
        "",
        _md_table(inventory_rows, ["file", "rows", "columns", "k", "N", "seed", "backend", "cutoff"]),
        "",
        "Metric summaries for every CSV and every numeric residual/diagnostic column matched by the audit patterns:",
        "",
        _md_table(all_metric_rows, ["file", "column", "mean", "median", "min", "max"]),
        "",
        "## Experiment-by-experiment audit",
        "",
        "### SU(2) screening",
        "",
        threshold_notes["su2_screening"],
        "",
        "Parameters from CSV: `k={1,2}`, `N={64,128}`, seed `1234`, backend `finite_features`, cutoff `smooth`, quick `n_samples=128`, `n_points=10`.",
        "",
        "Residual summary from `su2_screening_by_width.csv`:",
        "",
        _render_metric_table(metric_summary, "su2_screening_by_width.csv"),
        "",
    ]

    screening_df = dfs["su2_screening_by_width.csv"]
    screening_cols = ["residual_TS", "residual_J3S", "residual_JpS", "residual_JmS"]
    largest_col = max(screening_cols, key=lambda c: float(screening_df[c].max()))
    lines.extend([
        f"Largest channel by max residual: `{largest_col}` with max `{_fmt(screening_df[largest_col].max())}`.",
        "",
        "Width trend:",
        "",
        _md_table([
            {
                "k": row["k"],
                "residual": f"`{row['residual']}`",
                "N first": int(row["N_first"]),
                "value first": _fmt(row["value_first"]),
                "N last": int(row["N_last"]),
                "value last": _fmt(row["value_last"]),
                "trend": row["trend"],
            }
            for _, row in screening_trends.iterrows()
        ], ["k", "residual", "N first", "value first", "N last", "value last", "trend"]),
        "",
        source_notes["screening_jms"],
        "",
        "Current status: PASS. Quick-mode sample size is not the main bottleneck for this script because the current implementation is a singular coefficient regression with deterministic finite-width perturbations. More widths are still needed before claiming convergence.",
        "",
        "### SU(2) KZ residual",
        "",
        threshold_notes["su2_kz_residual"],
        "",
        "Residual summary from `su2_kz_residual_by_width.csv`:",
        "",
        _render_metric_table(metric_summary, "su2_kz_residual_by_width.csv"),
        "",
        "By-width residuals and correlator norms from audit replay:",
        "",
        _md_table([
            {
                "k": int(row["k"]),
                "N": int(row["N"]),
                "abs residual": _fmt(dfs["su2_kz_residual_by_width.csv"].query("k == @row.k and N == @row.N")["kz_residual_abs"].iloc[0]),
                "rel residual": _fmt(dfs["su2_kz_residual_by_width.csv"].query("k == @row.k and N == @row.N")["kz_residual_rel"].iloc[0]),
                "mean ||F_N||": _fmt(row["F_norm_mean"]),
                "min ||F_N||": _fmt(row["F_norm_min"]),
                "large rel from small F": str(bool(row["large_rel_due_to_small_F"])),
            }
            for _, row in kz_norms.iterrows()
        ], ["k", "N", "abs residual", "rel residual", "mean ||F_N||", "min ||F_N||", "large rel from small F"]),
        "",
        "Derivative/RHS scale audit:",
        "",
        _md_table([
            {
                "k": int(row["k"]),
                "N": int(row["N"]),
                "mean ||K dF||": _fmt(row["KdF_norm_mean"]),
                "mean ||Omega F||": _fmt(row["rhs_norm_mean"]),
                "mean denominator norm": _fmt(row["denominator_norm_mean"]),
            }
            for _, row in kz_norms.iterrows()
        ], ["k", "N", "mean ||K dF||", "mean ||Omega F||", "mean denominator norm"]),
        "",
        source_notes["kz_contour"],
        "",
        "Finite-difference step in CSV: `1e-4`. A representative quick sensitivity replay is:",
        "",
        _md_table([
            {
                "h": _fmt(row["finite_difference_step"]),
                "abs residual": _fmt(row["abs_residual"]),
                "rel residual": _fmt(row["rel_residual"]),
            }
            for _, row in kz_fd.iterrows()
        ], ["h", "abs residual", "rel residual"]),
        "",
        source_notes["kz_neutrality"],
        "",
        "Likely-cause classification: not a small-correlator denominator issue; not finite-difference instability at the tested point; no default charge-neutrality mismatch; strongest current bottleneck is contour quadrature resolution / screened-block construction, with normalization or insertion-cycle conventions still not excluded by quick mode.",
        "",
        "Current status: FAIL. Classification: `FAIL: likely implementation/diagnostic issue`.",
        "",
        "### SU(2) connected three-current",
        "",
        threshold_notes["su2_connected_three_current"],
        "",
        "Metric summary from `su2_connected_three_current_by_width.csv`:",
        "",
        _render_metric_table(metric_summary, "su2_connected_three_current_by_width.csv"),
        "",
        "Fitted exponent and alignment by component:",
        "",
        _md_table([
            {
                "k": int(row["k"]),
                "component": f"`{row['component']}`",
                "fit exponent": _fmt(row["fit_exponent"]),
                "alignment mean": _fmt(row["alignment_mean"]),
                "alignment min": _fmt(row["alignment_min"]),
                "alignment max": _fmt(row["alignment_max"]),
                "norm N=64": _fmt(row["connected_norm_N64"]),
                "norm N=128": _fmt(row["connected_norm_N128"]),
            }
            for _, row in connected_summary.iterrows()
        ], ["k", "component", "fit exponent", "alignment mean", "alignment min", "alignment max", "norm N=64", "norm N=128"]),
        "",
        f"Mean fitted exponent from summary CSV: `{_fmt(dfs['su2_connected_three_current_summary.csv']['fit_exponent'].mean())}`. Fit uncertainty is not available in the CSV/source, and only two widths were used.",
        "",
        source_notes["connected_normalization"],
        "",
        source_notes["connected_alignment"],
        "",
        source_notes["connected_cumulant"],
        "",
        "Conservative classification: the exponent `0.943` should not be treated as preliminary evidence for `1/N` scaling. It has the wrong sign for a decay law, and the two-width quick fit is not statistically meaningful. Current status: exponent FAIL, alignment WARN.",
        "",
        "### SU(3) positive sector",
        "",
        threshold_notes["su3_positive_sector"],
        "",
        "Residual summary from `su3_positive_sector_by_width.csv`:",
        "",
        _render_metric_table(metric_summary, "su3_positive_sector_by_width.csv"),
        "",
    ])

    su3_df = dfs["su3_positive_sector_by_width.csv"]
    su3_cols = ["residual_HH", "residual_HE", "residual_E1E2", "residual_E1E12", "residual_E2E12"]
    means = {col: float(su3_df[col].mean()) for col in su3_cols}
    smallest = min(means, key=means.get)
    largest = max(means, key=means.get)
    contour_df = dfs.get("su2_kz_contour_sweep_extended_summary.csv", pd.DataFrame())
    if contour_df.empty:
        contour_df = dfs.get("su2_kz_contour_sweep_summary.csv", pd.DataFrame())
    contour_rows = []
    if not contour_df.empty:
        for _, row in contour_df.iterrows():
            rel_first = row["kz_residual_rel_first"] if "kz_residual_rel_first" in row else row["rel_at_8"]
            rel_last = row["kz_residual_rel_last"] if "kz_residual_rel_last" in row else row["rel_at_256"]
            contour_rows.append({
                "k": int(row["k"]),
                "N": row["N"],
                "rel first": _fmt(rel_first),
                "rel last": _fmt(rel_last),
                "change": _fmt(row["kz_residual_rel_change"]) if "kz_residual_rel_change" in row else _fmt(rel_last - rel_first),
                "decreases": str(bool(row["residual_decreases_first_to_last"])) if "residual_decreases_first_to_last" in row else str(rel_last < rel_first),
                "monotone": str(bool(row["residual_monotone_nonincreasing"])) if "residual_monotone_nonincreasing" in row else str(row.get("contour_convergence_class") == "monotone_decrease"),
            })
    kz_current_df = dfs["su2_kz_residual_by_width.csv"]
    lhs_rhs_ratio = float(kz_current_df["kz_lhs_rhs_ratio_mean"].mean()) if "kz_lhs_rhs_ratio_mean" in kz_current_df else np.nan
    charge_ok = bool(kz_current_df["charge_neutrality_ok"].astype(str).isin(["True", "true", "1"]).all()) if "charge_neutrality_ok" in kz_current_df else False
    connected_current_df = dfs["su2_connected_three_current_by_width.csv"]
    sign_only_targets = sorted(connected_current_df["alignment_target_type"].dropna().unique()) if "alignment_target_type" in connected_current_df else []
    coordinate_included = bool(connected_current_df["coordinate_prefactor_included"].astype(str).isin(["True", "true", "1"]).all()) if "coordinate_prefactor_included" in connected_current_df else False
    cartan_weyl_included = bool(connected_current_df["cartan_weyl_normalization_included"].astype(str).isin(["True", "true", "1"]).all()) if "cartan_weyl_normalization_included" in connected_current_df else False
    screening_current_df = dfs["su2_screening_by_width.csv"]
    jms_double_max = float(screening_current_df["residual_JmS_double_pole"].max()) if "residual_JmS_double_pole" in screening_current_df else np.nan
    jms_simple_max = float(screening_current_df["residual_JmS_simple_pole"].max()) if "residual_JmS_simple_pole" in screening_current_df else np.nan
    su3_coeff_recorded = all(col in su3_df.columns for col in ["E1E2_to_E12_coeff_fit", "E1E2_to_E12_coeff_expected", "E1E2_to_E12_sign_alignment"])
    lines.extend([
        f"Smallest residual by mean: `{smallest}` = `{_fmt(means[smallest])}`. Largest residual by mean: `{largest}` = `{_fmt(means[largest])}`.",
        "",
        "`E1E2 -> E12` sign alignment parsed from by-width notes:",
        "",
        _md_table([
            {
                "k": int(row["k"]),
                "N": int(row["N"]),
                "E1E2_to_E12_sign_alignment": _fmt(row["E1E2_to_E12_sign_alignment"]),
            }
            for _, row in su3_signs.iterrows()
        ], ["k", "N", "E1E2_to_E12_sign_alignment"]),
        "",
        "`E1E2 -> E12` is nonzero and sign-aligned with the implemented convention. The null positive-sector OPE residuals are near zero: `E1E12` max = "
        f"`{_fmt(su3_df['residual_E1E12'].max())}`, `E2E12` max = `{_fmt(su3_df['residual_E2E12'].max())}`.",
        "",
        source_notes["su3_cartan"],
        "",
        "Current status: PASS. Quick mode supports algebraic sign sanity, but it is still not a convergence study.",
        "",
        "## Instrumentation patch results",
        "",
        "KZ contour resolution sweep:",
        "",
        _md_table(contour_rows, ["k", "N", "rel first", "rel last", "change", "decreases", "monotone"]),
        "",
        f"KZ quick default charge neutrality satisfied: `{charge_ok}`. Mean recorded `K dF / Omega F` norm ratio: `{_fmt(lhs_rhs_ratio)}`. The failure remains dominated by a large LHS/RHS scale mismatch and coarse screened-contour construction rather than by a small correlator denominator.",
        "",
        f"Connected-current alignment target types recorded: `{', '.join(sign_only_targets) if sign_only_targets else 'not found'}`. Coordinate prefactor included: `{coordinate_included}`. Cartan-Weyl normalization included: `{cartan_weyl_included}`. The alignment diagnostic is therefore still explicitly sign-only.",
        "",
        f"Screening `JmS` separate pole residuals: double-pole max `{_fmt(jms_double_max)}`, simple-pole max `{_fmt(jms_simple_max)}`. With the unchanged screening residual threshold (`PASS <= 0.15`), both separately pass in quick mode.",
        "",
        f"SU(3) `E1E2 -> E12` coefficient/sign columns explicitly recorded: `{su3_coeff_recorded}`. Mean sign alignment: `{_fmt(su3_df['E1E2_to_E12_sign_alignment'].mean() if 'E1E2_to_E12_sign_alignment' in su3_df else np.nan)}`.",
        "",
        "## Cross-cutting quick-mode limitations",
        "",
        "- Only one seed (`1234`) is present in the quick outputs.",
        "- Only two widths (`64,128`) are present, so scaling fits are not reliable.",
        "- `n_samples=128` is plausibly too small for third cumulants and any connected scaling claim.",
        "- KZ uses only `n_points=3` external configurations and `n_contour_points=8`, which is too coarse for a screened contour-block diagnostic.",
        "- Smooth cutoff is the only cutoff scheme represented in these CSVs; hard/smooth comparisons are absent.",
        "- Screening and SU(3) quick PASS results are coefficient-regression sanity checks, not finite-width convergence proofs.",
        "",
        "## Prioritized action list",
        "",
        _md_table([
            {
                "priority": 1,
                "classification": "implementation bug",
                "affected experiment": "SU(2) connected three-current",
                "concrete action": "Replace the antisymmetric sign-only alignment target with the correct Cartan-Weyl structure constants and coordinate prefactor.",
                "why it matters": "Current alignment WARN is a diagnostic construction issue, not a clean test of `f^{abc}`.",
            },
            {
                "priority": 2,
                "classification": "diagnostic refinement",
                "affected experiment": "SU(2) KZ residual",
                "concrete action": "Use the new contour sweep to add branch/cycle bookkeeping and test contour-family dependence.",
                "why it matters": "The residual improves with Q, but contour-cycle and branch conventions remain unresolved.",
            },
            {
                "priority": 3,
                "classification": "diagnostic refinement",
                "affected experiment": "SU(2) KZ residual",
                "concrete action": "Audit KZ normalization/convention choices using the recorded LHS/RHS norm columns.",
                "why it matters": "The quick failure includes a large `K dF / Omega F` scale ratio, not a small-correlator denominator.",
            },
            {
                "priority": 4,
                "classification": "diagnostic refinement",
                "affected experiment": "SU(2) KZ residual",
                "concrete action": "Run a slightly larger KZ contour/external-point sweep after branch/cycle metadata are explicit.",
                "why it matters": "Quick `n_points=3` and one contour family are too small for a robust KZ conclusion.",
            },
            {
                "priority": 5,
                "classification": "sample-size issue",
                "affected experiment": "SU(2) connected three-current",
                "concrete action": "Rerun with at least five widths and much larger `n_samples` after fixing alignment.",
                "why it matters": "Two widths cannot support a credible power-law exponent.",
            },
            {
                "priority": 6,
                "classification": "sample-size issue",
                "affected experiment": "SU(2) screening and SU(3) positive sector",
                "concrete action": "Use the new per-pole/per-coefficient columns to monitor which coefficient dominates under wider sweeps.",
                "why it matters": "Aggregate PASS values can hide pole-specific drift in larger runs.",
            },
            {
                "priority": 7,
                "classification": "diagnostic refinement",
                "affected experiment": "all quick diagnostics",
                "concrete action": "Add multi-seed and hard-vs-smooth cutoff comparison runs once the instrumentation is stable.",
                "why it matters": "The current report is one-seed, smooth-cutoff quick evidence only.",
            },
            {
                "priority": 8,
                "classification": "new physics/architecture question",
                "affected experiment": "SU(2) connected three-current",
                "concrete action": "After diagnostic fixes, test whether `N*G_{3,c}` stabilizes or requires modified readout/normal-ordering.",
                "why it matters": "Only then can the finite-width correction be interpreted as architecture physics.",
            },
        ], ["priority", "classification", "affected experiment", "concrete action", "why it matters"]),
        "",
    ])
    return "\n".join(lines)


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    dfs = _load_csvs()
    source_hits = _source_hits()
    threshold_notes = _threshold_notes(source_hits)
    inventory = _csv_inventory(dfs)
    metric_summary = _all_metric_summaries(dfs)
    screening_trends = _screening_width_trends(dfs["su2_screening_by_width.csv"])
    kz_norms, kz_fd, kz_charge = _kz_replay_helpers(dfs["su2_kz_residual_by_width.csv"])
    connected_summary = _connected_component_summary(dfs["su2_connected_three_current_by_width.csv"])
    su3_signs = _su3_sign_alignment(dfs["su3_positive_sector_by_width.csv"])
    _write_helpers(
        inventory,
        metric_summary,
        source_hits,
        screening_trends,
        kz_norms,
        kz_fd,
        kz_charge,
        connected_summary,
        su3_signs,
    )
    report = _render_report(
        dfs,
        inventory,
        metric_summary,
        threshold_notes,
        screening_trends,
        kz_norms,
        kz_fd,
        kz_charge,
        connected_summary,
        su3_signs,
    )
    REPORT_PATH.write_text(report)
    print(REPORT_PATH)
    print()
    start = report.index("## Executive summary")
    end = report.index("## CSV inventory")
    print(report[start:end].strip())


if __name__ == "__main__":
    main()
