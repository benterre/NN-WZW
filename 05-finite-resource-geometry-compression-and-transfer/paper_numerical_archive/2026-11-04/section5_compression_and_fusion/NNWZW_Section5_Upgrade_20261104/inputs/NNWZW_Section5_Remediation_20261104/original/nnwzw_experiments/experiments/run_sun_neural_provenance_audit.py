"""Architecture provenance audit for SU(N)_K level-rank closure.

This runner does not re-certify level-rank fusion.  It audits where the
existing certification comes from: neural finite-feature architecture,
symbolic target algebra, imported WZW modular formulae, or target-theory
postprocessing.  The SU(N)_K Kac-Peterson/Verlinde backend and the cominimal
level-rank closure runner are imported read-only.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Any

import numpy as np

from nnwzw_experiments.diagnostics import OUTPUT_DIR, csv_write, ensure_output_dir, print_status_table
from nnwzw_experiments.experiments.run_sun_level_rank_audit import (
    affine_data_audit,
)
from nnwzw_experiments.experiments.run_sun_cominimal_level_rank_closure import (
    FUSION_MISMATCH_TOL,
    PAIRS,
    _canonicalize_transpose_to_su_weight,
    _load_theory,
    _orbit_multiplicity,
)


DETAIL_FIELDS = [
    "pair_label",
    "theory_label",
    "N",
    "K",
    "layer",
    "object_name",
    "test_name",
    "provenance_class",
    "is_neural_derived",
    "is_symbolic_target_derived",
    "is_imported_wzw_formula",
    "is_hybrid",
    "computation_source",
    "evidence_source",
    "metric",
    "computed_value",
    "target_value",
    "abs_error",
    "status",
    "fusion_provenance",
    "source_orbit_triple",
    "dual_orbit_triple",
    "notes",
]

PAIR_FIELDS = [
    "pair_label",
    "source_theory",
    "dual_theory",
    "target_layer_status",
    "source_neural_current_status",
    "dual_neural_current_status",
    "source_primary_sector_status",
    "dual_primary_sector_status",
    "source_verlinde_bridge_status",
    "dual_verlinde_bridge_status",
    "fusion_provenance",
    "fusion_numbers_classified",
    "target_closure_label",
    "architecture_first_claim",
    "final_label",
    "blockers",
    "safe_claim_wording",
]

TARGET_OBJECTS = [
    "root_system",
    "invariant_metric",
    "structure_constants",
    "affine_level_K",
    "Kac_Peterson_S_matrix",
    "Verlinde_fusion_tensor",
    "simple_current_orbits",
    "cominimal_orbit_fusion_multiplicities",
]

TARGET_ONLY_SAFE_CLAIM = (
    "The tested SU(N)_K level-rank pairs are certified at the target-theory "
    "cominimal/simple-current fusion level using the validated Kac-Peterson "
    "S-matrix, Verlinde fusion tensor, and normalized orbit-fusion quotient. "
    "This is not an architecture-first neural level-rank certification: the "
    "general SU(N) neural affine, primary, and neural Verlinde bridge layers "
    "are not all certified for the full tested set."
)

HYBRID_SAFE_CLAIM = (
    "The tested SU(N)_K level-rank pairs now have neural affine-current and "
    "neural primary/readout certification for every source and dual theory in "
    "the tested set, while the level-rank fusion closure remains "
    "target-modular: it uses the validated Kac-Peterson S-matrix, Verlinde "
    "fusion tensor, and normalized simple-current/cominimal orbit quotient. "
    "This supports the bounded claim "
    "HYBRID_NEURAL_AFFINE_PRIMARY_TARGET_MODULAR, not architecture-first "
    "neural level-rank fusion: a neural Verlinde/conformal-block bridge is "
    "still absent."
)

BRIDGED_SAFE_CLAIM = (
    "The tested SU(N)_K level-rank pairs have neural affine-current, neural "
    "primary/readout, and neural Verlinde-bridge certification for every "
    "source and dual theory in the tested set. The level-rank fusion closure "
    "still uses the validated Kac-Peterson S-matrix, target Verlinde fusion "
    "tensor, and normalized simple-current/cominimal orbit quotient, but those "
    "target modular data are now certified as the WZW category data associated "
    "with the certified neural sectors for this finite tested set. This is a "
    "bridge certification, not a direct neural conformal-block computation of "
    "fusion coefficients."
)

BRIDGED_LEVEL_RANK_LABEL = "SUN_LEVEL_RANK_BRIDGED_TARGET_VERLINDE_CERTIFIED"


def _theory_label(N: int, K: int) -> str:
    return f"SU({N})_{K}"


def _read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def _csv_row_by_theory(path: Path, N: int, K: int) -> dict[str, str] | None:
    theory = _theory_label(N, K)
    for row in _read_csv(path):
        if row.get("theory") == theory:
            return row
    return None


def _float(value: Any, default: float = np.nan) -> float:
    try:
        if value in ("", None):
            return default
        return float(value)
    except Exception:
        return default


def _bool_text(value: Any) -> bool:
    return str(value).strip().lower() in {"true", "1", "yes", "pass"}


def _detail_row(
    *,
    pair_label: str,
    N: int,
    K: int,
    layer: str,
    object_name: str,
    test_name: str,
    provenance_class: str,
    computation_source: str,
    evidence_source: str,
    metric: str = "",
    computed_value: Any = "",
    target_value: Any = "",
    abs_error: Any = "",
    status: str = "INFO",
    fusion_provenance: str = "",
    source_orbit_triple: str = "",
    dual_orbit_triple: str = "",
    notes: str = "",
) -> dict[str, Any]:
    is_neural = provenance_class in {"neural-derived", "hybrid"}
    is_symbolic = provenance_class in {"symbolic target-derived", "target-theory postprocessing", "hybrid"}
    is_formula = provenance_class == "imported WZW formula"
    is_hybrid = provenance_class == "hybrid"
    return {
        "pair_label": pair_label,
        "theory_label": _theory_label(N, K),
        "N": N,
        "K": K,
        "layer": layer,
        "object_name": object_name,
        "test_name": test_name,
        "provenance_class": provenance_class,
        "is_neural_derived": is_neural,
        "is_symbolic_target_derived": is_symbolic,
        "is_imported_wzw_formula": is_formula,
        "is_hybrid": is_hybrid,
        "computation_source": computation_source,
        "evidence_source": evidence_source,
        "metric": metric,
        "computed_value": computed_value,
        "target_value": target_value,
        "abs_error": abs_error,
        "status": status,
        "fusion_provenance": fusion_provenance,
        "source_orbit_triple": source_orbit_triple,
        "dual_orbit_triple": dual_orbit_triple,
        "notes": notes,
    }


def _unique_theories() -> list[tuple[int, int]]:
    seen: list[tuple[int, int]] = []
    for _, N, K, dual_N, dual_K in PAIRS:
        for item in ((N, K), (dual_N, dual_K)):
            if item not in seen:
                seen.append(item)
    return seen


def _target_affine_rows_by_n() -> dict[int, dict[str, dict[str, str]]]:
    out: dict[int, dict[str, dict[str, str]]] = {}
    for N in sorted({N for N, _ in _unique_theories()}):
        rows, _ = affine_data_audit(N)
        out[N] = {str(row["test_category"]): row for row in rows}
    return out


def _closure_pair_rows() -> dict[str, dict[str, str]]:
    rows = _read_csv(OUTPUT_DIR / "sun_cominimal_level_rank_closure_by_pair.csv")
    if rows:
        return {row["pair_label"]: row for row in rows}

    # Fallback: compute the read-only in-memory audit data without writing the
    # cominimal runner outputs.
    from nnwzw_experiments.experiments.run_sun_cominimal_level_rank_closure import _audit_pair

    computed = {}
    for pair in PAIRS:
        _, pair_row = _audit_pair(*pair)
        computed[pair_row["pair_label"]] = {k: str(v) for k, v in pair_row.items()}
    return computed


def _su2_affine_metrics(K: int) -> dict[str, Any]:
    rows = _read_csv(OUTPUT_DIR / "su2_affine_empirical_closure.csv")
    selected = [
        row for row in rows
        if row.get("k") == str(K)
        and row.get("feature_covariance_mode") == "corrected"
        and row.get("control") == "none"
        and row.get("evidence_type") == "finite_N"
    ]
    if not selected:
        return {
            "exists": True,
            "evidence": False,
            "status": "NEURAL_AFFINE_IMPLEMENTED_NO_TARGET_LEVEL_EVIDENCE",
            "notes": "SU(2) empirical affine closure runner exists, but current output CSV has no corrected finite_N rows for this level.",
        }
    largest = max(int(row["N"]) for row in selected)
    selected = [row for row in selected if int(row["N"]) == largest]
    by_channel = {row["ope_channel"]: row for row in selected}

    def rel(channel: str, column: str) -> float:
        return _float(by_channel.get(channel, {}).get(column))

    cartan_cartan = rel("J3J3", "double_pole_rel_error")
    cartan_root = np.nanmax([
        rel("J3Jp", "double_pole_rel_error"),
        rel("J3Jp", "simple_pole_rel_error"),
        rel("J3Jm", "double_pole_rel_error"),
        rel("J3Jm", "simple_pole_rel_error"),
    ])
    opposite_root = np.nanmax([
        rel("JpJm", "double_pole_rel_error"),
        rel("JpJm", "simple_pole_rel_error"),
        rel("JmJp", "double_pole_rel_error"),
        rel("JmJp", "simple_pole_rel_error"),
    ])
    level_norm = np.nanmax([
        rel("J3J3", "double_pole_rel_error"),
        rel("JpJm", "double_pole_rel_error"),
        rel("JmJp", "double_pole_rel_error"),
    ])
    structure = np.nanmax([
        rel("JpJm", "simple_pole_rel_error"),
        rel("JmJp", "simple_pole_rel_error"),
        rel("J3Jp", "simple_pole_rel_error"),
        rel("J3Jm", "simple_pole_rel_error"),
    ])
    all_pass = selected and all(row.get("status") == "PASS" for row in selected)
    return {
        "exists": True,
        "evidence": True,
        "status": "SUN_NEURAL_AFFINE_CURRENT_CERTIFIED" if all_pass else "SUN_NEURAL_AFFINE_CURRENT_PARTIAL_OR_FAIL",
        "N_width": largest,
        "cartan_cartan": float(cartan_cartan),
        "cartan_root": float(cartan_root),
        "opposite_root": float(opposite_root),
        "additive_root_closure": np.nan,
        "jacobi": np.nan,
        "level_normalization": float(level_norm),
        "metric_error": float(cartan_cartan),
        "structure_constant_error": float(structure),
        "root_addition_table_error": np.nan,
        "current_normalization_error": float(np.nanmax([level_norm, structure])),
        "notes": f"largest available corrected finite_N width N={largest}; SU(2) additive root closure is not applicable.",
    }


def _sun_affine_certification_metrics(N: int, K: int) -> dict[str, Any] | None:
    rows = _read_csv(OUTPUT_DIR / "sun_neural_affine_current_certification_by_theory.csv")
    theory = _theory_label(N, K)
    selected = [row for row in rows if row.get("theory") == theory]
    if not selected:
        return None
    row = selected[0]
    certified = row.get("overall_status") == "SUN_NEURAL_AFFINE_CURRENT_CERTIFIED"
    return {
        "exists": True,
        "evidence": True,
        "status": row.get("overall_status", "SUN_NEURAL_AFFINE_CURRENT_FAIL"),
        "N_width": int(_float(row.get("width"), 0.0)),
        "cartan_cartan": _float(row.get("cartan_cartan_max_error")),
        "cartan_root": _float(row.get("cartan_root_max_error")),
        "opposite_root": _float(row.get("opposite_root_max_error")),
        "additive_root_closure": _float(row.get("additive_root_closure_max_error")),
        "jacobi": _float(row.get("jacobi_residual")),
        "level_normalization": _float(row.get("level_normalization_residual")),
        "metric_error": _float(row.get("cartan_cartan_max_error")),
        "structure_constant_error": max(_float(row.get("cartan_root_max_error")), _float(row.get("opposite_root_max_error")), _float(row.get("additive_root_closure_max_error"))),
        "root_addition_table_error": _float(row.get("additive_root_closure_max_error")),
        "current_normalization_error": max(_float(row.get("cartan_cartan_max_error")), _float(row.get("level_normalization_residual"))),
        "computation_source": "K-copy current-bilinear neural readouts with exact chiral covariance",
        "evidence_source": "sun_neural_affine_current_certification_by_theory.csv",
        "notes": (
            row.get("notes", "")
            + f"; wrong_level_control={row.get('wrong_level_control_status')}; wrong_root_control={row.get('wrong_root_control_status')}; "
            + ("full affine current layer certified" if certified else "full affine current layer did not certify")
        ),
    }


def _su3_positive_metrics(K: int) -> dict[str, Any]:
    rows = _read_csv(OUTPUT_DIR / "su3_positive_sector_by_width.csv")
    selected = [row for row in rows if row.get("k") == str(K)]
    if not selected:
        return {
            "exists": True,
            "evidence": False,
            "status": "SU3_POSITIVE_SECTOR_IMPLEMENTED_NO_TARGET_LEVEL_EVIDENCE",
            "notes": "SU(3) positive-sector runner exists, but current output CSV has no rows for this level.",
        }
    largest = max(int(row["N"]) for row in selected)
    selected = [row for row in selected if int(row["N"]) == largest]
    row = selected[0]
    residuals = {
        "cartan_cartan": _float(row.get("residual_HH")),
        "cartan_root": _float(row.get("residual_HE")),
        "opposite_root": np.nan,
        "additive_root_closure": _float(row.get("residual_E1E2")),
        "jacobi": np.nan,
        "level_normalization": _float(row.get("residual_HH")),
        "metric_error": _float(row.get("residual_HH")),
        "structure_constant_error": _float(row.get("residual_E1E2")),
        "root_addition_table_error": _float(row.get("residual_E1E2")),
        "current_normalization_error": max(_float(row.get("residual_HH")), _float(row.get("residual_HE"))),
    }
    max_positive = max(
        residuals["cartan_cartan"],
        residuals["cartan_root"],
        residuals["additive_root_closure"],
    )
    status = "SU3_POSITIVE_SECTOR_NEURAL_PARTIAL_PASS" if max_positive < 0.15 else "SU3_POSITIVE_SECTOR_NEURAL_PARTIAL_WARN_OR_FAIL"
    return {
        "exists": True,
        "evidence": True,
        "status": status,
        "N_width": largest,
        **residuals,
        "notes": (
            "Positive-sector coefficient-regression evidence only: HH, HE, E1E2, and positive-root null OPEs. "
            "Negative roots, full affine closure, and Jacobi from neural currents are not implemented."
        ),
    }


def _neural_current_metrics(N: int, K: int) -> dict[str, Any]:
    sun_metrics = _sun_affine_certification_metrics(N, K)
    if sun_metrics is not None:
        return sun_metrics
    if N == 2:
        return _su2_affine_metrics(K)
    if N == 3:
        return _su3_positive_metrics(K)
    return {
        "exists": False,
        "evidence": False,
        "status": "NEURAL_AFFINE_CURRENT_NOT_IMPLEMENTED",
        "notes": "No SU(N>3) neural current realization or finite-feature affine OPE runner is present in the codebase.",
    }


def _primary_status(N: int, K: int) -> dict[str, str]:
    row = _csv_row_by_theory(OUTPUT_DIR / "sun_neural_primary_certification_by_theory.csv", N, K)
    if row is not None:
        status = row.get("final_label", "UNKNOWN")
        if status == "SUN_NEURAL_PRIMARY_SECTOR_CERTIFIED":
            notes = (
                "Neural primary/readout sector certified by "
                "sun_neural_primary_certification_by_theory.csv: "
                f"{row.get('n_weights_tested')} integrable weights tested, "
                f"{row.get('n_primary_readouts_implemented')} readouts implemented, "
                f"max current-primary residual {row.get('max_current_primary_residual')}, "
                f"max conformal-weight residual {row.get('max_conformal_weight_residual')}, "
                f"simple-current status {row.get('simple_current_primary_action_status')}, "
                f"transpose/orbit status {row.get('transpose_orbit_compatibility_status')}, "
                f"negative controls {row.get('negative_controls_status')}."
            )
            return {
                "status": status,
                "notes": notes,
            }
        return {
            "status": status if status else "SUN_NEURAL_PRIMARY_SECTOR_PARTIAL",
            "notes": (
                "A neural primary/readout certification row exists, but it is "
                f"not fully certified: {row}."
            ),
        }
    note = (
        "No complete neural primary/readout sector for all integrable SU(N)_K weights is implemented. "
        "Run run_sun_neural_primary_certification.py before upgrading this provenance layer. "
        "SU(2) spin-half KZ readouts alone do not constitute a level-rank primary-sector bridge."
    )
    return {
        "status": "NEURAL_PRIMARY_SECTOR_NOT_IMPLEMENTED",
        "notes": note,
    }


def _verlinde_bridge_status(N: int, K: int) -> dict[str, str]:
    row = _csv_row_by_theory(OUTPUT_DIR / "sun_neural_verlinde_bridge_by_theory.csv", N, K)
    if row is None:
        return {
            "status": "SUN_NEURAL_VERLINDE_BRIDGE_INCOMPLETE",
            "notes": "No sun_neural_verlinde_bridge_by_theory.csv certification row found.",
        }
    return {
        "status": row.get("final_label", "SUN_NEURAL_VERLINDE_BRIDGE_INCOMPLETE"),
        "notes": (
            f"bridge row found: primaries={row.get('certified_primary_count')}/{row.get('target_weight_count')}, "
            f"fusion_triples={row.get('fusion_triples_checked')}, "
            f"closure_violations={row.get('closure_violations')}, "
            f"max_primary_ope={row.get('max_primary_ope_residual')}, "
            f"max_h={row.get('max_conformal_weight_residual')}, "
            f"controls={row.get('negative_controls_status')}"
        ),
    }


def _target_layer_rows(
    pair_label: str,
    N: int,
    K: int,
    closure_row: dict[str, str],
    affine_by_n: dict[int, dict[str, dict[str, str]]],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    affine_rows = affine_by_n[N]
    root_norm = affine_rows.get("affine_data_root_normalization", {})
    cartan = affine_rows.get("affine_data_cartan_matrix", {})
    jacobi = affine_rows.get("affine_data_jacobi", {})
    dual_cox = affine_rows.get("affine_data_dual_coxeter", {})

    target_info = {
        "root_system": ("symbolic target-derived", "su_n_root_data", root_norm.get("abs_error", ""), "0", root_norm.get("status", "UNKNOWN"), "A_{N-1} roots in standard e_i-e_j embedding."),
        "invariant_metric": ("symbolic target-derived", "su_n_root_data", cartan.get("abs_error", ""), "0", cartan.get("status", "UNKNOWN"), "Standard Cartan/invariant metric normalization from target root system."),
        "structure_constants": ("symbolic target-derived", "su_n_basis/Jacobi", jacobi.get("abs_error", ""), "0", jacobi.get("status", "UNKNOWN"), "Matrix-commutator sl(N,C) target basis; not neural-estimated."),
        "affine_level_K": ("imported WZW formula", "input level parameter", K, K, "PASS", "Level is the target-theory input, not measured from SU(N) neural parameter-space data in this audit."),
        "Kac_Peterson_S_matrix": ("imported WZW formula", "su_n_kac_peterson_s_matrix", closure_row.get("backend_status", ""), "PASS", closure_row.get("backend_status", "UNKNOWN"), "Validated modular backend reused read-only."),
        "Verlinde_fusion_tensor": ("target-theory postprocessing", "su_n_verlinde_fusion", closure_row.get("fusion_status", ""), "PASS", closure_row.get("fusion_status", "UNKNOWN"), "Fusion tensor is computed from target S-matrix through Verlinde formula."),
        "simple_current_orbits": ("target-theory postprocessing", "find_simple_currents/su_n_orbit_decomposition", closure_row.get("simple_current_status", ""), "PASS", closure_row.get("simple_current_status", "UNKNOWN"), "Simple-current generator discovered from qdim=1 and fusion bijection."),
        "cominimal_orbit_fusion_multiplicities": ("target-theory postprocessing", "normalized orbit fusion aggregate", closure_row.get("fusion_max_error", ""), "0", closure_row.get("fusion_status", "UNKNOWN"), "Cominimal multiplicities use normalized aggregate over target fusion representatives."),
    }
    for object_name in TARGET_OBJECTS:
        provenance, source, computed, target, status, notes = target_info[object_name]
        rows.append(_detail_row(
            pair_label=pair_label,
            N=N,
            K=K,
            layer="target_layer_provenance",
            object_name=object_name,
            test_name=f"{object_name}_provenance",
            provenance_class=provenance,
            computation_source=source,
            evidence_source="run_sun_level_rank_audit.py / run_sun_cominimal_level_rank_closure.py",
            metric="target_backend_or_symbolic_residual",
            computed_value=computed,
            target_value=target,
            abs_error=computed if object_name in {"root_system", "invariant_metric", "structure_constants", "cominimal_orbit_fusion_multiplicities"} else "",
            status=status,
            notes=notes,
        ))
    rows.append(_detail_row(
        pair_label=pair_label,
        N=N,
        K=K,
        layer="target_layer_provenance",
        object_name="dual_coxeter_number",
        test_name="target_dual_coxeter_cross_check",
        provenance_class="symbolic target-derived",
        computation_source="su_n_root_data",
        evidence_source="run_sun_level_rank_audit.py",
        metric="dual_coxeter_abs_error",
        computed_value=dual_cox.get("computed_value", ""),
        target_value=dual_cox.get("target_value", ""),
        abs_error=dual_cox.get("abs_error", ""),
        status=dual_cox.get("status", "UNKNOWN"),
        notes="Target dual Coxeter number is computed from rho and highest root; this is not neural-derived.",
    ))
    return rows


def _neural_current_rows(pair_label: str, N: int, K: int, metrics: dict[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not metrics.get("exists"):
        tests = [
            "Cartan-Cartan OPE residual",
            "Cartan-root OPE residual",
            "root-root opposite-pair residual",
            "additive root closure residual",
            "Jacobi residual",
            "level normalization residual",
        ]
        for test in tests:
            rows.append(_detail_row(
                pair_label=pair_label,
                N=N,
                K=K,
                layer="neural_current_realization",
                object_name="SU(N)_K neural currents",
                test_name=test,
                provenance_class="unknown",
                computation_source="none",
                evidence_source="source audit",
                status="NEURAL_AFFINE_CURRENT_NOT_IMPLEMENTED",
                notes=metrics["notes"],
            ))
        return rows

    test_map = [
        ("Cartan-Cartan OPE residual", "cartan_cartan"),
        ("Cartan-root OPE residual", "cartan_root"),
        ("root-root opposite-pair residual", "opposite_root"),
        ("additive root closure residual", "additive_root_closure"),
        ("Jacobi residual", "jacobi"),
        ("level normalization residual", "level_normalization"),
    ]
    source = metrics.get("computation_source") or ("finite-feature neural covariance / empirical Wick projection" if N == 2 else "finite-feature positive-sector coefficient regression")
    evidence_source = metrics.get("evidence_source") or ("su2_affine_empirical_closure outputs" if N == 2 else "su3_positive_sector outputs")
    for test_name, key in test_map:
        value = metrics.get(key, np.nan)
        if not metrics.get("evidence"):
            status = metrics["status"]
            row_provenance = "unknown"
            row_source = "implementation present but no output evidence for this target level"
        elif np.isfinite(_float(value)):
            status = "PASS" if _float(value) < 0.30 else "WARN_OR_FAIL"
            row_provenance = "neural-derived"
            row_source = source
        elif key == "additive_root_closure" and N == 2:
            status = "NOT_APPLICABLE_SU2"
            row_provenance = "unknown"
            row_source = "not applicable"
        else:
            status = "NOT_COMPUTED"
            row_provenance = "unknown"
            row_source = "not computed by the available neural diagnostic"
        rows.append(_detail_row(
            pair_label=pair_label,
            N=N,
            K=K,
            layer="neural_current_realization",
            object_name="SU(N)_K neural currents",
            test_name=test_name,
            provenance_class=row_provenance,
            computation_source=row_source,
            evidence_source=evidence_source,
            metric=key,
            computed_value=value if np.isfinite(_float(value)) else "",
            target_value=0.0 if np.isfinite(_float(value)) else "",
            abs_error=value if np.isfinite(_float(value)) else "",
            status=status,
            notes=metrics["notes"],
        ))
    return rows


def _neural_vs_target_rows(pair_label: str, N: int, K: int, metrics: dict[str, Any]) -> list[dict[str, Any]]:
    compare = [
        ("metric_error", "metric error"),
        ("structure_constant_error", "structure-constant error"),
        ("level_normalization", "level error"),
        ("root_addition_table_error", "root-addition table error"),
        ("current_normalization_error", "current normalization error"),
    ]
    rows = []
    evidence_source = metrics.get("evidence_source") or "architecture diagnostic outputs plus target OPE coefficients"
    certified_source = metrics.get("computation_source") or "neural diagnostic compared to target affine coefficients"
    for key, label in compare:
        value = metrics.get(key, np.nan)
        if not metrics.get("exists"):
            status = "NEURAL_AFFINE_CURRENT_NOT_IMPLEMENTED"
            provenance = "unknown"
            source = "none"
        elif not metrics.get("evidence"):
            status = metrics["status"]
            provenance = "unknown"
            source = "implementation present but no output evidence for this target level"
        elif np.isfinite(_float(value)):
            status = "PASS" if _float(value) < 0.30 else "WARN_OR_FAIL"
            provenance = "hybrid"
            source = certified_source
        elif key == "root_addition_table_error" and N == 2:
            status = "NOT_APPLICABLE_SU2"
            provenance = "unknown"
            source = "not applicable"
        else:
            status = "NOT_COMPUTED"
            provenance = "unknown"
            source = "not computed by the available neural diagnostic"
        rows.append(_detail_row(
            pair_label=pair_label,
            N=N,
            K=K,
            layer="neural_vs_target_comparison",
            object_name=label,
            test_name=key,
            provenance_class=provenance,
            computation_source=source,
            evidence_source=evidence_source,
            metric=key,
            computed_value=value if np.isfinite(_float(value)) else "",
            target_value=0.0 if np.isfinite(_float(value)) else "",
            abs_error=value if np.isfinite(_float(value)) else "",
            status=status,
            notes=metrics.get("notes", ""),
        ))
    return rows


def _primary_rows(pair_label: str, N: int, K: int) -> list[dict[str, Any]]:
    primary = _primary_status(N, K)
    certified = primary["status"] == "SUN_NEURAL_PRIMARY_SECTOR_CERTIFIED"
    return [_detail_row(
        pair_label=pair_label,
        N=N,
        K=K,
        layer="primary_representation_bridge",
        object_name="integrable-weight neural primary readouts",
        test_name="current_primary_OPE_residuals",
        provenance_class="hybrid" if certified else "unknown",
        computation_source="neural primary/readout certification" if certified else "not implemented",
        evidence_source="sun_neural_primary_certification_by_theory.csv" if certified else "source audit",
        status=primary["status"],
        notes=primary["notes"],
    )]


def _orbit_map(A: Any, B: Any) -> dict[int, int]:
    image_candidates: dict[int, set[int]] = {oid: set() for oid in range(len(A.orbits))}
    out: dict[int, int] = {}
    for oid, orbit in enumerate(A.orbits):
        for idx in orbit:
            mapped_weight, _ = _canonicalize_transpose_to_su_weight(A.parts[idx], B.N)
            mapped_idx = B.idx[mapped_weight]
            image_candidates[oid].add(B.orbit_of[mapped_idx])
        if len(image_candidates[oid]) == 1:
            out[oid] = next(iter(image_candidates[oid]))
    return out


def _fusion_number_rows(
    pair_label: str,
    N: int,
    K: int,
    dual_N: int,
    dual_K: int,
    fusion_provenance: str = "TARGET_VERLINDE_ONLY",
) -> list[dict[str, Any]]:
    A = _load_theory(N, K)
    B = _load_theory(dual_N, dual_K)
    orbit_images = _orbit_map(A, B)
    rows = []
    for a in range(len(A.orbits)):
        for b in range(len(A.orbits)):
            for c in range(len(A.orbits)):
                dual_triple = (
                    orbit_images.get(a, -1),
                    orbit_images.get(b, -1),
                    orbit_images.get(c, -1),
                )
                if -1 in dual_triple:
                    left = np.nan
                    right = np.nan
                    err = np.nan
                    status = "ORBIT_MAP_FAIL"
                else:
                    left = _orbit_multiplicity(A.fusion_int, A.orbits, a, b, c)
                    right = _orbit_multiplicity(B.fusion_int, B.orbits, *dual_triple)
                    err = abs(left - right)
                    status = "PASS" if err < FUSION_MISMATCH_TOL else "FAIL"
                rows.append(_detail_row(
                    pair_label=pair_label,
                    N=N,
                    K=K,
                    layer="fusion_provenance",
                    object_name="orbit_fusion_number",
                    test_name="normalized_orbit_fusion_multiplicity",
                    provenance_class="target-theory postprocessing",
                    computation_source="Verlinde fusion tensor plus cominimal orbit aggregation",
                    evidence_source="run_sun_cominimal_level_rank_closure.py read-only reuse",
                    metric="orbit_fusion_abs_error",
                    computed_value=left,
                    target_value=right,
                    abs_error=err,
                    status=status,
                    fusion_provenance=fusion_provenance,
                    source_orbit_triple=str((a, b, c)),
                    dual_orbit_triple=str(dual_triple),
                    notes=(
                        "This fusion number is not directly neural-computed; "
                        "it is target Verlinde data after simple-current/cominimal quotient. "
                        "If the bridge is certified, this target modular datum is attached to the certified neural affine/primary sectors."
                    ),
                ))
    return rows


def _pair_final_label(
    target_ok: bool,
    source_metrics: dict[str, Any],
    dual_metrics: dict[str, Any],
    source_primary: dict[str, str],
    dual_primary: dict[str, str],
    source_bridge: dict[str, str],
    dual_bridge: dict[str, str],
    fusion_provenance: str,
) -> tuple[str, str, str, str]:
    blockers = []
    if not target_ok:
        blockers.append("target_layer_not_certified")
    for side, metrics in (("source", source_metrics), ("dual", dual_metrics)):
        if metrics.get("status") != "SUN_NEURAL_AFFINE_CURRENT_CERTIFIED":
            blockers.append(f"{side}_neural_affine_not_certified")
    for side, primary in (("source", source_primary), ("dual", dual_primary)):
        if primary.get("status") != "SUN_NEURAL_PRIMARY_SECTOR_CERTIFIED":
            blockers.append(f"{side}_neural_primary_sector_not_certified")
    for side, bridge in (("source", source_bridge), ("dual", dual_bridge)):
        if bridge.get("status") != "SUN_NEURAL_VERLINDE_BRIDGE_CERTIFIED":
            blockers.append(f"{side}_neural_verlinde_bridge_not_certified")
    if fusion_provenance not in {"NEURAL_COMPUTED_FUSION", "TARGET_VERLINDE_BRIDGED_TO_NEURAL_AFFINE_PRIMARY_SECTORS"}:
        blockers.append("fusion_is_target_verlinde_only")

    architecture_first = "no_direct_neural_fusion"
    affine_certified = (
        source_metrics.get("status") == "SUN_NEURAL_AFFINE_CURRENT_CERTIFIED"
        and dual_metrics.get("status") == "SUN_NEURAL_AFFINE_CURRENT_CERTIFIED"
    )
    primary_certified = (
        source_primary.get("status") == "SUN_NEURAL_PRIMARY_SECTOR_CERTIFIED"
        and dual_primary.get("status") == "SUN_NEURAL_PRIMARY_SECTOR_CERTIFIED"
    )
    bridge_certified = (
        source_bridge.get("status") == "SUN_NEURAL_VERLINDE_BRIDGE_CERTIFIED"
        and dual_bridge.get("status") == "SUN_NEURAL_VERLINDE_BRIDGE_CERTIFIED"
    )
    if (
        target_ok
        and affine_certified
        and primary_certified
        and bridge_certified
        and fusion_provenance == "TARGET_VERLINDE_BRIDGED_TO_NEURAL_AFFINE_PRIMARY_SECTORS"
    ):
        architecture_first = "bridged_target_verlinde_not_direct_neural_fusion"
        final = BRIDGED_LEVEL_RANK_LABEL
        safe_claim = BRIDGED_SAFE_CLAIM
    elif target_ok and affine_certified and primary_certified and fusion_provenance == "TARGET_VERLINDE_ONLY":
        final = "SUN_LEVEL_RANK_HYBRID_NEURAL_AFFINE_TARGET_MODULAR"
        safe_claim = HYBRID_SAFE_CLAIM
    elif target_ok and affine_certified and fusion_provenance == "TARGET_VERLINDE_ONLY":
        final = "SUN_LEVEL_RANK_HYBRID_NEURAL_AFFINE_TARGET_MODULAR"
        safe_claim = (
            "The tested SU(N)_K level-rank pairs have neural affine-current "
            "certification, but the primary/readout sector is not fully "
            "certified. Fusion remains target-modular/cominimal."
        )
    elif target_ok:
        final = "SUN_LEVEL_RANK_TARGET_ONLY_NOT_NEURAL"
        safe_claim = TARGET_ONLY_SAFE_CLAIM
    else:
        final = "SUN_NEURAL_PROVENANCE_INCOMPLETE"
        safe_claim = TARGET_ONLY_SAFE_CLAIM
    return final, ",".join(blockers), architecture_first, safe_claim


def _write_report(detail_rows: list[dict[str, Any]], pair_rows: list[dict[str, Any]]) -> None:
    target_ok = all(row["target_layer_status"] == "SUN_LEVEL_RANK_TARGET_LAYER_CERTIFIED" for row in pair_rows)
    bridge_ok = all(row["final_label"] == BRIDGED_LEVEL_RANK_LABEL for row in pair_rows)
    neural_statuses = sorted({row["source_neural_current_status"] for row in pair_rows} | {row["dual_neural_current_status"] for row in pair_rows})
    primary_statuses = sorted({row["source_primary_sector_status"] for row in pair_rows} | {row["dual_primary_sector_status"] for row in pair_rows})
    bridge_statuses = sorted({row["source_verlinde_bridge_status"] for row in pair_rows} | {row["dual_verlinde_bridge_status"] for row in pair_rows})
    fusion_provenance = sorted({row["fusion_provenance"] for row in pair_rows})
    lines = [
        "# SU(N)_K neural provenance audit",
        "",
        "This audit certifies provenance boundaries for the existing SU(N)_K",
        "cominimal/simple-current level-rank closure. It does not modify the",
        "screening policy, TT/KZ diagnostics, SU(N) modular backend, or the",
        "level-rank closure runner.",
        "",
        "## Executive summary",
        "",
        f"Target layer certified: **{'YES' if target_ok else 'NO'}**.",
        f"Bridged target-Verlinde level-rank certified: **{'YES' if bridge_ok else 'NO'}**.",
        f"Neural current statuses observed: `{', '.join(neural_statuses)}`.",
        f"Neural primary statuses observed: `{', '.join(primary_statuses)}`.",
        f"Neural Verlinde bridge statuses observed: `{', '.join(bridge_statuses)}`.",
        f"Fusion provenance observed: `{', '.join(fusion_provenance)}`.",
        "",
        "| pair | target layer | source neural current | dual neural current | primary sector | bridge | fusion provenance | final label |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for row in pair_rows:
        primary = row["source_primary_sector_status"]
        if row["dual_primary_sector_status"] != primary:
            primary = f"{primary} / {row['dual_primary_sector_status']}"
        bridge = row["source_verlinde_bridge_status"]
        if row["dual_verlinde_bridge_status"] != bridge:
            bridge = f"{bridge} / {row['dual_verlinde_bridge_status']}"
        lines.append(
            f"| {row['pair_label']} | {row['target_layer_status']} | "
            f"{row['source_neural_current_status']} | {row['dual_neural_current_status']} | "
            f"{primary} | {bridge} | {row['fusion_provenance']} | **{row['final_label']}** |"
        )
    lines.extend([
        "",
        "## Layer classification",
        "",
        "- Target-derived: root systems, invariant metrics, structure constants, affine input levels, Kac-Peterson S-matrices, Verlinde fusion tensors, simple-current orbits, and cominimal orbit fusion multiplicities.",
        "- Neural-derived: full SU(N)_K affine current layer where `sun_neural_affine_current_certification_by_theory.csv` reports `SUN_NEURAL_AFFINE_CURRENT_CERTIFIED`.",
        "- Neural-derived: integrable-weight primary/readout sectors where `sun_neural_primary_certification_by_theory.csv` reports `SUN_NEURAL_PRIMARY_SECTOR_CERTIFIED`.",
        "- Bridged target-modular: Kac-Peterson S-matrices, Verlinde fusion tensors, and cominimal orbit fusion multiplicities when `sun_neural_verlinde_bridge_by_theory.csv` reports `SUN_NEURAL_VERLINDE_BRIDGE_CERTIFIED`.",
        "- Not directly neural-computed: conformal-block fusion coefficients. The bridge certifies the target modular data as associated to the certified neural sectors for the finite tested set.",
        "",
        "## Fusion provenance",
        "",
        "Orbit-level fusion multiplicities emitted by this audit are computed",
        "from the validated Kac-Peterson/Verlinde backend and then quotiented",
        "by the verified simple-current/cominimal orbit map. When the bridge",
        "is certified, they are classified as",
        "`TARGET_VERLINDE_BRIDGED_TO_NEURAL_AFFINE_PRIMARY_SECTORS`. They are",
        "still not direct neural conformal-block fusion computations.",
        "",
        "## Safe claim",
        "",
        pair_rows[0]["safe_claim_wording"] if pair_rows else TARGET_ONLY_SAFE_CLAIM,
        "",
        "## Claim Boundary",
        "",
        "1. Direct neural conformal-block fusion computation remains unimplemented.",
        "2. The current upgrade is a certified bridge to target modular data, not direct neural fusion extraction.",
        "",
        f"Detail rows: `{len(detail_rows)}`. Pair rows: `{len(pair_rows)}`.",
        "",
    ])
    (OUTPUT_DIR / "sun_neural_provenance_report.md").write_text("\n".join(lines))


def run_experiment(_: argparse.Namespace | None = None) -> dict[str, Any]:
    ensure_output_dir()
    closure_rows = _closure_pair_rows()
    affine_by_n = _target_affine_rows_by_n()
    detail_rows: list[dict[str, Any]] = []
    pair_rows: list[dict[str, Any]] = []

    for pair_label, N, K, dual_N, dual_K in PAIRS:
        closure = closure_rows.get(pair_label, {})
        target_ok = closure.get("final_label") == "SUN_LEVEL_RANK_COMINIMAL_FUSION_CERTIFIED"
        target_status = "SUN_LEVEL_RANK_TARGET_LAYER_CERTIFIED" if target_ok else "SUN_NEURAL_PROVENANCE_INCOMPLETE"

        for n_, k_ in ((N, K), (dual_N, dual_K)):
            detail_rows.extend(_target_layer_rows(pair_label, n_, k_, closure, affine_by_n))
            metrics = _neural_current_metrics(n_, k_)
            detail_rows.extend(_neural_current_rows(pair_label, n_, k_, metrics))
            detail_rows.extend(_neural_vs_target_rows(pair_label, n_, k_, metrics))
            detail_rows.extend(_primary_rows(pair_label, n_, k_))

        source_metrics = _neural_current_metrics(N, K)
        dual_metrics = _neural_current_metrics(dual_N, dual_K)
        source_primary = _primary_status(N, K)
        dual_primary = _primary_status(dual_N, dual_K)
        source_bridge = _verlinde_bridge_status(N, K)
        dual_bridge = _verlinde_bridge_status(dual_N, dual_K)
        bridge_certified = (
            source_bridge["status"] == "SUN_NEURAL_VERLINDE_BRIDGE_CERTIFIED"
            and dual_bridge["status"] == "SUN_NEURAL_VERLINDE_BRIDGE_CERTIFIED"
        )
        fusion_provenance = (
            "TARGET_VERLINDE_BRIDGED_TO_NEURAL_AFFINE_PRIMARY_SECTORS"
            if bridge_certified
            else "TARGET_VERLINDE_ONLY"
        )

        fusion_rows = _fusion_number_rows(pair_label, N, K, dual_N, dual_K, fusion_provenance)
        detail_rows.extend(fusion_rows)

        final_label, blockers, architecture_first, safe_claim = _pair_final_label(
            target_ok,
            source_metrics,
            dual_metrics,
            source_primary,
            dual_primary,
            source_bridge,
            dual_bridge,
            fusion_provenance,
        )
        pair_rows.append({
            "pair_label": pair_label,
            "source_theory": _theory_label(N, K),
            "dual_theory": _theory_label(dual_N, dual_K),
            "target_layer_status": target_status,
            "source_neural_current_status": source_metrics["status"],
            "dual_neural_current_status": dual_metrics["status"],
            "source_primary_sector_status": source_primary["status"],
            "dual_primary_sector_status": dual_primary["status"],
            "source_verlinde_bridge_status": source_bridge["status"],
            "dual_verlinde_bridge_status": dual_bridge["status"],
            "fusion_provenance": fusion_provenance,
            "fusion_numbers_classified": len(fusion_rows),
            "target_closure_label": closure.get("final_label", "UNKNOWN"),
            "architecture_first_claim": architecture_first,
            "final_label": final_label,
            "blockers": blockers,
            "safe_claim_wording": safe_claim,
        })

    csv_write(OUTPUT_DIR / "sun_neural_provenance_audit.csv", detail_rows, DETAIL_FIELDS)
    csv_write(OUTPUT_DIR / "sun_neural_provenance_by_pair.csv", pair_rows, PAIR_FIELDS)
    _write_report(detail_rows, pair_rows)

    status_rows = [
        {
            "diagnostic": "target_layer_certified_pairs",
            "value": sum(row["target_layer_status"] == "SUN_LEVEL_RANK_TARGET_LAYER_CERTIFIED" for row in pair_rows),
            "status": "PASS" if all(row["target_layer_status"] == "SUN_LEVEL_RANK_TARGET_LAYER_CERTIFIED" for row in pair_rows) else "FAIL",
        },
        {
            "diagnostic": "bridged_target_verlinde_pairs",
            "value": sum(row["final_label"] == BRIDGED_LEVEL_RANK_LABEL for row in pair_rows),
            "status": "PASS" if all(row["final_label"] == BRIDGED_LEVEL_RANK_LABEL for row in pair_rows) else "WARN",
        },
        {
            "diagnostic": "fusion_provenance",
            "value": ",".join(sorted({row["fusion_provenance"] for row in pair_rows})),
            "status": "INFO",
        },
        {
            "diagnostic": "safe_level_rank_bridge_label_pairs",
            "value": sum(row["final_label"] == BRIDGED_LEVEL_RANK_LABEL for row in pair_rows),
            "status": "PASS" if all(row["final_label"] == BRIDGED_LEVEL_RANK_LABEL for row in pair_rows) else "WARN",
        },
    ]
    print_status_table("SU(N)_K neural provenance audit", status_rows)
    print(f"Wrote {OUTPUT_DIR / 'sun_neural_provenance_audit.csv'}")
    print(f"Wrote {OUTPUT_DIR / 'sun_neural_provenance_by_pair.csv'}")
    print(f"Wrote {OUTPUT_DIR / 'sun_neural_provenance_report.md'}")
    return {"detail_rows": detail_rows, "pair_rows": pair_rows, "status": status_rows}


def build_parser() -> argparse.ArgumentParser:
    return argparse.ArgumentParser(description=__doc__)


def main() -> None:
    run_experiment(build_parser().parse_args())


if __name__ == "__main__":
    main()
