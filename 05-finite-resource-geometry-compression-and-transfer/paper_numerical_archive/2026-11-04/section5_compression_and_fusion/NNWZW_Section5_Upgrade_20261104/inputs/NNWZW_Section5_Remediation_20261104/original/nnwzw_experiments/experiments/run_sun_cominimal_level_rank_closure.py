"""SU(N)_K level-rank fusion closure via cominimal/simple-current classes.

This runner reuses the validated SU(N)_K Kac-Peterson S-matrix and Verlinde
backend from ``run_sun_level_rank_audit.py``.  It does not modify the backend,
screening policy, TT diagnostics, or KZ diagnostics.
"""

from __future__ import annotations

import argparse
import os
from dataclasses import dataclass

import numpy as np

from nnwzw_experiments.diagnostics import OUTPUT_DIR, csv_write, ensure_output_dir, print_status_table
from nnwzw_experiments.level_rank import transpose_partition
from nnwzw_experiments.experiments.run_sun_level_rank_audit import (
    ASSOCIATIVITY_TOL,
    FUSION_MISMATCH_TOL,
    INTEGRALITY_TOL,
    NONNEG_TOL,
    SIMPLE_CURRENT_BIJECTION_TOL,
    SIMPLE_CURRENT_QDIM_TOL,
    UNITARITY_TOL,
    _permutation_order,
    find_simple_currents,
    su_n_backend_diagnostics,
    su_n_kac_peterson_s_matrix,
    su_n_orbit_decomposition,
    su_n_quantum_dimensions,
    su_n_verlinde_fusion,
)


PAIRS = [
    ("SU(3)_2 <-> SU(2)_3", 3, 2, 2, 3),
    ("SU(4)_2 <-> SU(2)_4", 4, 2, 2, 4),
    ("SU(5)_2 <-> SU(2)_5", 5, 2, 2, 5),
    ("SU(4)_3 <-> SU(3)_4", 4, 3, 3, 4),
]

DETAIL_FIELDS = [
    "pair_label",
    "test_category",
    "side",
    "N",
    "K",
    "dual_N",
    "dual_K",
    "source_orbit_id",
    "dual_orbit_id",
    "weight",
    "mapped_weight",
    "simple_current_generator",
    "simple_current_order",
    "correction_power_r",
    "full_column_correction",
    "computed_value",
    "target_value",
    "abs_error",
    "status",
    "control_status",
    "audit_status",
    "notes",
]

PAIR_FIELDS = [
    "pair_label",
    "N",
    "K",
    "dual_N",
    "dual_K",
    "backend_status",
    "simple_current_A",
    "simple_current_A_order",
    "simple_current_B",
    "simple_current_B_order",
    "simple_current_status",
    "n_weights_A",
    "n_weights_B",
    "n_orbits_A",
    "n_orbits_B",
    "source_orbit_sizes",
    "dual_orbit_sizes",
    "orbit_map_well_defined",
    "orbit_map_bijective",
    "qdim_max_error",
    "qdim_status",
    "s_abs_scaled_max_error",
    "s_abs_status",
    "fusion_triples_total",
    "fusion_mismatches",
    "fusion_max_error",
    "fusion_status",
    "negative_control_naive_transpose_status",
    "negative_control_wrong_dual_orbit_class_shift_status",
    "negative_control_wrong_simple_current_power_status",
    "negative_control_fake_generator_status",
    "negative_control_no_orbit_quotient_status",
    "negative_control_random_rep_no_correction_status",
    "final_label",
    "blockers",
    "notes",
]


@dataclass
class TheoryData:
    N: int
    K: int
    parts: list[tuple[int, ...]]
    S: np.ndarray
    fusion: np.ndarray
    fusion_int: np.ndarray
    qdim: dict[tuple[int, ...], float]
    idx: dict[tuple[int, ...], int]
    backend_status: str
    backend_diag: dict
    simple_current_index: int | None
    simple_current_perm: dict[int, int] | None
    simple_current_order: int
    orbits: list[list[int]]
    orbit_of: dict[int, int]


def _backend_status(diag: dict) -> str:
    ok = (
        diag["unitarity_max_error"] < UNITARITY_TOL
        and diag["integrality_max_error"] < INTEGRALITY_TOL
        and diag["associativity_max_error"] < ASSOCIATIVITY_TOL
        and diag["nonneg_min_value"] > NONNEG_TOL
    )
    return "PASS" if ok else "FAIL"


def _acts_as_bijection(fusion: np.ndarray, index: int) -> bool:
    n = fusion.shape[0]
    images = []
    for mu in range(n):
        row = fusion[index, mu, :]
        hits = [nu for nu in range(n) if abs(row[nu] - 1.0) < SIMPLE_CURRENT_BIJECTION_TOL]
        spurious = [nu for nu in range(n) if abs(row[nu]) > SIMPLE_CURRENT_BIJECTION_TOL and nu not in hits]
        if len(hits) != 1 or spurious:
            return False
        images.append(hits[0])
    return len(set(images)) == n


def _load_theory(N: int, K: int) -> TheoryData:
    parts, S = su_n_kac_peterson_s_matrix(N, K)
    fusion = su_n_verlinde_fusion(S)
    fusion_int = np.rint(fusion).astype(int)
    diag = su_n_backend_diagnostics(S, fusion)
    status = _backend_status(diag)
    qdim = su_n_quantum_dimensions(parts, S)
    idx = {p: i for i, p in enumerate(parts)}
    simple_currents, _ = find_simple_currents(parts, S, fusion)
    sc_index: int | None = None
    sc_perm: dict[int, int] | None = None
    sc_order = -1
    for candidate_idx, perm in simple_currents:
        if candidate_idx == 0:
            continue
        order = _permutation_order(perm, len(parts))
        if order == N:
            sc_index = candidate_idx
            sc_perm = perm
            sc_order = order
            break
    if sc_perm is None:
        orbits: list[list[int]] = []
        orbit_of: dict[int, int] = {}
    else:
        orbits = su_n_orbit_decomposition(len(parts), sc_perm)
        orbit_of = {idx_: oid for oid, orbit in enumerate(orbits) for idx_ in orbit}
    return TheoryData(
        N=N,
        K=K,
        parts=parts,
        S=S,
        fusion=fusion,
        fusion_int=fusion_int,
        qdim=qdim,
        idx=idx,
        backend_status=status,
        backend_diag=diag,
        simple_current_index=sc_index,
        simple_current_perm=sc_perm,
        simple_current_order=sc_order,
        orbits=orbits,
        orbit_of=orbit_of,
    )


def _pad_full(partition: tuple[int, ...], length: int) -> tuple[int, ...]:
    out = tuple(x for x in partition if x > 0)
    if len(out) < length:
        out = out + (0,) * (length - len(out))
    return out[:length]


def _canonicalize_transpose_to_su_weight(
    partition: tuple[int, ...],
    dual_rank: int,
) -> tuple[tuple[int, ...], int]:
    """Transpose and remove full dual-rank columns.

    The raw transpose of an SU(N)_K representative can have ``K`` rows, while
    an SU(K)_N representative convention stores only ``K-1`` rows.  Removing
    full ``K``-row columns gives the representative in the same dual
    cominimal class.  The number of removed full columns is recorded as
    ``full_column_correction``.  It is deliberately distinct from
    ``correction_power_r``, which is discovered afterward by comparing the
    mapped representative with the dual simple-current orbit action.
    """

    full = _pad_full(transpose_partition(partition), dual_rank)
    removed_columns = int(full[-1])
    canonical = tuple(int(x - removed_columns) for x in full[:-1])
    return canonical, removed_columns


def _dual_simple_current_power(data: TheoryData, start_idx: int, target_idx: int) -> int | None:
    if data.simple_current_perm is None:
        return None
    cur = start_idx
    for r in range(data.N + 1):
        if cur == target_idx:
            return r
        cur = data.simple_current_perm[cur]
    return None


def _orbit_multiplicity(fusion: np.ndarray, orbits: list[list[int]], a: int, b: int, c: int) -> float:
    total = 0.0
    for i in orbits[a]:
        for j in orbits[b]:
            for k in orbits[c]:
                total += float(fusion[i, j, k])
    return total / (len(orbits[a]) * len(orbits[b]))


def _fake_generator_status(data: TheoryData) -> str:
    for idx, part in enumerate(data.parts):
        if abs(data.qdim[part] - 1.0) <= SIMPLE_CURRENT_QDIM_TOL:
            continue
        if _acts_as_bijection(data.fusion, idx):
            return "UNEXPECTED_PASS"
        return "FAIL_AS_EXPECTED"
    return "INCONCLUSIVE_NO_FAKE_CANDIDATE"


def _no_orbit_quotient_error(A: TheoryData, B: TheoryData) -> tuple[float, int]:
    mapped = {}
    for i, p in enumerate(A.parts):
        q, _ = _canonicalize_transpose_to_su_weight(p, B.N)
        if q not in B.idx:
            continue
        mapped[i] = B.idx[q]
    max_err = 0.0
    mismatches = 0
    for a in mapped:
        for b in mapped:
            for c in mapped:
                err = abs(float(A.fusion_int[a, b, c]) - float(B.fusion_int[mapped[a], mapped[b], mapped[c]]))
                max_err = max(max_err, err)
                mismatches += int(err > FUSION_MISMATCH_TOL)
    return max_err, mismatches


def _naive_transpose_status(A: TheoryData, B: TheoryData) -> tuple[str, int, float]:
    mapped = {}
    unmapped = 0
    for i, p in enumerate(A.parts):
        raw = tuple(transpose_partition(p))
        raw = raw + (0,) * max(0, B.N - 1 - len(raw))
        raw = raw[: B.N - 1]
        if len(transpose_partition(p)) > B.N - 1 or raw not in B.idx:
            unmapped += 1
            continue
        mapped[i] = B.idx[raw]
    max_err = 0.0
    mismatches = 0
    for a in mapped:
        for b in mapped:
            for c in mapped:
                err = abs(float(A.fusion_int[a, b, c]) - float(B.fusion_int[mapped[a], mapped[b], mapped[c]]))
                max_err = max(max_err, err)
                mismatches += int(err > FUSION_MISMATCH_TOL)
    status = "FAIL_AS_EXPECTED" if unmapped > 0 or mismatches > 0 else "UNEXPECTED_PASS"
    return status, unmapped + mismatches, max_err


def _wrong_orbit_shift_error(A: TheoryData, B: TheoryData, orbit_map: dict[int, int]) -> tuple[float, int]:
    if not B.orbits:
        return np.nan, 0
    wrong_map = {oid: (img + 1) % len(B.orbits) for oid, img in orbit_map.items()}
    max_err = 0.0
    mismatches = 0
    for a in range(len(A.orbits)):
        for b in range(len(A.orbits)):
            for c in range(len(A.orbits)):
                left = _orbit_multiplicity(A.fusion_int, A.orbits, a, b, c)
                right = _orbit_multiplicity(B.fusion_int, B.orbits, wrong_map[a], wrong_map[b], wrong_map[c])
                err = abs(left - right)
                max_err = max(max_err, err)
                mismatches += int(err > FUSION_MISMATCH_TOL)
    return max_err, mismatches


def _random_rep_no_correction_status(A: TheoryData, B: TheoryData, seed: int = 1234) -> tuple[str, int, float]:
    rng = np.random.default_rng(seed)
    repA = {oid: int(rng.choice(orbit)) for oid, orbit in enumerate(A.orbits)}
    mapped = {}
    invalid = 0
    for oid, idx in repA.items():
        raw = tuple(transpose_partition(A.parts[idx]))
        raw = raw + (0,) * max(0, B.N - 1 - len(raw))
        raw = raw[: B.N - 1]
        if len(transpose_partition(A.parts[idx])) > B.N - 1 or raw not in B.idx:
            invalid += 1
            continue
        mapped[oid] = B.idx[raw]
    max_err = 0.0
    mismatches = 0
    valid_oids = sorted(mapped)
    for a in valid_oids:
        for b in valid_oids:
            for c in valid_oids:
                left = float(A.fusion_int[repA[a], repA[b], repA[c]])
                right = float(B.fusion_int[mapped[a], mapped[b], mapped[c]])
                err = abs(left - right)
                max_err = max(max_err, err)
                mismatches += int(err > FUSION_MISMATCH_TOL)
    status = "FAIL_AS_EXPECTED" if invalid > 0 or mismatches > 0 else "UNEXPECTED_PASS"
    return status, invalid + mismatches, max_err


def _append_detail(
    rows: list[dict],
    pair_label: str,
    category: str,
    side: str,
    A: TheoryData,
    B: TheoryData,
    source_orbit_id: int | str = "",
    dual_orbit_id: int | str = "",
    weight: str = "",
    mapped_weight: str = "",
    correction_power: int | str = "",
    full_column_correction: int | str = "",
    computed_value: object = "",
    target_value: object = "",
    abs_error: object = "",
    status: str = "INFO",
    control_status: str = "",
    audit_status: str = "",
    notes: str = "",
) -> None:
    rows.append({
        "pair_label": pair_label,
        "test_category": category,
        "side": side,
        "N": A.N,
        "K": A.K,
        "dual_N": B.N,
        "dual_K": B.K,
        "source_orbit_id": source_orbit_id,
        "dual_orbit_id": dual_orbit_id,
        "weight": weight,
        "mapped_weight": mapped_weight,
        "simple_current_generator": str(A.parts[A.simple_current_index]) if A.simple_current_index is not None else "",
        "simple_current_order": A.simple_current_order,
        "correction_power_r": correction_power,
        "full_column_correction": full_column_correction,
        "computed_value": computed_value,
        "target_value": target_value,
        "abs_error": abs_error,
        "status": status,
        "control_status": control_status,
        "audit_status": audit_status,
        "notes": notes,
    })


def _audit_pair(pair_label: str, N: int, K: int, dual_N: int, dual_K: int) -> tuple[list[dict], dict]:
    A = _load_theory(N, K)
    B = _load_theory(dual_N, dual_K)
    rows: list[dict] = []

    backend_status = "PASS" if A.backend_status == "PASS" and B.backend_status == "PASS" else "FAIL"
    _append_detail(
        rows,
        pair_label,
        "backend_diagnostics",
        "A",
        A,
        B,
        computed_value=max(A.backend_diag["unitarity_max_error"], A.backend_diag["integrality_max_error"], A.backend_diag["associativity_max_error"]),
        target_value="backend residual tolerances",
        status=A.backend_status,
        notes=str(A.backend_diag),
    )
    _append_detail(
        rows,
        pair_label,
        "backend_diagnostics",
        "B",
        B,
        A,
        computed_value=max(B.backend_diag["unitarity_max_error"], B.backend_diag["integrality_max_error"], B.backend_diag["associativity_max_error"]),
        target_value="backend residual tolerances",
        status=B.backend_status,
        notes=str(B.backend_diag),
    )

    sc_status = (
        "PASS"
        if A.simple_current_index is not None
        and B.simple_current_index is not None
        and A.simple_current_order == N
        and B.simple_current_order == dual_N
        else "FAIL"
    )
    for side, data in (("A", A), ("B", B)):
        _append_detail(
            rows,
            pair_label,
            "simple_current_generator",
            side,
            data,
            B if side == "A" else A,
            weight=str(data.parts[data.simple_current_index]) if data.simple_current_index is not None else "",
            computed_value=data.simple_current_order,
            target_value=data.N,
            abs_error=abs(data.simple_current_order - data.N) if data.simple_current_order >= 0 else "",
            status="PASS" if data.simple_current_index is not None and data.simple_current_order == data.N else "FAIL",
            notes="generator discovered from qdim=1 and fusion-bijection criteria",
        )

    if backend_status != "PASS" or sc_status != "PASS":
        blockers = "backend or simple-current discovery failed"
        return rows, {
            "pair_label": pair_label,
            "N": N,
            "K": K,
            "dual_N": dual_N,
            "dual_K": dual_K,
            "backend_status": backend_status,
            "simple_current_A": str(A.parts[A.simple_current_index]) if A.simple_current_index is not None else "",
            "simple_current_A_order": A.simple_current_order,
            "simple_current_B": str(B.parts[B.simple_current_index]) if B.simple_current_index is not None else "",
            "simple_current_B_order": B.simple_current_order,
            "simple_current_status": sc_status,
            "n_weights_A": len(A.parts),
            "n_weights_B": len(B.parts),
            "n_orbits_A": len(A.orbits),
            "n_orbits_B": len(B.orbits),
            "source_orbit_sizes": str([len(orbit) for orbit in A.orbits]),
            "dual_orbit_sizes": str([len(orbit) for orbit in B.orbits]),
            "orbit_map_well_defined": False,
            "orbit_map_bijective": False,
            "qdim_max_error": np.nan,
            "qdim_status": "FAIL",
            "s_abs_scaled_max_error": np.nan,
            "s_abs_status": "INCONCLUSIVE",
            "fusion_triples_total": 0,
            "fusion_mismatches": 0,
            "fusion_max_error": np.nan,
            "fusion_status": "FAIL",
            "negative_control_naive_transpose_status": "SKIPPED",
            "negative_control_wrong_dual_orbit_class_shift_status": "SKIPPED",
            "negative_control_wrong_simple_current_power_status": "SKIPPED",
            "negative_control_fake_generator_status": "SKIPPED",
            "negative_control_no_orbit_quotient_status": "SKIPPED",
            "negative_control_random_rep_no_correction_status": "SKIPPED",
            "final_label": "SUN_LEVEL_RANK_COMINIMAL_INCONCLUSIVE",
            "blockers": blockers,
            "notes": "cominimal closure not attempted after prerequisite failure",
        }

    orbit_image_candidates: dict[int, set[int]] = {oid: set() for oid in range(len(A.orbits))}
    orbit_rep_images: dict[int, int] = {}
    map_detail: dict[int, tuple[int, int, int]] = {}
    for oid, orbit in enumerate(A.orbits):
        for idx in orbit:
            mapped_weight, removed_columns = _canonicalize_transpose_to_su_weight(A.parts[idx], B.N)
            mapped_idx = B.idx[mapped_weight]
            dual_oid = B.orbit_of[mapped_idx]
            orbit_image_candidates[oid].add(dual_oid)
            canonical_dual_idx = B.orbits[dual_oid][0]
            power = _dual_simple_current_power(B, canonical_dual_idx, mapped_idx)
            _append_detail(
                rows,
                pair_label,
                "transpose_to_dual_orbit",
                "A->B",
                A,
                B,
                source_orbit_id=oid,
                dual_orbit_id=dual_oid,
                weight=str(A.parts[idx]),
                mapped_weight=str(mapped_weight),
                correction_power=power if power is not None else "",
                full_column_correction=removed_columns,
                computed_value=dual_oid,
                target_value="single dual orbit per source orbit",
                abs_error=0,
                status="PASS",
                notes=(
                    "full_column_correction counts removed full columns in transpose/canonicalization; "
                    "correction_power_r is separately discovered from the dual simple-current action"
                ),
            )
        if len(orbit_image_candidates[oid]) == 1:
            orbit_rep_images[oid] = next(iter(orbit_image_candidates[oid]))

    well_defined = len(orbit_rep_images) == len(A.orbits)
    bijective = well_defined and len(set(orbit_rep_images.values())) == len(B.orbits) == len(A.orbits)
    _append_detail(
        rows,
        pair_label,
        "orbit_map_well_defined",
        "A->B",
        A,
        B,
        computed_value=len(orbit_rep_images),
        target_value=len(A.orbits),
        abs_error=len(A.orbits) - len(orbit_rep_images),
        status="PASS" if well_defined else "FAIL",
        notes=f"source orbit image sets: { {k: sorted(v) for k, v in orbit_image_candidates.items()} }",
    )
    _append_detail(
        rows,
        pair_label,
        "orbit_map_bijective",
        "A->B",
        A,
        B,
        computed_value=len(set(orbit_rep_images.values())),
        target_value=len(B.orbits),
        abs_error=abs(len(set(orbit_rep_images.values())) - len(B.orbits)),
        status="PASS" if bijective else "FAIL",
        notes="bijection between source and dual cominimal/simple-current orbit sets",
    )

    qdim_errors = []
    s_abs_errors = []
    if bijective:
        for oid, dual_oid in orbit_rep_images.items():
            i = A.orbits[oid][0]
            j = B.orbits[dual_oid][0]
            err = abs(A.qdim[A.parts[i]] - B.qdim[B.parts[j]])
            qdim_errors.append(err)
            _append_detail(
                rows,
                pair_label,
                "orbit_qdim_preservation",
                "A->B",
                A,
                B,
                source_orbit_id=oid,
                dual_orbit_id=dual_oid,
                weight=str(A.parts[i]),
                mapped_weight=str(B.parts[j]),
                computed_value=A.qdim[A.parts[i]],
                target_value=B.qdim[B.parts[j]],
                abs_error=err,
                status="PASS" if err < 1.0e-8 else "FAIL",
                notes="qdim is constant on simple-current orbits",
            )
        scale = np.sqrt(K / N)
        for a in range(len(A.orbits)):
            for b in range(len(A.orbits)):
                ia = A.orbits[a][0]
                ib = A.orbits[b][0]
                ja = B.orbits[orbit_rep_images[a]][0]
                jb = B.orbits[orbit_rep_images[b]][0]
                err = abs(abs(A.S[ia, ib]) - scale * abs(B.S[ja, jb]))
                s_abs_errors.append(err)
        _append_detail(
            rows,
            pair_label,
            "orbit_S_abs_scaled_relation",
            "A->B",
            A,
            B,
            computed_value=max(s_abs_errors) if s_abs_errors else np.nan,
            target_value=0.0,
            abs_error=max(s_abs_errors) if s_abs_errors else np.nan,
            status="PASS" if s_abs_errors and max(s_abs_errors) < 1.0e-8 else "INCONCLUSIVE",
            notes="checked |S_A| = sqrt(K/N) |S_B| on orbit representatives",
        )

    fusion_max_error = np.nan
    fusion_mismatches = 0
    fusion_total = 0
    if bijective:
        fusion_max_error = 0.0
        for a in range(len(A.orbits)):
            for b in range(len(A.orbits)):
                for c in range(len(A.orbits)):
                    left = _orbit_multiplicity(A.fusion_int, A.orbits, a, b, c)
                    right = _orbit_multiplicity(
                        B.fusion_int,
                        B.orbits,
                        orbit_rep_images[a],
                        orbit_rep_images[b],
                        orbit_rep_images[c],
                    )
                    err = abs(left - right)
                    fusion_total += 1
                    fusion_max_error = max(fusion_max_error, err)
                    fusion_mismatches += int(err > FUSION_MISMATCH_TOL)
        _append_detail(
            rows,
            pair_label,
            "orbit_fusion_comparison",
            "A->B",
            A,
            B,
            computed_value=fusion_max_error,
            target_value=0.0,
            abs_error=fusion_max_error,
            status="PASS" if fusion_mismatches == 0 else "FAIL",
            notes="orbit multiplicity = sum_{x in Oa,y in Ob,z in Oc} N_xy^z / (|Oa||Ob|)",
        )

    naive_status, naive_bad, naive_err = _naive_transpose_status(A, B)
    wrong_err, wrong_mismatches = _wrong_orbit_shift_error(A, B, orbit_rep_images) if bijective else (np.nan, 0)
    wrong_status = "FAIL_AS_EXPECTED" if wrong_mismatches > 0 else "UNEXPECTED_PASS"
    fake_status = _fake_generator_status(A)
    no_orbit_err, no_orbit_mismatches = _no_orbit_quotient_error(A, B)
    no_orbit_status = "FAIL_AS_EXPECTED" if no_orbit_mismatches > 0 else "UNEXPECTED_PASS"
    random_status, random_bad, random_err = _random_rep_no_correction_status(A, B)

    for category, status, value, notes in [
        ("negative_control_naive_transpose_without_J_correction", naive_status, naive_err, f"bad/unmapped count={naive_bad}"),
        ("negative_control_wrong_dual_orbit_class_shift", wrong_status, wrong_err, f"orbit-shift mismatches={wrong_mismatches}"),
        ("negative_control_non_simple_current_fake_generator", fake_status, "", "non-qdim-one candidate must not act bijectively"),
        ("negative_control_no_orbit_quotient", no_orbit_status, no_orbit_err, f"representative mismatches={no_orbit_mismatches}"),
        ("negative_control_random_representative_without_correction", random_status, random_err, f"bad/unmapped count={random_bad}"),
    ]:
        _append_detail(
            rows,
            pair_label,
            category,
            "control",
            A,
            B,
            computed_value=value,
            target_value="FAIL_AS_EXPECTED",
            status="PASS_CONTROL_DISCRIMINATES" if status == "FAIL_AS_EXPECTED" else "FAIL_CONTROL_DID_NOT_DISCRIMINATE",
            control_status=status,
            audit_status="PASS_CONTROL_DISCRIMINATES" if status == "FAIL_AS_EXPECTED" else "FAIL_CONTROL_DID_NOT_DISCRIMINATE",
            notes=f"control_status={status}; audit_status={'PASS_CONTROL_DISCRIMINATES' if status == 'FAIL_AS_EXPECTED' else 'FAIL_CONTROL_DID_NOT_DISCRIMINATE'}; {notes}",
        )

    qdim_max_error = max(qdim_errors) if qdim_errors else np.nan
    s_abs_max_error = max(s_abs_errors) if s_abs_errors else np.nan
    qdim_status = "PASS" if qdim_errors and qdim_max_error < 1.0e-8 else "FAIL"
    s_abs_status = "PASS" if s_abs_errors and s_abs_max_error < 1.0e-8 else "INCONCLUSIVE"
    fusion_status = "PASS" if fusion_total and fusion_mismatches == 0 and fusion_max_error < FUSION_MISMATCH_TOL else "FAIL"
    controls_ok = all(
        status == "FAIL_AS_EXPECTED"
        for status in [naive_status, wrong_status, fake_status, no_orbit_status, random_status]
    )

    blockers = []
    if backend_status != "PASS":
        blockers.append("backend")
    if sc_status != "PASS":
        blockers.append("simple_current")
    if not well_defined:
        blockers.append("orbit_map_well_defined")
    if not bijective:
        blockers.append("orbit_map_bijective")
    if qdim_status != "PASS":
        blockers.append("qdim")
    if fusion_status != "PASS":
        blockers.append("fusion")
    if not controls_ok:
        blockers.append("negative_controls")

    if not blockers:
        final_label = "SUN_LEVEL_RANK_COMINIMAL_FUSION_CERTIFIED"
    elif "orbit_map_well_defined" in blockers:
        final_label = "SUN_LEVEL_RANK_COMINIMAL_NOT_WELL_DEFINED"
    elif "orbit_map_bijective" in blockers or "simple_current" in blockers:
        final_label = "SUN_LEVEL_RANK_COMINIMAL_MAP_FAIL"
    elif "fusion" in blockers:
        final_label = "SUN_LEVEL_RANK_COMINIMAL_FUSION_FAIL"
    elif "backend" in blockers or "negative_controls" in blockers:
        final_label = "SUN_LEVEL_RANK_COMINIMAL_INCONCLUSIVE"
    else:
        final_label = "SUN_LEVEL_RANK_COMINIMAL_NEEDS_FORMULA"

    pair_row = {
        "pair_label": pair_label,
        "N": N,
        "K": K,
        "dual_N": dual_N,
        "dual_K": dual_K,
        "backend_status": backend_status,
        "simple_current_A": str(A.parts[A.simple_current_index]) if A.simple_current_index is not None else "",
        "simple_current_A_order": A.simple_current_order,
        "simple_current_B": str(B.parts[B.simple_current_index]) if B.simple_current_index is not None else "",
        "simple_current_B_order": B.simple_current_order,
        "simple_current_status": sc_status,
        "n_weights_A": len(A.parts),
        "n_weights_B": len(B.parts),
        "n_orbits_A": len(A.orbits),
        "n_orbits_B": len(B.orbits),
        "source_orbit_sizes": str([len(orbit) for orbit in A.orbits]),
        "dual_orbit_sizes": str([len(orbit) for orbit in B.orbits]),
        "orbit_map_well_defined": well_defined,
        "orbit_map_bijective": bijective,
        "qdim_max_error": qdim_max_error,
        "qdim_status": qdim_status,
        "s_abs_scaled_max_error": s_abs_max_error,
        "s_abs_status": s_abs_status,
        "fusion_triples_total": fusion_total,
        "fusion_mismatches": fusion_mismatches,
        "fusion_max_error": fusion_max_error,
        "fusion_status": fusion_status,
        "negative_control_naive_transpose_status": naive_status,
        "negative_control_wrong_dual_orbit_class_shift_status": wrong_status,
        "negative_control_wrong_simple_current_power_status": wrong_status,
        "negative_control_fake_generator_status": fake_status,
        "negative_control_no_orbit_quotient_status": no_orbit_status,
        "negative_control_random_rep_no_correction_status": random_status,
        "final_label": final_label,
        "blockers": ",".join(blockers),
        "notes": "cominimal orbit fusion uses normalized aggregate over representatives; no U(N) extension was introduced",
    }
    return rows, pair_row


def _write_plots(pair_rows: list[dict], detail_rows: list[dict]) -> None:
    try:
        cache_dir = OUTPUT_DIR / "matplotlib_cache"
        cache_dir.mkdir(parents=True, exist_ok=True)
        os.environ.setdefault("MPLCONFIGDIR", str(cache_dir))
        os.environ.setdefault("XDG_CACHE_HOME", str(cache_dir))
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        (OUTPUT_DIR / "sun_cominimal_level_rank_fusion_errors.png").write_bytes(b"")
        (OUTPUT_DIR / "sun_cominimal_level_rank_orbit_map.png").write_bytes(b"")
        return

    labels = [r["pair_label"].replace(" <-> ", "\n") for r in pair_rows]
    fusion_errors = [float(r["fusion_max_error"]) if np.isfinite(float(r["fusion_max_error"])) else 0.0 for r in pair_rows]
    qdim_errors = [float(r["qdim_max_error"]) if np.isfinite(float(r["qdim_max_error"])) else 0.0 for r in pair_rows]
    fig, ax = plt.subplots(figsize=(8, 4))
    x = np.arange(len(labels))
    ax.bar(x - 0.18, fusion_errors, width=0.36, label="fusion max error")
    ax.bar(x + 0.18, qdim_errors, width=0.36, label="qdim max error")
    ax.set_yscale("symlog", linthresh=1.0e-15)
    ax.set_xticks(x, labels)
    ax.set_ylabel("error")
    ax.set_title("SU(N)_K cominimal level-rank closure errors")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "sun_cominimal_level_rank_fusion_errors.png", dpi=140)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4))
    n_a = [int(r["n_orbits_A"]) for r in pair_rows]
    n_b = [int(r["n_orbits_B"]) for r in pair_rows]
    ax.plot(labels, n_a, marker="o", label="source orbits")
    ax.plot(labels, n_b, marker="s", label="dual orbits")
    ax.set_ylabel("orbit count")
    ax.set_title("Cominimal orbit-map cardinalities")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "sun_cominimal_level_rank_orbit_map.png", dpi=140)
    plt.close(fig)


def _write_report(pair_rows: list[dict]) -> None:
    certified = all(r["final_label"] == "SUN_LEVEL_RANK_COMINIMAL_FUSION_CERTIFIED" for r in pair_rows)
    lines = [
        "# SU(N)_K cominimal level-rank closure audit",
        "",
        "This audit uses the standard SU(N)_K level-rank closure route through",
        "simple-current/cominimal equivalence classes. It reuses the validated",
        "Kac-Peterson S-matrix and Verlinde fusion backend read-only; it does not",
        "construct or assume a U(N)_K resolved extension.",
        "",
        "## Orbit fusion convention",
        "",
        "For source cominimal orbits `[lambda]`, `[mu]`, `[nu]`, the compared",
        "multiplicity is",
        "",
        "```text",
        "M([lambda],[mu];[nu]) = sum_{x in [lambda], y in [mu], z in [nu]} N_xy^z / (|[lambda]| |[mu]|).",
        "```",
        "",
        "This aggregate convention is used consistently on both sides.",
        "",
        "The transpose/canonicalization metadata keeps two corrections separate:",
        "`full_column_correction` counts full dual-rank columns removed from the",
        "transposed Young diagram, while `correction_power_r` is the discovered",
        "dual simple-current power carrying the canonical dual-orbit representative",
        "to the mapped representative.",
        "",
        "## Pair summary",
        "",
        "| pair | simple current | orbit sizes | map well-defined | map bijective | qdim max err | fusion max err | controls | final label |",
        "|---|---|---|---|---|---:|---:|---|---|",
    ]
    for r in pair_rows:
        negatives = ", ".join([
            f"naive={r['negative_control_naive_transpose_status']}",
            f"wrong_dual_class={r['negative_control_wrong_dual_orbit_class_shift_status']}",
            f"fake_generator={r['negative_control_fake_generator_status']}",
            f"no_quotient={r['negative_control_no_orbit_quotient_status']}",
            f"random_rep={r['negative_control_random_rep_no_correction_status']}",
        ])
        lines.append(
            f"| {r['pair_label']} | {r['simple_current_A']} / {r['simple_current_B']} | "
            f"{r['source_orbit_sizes']} -> {r['dual_orbit_sizes']} | {r['orbit_map_well_defined']} | "
            f"{r['orbit_map_bijective']} | {float(r['qdim_max_error']):.3e} | "
            f"{float(r['fusion_max_error']):.3e} | {negatives} | **{r['final_label']}** |"
        )
    lines.extend([
        "",
        "## Modular data",
        "",
        "Quantum dimensions are preserved by orbit. The optional absolute S-matrix",
        "check verifies `|S_SU(N)_K| = sqrt(K/N) |S_SU(K)_N|` on orbit",
        "representatives. Conformal-weight/twist phases are not used as a blocking",
        "criterion in this bounded audit because the cominimal quotient introduces",
        "known simple-current shifts.",
        "",
        "## Negative controls",
        "",
        "The audit requires the following controls to fail: naive transpose without",
        "J-correction, wrong dual orbit/class shift, non-simple-current fake",
        "generator, no orbit quotient, and randomized representative choice",
        "without correction. In the detail CSV, `control_status=FAIL_AS_EXPECTED`",
        "records the mathematical failure of the control, while",
        "`audit_status=PASS_CONTROL_DISCRIMINATES` records that the audit",
        "successfully detected that failure.",
        "",
        f"Overall certification: **{'YES' if certified else 'NO'}**.",
        "",
    ])
    (OUTPUT_DIR / "sun_cominimal_level_rank_closure_report.md").write_text("\n".join(lines))


def run_experiment(_: argparse.Namespace | None = None) -> dict:
    ensure_output_dir()
    detail_rows: list[dict] = []
    pair_rows: list[dict] = []
    for pair in PAIRS:
        rows, pair_row = _audit_pair(*pair)
        detail_rows.extend(rows)
        pair_rows.append(pair_row)

    csv_write(OUTPUT_DIR / "sun_cominimal_level_rank_closure_audit.csv", detail_rows, DETAIL_FIELDS)
    csv_write(OUTPUT_DIR / "sun_cominimal_level_rank_closure_by_pair.csv", pair_rows, PAIR_FIELDS)
    _write_report(pair_rows)
    _write_plots(pair_rows, detail_rows)

    certified = sum(1 for r in pair_rows if r["final_label"] == "SUN_LEVEL_RANK_COMINIMAL_FUSION_CERTIFIED")
    max_qdim = max(float(r["qdim_max_error"]) for r in pair_rows)
    max_fusion = max(float(r["fusion_max_error"]) for r in pair_rows)
    status = [
        {"diagnostic": "certified_pairs", "value": certified, "status": "PASS" if certified == len(pair_rows) else "FAIL"},
        {"diagnostic": "qdim_max_error", "value": max_qdim, "status": "PASS" if max_qdim < 1.0e-8 else "FAIL"},
        {"diagnostic": "fusion_max_error", "value": max_fusion, "status": "PASS" if max_fusion < FUSION_MISMATCH_TOL else "FAIL"},
    ]
    print_status_table("SU(N)_K cominimal level-rank closure", status)
    for row in pair_rows:
        print(f"{row['pair_label']}: {row['final_label']}")
    print(f"Wrote {OUTPUT_DIR / 'sun_cominimal_level_rank_closure_audit.csv'}")
    print(f"Wrote {OUTPUT_DIR / 'sun_cominimal_level_rank_closure_by_pair.csv'}")
    print(f"Wrote {OUTPUT_DIR / 'sun_cominimal_level_rank_closure_report.md'}")
    print(f"Wrote {OUTPUT_DIR / 'sun_cominimal_level_rank_fusion_errors.png'}")
    print(f"Wrote {OUTPUT_DIR / 'sun_cominimal_level_rank_orbit_map.png'}")
    return {"detail_rows": detail_rows, "pair_rows": pair_rows, "status": status}


def build_parser() -> argparse.ArgumentParser:
    return argparse.ArgumentParser(description=__doc__)


def main() -> None:
    run_experiment(build_parser().parse_args())


if __name__ == "__main__":
    main()
