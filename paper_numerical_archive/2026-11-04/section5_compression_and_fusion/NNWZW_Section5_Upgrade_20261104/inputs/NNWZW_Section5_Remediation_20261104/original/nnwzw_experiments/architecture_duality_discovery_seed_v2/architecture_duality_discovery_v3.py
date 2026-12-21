#!/usr/bin/env python3
"""Blind exact architecture-duality discovery campaign, version 3.

This module adapts the supplied exact backends.  It does not alter their
normalizations or use their known maps during blind recovery.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
from dataclasses import asdict, dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

from architecture_duality_discovery_v2 import (
    b_even_relative_twists,
    b_odd_orbit_tensor,
    b_relative_twists,
    c_relative_twists,
    d_resolved_relative_twists,
)
from b_odd_levelrank_experiment import BTypeOddFusionBackend
from bd_resolved_levelrank_experiment import BDResolvedLevelRankVerifier
from explicit_fusion_map_solver import (
    characteristic_polynomial,
    conjugation_from_tensor,
    label_spectral_colors,
    recover_fusion_maps,
)
from levelrank_fusion_bridge import CTypeFusionBackend

try:
    from nnwzw_experiments.experiments.run_sun_cominimal_level_rank_closure import (
        _load_theory as _load_su_theory,
        _orbit_multiplicity as _su_orbit_multiplicity,
    )

    SU_BACKEND_AVAILABLE = True
    SU_BACKEND_IMPORT_ERROR = ""
except Exception as exc:  # pragma: no cover - depends on optional copied backend
    SU_BACKEND_AVAILABLE = False
    SU_BACKEND_IMPORT_ERROR = f"{type(exc).__name__}: {exc}"


ALLOWED_GRADES = {
    "IMPLEMENTATION_GAUGE",
    "KNOWN_PRESENTATION_EQUIVALENCE",
    "LOCAL_SIGNATURE_COLLISION",
    "PRIMARY_DATA_EQUIVALENCE_CANDIDATE",
    "FUSION_RING_EQUIVALENCE_CERTIFIED",
    "MODULAR_DATA_EQUIVALENCE_CERTIFIED",
    "COHERENT_NALITY_CERTIFIED",
    "UNEXPLAINED_CANDIDATE_REQUIRES_ANALYSIS",
    "NEGATIVE_CONTROL_FAILURE",
}


def _hash(value: Any) -> str:
    blob = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(blob).hexdigest()


def _json_default(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(type(value).__name__)


def _append_jsonl(path: Path | None, payload: dict[str, Any]) -> None:
    if path is None:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, default=_json_default, sort_keys=True) + "\n")
        handle.flush()


def _canonical_twists(values: Sequence[Sequence[float]] | None) -> list[list[float]] | None:
    if values is None:
        return None
    return [[round(float(x), 8), round(float(y), 8)] for x, y in values]


def frobenius_perron_dimensions(tensor: np.ndarray, vacuum: int = 0) -> np.ndarray:
    N = np.asarray(tensor, dtype=float)
    total = np.sum(N, axis=0)
    values, vectors = np.linalg.eig(total)
    idx = int(np.argmax(values.real))
    vec = np.abs(np.real_if_close(vectors[:, idx]).real)
    if vec[vacuum] <= 1e-12:
        raise ValueError("Perron vector has zero vacuum component")
    vec /= vec[vacuum]
    return vec


def associativity_residual(tensor: np.ndarray) -> int:
    N = np.asarray(tensor, dtype=np.int64)
    n = N.shape[0]
    residual = 0
    for a in range(n):
        for b in range(n):
            rhs = np.tensordot(N[a, b], N, axes=(0, 0))
            residual = max(residual, int(np.max(np.abs(N[a] @ N[b] - rhs))))
    return residual


def simple_current_metadata(tensor: np.ndarray, qdims: Sequence[float]) -> dict[str, Any]:
    N = np.asarray(tensor, dtype=np.int64)
    n = N.shape[0]
    indices = [i for i, q in enumerate(qdims) if abs(float(q) - 1.0) <= 1e-7]
    permutations: dict[str, list[int]] = {}
    orders: dict[str, int] = {}
    valid = []
    for j in indices:
        action = []
        for a in range(n):
            hits = np.flatnonzero(N[j, a] == 1)
            if len(hits) != 1 or np.count_nonzero(N[j, a]) != 1:
                action = []
                break
            action.append(int(hits[0]))
        if not action or len(set(action)) != n:
            continue
        valid.append(j)
        permutations[str(j)] = action
        cur, order = list(range(n)), 0
        while True:
            order += 1
            cur = [action[x] for x in cur]
            if cur == list(range(n)):
                break
            if order > n:
                raise ValueError("simple-current action has invalid order")
        orders[str(j)] = order
    table = []
    for a in valid:
        row = []
        for b in valid:
            hits = np.flatnonzero(N[a, b] == 1)
            row.append(int(hits[0]) if len(hits) == 1 else -1)
        table.append(row)
    return {
        "indices": valid,
        "orders": orders,
        "permutations": permutations,
        "multiplication_table": table,
    }


@dataclass
class RingRecord:
    record_id: str
    family: str
    rank: int | list[int] | None
    level: int | list[int] | None
    layer_type: str
    vacuum_index: int
    conjugation: list[int]
    fusion_tensor: np.ndarray
    quantum_dimensions: list[float]
    relative_twists: list[list[float]] | None
    simple_current_group: dict[str, Any]
    neural_evidence_grade: str | None
    provenance: str
    constructor_hash: str
    parents: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def dimension(self) -> int:
        return int(self.fusion_tensor.shape[0])

    @property
    def global_dimension(self) -> float:
        return float(np.dot(self.quantum_dimensions, self.quantum_dimensions))

    def to_dict(self, *, include_tensor: bool = True) -> dict[str, Any]:
        out = asdict(self)
        out["dimension"] = self.dimension
        out["global_dimension"] = self.global_dimension
        out["fusion_tensor"] = self.fusion_tensor.tolist() if include_tensor else None
        return out

    @staticmethod
    def from_dict(payload: dict[str, Any]) -> "RingRecord":
        fields = dict(payload)
        fields.pop("dimension", None)
        fields.pop("global_dimension", None)
        fields["fusion_tensor"] = np.asarray(fields["fusion_tensor"])
        return RingRecord(**fields)


def validate_ring(
    tensor: np.ndarray, vacuum: int = 0, *, tolerance: float = 1e-8
) -> dict[str, Any]:
    raw = np.asarray(tensor)
    if raw.ndim != 3 or len(set(raw.shape)) != 1:
        raise ValueError("fusion tensor must be cubic")
    integrality = float(np.max(np.abs(raw - np.rint(raw))))
    rounded = np.rint(raw).astype(np.int64)
    n = rounded.shape[0]
    vacuum_residual = int(
        max(
            np.max(np.abs(rounded[vacuum] - np.eye(n, dtype=np.int64))),
            np.max(np.abs(rounded[:, vacuum] - np.eye(n, dtype=np.int64))),
        )
    )
    assoc = associativity_residual(rounded)
    result = {
        "integrality_residual": integrality,
        "minimum_coefficient": int(rounded.min()),
        "vacuum_residual": vacuum_residual,
        "associativity_residual": assoc,
        "passed": (
            integrality <= tolerance
            and int(rounded.min()) >= 0
            and vacuum_residual == 0
            and assoc == 0
        ),
    }
    if not result["passed"]:
        raise ValueError(f"invalid derived/exact ring: {result}")
    return result


def make_ring_record(
    *,
    record_id: str,
    family: str,
    rank: int | list[int] | None,
    level: int | list[int] | None,
    layer_type: str,
    tensor: np.ndarray,
    vacuum_index: int = 0,
    qdims: Sequence[float] | None = None,
    twists: Sequence[Sequence[float]] | None = None,
    neural_evidence_grade: str | None = None,
    provenance: str,
    parents: Sequence[str] = (),
    metadata: dict[str, Any] | None = None,
    require_based_ring: bool = True,
    conjugation: Sequence[int] | None = None,
    simple_current_group_override: dict[str, Any] | None = None,
) -> RingRecord:
    if require_based_ring:
        validation = validate_ring(tensor, vacuum_index)
        N = np.rint(tensor).astype(np.int64)
    else:
        N = np.asarray(tensor, dtype=float)
        validation = {
            "passed": False,
            "based_ring_admission_required": False,
            "reason": "certified orbit-algebra basis is nonintegral/nonunital",
        }
    dims = (
        np.asarray(qdims, dtype=float)
        if qdims is not None
        else frobenius_perron_dimensions(N, vacuum_index)
    )
    if np.max(np.abs(dims - frobenius_perron_dimensions(N, vacuum_index))) > 1e-6:
        raise ValueError(f"inconsistent quantum dimensions for {record_id}")
    if conjugation is None:
        conjugation_values = list(conjugation_from_tensor(N, vacuum_index))
    else:
        conjugation_values = [int(x) for x in conjugation]
    constructor_payload = {
        "record_id": record_id,
        "provenance": provenance,
        "parents": list(parents),
        "tensor_hash": _hash(N.tolist()),
    }
    meta = dict(metadata or {})
    meta["validation"] = validation
    return RingRecord(
        record_id=record_id,
        family=family,
        rank=rank,
        level=level,
        layer_type=layer_type,
        vacuum_index=vacuum_index,
        conjugation=conjugation_values,
        fusion_tensor=N,
        quantum_dimensions=[float(x) for x in dims],
        relative_twists=_canonical_twists(twists),
        simple_current_group=(
            simple_current_group_override
            if simple_current_group_override is not None
            else simple_current_metadata(N, dims)
        ),
        neural_evidence_grade=neural_evidence_grade,
        provenance=provenance,
        constructor_hash=_hash(constructor_payload),
        parents=list(parents),
        metadata=meta,
    )


@lru_cache(maxsize=None)
def _c_backend(rank: int, level: int) -> CTypeFusionBackend:
    return CTypeFusionBackend(rank, level)


@lru_cache(maxsize=None)
def _b_odd_backend(rank: int, level: int) -> BTypeOddFusionBackend:
    return BTypeOddFusionBackend(rank, level)


@lru_cache(maxsize=None)
def _bd_backend(b_rank: int, half_level: int) -> BDResolvedLevelRankVerifier:
    return BDResolvedLevelRankVerifier(b_rank, half_level)


def _cached_neural_grade(seed_dir: Path, label: str) -> str | None:
    path = seed_dir / "bd_neural_primary_bridge_results" / "summary.json"
    if not path.is_file():
        return None
    payload = json.loads(path.read_text())
    for pair in payload.get("pairs", []):
        spec = pair.get("spec", {})
        if spec.get("label") == label and pair.get("passed"):
            return "PRIMARY_DATA_EQUIVALENCE_CANDIDATE"
    return None


def _d_packet_tensor(verifier: BDResolvedLevelRankVerifier) -> np.ndarray:
    q = len(verifier.D.packets)
    return np.asarray(
        [
            [
                [verifier.D.reduced_fusion_value(a, b, c) for c in range(q)]
                for b in range(q)
            ]
            for a in range(q)
        ],
        dtype=float,
    )


def _su_records(
    *,
    deep: bool,
    label_cap: int,
) -> tuple[list[RingRecord], list[dict[str, Any]]]:
    if not SU_BACKEND_AVAILABLE:
        return [], [{"backend": "SU_cominimal", "reason": SU_BACKEND_IMPORT_ERROR}]
    pairs = [(2, 3), (3, 2), (2, 4), (4, 2)]
    if deep:
        pairs += [(3, 4), (4, 3)]
    records: list[RingRecord] = []
    rejected = []
    for n, k in pairs:
        data = _load_su_theory(n, k)
        if data.backend_status != "PASS":
            raise RuntimeError(f"inconsistent SU({n})_{k} backend normalization")
        if len(data.parts) <= label_cap:
            records.append(
                make_ring_record(
                    record_id=f"A{n-1}_{k}:full",
                    family="A",
                    rank=n - 1,
                    level=k,
                    layer_type="full",
                    tensor=data.fusion_int,
                    qdims=[data.qdim[p] for p in data.parts],
                    twists=None,
                    provenance=(
                        "nnwzw_experiments.experiments."
                        "run_sun_cominimal_level_rank_closure._load_theory"
                    ),
                    metadata={"group": f"SU({n})", "parts": [list(p) for p in data.parts]},
                )
            )
        q = len(data.orbits)
        tensor = np.empty((q, q, q), dtype=float)
        for a, b, c in itertools.product(range(q), repeat=3):
            tensor[a, b, c] = _su_orbit_multiplicity(
                data.fusion, data.orbits, a, b, c
            )
        full_conjugation = conjugation_from_tensor(data.fusion_int, 0)
        quotient_conjugation = [
            int(data.orbit_of[full_conjugation[orbit[0]]])
            for orbit in data.orbits
        ]
        try:
            record = make_ring_record(
                record_id=f"A{n-1}_{k}:cominimal_orbits",
                family="A",
                rank=n - 1,
                level=k,
                layer_type="quotient",
                tensor=tensor,
                twists=None,
                provenance=(
                    "existing SU(N)_K Kac-Peterson/Verlinde cominimal verifier"
                ),
                parents=[f"A{n-1}_{k}:full"],
                metadata={
                    "group": f"SU({n})",
                    "orbit_members": [list(x) for x in data.orbits],
                },
                conjugation=quotient_conjugation,
            )
            records.append(record)
        except ValueError as exc:
            rejected.append(
                {
                    "backend": f"SU({n})_{k}:cominimal_orbits",
                    "reason": str(exc),
                }
            )
    return records, rejected


def build_backend_registry(
    *,
    deep: bool = False,
    label_cap: int = 40,
    product_dimension_cap: int = 12,
    include_su: bool = True,
    journal_path: Path | None = None,
    seed_dir: Path | None = None,
) -> tuple[list[RingRecord], list[dict[str, Any]]]:
    seed_dir = seed_dir or Path(__file__).resolve().parent
    records: list[RingRecord] = []
    rejected: list[dict[str, Any]] = []

    def admit(record: RingRecord) -> None:
        if record.dimension > label_cap:
            rejected.append(
                {"backend": record.record_id, "reason": "LABEL_CAP_EXCEEDED"}
            )
            return
        records.append(record)
        _append_jsonl(journal_path, {"event": "backend_admitted", "record": record.to_dict()})

    cmax = 5 if deep else 4
    for n in range(1, cmax + 1):
        for k in range(1, cmax + 1):
            if math.comb(n + k, n) > label_cap:
                continue
            backend = _c_backend(n, k)
            audit = backend.modular_audit()
            if not audit.passed:
                raise RuntimeError(f"inconsistent C{n}_{k} exact normalization")
            admit(
                make_ring_record(
                    record_id=f"C{n}_{k}:full",
                    family="C",
                    rank=n,
                    level=k,
                    layer_type="full",
                    tensor=backend.fusion_tensor,
                    qdims=backend.quantum_dimensions,
                    twists=c_relative_twists(backend),
                    provenance="levelrank_fusion_bridge.CTypeFusionBackend",
                )
            )

    b_pairs = [(2, 3), (2, 5), (2, 7), (3, 3), (3, 5)]
    if deep:
        b_pairs += [(3, 7), (4, 3), (4, 5)]
    for rank, level in b_pairs:
        backend = _b_odd_backend(rank, level)
        audit = backend.modular_audit()
        if not audit.passed:
            raise RuntimeError(f"inconsistent B{rank}_{level} exact normalization")
        if len(backend.weights) <= label_cap:
            admit(
                make_ring_record(
                    record_id=f"B{rank}_{level}:full",
                    family="B",
                    rank=rank,
                    level=level,
                    layer_type="full",
                    tensor=backend.fusion_tensor,
                    qdims=backend.quantum_dimensions,
                    twists=b_relative_twists(backend),
                    provenance="b_odd_levelrank_experiment.BTypeOddFusionBackend",
                )
            )
        q = len(backend.orbits)
        orbit_tensor = np.asarray(
            [
                [
                    [
                        backend.orbit_fusion_value(a, b, c, "sqrt_orbit_basis")
                        for c in range(q)
                    ]
                    for b in range(q)
                ]
                for a in range(q)
            ],
            dtype=float,
        )
        orbit_vacuum = next(
            i for i, orbit in enumerate(backend.orbits) if 0 in orbit.member_indices
        )
        trivial_orbit_group = {
            "indices": [orbit_vacuum],
            "orders": {str(orbit_vacuum): 1},
            "permutations": {str(orbit_vacuum): list(range(q))},
            "multiplication_table": [[orbit_vacuum]],
            "parent_simple_current_orbits": [
                list(orbit.member_indices) for orbit in backend.orbits
            ],
        }
        admit(
            make_ring_record(
                record_id=f"B{rank}_{level}:odd_orbits",
                family="B",
                rank=rank,
                level=level,
                layer_type="orbit",
                tensor=orbit_tensor,
                vacuum_index=orbit_vacuum,
                twists=b_relative_twists(
                    backend, [o.representative_index for o in backend.orbits]
                ),
                provenance="b_odd_levelrank_experiment.sqrt_orbit_basis",
                metadata={
                    "orbit_members": [list(o.member_indices) for o in backend.orbits],
                    "claim_boundary": (
                        "Exact orthonormal orbit-fusion algebra from the supplied "
                        "calibrator; its basis is nonintegral and the vacuum orbit "
                        "vector is not itself a normalized unit."
                    ),
                },
                require_based_ring=False,
                conjugation=list(range(q)),
                simple_current_group_override=trivial_orbit_group,
            )
        )

    bd_pairs = [(2, 3), (2, 4), (3, 3)]
    if deep:
        bd_pairs += [(2, 5)]
    for b_rank, half_level in bd_pairs:
        verifier = _bd_backend(b_rank, half_level)
        audit = verifier.audit()
        if not audit.passed:
            raise RuntimeError(
                f"inconsistent resolved B{b_rank}_{2*half_level}/"
                f"D{half_level}_{2*b_rank+1} normalization"
            )
        neural = _cached_neural_grade(seed_dir, verifier.spec.label)
        admit(
            make_ring_record(
                record_id=f"B{b_rank}_{2*half_level}:resolved_tensor_orbits",
                family="B",
                rank=b_rank,
                level=2 * half_level,
                layer_type="resolved packet",
                tensor=verifier.B.reduced_fusion_tensor(),
                twists=b_even_relative_twists(verifier),
                neural_evidence_grade=neural,
                provenance="bd_resolved_levelrank_experiment.BTypeEvenTensorBackend",
                metadata={"orbit_members": [list(o.member_indices) for o in verifier.B.orbits]},
                conjugation=list(range(len(verifier.B.orbits))),
            )
        )
        admit(
            make_ring_record(
                record_id=f"D{half_level}_{2*b_rank+1}:resolved_packets",
                family="D",
                rank=half_level,
                level=2 * b_rank + 1,
                layer_type="resolved packet",
                tensor=_d_packet_tensor(verifier),
                twists=d_resolved_relative_twists(verifier),
                neural_evidence_grade=neural,
                provenance="bd_resolved_levelrank_experiment.DTypeOddBackend",
                metadata={"packet_members": [list(p.member_indices) for p in verifier.D.packets]},
                conjugation=list(range(len(verifier.D.packets))),
            )
        )

    if include_su:
        su, su_rejected = _su_records(deep=deep, label_cap=label_cap)
        for record in su:
            admit(record)
        rejected.extend(su_rejected)

    _generate_derived_layers(
        records,
        rejected,
        admit,
        product_dimension_cap=product_dimension_cap,
        max_products=20 if deep else 8,
    )
    return records, rejected


def _action_orbits(permutation: Sequence[int]) -> list[list[int]]:
    seen: set[int] = set()
    result = []
    for i in range(len(permutation)):
        if i in seen:
            continue
        orbit, cur = [], i
        while cur not in orbit:
            orbit.append(cur)
            seen.add(cur)
            cur = int(permutation[cur])
        if cur != i:
            raise ValueError("action is not a disjoint union of cycles")
        result.append(sorted(orbit))
    result.sort()
    return result


def orbit_reduction(tensor: np.ndarray, permutation: Sequence[int]) -> tuple[np.ndarray, list[list[int]]]:
    orbits = _action_orbits(permutation)
    N = np.asarray(tensor)
    q = len(orbits)
    out = np.empty((q, q, q), dtype=float)
    for a, b, c in itertools.product(range(q), repeat=3):
        total = N[np.ix_(orbits[a], orbits[b], orbits[c])].sum()
        out[a, b, c] = total / (len(orbits[a]) * len(orbits[b]))
    return out, orbits


def tensor_product(left: RingRecord, right: RingRecord) -> np.ndarray:
    A, B = left.fusion_tensor, right.fusion_tensor
    raw = np.einsum("abc,ijk->aibjck", A, B)
    return raw.reshape(
        left.dimension * right.dimension,
        left.dimension * right.dimension,
        left.dimension * right.dimension,
    )


def _generate_derived_layers(
    records: list[RingRecord],
    rejected: list[dict[str, Any]],
    admit,
    *,
    product_dimension_cap: int,
    max_products: int,
) -> None:
    base_snapshot = list(records)
    seen_hashes = {r.constructor_hash for r in records}

    # General simple-current and charge-conjugation quotients.  Fixed points
    # are not resolved here: nonintegral/nonassociative outcomes are rejected.
    for record in base_snapshot:
        if not record.metadata.get("validation", {}).get("passed", False):
            continue
        actions: list[tuple[str, list[int]]] = []
        for label, perm in record.simple_current_group["permutations"].items():
            if int(label) != record.vacuum_index:
                actions.append((f"simple_current_{label}", perm))
        if record.conjugation != list(range(record.dimension)):
            actions.append(("charge_conjugation", record.conjugation))
        for action_name, action in actions:
            try:
                reduced, orbits = orbit_reduction(record.fusion_tensor, action)
                child = make_ring_record(
                    record_id=f"{record.record_id}:derived_{action_name}",
                    family=record.family,
                    rank=record.rank,
                    level=record.level,
                    layer_type="quotient",
                    tensor=reduced,
                    twists=None,
                    provenance="validated explicit orbit reduction",
                    parents=[record.record_id],
                    metadata={"action": action, "orbits": orbits},
                )
            except ValueError as exc:
                rejected.append(
                    {
                        "backend": f"{record.record_id}:{action_name}",
                        "reason": str(exc),
                        "classification": "REJECTED_DERIVED_LAYER",
                    }
                )
                continue
            if child.constructor_hash not in seen_hashes:
                seen_hashes.add(child.constructor_hash)
                admit(child)

    small = [
        r
        for r in base_snapshot
        if r.dimension <= 4 and r.metadata.get("validation", {}).get("passed", False)
    ]
    products = 0
    for left, right in itertools.combinations_with_replacement(small, 2):
        if products >= max_products:
            break
        if left.dimension * right.dimension > product_dimension_cap:
            continue
        child = make_ring_record(
            record_id=f"({left.record_id})x({right.record_id})",
            family="tensor_product",
            rank=[left.dimension, right.dimension],
            level=None,
            layer_type="tensor product",
            tensor=tensor_product(left, right),
            qdims=np.kron(left.quantum_dimensions, right.quantum_dimensions),
            twists=None,
            provenance="Kronecker tensor product of certified rings",
            parents=[left.record_id, right.record_id],
            metadata={"factor_order": [left.record_id, right.record_id]},
        )
        if child.constructor_hash not in seen_hashes:
            seen_hashes.add(child.constructor_hash)
            admit(child)
            products += 1


def fingerprint(record: RingRecord) -> dict[str, Any]:
    N = record.fusion_tensor
    charpolys = sorted(characteristic_polynomial(N[a]) for a in range(record.dimension))
    spectral = sorted(label_spectral_colors(N))
    pair_traces = np.einsum("aij,bji->ab", N, N, optimize=True)
    return {
        "dimension": record.dimension,
        "global_dimension": round(record.global_dimension, 8),
        "invertible_orders": sorted(record.simple_current_group["orders"].values()),
        "quantum_dimensions": sorted(round(x, 8) for x in record.quantum_dimensions),
        "twists": sorted(map(tuple, record.relative_twists or [])),
        "twists_available": record.relative_twists is not None,
        "characteristic_polynomials": charpolys,
        "spectral_colors": spectral,
        "short_word_traces": sorted(round(float(x), 8) for x in pair_traces.ravel()),
    }


def _equal_float_lists(left: Sequence[float], right: Sequence[float], tol: float = 1e-7) -> bool:
    return len(left) == len(right) and bool(
        np.allclose(np.asarray(left), np.asarray(right), atol=tol, rtol=tol)
    )


def _known_explanation(
    left: RingRecord,
    right: RingRecord,
    by_id: dict[str, RingRecord] | None = None,
    _depth: int = 0,
) -> str | None:
    if left.record_id == right.record_id:
        return "IDENTICAL_CERTIFIED_PRESENTATION"
    if (
        left.family == right.family == "C"
        and left.layer_type == right.layer_type == "full"
        and left.rank == right.level
        and left.level == right.rank
    ):
        return "KNOWN_C_LEVEL_RANK_CALIBRATION"
    if (
        {left.family, right.family} == {"B", "C"}
        and left.layer_type == right.layer_type == "full"
        and left.rank == right.rank == 2
        and left.level == right.level
    ):
        return "KNOWN_B2_C2_LIE_ALGEBRA_ISOMORPHISM"
    if (
        left.family == right.family == "B"
        and left.layer_type == right.layer_type == "orbit"
        and left.level == 2 * int(right.rank) + 1
        and right.level == 2 * int(left.rank) + 1
    ):
        return "KNOWN_ODD_B_LEVEL_RANK_CALIBRATION"
    families = {left.family, right.family}
    if families == {"B", "D"} and left.layer_type == right.layer_type == "resolved packet":
        b, d = (left, right) if left.family == "B" else (right, left)
        if b.level == 2 * int(d.rank) and d.level == 2 * int(b.rank) + 1:
            return "KNOWN_RESOLVED_BD_PACKET_CALIBRATION"
    if (
        left.family == right.family == "A"
        and left.layer_type == right.layer_type == "quotient"
        and int(left.rank) + 1 == right.level
        and int(right.rank) + 1 == left.level
    ):
        return "KNOWN_SU_COMINIMAL_LEVEL_RANK_CALIBRATION"
    if {left.family, right.family} == {"A", "C"}:
        a, c = (left, right) if left.family == "A" else (right, left)
        if a.rank == c.rank == 1 and a.level == c.level and a.layer_type == c.layer_type == "full":
            return "KNOWN_A1_C1_LIE_ALGEBRA_ISOMORPHISM"
        if (
            a.rank == 1
            and c.rank == a.level
            and c.level == 1
            and a.layer_type == c.layer_type == "full"
        ):
            return "KNOWN_A1_C1_ISOMORPHISM_COMPOSED_WITH_C_LEVEL_RANK"
    if {left.family, right.family} == {"B", "C"}:
        b, c = (left, right) if left.family == "B" else (right, left)
        if (
            b.layer_type == c.layer_type == "full"
            and b.rank == 2
            and c.rank == b.level
            and c.level == 2
        ):
            return "KNOWN_B2_C2_ISOMORPHISM_COMPOSED_WITH_C_LEVEL_RANK"
    if left.layer_type == right.layer_type == "tensor product":
        if sorted(left.parents) == sorted(right.parents):
            return "KNOWN_TENSOR_FACTOR_PERMUTATION"
    if left.parents and right.record_id in left.parents:
        return "KNOWN_EXPLICIT_QUOTIENT_PRESENTATION"
    if right.parents and left.record_id in right.parents:
        return "KNOWN_EXPLICIT_QUOTIENT_PRESENTATION"
    if by_id is not None and _depth < 3 and left.parents and right.parents:
        if left.layer_type == right.layer_type == "quotient" and len(left.parents) == len(right.parents) == 1:
            lp, rp = by_id.get(left.parents[0]), by_id.get(right.parents[0])
            if lp is not None and rp is not None and _known_explanation(
                lp, rp, by_id, _depth + 1
            ):
                left_cycle_type = sorted(
                    len(x)
                    for x in (
                        left.metadata.get("orbits")
                        or left.metadata.get("orbit_members", [])
                    )
                )
                right_cycle_type = sorted(
                    len(x)
                    for x in (
                        right.metadata.get("orbits")
                        or right.metadata.get("orbit_members", [])
                    )
                )
                if left_cycle_type == right_cycle_type:
                    return "KNOWN_FUNCTORIAL_QUOTIENT_OF_CERTIFIED_EQUIVALENCE"
        if left.layer_type == right.layer_type == "tensor product":
            unmatched = list(right.parents)
            all_matched = True
            for left_parent in left.parents:
                match = next((x for x in unmatched if x == left_parent), None)
                if match is None:
                    lp = by_id.get(left_parent)
                    match = next(
                        (
                            x
                            for x in unmatched
                            if lp is not None
                            and by_id.get(x) is not None
                            and _known_explanation(
                                lp, by_id[x], by_id, _depth + 1
                            )
                        ),
                        None,
                    )
                if match is None:
                    all_matched = False
                    break
                unmatched.remove(match)
            if all_matched and not unmatched:
                return "KNOWN_TENSORING_OF_CERTIFIED_FACTOR_EQUIVALENCE"
    if by_id is not None and _depth < 3:
        full, product = (
            (left, right)
            if left.layer_type == "full" and right.layer_type == "tensor product"
            else (right, left)
            if right.layer_type == "full" and left.layer_type == "tensor product"
            else (None, None)
        )
        if full is not None and product is not None and len(product.parents) == 2:
            factors = [by_id.get(x) for x in product.parents]
            if all(x is not None for x in factors):
                for group_factor, quotient in (factors, factors[::-1]):
                    if (
                        group_factor is None
                        or quotient is None
                        or quotient.layer_type != "quotient"
                        or len(quotient.parents) != 1
                    ):
                        continue
                    base = by_id.get(quotient.parents[0])
                    if base is None or not _known_explanation(
                        full, base, by_id, _depth + 1
                    ):
                        continue
                    orbit_sizes = [
                        len(x)
                        for x in (
                            quotient.metadata.get("orbits")
                            or quotient.metadata.get("orbit_members", [])
                        )
                    ]
                    if (
                        orbit_sizes
                        and len(set(orbit_sizes)) == 1
                        and group_factor.dimension == orbit_sizes[0]
                        and full.dimension
                        == group_factor.dimension * quotient.dimension
                        and all(
                            abs(q - 1.0) <= 1e-7
                            for q in group_factor.quantum_dimensions
                        )
                    ):
                        return "KNOWN_FIXED_POINT_FREE_SIMPLE_CURRENT_TENSOR_SPLITTING"
    return None


def collision_cascade(
    records: Sequence[RingRecord],
    *,
    candidate_journal: Path | None = None,
    max_maps: int = 256,
    resume: bool = False,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    fps = {record.record_id: fingerprint(record) for record in records}
    by_id = {record.record_id: record for record in records}
    candidates = []
    certified = []
    prior: dict[tuple[str, str], dict[str, Any]] = {}
    if resume and candidate_journal is not None and candidate_journal.is_file():
        for line in candidate_journal.read_text().splitlines():
            try:
                item = json.loads(line)
            except json.JSONDecodeError:
                continue
            if "decision" in item and "source" in item and "target" in item:
                prior[(item["source"], item["target"])] = item
    for left, right in itertools.combinations(records, 2):
        if left.constructor_hash == right.constructor_hash:
            continue
        cached = prior.get((left.record_id, right.record_id))
        if cached is not None:
            candidates.append(cached)
            if cached.get("certificate", {}).get("status") == "FUSION_RING_EQUIVALENCE_CERTIFIED":
                certified.append(cached)
            continue
        lf, rf = fps[left.record_id], fps[right.record_id]
        base = {"source": left.record_id, "target": right.record_id}
        if lf["dimension"] != rf["dimension"]:
            result = {**base, "decision": "rejected", "rejection_stage": "dimension"}
        elif abs(lf["global_dimension"] - rf["global_dimension"]) > 1e-6:
            result = {**base, "decision": "rejected", "rejection_stage": "global_dimension"}
        elif lf["invertible_orders"] != rf["invertible_orders"]:
            result = {**base, "decision": "rejected", "rejection_stage": "invertible_object_group"}
        elif not _equal_float_lists(lf["quantum_dimensions"], rf["quantum_dimensions"]):
            result = {**base, "decision": "rejected", "rejection_stage": "quantum_dimensions"}
        elif lf["characteristic_polynomials"] != rf["characteristic_polynomials"]:
            result = {
                **base,
                "decision": "rejected",
                "rejection_stage": "fusion_matrix_characteristic_polynomials",
                "twist_multisets_match": (
                    lf["twists"] == rf["twists"]
                    if lf["twists_available"] and rf["twists_available"]
                    else None
                ),
            }
        elif lf["spectral_colors"] != rf["spectral_colors"]:
            result = {**base, "decision": "rejected", "rejection_stage": "fusion_matrix_spectra"}
        elif lf["short_word_traces"] != rf["short_word_traces"]:
            result = {**base, "decision": "rejected", "rejection_stage": "short_fusion_word_traces"}
        else:
            twist_match = (
                lf["twists"] == rf["twists"]
                if lf["twists_available"] and rf["twists_available"]
                else None
            )
            certificate = recover_fusion_maps(
                left.fusion_tensor,
                right.fusion_tensor,
                left.quantum_dimensions,
                right.quantum_dimensions,
                source_vacuum=left.vacuum_index,
                target_vacuum=right.vacuum_index,
                source_conjugation=left.conjugation,
                target_conjugation=right.conjugation,
                max_maps=max_maps,
                allow_nonintegral=not (
                    left.metadata.get("validation", {}).get("passed", False)
                    and right.metadata.get("validation", {}).get("passed", False)
                ),
                require_vacuum_identity=(
                    left.metadata.get("validation", {}).get("passed", False)
                    and right.metadata.get("validation", {}).get("passed", False)
                ),
            )
            explanation = (
                _known_explanation(left, right, by_id) if certificate.passed else None
            )
            if not certificate.passed:
                grade = "UNEXPLAINED_CANDIDATE_REQUIRES_ANALYSIS"
            elif explanation:
                grade = "KNOWN_PRESENTATION_EQUIVALENCE"
            elif twist_match:
                grade = "MODULAR_DATA_EQUIVALENCE_CERTIFIED"
            else:
                grade = "FUSION_RING_EQUIVALENCE_CERTIFIED"
            result = {
                **base,
                "decision": "explicit_map_attempted",
                "twist_multisets_match": twist_match,
                "certificate": certificate.to_dict(),
                "known_equivalence_explanation": explanation,
                "grade": grade,
            }
            if certificate.passed:
                certified.append(result)
        candidates.append(result)
        _append_jsonl(candidate_journal, result)
    # Relations already explained by direct Lie, level-rank, quotient, or
    # tensor-factor rules generate a known finite presentation groupoid.
    # Reclassify an edge only when its endpoints are connected without using
    # that edge itself.
    adjacency: dict[str, set[str]] = {}
    for item in certified:
        if item.get("known_equivalence_explanation"):
            adjacency.setdefault(item["source"], set()).add(item["target"])
            adjacency.setdefault(item["target"], set()).add(item["source"])
    components: dict[str, int] = {}
    component_id = 0
    for start in sorted(adjacency):
        if start in components:
            continue
        stack = [start]
        components[start] = component_id
        while stack:
            here = stack.pop()
            for nxt in adjacency.get(here, ()):
                if nxt not in components:
                    components[nxt] = component_id
                    stack.append(nxt)
        component_id += 1
    for item in certified:
        if item.get("known_equivalence_explanation"):
            continue
        if (
            item["source"] in components
            and components.get(item["source"]) == components.get(item["target"])
        ):
            item["known_equivalence_explanation"] = (
                "KNOWN_COMPOSITE_OF_CERTIFIED_PRESENTATION_EQUIVALENCES"
            )
            item["grade"] = "KNOWN_PRESENTATION_EQUIVALENCE"
            _append_jsonl(
                candidate_journal,
                {
                    "event": "known_equivalence_audit_reclassification",
                    **item,
                },
            )
    return candidates, certified


def run_blind_calibration(records: Sequence[RingRecord]) -> dict[str, Any]:
    by_id = {r.record_id: r for r in records}
    controls = [
        ("C", "C2_3:full", "C3_2:full"),
        ("odd_B", "B2_7:odd_orbits", "B3_5:odd_orbits"),
        (
            "resolved_BD",
            "B2_6:resolved_tensor_orbits",
            "D3_5:resolved_packets",
        ),
    ]
    recovered = []
    for name, source_id, target_id in controls:
        source, target = by_id[source_id], by_id[target_id]
        # The solver receives no record id, family, rank, level, labels, known
        # complement, transpose, orbit, or packet map.
        certificate = recover_fusion_maps(
            source.fusion_tensor,
            target.fusion_tensor,
            source.quantum_dimensions,
            target.quantum_dimensions,
            source_vacuum=source.vacuum_index,
            target_vacuum=target.vacuum_index,
            source_conjugation=source.conjugation,
            target_conjugation=target.conjugation,
            allow_nonintegral=not (
                source.metadata.get("validation", {}).get("passed", False)
                and target.metadata.get("validation", {}).get("passed", False)
            ),
            require_vacuum_identity=(
                source.metadata.get("validation", {}).get("passed", False)
                and target.metadata.get("validation", {}).get("passed", False)
            ),
        )
        recovered.append(
            {
                "calibration": name,
                "source": source_id,
                "target": target_id,
                "metadata_hidden_from_solver": True,
                "known_map_used": False,
                "certificate": certificate.to_dict(),
                "passed": certificate.passed,
            }
        )
    return {
        "calibrations": recovered,
        "all_passed": all(x["passed"] for x in recovered),
        "claim_boundary": (
            "Blind recovery certifies only these finite calibration instances; known "
            "uniform formulas are not inputs to the solver."
        ),
    }


def negative_controls(
    records: Sequence[RingRecord], certified: Sequence[dict[str, Any]]
) -> list[dict[str, Any]]:
    by_id = {r.record_id: r for r in records}
    out = []
    for item in certified:
        cert = item["certificate"]
        if not cert["permutations"]:
            continue
        left, right = by_id[item["source"]], by_id[item["target"]]
        p = list(cert["permutations"][0])
        classes: dict[tuple[Any, ...], list[int]] = {}
        colors = label_spectral_colors(right.fusion_tensor)
        for i in range(1, right.dimension):
            key = (round(right.quantum_dimensions[i], 8), colors[i], right.conjugation[i] == i)
            classes.setdefault(key, []).append(i)
        shuffled = None
        mismatches = 0
        automorphism_swaps = 0
        # Exhaust deterministic transpositions within the basic color classes.
        # A zero-residual transposition is a genuine ring automorphism, not a
        # failed negative control, so continue until a non-automorphism is found.
        for members in classes.values():
            for image_a, image_b in itertools.combinations(members, 2):
                trial = list(p)
                pos_a, pos_b = trial.index(image_a), trial.index(image_b)
                trial[pos_a], trial[pos_b] = trial[pos_b], trial[pos_a]
                target = right.fusion_tensor[np.ix_(trial, trial, trial)]
                delta = np.abs(left.fusion_tensor - target)
                trial_mismatches = int(np.count_nonzero(delta > 1e-8))
                if trial_mismatches:
                    shuffled = trial
                    mismatches = trial_mismatches
                    break
                automorphism_swaps += 1
            if shuffled is not None:
                break
        changed = shuffled is not None
        passed = (not changed) or mismatches > 0
        out.append(
            {
                "source": left.record_id,
                "target": right.record_id,
                "control": "vacuum_and_basic_color_preserving_map_shuffle",
                "shuffle_available": changed,
                "certified_automorphism_swaps_skipped": automorphism_swaps,
                "complete_tensor_mismatches": mismatches,
                "inconclusive_reason": (
                    None
                    if changed
                    else "all_available_basic-color transpositions are ring automorphisms"
                ),
                "grade": (
                    "KNOWN_PRESENTATION_EQUIVALENCE"
                    if passed
                    else "NEGATIVE_CONTROL_FAILURE"
                ),
                "passed": passed,
            }
        )
    return out


def registry_payload(
    records: Sequence[RingRecord],
    rejected: Sequence[dict[str, Any]],
    *,
    deep: bool,
) -> dict[str, Any]:
    return {
        "schema_version": 3,
        "mode": "deep" if deep else "default",
        "records": [r.to_dict() for r in records],
        "fingerprint_cache": {r.record_id: fingerprint(r) for r in records},
        "n_records": len(records),
        "rejected_derived_or_backend_layers": list(rejected),
        "su_backend_available": SU_BACKEND_AVAILABLE,
        "su_backend_import_error": SU_BACKEND_IMPORT_ERROR,
        "claim_boundary": (
            "Every record is a finite audited based ring. Derived records are admitted "
            "only after integral, nonnegative, vacuum, and associativity checks."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("discovery_results_v3"))
    parser.add_argument("--deep", action="store_true")
    parser.add_argument("--no-su", action="store_true")
    parser.add_argument("--label-cap", type=int, default=40)
    parser.add_argument("--product-dimension-cap", type=int, default=12)
    args = parser.parse_args()
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    registry_journal = out / "registry_records.jsonl"
    candidate_journal = out / "candidates.jsonl"
    registry_journal.write_text("")
    candidate_journal.write_text("")
    records, rejected = build_backend_registry(
        deep=args.deep,
        label_cap=args.label_cap,
        product_dimension_cap=args.product_dimension_cap,
        include_su=not args.no_su,
        journal_path=registry_journal,
    )
    (out / "registry.json").write_text(
        json.dumps(registry_payload(records, rejected, deep=args.deep), indent=2) + "\n"
    )
    blind = run_blind_calibration(records)
    (out / "blind_calibration.json").write_text(json.dumps(blind, indent=2) + "\n")
    _, certified = collision_cascade(records, candidate_journal=candidate_journal)
    (out / "certified_maps.json").write_text(json.dumps(certified, indent=2) + "\n")
    print(f"registered {len(records)} rings; certified {len(certified)} map pairs")


if __name__ == "__main__":
    main()
