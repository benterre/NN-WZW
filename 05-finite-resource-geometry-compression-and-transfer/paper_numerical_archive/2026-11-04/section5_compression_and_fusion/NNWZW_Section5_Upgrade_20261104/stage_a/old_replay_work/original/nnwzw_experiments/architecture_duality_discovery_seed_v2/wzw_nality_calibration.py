#!/usr/bin/env python3
"""Known n-ality calibration for the architecture-duality discovery engine.

The first coherent three-node test is

    (B_2)_3  --Lie algebra isomorphism-->  (C_2)_3
       |                                      |
       +------------ composition ------------+--level-rank--> (C_3)_2.

B_2 and C_2 are the same finite Lie algebra with the long/short Dynkin nodes
exchanged.  The second edge is the C-type level-rank map, vacuum-normalized by
the dual order-two simple current.  The experiment verifies complete fusion
preservation on every edge and coherence of map composition.

This is a calibration n-ality, not a new duality claim.
"""

from __future__ import annotations

import dataclasses
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from b_odd_levelrank_experiment import BTypeOddFusionBackend
from levelrank_fusion_bridge import CTypeFusionBackend, CTypeLevelRankVerifier


@dataclass
class MapAudit:
    source: str
    target: str
    bijective: bool
    vacuum_preserved: bool
    qdim_residual: float
    fusion_mismatches: int
    fusion_max_residual: int
    passed: bool


@dataclass
class NalityAudit:
    nodes: tuple[str, str, str]
    b2_to_c2: MapAudit
    c2_to_c3: MapAudit
    b2_to_c3_composite: MapAudit
    inverse_cycle_identity: bool
    composition_coherent: bool
    wrong_unswapped_b2_c2_mismatches: int
    raw_c_complement_mismatches: int
    shuffled_composite_mismatches: int
    passed: bool
    status: str

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


def fusion_mismatch_count(
    source: np.ndarray, target: np.ndarray, mapping: Sequence[int]
) -> tuple[int, int]:
    p = source.shape[0]
    mismatches = 0
    residual = 0
    for a in range(p):
        for b in range(p):
            for c in range(p):
                d = int(source[a, b, c] - target[mapping[a], mapping[b], mapping[c]])
                if d:
                    mismatches += 1
                    residual = max(residual, abs(d))
    return mismatches, residual


def audit_map(source_name, target_name, source_backend, target_backend, mapping):
    mismatches, residual = fusion_mismatch_count(
        source_backend.fusion_tensor, target_backend.fusion_tensor, mapping
    )
    qdim = float(
        np.max(
            np.abs(
                source_backend.quantum_dimensions
                - target_backend.quantum_dimensions[np.asarray(mapping)]
            )
        )
    )
    bijective = len(mapping) == len(target_backend.weights) and len(set(mapping)) == len(mapping)
    vacuum = mapping[0] == 0
    return MapAudit(
        source=source_name,
        target=target_name,
        bijective=bijective,
        vacuum_preserved=vacuum,
        qdim_residual=qdim,
        fusion_mismatches=mismatches,
        fusion_max_residual=residual,
        passed=bijective and vacuum and qdim < 1e-9 and mismatches == 0,
    )


def c_levelrank_map(source: CTypeFusionBackend, dual: CTypeFusionBackend) -> tuple[list[int], list[int]]:
    raw = CTypeLevelRankVerifier._raw_complement_map(source, dual)
    theta = CTypeLevelRankVerifier._vacuum_normalized_map(source, dual, raw)
    return raw, theta


def run_nality_calibration() -> NalityAudit:
    b23 = BTypeOddFusionBackend(2, 3)
    c23 = CTypeFusionBackend(2, 3)
    c32 = CTypeFusionBackend(3, 2)

    # B2=C2 exchanges the long and short Dynkin nodes.
    b_to_c = [c23.index_by_dynkin[tuple(reversed(w.dynkin))] for w in b23.weights]
    b_to_c_audit = audit_map("B2_3", "C2_3", b23, c23, b_to_c)

    raw_c, c_to_dual = c_levelrank_map(c23, c32)
    c_to_dual_audit = audit_map("C2_3", "C3_2", c23, c32, c_to_dual)

    composite = [c_to_dual[b_to_c[i]] for i in range(len(b_to_c))]
    composite_audit = audit_map("B2_3", "C3_2", b23, c32, composite)

    inv_b_to_c = np.argsort(np.asarray(b_to_c)).tolist()
    inv_c_to_dual = np.argsort(np.asarray(c_to_dual)).tolist()
    cycle_identity = all(
        inv_b_to_c[inv_c_to_dual[composite[i]]] == i for i in range(len(composite))
    )
    composition_coherent = all(composite[i] == c_to_dual[b_to_c[i]] for i in range(len(composite)))

    unswapped = [c23.index_by_dynkin[w.dynkin] for w in b23.weights]
    wrong_unswapped, _ = fusion_mismatch_count(
        b23.fusion_tensor, c23.fusion_tensor, unswapped
    )
    raw_mismatches, _ = fusion_mismatch_count(
        c23.fusion_tensor, c32.fusion_tensor, raw_c
    )
    shuffled = list(composite)
    shuffled[1], shuffled[2] = shuffled[2], shuffled[1]
    shuffled_mismatches, _ = fusion_mismatch_count(
        b23.fusion_tensor, c32.fusion_tensor, shuffled
    )

    passed = (
        b_to_c_audit.passed
        and c_to_dual_audit.passed
        and composite_audit.passed
        and cycle_identity
        and composition_coherent
        and wrong_unswapped > 0
        and raw_mismatches > 0
        and shuffled_mismatches > 0
    )
    return NalityAudit(
        nodes=("B2_3", "C2_3", "C3_2"),
        b2_to_c2=b_to_c_audit,
        c2_to_c3=c_to_dual_audit,
        b2_to_c3_composite=composite_audit,
        inverse_cycle_identity=cycle_identity,
        composition_coherent=composition_coherent,
        wrong_unswapped_b2_c2_mismatches=wrong_unswapped,
        raw_c_complement_mismatches=raw_mismatches,
        shuffled_composite_mismatches=shuffled_mismatches,
        passed=passed,
        status=(
            "KNOWN_WZW_NALITY_CALIBRATION_CERTIFIED"
            if passed
            else "KNOWN_WZW_NALITY_CALIBRATION_FAILED"
        ),
    )


def main() -> None:
    audit = run_nality_calibration()
    path = Path("wzw_nality_calibration.json")
    path.write_text(json.dumps(audit.to_dict(), indent=2) + "\n")
    print(" -> ".join(audit.nodes))
    print(f"B2->C2 mismatches: {audit.b2_to_c2.fusion_mismatches}")
    print(f"C2->C3 mismatches: {audit.c2_to_c3.fusion_mismatches}")
    print(f"B2->C3 mismatches: {audit.b2_to_c3_composite.fusion_mismatches}")
    print(f"coherent: {audit.composition_coherent}")
    print(f"cycle identity: {audit.inverse_cycle_identity}")
    print(f"negative controls: {audit.wrong_unswapped_b2_c2_mismatches}, "
          f"{audit.raw_c_complement_mismatches}, {audit.shuffled_composite_mismatches}")
    print(f"status: {audit.status}")


if __name__ == "__main__":
    main()
