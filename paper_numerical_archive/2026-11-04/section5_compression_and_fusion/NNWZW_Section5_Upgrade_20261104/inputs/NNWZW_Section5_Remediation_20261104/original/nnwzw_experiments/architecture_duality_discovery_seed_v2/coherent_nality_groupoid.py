#!/usr/bin/env python3
"""Finite groupoid and coherence audits for certified fusion-ring maps."""

from __future__ import annotations

import itertools
from dataclasses import asdict, dataclass
from typing import Any, Iterable, Sequence

import numpy as np

from explicit_fusion_map_solver import is_fusion_automorphism


def inverse_permutation(permutation: Sequence[int]) -> list[int]:
    p = np.asarray(permutation, dtype=int)
    if sorted(p.tolist()) != list(range(len(p))):
        raise ValueError("not a permutation")
    return np.argsort(p).astype(int).tolist()


def compose(first: Sequence[int], second: Sequence[int]) -> list[int]:
    """Return ``second o first``."""
    if len(first) != len(second):
        raise ValueError("permutations have different dimensions")
    return [int(second[int(first[i])]) for i in range(len(first))]


@dataclass(frozen=True)
class CertifiedEdge:
    source: str
    target: str
    permutation: list[int]
    maximum_tensor_residual: int = 0
    status: str = "FUSION_RING_EQUIVALENCE_CERTIFIED"

    @property
    def passed(self) -> bool:
        return (
            self.status == "FUSION_RING_EQUIVALENCE_CERTIFIED"
            and self.maximum_tensor_residual == 0
        )


def _oriented_edges(edges: Iterable[CertifiedEdge]) -> dict[tuple[str, str], list[int]]:
    out: dict[tuple[str, str], list[int]] = {}
    for edge in edges:
        if not edge.passed:
            continue
        out[(edge.source, edge.target)] = list(edge.permutation)
        out[(edge.target, edge.source)] = inverse_permutation(edge.permutation)
    return out


def _components(nodes: Iterable[str], maps: dict[tuple[str, str], list[int]]) -> list[list[str]]:
    adjacency = {n: set() for n in nodes}
    for a, b in maps:
        adjacency.setdefault(a, set()).add(b)
        adjacency.setdefault(b, set()).add(a)
    seen: set[str] = set()
    result = []
    for start in sorted(adjacency):
        if start in seen:
            continue
        stack = [start]
        component = []
        seen.add(start)
        while stack:
            here = stack.pop()
            component.append(here)
            for nxt in sorted(adjacency[here]):
                if nxt not in seen:
                    seen.add(nxt)
                    stack.append(nxt)
        result.append(sorted(component))
    return result


def audit_coherent_groupoid(
    tensors: dict[str, np.ndarray],
    edges: Iterable[CertifiedEdge],
    *,
    vacuum_indices: dict[str, int] | None = None,
) -> dict[str, Any]:
    """Audit strict and destination-automorphism-twisted triangle coherence."""
    edge_list = list(edges)
    maps = _oriented_edges(edge_list)
    vacua = vacuum_indices or {name: 0 for name in tensors}
    components = []
    for nodes in _components(tensors, maps):
        if len(nodes) < 3:
            continue
        triangles = []
        complete = True
        for i, j, k in itertools.permutations(nodes, 3):
            if not all(key in maps for key in ((i, j), (j, k), (i, k))):
                complete = False
                continue
            composite = compose(maps[(i, j)], maps[(j, k)])
            direct = maps[(i, k)]
            strict = composite == direct
            # composite = destination_auto o direct
            auto = [-1] * len(direct)
            for source_label, direct_image in enumerate(direct):
                auto[direct_image] = composite[source_label]
            twisted = is_fusion_automorphism(tensors[k], auto, vacua.get(k, 0))
            triangles.append(
                {
                    "source": i,
                    "via": j,
                    "destination": k,
                    "strict_coherence": strict,
                    "automorphism_twisted_coherence": twisted,
                    "destination_automorphism": auto if twisted else None,
                }
            )
        strict_all = bool(triangles) and complete and all(
            x["strict_coherence"] for x in triangles
        )
        twisted_all = bool(triangles) and complete and all(
            x["automorphism_twisted_coherence"] for x in triangles
        )
        components.append(
            {
                "nodes": nodes,
                "n_nodes": len(nodes),
                "complete_map_graph": complete,
                "triangles": triangles,
                "strict_coherence": strict_all,
                "automorphism_twisted_coherence": twisted_all,
                "grade": (
                    "COHERENT_NALITY_CERTIFIED"
                    if twisted_all
                    else "UNEXPLAINED_CANDIDATE_REQUIRES_ANALYSIS"
                ),
            }
        )
    return {
        "components": components,
        "n_components_size_at_least_three": len(components),
        "all_components_coherent": all(
            c["automorphism_twisted_coherence"] for c in components
        ),
        "claim_boundary": (
            "Coherence is certified only for the finite nodes and complete fusion maps "
            "listed here; it is not a uniform n-ality theorem."
        ),
    }


def edges_from_certificates(records: Iterable[dict[str, Any]]) -> list[CertifiedEdge]:
    edges = []
    for record in records:
        cert = record.get("certificate", record)
        permutations = cert.get("permutations", [])
        if not permutations:
            continue
        edges.append(
            CertifiedEdge(
                source=record["source"],
                target=record["target"],
                permutation=list(permutations[0]),
                maximum_tensor_residual=int(cert.get("maximum_tensor_residual", 0)),
                status=cert.get("status", ""),
            )
        )
    return edges


__all__ = [
    "CertifiedEdge",
    "audit_coherent_groupoid",
    "compose",
    "edges_from_certificates",
    "inverse_permutation",
]
