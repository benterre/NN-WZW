#!/usr/bin/env python3
"""Expanded fusion-ring collision scan including resolved B/D sectors.

This scanner is deliberately conservative.  It uses permutation-invariant
fusion-matrix fingerprints to propose candidate equivalences, and records a
relative-twist multiset as a secondary discriminator.  A collision is not a
claim until an explicit map and complete tensor comparison pass.

The new calibration layer includes the resolved correspondence

    (B_k)_{2n} tensor-orbit fusion  <->  (D_n)_{2k+1} resolved packets.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from architecture_duality_fingerprint_scan import fusion_spectral_payload, payload_hash
from b_odd_levelrank_experiment import BTypeOddFusionBackend
from bd_resolved_levelrank_experiment import BDResolvedLevelRankVerifier
from levelrank_fusion_bridge import CTypeFusionBackend


@dataclass
class Record:
    label: str
    layer: str
    dimension: int
    fusion_hash: str
    relative_twist_hash: str
    relative_twists: list[tuple[float, float]]


def _hash(payload: Any) -> str:
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()[:20]


def _canonical_complex(z: complex, digits: int = 8) -> tuple[float, float]:
    x, y = round(float(np.real(z)), digits), round(float(np.imag(z)), digits)
    if abs(x) < 10 ** (-digits):
        x = 0.0
    if abs(y) < 10 ** (-digits):
        y = 0.0
    return x, y


def _twists_from_h(weights: list[float]) -> list[tuple[float, float]]:
    return sorted(_canonical_complex(np.exp(2j * np.pi * h)) for h in weights)


def c_relative_twists(backend: CTypeFusionBackend, indices: list[int] | None = None) -> list[tuple[float, float]]:
    if indices is None:
        indices = list(range(len(backend.weights)))
    rho = np.arange(backend.rank, 0, -1, dtype=float)
    L = backend.rank + backend.level + 1
    hs = []
    for i in indices:
        ell = np.asarray(backend.weights[i].shifted_set, dtype=float)
        hs.append(float((ell @ ell - rho @ rho) / (4.0 * L)))
    return _twists_from_h(hs)


def b_relative_twists(backend: BTypeOddFusionBackend, indices: list[int] | None = None) -> list[tuple[float, float]]:
    if indices is None:
        indices = list(range(len(backend.weights)))
    rho = np.asarray([backend.rank - i - 0.5 for i in range(backend.rank)], dtype=float)
    L = backend.level + 2 * backend.rank - 1
    hs = []
    for i in indices:
        ell = np.asarray(backend.weights[i].ell_shifted, dtype=float)
        hs.append(float((ell @ ell - rho @ rho) / (2.0 * L)))
    return _twists_from_h(hs)


def b_even_relative_twists(verifier: BDResolvedLevelRankVerifier) -> list[tuple[float, float]]:
    return _twists_from_h([verifier.B.conformal_weight(o.representative_index) for o in verifier.B.orbits])


def d_resolved_relative_twists(verifier: BDResolvedLevelRankVerifier) -> list[tuple[float, float]]:
    return _twists_from_h([
        verifier.D.conformal_weight(verifier.D.orbits[p.representative_orbit_index].representative_index)
        for p in verifier.D.packets
    ])

def make_record(label: str, layer: str, tensor: np.ndarray, twists: list[tuple[float, float]]) -> Record:
    fusion_payload = fusion_spectral_payload(tensor)
    return Record(label, layer, int(tensor.shape[0]), payload_hash(fusion_payload), _hash(twists), twists)


def b_odd_orbit_tensor(backend: BTypeOddFusionBackend) -> np.ndarray:
    q = len(backend.orbits)
    out = np.empty((q, q, q), dtype=float)
    for a, b, c in itertools.product(range(q), repeat=3):
        out[a, b, c] = backend.orbit_fusion_value(a, b, c, "sqrt_orbit_basis")
    return out


def run_scan() -> dict[str, Any]:
    records: list[Record] = []

    # C full rings, bounded by label count to keep the exact scan compact.
    for n in range(1, 6):
        for k in range(1, 6):
            if math.comb(n + k, n) > 120:
                continue
            C = CTypeFusionBackend(n, k)
            twists = c_relative_twists(C)
            records.append(make_record(f"C{n}_{k}:full", "full_fusion", C.fusion_tensor, twists))

    # Full B2 rings recover the B2=C2 calibration; odd orbit rings recover B level-rank.
    for r, levels in ((2, (3, 5, 7)), (3, (3, 5, 7))):
        for level in levels:
            B = BTypeOddFusionBackend(r, level)
            full_twists = b_relative_twists(B)
            records.append(make_record(f"B{r}_{level}:full", "full_fusion", B.fusion_tensor, full_twists))
            orbit_indices = [o.representative_index for o in B.orbits]
            orbit_twists = b_relative_twists(B, orbit_indices)
            records.append(make_record(f"B{r}_{level}:orbit", "odd_B_orbit_fusion", b_odd_orbit_tensor(B), orbit_twists))

    # Resolved B-even / D-odd rings.  The fusion tensors agree exactly; the
    # relative twists are retained separately because the WZW relation is not
    # a modular-category isomorphism.
    for k, n in ((2, 3), (2, 4), (2, 5), (3, 3)):
        V = BDResolvedLevelRankVerifier(k, n)
        Btensor = V.B.reduced_fusion_tensor()
        records.append(make_record(f"B{k}_{2*n}:tensor_orbits", "BD_resolved_fusion", Btensor,
                                   b_even_relative_twists(V)))
        # Use the B ordering for the D tensor so that this is also an explicit
        # map-recovery control, not merely a hash collision.
        Dtensor = np.empty_like(Btensor)
        for a, b, c in itertools.product(range(len(V.B.orbits)), repeat=3):
            Dtensor[a, b, c] = V.D.reduced_fusion_value(
                V.b_to_d_packet[a], V.b_to_d_packet[b], V.b_to_d_packet[c]
            )
        records.append(make_record(f"D{n}_{2*k+1}:resolved_packets", "BD_resolved_fusion", Dtensor,
                                   d_resolved_relative_twists(V)))

    groups: dict[tuple[str, int, str], list[Record]] = {}
    for r in records:
        groups.setdefault((r.layer, r.dimension, r.fusion_hash), []).append(r)

    collisions = []
    for (layer, dimension, fusion_hash), items in groups.items():
        if len(items) < 2:
            continue
        twist_groups: dict[str, list[str]] = {}
        for item in items:
            twist_groups.setdefault(item.relative_twist_hash, []).append(item.label)
        collisions.append({
            "layer": layer,
            "dimension": dimension,
            "fusion_hash": fusion_hash,
            "labels": [x.label for x in items],
            "twist_classes": list(twist_groups.values()),
            "classification": (
                "fusion_and_relative_twist_candidate" if len(twist_groups) == 1
                else "fusion_ring_only_candidate"
            ),
        })
    collisions.sort(key=lambda x: (x["layer"], x["dimension"], x["labels"]))

    expected_labels = {
        frozenset(("C2_3:full", "C3_2:full", "B2_3:full")),
        frozenset(("B2_6:tensor_orbits", "D3_5:resolved_packets")),
        frozenset(("B2_8:tensor_orbits", "D4_5:resolved_packets")),
        frozenset(("B2_10:tensor_orbits", "D5_5:resolved_packets")),
        frozenset(("B3_6:tensor_orbits", "D3_7:resolved_packets")),
    }
    unexplained = []
    for collision in collisions:
        labels = frozenset(collision["labels"])
        # C rank-level pairs and B odd orbit pairs are known calibration families.
        known = labels in expected_labels
        if not known and all(x.startswith("C") for x in labels) and len(labels) == 2:
            known = True
        if not known and collision["layer"] == "odd_B_orbit_fusion":
            known = True
        if not known:
            # B2=C2 combined with C-type level-rank gives known calibration
            # n-alities such as B2_k <-> C2_k <-> Ck_2.
            b2 = [x for x in labels if x.startswith("B2_") and x.endswith(":full")]
            c2 = [x for x in labels if x.startswith("C2_") and x.endswith(":full")]
            if b2 and c2:
                known = True
        if not known:
            unexplained.append(collision)

    return {
        "n_records": len(records),
        "records": [asdict(r) for r in records],
        "collisions": collisions,
        "unexplained_collisions": unexplained,
        "claim_boundary": (
            "A fusion fingerprint collision is a candidate only.  Relative twists are a secondary "
            "discriminator; explicit maps, complete fusion comparison, and family-specific modular "
            "relations remain mandatory."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", type=Path, default=Path("architecture_duality_discovery_v2.json"))
    args = parser.parse_args()
    result = run_scan()
    args.json.write_text(json.dumps(result, indent=2) + "\n")
    print(f"records: {result['n_records']}")
    print(f"collision groups: {len(result['collisions'])}")
    print(f"unexplained: {len(result['unexplained_collisions'])}")
    for group in result["collisions"]:
        print(f"[{group['layer']}; dim={group['dimension']}; {group['classification']}] " + " <-> ".join(group["labels"]))


if __name__ == "__main__":
    main()
