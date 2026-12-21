#!/usr/bin/env python3
"""Calibration scan for fusion-ring collisions across WZW architecture backends.

The scan is intentionally conservative.  It uses a permutation-invariant
spectral fingerprint of all fusion matrices to identify candidate ring
isomorphisms.  A collision is only a candidate: explicit label-map recovery
and full tensor comparison remain mandatory.

Current calibration families:
  * full C_n level-k fusion rings;
  * full B_n odd-level fusion rings;
  * simple-current orbit fusion algebras for B_n at odd level, in the
    orthonormal orbit-sum basis.

Expected controls include C_n,k <-> C_k,n, B2=C2 at equal level, and the
B-odd level-rank orbit pairs.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import asdict, dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np

from b_odd_levelrank_experiment import BTypeOddFusionBackend
from levelrank_fusion_bridge import CTypeFusionBackend


@dataclass
class FingerprintRecord:
    label: str
    family: str
    rank: int
    level: int
    layer: str
    dimension: int
    central_charge: str
    signature_hash: str
    spectral_payload: list[Any]


def central_charge(family: str, rank: int, level: int) -> Fraction:
    family = family.upper()
    if family == "B":
        dim = rank * (2 * rank + 1)
        hvee = 2 * rank - 1
    elif family == "C":
        dim = rank * (2 * rank + 1)
        hvee = rank + 1
    else:
        raise ValueError(f"unsupported family {family}")
    return Fraction(level * dim, level + hvee)


def _clean_round(x: float, digits: int) -> float:
    y = round(float(x), digits)
    return 0.0 if abs(y) < 10 ** (-digits) else y


def _canonical_number(z: complex, digits: int) -> tuple[float, float]:
    return (_clean_round(np.real(z), digits), _clean_round(np.imag(z), digits))


def fusion_spectral_payload(tensor: np.ndarray, *, digits: int = 8) -> list[Any]:
    p = tensor.shape[0]
    payload = []
    for a in range(p):
        mat = np.asarray(tensor[a], dtype=np.complex128)
        eig = np.linalg.eigvals(mat)
        eig_values = sorted((_canonical_number(x, digits) for x in eig))
        # Extra cheap invariants reduce numerical hash collisions.
        entry_values = np.asarray(mat.real).ravel()
        descriptor = {
            "spectrum": eig_values,
            "trace": _clean_round(float(np.trace(mat).real), digits),
            "frobenius2": _clean_round(float(np.vdot(mat, mat).real), digits),
            "nnz": int(np.count_nonzero(np.abs(mat) > 10 ** (-(digits - 1)))),
            "max_abs": _clean_round(float(np.max(np.abs(mat))), digits),
            "entry_sum": _clean_round(float(np.sum(entry_values)), digits),
        }
        payload.append(descriptor)
    payload.sort(
        key=lambda x: (
            x["trace"], x["frobenius2"], x["nnz"], x["max_abs"], x["entry_sum"], x["spectrum"]
        )
    )
    return payload


def payload_hash(payload: list[Any]) -> str:
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(blob).hexdigest()[:20]


def b_orbit_tensor(backend: BTypeOddFusionBackend) -> np.ndarray:
    p = len(backend.orbits)
    tensor = np.empty((p, p, p), dtype=float)
    for a in range(p):
        for b in range(p):
            for c in range(p):
                tensor[a, b, c] = backend.orbit_fusion_value(
                    a, b, c, "sqrt_orbit_basis"
                )
    return tensor


def make_record(
    *, label: str, family: str, rank: int, level: int, layer: str, tensor: np.ndarray
) -> FingerprintRecord:
    payload = fusion_spectral_payload(tensor)
    return FingerprintRecord(
        label=label,
        family=family,
        rank=rank,
        level=level,
        layer=layer,
        dimension=int(tensor.shape[0]),
        central_charge=str(central_charge(family, rank, level)),
        signature_hash=payload_hash(payload),
        spectral_payload=payload,
    )


def run_scan(max_c_rank: int = 4, max_c_level: int = 4) -> dict[str, Any]:
    records: list[FingerprintRecord] = []

    for n in range(1, max_c_rank + 1):
        for k in range(1, max_c_level + 1):
            backend = CTypeFusionBackend(n, k)
            records.append(
                make_record(
                    label=f"C{n}_{k}:full",
                    family="C",
                    rank=n,
                    level=k,
                    layer="full_fusion",
                    tensor=backend.fusion_tensor,
                )
            )

    for n, odd_levels in [(2, (3, 5, 7)), (3, (3, 5, 7))]:
        for level in odd_levels:
            backend = BTypeOddFusionBackend(n, level)
            records.append(
                make_record(
                    label=f"B{n}_{level}:full",
                    family="B",
                    rank=n,
                    level=level,
                    layer="full_fusion",
                    tensor=backend.fusion_tensor,
                )
            )
            records.append(
                make_record(
                    label=f"B{n}_{level}:orbit",
                    family="B",
                    rank=n,
                    level=level,
                    layer="sqrt_orbit_fusion",
                    tensor=b_orbit_tensor(backend),
                )
            )

    groups: dict[tuple[str, int, str], list[FingerprintRecord]] = {}
    for rec in records:
        key = (rec.layer, rec.dimension, rec.signature_hash)
        groups.setdefault(key, []).append(rec)

    collisions = []
    for (layer, dim, sig), items in groups.items():
        if len(items) > 1:
            collisions.append(
                {
                    "layer": layer,
                    "dimension": dim,
                    "signature_hash": sig,
                    "labels": [x.label for x in items],
                    "central_charges": [x.central_charge for x in items],
                }
            )
    collisions.sort(key=lambda x: (x["layer"], x["dimension"], x["labels"]))

    return {
        "n_records": len(records),
        "records": [asdict(x) for x in records],
        "collisions": collisions,
        "claim_boundary": (
            "Spectral fingerprint collisions are candidates only.  They require "
            "explicit label-map recovery and complete tensor comparison."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", type=Path, default=Path("architecture_duality_fingerprint_scan.json"))
    parser.add_argument("--max-c-rank", type=int, default=4)
    parser.add_argument("--max-c-level", type=int, default=4)
    args = parser.parse_args()

    result = run_scan(args.max_c_rank, args.max_c_level)
    args.json.write_text(json.dumps(result, indent=2) + "\n")
    print(f"records: {result['n_records']}")
    print("collision groups:")
    for group in result["collisions"]:
        print(
            f"  [{group['layer']}; dim={group['dimension']}] "
            + " <-> ".join(group["labels"])
        )


if __name__ == "__main__":
    main()
