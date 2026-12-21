#!/usr/bin/env python3
"""Finite typed NNFT architecture-parameter scan.

No arbitrary floating-point coefficients are optimized.  Each record names a
typed constructor and separates local evidence from target/fusion evidence.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
from dataclasses import asdict, dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from Wakimoto_claude import SimpleLieAlgebra
from bd_neural_primary_bridge_experiment import (
    _fundamental_weight_matrix,
    _target_h,
    _weight_vector,
)


STATISTICS = ("bosonic_first_order", "fermionic_first_order")
PRESENTATIONS = ("current_bilinear", "wakimoto")
REGULATORS = ("finite_log_kernel", "equivalent_mode_bank")
GRADES = {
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


def _hash(payload: Any) -> str:
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(blob).hexdigest()


@dataclass(frozen=True)
class ArchitectureSpec:
    family: str
    rank: int
    level: int
    statistics: str
    copy_multiplicity: int
    root_multiplicity_long: int
    root_multiplicity_short: int
    direct_sum_sectors: tuple[tuple[str, int, int], ...]
    background_charge_sign: int
    background_charge_shift: str
    diagram_automorphism: str
    root_mask: str
    presentation: str
    regulator: str

    def __post_init__(self) -> None:
        if self.statistics not in STATISTICS:
            raise ValueError(self.statistics)
        if self.presentation not in PRESENTATIONS:
            raise ValueError(self.presentation)
        if self.regulator not in REGULATORS:
            raise ValueError(self.regulator)
        if self.background_charge_sign not in (-1, 1):
            raise ValueError("background-charge sign must be +/-1")
        Fraction(self.background_charge_shift)

    @property
    def architecture_id(self) -> str:
        return _hash(asdict(self))[:20]


def _root_counts(g: SimpleLieAlgebra, mask: str) -> tuple[int, int]:
    lengths = np.sum(g.positive * g.positive, axis=1)
    longest = float(np.max(lengths))
    long = int(np.sum(np.isclose(lengths, longest)))
    short = len(lengths) - long
    if mask == "full":
        return long, short
    if mask == "long_roots_only":
        return long, 0
    if mask == "short_roots_only":
        return 0, short
    if mask == "declared_A_subroot":
        return max(g.rank * (g.rank - 1) // 2, 1), 0
    raise ValueError(mask)


def constructor_payload(spec: ArchitectureSpec) -> dict[str, Any]:
    """Typed primitive constructor; regulator/sign/presentation are gauges."""
    return {
        "family": spec.family,
        "rank": spec.rank,
        "level": spec.level,
        "statistics": spec.statistics,
        "copy_multiplicity": spec.copy_multiplicity,
        "root_multiplicity_long": spec.root_multiplicity_long,
        "root_multiplicity_short": spec.root_multiplicity_short,
        "direct_sum_sectors": spec.direct_sum_sectors,
        "background_charge_shift_abs": str(abs(Fraction(spec.background_charge_shift))),
        "diagram_automorphism_class": (
            "identity"
            if spec.diagram_automorphism == "identity"
            else "declared_outer_automorphism"
        ),
        "root_mask": spec.root_mask,
    }


def primitive_kernel_hash(spec: ArchitectureSpec) -> str:
    return _hash(constructor_payload(spec))


def _primary_signature(
    g: SimpleLieAlgebra, level: int, shift: Fraction, sign: int
) -> list[dict[str, Any]]:
    W = _fundamental_weight_matrix(g)
    signatures = []
    for node in range(g.rank):
        dynkin = [0] * g.rank
        dynkin[node] = 1
        lam = _weight_vector(W, dynkin)
        target = _target_h(g, level, lam)
        # A rational background deformation is recorded as a local typed
        # perturbation; only shift=0 is recognized as a WZW primary target.
        deformed = target + float(sign * shift) * float(g.rho @ lam) / (
            level + g.h_vee
        )
        charge = list(dynkin)
        signatures.append(
            {
                "dynkin": dynkin,
                "cartan_charge": charge,
                "conformal_weight": round(float(deformed), 10),
            }
        )
    return signatures


def evaluate_architecture(
    spec: ArchitectureSpec,
    *,
    target_record_ids: Iterable[str] = (),
) -> dict[str, Any]:
    g = SimpleLieAlgebra(spec.family, spec.rank)
    long_count, short_count = _root_counts(g, spec.root_mask)
    weighted_roots = (
        long_count * spec.root_multiplicity_long
        + short_count * spec.root_multiplicity_short
    )
    statistic_sign = 1 if spec.statistics == "bosonic_first_order" else -1
    effective_level = spec.copy_multiplicity * spec.level
    shift = Fraction(spec.background_charge_shift)
    # These are local singular-jet signatures, not a global CFT formula for
    # deformed architectures.
    cartan_double_pole = effective_level
    current_root_double_pole = statistic_sign * spec.copy_multiplicity
    base_c = float(g.c_sugawara(spec.level))
    stress_double_pole = 0.5 * (
        spec.copy_multiplicity * base_c
        + statistic_sign * (weighted_roots - len(g.positive))
        - 12.0 * float(shift * shift) * g.rank
    )
    primary = _primary_signature(g, spec.level, shift, spec.background_charge_sign)
    standard = (
        spec.statistics == "bosonic_first_order"
        and spec.copy_multiplicity == 1
        and spec.root_multiplicity_long == 1
        and spec.root_multiplicity_short == 1
        and not spec.direct_sum_sectors
        and shift == 0
        and spec.root_mask == "full"
    )
    backend_id = f"{spec.family}{spec.rank}_{spec.level}:full"
    recognized = backend_id if standard and backend_id in set(target_record_ids) else None
    relation_type = "STANDARD_WZW_LOCAL_PRESENTATION" if standard else "LOCAL_CHIRAL_ALGEBRA_CONJECTURE"
    if spec.root_mask != "full":
        relation_type = "SUBALGEBRA_OR_DEFECT_RELATION"
    if standard and recognized:
        grade = "PRIMARY_DATA_EQUIVALENCE_CANDIDATE"
    else:
        grade = "LOCAL_SIGNATURE_COLLISION"
    return {
        "architecture_id": spec.architecture_id,
        "spec": asdict(spec),
        "primitive_type": (
            f"{spec.statistics}; copies={spec.copy_multiplicity}; "
            f"root_orbits=({spec.root_multiplicity_long},{spec.root_multiplicity_short})"
        ),
        "constructor_hash": _hash(asdict(spec)),
        "primitive_kernel_hash": primitive_kernel_hash(spec),
        "local_jets": {
            "cartan_current_double_pole": cartan_double_pole,
            "root_current_double_pole": current_root_double_pole,
            "stress_tensor_fourth_pole": round(stress_double_pole, 10),
            "central_charge_signature": round(2.0 * stress_double_pole, 10),
        },
        "highest_weight_primary_signature": primary,
        "recognized_target_backend": recognized,
        "fusion_map_certificate": None,
        "relation_type": relation_type,
        "grade": grade,
        "claim_boundary": (
            "Local jets and typed highest-weight signatures only. Without an attached "
            "target fusion map this is not a fusion-ring or CFT equivalence claim."
        ),
    }


def default_parameter_space(*, deep: bool = False) -> list[ArchitectureSpec]:
    bases = [("B", 2, 3), ("C", 2, 3), ("D", 3, 5)]
    if deep:
        bases += [("C", 3, 2), ("B", 3, 5)]
    specs: list[ArchitectureSpec] = []
    for family, rank, level in bases:
        # Standard/current-Wakimoto and regulator/sign gauge branches.
        for presentation, regulator, sign in itertools.product(
            PRESENTATIONS, REGULATORS, (-1, 1)
        ):
            specs.append(
                ArchitectureSpec(
                    family,
                    rank,
                    level,
                    "bosonic_first_order",
                    1,
                    1,
                    1,
                    (),
                    sign,
                    "0",
                    "identity",
                    "full",
                    presentation,
                    regulator,
                )
            )
        # One-at-a-time adversarial perturbations.
        perturbations = [
            ("fermionic_first_order", 1, 1, 1, "0", "full"),
            ("bosonic_first_order", 2, 1, 1, "0", "full"),
            ("bosonic_first_order", 1, 2, 1, "0", "full"),
            ("bosonic_first_order", 1, 1, 2, "0", "full"),
            ("bosonic_first_order", 1, 1, 1, "1/2", "full"),
            ("bosonic_first_order", 1, 1, 1, "0", "long_roots_only"),
            ("bosonic_first_order", 1, 1, 1, "0", "declared_A_subroot"),
        ]
        for stats, copies, ml, ms, shift, mask in perturbations:
            specs.append(
                ArchitectureSpec(
                    family,
                    rank,
                    level,
                    stats,
                    copies,
                    ml,
                    ms,
                    (),
                    1,
                    shift,
                    "spinor_swap" if family == "D" else "identity",
                    mask,
                    "wakimoto",
                    "finite_log_kernel",
                )
            )
    # Direct sum of independently declared current sectors. It remains local
    # unless the exact tensor-product backend is supplied by Campaign A.
    specs.append(
        ArchitectureSpec(
            "C",
            1,
            2,
            "bosonic_first_order",
            1,
            1,
            1,
            (("C", 1, 1),),
            1,
            "0",
            "identity",
            "full",
            "current_bilinear",
            "finite_log_kernel",
        )
    )
    return specs


def _local_signature_key(record: dict[str, Any]) -> tuple[Any, ...]:
    jets = record["local_jets"]
    primary = record["highest_weight_primary_signature"]
    return (
        jets["cartan_current_double_pole"],
        jets["root_current_double_pole"],
        jets["stress_tensor_fourth_pole"],
        tuple((tuple(x["cartan_charge"]), x["conformal_weight"]) for x in primary),
    )


def run_parameter_scan(
    *,
    deep: bool = False,
    target_record_ids: Iterable[str] = (),
    jsonl_path: Path | None = None,
) -> dict[str, Any]:
    records = [
        evaluate_architecture(spec, target_record_ids=target_record_ids)
        for spec in default_parameter_space(deep=deep)
    ]
    by_kernel: dict[str, list[dict[str, Any]]] = {}
    for record in records:
        by_kernel.setdefault(record["primitive_kernel_hash"], []).append(record)
    gauge_classes = []
    for kernel, items in by_kernel.items():
        if len(items) < 2:
            continue
        presentations = {
            (x["spec"]["presentation"], x["spec"]["regulator"], x["spec"]["background_charge_sign"])
            for x in items
        }
        if len(presentations) > 1:
            gauge_classes.append(
                {
                    "primitive_kernel_hash": kernel,
                    "architectures": [x["architecture_id"] for x in items],
                    "classification": "IMPLEMENTATION_GAUGE",
                    "reason": "same primitive kernel; regulator/presentation/global-sign branch only",
                }
            )
    collisions = []
    groups: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
    for record in records:
        groups.setdefault(_local_signature_key(record), []).append(record)
    for items in groups.values():
        if len(items) < 2:
            continue
        for left, right in itertools.combinations(items, 2):
            same_kernel = left["primitive_kernel_hash"] == right["primitive_kernel_hash"]
            if same_kernel:
                grade = "IMPLEMENTATION_GAUGE"
            else:
                grade = "LOCAL_SIGNATURE_COLLISION"
            collision = {
                "source": left["architecture_id"],
                "target": right["architecture_id"],
                "grade": grade,
                "complete_fusion_map_available": False,
                "reason": (
                    "same primitive kernel"
                    if same_kernel
                    else "local jets/primary signature only"
                ),
            }
            collisions.append(collision)
            if jsonl_path is not None:
                with jsonl_path.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps({"campaign": "B", **collision}) + "\n")
                    handle.flush()
    perturbation_controls = []
    for family, rank, level in [("B", 2, 3), ("C", 2, 3), ("D", 3, 5)]:
        relevant = [
            x
            for x in records
            if (x["spec"]["family"], x["spec"]["rank"], x["spec"]["level"])
            == (family, rank, level)
        ]
        standard = next(
            x
            for x in relevant
            if x["spec"]["presentation"] == "wakimoto"
            and x["spec"]["regulator"] == "finite_log_kernel"
            and x["spec"]["background_charge_sign"] == 1
            and x["spec"]["statistics"] == "bosonic_first_order"
            and x["spec"]["root_mask"] == "full"
            and x["spec"]["copy_multiplicity"] == 1
            and x["spec"]["background_charge_shift"] == "0"
        )
        for changed in relevant:
            if changed["architecture_id"] == standard["architecture_id"]:
                continue
            differing = [
                key
                for key in standard["spec"]
                if standard["spec"][key] != changed["spec"][key]
            ]
            if len(differing) != 1:
                continue
            perturbation_controls.append(
                {
                    "baseline": standard["architecture_id"],
                    "perturbed": changed["architecture_id"],
                    "ingredient": differing[0],
                    "local_signature_changed": (
                        _local_signature_key(standard) != _local_signature_key(changed)
                    ),
                    "passed": differing[0]
                    in {"presentation", "regulator", "background_charge_sign"}
                    or _local_signature_key(standard) != _local_signature_key(changed),
                }
            )
    return {
        "records": records,
        "n_records": len(records),
        "implementation_gauge_classes": gauge_classes,
        "local_signature_collisions": collisions,
        "one_ingredient_perturbation_controls": perturbation_controls,
        "negative_control_failures": [
            x for x in perturbation_controls if not x["passed"]
        ],
        "claim_boundary": (
            "Candidates without a recognized target and complete explicit fusion map "
            "remain local chiral-algebra conjectures."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("nnft_architecture_parameter_scan.json"))
    parser.add_argument("--jsonl", type=Path)
    parser.add_argument("--registry", type=Path)
    parser.add_argument("--deep", action="store_true")
    args = parser.parse_args()
    ids = []
    if args.registry and args.registry.is_file():
        ids = [x["record_id"] for x in json.loads(args.registry.read_text())["records"]]
    result = run_parameter_scan(
        deep=args.deep, target_record_ids=ids, jsonl_path=args.jsonl
    )
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(f"architectures: {result['n_records']}")
    print(f"local collisions: {len(result['local_signature_collisions'])}")


if __name__ == "__main__":
    main()

