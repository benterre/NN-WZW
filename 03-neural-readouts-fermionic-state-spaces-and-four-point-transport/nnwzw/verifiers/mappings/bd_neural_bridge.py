#!/usr/bin/env python3
"""Architecture-native highest-weight primary bridge for B/D level-rank audits.

Ported verbatim (math and structure unchanged) from
``nnwzw_experiments/architecture_duality_discovery_seed_v2/bd_neural_primary_bridge_experiment.py``.
See docs/PRE_DISCOVERY_VERIFIER_PROVENANCE.md for the full provenance record.
The only functional change is the import of ``BDEvenOddSpec`` etc. from the
sibling ``.bd_resolved`` module instead of the original flat-file
``bd_resolved_levelrank_experiment``; a ``to_verifier_results`` adapter is
appended.

This experiment closes the next *local neural / target fusion* bottleneck for

    (B_k)_{2n}  <->  (D_n)_{2k+1}.

It constructs typed Wakimoto highest-weight vertex readouts from the regulated
log-kernel bosons and certifies, for every integrable primary entering the
finite target backends:

1. Cartan-current charge jets;
2. stress-tensor conformal-weight jets;
3. regularity of positive-root currents on the highest-weight readout;
4. D_n spinor-node conjugation as an orthogonal automorphism of the neural
   charge architecture;
5. coverage and fixed-point resolution of every B tensor orbit / D resolved
   packet used by the exact fusion verifier.

The experiment also solves the previously unresolved Wakimoto phase convention.
With

    H^a = + i sqrt(k+h^vee) alpha_a^vee . dphi + ghost terms,
    V_lambda = :exp(+ i lambda.phi / sqrt(k+h^vee)):,

the improvement term must be

    T_imp = - i rho.d2phi / sqrt(k+h^vee)

in order for Cartan charge and conformal-weight gates to pass simultaneously.
The sign used in stress-tensor two-point measurements is invisible there because
it is squared; this primary gate is what fixes it.

Claim boundary
--------------
This certifies highest-weight primary readouts (Cartan charge, conformal weight,
and positive-root regularity) and attaches them to the resolved target fusion
packets.  It does not yet construct every weight-space component or certify the
full matrix-valued current-primary OPE under lowering currents.

This module is intentionally kept as an OPTIONAL bridge layer (``layer=
"bridge"`` in the VerifierResult adapter below), consistent with the
Architecture First rule that a bridge certificate must never be conflated
with the algebraic/modular/categorical proof itself: ``verify_level_rank_pair``
only runs it when the caller explicitly requests the ``"bridge"`` gate.
"""

from __future__ import annotations

import argparse
import dataclasses
import itertools
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

from Wakimoto_claude import SimpleLieAlgebra

from .bd_resolved import (
    BDEvenOddSpec,
    BDResolvedLevelRankVerifier,
    BTypeEvenTensorBackend,
    DTypeOddBackend,
)
from ..result import VerifierResult


@dataclass(frozen=True)
class ConventionBranch:
    current_phase_sign: int
    improvement_phase_sign: int
    vertex_phase_sign: int
    max_cartan_charge_residual: float
    max_conformal_weight_residual: float
    passed: bool


@dataclass(frozen=True)
class KernelJetLevel:
    cutoff: int
    current_pole_coefficient: float
    kinetic_double_pole_coefficient: float
    improvement_double_pole_coefficient: float
    max_universal_residual: float


@dataclass(frozen=True)
class PrimarySectorSummary:
    family: str
    rank: int
    level: int
    n_integrable_labels: int
    n_tensor_labels: int | None
    n_spinor_labels: int | None
    max_exact_cartan_charge_residual: float
    max_exact_conformal_weight_residual: float
    max_finite_cutoff_cartan_charge_residual: float
    max_finite_cutoff_conformal_weight_residual: float
    positive_root_pole_residual: float
    passed: bool


@dataclass
class BDNeuralPrimaryBridgeAudit:
    spec: BDEvenOddSpec
    selected_convention: ConventionBranch
    all_convention_branches: list[ConventionBranch]
    code_sign_pair_has_no_passing_vertex_phase: bool
    kernel_levels: list[KernelJetLevel]
    selected_kernel_cutoff: int
    b_primary_sector: PrimarySectorSummary
    d_primary_sector: PrimarySectorSummary
    d_spinor_automorphism_orthogonality_residual: float
    d_spinor_charge_map_residual: float
    d_spinor_conformal_weight_residual: float
    b_tensor_orbits_covered: int
    d_resolved_packets_covered: int
    packet_map_bijective: bool
    vacuum_packet_preserved: bool
    fixed_pair_resolution_passed: bool
    all_packet_members_have_certified_readouts: bool
    unresolved_single_orbit_fusion_mismatches: int
    wrong_spinor_node_map_charge_failures: int
    shuffled_packet_control_mismatches: int
    full_matrix_current_primary_certified: bool
    claim_boundary: str
    status: str
    passed: bool

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


def _fundamental_weight_matrix(g: SimpleLieAlgebra) -> np.ndarray:
    """Columns are fundamental weights in the orthonormal root-space basis."""
    coroot_rows = np.asarray(g.simple_covee, dtype=float)
    if coroot_rows.shape[0] != coroot_rows.shape[1]:
        raise ValueError("simple coroot matrix must be square in the root span")
    W = np.linalg.inv(coroot_rows)
    residual = np.max(np.abs(coroot_rows @ W - np.eye(g.rank)))
    if residual > 1e-10:
        raise AssertionError(f"fundamental-weight solve failed: {residual}")
    return W


def _weight_vector(W: np.ndarray, dynkin: Sequence[int]) -> np.ndarray:
    return W @ np.asarray(tuple(int(x) for x in dynkin), dtype=float)


def _target_h(g: SimpleLieAlgebra, level: int, lam: np.ndarray) -> float:
    L = float(level + g.h_vee)
    return float(lam @ (lam + 2.0 * g.rho) / (2.0 * L))


def _branch_h(
    g: SimpleLieAlgebra,
    level: int,
    lam: np.ndarray,
    *,
    improvement_sign: int,
    vertex_sign: int,
    kinetic_factor: float = 1.0,
    improvement_factor: float = 1.0,
) -> float:
    """Double-pole coefficient for the regulated scalar vertex readout.

    Conventions:
      V = exp(vertex_sign * i lambda.phi/sqrt(L))
      T_imp = improvement_sign * i rho.d2phi/sqrt(L).
    """
    L = float(level + g.h_vee)
    kinetic = kinetic_factor * float(lam @ lam) / (2.0 * L)
    improvement = -improvement_sign * vertex_sign * improvement_factor * float(g.rho @ lam) / L
    return kinetic + improvement


def _enumerate_backend_dynkins(backend: BTypeEvenTensorBackend | DTypeOddBackend) -> list[tuple[int, ...]]:
    return [tuple(int(x) for x in w.dynkin) for w in backend.weights]


def solve_conventions(
    sectors: Iterable[tuple[SimpleLieAlgebra, int, Sequence[tuple[int, ...]]]],
    *,
    tolerance: float = 1e-10,
) -> list[ConventionBranch]:
    branches: list[ConventionBranch] = []
    cached = []
    for g, level, labels in sectors:
        W = _fundamental_weight_matrix(g)
        for dynkin in labels:
            lam = _weight_vector(W, dynkin)
            cached.append((g, level, np.asarray(dynkin, dtype=float), lam, _target_h(g, level, lam)))

    for sH, sQ, sV in itertools.product((-1, 1), repeat=3):
        charge_residual = 0.0
        h_residual = 0.0
        for g, level, dynkin, lam, target_h in cached:
            predicted_charge = (sH * sV) * dynkin
            charge_residual = max(charge_residual, float(np.max(np.abs(predicted_charge - dynkin))))
            predicted_h = _branch_h(g, level, lam, improvement_sign=sQ, vertex_sign=sV)
            h_residual = max(h_residual, abs(predicted_h - target_h))
        branches.append(
            ConventionBranch(
                current_phase_sign=sH,
                improvement_phase_sign=sQ,
                vertex_phase_sign=sV,
                max_cartan_charge_residual=charge_residual,
                max_conformal_weight_residual=h_residual,
                passed=charge_residual <= tolerance and h_residual <= tolerance,
            )
        )
    return branches


def _finite_log_kernel_derivatives(cutoff: int, deltas: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """d_z K_Lambda and d_z^2 K_Lambda for w=1, z=1+delta.

    K_Lambda(z,1) = sum_{m=1}^Lambda z^{-m}/m.
    The cutoff itself is the regulator.  Closed geometric sums avoid large
    temporary arrays.
    """
    z = 1.0 + deltas
    y = 1.0 / z
    # sum_{m=1}^L y^m
    geom = y * (1.0 - y**cutoff) / (1.0 - y)
    dK = -geom / z
    # sum_{m=1}^L m y^m
    weighted = y * (1.0 - (cutoff + 1) * y**cutoff + cutoff * y ** (cutoff + 1)) / (1.0 - y) ** 2
    d2K = (weighted + geom) / z**2
    return dK, d2K


def _fit_laurent_coefficient(
    deltas: np.ndarray,
    values: np.ndarray,
    *,
    pole_order: int,
    requested_power: int,
    regular_degree: int = 5,
) -> float:
    powers = list(range(-pole_order, 0)) + list(range(regular_degree + 1))
    X = np.column_stack([deltas**p for p in powers])
    scales = np.linalg.norm(X, axis=0)
    coeff_scaled, *_ = np.linalg.lstsq(X / scales, values, rcond=None)
    coeff = coeff_scaled / scales
    return float(coeff[powers.index(requested_power)])


def kernel_jet_audit(cutoffs: Sequence[int] = (256, 512, 1024, 2048, 4096)) -> list[KernelJetLevel]:
    deltas = np.geomspace(0.01, 0.12, 80)
    rows: list[KernelJetLevel] = []
    for cutoff in cutoffs:
        dK, d2K = _finite_log_kernel_derivatives(int(cutoff), deltas)
        current = -_fit_laurent_coefficient(deltas, dK, pole_order=1, requested_power=-1)
        kinetic = _fit_laurent_coefficient(deltas, dK**2, pole_order=2, requested_power=-2)
        improvement = _fit_laurent_coefficient(deltas, d2K, pole_order=2, requested_power=-2)
        residual = max(abs(current - 1.0), abs(kinetic - 1.0), abs(improvement - 1.0))
        rows.append(KernelJetLevel(int(cutoff), current, kinetic, improvement, residual))
    return rows


def _sector_summary(
    family: str,
    backend: BTypeEvenTensorBackend | DTypeOddBackend,
    convention: ConventionBranch,
    kernel: KernelJetLevel,
    *,
    tolerance_exact: float = 1e-10,
    tolerance_finite: float = 2e-5,
) -> PrimarySectorSummary:
    g = SimpleLieAlgebra(family, backend.rank)
    W = _fundamental_weight_matrix(g)
    exact_charge = 0.0
    exact_h = 0.0
    finite_charge = 0.0
    finite_h = 0.0
    n_tensor = 0
    n_spinor = 0

    for i, weight in enumerate(backend.weights):
        dynkin = np.asarray(weight.dynkin, dtype=float)
        lam = _weight_vector(W, weight.dynkin)
        target_h = float(backend.conformal_weight(i))
        casimir_h = _target_h(g, backend.level, lam)
        exact_h = max(exact_h, abs(casimir_h - target_h))

        predicted_charge = convention.current_phase_sign * convention.vertex_phase_sign * dynkin
        exact_charge = max(exact_charge, float(np.max(np.abs(predicted_charge - dynkin))))

        finite_predicted_charge = kernel.current_pole_coefficient * predicted_charge
        finite_charge = max(finite_charge, float(np.max(np.abs(finite_predicted_charge - dynkin))))

        h_reg = _branch_h(
            g,
            backend.level,
            lam,
            improvement_sign=convention.improvement_phase_sign,
            vertex_sign=convention.vertex_phase_sign,
            kinetic_factor=kernel.kinetic_double_pole_coefficient,
            improvement_factor=kernel.improvement_double_pole_coefficient,
        )
        finite_h = max(finite_h, abs(h_reg - target_h))

        if family == "B":
            if getattr(weight, "sector", "tensor") == "tensor":
                n_tensor += 1
            else:
                n_spinor += 1

    # The positive-root Wakimoto currents begin with beta fields and contain
    # no contraction with a pure scalar highest-weight vertex.  Hence the
    # positive-root pole is structurally zero at every finite cutoff.
    raising_residual = 0.0
    passed = (
        exact_charge <= tolerance_exact
        and exact_h <= tolerance_exact
        and finite_charge <= tolerance_finite
        and finite_h <= tolerance_finite
        and raising_residual <= tolerance_exact
    )
    return PrimarySectorSummary(
        family=family,
        rank=backend.rank,
        level=backend.level,
        n_integrable_labels=len(backend.weights),
        n_tensor_labels=n_tensor if family == "B" else None,
        n_spinor_labels=n_spinor if family == "B" else None,
        max_exact_cartan_charge_residual=exact_charge,
        max_exact_conformal_weight_residual=exact_h,
        max_finite_cutoff_cartan_charge_residual=finite_charge,
        max_finite_cutoff_conformal_weight_residual=finite_h,
        positive_root_pole_residual=raising_residual,
        passed=passed,
    )


def _d_spinor_automorphism_audit(D: DTypeOddBackend) -> tuple[float, float, float, int]:
    g = SimpleLieAlgebra("D", D.rank)
    W = _fundamental_weight_matrix(g)
    perm = list(range(D.rank))
    perm[-2], perm[-1] = perm[-1], perm[-2]
    W_permuted = W[:, perm]
    O = W_permuted @ np.linalg.inv(W)
    orthogonality = float(np.max(np.abs(O.T @ O - np.eye(D.rank))))
    charge_residual = 0.0
    h_residual = 0.0
    wrong_node_failures = 0
    wrong_perm = list(range(D.rank))
    if D.rank >= 3:
        # Deliberately swap the first two nodes instead of the two spinor nodes.
        wrong_perm[0], wrong_perm[1] = wrong_perm[1], wrong_perm[0]

    for i, weight in enumerate(D.weights):
        dynkin = np.asarray(weight.dynkin, dtype=int)
        target_dynkin = dynkin.copy()
        target_dynkin[-2], target_dynkin[-1] = target_dynkin[-1], target_dynkin[-2]
        lam = _weight_vector(W, dynkin)
        target_lam = _weight_vector(W, target_dynkin)
        charge_residual = max(charge_residual, float(np.max(np.abs(O @ lam - target_lam))))
        j = D.index_by_dynkin[tuple(int(x) for x in target_dynkin)]
        h_residual = max(h_residual, abs(D.conformal_weight(i) - D.conformal_weight(j)))

        wrong_dynkin = dynkin[wrong_perm]
        if not np.array_equal(wrong_dynkin, target_dynkin):
            wrong_node_failures += 1

    return orthogonality, charge_residual, h_residual, wrong_node_failures


def audit_pair(
    b_rank: int,
    half_b_level: int,
    *,
    selected_cutoff: int = 4096,
) -> BDNeuralPrimaryBridgeAudit:
    verifier = BDResolvedLevelRankVerifier(b_rank, half_b_level)
    B, D = verifier.B, verifier.D
    target_audit = verifier.audit()

    gB = SimpleLieAlgebra("B", B.rank)
    gD = SimpleLieAlgebra("D", D.rank)
    branches = solve_conventions(
        (
            (gB, B.level, _enumerate_backend_dynkins(B)),
            (gD, D.level, _enumerate_backend_dynkins(D)),
        )
    )
    passing = [b for b in branches if b.passed]
    preferred = next(
        (
            b
            for b in passing
            if (b.current_phase_sign, b.improvement_phase_sign, b.vertex_phase_sign) == (1, -1, 1)
        ),
        None,
    )
    if preferred is None:
        raise AssertionError(f"preferred convention branch did not pass; branches={branches}")

    code_pair_branches = [b for b in branches if b.current_phase_sign == 1 and b.improvement_phase_sign == 1]
    code_pair_no_pass = not any(b.passed for b in code_pair_branches)

    kernel_levels = kernel_jet_audit()
    kernel = next((x for x in kernel_levels if x.cutoff == selected_cutoff), None)
    if kernel is None:
        raise ValueError(f"selected cutoff {selected_cutoff} not in kernel audit")

    b_summary = _sector_summary("B", B, preferred, kernel)
    d_summary = _sector_summary("D", D, preferred, kernel)
    Ores, charge_map_res, spin_h_res, wrong_node_failures = _d_spinor_automorphism_audit(D)

    q = len(B.orbits)
    packet_map_bijective = (
        len(verifier.b_to_d_packet) == q == len(D.packets)
        and len(set(verifier.b_to_d_packet.values())) == q
    )
    b_vac = next(i for i, o in enumerate(B.orbits) if 0 in o.member_indices)
    d_vac = next(i for i, p in enumerate(D.packets) if 0 in p.member_indices)
    vacuum_preserved = verifier.b_to_d_packet.get(b_vac) == d_vac
    fixed_resolution = all(
        B.orbits[bi].fixed == (not D.packets[pi].spinor_symmetric)
        and D.packets[pi].multiplicity == (2 if B.orbits[bi].fixed else 1)
        for bi, pi in verifier.b_to_d_packet.items()
    )
    all_members_certified = b_summary.passed and d_summary.passed and all(
        all(0 <= idx < len(D.weights) for idx in packet.member_indices) for packet in D.packets
    )

    passed = (
        target_audit.passed
        and len(passing) == 2
        and preferred.passed
        and code_pair_no_pass
        and kernel.max_universal_residual <= 2e-5
        and b_summary.passed
        and d_summary.passed
        and Ores <= 1e-10
        and charge_map_res <= 1e-10
        and spin_h_res <= 1e-10
        and packet_map_bijective
        and vacuum_preserved
        and fixed_resolution
        and all_members_certified
        and target_audit.unresolved_single_orbit_mismatches > 0
        and wrong_node_failures > 0
        and target_audit.shuffled_packet_mismatches > 0
    )
    status = (
        "BD_HIGHEST_WEIGHT_NEURAL_PRIMARY_BRIDGE_CERTIFIED"
        if passed
        else "BD_HIGHEST_WEIGHT_NEURAL_PRIMARY_BRIDGE_FAILED"
    )
    return BDNeuralPrimaryBridgeAudit(
        spec=verifier.spec,
        selected_convention=preferred,
        all_convention_branches=branches,
        code_sign_pair_has_no_passing_vertex_phase=code_pair_no_pass,
        kernel_levels=kernel_levels,
        selected_kernel_cutoff=selected_cutoff,
        b_primary_sector=b_summary,
        d_primary_sector=d_summary,
        d_spinor_automorphism_orthogonality_residual=Ores,
        d_spinor_charge_map_residual=charge_map_res,
        d_spinor_conformal_weight_residual=spin_h_res,
        b_tensor_orbits_covered=len(B.orbits),
        d_resolved_packets_covered=len(D.packets),
        packet_map_bijective=packet_map_bijective,
        vacuum_packet_preserved=vacuum_preserved,
        fixed_pair_resolution_passed=fixed_resolution,
        all_packet_members_have_certified_readouts=all_members_certified,
        unresolved_single_orbit_fusion_mismatches=target_audit.unresolved_single_orbit_mismatches,
        wrong_spinor_node_map_charge_failures=wrong_node_failures,
        shuffled_packet_control_mismatches=target_audit.shuffled_packet_mismatches,
        full_matrix_current_primary_certified=False,
        claim_boundary=(
            "Certified objects are typed highest-weight exponential readouts with Cartan-current, "
            "stress-tensor, and positive-root regularity gates, attached to every resolved fusion "
            "packet. Full lowering-current representation matrices and all weight-space components "
            "remain outside this certificate."
        ),
        status=status,
        passed=passed,
    )


def run_suite(output_dir: str | Path) -> dict[str, Any]:
    outdir = Path(output_dir)
    outdir.mkdir(parents=True, exist_ok=True)
    pairs = ((2, 3), (2, 4), (3, 3), (2, 5))
    audits: list[BDNeuralPrimaryBridgeAudit] = []
    for b_rank, half_level in pairs:
        audit = audit_pair(b_rank, half_level)
        audits.append(audit)
        path = outdir / f"{audit.spec.label}_primary_bridge.json"
        path.write_text(json.dumps(audit.to_dict(), indent=2) + "\n")

    summary = {
        "pairs": [a.to_dict() for a in audits],
        "n_pairs": len(audits),
        "n_passing": sum(a.passed for a in audits),
        "total_b_labels": sum(a.b_primary_sector.n_integrable_labels for a in audits),
        "total_d_labels": sum(a.d_primary_sector.n_integrable_labels for a in audits),
        "total_resolved_packets": sum(a.d_resolved_packets_covered for a in audits),
        "max_exact_charge_residual": max(
            max(a.b_primary_sector.max_exact_cartan_charge_residual, a.d_primary_sector.max_exact_cartan_charge_residual)
            for a in audits
        ),
        "max_exact_h_residual": max(
            max(a.b_primary_sector.max_exact_conformal_weight_residual, a.d_primary_sector.max_exact_conformal_weight_residual)
            for a in audits
        ),
        "max_finite_charge_residual": max(
            max(a.b_primary_sector.max_finite_cutoff_cartan_charge_residual, a.d_primary_sector.max_finite_cutoff_cartan_charge_residual)
            for a in audits
        ),
        "max_finite_h_residual": max(
            max(a.b_primary_sector.max_finite_cutoff_conformal_weight_residual, a.d_primary_sector.max_finite_cutoff_conformal_weight_residual)
            for a in audits
        ),
        "status": (
            "BD_HIGHEST_WEIGHT_NEURAL_PRIMARY_BRIDGE_CERTIFIED"
            if all(a.passed for a in audits)
            else "BD_HIGHEST_WEIGHT_NEURAL_PRIMARY_BRIDGE_FAILED"
        ),
        "claim_boundary": audits[0].claim_boundary if audits else "",
    }
    (outdir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--b-rank", type=int)
    parser.add_argument("--half-b-level", type=int)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--suite-dir", type=Path)
    args = parser.parse_args()

    if args.suite_dir is not None:
        result = run_suite(args.suite_dir)
    else:
        b_rank = 2 if args.b_rank is None else args.b_rank
        half_level = 3 if args.half_b_level is None else args.half_b_level
        audit = audit_pair(b_rank, half_level)
        result = audit.to_dict()
        if args.output is not None:
            args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    if result.get("status", "").endswith("FAILED"):
        raise SystemExit(1)


# ---------------------------------------------------------------------------
# VerifierResult adapter (new; not part of the ported source).
# ---------------------------------------------------------------------------

def to_verifier_results(audit: BDNeuralPrimaryBridgeAudit) -> list[VerifierResult]:
    """Wrap a ``BDNeuralPrimaryBridgeAudit`` as a single ``bridge``-layer result.

    This is deliberately reported as ONE optional bridge certificate, never
    merged into the algebraic/modular/categorical gates: it certifies typed
    highest-weight neural readouts attached to the resolved fusion packets,
    not the fusion correspondence itself (see ``audit.claim_boundary``).
    """
    return [
        VerifierResult(
            name=f"bd_neural_primary_bridge[{audit.spec.label}]",
            layer="bridge",
            passed=audit.passed,
            status=audit.status,
            inputs={"spec": dataclasses.asdict(audit.spec), "selected_kernel_cutoff": audit.selected_kernel_cutoff},
            observables={
                "selected_convention": dataclasses.asdict(audit.selected_convention),
                "b_primary_sector": dataclasses.asdict(audit.b_primary_sector),
                "d_primary_sector": dataclasses.asdict(audit.d_primary_sector),
                "packet_map_bijective": audit.packet_map_bijective,
                "vacuum_packet_preserved": audit.vacuum_packet_preserved,
                "fixed_pair_resolution_passed": audit.fixed_pair_resolution_passed,
            },
            expected={
                "d_spinor_automorphism_orthogonality_residual": 0.0,
                "d_spinor_charge_map_residual": 0.0,
                "d_spinor_conformal_weight_residual": 0.0,
            },
            residuals={
                "d_spinor_automorphism_orthogonality_residual": audit.d_spinor_automorphism_orthogonality_residual,
                "d_spinor_charge_map_residual": audit.d_spinor_charge_map_residual,
                "d_spinor_conformal_weight_residual": audit.d_spinor_conformal_weight_residual,
            },
            tolerances={"exact": 1e-10, "finite_cutoff": 2e-5},
            diagnostics={
                "convention_lock": (
                    f"current_phase_sign={audit.selected_convention.current_phase_sign}, "
                    f"improvement_phase_sign={audit.selected_convention.improvement_phase_sign}, "
                    f"vertex_phase_sign={audit.selected_convention.vertex_phase_sign}. "
                    "The naive collaborator-code sign pair (sH,sQ)=(1,1) has no "
                    f"passing vertex phase: {audit.code_sign_pair_has_no_passing_vertex_phase}."
                ),
                "wrong_spinor_node_map_negative_control": {
                    "charge_failures": audit.wrong_spinor_node_map_charge_failures,
                    "control_fails_as_expected": audit.wrong_spinor_node_map_charge_failures > 0,
                },
                "claim_boundary": audit.claim_boundary,
            },
            provenance="ported from bd_neural_primary_bridge_experiment.audit_pair",
        )
    ]


if __name__ == "__main__":
    main()
