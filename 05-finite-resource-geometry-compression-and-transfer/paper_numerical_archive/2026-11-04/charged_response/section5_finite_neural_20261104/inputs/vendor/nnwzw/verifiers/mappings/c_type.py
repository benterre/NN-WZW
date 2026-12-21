#!/usr/bin/env python3
"""Exact target-fusion / neural-local bridge for WZW level-rank audits.

Ported verbatim (math and structure unchanged) from
``nnwzw_experiments/architecture_duality_discovery_seed_v2/levelrank_fusion_bridge.py``.
See docs/PRE_DISCOVERY_VERIFIER_PROVENANCE.md for the full provenance record.
Only the trailing ``to_verifier_results`` adapter and CLI wiring are new.

This module is intentionally split into two evidence layers:

1. target modular/fusion layer (exact finite computation);
2. neural-local layer supplied by Wakimoto_claude.py (measured Cartan level and
   stress-tensor central charge).

The current implementation provides a complete C-type target verifier for

    C_n at level k  <->  C_k at level n,

using the subset/complement construction and determinant S-matrix of
Fuchs--Schweigert (hep-th/9307107, section 5).  The raw complement map does
not send vacuum to vacuum.  For fusion-ring comparison we therefore compose
it with the order-two center simple current on the dual side.  The resulting
map is checked, not assumed, to preserve every Verlinde coefficient.

A/B/D family support is represented by an adapter interface because their
level-rank statements involve cominimal orbits and, in the B-even/D-odd case,
fixed-point resolution.  They should not be inferred from central-charge sum
rules alone.
"""

from __future__ import annotations

import argparse
import dataclasses
import itertools
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Protocol, Sequence

import numpy as np

from ..result import VerifierResult


@dataclass(frozen=True, order=True)
class WZWSpec:
    family: str
    rank: int
    level: int

    def __post_init__(self) -> None:
        fam = self.family.upper()
        object.__setattr__(self, "family", fam)
        if self.rank < 1 or self.level < 1:
            raise ValueError("rank and level must be positive")

    @property
    def label(self) -> str:
        if self.family == "C":
            return f"C{self.rank}_{self.level}"
        return f"{self.family}{self.rank}_{self.level}"


@dataclass(frozen=True)
class CWeight:
    """Integrable C_n level-k weight.

    ``dynkin`` stores finite Dynkin labels (lambda_1,...,lambda_n).
    ``shifted_set`` stores the strictly decreasing integers

        ltilde_i = sum_{j=i}^n lambda_j + n + 1 - i,

    a size-n subset of {1,...,n+k}.
    """

    dynkin: tuple[int, ...]
    shifted_set: tuple[int, ...]

    @property
    def boxes(self) -> int:
        # Number of boxes of the associated C_n Young diagram.
        return sum((i + 1) * x for i, x in enumerate(self.dynkin))


@dataclass
class ModularAudit:
    n_labels: int
    unitarity_residual: float
    symmetry_residual: float
    s2_residual: float
    verlinde_integrality_residual: float
    minimum_fusion_coefficient: int
    vacuum_residual: int
    associativity_residual: int
    passed: bool


@dataclass
class LevelRankFusionAudit:
    source: WZWSpec
    dual: WZWSpec
    source_modular: ModularAudit
    dual_modular: ModularAudit
    map_bijective: bool
    vacuum_preserved: bool
    qdim_residual: float
    fusion_residual: int
    fusion_mismatches: int
    triples_checked: int
    raw_complement_vacuum_preserved: bool
    raw_complement_fusion_mismatches: int
    shuffled_map_fusion_mismatches: int
    passed: bool
    status: str

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


@dataclass
class NeuralLocalEvidence:
    """Local evidence from the Monte-Carlo Wakimoto machine.

    This is deliberately not primary-sector evidence.  It records only the
    measured stress-tensor central charge and Cartan affine level.
    """

    spec: WZWSpec
    c_measured: float
    c_error: float
    c_expected: float
    k_measured: float
    k_error: float
    c_pull: float
    k_pull: float
    passed: bool

    @staticmethod
    def from_mc(
        spec: WZWSpec,
        mc: Mapping[str, Any],
        *,
        max_pull: float = 5.0,
        relative_floor: float = 0.02,
    ) -> "NeuralLocalEvidence":
        c, ec = map(float, mc["cA"])
        khat, ek = map(float, mc["k_meas"])
        c_expected = float(mc["c_sugawara"])

        # A finite relative floor prevents a spuriously tiny quoted error from
        # turning a harmless finite-cutoff offset into an enormous pull.
        c_scale = max(abs(ec), relative_floor * max(1.0, abs(c_expected)))
        k_scale = max(abs(ek), relative_floor * max(1.0, abs(spec.level)))
        c_pull = (c - c_expected) / c_scale
        k_pull = (khat - spec.level) / k_scale
        passed = abs(c_pull) <= max_pull and abs(k_pull) <= max_pull
        return NeuralLocalEvidence(
            spec=spec,
            c_measured=c,
            c_error=ec,
            c_expected=c_expected,
            k_measured=khat,
            k_error=ek,
            c_pull=c_pull,
            k_pull=k_pull,
            passed=passed,
        )


@dataclass
class IntegratedBridgeAudit:
    target: LevelRankFusionAudit
    source_neural: NeuralLocalEvidence | None
    dual_neural: NeuralLocalEvidence | None
    primary_bridge_passed: bool | None
    grade: str
    passed: bool

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


class TargetFusionVerifier(Protocol):
    def audit_pair(self, source: WZWSpec, dual: WZWSpec) -> LevelRankFusionAudit:
        ...


class ExternalFusionVerifierAdapter:
    """Adapter for the existing SU(N) cominimal verifier or future B/D code.

    The callable must return a ``LevelRankFusionAudit``.  This avoids copying
    family-specific fixed-point/orbit logic into the Monte-Carlo code.
    """

    def __init__(self, audit_callable: Callable[[WZWSpec, WZWSpec], LevelRankFusionAudit]):
        self._audit_callable = audit_callable

    def audit_pair(self, source: WZWSpec, dual: WZWSpec) -> LevelRankFusionAudit:
        return self._audit_callable(source, dual)


class CTypeFusionBackend:
    """Exact C_n level-k modular and fusion backend."""

    def __init__(self, rank: int, level: int, *, tolerance: float = 1e-9):
        if rank < 1 or level < 1:
            raise ValueError("rank and level must be positive")
        self.rank = int(rank)
        self.level = int(level)
        self.tolerance = float(tolerance)
        self.spec = WZWSpec("C", rank, level)
        self.weights = self._enumerate_weights(rank, level)
        self.index_by_dynkin = {w.dynkin: i for i, w in enumerate(self.weights)}
        self.index_by_set = {w.shifted_set: i for i, w in enumerate(self.weights)}
        self.S = self._build_s_matrix()
        self._fusion_float: np.ndarray | None = None
        self._fusion_int: np.ndarray | None = None
        self._fusion_residual: float | None = None

    @staticmethod
    def _enumerate_weights(rank: int, level: int) -> list[CWeight]:
        weights: list[CWeight] = []
        for subset in itertools.combinations(range(1, rank + level + 1), rank):
            t = tuple(sorted(subset, reverse=True))
            dynkin = [t[i] - t[i + 1] - 1 for i in range(rank - 1)]
            dynkin.append(t[-1] - 1)
            lam = tuple(int(x) for x in dynkin)
            if min(lam) < 0 or sum(lam) > level:
                raise AssertionError(f"invalid C-weight reconstruction: {lam}, {t}")
            weights.append(CWeight(lam, t))
        weights.sort(key=lambda w: (sum(w.dynkin), w.dynkin))
        # Ensure vacuum is index zero; the Verlinde formula below relies on it.
        vac = next(i for i, w in enumerate(weights) if all(x == 0 for x in w.dynkin))
        weights[0], weights[vac] = weights[vac], weights[0]
        return weights

    def _build_s_matrix(self) -> np.ndarray:
        n, k = self.rank, self.level
        L = n + k + 1
        prefactor = ((-1) ** (n * (n - 1) // 2)) * (2.0 ** (n / 2.0)) * (L ** (-n / 2.0))
        S = np.empty((len(self.weights), len(self.weights)), dtype=np.complex128)
        for a, wa in enumerate(self.weights):
            for b, wb in enumerate(self.weights):
                mat = np.sin(np.pi * np.outer(wa.shifted_set, wb.shifted_set) / L)
                S[a, b] = prefactor * np.linalg.det(mat)
        return S

    @property
    def quantum_dimensions(self) -> np.ndarray:
        return np.real_if_close(self.S[:, 0] / self.S[0, 0]).astype(float)

    @property
    def fusion_tensor(self) -> np.ndarray:
        if self._fusion_int is None:
            S = self.S
            raw = np.einsum(
                "ax,bx,cx,x->abc",
                S,
                S,
                S.conj(),
                1.0 / S[0],
                optimize=True,
            )
            rounded = np.rint(raw.real).astype(np.int64)
            residual = float(np.max(np.abs(raw - rounded)))
            self._fusion_float = raw
            self._fusion_int = rounded
            self._fusion_residual = residual
        return self._fusion_int

    @property
    def fusion_integrality_residual(self) -> float:
        _ = self.fusion_tensor
        assert self._fusion_residual is not None
        return self._fusion_residual

    def simple_current(self, dynkin: Sequence[int]) -> tuple[int, ...]:
        """Order-two affine-diagram automorphism on finite C_n labels."""
        lam = tuple(int(x) for x in dynkin)
        if len(lam) != self.rank:
            raise ValueError("wrong Dynkin-label length")
        affine_zero = self.level - sum(lam)
        if affine_zero < 0:
            raise ValueError("weight is not integrable")
        if self.rank == 1:
            return (affine_zero,)
        return tuple(list(lam[-2::-1]) + [affine_zero])

    def modular_audit(self) -> ModularAudit:
        S = self.S
        p = len(self.weights)
        unitarity = float(np.max(np.abs(S @ S.conj().T - np.eye(p))))
        symmetry = float(np.max(np.abs(S - S.T)))
        # All finite-dimensional C_n representations are self-conjugate.
        s2 = float(np.max(np.abs(S @ S - np.eye(p))))
        N = self.fusion_tensor
        min_coeff = int(N.min())
        vacuum_residual = int(np.max(np.abs(N[0] - np.eye(p, dtype=np.int64))))

        assoc_residual = 0
        # Full associativity is inexpensive for the small ranks/levels used in
        # the current study.  For larger label sets, this can be replaced by a
        # deterministic sampled audit without changing the interface.
        fusion_mats = [N[a] for a in range(p)]
        for a in range(p):
            for b in range(p):
                lhs = fusion_mats[a] @ fusion_mats[b]
                rhs = sum((N[a, b, c] * fusion_mats[c] for c in range(p)), start=np.zeros((p, p), dtype=np.int64))
                assoc_residual = max(assoc_residual, int(np.max(np.abs(lhs - rhs))))

        passed = (
            unitarity <= self.tolerance
            and symmetry <= self.tolerance
            and s2 <= self.tolerance
            and self.fusion_integrality_residual <= self.tolerance
            and min_coeff >= 0
            and vacuum_residual == 0
            and assoc_residual == 0
        )
        return ModularAudit(
            n_labels=p,
            unitarity_residual=unitarity,
            symmetry_residual=symmetry,
            s2_residual=s2,
            verlinde_integrality_residual=self.fusion_integrality_residual,
            minimum_fusion_coefficient=min_coeff,
            vacuum_residual=vacuum_residual,
            associativity_residual=assoc_residual,
            passed=passed,
        )


class CTypeLevelRankVerifier:
    """Fusion verifier for C_n,k <-> C_k,n."""

    def __init__(self, *, tolerance: float = 1e-9):
        self.tolerance = float(tolerance)

    @staticmethod
    def _raw_complement_map(source: CTypeFusionBackend, dual: CTypeFusionBackend) -> list[int]:
        universe = set(range(1, source.rank + source.level + 1))
        mapping: list[int] = []
        for weight in source.weights:
            complement = tuple(sorted(universe.difference(weight.shifted_set), reverse=True))
            mapping.append(dual.index_by_set[complement])
        return mapping

    @staticmethod
    def _vacuum_normalized_map(
        source: CTypeFusionBackend,
        dual: CTypeFusionBackend,
        raw_map: Sequence[int],
    ) -> list[int]:
        mapping: list[int] = []
        for idx in raw_map:
            dual_weight = dual.weights[idx]
            twisted = dual.simple_current(dual_weight.dynkin)
            mapping.append(dual.index_by_dynkin[twisted])
        return mapping

    @staticmethod
    def _fusion_mismatch_count(
        source_fusion: np.ndarray,
        dual_fusion: np.ndarray,
        mapping: Sequence[int],
    ) -> tuple[int, int]:
        p = source_fusion.shape[0]
        mismatches = 0
        residual = 0
        for a in range(p):
            ma = mapping[a]
            for b in range(p):
                mb = mapping[b]
                for c in range(p):
                    d = int(source_fusion[a, b, c] - dual_fusion[ma, mb, mapping[c]])
                    if d != 0:
                        mismatches += 1
                        residual = max(residual, abs(d))
        return mismatches, residual

    def audit_pair(self, source: WZWSpec, dual: WZWSpec) -> LevelRankFusionAudit:
        if source.family != "C" or dual.family != "C":
            raise ValueError("CTypeLevelRankVerifier only accepts C-family theories")
        if source.rank != dual.level or source.level != dual.rank:
            raise ValueError("expected C_n,k <-> C_k,n")

        left = CTypeFusionBackend(source.rank, source.level, tolerance=self.tolerance)
        right = CTypeFusionBackend(dual.rank, dual.level, tolerance=self.tolerance)
        left_audit = left.modular_audit()
        right_audit = right.modular_audit()

        raw = self._raw_complement_map(left, right)
        theta = self._vacuum_normalized_map(left, right, raw)
        bijective = len(set(theta)) == len(theta) == len(right.weights)
        vacuum_preserved = theta[0] == 0
        raw_vacuum_preserved = raw[0] == 0

        qdim_residual = float(
            np.max(np.abs(left.quantum_dimensions - right.quantum_dimensions[np.asarray(theta)]))
        )
        mismatches, fusion_residual = self._fusion_mismatch_count(
            left.fusion_tensor, right.fusion_tensor, theta
        )
        raw_mismatches, _ = self._fusion_mismatch_count(
            left.fusion_tensor, right.fusion_tensor, raw
        )

        # Deterministic negative control: swap two non-vacuum images.
        shuffled = list(theta)
        if len(shuffled) > 2:
            shuffled[1], shuffled[2] = shuffled[2], shuffled[1]
        shuffled_mismatches, _ = self._fusion_mismatch_count(
            left.fusion_tensor, right.fusion_tensor, shuffled
        )

        passed = (
            left_audit.passed
            and right_audit.passed
            and bijective
            and vacuum_preserved
            and qdim_residual <= self.tolerance
            and fusion_residual == 0
            and mismatches == 0
            and (not raw_vacuum_preserved)
            and raw_mismatches > 0
            and shuffled_mismatches > 0
        )
        status = "C_LEVEL_RANK_TARGET_FUSION_CERTIFIED" if passed else "C_LEVEL_RANK_TARGET_FUSION_FAILED"
        return LevelRankFusionAudit(
            source=source,
            dual=dual,
            source_modular=left_audit,
            dual_modular=right_audit,
            map_bijective=bijective,
            vacuum_preserved=vacuum_preserved,
            qdim_residual=qdim_residual,
            fusion_residual=fusion_residual,
            fusion_mismatches=mismatches,
            triples_checked=len(left.weights) ** 3,
            raw_complement_vacuum_preserved=raw_vacuum_preserved,
            raw_complement_fusion_mismatches=raw_mismatches,
            shuffled_map_fusion_mismatches=shuffled_mismatches,
            passed=passed,
            status=status,
        )


def integrate_evidence(
    target: LevelRankFusionAudit,
    *,
    source_neural: NeuralLocalEvidence | None = None,
    dual_neural: NeuralLocalEvidence | None = None,
    primary_bridge_passed: bool | None = None,
) -> IntegratedBridgeAudit:
    """Combine target fusion with neural evidence without overstating provenance."""
    if not target.passed:
        return IntegratedBridgeAudit(
            target=target,
            source_neural=source_neural,
            dual_neural=dual_neural,
            primary_bridge_passed=primary_bridge_passed,
            grade="TARGET_FUSION_FAILED",
            passed=False,
        )

    local_present = source_neural is not None and dual_neural is not None
    local_pass = bool(local_present and source_neural.passed and dual_neural.passed)

    if primary_bridge_passed is True and local_pass:
        grade = "PRIMARY_BRIDGE_QUALIFIED_TARGET_FUSION_CERTIFIED"
        passed = True
    elif local_pass:
        # Central charge + Cartan level are meaningful neural diagnostics, but
        # they do not identify the full integrable primary category.
        grade = "NEURAL_LOCAL_DIAGNOSTICS_PLUS_TARGET_FUSION_CERTIFIED"
        passed = True
    else:
        grade = "TARGET_FUSION_ONLY_CERTIFIED"
        passed = True

    return IntegratedBridgeAudit(
        target=target,
        source_neural=source_neural,
        dual_neural=dual_neural,
        primary_bridge_passed=primary_bridge_passed,
        grade=grade,
        passed=passed,
    )


def run_c_target_audit(n: int, k: int) -> LevelRankFusionAudit:
    verifier = CTypeLevelRankVerifier()
    return verifier.audit_pair(WZWSpec("C", n, k), WZWSpec("C", k, n))


def run_c_wakimoto_bridge(
    n: int,
    k: int,
    *,
    primary_bridge_passed: bool | None = None,
    wakimoto_kwargs: Mapping[str, Any] | None = None,
) -> IntegratedBridgeAudit:
    """Run the C-type target audit and attach Wakimoto MC local evidence.

    ``Wakimoto_claude.py`` must be importable from the current Python path.
    The function deliberately does not infer primary-sector evidence from
    central charge or Cartan-current measurements.
    """
    import Wakimoto_claude as W  # local optional dependency

    kwargs = dict(wakimoto_kwargs or {})
    kwargs.setdefault("make_plots", False)
    left_g, _, left_mc = W.run_general("C", n, k, **kwargs)
    right_g, _, right_mc = W.run_general("C", k, n, **kwargs)
    _ = left_g, right_g

    source = WZWSpec("C", n, k)
    dual = WZWSpec("C", k, n)
    target = CTypeLevelRankVerifier().audit_pair(source, dual)
    left_evidence = NeuralLocalEvidence.from_mc(source, left_mc)
    right_evidence = NeuralLocalEvidence.from_mc(dual, right_mc)
    return integrate_evidence(
        target,
        source_neural=left_evidence,
        dual_neural=right_evidence,
        primary_bridge_passed=primary_bridge_passed,
    )


def _print_target(result: LevelRankFusionAudit) -> None:
    print(f"{result.source.label} <-> {result.dual.label}")
    print(f"status: {result.status}")
    print(f"labels: {result.source_modular.n_labels} / {result.dual_modular.n_labels}")
    print(f"unitarity residuals: {result.source_modular.unitarity_residual:.3e}, "
          f"{result.dual_modular.unitarity_residual:.3e}")
    print(f"Verlinde residuals: {result.source_modular.verlinde_integrality_residual:.3e}, "
          f"{result.dual_modular.verlinde_integrality_residual:.3e}")
    print(f"theta bijective/vacuum: {result.map_bijective}/{result.vacuum_preserved}")
    print(f"qdim residual: {result.qdim_residual:.3e}")
    print(f"fusion: {result.fusion_mismatches} mismatches / {result.triples_checked} triples")
    print(f"raw complement control: vacuum={result.raw_complement_vacuum_preserved}, "
          f"fusion mismatches={result.raw_complement_fusion_mismatches}")
    print(f"shuffled-map control mismatches: {result.shuffled_map_fusion_mismatches}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--family", default="C", choices=["C"])
    parser.add_argument("--rank", type=int, default=2)
    parser.add_argument("--level", type=int, default=3)
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()

    result = run_c_target_audit(args.rank, args.level)
    _print_target(result)
    if args.json is not None:
        args.json.write_text(json.dumps(result.to_dict(), indent=2))
        print(f"wrote {args.json}")
    raise SystemExit(0 if result.passed else 1)


# ---------------------------------------------------------------------------
# VerifierResult adapter (new; not part of the ported source).
# ---------------------------------------------------------------------------

def to_verifier_results(audit: LevelRankFusionAudit) -> list[VerifierResult]:
    """Decompose a ``LevelRankFusionAudit`` into modular + categorical gates.

    Modular data (S-matrix unitarity/symmetry/self-conjugacy, Verlinde
    integrality, per-backend vacuum/associativity) is reported once per side
    as the ``modular`` layer.  The vacuum-normalized-complement map and its
    fusion-tensor comparison -- including the raw-complement and shuffled-map
    negative controls -- is reported as the ``categorical`` layer, since this
    is precisely the fusion-ring-homomorphism / Verlinde-reconstruction
    comparison the categorical gate is defined to check.
    """
    results: list[VerifierResult] = []
    for side_name, spec, modular in (
        ("source", audit.source, audit.source_modular),
        ("dual", audit.dual, audit.dual_modular),
    ):
        results.append(
            VerifierResult(
                name=f"c_type_modular[{spec.label}]",
                layer="modular",
                passed=modular.passed,
                status="MODULAR_DATA_CONSISTENT" if modular.passed else "MODULAR_DATA_FAILED",
                inputs={"side": side_name, "family": spec.family, "rank": spec.rank, "level": spec.level},
                observables={"n_labels": modular.n_labels},
                expected={
                    "unitarity_residual": 0.0,
                    "symmetry_residual": 0.0,
                    "s2_residual": 0.0,
                    "verlinde_integrality_residual": 0.0,
                    "vacuum_residual": 0,
                    "associativity_residual": 0,
                },
                residuals={
                    "unitarity_residual": modular.unitarity_residual,
                    "symmetry_residual": modular.symmetry_residual,
                    "s2_residual": modular.s2_residual,
                    "verlinde_integrality_residual": modular.verlinde_integrality_residual,
                    "vacuum_residual": modular.vacuum_residual,
                    "associativity_residual": modular.associativity_residual,
                    "minimum_fusion_coefficient": modular.minimum_fusion_coefficient,
                },
                tolerances={},
                diagnostics={},
                provenance="ported from levelrank_fusion_bridge.CTypeFusionBackend.modular_audit",
            )
        )

    categorical_passed = (
        audit.map_bijective
        and audit.vacuum_preserved
        and audit.fusion_mismatches == 0
        and (not audit.raw_complement_vacuum_preserved)
        and audit.raw_complement_fusion_mismatches > 0
        and audit.shuffled_map_fusion_mismatches > 0
    )
    results.append(
        VerifierResult(
            name=f"c_type_fusion[{audit.source.label}<->{audit.dual.label}]",
            layer="categorical",
            passed=categorical_passed,
            status=audit.status,
            inputs={"source": dataclasses.asdict(audit.source), "dual": dataclasses.asdict(audit.dual)},
            observables={
                "map_bijective": audit.map_bijective,
                "vacuum_preserved": audit.vacuum_preserved,
                "qdim_residual": audit.qdim_residual,
                "triples_checked": audit.triples_checked,
            },
            expected={"fusion_mismatches": 0, "qdim_residual": 0.0},
            residuals={"fusion_mismatches": audit.fusion_mismatches, "qdim_residual": audit.qdim_residual},
            tolerances={},
            diagnostics={
                "vacuum_normalized_complement_correction": (
                    "The raw subset-complement map does not send vacuum to vacuum "
                    "(raw_complement_vacuum_preserved="
                    f"{audit.raw_complement_vacuum_preserved}); the certified map "
                    "composes it with the order-two center simple current on the "
                    "dual side."
                ),
                "raw_complement_negative_control": {
                    "vacuum_preserved": audit.raw_complement_vacuum_preserved,
                    "fusion_mismatches": audit.raw_complement_fusion_mismatches,
                    "control_fails_as_expected": (not audit.raw_complement_vacuum_preserved)
                    and audit.raw_complement_fusion_mismatches > 0,
                },
                "shuffled_map_negative_control": {
                    "fusion_mismatches": audit.shuffled_map_fusion_mismatches,
                    "control_fails_as_expected": audit.shuffled_map_fusion_mismatches > 0,
                },
            },
            provenance="ported from levelrank_fusion_bridge.CTypeLevelRankVerifier.audit_pair",
        )
    )
    return results


if __name__ == "__main__":
    main()
