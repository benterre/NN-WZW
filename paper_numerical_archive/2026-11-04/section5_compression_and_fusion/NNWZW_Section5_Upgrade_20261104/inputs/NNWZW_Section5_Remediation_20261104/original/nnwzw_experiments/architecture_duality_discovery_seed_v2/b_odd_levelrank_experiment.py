#!/usr/bin/env python3
"""B-type odd-level WZW level-rank calibration experiment.

This is an exact target modular/fusion experiment for

    (B_n)_{2k+1}  <->  (B_k)_{2n+1}

following the orbit maps of Fuchs--Schweigert, hep-th/9307107, section 3.
It deliberately separates established modular/orbit identities from the
experimental question of which orbit-level fusion normalization is invariant
when spinor fixed points are exchanged with length-two orbits.

The code:
  * enumerates all integrable B_n weights at odd level;
  * constructs the determinant Kac--Peterson S matrix;
  * computes the full Verlinde tensor;
  * forms order-two simple-current orbits;
  * implements the tensor and spinor subset maps separately;
  * checks family-specific S-matrix and quantum-dimension relations;
  * compares several candidate orbit-fusion normalizations sector by sector;
  * includes wrong-map negative controls.

This is a target-theory calibration backend.  It is not by itself neural
primary/fusion evidence.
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


@dataclass(frozen=True, order=True)
class BSpec:
    rank: int
    odd_level: int

    def __post_init__(self) -> None:
        if self.rank < 2:
            raise ValueError("B-type experiment currently requires rank >= 2")
        if self.odd_level < 1 or self.odd_level % 2 != 1:
            raise ValueError("level must be a positive odd integer")

    @property
    def half_level_parameter(self) -> int:
        return (self.odd_level - 1) // 2

    @property
    def label(self) -> str:
        return f"B{self.rank}_{self.odd_level}"


@dataclass(frozen=True)
class BWeight:
    dynkin: tuple[int, ...]
    parity: int
    ell_shifted: tuple[float, ...]
    ell_tilde: tuple[int, ...]

    @property
    def sector(self) -> str:
        return "tensor" if self.parity == 0 else "spinor"


@dataclass(frozen=True)
class BOrbit:
    member_indices: tuple[int, ...]
    representative_index: int
    sector: str
    subset: tuple[int, ...]
    fixed: bool

    @property
    def size(self) -> int:
        return len(self.member_indices)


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
class FusionNormalizationAudit:
    name: str
    all_max_residual: float
    all_mismatches: int
    tensor_only_max_residual: float
    tensor_only_mismatches: int
    sector_residuals: dict[str, float]
    sector_mismatches: dict[str, int]


@dataclass
class BOddLevelRankAudit:
    source: BSpec
    dual: BSpec
    source_modular: ModularAudit
    dual_modular: ModularAudit
    source_orbits: int
    dual_orbits: int
    source_tensor_orbits: int
    source_spinor_orbits: int
    map_bijective: bool
    vacuum_preserved: bool
    sector_preserved: bool
    fixed_length_exchange_passed: bool
    tensor_qdim_residual: float
    spinor_qdim_scaling_residual: float
    tensor_tensor_s_residual: float
    tensor_spinor_abs_s_residual: float
    spinor_tensor_abs_s_residual: float
    spinor_zero_pattern_violations: int
    fusion_normalizations: list[FusionNormalizationAudit]
    wrong_reflection_map_mismatches: int
    status: str
    passed_modular_orbit_layer: bool

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


class BTypeOddFusionBackend:
    """Exact B_n WZW backend at odd level 2k+1."""

    def __init__(self, rank: int, odd_level: int, *, tolerance: float = 1e-9):
        self.spec = BSpec(rank, odd_level)
        self.rank = rank
        self.level = odd_level
        self.k = self.spec.half_level_parameter
        self.tolerance = float(tolerance)
        self.weights = self._enumerate_weights()
        self.index_by_dynkin = {w.dynkin: i for i, w in enumerate(self.weights)}
        self.S = self._build_s_matrix()
        self._fusion_int: np.ndarray | None = None
        self._fusion_residual: float | None = None
        self.orbits, self.orbit_index_by_weight = self._build_orbits()
        self.orbit_index_by_key = {
            (o.sector, o.subset): i for i, o in enumerate(self.orbits)
        }

    def _integrability_cost(self, dynkin: Sequence[int]) -> int:
        # (lambda, theta) for B_n with long-root normalization theta=e1+e2.
        if self.rank == 2:
            return int(dynkin[0] + dynkin[1])
        return int(dynkin[0] + 2 * sum(dynkin[1:-1]) + dynkin[-1])

    def _ell_data(self, dynkin: Sequence[int]) -> tuple[int, tuple[float, ...], tuple[int, ...]]:
        lam = tuple(int(x) for x in dynkin)
        parity = lam[-1] % 2
        shifted: list[float] = []
        tilde: list[int] = []
        for i in range(self.rank):
            # ell_i(lambda+rho) = sum_{j=i}^{n-2}(lambda_j+1)
            #                      + (lambda_n+1)/2.
            tail = sum(lam[i : self.rank - 1]) + (self.rank - 1 - i)
            value = tail + 0.5 * (lam[-1] + 1)
            shifted.append(float(value))
            t = value + 0.5 * (1 - parity)
            if abs(t - round(t)) > 1e-12:
                raise AssertionError("tilde ell must be integral")
            tilde.append(int(round(t)))
        return parity, tuple(shifted), tuple(tilde)

    def _enumerate_weights(self) -> list[BWeight]:
        # A safe coordinate bound is the level itself.
        weights: list[BWeight] = []
        for dynkin in itertools.product(range(self.level + 1), repeat=self.rank):
            if self._integrability_cost(dynkin) <= self.level:
                parity, ell, tilde = self._ell_data(dynkin)
                weights.append(BWeight(tuple(dynkin), parity, ell, tilde))
        weights.sort(key=lambda w: (sum(w.dynkin), w.dynkin))
        vac = next(i for i, w in enumerate(weights) if all(x == 0 for x in w.dynkin))
        weights[0], weights[vac] = weights[vac], weights[0]
        return weights

    def simple_current(self, dynkin: Sequence[int]) -> tuple[int, ...]:
        lam = tuple(int(x) for x in dynkin)
        if len(lam) != self.rank:
            raise ValueError("wrong Dynkin-label length")
        affine_zero = self.level - self._integrability_cost(lam)
        if affine_zero < 0:
            raise ValueError("weight is not integrable")
        return (affine_zero,) + lam[1:]

    def _build_s_matrix(self) -> np.ndarray:
        n, k = self.rank, self.k
        prefactor = ((-1) ** (n * (n - 1) // 2)) * (2.0 ** (n / 2.0 - 1.0)) * ((k + n) ** (-n / 2.0))
        p = len(self.weights)
        S = np.empty((p, p), dtype=np.complex128)
        for a, wa in enumerate(self.weights):
            xa = np.asarray(wa.ell_shifted, dtype=float)
            for b, wb in enumerate(self.weights):
                xb = np.asarray(wb.ell_shifted, dtype=float)
                mat = np.sin(np.pi * np.outer(xa, xb) / (k + n))
                S[a, b] = prefactor * np.linalg.det(mat)
        return S

    @property
    def fusion_tensor(self) -> np.ndarray:
        if self._fusion_int is None:
            raw = np.einsum(
                "ax,bx,cx,x->abc",
                self.S,
                self.S,
                self.S.conj(),
                1.0 / self.S[0],
                optimize=True,
            )
            rounded = np.rint(raw.real).astype(np.int64)
            self._fusion_residual = float(np.max(np.abs(raw - rounded)))
            self._fusion_int = rounded
        return self._fusion_int

    @property
    def fusion_integrality_residual(self) -> float:
        _ = self.fusion_tensor
        assert self._fusion_residual is not None
        return self._fusion_residual

    @property
    def quantum_dimensions(self) -> np.ndarray:
        return np.real_if_close(self.S[:, 0] / self.S[0, 0]).astype(float)

    def _canonical_orbit_representative(self, member_indices: Iterable[int]) -> int:
        members = tuple(member_indices)
        bound = self.rank + self.k
        eligible = [i for i in members if self.weights[i].ell_tilde[0] <= bound]
        if not eligible:
            raise AssertionError("no canonical B-orbit representative")
        # Fixed points have one member.  For safety use lexicographic tie-break.
        return min(eligible, key=lambda i: self.weights[i].dynkin)

    def _build_orbits(self) -> tuple[list[BOrbit], dict[int, int]]:
        seen: set[int] = set()
        orbits: list[BOrbit] = []
        orbit_index_by_weight: dict[int, int] = {}
        for i, weight in enumerate(self.weights):
            if i in seen:
                continue
            j_dynkin = self.simple_current(weight.dynkin)
            j = self.index_by_dynkin[j_dynkin]
            members = tuple(sorted({i, j}))
            rep = self._canonical_orbit_representative(members)
            rw = self.weights[rep]
            subset = tuple(sorted(rw.ell_tilde, reverse=True))
            if len(set(subset)) != self.rank:
                raise AssertionError(f"non-distinct B subset for {rw.dynkin}: {subset}")
            if min(subset) < 1 or max(subset) > self.rank + self.k:
                raise AssertionError(f"B subset out of range: {subset}")
            orbit = BOrbit(
                member_indices=members,
                representative_index=rep,
                sector=rw.sector,
                subset=subset,
                fixed=(len(members) == 1),
            )
            oi = len(orbits)
            orbits.append(orbit)
            for m in members:
                seen.add(m)
                orbit_index_by_weight[m] = oi
        orbits.sort(key=lambda o: (o.sector, o.subset, o.member_indices))
        # Sorting changes orbit indices; rebuild mapping.
        orbit_index_by_weight = {}
        for oi, orbit in enumerate(orbits):
            for m in orbit.member_indices:
                orbit_index_by_weight[m] = oi
        return orbits, orbit_index_by_weight

    def modular_audit(self) -> ModularAudit:
        p = len(self.weights)
        S = self.S
        unitarity = float(np.max(np.abs(S @ S.conj().T - np.eye(p))))
        symmetry = float(np.max(np.abs(S - S.T)))
        s2 = float(np.max(np.abs(S @ S - np.eye(p))))
        N = self.fusion_tensor
        min_coeff = int(N.min())
        vacuum_residual = int(np.max(np.abs(N[0] - np.eye(p, dtype=np.int64))))

        assoc_residual = 0
        mats = [N[a] for a in range(p)]
        for a in range(p):
            for b in range(p):
                lhs = mats[a] @ mats[b]
                rhs = sum(
                    (N[a, b, c] * mats[c] for c in range(p)),
                    start=np.zeros((p, p), dtype=np.int64),
                )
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

    def orbit_total(self, a: int, b: int, c: int) -> int:
        oa, ob, oc = self.orbits[a], self.orbits[b], self.orbits[c]
        N = self.fusion_tensor
        total = 0
        for x in oa.member_indices:
            for y in ob.member_indices:
                for z in oc.member_indices:
                    total += int(N[x, y, z])
        return total

    def orbit_fusion_value(self, a: int, b: int, c: int, normalization: str) -> float:
        oa, ob, oc = self.orbits[a], self.orbits[b], self.orbits[c]
        total = float(self.orbit_total(a, b, c))
        if normalization == "raw_sum":
            return total
        if normalization == "input_average":
            return total / (oa.size * ob.size)
        if normalization == "output_average":
            return total / oc.size
        if normalization == "sqrt_orbit_basis":
            return total / math.sqrt(oa.size * ob.size * oc.size)
        if normalization == "all_average":
            return total / (oa.size * ob.size * oc.size)
        raise ValueError(f"unknown normalization: {normalization}")


class BOddLevelRankExperiment:
    NORMALIZATIONS = (
        "raw_sum",
        "input_average",
        "output_average",
        "sqrt_orbit_basis",
        "all_average",
    )

    def __init__(self, *, tolerance: float = 1e-9):
        self.tolerance = float(tolerance)

    @staticmethod
    def _orbit_map(source: BTypeOddFusionBackend, dual: BTypeOddFusionBackend) -> list[int]:
        universe = set(range(1, source.rank + source.k + 1))
        mapping: list[int] = []
        L = source.rank + source.k
        for orbit in source.orbits:
            complement = universe.difference(orbit.subset)
            if orbit.sector == "spinor":
                target_subset = tuple(sorted(complement, reverse=True))
            else:
                target_subset = tuple(sorted((L + 1 - x for x in complement), reverse=True))
            mapping.append(dual.orbit_index_by_key[(orbit.sector, target_subset)])
        return mapping

    @staticmethod
    def _wrong_uniform_complement_map(source: BTypeOddFusionBackend, dual: BTypeOddFusionBackend) -> list[int]:
        """Negative control: use raw complement for both tensor and spinor sectors."""
        universe = set(range(1, source.rank + source.k + 1))
        mapping: list[int] = []
        for orbit in source.orbits:
            target_subset = tuple(sorted(universe.difference(orbit.subset), reverse=True))
            key = (orbit.sector, target_subset)
            # The key always exists because every subset labels one orbit in each sector.
            mapping.append(dual.orbit_index_by_key[key])
        return mapping

    @staticmethod
    def _representative_s(backend: BTypeOddFusionBackend, oa: int, ob: int) -> complex:
        a = backend.orbits[oa].representative_index
        b = backend.orbits[ob].representative_index
        return backend.S[a, b]

    def _fusion_normalization_audit(
        self,
        source: BTypeOddFusionBackend,
        dual: BTypeOddFusionBackend,
        mapping: Sequence[int],
        normalization: str,
    ) -> FusionNormalizationAudit:
        residuals: dict[str, float] = {}
        mismatches: dict[str, int] = {}
        all_res = 0.0
        all_mismatch = 0
        tensor_res = 0.0
        tensor_mismatch = 0

        for a, oa in enumerate(source.orbits):
            for b, ob in enumerate(source.orbits):
                for c, oc in enumerate(source.orbits):
                    sector_key = f"{oa.sector[0]}{ob.sector[0]}->{oc.sector[0]}"
                    left = source.orbit_fusion_value(a, b, c, normalization)
                    right = dual.orbit_fusion_value(mapping[a], mapping[b], mapping[c], normalization)
                    d = abs(left - right)
                    all_res = max(all_res, d)
                    if d > self.tolerance:
                        all_mismatch += 1
                    residuals[sector_key] = max(residuals.get(sector_key, 0.0), d)
                    if d > self.tolerance:
                        mismatches[sector_key] = mismatches.get(sector_key, 0) + 1
                    else:
                        mismatches.setdefault(sector_key, 0)
                    if oa.sector == ob.sector == oc.sector == "tensor":
                        tensor_res = max(tensor_res, d)
                        if d > self.tolerance:
                            tensor_mismatch += 1

        return FusionNormalizationAudit(
            name=normalization,
            all_max_residual=all_res,
            all_mismatches=all_mismatch,
            tensor_only_max_residual=tensor_res,
            tensor_only_mismatches=tensor_mismatch,
            sector_residuals=residuals,
            sector_mismatches=mismatches,
        )

    def audit_pair(self, n: int, k: int) -> BOddLevelRankAudit:
        source = BTypeOddFusionBackend(n, 2 * k + 1, tolerance=self.tolerance)
        dual = BTypeOddFusionBackend(k, 2 * n + 1, tolerance=self.tolerance)
        source_audit = source.modular_audit()
        dual_audit = dual.modular_audit()
        mapping = self._orbit_map(source, dual)

        bijective = len(mapping) == len(dual.orbits) and len(set(mapping)) == len(mapping)
        source_vac_orbit = source.orbit_index_by_weight[0]
        dual_vac_orbit = dual.orbit_index_by_weight[0]
        vacuum_preserved = mapping[source_vac_orbit] == dual_vac_orbit
        sector_preserved = all(
            source.orbits[a].sector == dual.orbits[mapping[a]].sector
            for a in range(len(mapping))
        )

        fixed_exchange = True
        for a, oa in enumerate(source.orbits):
            ob = dual.orbits[mapping[a]]
            if oa.sector == "tensor":
                fixed_exchange &= (not oa.fixed) and (not ob.fixed)
            else:
                fixed_exchange &= (oa.fixed != ob.fixed)

        tensor_qdim_residual = 0.0
        spinor_qdim_scaling_residual = 0.0
        tt_s = 0.0
        ts_s = 0.0
        st_s = 0.0
        zero_violations = 0

        ql = source.quantum_dimensions
        qr = dual.quantum_dimensions
        for a, oa in enumerate(source.orbits):
            ob = dual.orbits[mapping[a]]
            ia = oa.representative_index
            ib = ob.representative_index
            if oa.sector == "tensor":
                tensor_qdim_residual = max(tensor_qdim_residual, abs(ql[ia] - qr[ib]))
            else:
                # Eq. (3.29): qdim(source)/qdim(dual)=2^(f(source)-1/2)
                expected_ratio = 2.0 ** ((1 if oa.fixed else 0) - 0.5)
                spinor_qdim_scaling_residual = max(
                    spinor_qdim_scaling_residual,
                    abs(ql[ia] / qr[ib] - expected_ratio),
                )

        for a, oa in enumerate(source.orbits):
            for b, ob in enumerate(source.orbits):
                left = self._representative_s(source, a, b)
                right = self._representative_s(dual, mapping[a], mapping[b])
                if oa.sector == ob.sector == "tensor":
                    tt_s = max(tt_s, abs(left - right))
                elif oa.sector == "tensor" and ob.sector == "spinor":
                    scale = 2.0 ** ((1 if ob.fixed else 0) - 0.5)
                    ts_s = max(ts_s, abs(abs(left) - scale * abs(right)))
                elif oa.sector == "spinor" and ob.sector == "tensor":
                    scale = 2.0 ** ((1 if oa.fixed else 0) - 0.5)
                    st_s = max(st_s, abs(abs(left) - scale * abs(right)))
                else:
                    # Eq. (3.30): fixed/length-two mixed pairs vanish on both sides.
                    if oa.fixed != ob.fixed:
                        if abs(left) > self.tolerance or abs(right) > self.tolerance:
                            zero_violations += 1

        fusion_audits = [
            self._fusion_normalization_audit(source, dual, mapping, name)
            for name in self.NORMALIZATIONS
        ]

        wrong = self._wrong_uniform_complement_map(source, dual)
        # Use the input-average observable as the established SU-style control metric.
        wrong_mismatches = self._fusion_normalization_audit(
            source, dual, wrong, "input_average"
        ).all_mismatches

        modular_orbit_passed = (
            source_audit.passed
            and dual_audit.passed
            and bijective
            and vacuum_preserved
            and sector_preserved
            and fixed_exchange
            and tensor_qdim_residual <= self.tolerance
            and spinor_qdim_scaling_residual <= self.tolerance
            and tt_s <= self.tolerance
            and ts_s <= self.tolerance
            and st_s <= self.tolerance
            and zero_violations == 0
            and wrong_mismatches > 0
        )

        return BOddLevelRankAudit(
            source=source.spec,
            dual=dual.spec,
            source_modular=source_audit,
            dual_modular=dual_audit,
            source_orbits=len(source.orbits),
            dual_orbits=len(dual.orbits),
            source_tensor_orbits=sum(o.sector == "tensor" for o in source.orbits),
            source_spinor_orbits=sum(o.sector == "spinor" for o in source.orbits),
            map_bijective=bijective,
            vacuum_preserved=vacuum_preserved,
            sector_preserved=sector_preserved,
            fixed_length_exchange_passed=fixed_exchange,
            tensor_qdim_residual=tensor_qdim_residual,
            spinor_qdim_scaling_residual=spinor_qdim_scaling_residual,
            tensor_tensor_s_residual=tt_s,
            tensor_spinor_abs_s_residual=ts_s,
            spinor_tensor_abs_s_residual=st_s,
            spinor_zero_pattern_violations=zero_violations,
            fusion_normalizations=fusion_audits,
            wrong_reflection_map_mismatches=wrong_mismatches,
            status=(
                "B_ODD_LEVEL_ORTHONORMAL_ORBIT_FUSION_CERTIFIED"
                if modular_orbit_passed and any(
                    f.name == "sqrt_orbit_basis" and f.all_mismatches == 0
                    for f in fusion_audits
                )
                else "B_ODD_LEVEL_CALIBRATION_FAILED"
            ),
            passed_modular_orbit_layer=modular_orbit_passed,
        )


def _summary(audit: BOddLevelRankAudit) -> str:
    lines = [
        f"{audit.source.label} <-> {audit.dual.label}",
        f"labels: {audit.source_modular.n_labels} <-> {audit.dual_modular.n_labels}",
        f"orbits: {audit.source_orbits} <-> {audit.dual_orbits}",
        f"modular/orbit layer: {'PASS' if audit.passed_modular_orbit_layer else 'FAIL'}",
        f"tensor qdim residual: {audit.tensor_qdim_residual:.3e}",
        f"spinor qdim scaling residual: {audit.spinor_qdim_scaling_residual:.3e}",
        f"TT S residual: {audit.tensor_tensor_s_residual:.3e}",
        f"TS |S| residual: {audit.tensor_spinor_abs_s_residual:.3e}",
        f"ST |S| residual: {audit.spinor_tensor_abs_s_residual:.3e}",
        f"spinor zero-pattern violations: {audit.spinor_zero_pattern_violations}",
        f"wrong-map mismatches: {audit.wrong_reflection_map_mismatches}",
    ]
    for f in audit.fusion_normalizations:
        lines.append(
            f"fusion[{f.name}]: all mismatches={f.all_mismatches}, "
            f"tensor-only mismatches={f.tensor_only_mismatches}, "
            f"max residual={f.all_max_residual:.3e}"
        )
    lines.append(f"status: {audit.status}")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rank", type=int, default=2, help="source B_n rank n")
    parser.add_argument("--dual-rank", type=int, default=3, help="dual B_k rank k")
    parser.add_argument("--tolerance", type=float, default=1e-9)
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()

    audit = BOddLevelRankExperiment(tolerance=args.tolerance).audit_pair(
        args.rank, args.dual_rank
    )
    print(_summary(audit))
    if args.json:
        args.json.write_text(json.dumps(audit.to_dict(), indent=2) + "\n")


if __name__ == "__main__":
    main()
