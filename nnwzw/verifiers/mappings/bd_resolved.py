#!/usr/bin/env python3
"""Resolved B-even / D-odd WZW level-rank fusion experiment.

Ported verbatim (math and structure unchanged) from
``nnwzw_experiments/architecture_duality_discovery_seed_v2/bd_resolved_levelrank_experiment.py``.
See docs/PRE_DISCOVERY_VERIFIER_PROVENANCE.md for the full provenance record.
Only the trailing ``to_verifier_results`` adapter is new.

Implements the finite target-theory correspondence

    (B_k)_{2n}  <->  (D_n)_{2k+1}

in the orbit language of Fuchs--Schweigert, hep-th/9307107, section 4.
The map is not a bijection on ordinary simple-current orbits:

* a spinor-symmetric D orbit maps to a non-fixed B tensor orbit;
* a spinor-conjugate pair of D orbits maps to a fixed B tensor orbit.

The script therefore constructs *resolved D packets* and compares them with
B tensor orbits.  It discovers/checks the integer resolved-fusion identity

  M_B(A,B;C) = 1/(|A||B|) sum_{a in A,b in B,c in C} N^B_{ab}{}^c

               = 1/(4 |P_C|) sum_{x in P_A,y in P_B,z in P_C} N^D_{xy}{}^z
               = M_D(P_A,P_B;P_C),

where |P_C| counts full D primaries in the resolved packet and 4 is the
order of the D simple-current group at odd level.

This is an exact/numerical target modular-fusion experiment.  It is not by
itself neural primary/fusion evidence.

The B-side normalization (input-orbit average, 1/(|A||B|)) and the D-side
normalization (output-packet average, 1/(4|P_C|)) are genuinely different
conventions from each other AND from the orthonormal (sqrt-orbit-basis)
normalization used by the odd-B/B correspondence in ``b_odd.py`` -- do not
conflate the three.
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

from ..result import VerifierResult


@dataclass(frozen=True, order=True)
class BDEvenOddSpec:
    b_rank: int
    half_b_level: int

    def __post_init__(self) -> None:
        if self.b_rank < 2:
            raise ValueError("B rank must be at least 2")
        if self.half_b_level < 3:
            # D_2 is not simple; start at D_3.
            raise ValueError("half B level n must be at least 3")

    @property
    def b_level(self) -> int:
        return 2 * self.half_b_level

    @property
    def d_rank(self) -> int:
        return self.half_b_level

    @property
    def d_level(self) -> int:
        return 2 * self.b_rank + 1

    @property
    def label(self) -> str:
        return f"B{self.b_rank}_{self.b_level}__D{self.d_rank}_{self.d_level}"


@dataclass(frozen=True)
class BWeight:
    dynkin: tuple[int, ...]
    parity: int
    ell_shifted: tuple[float, ...]
    subset: tuple[int, ...]

    @property
    def sector(self) -> str:
        return "tensor" if self.parity == 0 else "spinor"


@dataclass(frozen=True)
class BOrbit:
    member_indices: tuple[int, ...]
    representative_index: int
    subset: tuple[int, ...]
    fixed: bool

    @property
    def size(self) -> int:
        return len(self.member_indices)


@dataclass(frozen=True)
class DWeight:
    dynkin: tuple[int, ...]
    ell_shifted: tuple[float, ...]


@dataclass(frozen=True)
class DOrbit:
    member_indices: tuple[int, ...]
    representative_index: int
    spinor_symmetric: bool

    @property
    def size(self) -> int:
        return len(self.member_indices)


@dataclass(frozen=True)
class DResolvedPacket:
    orbit_indices: tuple[int, ...]
    member_indices: tuple[int, ...]
    representative_orbit_index: int
    spinor_symmetric: bool

    @property
    def size(self) -> int:
        return len(self.member_indices)

    @property
    def multiplicity(self) -> int:
        return len(self.orbit_indices)


@dataclass
class ModularAudit:
    n_labels: int
    unitarity_residual: float
    symmetry_residual: float
    charge_conjugation_residual: float
    verlinde_integrality_residual: float
    minimum_fusion_coefficient: int
    vacuum_residual: int
    simple_current_count: int
    passed: bool


@dataclass
class BDResolvedAudit:
    spec: BDEvenOddSpec
    b_modular: ModularAudit
    d_modular: ModularAudit
    b_tensor_orbits: int
    b_fixed_orbits: int
    d_simple_current_orbits: int
    d_spinor_symmetric_orbits: int
    d_resolved_packets: int
    map_bijective: bool
    vacuum_preserved: bool
    fixed_pair_resolution_passed: bool
    conformal_half_integer_residual: float
    packet_qdim_residual: float
    s_relation_residual: float
    resolved_fusion_integrality_residual: float
    resolved_fusion_minimum: int
    resolved_fusion_vacuum_residual: int
    resolved_fusion_associativity_residual: int
    resolved_fusion_mismatches: int
    resolved_fusion_max_residual: float
    triples_checked: int
    unresolved_single_orbit_mismatches: int
    wrong_normalization_mismatches: dict[str, int]
    shuffled_packet_mismatches: int
    status: str
    passed: bool

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


class BTypeEvenTensorBackend:
    """Exact B_r WZW backend at even level, restricted to tensor orbits."""

    def __init__(self, rank: int, even_level: int, *, tolerance: float = 1e-9):
        if rank < 2 or even_level < 2 or even_level % 2:
            raise ValueError("requires B rank >=2 and a positive even level")
        self.rank = int(rank)
        self.level = int(even_level)
        self.half_level = self.level // 2
        self.tolerance = float(tolerance)
        self.weights = self._enumerate_weights()
        self.index_by_dynkin = {w.dynkin: i for i, w in enumerate(self.weights)}
        self.S = self._build_s_matrix()
        self._fusion_int: np.ndarray | None = None
        self._fusion_residual: float | None = None
        self.orbits = self._build_tensor_orbits()
        self.orbit_index_by_subset = {o.subset: i for i, o in enumerate(self.orbits)}

    def integrability_cost(self, dynkin: Sequence[int]) -> int:
        lam = tuple(int(x) for x in dynkin)
        if self.rank == 2:
            return lam[0] + lam[1]
        return lam[0] + 2 * sum(lam[1:-1]) + lam[-1]

    def _ell_data(self, dynkin: Sequence[int]) -> tuple[int, tuple[float, ...], tuple[int, ...]]:
        lam = tuple(int(x) for x in dynkin)
        parity = lam[-1] % 2
        ell: list[float] = []
        subset: list[int] = []
        for i in range(self.rank):
            value = sum(lam[i : self.rank - 1]) + (self.rank - 1 - i) + 0.5 * (lam[-1] + 1)
            ell.append(float(value))
            shifted_integer = value + 0.5 * (1 - parity)
            if abs(shifted_integer - round(shifted_integer)) > 1e-12:
                raise AssertionError("B shifted subset coordinate must be integral")
            subset.append(int(round(shifted_integer)))
        return parity, tuple(ell), tuple(subset)

    def _enumerate_weights(self) -> list[BWeight]:
        weights: list[BWeight] = []
        for dynkin in itertools.product(range(self.level + 1), repeat=self.rank):
            if self.integrability_cost(dynkin) <= self.level:
                parity, ell, subset = self._ell_data(dynkin)
                weights.append(BWeight(tuple(dynkin), parity, ell, subset))
        weights.sort(key=lambda w: (sum(w.dynkin), w.dynkin))
        vac = next(i for i, w in enumerate(weights) if all(x == 0 for x in w.dynkin))
        weights[0], weights[vac] = weights[vac], weights[0]
        return weights

    def simple_current(self, dynkin: Sequence[int]) -> tuple[int, ...]:
        lam = tuple(int(x) for x in dynkin)
        affine_zero = self.level - self.integrability_cost(lam)
        return (affine_zero,) + lam[1:]

    def _build_s_matrix(self) -> np.ndarray:
        r = self.rank
        L = self.level + 2 * r - 1
        prefactor = ((-1) ** (r * (r - 1) // 2)) * (2.0 ** (r - 1)) * (L ** (-r / 2.0))
        p = len(self.weights)
        S = np.empty((p, p), dtype=np.complex128)
        for a, wa in enumerate(self.weights):
            xa = np.asarray(wa.ell_shifted, dtype=float)
            for b, wb in enumerate(self.weights):
                xb = np.asarray(wb.ell_shifted, dtype=float)
                S[a, b] = prefactor * np.linalg.det(np.sin(2.0 * np.pi * np.outer(xa, xb) / L))
        return S

    @property
    def fusion_tensor(self) -> np.ndarray:
        if self._fusion_int is None:
            raw = np.einsum("ax,bx,cx,x->abc", self.S, self.S, self.S.conj(), 1.0 / self.S[0], optimize=True)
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

    def conformal_weight(self, index: int) -> float:
        ell = np.asarray(self.weights[index].ell_shifted, dtype=float)
        rho = np.asarray([self.rank - i - 0.5 for i in range(self.rank)], dtype=float)
        L = self.level + 2 * self.rank - 1
        return float((np.dot(ell, ell) - np.dot(rho, rho)) / (2.0 * L))

    def _build_tensor_orbits(self) -> list[BOrbit]:
        seen: set[int] = set()
        orbits: list[BOrbit] = []
        bound = self.rank + self.half_level
        for i, weight in enumerate(self.weights):
            if i in seen or weight.parity != 0:
                continue
            j = self.index_by_dynkin[self.simple_current(weight.dynkin)]
            members = tuple(sorted({i, j}))
            candidates: list[tuple[tuple[int, ...], int]] = []
            for m in members:
                wm = self.weights[m]
                sub = tuple(sorted(wm.subset, reverse=True))
                if min(sub) >= 1 and max(sub) <= bound and len(set(sub)) == self.rank:
                    candidates.append((sub, m))
            if not candidates:
                raise AssertionError(f"no canonical B tensor representative for orbit {members}")
            subset, rep = min(candidates)
            orbits.append(BOrbit(members, rep, subset, len(members) == 1))
            seen.update(members)
        orbits.sort(key=lambda o: o.subset)
        return orbits

    def orbit_total(self, a: int, b: int, c: int) -> int:
        A, B, C = self.orbits[a], self.orbits[b], self.orbits[c]
        return int(self.fusion_tensor[np.ix_(A.member_indices, B.member_indices, C.member_indices)].sum())

    def reduced_fusion_value(self, a: int, b: int, c: int) -> float:
        A, B = self.orbits[a], self.orbits[b]
        return self.orbit_total(a, b, c) / (A.size * B.size)

    def reduced_fusion_tensor(self) -> np.ndarray:
        q = len(self.orbits)
        out = np.empty((q, q, q), dtype=float)
        for a, b, c in itertools.product(range(q), repeat=3):
            out[a, b, c] = self.reduced_fusion_value(a, b, c)
        return out

    def modular_audit(self) -> ModularAudit:
        p = len(self.weights)
        S = self.S
        C = np.rint((S @ S).real).astype(np.int64)
        return ModularAudit(
            n_labels=p,
            unitarity_residual=float(np.max(np.abs(S @ S.conj().T - np.eye(p)))),
            symmetry_residual=float(np.max(np.abs(S - S.T))),
            charge_conjugation_residual=float(np.max(np.abs(S @ S - C))),
            verlinde_integrality_residual=self.fusion_integrality_residual,
            minimum_fusion_coefficient=int(self.fusion_tensor.min()),
            vacuum_residual=int(np.max(np.abs(self.fusion_tensor[0] - np.eye(p, dtype=np.int64)))),
            simple_current_count=int(np.sum(np.abs(self.quantum_dimensions - 1.0) < 1e-8)),
            passed=(
                float(np.max(np.abs(S @ S.conj().T - np.eye(p)))) <= self.tolerance
                and float(np.max(np.abs(S - S.T))) <= self.tolerance
                and float(np.max(np.abs(S @ S - C))) <= self.tolerance
                and self.fusion_integrality_residual <= self.tolerance
                and int(self.fusion_tensor.min()) >= 0
                and int(np.max(np.abs(self.fusion_tensor[0] - np.eye(p, dtype=np.int64)))) == 0
            ),
        )


class DTypeOddBackend:
    """Exact D_n WZW backend at odd level with resolved spinor packets."""

    def __init__(self, rank: int, odd_level: int, *, tolerance: float = 1e-9):
        if rank < 3 or odd_level < 1 or odd_level % 2 != 1:
            raise ValueError("requires D rank >=3 and positive odd level")
        self.rank = int(rank)
        self.level = int(odd_level)
        self.tolerance = float(tolerance)
        self.weights = self._enumerate_weights()
        self.index_by_dynkin = {w.dynkin: i for i, w in enumerate(self.weights)}
        self.S, self.S_plus = self._build_s_matrices()
        self._fusion_int: np.ndarray | None = None
        self._fusion_residual: float | None = None
        self.simple_current_indices = self._find_simple_currents()
        self.simple_current_permutations = self._simple_current_permutations()
        self.orbits, self.orbit_index_by_weight = self._build_orbits()
        self.packets = self._build_resolved_packets()

    def integrability_cost(self, dynkin: Sequence[int]) -> int:
        lam = tuple(int(x) for x in dynkin)
        if self.rank == 3:
            return sum(lam)
        return lam[0] + 2 * sum(lam[1 : self.rank - 2]) + lam[-2] + lam[-1]

    def _ell_shifted(self, dynkin: Sequence[int]) -> tuple[float, ...]:
        lam = tuple(int(x) for x in dynkin)
        n = self.rank
        out: list[float] = []
        for i in range(n - 2):
            out.append(sum(lam[i : n - 2]) + 0.5 * (lam[-2] + lam[-1]) + (n - i - 1))
        out.append(0.5 * (lam[-2] + lam[-1]) + 1.0)
        out.append(0.5 * (-lam[-2] + lam[-1]))
        return tuple(out)

    def _enumerate_weights(self) -> list[DWeight]:
        weights: list[DWeight] = []
        for dynkin in itertools.product(range(self.level + 1), repeat=self.rank):
            if self.integrability_cost(dynkin) <= self.level:
                weights.append(DWeight(tuple(dynkin), self._ell_shifted(dynkin)))
        weights.sort(key=lambda w: (sum(w.dynkin), w.dynkin))
        vac = next(i for i, w in enumerate(weights) if all(x == 0 for x in w.dynkin))
        weights[0], weights[vac] = weights[vac], weights[0]
        return weights

    def _build_s_matrices(self) -> tuple[np.ndarray, np.ndarray]:
        n = self.rank
        L = self.level + 2 * n - 2
        prefactor = ((-1) ** (n * (n - 1) // 2)) * (2.0 ** (n - 2)) * (L ** (-n / 2.0))
        p = len(self.weights)
        S = np.empty((p, p), dtype=np.complex128)
        S_plus = np.empty((p, p), dtype=np.complex128)
        phase = 1j ** n
        for a, wa in enumerate(self.weights):
            xa = np.asarray(wa.ell_shifted, dtype=float)
            for b, wb in enumerate(self.weights):
                xb = np.asarray(wb.ell_shifted, dtype=float)
                arg = 2.0 * np.pi * np.outer(xa, xb) / L
                plus = prefactor * np.linalg.det(np.cos(arg))
                minus = prefactor * np.linalg.det(np.sin(arg))
                S_plus[a, b] = plus
                S[a, b] = plus + phase * minus
        return S, S_plus

    @property
    def fusion_tensor(self) -> np.ndarray:
        if self._fusion_int is None:
            raw = np.einsum("ax,bx,cx,x->abc", self.S, self.S, self.S.conj(), 1.0 / self.S[0], optimize=True)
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

    def conformal_weight(self, index: int) -> float:
        ell = np.asarray(self.weights[index].ell_shifted, dtype=float)
        rho = np.asarray([self.rank - i - 1 for i in range(self.rank)], dtype=float)
        L = self.level + 2 * self.rank - 2
        return float((np.dot(ell, ell) - np.dot(rho, rho)) / (2.0 * L))

    def _find_simple_currents(self) -> tuple[int, ...]:
        indices = tuple(int(i) for i in np.where(np.abs(self.quantum_dimensions - 1.0) < 1e-8)[0])
        if len(indices) != 4:
            raise AssertionError(f"expected four D simple currents, found {len(indices)}")
        return indices

    def _simple_current_permutations(self) -> tuple[tuple[int, ...], ...]:
        perms: list[tuple[int, ...]] = []
        N = self.fusion_tensor
        for j in self.simple_current_indices:
            action: list[int] = []
            for a in range(len(self.weights)):
                nz = np.where(N[j, a] != 0)[0]
                if len(nz) != 1 or N[j, a, nz[0]] != 1:
                    raise AssertionError("qdim-one label does not act as a simple current")
                action.append(int(nz[0]))
            perms.append(tuple(action))
        return tuple(perms)

    def _canonical_orbit_representative(self, members: Iterable[int]) -> int:
        eligible: list[int] = []
        for i in members:
            lam = self.weights[i].dynkin
            affine_zero = self.level - self.integrability_cost(lam)
            if affine_zero >= lam[0] and (lam[-2] - lam[-1]) % 2 == 0:
                eligible.append(i)
        if len(eligible) != 1:
            raise AssertionError(f"expected unique canonical D orbit representative, got {eligible}")
        return eligible[0]

    def _build_orbits(self) -> tuple[list[DOrbit], dict[int, int]]:
        seen: set[int] = set()
        orbits: list[DOrbit] = []
        for i in range(len(self.weights)):
            if i in seen:
                continue
            members = tuple(sorted({perm[i] for perm in self.simple_current_permutations}))
            if len(members) != 4:
                raise AssertionError("D odd-level simple-current orbit must have length four")
            rep = self._canonical_orbit_representative(members)
            symmetric = abs(self.weights[rep].ell_shifted[-1]) < 1e-12
            orbits.append(DOrbit(members, rep, symmetric))
            seen.update(members)
        orbits.sort(key=lambda o: self.weights[o.representative_index].dynkin)
        orbit_index_by_weight: dict[int, int] = {}
        for oi, orbit in enumerate(orbits):
            for m in orbit.member_indices:
                orbit_index_by_weight[m] = oi
        return orbits, orbit_index_by_weight

    def _build_resolved_packets(self) -> list[DResolvedPacket]:
        packets: list[DResolvedPacket] = []
        used: set[int] = set()
        for oi, orbit in enumerate(self.orbits):
            if oi in used:
                continue
            if orbit.spinor_symmetric:
                orbit_indices = (oi,)
            else:
                lam = list(self.weights[orbit.representative_index].dynkin)
                lam[-2], lam[-1] = lam[-1], lam[-2]
                conjugate_weight = self.index_by_dynkin[tuple(lam)]
                cj = self.orbit_index_by_weight[conjugate_weight]
                orbit_indices = tuple(sorted({oi, cj}))
                if len(orbit_indices) != 2:
                    raise AssertionError("non-symmetric D orbit must have a distinct spinor-conjugate orbit")
            members = tuple(sorted(m for q in orbit_indices for m in self.orbits[q].member_indices))
            packets.append(DResolvedPacket(orbit_indices, members, oi, orbit.spinor_symmetric))
            used.update(orbit_indices)
        packets.sort(key=lambda p: self.weights[self.orbits[p.representative_orbit_index].representative_index].dynkin)
        return packets

    def packet_total(self, a: int, b: int, c: int) -> int:
        A, B, C = self.packets[a], self.packets[b], self.packets[c]
        return int(self.fusion_tensor[np.ix_(A.member_indices, B.member_indices, C.member_indices)].sum())

    def reduced_fusion_value(self, a: int, b: int, c: int) -> float:
        # |G_D|=4.  The output-packet normalization is the resolved invariant
        # empirically and exactly matched to the B input-orbit normalization.
        return self.packet_total(a, b, c) / (4 * self.packets[c].size)

    def modular_audit(self) -> ModularAudit:
        p = len(self.weights)
        S = self.S
        C = np.rint((S @ S).real).astype(np.int64)
        return ModularAudit(
            n_labels=p,
            unitarity_residual=float(np.max(np.abs(S @ S.conj().T - np.eye(p)))),
            symmetry_residual=float(np.max(np.abs(S - S.T))),
            charge_conjugation_residual=float(np.max(np.abs(S @ S - C))),
            verlinde_integrality_residual=self.fusion_integrality_residual,
            minimum_fusion_coefficient=int(self.fusion_tensor.min()),
            vacuum_residual=int(np.max(np.abs(self.fusion_tensor[0] - np.eye(p, dtype=np.int64)))),
            simple_current_count=len(self.simple_current_indices),
            passed=(
                float(np.max(np.abs(S @ S.conj().T - np.eye(p)))) <= self.tolerance
                and float(np.max(np.abs(S - S.T))) <= self.tolerance
                and float(np.max(np.abs(S @ S - C))) <= self.tolerance
                and self.fusion_integrality_residual <= self.tolerance
                and int(self.fusion_tensor.min()) >= 0
                and int(np.max(np.abs(self.fusion_tensor[0] - np.eye(p, dtype=np.int64)))) == 0
            ),
        )


class BDResolvedLevelRankVerifier:
    def __init__(self, b_rank: int, half_b_level: int, *, tolerance: float = 1e-9):
        self.spec = BDEvenOddSpec(b_rank, half_b_level)
        self.tolerance = float(tolerance)
        self.B = BTypeEvenTensorBackend(b_rank, self.spec.b_level, tolerance=tolerance)
        self.D = DTypeOddBackend(self.spec.d_rank, self.spec.d_level, tolerance=tolerance)
        self.b_to_d_packet = self._build_map()

    def _build_map(self) -> dict[int, int]:
        k = self.spec.b_rank
        n = self.spec.half_b_level
        universe = set(range(1, k + n + 1))
        mapping: dict[int, int] = {}
        for pi, packet in enumerate(self.D.packets):
            orbit = self.D.orbits[packet.representative_orbit_index]
            rep = self.D.weights[orbit.representative_index]
            m_d = {int(round(abs(x))) + 1 for x in rep.ell_shifted}
            if len(m_d) != n:
                raise AssertionError(f"D subset has wrong cardinality: {m_d}")
            m_b = tuple(sorted({k + n + 1 - x for x in universe - m_d}, reverse=True))
            if m_b not in self.B.orbit_index_by_subset:
                raise AssertionError(f"mapped B subset not found: {m_b}")
            bi = self.B.orbit_index_by_subset[m_b]
            if bi in mapping:
                raise AssertionError("resolved D packets must map bijectively to B tensor orbits")
            mapping[bi] = pi
        return mapping

    def _s_relation_residual(self) -> float:
        max_res = 0.0
        for a, b in itertools.product(range(len(self.B.orbits)), repeat=2):
            pa, pb = self.b_to_d_packet[a], self.b_to_d_packet[b]
            DA = self.D.packets[pa]
            DB = self.D.packets[pb]
            oa = self.D.orbits[DA.representative_orbit_index]
            ob = self.D.orbits[DB.representative_orbit_index]
            ia = oa.representative_index
            ib = ob.representative_index
            ba = self.B.orbits[a].representative_index
            bb = self.B.orbits[b].representative_index
            sa = 0 if DA.spinor_symmetric else 1
            sb = 0 if DB.spinor_symmetric else 1
            predicted = (2 ** (sa + sb)) * self.D.S_plus[ia, ib]
            actual = self.B.S[ba, bb]
            max_res = max(max_res, float(abs(actual - predicted)))
        return max_res

    def _half_integer_residual(self) -> float:
        residual = 0.0
        for bi, pi in self.b_to_d_packet.items():
            b_index = self.B.orbits[bi].representative_index
            d_orbit = self.D.orbits[self.D.packets[pi].representative_orbit_index]
            d_index = d_orbit.representative_index
            total = self.B.conformal_weight(b_index) + self.D.conformal_weight(d_index)
            residual = max(residual, abs(2 * total - round(2 * total)))
        return float(residual)

    def _packet_qdim_residual(self) -> float:
        residual = 0.0
        for bi, pi in self.b_to_d_packet.items():
            bq = self.B.quantum_dimensions[self.B.orbits[bi].representative_index]
            packet = self.D.packets[pi]
            dq = self.D.quantum_dimensions[self.D.orbits[packet.representative_orbit_index].representative_index]
            expected = packet.multiplicity * dq
            residual = max(residual, abs(bq - expected))
        return float(residual)

    @staticmethod
    def _associativity_residual(N: np.ndarray) -> int:
        q = N.shape[0]
        mats = [N[a] for a in range(q)]
        residual = 0
        for a in range(q):
            for b in range(q):
                lhs = mats[a] @ mats[b]
                rhs = sum((N[a, b, c] * mats[c] for c in range(q)), start=np.zeros((q, q), dtype=np.int64))
                residual = max(residual, int(np.max(np.abs(lhs - rhs))))
        return residual

    def _compare_with_packet_selection(self, selected_members: list[tuple[int, ...]], normalization: str) -> int:
        mismatches = 0
        for a, b, c in itertools.product(range(len(self.B.orbits)), repeat=3):
            pa, pb, pc = self.b_to_d_packet[a], self.b_to_d_packet[b], self.b_to_d_packet[c]
            vb = self.B.reduced_fusion_value(a, b, c)
            total_d = int(self.D.fusion_tensor[np.ix_(selected_members[pa], selected_members[pb], selected_members[pc])].sum())
            if normalization == "resolved":
                vd = total_d / (4 * len(selected_members[pc]))
            elif normalization == "same_input_average":
                vd = total_d / (len(selected_members[pa]) * len(selected_members[pb]))
            elif normalization == "orthonormal":
                vd = total_d / math.sqrt(len(selected_members[pa]) * len(selected_members[pb]) * len(selected_members[pc]))
            elif normalization == "raw":
                vd = float(total_d)
            else:
                raise ValueError(normalization)
            mismatches += abs(vb - vd) > self.tolerance
        return int(mismatches)

    def audit(self) -> BDResolvedAudit:
        B, D = self.B, self.D
        q = len(B.orbits)
        map_bijective = len(self.b_to_d_packet) == q == len(D.packets) and len(set(self.b_to_d_packet.values())) == q
        b_vac = next(i for i, o in enumerate(B.orbits) if 0 in o.member_indices)
        d_vac = next(i for i, p in enumerate(D.packets) if 0 in p.member_indices)
        vacuum_preserved = self.b_to_d_packet.get(b_vac) == d_vac

        fixed_resolution = all(
            B.orbits[bi].fixed == (not D.packets[pi].spinor_symmetric)
            and D.packets[pi].multiplicity == (2 if B.orbits[bi].fixed else 1)
            for bi, pi in self.b_to_d_packet.items()
        )

        b_reduced = B.reduced_fusion_tensor()
        d_reduced = np.empty_like(b_reduced)
        max_res = 0.0
        mismatches = 0
        for a, b, c in itertools.product(range(q), repeat=3):
            pa, pb, pc = self.b_to_d_packet[a], self.b_to_d_packet[b], self.b_to_d_packet[c]
            d_reduced[a, b, c] = D.reduced_fusion_value(pa, pb, pc)
            res = abs(b_reduced[a, b, c] - d_reduced[a, b, c])
            max_res = max(max_res, res)
            mismatches += res > self.tolerance

        rounded = np.rint(b_reduced).astype(np.int64)
        integrality = float(max(np.max(np.abs(b_reduced - rounded)), np.max(np.abs(d_reduced - rounded))))
        minimum = int(rounded.min())
        vacuum_residual = int(np.max(np.abs(rounded[b_vac] - np.eye(q, dtype=np.int64))))
        assoc = self._associativity_residual(rounded)

        unresolved_members = [
            D.orbits[p.representative_orbit_index].member_indices for p in D.packets
        ]
        unresolved_mismatches = self._compare_with_packet_selection(unresolved_members, "resolved")
        full_members = [p.member_indices for p in D.packets]
        wrong_norms = {
            name: self._compare_with_packet_selection(full_members, name)
            for name in ("same_input_average", "orthonormal", "raw")
        }

        # Deterministic shuffled-packet control preserving the vacuum only.
        shuffled = list(range(q))
        if q > 2:
            shuffled[1:] = shuffled[2:] + shuffled[1:2]
        shuffled_mismatches = 0
        for a, b, c in itertools.product(range(q), repeat=3):
            pa = self.b_to_d_packet[shuffled[a]]
            pb = self.b_to_d_packet[shuffled[b]]
            pc = self.b_to_d_packet[shuffled[c]]
            shuffled_mismatches += abs(B.reduced_fusion_value(a, b, c) - D.reduced_fusion_value(pa, pb, pc)) > self.tolerance

        b_mod = B.modular_audit()
        d_mod = D.modular_audit()
        s_res = self._s_relation_residual()
        h_res = self._half_integer_residual()
        qdim_res = self._packet_qdim_residual()

        passed = (
            b_mod.passed
            and d_mod.passed
            and map_bijective
            and vacuum_preserved
            and fixed_resolution
            and s_res <= self.tolerance
            and h_res <= self.tolerance
            and qdim_res <= 1e-8
            and integrality <= self.tolerance
            and minimum >= 0
            and vacuum_residual == 0
            and assoc == 0
            and mismatches == 0
            and unresolved_mismatches > 0
            and all(v > 0 for v in wrong_norms.values())
            and shuffled_mismatches > 0
        )
        status = "BD_RESOLVED_PACKET_FUSION_CERTIFIED" if passed else "BD_RESOLVED_PACKET_FUSION_FAILED"
        return BDResolvedAudit(
            spec=self.spec,
            b_modular=b_mod,
            d_modular=d_mod,
            b_tensor_orbits=q,
            b_fixed_orbits=sum(o.fixed for o in B.orbits),
            d_simple_current_orbits=len(D.orbits),
            d_spinor_symmetric_orbits=sum(o.spinor_symmetric for o in D.orbits),
            d_resolved_packets=len(D.packets),
            map_bijective=map_bijective,
            vacuum_preserved=vacuum_preserved,
            fixed_pair_resolution_passed=fixed_resolution,
            conformal_half_integer_residual=h_res,
            packet_qdim_residual=qdim_res,
            s_relation_residual=s_res,
            resolved_fusion_integrality_residual=integrality,
            resolved_fusion_minimum=minimum,
            resolved_fusion_vacuum_residual=vacuum_residual,
            resolved_fusion_associativity_residual=assoc,
            resolved_fusion_mismatches=int(mismatches),
            resolved_fusion_max_residual=float(max_res),
            triples_checked=q ** 3,
            unresolved_single_orbit_mismatches=unresolved_mismatches,
            wrong_normalization_mismatches=wrong_norms,
            shuffled_packet_mismatches=int(shuffled_mismatches),
            status=status,
            passed=passed,
        )


def run_pair(b_rank: int, half_b_level: int, output: str | Path | None = None) -> BDResolvedAudit:
    audit = BDResolvedLevelRankVerifier(b_rank, half_b_level).audit()
    if output is not None:
        Path(output).write_text(json.dumps(audit.to_dict(), indent=2) + "\n")
    return audit


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--b-rank", type=int, default=2)
    parser.add_argument("--half-b-level", type=int, default=3)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    audit = run_pair(args.b_rank, args.half_b_level, args.output)
    print(json.dumps(audit.to_dict(), indent=2))
    if not audit.passed:
        raise SystemExit(1)


# ---------------------------------------------------------------------------
# VerifierResult adapter (new; not part of the ported source).
# ---------------------------------------------------------------------------

def to_verifier_results(audit: BDResolvedAudit) -> list[VerifierResult]:
    """Decompose a ``BDResolvedAudit`` into algebraic/modular/categorical gates.

    - ``modular``: the B (tensor-restricted) and D (odd-level) per-side
      ``ModularAudit`` results.
    - ``algebraic``: resolved-packet construction validity -- bijectivity of
      the B-tensor-orbit <-> D-resolved-packet map, vacuum preservation,
      fixed/spinor-symmetric resolution multiplicities, the family-specific
      S-matrix scaling relation, and the half-integer conformal-weight-sum
      quantization.
    - ``categorical``: the resolved fusion-value comparison
      ``M_B(A,B;C) == M_D(P_A,P_B;P_C)``, reported with all four negative
      controls (unresolved single-orbit selection, same-input-average,
      orthonormal, raw, and shuffled-packet).
    """
    results: list[VerifierResult] = []
    for side_name, modular in (("B_even_tensor", audit.b_modular), ("D_odd", audit.d_modular)):
        results.append(
            VerifierResult(
                name=f"bd_resolved_modular[{audit.spec.label}:{side_name}]",
                layer="modular",
                passed=modular.passed,
                status="MODULAR_DATA_CONSISTENT" if modular.passed else "MODULAR_DATA_FAILED",
                inputs={"side": side_name, "spec": dataclasses.asdict(audit.spec)},
                observables={"n_labels": modular.n_labels, "simple_current_count": modular.simple_current_count},
                expected={
                    "unitarity_residual": 0.0,
                    "symmetry_residual": 0.0,
                    "charge_conjugation_residual": 0.0,
                    "verlinde_integrality_residual": 0.0,
                    "vacuum_residual": 0,
                },
                residuals={
                    "unitarity_residual": modular.unitarity_residual,
                    "symmetry_residual": modular.symmetry_residual,
                    "charge_conjugation_residual": modular.charge_conjugation_residual,
                    "verlinde_integrality_residual": modular.verlinde_integrality_residual,
                    "vacuum_residual": modular.vacuum_residual,
                },
                tolerances={},
                diagnostics={},
                provenance="ported from bd_resolved_levelrank_experiment (BTypeEvenTensorBackend/DTypeOddBackend).modular_audit",
            )
        )

    algebraic_passed = (
        audit.map_bijective
        and audit.vacuum_preserved
        and audit.fixed_pair_resolution_passed
        and audit.s_relation_residual <= 1e-9
        and audit.conformal_half_integer_residual <= 1e-9
        and audit.packet_qdim_residual <= 1e-8
    )
    results.append(
        VerifierResult(
            name=f"bd_resolved_packet_map[{audit.spec.label}]",
            layer="algebraic",
            passed=algebraic_passed,
            status="BD_RESOLVED_PACKET_MAP_CONSISTENT" if algebraic_passed else "BD_RESOLVED_PACKET_MAP_FAILED",
            inputs={"spec": dataclasses.asdict(audit.spec)},
            observables={
                "b_tensor_orbits": audit.b_tensor_orbits,
                "b_fixed_orbits": audit.b_fixed_orbits,
                "d_simple_current_orbits": audit.d_simple_current_orbits,
                "d_spinor_symmetric_orbits": audit.d_spinor_symmetric_orbits,
                "d_resolved_packets": audit.d_resolved_packets,
                "map_bijective": audit.map_bijective,
                "vacuum_preserved": audit.vacuum_preserved,
                "fixed_pair_resolution_passed": audit.fixed_pair_resolution_passed,
            },
            expected={
                "s_relation_residual": 0.0,
                "conformal_half_integer_residual": 0.0,
                "packet_qdim_residual": 0.0,
            },
            residuals={
                "s_relation_residual": audit.s_relation_residual,
                "conformal_half_integer_residual": audit.conformal_half_integer_residual,
                "packet_qdim_residual": audit.packet_qdim_residual,
            },
            tolerances={"default": 1e-9, "packet_qdim": 1e-8},
            diagnostics={
                "resolved_packet_construction": (
                    "A spinor-symmetric D orbit forms a singleton packet; a "
                    "non-symmetric D orbit is unioned with its spinor-conjugate "
                    "orbit (swap of the last two Dynkin labels) into a "
                    "multiplicity-2 packet. Each B tensor orbit -- fixed or "
                    "length-2 -- maps to exactly one D resolved packet."
                ),
            },
            provenance="ported from bd_resolved_levelrank_experiment.BDResolvedLevelRankVerifier",
        )
    )

    categorical_passed = (
        algebraic_passed
        and audit.resolved_fusion_mismatches == 0
        and audit.resolved_fusion_integrality_residual <= 1e-9
        and audit.resolved_fusion_minimum >= 0
        and audit.resolved_fusion_vacuum_residual == 0
        and audit.resolved_fusion_associativity_residual == 0
        and audit.unresolved_single_orbit_mismatches > 0
        and all(v > 0 for v in audit.wrong_normalization_mismatches.values())
        and audit.shuffled_packet_mismatches > 0
    )
    results.append(
        VerifierResult(
            name=f"bd_resolved_fusion[{audit.spec.label}]",
            layer="categorical",
            passed=categorical_passed,
            status=audit.status,
            inputs={"triples_checked": audit.triples_checked},
            observables={
                "resolved_fusion_minimum": audit.resolved_fusion_minimum,
                "resolved_fusion_vacuum_residual": audit.resolved_fusion_vacuum_residual,
                "resolved_fusion_associativity_residual": audit.resolved_fusion_associativity_residual,
            },
            expected={"resolved_fusion_mismatches": 0, "resolved_fusion_integrality_residual": 0.0},
            residuals={
                "resolved_fusion_mismatches": audit.resolved_fusion_mismatches,
                "resolved_fusion_max_residual": audit.resolved_fusion_max_residual,
                "resolved_fusion_integrality_residual": audit.resolved_fusion_integrality_residual,
            },
            tolerances={},
            diagnostics={
                "resolved_invariant": (
                    "M_B(A,B;C) = (1/|A||B|) sum N^B  ==  M_D(P_A,P_B;P_C) = "
                    "(1/(4|P_C|)) sum N^D. Asymmetric by design: B side is an "
                    "input-orbit average, D side is an output-packet average "
                    "(4 = |G_D|, the odd-level D simple-current group order)."
                ),
                "unresolved_single_orbit_negative_control": {
                    "mismatches": audit.unresolved_single_orbit_mismatches,
                    "control_fails_as_expected": audit.unresolved_single_orbit_mismatches > 0,
                },
                "wrong_normalization_negative_controls": {
                    name: {"mismatches": v, "control_fails_as_expected": v > 0}
                    for name, v in audit.wrong_normalization_mismatches.items()
                },
                "shuffled_packet_negative_control": {
                    "mismatches": audit.shuffled_packet_mismatches,
                    "control_fails_as_expected": audit.shuffled_packet_mismatches > 0,
                },
            },
            provenance="ported from bd_resolved_levelrank_experiment.BDResolvedLevelRankVerifier.audit",
        )
    )
    return results


if __name__ == "__main__":
    main()
