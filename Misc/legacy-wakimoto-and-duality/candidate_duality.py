"""Large-width NN--WZW screens for candidate dualities.

The functions in this module deliberately separate three logically different
outputs:

``direct_full_equivalence_candidate``
    Two theories have exactly matching central charge and are close in the
    grouped Cartan, stress-sector and beta--gamma probes.  This remains only a
    candidate until the representation-resolved CFT data pass.

``oscillator_only_coincidence``
    The same search with the stress-sector central-charge block removed.  It
    is a diagnostic of the free-field oscillator presentation, not duality
    evidence.

``commutant_stress_candidate``
    Two Sugawara tensors have complementary central charge inside a proposed
    level-one parent and pass cheap necessary structural gates.  Random-feature
    remeasurement of that preselected c identity is explicitly a numerical
    control with zero power to establish an embedding.

``cross_worldsheet_probe_coincidence``
    Standardized probe responses are close after changing the worldsheet.
    This is an intentionally weak geometry-conditioned relation, not a claim
    of CFT duality.

The broad scan is deterministic and uses the infinite-width expectation.  A
shortlist can then be refined with independent randomized Fourier quadratures,
increasing feature and Monte-Carlo counts while the plane and torus regulators
are removed.  All long roots have squared length two.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from fractions import Fraction
from functools import lru_cache
from itertools import combinations_with_replacement
import json
import hashlib
import math
import platform
import sys
from pathlib import Path
from typing import Dict, Iterable, Mapping, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
from scipy.special import expi, gammainc, gammaincinv, jv

from Wakimoto_claude import (
    AnnulusSampler,
    ExactStat,
    HAS_CUPY,
    SimpleLieAlgebra,
    _rng,
    _to_numpy,
    cp,
    gpu_special,
)
from nn_wzw_global import TorusSpectralRandomFeatures
from level_rank import AffineWZWData
from structural_validator import (
    annotate_shortlist_primary_counts,
    export_structural_validation,
)


Array = np.ndarray


@dataclass(frozen=True, order=True)
class TheorySpec:
    """A simply-laced affine WZW theory ``family_n`` at positive level."""

    family: str
    n: int
    level: int

    def __post_init__(self):
        family = self.family.upper()
        object.__setattr__(self, "family", family)
        if family not in ("A", "D", "E"):
            raise ValueError("candidate scan is restricted to simply-laced A, D, E")
        if family == "A" and self.n < 1:
            raise ValueError("A_n requires n >= 1")
        if family == "D" and self.n < 4:
            raise ValueError("D_n requires n >= 4")
        if family == "E" and self.n not in (6, 7, 8):
            raise ValueError("E_n is available only for n=6,7,8")
        if self.level < 1:
            raise ValueError("the affine level must be positive")

    @property
    def key(self) -> str:
        return f"{self.family}{self.n}_k{self.level}"

    @property
    def label(self) -> str:
        if self.family == "A":
            return f"SU({self.n + 1})_{self.level}"
        if self.family == "D":
            return f"Spin({2 * self.n})_{self.level}"
        return f"E{self.n}_{self.level}"

    def to_dict(self) -> Dict[str, object]:
        return {"family": self.family, "n": self.n, "level": self.level,
                "key": self.key, "label": self.label}


@dataclass(frozen=True)
class RefinementStage:
    """One step in a regulator/Monte-Carlo continuation.

    ``features_per_batch`` counts randomized radial Fourier features used to
    estimate the infinite-width plane expectation.  It is a quadrature count,
    not a finite neural-network width.  ``torus_heat_time`` is the heat-kernel
    regulator and ``spectral_tolerance`` controls the retained torus modes.
    """

    features_per_batch: int
    mc_batches: int
    epsilon: float
    k_min: float
    k_max: float
    torus_heat_time: float
    spectral_tolerance: float

    @property
    def total_features(self) -> int:
        return int(self.features_per_batch) * int(self.mc_batches)

    def __post_init__(self):
        if self.features_per_batch < 1 or self.mc_batches < 2:
            raise ValueError("a refinement stage needs features > 0 and >=2 batches")
        if not (0 < self.k_min < self.k_max):
            raise ValueError("require 0 < k_min < k_max")
        if self.epsilon < 0 or self.torus_heat_time <= 0:
            raise ValueError("regulators must be non-negative/positive")
        if not 0 < self.spectral_tolerance < 1:
            raise ValueError("spectral_tolerance must lie in (0,1)")


DEFAULT_REFINEMENT_STAGES = (
    RefinementStage(100_000, 6, 0.060, 2e-3, 5e2, 0.020, 1e-9),
    RefinementStage(1_000_000, 6, 0.040, 7e-4, 1e3, 0.010, 1e-11),
    # Eight independent 12.5M-feature quadratures give 10^8 projected RF
    # samples at the final stage, matching the intended GPU refinement scale.
    RefinementStage(12_500_000, 8, 0.025, 2e-4, 2e3, 0.005, 1e-13),
)

# Follow-on stages are not run blindly.  They are appended only when a
# candidate remains limited by RF quadrature/regulator error after the default
# continuation.  Keeping the number of independent randomized shifts fixed
# while increasing strata per shift makes the batch scatter an honest error
# estimate and keeps GPU memory bounded by the chunk size below.
DEEP_REFINEMENT_STAGES = (
    RefinementStage(125_000_000, 8, 0.0125, 5e-5, 8e3, 0.0025, 1e-14),
    RefinementStage(625_000_000, 8, 0.00625, 1e-5, 2e4, 0.00125, 3e-15),
)


PROBE_POINTS = np.asarray([0.17 + 0.09j, 0.27 + 0.13j,
                           0.39 + 0.16j, 0.53 + 0.19j])
DEFAULT_TOPOLOGIES = ("plane", "torus_square", "torus_hexagonal")
TOPOLOGY_TAU = {
    "torus_square": 1j,
    "torus_hexagonal": 0.5 + 0.5j * math.sqrt(3.0),
    "torus_elongated": 0.25 + 1.7j,
}

# The first 24 real coordinates are current/ghost responses.  Coordinates
# 24:28 are the three Wakimoto stress-sector charges and their sum, while the
# final four are Cartan spectral moments.  The oscillator-only channel removes
# the stress-sector block instead of silently letting it act as a c test.
FULL_PROBE_INDICES = np.arange(32, dtype=int)
OSCILLATOR_PROBE_INDICES = np.concatenate([
    np.arange(24, dtype=int), np.arange(28, 32, dtype=int)
])


@lru_cache(maxsize=None)
def _algebra(family: str, n: int) -> SimpleLieAlgebra:
    return SimpleLieAlgebra(family, n)


def make_simply_laced_catalogue(max_a_rank: int = 16,
                                max_d_rank: int = 16,
                                max_level: int = 12,
                                include_exceptional: bool = True
                                ) -> Tuple[TheorySpec, ...]:
    """Build a broad A/D/E catalogue without constructing affine primaries."""
    if max_a_rank < 1 or max_d_rank < 4 or max_level < 1:
        raise ValueError("invalid catalogue bounds")
    algebras = [("A", n) for n in range(1, max_a_rank + 1)]
    algebras += [("D", n) for n in range(4, max_d_rank + 1)]
    if include_exceptional:
        algebras += [("E", n) for n in (6, 7, 8)]
    return tuple(TheorySpec(family, n, level)
                 for family, n in algebras
                 for level in range(1, max_level + 1))


def theory_metadata(spec: TheorySpec) -> Dict[str, object]:
    """NN-visible coefficients plus exact finite-dimensional root metadata."""
    rank, dimension, positive_roots, h_vee = _ade_invariants(
        spec.family, spec.n
    )
    rho2 = h_vee * dimension / 12.0
    a_rho2 = rho2 / (spec.level + h_vee)
    c_boson = float(rank)
    c_ghost = float(2 * positive_roots)
    c_background = float(-12 * a_rho2)
    central_charge_exact = Fraction(spec.level * dimension,
                                    spec.level + h_vee)
    central_charge = float(central_charge_exact)
    # These two expressions should agree algebraically.  Retaining the
    # residual catches root-normalization errors before a large scan.
    sector_sum = c_boson + c_ghost + c_background
    return {
        **spec.to_dict(),
        "rank": int(rank),
        "dimension": int(dimension),
        "positive_roots": int(positive_roots),
        "dual_coxeter": int(h_vee),
        "rho_squared": rho2,
        "a_rho_squared": a_rho2,
        "central_charge": central_charge,
        "sector_central_charges": {
            "boson": c_boson,
            "beta_gamma": c_ghost,
            "background_charge": c_background,
            "sum": sector_sum,
        },
        "sector_sum_residual": float(abs(sector_sum - central_charge)),
    }


def _central_charge_fraction(spec: TheorySpec) -> Fraction:
    _, dimension, _, h_vee = _ade_invariants(spec.family, spec.n)
    return Fraction(spec.level * dimension, spec.level + h_vee)


@lru_cache(maxsize=None)
def _ade_invariants(family: str, n: int) -> Tuple[int, int, int, int]:
    """Rank, dimension, positive-root count and h-vee without root generation."""
    if family == "A":
        return n, n * (n + 2), n * (n + 1) // 2, n + 1
    if family == "D":
        return n, n * (2 * n - 1), n * (n - 1), 2 * n - 2
    exceptional = {
        6: (6, 78, 36, 12),
        7: (7, 133, 63, 18),
        8: (8, 248, 120, 30),
    }
    return exceptional[n]


@lru_cache(maxsize=None)
def _cartan_matrix(family: str, n: int) -> Array:
    cartan = 2 * np.eye(n, dtype=float)
    if family == "A":
        edges = [(index, index + 1) for index in range(n - 1)]
    elif family == "D":
        edges = ([(index, index + 1) for index in range(n - 3)]
                 + [(n - 3, n - 2), (n - 3, n - 1)])
    else:
        edges = [(0, 2), (2, 3), (1, 3)] \
            + [(index, index + 1) for index in range(3, n - 1)]
    for left, right in edges:
        cartan[left, right] = cartan[right, left] = -1
    return cartan


@lru_cache(maxsize=None)
def _cartan_moment_tuple(family: str, n: int,
                         powers: Tuple[int, ...]) -> Tuple[float, ...]:
    cartan = _cartan_matrix(family, n)
    eigenvalues = np.linalg.eigvalsh(cartan) / 2.0
    return tuple(float(np.mean(eigenvalues ** power)) for power in powers)


def _cartan_spectral_moments(g: SimpleLieAlgebra | TheorySpec,
                             powers=(2, 3, 4, 5)) -> Array:
    return np.asarray(_cartan_moment_tuple(
        g.family, g.n, tuple(int(power) for power in powers)
    ))


@lru_cache(maxsize=None)
def _canonical_holonomies(family: str, n: int) -> Tuple[Tuple[float, ...], ...]:
    """Four reproducible root twists: two discovery and two held-out probes."""
    if family in ("A", "D"):
        dimension = n + 1 if family == "A" else n
        basis = np.eye(dimension)
        if family == "A":
            positive = np.asarray([
                basis[left] - basis[right]
                for left in range(dimension)
                for right in range(left + 1, dimension)
            ])
            simple = np.asarray([
                basis[index] - basis[index + 1] for index in range(n)
            ])
        else:
            positive = np.asarray([
                sign
                for left in range(dimension)
                for right in range(left + 1, dimension)
                for sign in (basis[left] - basis[right],
                             basis[left] + basis[right])
            ])
            simple = np.asarray(
                [basis[index] - basis[index + 1] for index in range(n - 1)]
                + [basis[n - 2] + basis[n - 1]]
            )
        rho = 0.5 * positive.sum(axis=0)
        rank = n
    else:
        g = _algebra(family, n)
        positive = np.asarray(g.positive)
        simple = np.asarray(g.simple)
        rho, rank = np.asarray(g.rho, dtype=float), g.rank
    base = rho / np.linalg.norm(rho)
    directions = []
    for index, phase in enumerate((0.0, 0.37, 0.83, 1.29)):
        coefficients = np.sin(
            np.sqrt(2.0 + 0.11 * index) * np.arange(1, rank + 1) + phase
        )
        perturbation = coefficients @ simple
        direction = rho + (0.11 + 0.047 * index) * perturbation
        direction /= np.linalg.norm(direction)
        directions.append(direction if index else base)
    output = []
    for index, direction in enumerate(directions):
        projection = positive @ direction
        # Irrational scales avoid integral twists.  The rho component makes
        # every positive-root projection nonzero, including high-rank scans.
        scale = (0.3112310601229374 + 0.031 * index) / np.max(np.abs(projection))
        alpha = projection * scale
        alpha -= np.floor(alpha + 0.5)
        if np.min(np.abs(alpha)) < 1e-10:
            raise ArithmeticError(f"degenerate canonical holonomy for {family}{n}")
        output.append(tuple(float(value) for value in alpha))
    return tuple(output)


def _theta1_triplet(z_values: Array, tau: complex, terms: int = 24
                    ) -> Tuple[Array, Array, Array]:
    """Vectorized theta_1 and its first two z derivatives.

    The Fourier series converges exponentially for the tori used by the scan.
    ``z`` follows the convention theta_1(pi*z,q) used in
    :class:`TorusSpectralRandomFeatures`.
    """
    z = np.asarray(z_values, dtype=complex)
    shape = (terms,) + (1,) * z.ndim
    m = np.arange(terms, dtype=float).reshape(shape)
    odd = 2 * m + 1
    q = np.exp(1j * np.pi * complex(tau))
    coefficient = ((-1.0) ** m) * q ** ((m + 0.5) ** 2)
    argument = np.pi * odd * z[None, ...]
    theta = 2 * np.sum(coefficient * np.sin(argument), axis=0)
    first = 2 * np.sum(coefficient * (np.pi * odd) * np.cos(argument), axis=0)
    second = -2 * np.sum(coefficient * (np.pi * odd) ** 2 * np.sin(argument), axis=0)
    return theta, first, second


def _torus_current_target(z_values: Array, tau: complex) -> Array:
    theta, first, second = _theta1_triplet(z_values, tau)
    return second / theta - (first / theta) ** 2 + np.pi / complex(tau).imag


def _torus_ghost_target(z_values: Array, alpha_values: Array,
                        tau: complex) -> Array:
    """Kronecker kernels for every alpha and z, shape ``(n_alpha,n_z)``."""
    z = np.asarray(z_values, dtype=complex)
    alpha = np.asarray(alpha_values, dtype=float)
    theta_z, _, _ = _theta1_triplet(z, tau)
    theta_a, _, _ = _theta1_triplet(alpha, tau)
    _, derivative_zero, _ = _theta1_triplet(np.asarray(0.0), tau)
    theta_za, _, _ = _theta1_triplet(alpha[:, None] + z[None, :], tau)
    return derivative_zero * theta_za / (theta_z[None, :] * theta_a[:, None])


@lru_cache(maxsize=None)
def _torus_ghost_sums(family: str, n: int, topology: str,
                      probe_variant: str = "discovery") -> Tuple[complex, ...]:
    """Weyl-even ghost-source aggregate over the full root pair ``+-alpha``."""
    tau = TOPOLOGY_TAU[topology]
    values = []
    holonomies = _canonical_holonomies(family, n)
    selected = holonomies[:2] if probe_variant == "discovery" else holonomies[2:]
    if probe_variant not in ("discovery", "heldout"):
        raise ValueError("probe_variant must be 'discovery' or 'heldout'")
    for holonomy in selected:
        alpha = np.asarray(holonomy)
        positive = _torus_ghost_target(PROBE_POINTS, alpha, tau)
        negative = _torus_ghost_target(PROBE_POINTS, -alpha, tau)
        values.extend(np.sum(0.5 * (positive + negative), axis=0))
    return tuple(complex(value) for value in values)


def worldsheet_probe_vector(spec: TheorySpec, topology: str = "plane",
                            probe_variant: str = "discovery") -> Array:
    """Fixed-length large-width observable vector for one worldsheet.

    The vector contains the Cartan-current trace, two beta--gamma source
    responses, the three Wakimoto stress-sector central charges, and Cartan
    Gram-matrix moments.  On the plane the two ghost sources reduce to the
    same local propagator.  On a torus they use two non-integral Cartan
    holonomies and therefore retain root-system information.
    """
    if topology not in ("plane", *TOPOLOGY_TAU):
        raise ValueError(f"unknown topology {topology!r}")
    meta = theory_metadata(spec)
    rank = int(meta["rank"])
    positive_roots = int(meta["positive_roots"])
    if topology == "plane":
        # Physical affine-current convention: <J J> has positive k/z^2.
        current = 1.0 / PROBE_POINTS ** 2
        one_ghost = 1.0 / PROBE_POINTS
        ghost = np.concatenate([
            positive_roots * one_ghost,
            positive_roots * one_ghost,
        ])
    else:
        tau = TOPOLOGY_TAU[topology]
        current = -_torus_current_target(PROBE_POINTS, tau)
        ghost = np.asarray(_torus_ghost_sums(
            spec.family, spec.n, topology, probe_variant
        ))
    current_trace = 2.0 * rank * spec.level * current
    sectors = meta["sector_central_charges"]
    tail = np.asarray([
        sectors["boson"], sectors["beta_gamma"],
        sectors["background_charge"], meta["central_charge"],
        *_cartan_spectral_moments(spec),
    ], dtype=float)
    complex_block = np.concatenate([current_trace, ghost])
    return np.concatenate([complex_block.real, complex_block.imag, tail])


def probe_matrix(catalogue: Sequence[TheorySpec], topology: str,
                 probe_variant: str = "discovery") -> Array:
    return np.asarray([worldsheet_probe_vector(spec, topology, probe_variant)
                       for spec in catalogue], dtype=float)


def _standardize(matrix: Array, indices: Optional[Array] = None
                 ) -> Tuple[Array, Array, Array, Array]:
    matrix = np.asarray(matrix, dtype=float)
    center = np.median(matrix, axis=0)
    q75, q25 = np.percentile(matrix, [75, 25], axis=0)
    scale = (q75 - q25) / 1.349
    fallback = np.std(matrix, axis=0)
    scale = np.where(scale > 1e-12, scale, fallback)
    keep = scale > 1e-12
    if indices is not None:
        selected = np.zeros(matrix.shape[1], dtype=bool)
        selected[np.asarray(indices, dtype=int)] = True
        keep &= selected
    return ((matrix[:, keep] - center[keep]) / scale[keep],
            center, scale, keep)


def build_probe_metric_context(
        catalogue: Sequence[TheorySpec],
        topologies: Sequence[str] = DEFAULT_TOPOLOGIES) -> Dict[str, object]:
    """Freeze the robust broad-scan calibration used by later refinements.

    Refinement must not re-standardize on the candidate pair: doing so would
    change the metric after selection.  This context stores one median/scale
    pair per topology and therefore lets the regulated follow-up reproduce the
    broad score coordinate by coordinate.
    """
    context: Dict[str, object] = {
        "theory_count": len(catalogue),
        "topologies": {}, "heldout_topologies": {},
        "coordinate_groups": {
            "current_JJ": [*range(0, 4), *range(12, 16)],
            "weyl_even_ghost_source": [*range(4, 12), *range(16, 24)],
            "stress_sector_c": [*range(24, 28)],
            "cartan_shape": [*range(28, 32)],
        },
        "weight_schemes": {
            "balanced": {"current_JJ": 0.25, "weyl_even_ghost_source": 0.25,
                         "stress_sector_c": 0.25, "cartan_shape": 0.25},
            "local_ope": {"current_JJ": 0.40, "weyl_even_ghost_source": 0.30,
                          "stress_sector_c": 0.20, "cartan_shape": 0.10},
            "root_geometry": {"current_JJ": 0.15,
                              "weyl_even_ghost_source": 0.40,
                              "stress_sector_c": 0.15, "cartan_shape": 0.30},
        },
        "primary_weight_scheme": "balanced",
    }
    for topology in topologies:
        raw = probe_matrix(catalogue, topology, "discovery")
        _, center, scale, keep = _standardize(raw)
        context["topologies"][topology] = {
            "raw": raw, "center": center, "scale": scale, "keep": keep,
        }
        heldout = probe_matrix(catalogue, topology, "heldout")
        _, hcenter, hscale, hkeep = _standardize(heldout)
        context["heldout_topologies"][topology] = {
            "raw": heldout, "center": hcenter, "scale": hscale, "keep": hkeep,
        }
    return context


def _context_arrays(context: Mapping[str, object]) -> Dict[str, Array]:
    arrays: Dict[str, Array] = {}
    for bank in ("topologies", "heldout_topologies"):
        for topology, calibration in context[bank].items():
            for name in ("raw", "center", "scale", "keep"):
                arrays[f"{bank}_{topology}_{name}"] = np.asarray(calibration[name])
    return arrays


def _calibrated_matrix(context: Mapping[str, object], topology: str,
                       indices: Array = FULL_PROBE_INDICES,
                       bank: str = "topologies") -> Tuple[Array, Array]:
    calibration = context[bank][topology]
    raw = np.asarray(calibration["raw"], dtype=float)
    center = np.asarray(calibration["center"], dtype=float)
    scale = np.asarray(calibration["scale"], dtype=float)
    # This mask belongs to the frozen catalogue calibration.  Always copy it:
    # the in-place intersection below must not let an oscillator-only query
    # remove stress coordinates from later full/cross-worldsheet searches.
    keep = np.asarray(calibration["keep"], dtype=bool).copy()
    selected = np.zeros(raw.shape[1], dtype=bool)
    selected[np.asarray(indices, dtype=int)] = True
    keep &= selected
    return (raw[:, keep] - center[keep]) / scale[keep], keep


def _group_weighted_matrix(context: Mapping[str, object], topology: str,
                           indices: Array, scheme: str = "balanced",
                           bank: str = "topologies") -> Array:
    scaled, keep = _calibrated_matrix(context, topology, indices, bank)
    original_indices = np.flatnonzero(keep)
    groups = context["coordinate_groups"]
    weights = context["weight_schemes"][scheme]
    output = np.zeros_like(scaled)
    active_groups = []
    for name, group_indices in groups.items():
        positions = np.flatnonzero(np.isin(original_indices, group_indices))
        if len(positions):
            active_groups.append((name, positions))
    normalization = sum(weights[name] for name, _ in active_groups)
    for name, positions in active_groups:
        factor = math.sqrt(weights[name] / normalization / len(positions))
        output[:, positions] = scaled[:, positions] * factor
    return output


def _spec_from_dict(payload: Mapping[str, object]) -> TheorySpec:
    return TheorySpec(str(payload["family"]), int(payload["n"]),
                      int(payload["level"]))


def _algebra_pair_key(left: TheorySpec, right: TheorySpec) -> Tuple[Tuple[str, int], ...]:
    return tuple(sorted(((left.family, left.n), (right.family, right.n))))


def _fusion_element_orders(theory: AffineWZWData) -> Tuple[int, ...]:
    """Orders of the invertible level-one primaries in the fusion group."""
    fusion = theory.fusion
    orders = []
    for generator in range(len(theory.labels)):
        current = 0
        for order in range(1, len(theory.labels) + 2):
            products = np.flatnonzero(fusion[current, generator])
            if len(products) != 1:
                raise ArithmeticError("negative-control fusion ring is not pointed")
            current = int(products[0])
            if current == 0:
                orders.append(order)
                break
        else:
            raise ArithmeticError("could not determine fusion order")
    return tuple(sorted(orders))


@lru_cache(maxsize=1)
def d6_e6_exact_negative_control() -> Dict[str, object]:
    """Exact post-search veto for the deceptively close D6_1/E6_1 probes."""
    d6 = AffineWZWData(SimpleLieAlgebra("D", 6), 1)
    e6 = AffineWZWData(SimpleLieAlgebra("E", 6), 1)
    d6_orders, e6_orders = _fusion_element_orders(d6), _fusion_element_orders(e6)
    return {
        "pair": [TheorySpec("D", 6, 1).key, TheorySpec("E", 6, 1).key],
        "stage": "post-search exact spectrum audit; not used in blind ranking",
        "verdict": "hard veto of full CFT equivalence",
        "reason": "different primary counts and non-isomorphic pointed fusion groups",
        "D6_1": {"primary_count": len(d6.labels),
                 "fusion_element_orders": d6_orders},
        "E6_1": {"primary_count": len(e6.labels),
                 "fusion_element_orders": e6_orders},
    }


def _post_search_direct_audit(left: TheorySpec, right: TheorySpec
                              ) -> Optional[Dict[str, object]]:
    if {left.key, right.key} == {"D6_k1", "E6_k1"}:
        return d6_e6_exact_negative_control()
    return None


def _direct_channel_records(
        catalogue: Sequence[TheorySpec], joint: Array,
        standardized_by_topology: Mapping[str, Array], channel: str,
        top_n: int, per_algebra_pair: int, central_tolerance: float,
        sensitivity_joints: Optional[Mapping[str, Array]] = None,
        heldout_joint: Optional[Array] = None) -> list:
    metadata = {spec: theory_metadata(spec) for spec in catalogue}
    groups: Dict[Tuple[str, int], list] = {}
    for index, spec in enumerate(catalogue):
        groups.setdefault((spec.family, spec.n), []).append(index)
    group_keys = sorted(groups)
    winners = []
    for group_position, left_key in enumerate(group_keys):
        left_indices = np.asarray(groups[left_key], dtype=int)
        left_vectors = joint[left_indices]
        left_norm = np.einsum("ij,ij->i", left_vectors, left_vectors)
        for right_key in group_keys[group_position + 1:]:
            right_indices = np.asarray(groups[right_key], dtype=int)
            right_vectors = joint[right_indices]
            right_norm = np.einsum("ij,ij->i", right_vectors, right_vectors)
            distance_squared = np.maximum(
                left_norm[:, None] + right_norm[None, :]
                - 2 * left_vectors @ right_vectors.T, 0.0
            )
            if channel == "full_equivalence":
                left_c = np.asarray([
                    metadata[catalogue[index]]["central_charge"]
                    for index in left_indices
                ], dtype=float)
                right_c = np.asarray([
                    metadata[catalogue[index]]["central_charge"]
                    for index in right_indices
                ], dtype=float)
                relative = np.abs(left_c[:, None] - right_c[None, :]) \
                    / np.maximum(
                        np.maximum(np.abs(left_c)[:, None],
                                   np.abs(right_c)[None, :]), 1e-15
                    )
                exact_match = np.asarray([
                    [_central_charge_fraction(catalogue[left_index])
                     == _central_charge_fraction(catalogue[right_index])
                     for right_index in right_indices]
                    for left_index in left_indices
                ], dtype=bool)
                allowed = exact_match if central_tolerance <= 0 else (
                    exact_match | (relative <= central_tolerance)
                )
                distance_squared[~allowed] = np.inf
            flat = distance_squared.ravel()
            finite_count = int(np.sum(np.isfinite(flat)))
            keep_count = min(int(per_algebra_pair), finite_count)
            if keep_count == 0:
                continue
            selected = np.argpartition(flat, keep_count - 1)[:keep_count]
            for flat_index in selected:
                left_offset, right_offset = np.unravel_index(
                    int(flat_index), distance_squared.shape
                )
                winners.append((float(flat[flat_index]),
                                int(left_indices[left_offset]),
                                int(right_indices[right_offset])))

    winners.sort(key=lambda item: (item[0], catalogue[item[1]].key,
                                   catalogue[item[2]].key))
    null_scores = np.sqrt(np.asarray([item[0] for item in winners], dtype=float))
    null_median = float(np.median(null_scores)) if len(null_scores) else np.nan
    records = []
    for blind_rank, (distance_squared, left_index, right_index) in enumerate(
            winners[:top_n], 1):
        left, right = catalogue[left_index], catalogue[right_index]
        c_left = float(metadata[left]["central_charge"])
        c_right = float(metadata[right]["central_charge"])
        record = {
            "kind": ("direct_full_equivalence_candidate" if channel == "full_equivalence"
                     else "oscillator_only_coincidence"),
            "channel": channel,
            "status": ("c-matched full NN-probe candidate; exact CFT tests required"
                       if channel == "full_equivalence" else
                       "oscillator-only coincidence; not a duality test"),
            "left": left.to_dict(), "right": right.to_dict(),
            "score": float(math.sqrt(distance_squared)),
            "blind_rank_after_algebra_pair_deduplication": int(blind_rank),
            "central_charge_residual": float(abs(c_left - c_right)),
            "relative_central_charge_residual": float(
                abs(c_left - c_right) / max(abs(c_left), abs(c_right), 1e-15)),
            "central_charge_match_required": channel == "full_equivalence",
            "exact_central_charge_match": (
                _central_charge_fraction(left) == _central_charge_fraction(right)
            ),
            "topology_scores": {
                topology: float(np.linalg.norm(values[left_index]
                                               - values[right_index]))
                for topology, values in standardized_by_topology.items()
            },
        }
        record["empirical_algebra_pair_null"] = {
            "pair_minimum_count": len(winners),
            "lower_tail_fraction": float(blind_rank / max(len(winners), 1)),
            "score_over_null_median": float(
                record["score"] / max(null_median, 1e-15)),
            "interpretation": ("descriptive local-density diagnostic, not a "
                               "p-value because catalogue pairs are dependent"),
        }
        if sensitivity_joints:
            scheme_scores = {}
            for scheme, scheme_joint in sensitivity_joints.items():
                scheme_scores[scheme] = float(np.linalg.norm(
                    scheme_joint[left_index] - scheme_joint[right_index]
                ))
            values = np.asarray(list(scheme_scores.values()), dtype=float)
            sensitivity_ratio = float(np.max(values) / max(np.min(values), 1e-15))
            record["weight_sensitivity"] = {
                "scheme_scores": scheme_scores,
                "max_to_min_score_ratio": sensitivity_ratio,
                "stable_within_factor_two": sensitivity_ratio <= 2.0,
            }
        if heldout_joint is not None:
            heldout_score = float(np.linalg.norm(
                heldout_joint[left_index] - heldout_joint[right_index]
            ))
            ratio = heldout_score / max(record["score"], 1e-15)
            record["heldout_holonomy_validation"] = {
                "score": heldout_score, "heldout_to_discovery_ratio": ratio,
                "stable_within_factor_two": 0.5 <= ratio <= 2.0,
            }
        record["catalogue_stability"] = {
            "status": "unresolved",
            "required": "repeat blind rank under larger rank/level bounds",
        }
        record["promotion_eligible"] = False
        record["promotion_blockers"] = [
            "catalogue-bound stability unresolved",
            "representation-resolved exact CFT validation not run",
        ]
        # Labels/audits are attached only after the blind score and rank exist.
        audit = _post_search_direct_audit(left, right)
        record["post_search_exact_audit"] = audit
        if audit is not None and channel == "full_equivalence":
            record["status"] = "post-search exact spectrum veto; not a duality candidate"
        records.append(record)
        record["channel_rank_after_pair_deduplication"] = blind_rank
    return records


def search_direct_probe_channels(
        catalogue: Sequence[TheorySpec], top_n: int = 40,
        topologies: Sequence[str] = DEFAULT_TOPOLOGIES,
        central_tolerance: float = 0.0,
        per_algebra_pair: int = 1,
        metric_context: Optional[Mapping[str, object]] = None
        ) -> Tuple[Dict[str, list], Dict[str, object]]:
    """Blind direct screen split into full-equivalence and oscillator channels."""
    if len(catalogue) < 2:
        return {"full_equivalence": [], "oscillator_only": []}, {}
    context = (dict(metric_context) if metric_context is not None else
               build_probe_metric_context(catalogue, topologies))
    primary_scheme = str(context["primary_weight_scheme"])
    schemes = tuple(context["weight_schemes"])
    full_parts = {scheme: [] for scheme in schemes}
    oscillator_parts = {scheme: [] for scheme in schemes}
    heldout_full_parts, heldout_oscillator_parts = [], []
    full_by_topology, oscillator_by_topology = {}, {}
    for topology in topologies:
        for scheme in schemes:
            full = _group_weighted_matrix(
                context, topology, FULL_PROBE_INDICES, scheme
            ) / math.sqrt(len(topologies))
            oscillator = _group_weighted_matrix(
                context, topology, OSCILLATOR_PROBE_INDICES, scheme
            ) / math.sqrt(len(topologies))
            full_parts[scheme].append(full)
            oscillator_parts[scheme].append(oscillator)
            if scheme == primary_scheme:
                full_by_topology[topology] = full
                oscillator_by_topology[topology] = oscillator
        heldout_full_parts.append(_group_weighted_matrix(
            context, topology, FULL_PROBE_INDICES, primary_scheme,
            bank="heldout_topologies",
        ) / math.sqrt(len(topologies)))
        heldout_oscillator_parts.append(_group_weighted_matrix(
            context, topology, OSCILLATOR_PROBE_INDICES, primary_scheme,
            bank="heldout_topologies",
        ) / math.sqrt(len(topologies)))
    full_joints = {scheme: np.concatenate(parts, axis=1)
                   for scheme, parts in full_parts.items()}
    oscillator_joints = {scheme: np.concatenate(parts, axis=1)
                         for scheme, parts in oscillator_parts.items()}
    full_joint = full_joints[primary_scheme]
    oscillator_joint = oscillator_joints[primary_scheme]
    heldout_full_joint = np.concatenate(heldout_full_parts, axis=1)
    heldout_oscillator_joint = np.concatenate(heldout_oscillator_parts, axis=1)
    channels = {
        "full_equivalence": _direct_channel_records(
            catalogue, full_joint, full_by_topology, "full_equivalence",
            top_n, per_algebra_pair, central_tolerance,
            sensitivity_joints=full_joints,
            heldout_joint=heldout_full_joint,
        ),
        "oscillator_only": _direct_channel_records(
            catalogue, oscillator_joint, oscillator_by_topology, "oscillator_only",
            top_n, per_algebra_pair, central_tolerance,
            sensitivity_joints=oscillator_joints,
            heldout_joint=heldout_oscillator_joint,
        ),
    }
    context["full_joint_standardized"] = full_joint
    context["oscillator_joint_standardized"] = oscillator_joint
    context["full_weight_sensitivity_joints"] = full_joints
    context["oscillator_weight_sensitivity_joints"] = oscillator_joints
    context["heldout_full_joint_standardized"] = heldout_full_joint
    context["heldout_oscillator_joint_standardized"] = heldout_oscillator_joint
    return channels, context


def search_direct_probe_coincidences(
        catalogue: Sequence[TheorySpec], top_n: int = 40,
        topologies: Sequence[str] = DEFAULT_TOPOLOGIES,
        central_tolerance: float = 0.0,
        per_algebra_pair: int = 1) -> Tuple[list, Dict[str, Array]]:
    """Compatibility wrapper returning only the c-matched direct channel."""
    channels, context = search_direct_probe_channels(
        catalogue, top_n=top_n, topologies=topologies,
        central_tolerance=central_tolerance,
        per_algebra_pair=per_algebra_pair,
    )
    arrays = _context_arrays(context)
    arrays["joint_standardized"] = context["full_joint_standardized"]
    arrays["oscillator_joint_standardized"] = context["oscillator_joint_standardized"]
    return channels["full_equivalence"], arrays


def _known_embedding_label(left: TheorySpec, right: TheorySpec,
                           parent: TheorySpec) -> Optional[str]:
    pair = sorted((left, right))
    left, right = pair[0], pair[1]
    if parent.family == "A" and parent.level == 1 \
            and left.family == right.family == "A":
        n_fund, k_fund = left.n + 1, right.n + 1
        if left.level == k_fund and right.level == n_fund \
                and parent.n + 1 == n_fund * k_fund:
            return "known type-A level-rank conformal embedding"
    if parent.family == "D" and parent.level == 1 \
            and left.family == right.family == "D":
        # so(2n)_{2m} x so(2m)_{2n} is conformally embedded in
        # so(4nm)_1 = D_{2nm,1} for the even-orthogonal control family.
        if (left.level == 2 * right.n
                and right.level == 2 * left.n
                and parent.n == 2 * left.n * right.n):
            return "known even-orthogonal D-type level-rank conformal embedding"
    if parent == TheorySpec("E", 8, 1):
        strange = {
            frozenset((TheorySpec("A", 1, 1), TheorySpec("E", 7, 1))):
                "known E8 level-one strange duality A1--E7",
            frozenset((TheorySpec("A", 2, 1), TheorySpec("E", 6, 1))):
                "known E8 level-one strange duality A2--E6",
            frozenset((TheorySpec("A", 3, 1), TheorySpec("D", 5, 1))):
                ("known E8 level-one mutual conformal pair A3--D5; "
                 "not one of the Boysal--Pauly strange-duality theorems"),
            frozenset((TheorySpec("A", 4, 1),)):
                "known E8 level-one strange duality A4--A4",
            frozenset((TheorySpec("D", 4, 1),)):
                "known E8 level-one strange duality D4--D4",
        }
        key = frozenset((left, right))
        return strange.get(key)
    exceptional = {
        (TheorySpec("E", 6, 1),
         frozenset((TheorySpec("A", 1, 1), TheorySpec("A", 5, 1)))):
            "known E6 level-one mutual conformal pair A1--A5",
        (TheorySpec("E", 7, 1),
         frozenset((TheorySpec("A", 1, 1), TheorySpec("D", 6, 1)))):
            "known E7 level-one mutual conformal pair A1--D6",
        (TheorySpec("E", 7, 1),
         frozenset((TheorySpec("A", 2, 1), TheorySpec("A", 5, 1)))):
            "known E7 level-one mutual conformal pair A2--A5",
    }
    label = exceptional.get((parent, frozenset((left, right))))
    if label is not None:
        return label
    return None


def _cartan_determinant(spec: TheorySpec) -> int:
    """Determinant of the finite simply-laced root lattice Gram matrix."""
    if spec.family == "A":
        return spec.n + 1
    if spec.family == "D":
        return 4
    return {6: 3, 7: 2, 8: 1}[spec.n]


def structural_embedding_gate(left: TheorySpec, right: TheorySpec,
                              parent: TheorySpec) -> Dict[str, object]:
    """Cheap necessary gates for a proposed conformal embedding.

    For a full-rank level-one simply-laced embedding, the direct-sum root
    lattice must be an integral finite-index sublattice of the parent root
    lattice.  Hence ``det(L_left)det(L_right)/det(L_parent)`` must be the
    square of an integer.  This is only a necessary condition, but it rules
    out central-charge accidents such as A1_1+A1_1 inside A2_1 without using
    any literature label.
    """
    left_meta, right_meta, parent_meta = (
        theory_metadata(spec) for spec in (left, right, parent)
    )
    rank_gap = int(parent_meta["rank"] - left_meta["rank"] - right_meta["rank"])
    dimension_gap = int(parent_meta["dimension"] - left_meta["dimension"]
                        - right_meta["dimension"])
    checks = {
        "rank_capacity": rank_gap,
        "grade_one_dimension_capacity": dimension_gap,
    }
    if rank_gap < 0:
        return {"verdict": "hard_reject", "gate": "rank_capacity",
                "reason": "subalgebra rank exceeds parent rank", **checks}
    if dimension_gap < 0:
        return {"verdict": "hard_reject", "gate": "grade_one_dimension_capacity",
                "reason": "subalgebra grade-one dimension exceeds parent", **checks}

    all_level_one = left.level == right.level == parent.level == 1
    if all_level_one and rank_gap == 0:
        numerator = _cartan_determinant(left) * _cartan_determinant(right)
        denominator = _cartan_determinant(parent)
        quotient = numerator // denominator if numerator % denominator == 0 else None
        square_index = (math.isqrt(quotient) if quotient is not None else None)
        is_square = (quotient is not None
                     and square_index * square_index == quotient)
        lattice = {
            "left_times_right_determinant": numerator,
            "parent_determinant": denominator,
            "index_squared": quotient,
            "integer_index": square_index if is_square else None,
        }
        if not is_square:
            return {
                "verdict": "hard_reject",
                "gate": "full_rank_level_one_root_lattice",
                "reason": ("determinant ratio is not the square of an integer, "
                           "so no isometric full-rank root-sublattice inclusion exists"),
                "root_lattice": lattice, **checks,
            }
        return {
            "verdict": "passes_necessary_gates_only",
            "gate": "full_rank_level_one_root_lattice",
            "reason": ("integer lattice index exists; branching and closure remain "
                       "unvalidated"),
            "root_lattice": lattice, **checks,
        }
    return {
        "verdict": "passes_necessary_gates_only",
        "gate": "capacity_only",
        "reason": ("determinant gate applies only to full-rank level-one ADE "
                   "embeddings; this case still needs an explicit embedding index"),
        **checks,
    }


def search_commutant_stress_candidates(
        catalogue: Sequence[TheorySpec], top_n: int = 80,
        central_tolerance: float = 1e-10,
        parent_level: int = 1,
        per_algebra_triple: int = 4,
        return_audit: bool = False):
    """Search pair-plus-parent triples visible to the Sugawara NN probes.

    A hit means ``c_left+c_right=c_parent`` within tolerance, together with
    non-negative rank and grade-one dimension capacity.  Those are necessary
    screens for the familiar embeddings, never sufficient conditions.
    """
    parents = [spec for spec in catalogue if spec.level == parent_level]
    metadata = {spec: theory_metadata(spec) for spec in catalogue}
    charge_bins: Dict[Fraction, list] = {}
    for spec in catalogue:
        _, dimension, _, h_vee = _ade_invariants(spec.family, spec.n)
        charge = Fraction(spec.level * dimension, spec.level + h_vee)
        charge_bins.setdefault(charge, []).append(spec)
    parent_bins: Dict[Fraction, list] = {}
    for spec in parents:
        _, dimension, _, h_vee = _ade_invariants(spec.family, spec.n)
        charge = Fraction(spec.level * dimension, spec.level + h_vee)
        parent_bins.setdefault(charge, []).append(spec)
    for values in charge_bins.values():
        values.sort()
    for values in parent_bins.values():
        values.sort()

    record_buckets: Dict[Tuple[Tuple[str, int], ...], list] = {}
    rejected_buckets: Dict[Tuple[Tuple[str, int], ...], list] = {}

    def structural_key(record):
        return (
            abs(record["rank_capacity"]),
            abs(record["grade_one_dimension_capacity"]),
            record["left"]["level"] + record["right"]["level"],
            record["left"]["key"], record["right"]["key"],
            record["parent"]["key"],
        )

    def retain(buckets, record):
        left = _spec_from_dict(record["left"])
        right = _spec_from_dict(record["right"])
        parent = _spec_from_dict(record["parent"])
        key = (*_algebra_pair_key(left, right),
               (parent.family, parent.n))
        bucket = buckets.setdefault(key, [])
        bucket.append(record)
        bucket.sort(key=structural_key)
        del bucket[int(per_algebra_triple):]
    charges = sorted(charge_bins)
    for parent_charge in sorted(parent_bins):
        for left_charge in charges:
            right_charge = parent_charge - left_charge
            if left_charge > right_charge:
                break
            if right_charge not in charge_bins:
                continue
            left_values = charge_bins[left_charge]
            right_values = charge_bins[right_charge]
            theory_pairs = (combinations_with_replacement(left_values, 2)
                            if left_charge == right_charge else
                            ((left, right) for left in left_values
                             for right in right_values))
            for left, right in theory_pairs:
                if right < left:
                    left, right = right, left
                for parent in parent_bins[parent_charge]:
                    pm = metadata[parent]
                    residual = 0.0  # exact Fraction bin match
                    gate = structural_embedding_gate(left, right, parent)
                    record = {
                        "kind": "commutant_stress_candidate",
                        "status": ("blind exact central-charge screen plus necessary "
                                   "structural gates"),
                        "left": left.to_dict(), "right": right.to_dict(),
                        "parent": parent.to_dict(),
                        "central_charge_residual": residual,
                        "relative_central_charge_residual": 0.0,
                        "exact_central_charge_bin": {
                            "numerator": parent_charge.numerator,
                            "denominator": parent_charge.denominator,
                        },
                        "rank_capacity": int(gate["rank_capacity"]),
                        "grade_one_dimension_capacity": int(
                            gate["grade_one_dimension_capacity"]),
                        "structural_gate": gate,
                    }
                    if gate["verdict"] == "hard_reject":
                        record["status"] = (
                            "hard rejected by a necessary structural gate")
                        retain(rejected_buckets, record)
                    else:
                        retain(record_buckets, record)
    records = [record for bucket in record_buckets.values() for record in bucket]
    rejected = [record for bucket in rejected_buckets.values() for record in bucket]
    records.sort(key=lambda item: (
        item["relative_central_charge_residual"],
        item["parent"]["family"], item["parent"]["n"],
        item["left"]["key"], item["right"]["key"],
    ))
    # Freeze the blind ordering before any literature-control label is looked up.
    for blind_rank, record in enumerate(records, 1):
        record["blind_rank"] = blind_rank
    for record in records:
        left = _spec_from_dict(record["left"])
        right = _spec_from_dict(record["right"])
        parent = _spec_from_dict(record["parent"])
        label = _known_embedding_label(left, right, parent)
        record["post_search_label"] = label
        record["known_control"] = label  # backwards-compatible export field
    rejected.sort(key=lambda item: (
        item["relative_central_charge_residual"], item["parent"]["key"],
        item["left"]["key"], item["right"]["key"],
    ))
    controls = [
        {"label": record["post_search_label"],
         "blind_rank": record["blind_rank"],
         "left": record["left"], "right": record["right"],
         "parent": record["parent"],
         "structural_gate": record["structural_gate"]}
        for record in records if record["post_search_label"] is not None
    ]
    audit = {
        "ranking_policy": ("blind ranking uses only residual and deterministic theory "
                           "keys after retaining a bounded number per finite-algebra "
                           "triple; literature labels are an after-the-fact ablation"),
        "per_algebra_triple_retention": int(per_algebra_triple),
        "candidates": records[:top_n],
        "all_candidates": records,
        "structural_rejections": rejected,
        "post_search_control_recovery": controls,
    }
    return audit if return_audit else records[:top_n]


def search_cross_worldsheet_coincidences(
        catalogue: Sequence[TheorySpec], left_topology: str = "plane",
        right_topology: str = "torus_square", top_n: int = 40,
        exclude_same_theory: bool = True,
        exclude_same_finite_algebra: bool = True,
        per_algebra_pair: int = 1,
        metric_context: Optional[Mapping[str, object]] = None
        ) -> Tuple[list, Dict[str, object]]:
    """Compare relative probe positions after separately standardizing worldsheets."""
    context = (dict(metric_context) if metric_context is not None else
               build_probe_metric_context(
                   catalogue, tuple(dict.fromkeys((left_topology, right_topology)))
               ))
    left_calibration = context["topologies"][left_topology]
    right_calibration = context["topologies"][right_topology]
    left_raw = np.asarray(left_calibration["raw"], dtype=float)
    right_raw = np.asarray(right_calibration["raw"], dtype=float)
    left_center = np.asarray(left_calibration["center"], dtype=float)
    right_center = np.asarray(right_calibration["center"], dtype=float)
    left_scale = np.asarray(left_calibration["scale"], dtype=float)
    right_scale = np.asarray(right_calibration["scale"], dtype=float)
    common_keep = (np.asarray(left_calibration["keep"], dtype=bool)
                   & np.asarray(right_calibration["keep"], dtype=bool))
    primary_scheme = str(context["primary_weight_scheme"])
    left_scaled = _group_weighted_matrix(
        context, left_topology, FULL_PROBE_INDICES, primary_scheme
    )
    right_scaled = _group_weighted_matrix(
        context, right_topology, FULL_PROBE_INDICES, primary_scheme
    )
    sensitivity = {
        scheme: (
            _group_weighted_matrix(
                context, left_topology, FULL_PROBE_INDICES, scheme
            ),
            _group_weighted_matrix(
                context, right_topology, FULL_PROBE_INDICES, scheme
            ),
        )
        for scheme in context["weight_schemes"]
    }
    heldout_left = _group_weighted_matrix(
        context, left_topology, FULL_PROBE_INDICES, primary_scheme,
        bank="heldout_topologies",
    )
    heldout_right = _group_weighted_matrix(
        context, right_topology, FULL_PROBE_INDICES, primary_scheme,
        bank="heldout_topologies",
    )
    groups: Dict[Tuple[str, int], list] = {}
    for index, spec in enumerate(catalogue):
        groups.setdefault((spec.family, spec.n), []).append(index)
    keys = sorted(groups)
    key_pairs = (combinations_with_replacement(keys, 2)
                 if not exclude_same_finite_algebra else
                 ((left_key, right_key)
                  for position, left_key in enumerate(keys)
                  for right_key in keys[position + 1:]))
    winners = []
    for left_key, right_key in key_pairs:
        left_indices = np.asarray(groups[left_key], dtype=int)
        right_indices = np.asarray(groups[right_key], dtype=int)
        orientations = [(left_indices, right_indices)]
        if left_key != right_key:
            orientations.append((right_indices, left_indices))
        block_winners = []
        for oriented_left, oriented_right in orientations:
            left_block = left_scaled[oriented_left]
            right_block = right_scaled[oriented_right]
            d2 = np.maximum(
                np.einsum("ij,ij->i", left_block, left_block)[:, None]
                + np.einsum("ij,ij->i", right_block, right_block)[None, :]
                - 2 * left_block @ right_block.T, 0.0
            )
            if left_key == right_key and exclude_same_theory:
                np.fill_diagonal(d2, np.inf)
            flat = d2.ravel()
            finite_count = int(np.sum(np.isfinite(flat)))
            keep_count = min(int(per_algebra_pair), finite_count)
            if keep_count == 0:
                continue
            selected = np.argpartition(flat, keep_count - 1)[:keep_count]
            for flat_index in selected:
                left_offset, right_offset = np.unravel_index(
                    int(flat_index), d2.shape
                )
                block_winners.append((float(flat[flat_index]),
                                      int(oriented_left[left_offset]),
                                      int(oriented_right[right_offset])))
        block_winners.sort(key=lambda item: item[0])
        winners.extend(block_winners[:per_algebra_pair])
    winners.sort(key=lambda item: (item[0], catalogue[item[1]].key,
                                   catalogue[item[2]].key))
    null_scores = np.sqrt(np.asarray([item[0] for item in winners], dtype=float))
    null_median = float(np.median(null_scores)) if len(null_scores) else np.nan
    candidates = []
    for blind_rank, (score_squared, left_index, right_index) in enumerate(
            winners[:top_n], 1):
        left, right = catalogue[left_index], catalogue[right_index]
        scheme_scores = {
            scheme: float(np.linalg.norm(left_matrix[left_index]
                                         - right_matrix[right_index]))
            for scheme, (left_matrix, right_matrix) in sensitivity.items()
        }
        sensitivity_values = np.asarray(list(scheme_scores.values()))
        heldout_score = float(np.linalg.norm(
            heldout_left[left_index] - heldout_right[right_index]
        ))
        score = float(math.sqrt(score_squared))
        candidates.append({
            "kind": "cross_worldsheet_probe_coincidence",
            "status": ("very weak standardized response match; topology change "
                       "and finite probes preclude a duality claim"),
            "left": left.to_dict(), "right": right.to_dict(),
            "left_topology": left_topology,
            "right_topology": right_topology,
            "score": score,
            "blind_rank_after_algebra_pair_deduplication": int(blind_rank),
            "central_charge_residual": float(abs(
                theory_metadata(left)["central_charge"]
                - theory_metadata(right)["central_charge"])),
            "post_search_exact_audit": _post_search_direct_audit(left, right),
            "within_topology_pair_rank": int(blind_rank),
            "channel_rank_after_pair_deduplication": int(blind_rank),
            "weight_sensitivity": {
                "scheme_scores": scheme_scores,
                "max_to_min_score_ratio": float(
                    np.max(sensitivity_values)
                    / max(np.min(sensitivity_values), 1e-15)),
                "stable_within_factor_two": bool(
                    np.max(sensitivity_values)
                    / max(np.min(sensitivity_values), 1e-15) <= 2.0),
            },
            "heldout_holonomy_validation": {
                "score": heldout_score,
                "heldout_to_discovery_ratio": heldout_score / max(score, 1e-15),
                "stable_within_factor_two": bool(
                    0.5 <= heldout_score / max(score, 1e-15) <= 2.0),
            },
            "empirical_algebra_pair_null": {
                "pair_minimum_count": len(winners),
                "lower_tail_fraction": blind_rank / max(len(winners), 1),
                "score_over_null_median": score / max(null_median, 1e-15),
                "interpretation": "descriptive density diagnostic, not a p-value",
            },
            "catalogue_stability": {
                "status": "unresolved",
                "required": "repeat blind rank under larger rank/level bounds",
            },
            "promotion_eligible": False,
            "promotion_blockers": [
                "catalogue-bound stability unresolved",
                "no topology-changing CFT equivalence criterion has been validated",
            ],
        })
    context["cross_common_keep"] = common_keep
    context["cross_left_topology"] = left_topology
    context["cross_right_topology"] = right_topology
    context["cross_left_standardized"] = left_scaled
    context["cross_right_standardized"] = right_scaled
    return candidates, context


def _projected_moment_batches(stage: RefinementStage, radii: Array,
                              seed: int, chunk_size: int = 1_000_000) -> Array:
    """Importance-stratified estimates of ``I_1,I_2,I_4``.

    The estimator samples from ``q_n(k) proportional to
    k^(n-1) exp(-epsilon*k)``.  Thus even the fourth-derivative moment is a
    bounded Bessel average instead of a UV-heavy reweighted observable.  One
    random shift per equal-probability stratum gives independent randomized
    quadratures across batches and maps efficiently to CUDA.
    """
    if stage.epsilon <= 0:
        raise ValueError("projected refinement requires epsilon > 0")
    radii = np.asarray(radii, dtype=float)
    result = np.empty((stage.mc_batches, 3, len(radii)), dtype=float)
    seeds = np.random.SeedSequence(seed).generate_state(stage.mc_batches)
    for batch_index, batch_seed in enumerate(seeds):
        rng = _rng(int(batch_seed))
        for order_index, order in enumerate((1, 2, 4)):
            p_lo = (gpu_special.gammainc(order, stage.epsilon * stage.k_min)
                    if HAS_CUPY else
                    gammainc(order, stage.epsilon * stage.k_min))
            p_hi = (gpu_special.gammainc(order, stage.epsilon * stage.k_max)
                    if HAS_CUPY else
                    gammainc(order, stage.epsilon * stage.k_max))
            probability_width = float(_to_numpy(p_hi - p_lo))
            normalization = (math.gamma(order) / stage.epsilon ** order
                             * probability_width)
            offset = float(_to_numpy(rng.random()))
            sums = cp.zeros(len(radii), dtype=cp.float64)
            completed = 0
            while completed < stage.features_per_batch:
                stop = min(completed + int(chunk_size), stage.features_per_batch)
                u = (cp.arange(completed, stop, dtype=cp.float64) + offset) \
                    / stage.features_per_batch
                probability = p_lo + u * (p_hi - p_lo)
                radial = ((gpu_special.gammaincinv(order, probability)
                           if HAS_CUPY else gammaincinv(order, probability))
                          / stage.epsilon)
                for radius_index, radius in enumerate(radii):
                    x = 2.0 * radius * radial
                    if HAS_CUPY:
                        j0 = gpu_special.j0(x)
                        j1 = gpu_special.j1(x)
                    else:
                        j0 = jv(0, x)
                        j1 = jv(1, x)
                    if order == 1:
                        value = j1
                    else:
                        j2 = 2.0 * j1 / x - j0
                        if order == 2:
                            value = j2
                        else:
                            j3 = 4.0 * j2 / x - j1
                            value = 6.0 * j3 / x - j2
                    sums[radius_index] += cp.sum(value)
                completed = stop
            mean = _to_numpy(sums) / stage.features_per_batch
            result[batch_index, order_index] = (
                normalization * (2.0 * radii) ** order * mean
            )
    return result


@lru_cache(maxsize=64)
def _exact_moments(k_min: float, k_max: float, epsilon: float,
                   radii: Tuple[float, ...]) -> Array:
    exact = ExactStat(k_min, k_max, epsilon)
    values = [exact.In(order, 1, np.asarray(radii)) for order in (1, 2, 4)]
    return np.asarray(values, dtype=float)


def _plane_refinement_vectors(spec: TheorySpec, stage: RefinementStage,
                              seed: int) -> Tuple[Array, Dict[str, Array]]:
    """Independent plane RF estimates, calibrated to the broad probe schema."""
    meta = theory_metadata(spec)
    rank = int(meta["rank"])
    positive_roots = int(meta["positive_roots"])
    z = PROBE_POINTS
    radii = np.abs(z)
    estimated = _projected_moment_batches(stage, radii, seed)
    exact = _exact_moments(stage.k_min, stage.k_max, stage.epsilon,
                           tuple(float(value) for value in radii))
    i1, i2, i4 = (estimated[:, index] for index in range(3))
    x1, x2, x4 = exact
    normalization = 2 * np.pi * (
        expi(-stage.epsilon * stage.k_max)
        - expi(-stage.epsilon * stage.k_min)
    )
    h = float(meta["dual_coxeter"])
    current_scalar = ((spec.level + h) * np.pi / (4 * normalization) * i2
                      + h * 4 * np.pi ** 2 / normalization ** 2 * i1 ** 2)
    current_exact = ((spec.level + h) * np.pi / (4 * normalization) * x2
                     + h * 4 * np.pi ** 2 / normalization ** 2 * x1 ** 2)
    current_ratio = current_scalar / current_exact[None, :]
    current = (2.0 * rank * spec.level / z ** 2)[None, :] * current_ratio

    eta_b = np.pi ** 2 * i2 ** 2 / (32 * normalization ** 2 * z ** 4)
    eta_g = -np.pi ** 2 * i2 ** 2 / (normalization ** 2 * z ** 4)
    eta_d = np.pi * i4 / (16 * normalization * z ** 4)
    exact_b = np.pi ** 2 * x2 ** 2 / (32 * normalization ** 2 * z ** 4)
    exact_g = -np.pi ** 2 * x2 ** 2 / (normalization ** 2 * z ** 4)
    exact_d = np.pi * x4 / (16 * normalization * z ** 4)
    a_rho2 = float(meta["a_rho_squared"])
    c_b = rank * np.real(eta_b / exact_b[None, :])
    c_g = 2 * positive_roots * np.real(eta_g / exact_g[None, :])
    c_d = -12 * a_rho2 * np.real(eta_d / exact_d[None, :])
    c_total = c_b + c_g + c_d

    ghost_ratio = i1 / x1[None, :]
    one_ghost = (1.0 / z)[None, :] * ghost_ratio
    ghost = np.concatenate([
        positive_roots * one_ghost,
        positive_roots * one_ghost,
    ], axis=1)
    complex_block = np.concatenate([current, ghost], axis=1)
    cartan = _cartan_spectral_moments(spec)
    tails = np.column_stack([
        np.mean(c_b, axis=1), np.mean(c_g, axis=1),
        np.mean(c_d, axis=1), np.mean(c_total, axis=1),
        *[np.full(stage.mc_batches, value) for value in cartan],
    ])
    vectors = np.concatenate([complex_block.real, complex_block.imag, tails], axis=1)
    diagnostics = {
        "moments": estimated,
        "exact_moments": exact,
        "current_ratio": current_ratio,
        "c_boson": c_b, "c_ghost": c_g,
        "c_background": c_d, "c_total": c_total,
        "quadrature_relative_moment_error": (
            (estimated - exact[None, :, :])
            / np.maximum(np.abs(exact)[None, :, :], 1e-15)
        ),
        "regulator_relative_moment_bias": (
            (exact - np.asarray([1.0, 2.0, 48.0])[:, None])
            / np.asarray([1.0, 2.0, 48.0])[:, None]
        ),
        "total_relative_moment_error_to_continuum": (
            (estimated - np.asarray([1.0, 2.0, 48.0])[None, :, None])
            / np.asarray([1.0, 2.0, 48.0])[None, :, None]
        ),
    }
    return vectors, diagnostics


def _torus_regulated_vector(spec: TheorySpec, stage: RefinementStage,
                            topology: str = "torus_square",
                            probe_variant: str = "discovery") -> Tuple[Array, int]:
    """Heat-regulated torus probe and the total number of retained modes."""
    tau = TOPOLOGY_TAU[topology]
    model = TorusSpectralRandomFeatures(
        tau=tau, spectral_tolerance=stage.spectral_tolerance
    )
    meta = theory_metadata(spec)
    current = -model.current_kernel(PROBE_POINTS, stage.torus_heat_time)
    current_trace = 2.0 * int(meta["rank"]) * spec.level * current
    ghost_sums, mode_count = [], model.mode_count(stage.torus_heat_time)
    holonomies = _canonical_holonomies(spec.family, spec.n)
    if probe_variant == "discovery":
        holonomies = holonomies[:2]
    elif probe_variant == "heldout":
        holonomies = holonomies[2:]
    else:
        raise ValueError("probe_variant must be 'discovery' or 'heldout'")
    for holonomy in holonomies:
        rounded = np.round(np.asarray(holonomy), 13)
        unique, multiplicity = np.unique(rounded, return_counts=True)
        response = np.zeros(len(PROBE_POINTS), dtype=complex)
        for alpha, count in zip(unique, multiplicity):
            positive = model.twisted_ghost_kernel(
                PROBE_POINTS, float(alpha), stage.torus_heat_time)
            negative = model.twisted_ghost_kernel(
                PROBE_POINTS, float(-alpha), stage.torus_heat_time)
            response += 0.5 * count * (positive + negative)
            mode_count += model.mode_count(stage.torus_heat_time, float(alpha))
            mode_count += model.mode_count(stage.torus_heat_time, float(-alpha))
        ghost_sums.extend(response)
    sectors = meta["sector_central_charges"]
    tail = np.asarray([
        sectors["boson"], sectors["beta_gamma"],
        sectors["background_charge"], meta["central_charge"],
        *_cartan_spectral_moments(spec),
    ], dtype=float)
    block = np.concatenate([current_trace, np.asarray(ghost_sums)])
    vector = np.concatenate([block.real, block.imag, tail])
    if vector.shape != (32,):
        raise AssertionError(
            f"regulated {probe_variant} torus schema drifted to {vector.shape}"
        )
    return vector, int(mode_count)


def _relative_l2(left: Array, right: Array) -> Array:
    left, right = np.asarray(left), np.asarray(right)
    numerator = np.linalg.norm(left - right, axis=-1)
    denominator = np.sqrt(0.5 * (
        np.linalg.norm(left, axis=-1) ** 2
        + np.linalg.norm(right, axis=-1) ** 2
    ))
    return numerator / np.maximum(denominator, 1e-15)


def _regulated_topology_batches(spec: TheorySpec, topology: str,
                                stage: RefinementStage, seed: int
                                ) -> Tuple[Array, Dict[str, Array], int]:
    if topology == "plane":
        vectors, diagnostics = _plane_refinement_vectors(spec, stage, seed)
        return vectors, diagnostics, 0
    vector, modes = _torus_regulated_vector(spec, stage, topology)
    return (np.broadcast_to(vector, (stage.mc_batches, len(vector))).copy(),
            {}, modes)


def _standardized_batches(vectors: Array, calibration: Mapping[str, Array],
                          indices: Array = FULL_PROBE_INDICES,
                          extra_keep: Optional[Array] = None) -> Tuple[Array, Array]:
    vectors = np.asarray(vectors, dtype=float)
    center = np.asarray(calibration["center"], dtype=float)
    scale = np.asarray(calibration["scale"], dtype=float)
    keep = np.asarray(calibration["keep"], dtype=bool).copy()
    selected = np.zeros(vectors.shape[1], dtype=bool)
    selected[np.asarray(indices, dtype=int)] = True
    keep &= selected
    if extra_keep is not None:
        keep &= np.asarray(extra_keep, dtype=bool)
    return (vectors[:, keep] - center[keep]) / scale[keep], keep


def _group_weighted_batches(vectors: Array, context: Mapping[str, object],
                            topology: str, indices: Array,
                            scheme: Optional[str] = None,
                            bank: str = "topologies") -> Tuple[Array, Array]:
    if scheme is None:
        scheme = str(context["primary_weight_scheme"])
    scaled, keep = _standardized_batches(
        vectors, context[bank][topology], indices
    )
    original_indices = np.flatnonzero(keep)
    weights = context["weight_schemes"][scheme]
    groups = context["coordinate_groups"]
    output = np.zeros_like(scaled)
    active = []
    for name, group_indices in groups.items():
        positions = np.flatnonzero(np.isin(original_indices, group_indices))
        if len(positions):
            active.append((name, positions))
    weight_sum = sum(weights[name] for name, _ in active)
    for name, positions in active:
        output[:, positions] = scaled[:, positions] * math.sqrt(
            weights[name] / weight_sum / len(positions)
        )
    return output, keep


def measure_commutant_sum_rule_convergence(
        candidate: Mapping[str, object],
        stages: Sequence[RefinementStage] = DEFAULT_REFINEMENT_STAGES,
        seed: int = 20260813) -> Dict[str, object]:
    """Numerically measure a preselected Sugawara c-sum as a control only.

    Because the input triple was selected by the same exact central-charge
    equality, convergence of this RF measurement to zero has no power to
    discriminate conformal embeddings from accidents.  It is useful solely as
    a numerical validation of the projected estimator and is never included in
    candidate evidence or an adaptive continuation.
    """
    if candidate.get("kind") != "commutant_stress_candidate":
        raise ValueError("commutant control measurement requires a commutant screen")
    left, right, parent = (
        _spec_from_dict(candidate[name]) for name in ("left", "right", "parent")
    )
    records, arrays = [], {}
    for stage_index, stage in enumerate(stages):
        diagnostics = {}
        # Common randomized quadrature cancels much of the numerical moment
        # noise; this improves the estimator check but supplies no embedding data.
        local_seed = seed + 100_003 * stage_index
        for spec in (left, right, parent):
            _, diagnostics[spec] = _plane_refinement_vectors(
                spec, stage, local_seed
            )
        delta = (diagnostics[left]["c_total"]
                 + diagnostics[right]["c_total"]
                 - diagnostics[parent]["c_total"])
        batch_residuals = np.sqrt(np.mean(delta ** 2, axis=1)) / max(
            float(theory_metadata(parent)["central_charge"]), 1e-15
        )
        records.append({
            **asdict(stage), "total_features": stage.total_features,
            "mean_numerical_sum_rule_residual": float(np.mean(batch_residuals)),
            "standard_error": float(
                np.std(batch_residuals, ddof=1) / math.sqrt(len(batch_residuals))
            ),
        })
        arrays[f"stage_{stage_index}_batch_residuals"] = batch_residuals
    return {
        "kind": "commutant_sum_rule_numerical_control",
        "candidate": dict(candidate),
        "evidentiary_value_for_embedding": "none",
        "reason": ("the triple was preselected by the exact same central-charge "
                   "identity; decreasing residual validates quadrature only"),
        "stages": records, "arrays": arrays,
    }


def refine_candidate(candidate: Mapping[str, object],
                     stages: Sequence[RefinementStage] = DEFAULT_REFINEMENT_STAGES,
                     seed: int = 20260813,
                     metric_context: Optional[Mapping[str, object]] = None
                     ) -> Dict[str, object]:
    """Refine a non-tautological direct or cross-worldsheet measurement.

    The routine does not promote a screen to a duality.  It reports whether
    the measured residual stabilizes away from zero, remains noise-limited, or
    decreases together with Monte-Carlo error and regulator bias.
    """
    kind = str(candidate["kind"])
    if kind == "commutant_stress_candidate":
        raise ValueError(
            "commutant c-sum refinement is tautological; use "
            "measure_commutant_sum_rule_convergence as a numerical control"
        )
    allowed = {"direct_full_equivalence_candidate", "oscillator_only_coincidence",
               "direct_probe_coincidence", "cross_worldsheet_probe_coincidence"}
    if kind not in allowed:
        raise ValueError(f"unsupported refinement kind {kind!r}")
    if metric_context is None:
        raise ValueError(
            "metric_context from the broad catalogue is required so refinement "
            "uses the same standardized score as selection"
        )
    left, right = (_spec_from_dict(candidate[name]) for name in ("left", "right"))
    records, arrays = [], {}
    indices = (OSCILLATOR_PROBE_INDICES
               if kind == "oscillator_only_coincidence" else FULL_PROBE_INDICES)
    for stage_index, stage in enumerate(stages):
        topology_scores, raw_scores, retained_modes = {}, {}, 0
        plane_diagnostics = {}
        regulator_biases = []
        common_seed = seed + 100_003 * stage_index
        if kind == "cross_worldsheet_probe_coincidence":
            left_topology = str(candidate["left_topology"])
            right_topology = str(candidate["right_topology"])
            left_vectors, left_diag, left_modes = _regulated_topology_batches(
                left, left_topology, stage, common_seed
            )
            right_vectors, right_diag, right_modes = _regulated_topology_batches(
                right, right_topology, stage, common_seed
            )
            retained_modes = left_modes + right_modes
            if left_diag:
                plane_diagnostics["left"] = left_diag
            if right_diag:
                plane_diagnostics["right"] = right_diag
            left_scaled, left_keep = _group_weighted_batches(
                left_vectors, metric_context, left_topology, indices
            )
            right_scaled, right_keep = _group_weighted_batches(
                right_vectors, metric_context, right_topology, indices
            )
            if not np.array_equal(left_keep, right_keep):
                raise AssertionError("cross-worldsheet metric masks disagree")
            difference_vectors = left_scaled - right_scaled
            batch_scores = np.linalg.norm(difference_vectors, axis=1)
            raw_batch_scores = _relative_l2(left_vectors[:, indices],
                                            right_vectors[:, indices])
            topology_scores[f"{left_topology}->{right_topology}"] = float(
                np.mean(batch_scores)
            )
            raw_scores[f"{left_topology}->{right_topology}"] = float(
                np.mean(raw_batch_scores)
            )
            for spec, topology, vectors in (
                    (left, left_topology, left_vectors),
                    (right, right_topology, right_vectors)):
                if topology == "plane":
                    continue
                analytic = worldsheet_probe_vector(spec, topology)
                regulated_mean, _ = _group_weighted_batches(
                    np.mean(vectors, axis=0, keepdims=True), metric_context,
                    topology, indices,
                )
                analytic_scaled, _ = _group_weighted_batches(
                    analytic[None, :], metric_context, topology, indices,
                )
                regulator_biases.append(float(np.linalg.norm(
                    regulated_mean[0] - analytic_scaled[0]
                )))
        else:
            squared_standardized = np.zeros(stage.mc_batches, dtype=float)
            squared_raw = np.zeros(stage.mc_batches, dtype=float)
            difference_parts = []
            for topology in DEFAULT_TOPOLOGIES:
                left_vectors, left_diag, left_modes = _regulated_topology_batches(
                    left, topology, stage, common_seed
                )
                right_vectors, right_diag, right_modes = _regulated_topology_batches(
                    right, topology, stage, common_seed
                )
                retained_modes += left_modes + right_modes
                if topology == "plane":
                    plane_diagnostics["left"] = left_diag
                    plane_diagnostics["right"] = right_diag
                left_scaled, keep = _group_weighted_batches(
                    left_vectors, metric_context, topology, indices
                )
                right_scaled, _ = _group_weighted_batches(
                    right_vectors, metric_context, topology, indices
                )
                left_scaled /= math.sqrt(len(DEFAULT_TOPOLOGIES))
                right_scaled /= math.sqrt(len(DEFAULT_TOPOLOGIES))
                difference_parts.append(left_scaled - right_scaled)
                standardized = np.linalg.norm(
                    left_scaled - right_scaled, axis=1)
                raw = _relative_l2(left_vectors[:, indices],
                                   right_vectors[:, indices])
                squared_standardized += standardized ** 2
                squared_raw += raw ** 2
                topology_scores[topology] = float(np.mean(standardized))
                raw_scores[topology] = float(np.mean(raw))
                for spec, vectors in ((left, left_vectors),
                                      (right, right_vectors)):
                    if topology == "plane":
                        continue
                    analytic = worldsheet_probe_vector(spec, topology)
                    regulated_mean, _ = _group_weighted_batches(
                        np.mean(vectors, axis=0, keepdims=True), metric_context,
                        topology, indices,
                    )
                    analytic_scaled, _ = _group_weighted_batches(
                        analytic[None, :], metric_context, topology, indices,
                    )
                    regulator_biases.append(float(np.linalg.norm(
                        regulated_mean[0] - analytic_scaled[0]
                    ) / math.sqrt(len(DEFAULT_TOPOLOGIES))))
            batch_scores = np.sqrt(squared_standardized)
            raw_batch_scores = np.sqrt(squared_raw)
            difference_vectors = np.concatenate(difference_parts, axis=1)
        signed_mean = np.mean(difference_vectors, axis=0)
        signed_sem = np.std(difference_vectors, axis=0, ddof=1) \
            / math.sqrt(stage.mc_batches)
        excludes_zero = np.abs(signed_mean) > 1.96 * signed_sem
        quadrature_terms = []
        moment_regulator_terms = []
        for diagnostics in plane_diagnostics.values():
            quadrature_terms.append(
                diagnostics["quadrature_relative_moment_error"].ravel()
            )
            moment_regulator_terms.append(
                diagnostics["regulator_relative_moment_bias"].ravel()
            )
        quadrature_rms = (float(np.sqrt(np.mean(np.concatenate(
            quadrature_terms) ** 2))) if quadrature_terms else 0.0)
        moment_regulator_rms = (float(np.sqrt(np.mean(np.concatenate(
            moment_regulator_terms) ** 2))) if moment_regulator_terms else 0.0)
        regulator_bias = max([moment_regulator_rms, *regulator_biases], default=0.0)
        mean = float(np.mean(batch_scores))
        sem = float(np.std(batch_scores, ddof=1) / math.sqrt(len(batch_scores)))
        record = {
            **asdict(stage), "total_features": stage.total_features,
            "mean_residual": mean,
            "standardized_residual": mean,
            "standard_error": sem,
            "raw_relative_residual": float(np.mean(raw_batch_scores)),
            "standardized_topology_residuals": topology_scores,
            "raw_topology_residuals": raw_scores,
            "torus_retained_mode_evaluations": int(retained_modes),
            "randomized_plane_rf_used": bool(
                kind != "cross_worldsheet_probe_coincidence"
                or "plane" in (candidate["left_topology"],
                               candidate["right_topology"])
            ),
            "signed_difference_mean": signed_mean,
            "signed_difference_standard_error": signed_sem,
            "components_excluding_zero_at_95pct": int(np.sum(excludes_zero)),
            "component_count": int(len(signed_mean)),
            "quadrature_error_sampled_vs_exact_regulated_rms": quadrature_rms,
            "regulator_bias_exact_regulated_vs_continuum_rms": regulator_bias,
            "total_features_per_moment": stage.total_features,
            "total_projected_radial_draws": 3 * stage.total_features,
            "continuation_axis": ("plane_RF_samples_per_moment"
                                  if (kind != "cross_worldsheet_probe_coincidence"
                                      or "plane" in (candidate["left_topology"],
                                                     candidate["right_topology"]))
                                  else "torus_heat_time_and_retained_modes"),
        }
        records.append(record)
        arrays[f"stage_{stage_index}_standardized_batch_residuals"] = batch_scores
        arrays[f"stage_{stage_index}_raw_batch_residuals"] = raw_batch_scores
        for side, diagnostics in plane_diagnostics.items():
            arrays[f"stage_{stage_index}_{side}_moments"] = diagnostics["moments"]

    final, first = records[-1], records[0]
    regulator_floor = float(final[
        "regulator_bias_exact_regulated_vs_continuum_rms"])
    if final["components_excluding_zero_at_95pct"] == 0:
        assessment = "unresolved: signed probe differences are noise-limited"
    elif final["mean_residual"] <= 2.0 * max(regulator_floor, 1e-15):
        assessment = "unresolved: signed difference is regulator-limited"
    elif final["mean_residual"] < 0.5 * first["mean_residual"]:
        assessment = "unresolved: nonzero vector is still moving under continuation"
    else:
        assessment = "resolved nonzero signed probe vector; reject at this probe level"
    return {
        "kind": kind,
        "candidate": dict(candidate),
        "stages": records,
        "assessment": assessment,
        "arrays": arrays,
    }


def should_continue_refinement(result: Mapping[str, object],
                               min_signal_to_noise: float = 3.0,
                               minimum_improvement: float = 0.20) -> bool:
    """Decide whether an RF continuation is still numerically informative.

    This gate is intentionally unavailable to the commutant central-charge
    screen: that residual is tautologically driven to zero for every triple
    selected by ``c_left+c_right=c_parent`` and therefore contains no evidence
    for an embedding.  Direct/cross-surface probes continue only when the last
    step has improved materially and has not already stabilized far above its
    stochastic error.
    """
    if result.get("kind") == "commutant_stress_candidate":
        return False
    stages = list(result.get("stages", ()))
    if len(stages) < 2:
        return True
    previous, final = stages[-2], stages[-1]
    old = max(float(previous["mean_residual"]), 1e-30)
    new = float(final["mean_residual"])
    fractional_improvement = (old - new) / old
    quadrature_error = float(final.get(
        "quadrature_error_sampled_vs_exact_regulated_rms", np.inf))
    regulator_bias = float(final.get(
        "regulator_bias_exact_regulated_vs_continuum_rms", np.inf))
    previous_regulator = float(previous.get(
        "regulator_bias_exact_regulated_vs_continuum_rms", np.inf))
    # Continue for two separately diagnosed reasons.  Sampling-limited means
    # the randomized quadrature error is a material fraction of the probe
    # residual.  Regulator-limited means the exact-regulated target is still
    # moving toward the continuum as heat/annulus regulators are removed.
    stochastic_limited = quadrature_error >= 0.25 * max(new, 1e-15)
    regulator_limited = (
        regulator_bias >= 0.25 * max(new, 1e-15)
        and regulator_bias <= (1.0 - 0.1 * minimum_improvement)
        * previous_regulator
    )
    moving_observable = fractional_improvement >= minimum_improvement
    return bool(stochastic_limited or regulator_limited or moving_observable)


def continue_candidate_refinement(
        candidate: Mapping[str, object],
        initial_stages: Sequence[RefinementStage] = DEFAULT_REFINEMENT_STAGES,
        deeper_stages: Sequence[RefinementStage] = DEEP_REFINEMENT_STAGES,
        seed: int = 20260813,
        metric_context: Optional[Mapping[str, object]] = None) -> Dict[str, object]:
    """Run an adaptive continuation, potentially reaching 5e9 RF samples.

    Each deeper stage is admitted by :func:`should_continue_refinement`; sample
    count alone is never used to rescue a stable structural mismatch.
    """
    if candidate.get("kind") == "commutant_stress_candidate":
        raise ValueError("adaptive refinement is unavailable for tautological c-sum screens")
    stages = list(initial_stages)
    result = refine_candidate(candidate, stages=stages, seed=seed,
                              metric_context=metric_context)
    for stage in deeper_stages:
        if not should_continue_refinement(result):
            break
        stages.append(stage)
        result = refine_candidate(candidate, stages=stages, seed=seed,
                                  metric_context=metric_context)
    result["adaptive_policy"] = {
        "available_deeper_stages": [asdict(stage) for stage in deeper_stages],
        "deepest_total_features_run": result["stages"][-1]["total_features"],
        "stopped_by_gate": len(result["stages"]) < len(initial_stages) + len(deeper_stages),
    }
    return result


def _jsonify(value):
    if isinstance(value, np.ndarray):
        if np.iscomplexobj(value):
            return {"real": value.real.tolist(), "imag": value.imag.tolist()}
        return value.tolist()
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        value = float(value)
        return value if math.isfinite(value) else None
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, (np.complexfloating, complex)):
        return {"real": float(np.real(value)), "imag": float(np.imag(value))}
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        return {str(key): _jsonify(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonify(item) for item in value]
    return value


def _save_json(path: Path, payload) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_jsonify(payload), indent=2, sort_keys=True),
                    encoding="utf-8")
    return path


def _save_figure_pair(fig, stem: Path) -> Tuple[Path, Path]:
    stem.parent.mkdir(parents=True, exist_ok=True)
    pdf, jpg = stem.with_suffix(".pdf"), stem.with_suffix(".jpg")
    fig.savefig(pdf, bbox_inches="tight")
    fig.savefig(jpg, dpi=320, bbox_inches="tight")
    plt.close(fig)
    return pdf, jpg


def _candidate_id(candidate: Mapping[str, object]) -> str:
    pieces = [str(candidate["kind"]), str(candidate["left"]["key"]),
              str(candidate["right"]["key"])]
    if "parent" in candidate:
        pieces.append(str(candidate["parent"]["key"]))
    if "left_topology" in candidate:
        pieces.extend([str(candidate["left_topology"]),
                       str(candidate["right_topology"])])
    return "__".join(pieces).replace(" ", "_")


def _plot_candidate_label(candidate: Mapping[str, object]) -> str:
    def plain(payload):
        family, n, level = payload["family"], payload["n"], payload["level"]
        name = (f"SU({n + 1})" if family == "A" else
                f"Spin({2 * n})" if family == "D" else f"E{n}")
        return f"{name}, k={level}"

    left, right = plain(candidate["left"]), plain(candidate["right"])
    if candidate["kind"] == "commutant_stress_candidate":
        suffix = "control" if candidate.get("known_control") else "screen"
        return f"{left} + {right} in {plain(candidate['parent'])} ({suffix})"
    if candidate["kind"] == "cross_worldsheet_probe_coincidence":
        left_surface = str(candidate["left_topology"]).replace("torus_", "")
        right_surface = str(candidate["right_topology"]).replace("torus_", "")
        return f"{left} ({left_surface}) / {right} ({right_surface})"
    return f"{left} / {right} (direct)"


def _select_refinements(direct: Sequence[Mapping[str, object]],
                        oscillator: Sequence[Mapping[str, object]],
                        cross: Sequence[Mapping[str, object]],
                        limit: int) -> list:
    """Round-robin non-tautological channels with exact-veto/dedup gates."""
    if limit <= 0:
        return []
    cross_groups: Dict[Tuple[str, str], list] = {}
    for item in cross:
        cross_groups.setdefault(
            (str(item["left_topology"]), str(item["right_topology"])), []
        ).append(item)
    pools = [list(direct), list(oscillator),
             *[cross_groups[key] for key in sorted(cross_groups)]]
    selected, seen = [], set()
    positions = [0] * len(pools)
    while len(selected) < limit:
        advanced = False
        for pool_index, pool in enumerate(pools):
            while positions[pool_index] < len(pool):
                item = pool[positions[pool_index]]
                positions[pool_index] += 1
                audit = item.get("post_search_exact_audit")
                if audit and str(audit.get("verdict", "")).startswith("hard veto"):
                    continue
                primary_audit = item.get("exact_primary_count_audit")
                if (item.get("kind") == "direct_full_equivalence_candidate"
                        and primary_audit
                        and not bool(primary_audit.get("counts_match"))):
                    # Unequal integrable-primary counts exactly rule out the
                    # full-equivalence channel.  They do not veto the separate
                    # commutant, oscillator, or subset-spectrum channels.
                    continue
                identifier = _candidate_id(item)
                if identifier in seen:
                    continue
                selected.append(item)
                seen.add(identifier)
                advanced = True
                break
            if len(selected) >= limit:
                break
        if not advanced:
            break
    return selected[:limit]


def run_candidate_duality_search(
        output_root: str | Path = ".",
        max_a_rank: int = 16, max_d_rank: int = 16, max_level: int = 12,
        top_n: int = 60, refine_limit: int = 0,
        refinement_stages: Sequence[RefinementStage] = DEFAULT_REFINEMENT_STAGES,
        seed: int = 20260813) -> Dict[str, object]:
    """Run the A/D/E sweep, refinement continuation, and artifact export."""
    output_root = Path(output_root)
    data_dir = output_root / "data" / "candidate_duality"
    figure_dir = output_root / "figures" / "candidate_duality"
    data_dir.mkdir(parents=True, exist_ok=True)
    figure_dir.mkdir(parents=True, exist_ok=True)

    catalogue = make_simply_laced_catalogue(
        max_a_rank=max_a_rank, max_d_rank=max_d_rank, max_level=max_level
    )
    metadata = [theory_metadata(spec) for spec in catalogue]
    worst_sector_residual = max(item["sector_sum_residual"] for item in metadata)
    if worst_sector_residual > 1e-8:
        raise AssertionError("Wakimoto sector central charges failed their sum rule")

    metric_context = build_probe_metric_context(catalogue)
    direct_channels, direct_context = search_direct_probe_channels(
        catalogue, top_n=top_n, metric_context=metric_context
    )
    primary_count_audit = annotate_shortlist_primary_counts(
        direct_channels["full_equivalence"]
    )
    # The exact count gate is applied only to the direct full-equivalence
    # channel and before randomized refinement selection.  It must not be used
    # to veto commutant or deliberately partial-spectrum relations.
    direct = primary_count_audit["candidates"]
    oscillator_only = direct_channels["oscillator_only"]
    complement_audit = search_commutant_stress_candidates(
        catalogue, top_n=max(4 * top_n, 120), return_audit=True
    )
    complement = complement_audit["candidates"]
    cross_square, cross_arrays = search_cross_worldsheet_coincidences(
        catalogue, "plane", "torus_square", top_n=top_n,
        metric_context=metric_context,
    )
    cross_hex, cross_hex_arrays = search_cross_worldsheet_coincidences(
        catalogue, "torus_square", "torus_hexagonal", top_n=top_n,
        metric_context=metric_context,
    )
    cross = cross_square + cross_hex
    cross.sort(key=lambda item: item["score"])
    cross = cross[:top_n]
    for global_rank, candidate in enumerate(cross, 1):
        candidate["within_topology_pair_rank"] = int(
            candidate["channel_rank_after_pair_deduplication"]
        )
        candidate["global_cross_rank"] = int(global_rank)

    selected = _select_refinements(direct, oscillator_only, cross,
                                   int(refine_limit))
    refinements, refinement_npz = [], {}
    for candidate_index, candidate in enumerate(selected):
        result = refine_candidate(
            candidate, stages=refinement_stages,
            seed=seed + 1_000_003 * candidate_index,
            metric_context=metric_context,
        )
        arrays = result.pop("arrays")
        prefix = f"candidate_{candidate_index}"
        for key, value in arrays.items():
            refinement_npz[f"{prefix}_{key}"] = value
        result["candidate_index"] = candidate_index
        result["candidate_id"] = _candidate_id(candidate)
        refinements.append(result)

    catalogue_path = _save_json(data_dir / "catalogue.json", {
        "bounds": {"max_a_rank": max_a_rank, "max_d_rank": max_d_rank,
                   "max_level": max_level},
        "theory_count": len(catalogue), "theories": metadata,
    })
    direct_path = _save_json(data_dir / "direct_probe_coincidences.json", {
        "full_equivalence": direct,
        "oscillator_only": oscillator_only,
        "D6_1_E6_1_negative_control": d6_e6_exact_negative_control(),
    })
    primary_count_path = _save_json(
        data_dir / "direct_primary_count_audit.json", primary_count_audit
    )
    structural_path = export_structural_validation(output_root)
    complement_path = _save_json(
        data_dir / "commutant_stress_candidates.json", complement_audit
    )
    cross_path = _save_json(
        data_dir / "cross_worldsheet_probe_coincidences.json", cross
    )
    refinement_path = _save_json(data_dir / "refinements.json", refinements)

    probe_npz_path = data_dir / "probe_vectors.npz"
    np.savez_compressed(
        probe_npz_path,
        theory_keys=np.asarray([spec.key for spec in catalogue]),
        **{f"metric_{key}": value for key, value in _context_arrays(metric_context).items()},
        direct_full_joint_standardized=direct_context["full_joint_standardized"],
        direct_oscillator_joint_standardized=direct_context[
            "oscillator_joint_standardized"],
        cross_square_left_standardized=cross_arrays["cross_left_standardized"],
        cross_square_right_standardized=cross_arrays["cross_right_standardized"],
        cross_hex_left_standardized=cross_hex_arrays["cross_left_standardized"],
        cross_hex_right_standardized=cross_hex_arrays["cross_right_standardized"],
    )
    refinement_npz_path = data_dir / "refinement_batches.npz"
    np.savez_compressed(refinement_npz_path, **refinement_npz)

    # Projection of the joint standardized probe bank.  This is descriptive,
    # not a learned classifier and does not enter any candidate score.
    joint = direct_context["full_joint_standardized"]
    centered = joint - np.mean(joint, axis=0, keepdims=True)
    _, singular, right_vectors = np.linalg.svd(centered, full_matrices=False)
    coordinates = centered @ right_vectors[:2].T
    family_color = {"A": "C0", "D": "C1", "E": "C3"}
    fig, ax = plt.subplots(figsize=(7.2, 5.4))
    for family in ("A", "D", "E"):
        mask = np.asarray([spec.family == family for spec in catalogue])
        ax.scatter(coordinates[mask, 0], coordinates[mask, 1], s=13,
                   alpha=0.55, color=family_color[family], label=f"{family} family")
    variance = singular ** 2 / max(np.sum(singular ** 2), 1e-30)
    ax.set_xlabel(f"probe PC1 (variance fraction {variance[0]:.3f})")
    ax.set_ylabel(f"probe PC2 (variance fraction {variance[1]:.3f})")
    ax.set_title("Simply-laced large-width NN--WZW probe catalogue")
    ax.grid(alpha=0.22)
    ax.legend(frameon=False)
    probe_pdf, probe_jpg = _save_figure_pair(
        fig, figure_dir / "probe_catalogue_projection"
    )

    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.3))
    axes[0].semilogy(np.arange(1, len(direct) + 1),
                     np.maximum([item["score"] for item in direct], 1e-16),
                     "o-", ms=3.5, label="same-worldsheet bank")
    axes[0].semilogy(np.arange(1, len(cross) + 1),
                     np.maximum([item["score"] for item in cross], 1e-16),
                     "s-", ms=3.2, label="cross-worldsheet bank")
    axes[0].set_xlabel("candidate rank")
    axes[0].set_ylabel("standardized probe distance")
    axes[0].set_title("Observable-coincidence shortlists")
    axes[0].grid(alpha=0.25)
    axes[0].legend(frameon=False)
    retained_known_count = sum(
        item.get("post_search_label") is not None for item in complement
    )
    retained_unknown_count = len(complement) - retained_known_count
    all_known_count = len(complement_audit["post_search_control_recovery"])
    all_screen_count = len(complement_audit["all_candidates"])
    all_unknown_count = all_screen_count - all_known_count
    axes[1].bar(["literature\ncontrols", "unlabelled\nscreens"],
                [retained_known_count, retained_unknown_count],
                color=["C2", "C4"])
    axes[1].set_ylabel("retained complement triples")
    axes[1].set_title("Central-charge complement screen")
    axes[1].grid(axis="y", alpha=0.25)
    score_pdf, score_jpg = _save_figure_pair(
        fig, figure_dir / "candidate_score_landscape"
    )

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.8))
    plotted = [False, False]
    for result in refinements:
        stages = result["stages"]
        y = np.asarray([item["mean_residual"] for item in stages], dtype=float)
        error = np.asarray([item["standard_error"] for item in stages], dtype=float)
        torus_only = all(item["continuation_axis"]
                         == "torus_heat_time_and_retained_modes"
                         for item in stages)
        axis_index = 1 if torus_only else 0
        x = (np.asarray([item["torus_retained_mode_evaluations"]
                         for item in stages], dtype=float) if torus_only else
             np.asarray([item["total_features_per_moment"]
                         for item in stages], dtype=float))
        axes[axis_index].errorbar(
            x, y, yerr=error, marker="o", capsize=3,
            label=_plot_candidate_label(result["candidate"]),
        )
        plotted[axis_index] = True
    axes[0].set_xlabel("projected RF samples per radial moment")
    axes[0].set_title("Plane randomized quadrature continuation")
    axes[1].set_xlabel("retained torus mode evaluations")
    axes[1].set_title("Deterministic torus heat-kernel continuation")
    for index, ax in enumerate(axes):
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_ylabel("group-weighted probe residual")
        ax.grid(alpha=0.25, which="both")
        if plotted[index]:
            ax.legend(fontsize=6.7, frameon=False, loc="best")
        else:
            ax.text(0.5, 0.5,
                    "Not run in broad sweep (refine_limit=0)\n"
                    "Reserved for independently promoted candidates",
                    transform=ax.transAxes, ha="center", va="center",
                    fontsize=9, color="0.35")
            ax.set_xscale("linear")
            ax.set_yscale("linear")
    refinement_pdf, refinement_jpg = _save_figure_pair(
        fig, figure_dir / "refinement_convergence"
    )

    known_labels = sorted({item["label"]
                           for item in complement_audit[
                               "post_search_control_recovery"]})
    summary_path = data_dir / "summary.json"
    summary = {
        "schema_version": "candidate-duality-search-v2-audited",
        "scientific_scope": {
            "claim": "candidate generation from large-width NN-accessible probes",
            "non_claim": ("no entry is a CFT duality until representation-resolved "
                          "branching, modular/fusion, conformal-block and sewing tests pass"),
            "cross_worldsheet_warning": ("cross-topology matches compare a finite, "
                                         "separately standardized probe bank only"),
            "promotion_rule": ("no screen is called new: promotion requires bound "
                               "stability, held-out probes, structural certificates, "
                               "and representation-resolved CFT validation"),
        },
        "probe_definition": {
            "current_convention": "physical <J(z)J(0)> has positive k/z^2",
            "torus_ghost_probe": ("Weyl-even 1/2[K(alpha)+K(-alpha)] over each "
                                  "positive-root pair"),
            "discovery_holonomies": 2,
            "heldout_holonomies": 2,
            "coordinate_groups": metric_context["coordinate_groups"],
            "weight_schemes": metric_context["weight_schemes"],
            "primary_weight_scheme": metric_context["primary_weight_scheme"],
        },
        "catalogue": {"theory_count": len(catalogue),
                      "max_a_rank": max_a_rank, "max_d_rank": max_d_rank,
                      "max_level": max_level},
        "counts": {"direct_full_equivalence": len(direct),
                   "direct_full_equivalence_primary_count_survivors": (
                       primary_count_audit["survivor_count"]),
                   "direct_full_equivalence_primary_count_vetoes": (
                       primary_count_audit["veto_count"]),
                   "oscillator_only": len(oscillator_only),
                   "complement": len(complement),
                   "complement_known_controls_retained": retained_known_count,
                   "complement_unlabelled_retained": retained_unknown_count,
                   "complement_all_candidates": all_screen_count,
                   "complement_known_controls_all": all_known_count,
                   "complement_unlabelled_all": all_unknown_count,
                   "complement_structural_rejections": len(
                       complement_audit["structural_rejections"]),
                   "cross_worldsheet": len(cross),
                   "refined": len(refinements)},
        "known_controls_recovered_post_search": known_labels,
        "control_recovery_ablation": complement_audit[
            "post_search_control_recovery"],
        "D6_1_E6_1_exact_negative_control": d6_e6_exact_negative_control(),
        "pre_refinement_exact_gates": {
            "direct_primary_count": {
                "candidate_count": primary_count_audit["candidate_count"],
                "survivor_count": primary_count_audit["survivor_count"],
                "veto_count": primary_count_audit["veto_count"],
                "scope": primary_count_audit["scope"],
            },
            "structural_certificates": (
                "see exact_structural_certificates_json artifact"
            ),
        },
        "worst_wakimoto_sector_sum_residual": worst_sector_residual,
        "refinement_policy": [asdict(stage) for stage in refinement_stages],
        "refinement_accounting": {
            "features_are_infinite_width_quadrature_samples": True,
            "reported_total_features_is_per_radial_moment": True,
            "independent_radial_moments_per_batch": 3,
            "total_projected_radial_draws": "3 * total_features_per_moment",
            "torus_stages_are_deterministic": True,
        },
        "refinement_assessments": [
            {"candidate_id": item["candidate_id"],
             "assessment": item["assessment"],
             "final": item["stages"][-1]}
            for item in refinements
        ],
        "artifacts": {
            "catalogue_json": catalogue_path,
            "direct_json": direct_path,
            "direct_primary_count_audit_json": primary_count_path,
            "exact_structural_certificates_json": structural_path,
            "complement_json": complement_path,
            "cross_worldsheet_json": cross_path,
            "refinements_json": refinement_path,
            "probe_npz": probe_npz_path,
            "refinement_npz": refinement_npz_path,
            "probe_projection_pdf": probe_pdf,
            "probe_projection_jpg": probe_jpg,
            "candidate_scores_pdf": score_pdf,
            "candidate_scores_jpg": score_jpg,
            "refinement_pdf": refinement_pdf,
            "refinement_jpg": refinement_jpg,
            "summary_json": summary_path,
        },
        "provenance": {
            "module": str(Path(__file__).resolve()),
            "module_sha256": hashlib.sha256(
                Path(__file__).read_bytes()).hexdigest(),
            "scientific_modules": {
                name: {
                    "path": str(path.resolve()),
                    "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                }
                for name, path in {
                    "candidate_duality": Path(__file__),
                    "structural_validator": Path(__file__).with_name(
                        "structural_validator.py"),
                    "nn_wzw_global": Path(__file__).with_name("nn_wzw_global.py"),
                    "Wakimoto_claude": Path(__file__).with_name(
                        "Wakimoto_claude.py"),
                }.items()
            },
            "python": sys.version,
            "platform": platform.platform(),
            "numpy": np.__version__,
            "gpu_backend_available": bool(HAS_CUPY),
            "seed": int(seed),
            "topologies": list(DEFAULT_TOPOLOGIES),
            "probe_points": [[float(value.real), float(value.imag)]
                             for value in PROBE_POINTS],
        },
    }
    _save_json(summary_path, summary)
    return summary


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Search simply-laced large-width NN--WZW probe coincidences"
    )
    parser.add_argument("--output-root", default=".")
    parser.add_argument("--max-a-rank", type=int, default=16)
    parser.add_argument("--max-d-rank", type=int, default=16)
    parser.add_argument("--max-level", type=int, default=12)
    parser.add_argument("--top-n", type=int, default=60)
    parser.add_argument("--refine-limit", type=int, default=0)
    args = parser.parse_args()
    output = run_candidate_duality_search(
        output_root=args.output_root,
        max_a_rank=args.max_a_rank,
        max_d_rank=args.max_d_rank,
        max_level=args.max_level,
        top_n=args.top_n,
        refine_limit=args.refine_limit,
    )
    print(json.dumps(_jsonify(output), indent=2))
