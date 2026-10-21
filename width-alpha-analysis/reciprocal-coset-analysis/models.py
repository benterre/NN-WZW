"""Four physical Wakimoto readouts from one cached, unreduced SU(6) parent.

Polynomials use the historical exact representation: monomials are tuples of
``(kind, species, derivative)`` and complex coefficients are rational pairs.
The scalar atom is xi=-i*sqrt(lambda)*partial(phi), not an extra random field.
The numerical feature engine uses p=-beta_draft and q=-gamma_draft.  This
maps the historical recursive signs to the user's canonical recursion.
"""
from __future__ import annotations

from fractions import Fraction as F
from functools import lru_cache
from pathlib import Path
import hashlib
import json
import math
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
HISTORICAL = ROOT / "level-rank-metric" / "same_theory"
EXACT = HISTORICAL / "alpha_finite_width"
for directory in (ROOT, HISTORICAL, EXACT):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))
from exact_readout import recursive, ExactWick, add, scale


def complex_poly(real_poly):
    return {monomial: (coefficient, F(0)) for monomial, coefficient in real_poly.items()}


def rational_basis(n):
    """Pauli/Gell-Mann labels, reversed algebraically to match draft readouts.

    J8's rational generator is sqrt(3)*t8; its scale is stored separately.
    No basis direction or normalization is fitted from numerical outputs.
    """
    def pair(i, j, imaginary=False):
        if imaginary:
            return {(i, j): (F(0), F(-1, 2)), (j, i): (F(0), F(1, 2))}
        return {(i, j): (F(1, 2), F(0)), (j, i): (F(1, 2), F(0))}
    d1 = {(0, 0): (F(1, 2), F(0)), (1, 1): (F(-1, 2), F(0))}
    if n == 2:
        specs = [pair(0, 1), pair(0, 1, True), d1]
        scales = [1.] * 3
    elif n == 3:
        d2 = {(0, 0): (F(1, 2), F(0)), (1, 1): (F(1, 2), F(0)),
              (2, 2): (F(-1), F(0))}
        specs = [pair(0, 1), pair(0, 1, True), d1, pair(0, 2),
                 pair(0, 2, True), pair(1, 2), pair(1, 2, True), d2]
        scales = [1.] * 7 + [1 / math.sqrt(3)]
    else:
        raise ValueError("The reciprocal primary bank uses rank sizes two and three.")
    reversed_specs = [{(n-1-i, n-1-j): c for (i, j), c in spec.items()}
                      for spec in specs]
    return reversed_specs, scales


def current(matrix, generator):
    """Literal tr(generator I), preserving rational complex coefficients."""
    result = {}
    for (i, j), (real, imaginary) in generator.items():
        for monomial, coefficient in matrix[j][i].items():
            old = result.get(monomial, (F(0), F(0)))
            result[monomial] = old[0] + real * coefficient, old[1] + imaginary * coefficient
    return {m: c for m, c in result.items() if c != (0, 0)}


def embed_matrix(matrix, n, k, second=False):
    """Both sectors in the SAME fixed C^2 tensor C^3 parent ordering."""
    if second:
        return [[add(*(matrix[a*k+i][a*k+j] for a in range(n)))
                 for j in range(k)] for i in range(k)]
    return [[add(*(matrix[i*k+a][j*k+a] for a in range(k)))
             for j in range(n)] for i in range(n)]


def affine_stress(matrix, level, lambdas):
    """Affine normal product by exact cross contractions and Taylor terms."""
    n = len(matrix)
    wick = ExactWick(lambdas)
    trace = add(*(matrix[i][i] for i in range(n)))
    squares = add(*(wick.normal(matrix[i][j], matrix[j][i])
                    for i in range(n) for j in range(n)))
    answer = scale(add(squares, scale(wick.normal(trace, trace), F(-1, n))),
                   F(1, 2 * (level + n)))
    # The shared static partial cache includes bound instances; clear it once
    # a complete stress has been saved, so building models does not retain it.
    ExactWick.partial.cache_clear()
    return answer


def _canonical(value):
    """JSON-friendly canonical content for readout/law hashes."""
    if isinstance(value, F):
        return [value.numerator, value.denominator]
    if isinstance(value, dict):
        return [[_canonical(k), _canonical(v)] for k, v in sorted(value.items(), key=lambda x: repr(x[0]))]
    if isinstance(value, (tuple, list)):
        return [_canonical(v) for v in value]
    if isinstance(value, np.ndarray):
        return [[[float(c.real), float(c.imag)] for c in row] for row in value]
    return value


def content_hash(value):
    return hashlib.sha256(json.dumps(_canonical(value), separators=(",", ":"),
                                     ensure_ascii=True).encode()).hexdigest()


@lru_cache(maxsize=1)
def common_parent():
    matrix, stress, lambdas = recursive(6, 1)
    physical2 = embed_matrix(matrix, 2, 3)
    physical3 = embed_matrix(matrix, 2, 3, second=True)
    t2 = affine_stress(physical2, 3, lambdas)
    t3 = affine_stress(physical3, 2, lambdas)
    return {"matrix": matrix, "stress_real": stress, "stress": complex_poly(stress),
            "lambdas": lambdas, "sector2_matrix": physical2, "sector3_matrix": physical3,
            "sector2_stress_real": t2, "sector3_stress_real": t3,
            "hash": content_hash((matrix, stress, lambdas)),
            "tensor_order": [[a, i] for a in range(1, 3) for i in range(1, 4)]}


@lru_cache(maxsize=1)
def build_models():
    """Return A23,B23,A32,B32. B23 and B32 retain one shared parent object."""
    parent = common_parent()
    models = {}
    for n, k in ((2, 3), (3, 2)):
        suffix = f"{n}{k}"
        specs, scales = rational_basis(n)
        direct_matrix, direct_stress, direct_lambdas = recursive(n, k)
        sector = parent[f"sector{n}_matrix"]
        denominator_stress = parent[f"sector{k}_stress_real"]
        coset_stress = add(parent["stress_real"], scale(denominator_stress, F(-1)))
        for prefix, matrix, stress, lambdas in (
            ("A", direct_matrix, direct_stress, direct_lambdas),
            ("B", sector, coset_stress, parent["lambdas"])):
            identity = prefix + suffix
            dimension = n if prefix == "A" else 6
            fields = [("s", name) for name in lambdas]
            fields += [("g", f"g{i}_{j}") for i in range(dimension) for j in range(i+1, dimension)]
            currents = [current(matrix, spec) for spec in specs]
            model = {
                "id": identity, "n": n, "k": k, "currents": currents,
                "current_scales": scales, "current_labels": [f"J{i+1}" for i in range(n*n-1)],
                "generators": specs, "generator_scales": scales, "matrix": matrix,
                "stress": complex_poly(stress), "lambdas": lambdas, "fields": fields,
                "parent": parent if prefix == "B" else None,
                "metadata": {
                    "physical_target": f"SU({n})_{k}",
                    "realization": f"direct SU({n})_{k}" if prefix == "A" else f"SU(6)_1 / SU({k})_{n}",
                    "scalar_count": dimension-1, "ghost_pair_count": dimension*(dimension-1)//2,
                    "main_feature_pools": 1, "main_real_parameters_per_width": dimension*dimension+2,
                    "independent_feature_pools": (dimension-1)*(dimension+2)//2,
                    "independent_real_parameters_per_width": 2*(dimension-1)*(dimension+2),
                    "ghost_normalization": "draft asymmetric; old recursion p=-beta, q=-gamma",
                    "main_pool_mode": "shared", "main_scalar_phase_mode": "shared",
                    "control_pool_mode": "independent-pairs", "control_scalar_phase_mode": "independent",
                    "basis_map": "R_n t_standard R_n; no fitted basis alignment",
                    "stress_policy": "full affine denominator subtraction; no continuum-null reduction",
                },
            }
            model["readout_hash"] = content_hash((currents, scales, stress, lambdas, specs))
            models[identity] = model
    assert models["B23"]["parent"] is models["B32"]["parent"]
    return models


def numeric_generator(spec, scale_value=1., size=None):
    size = size or 1 + max(max(ij) for ij in spec)
    result = np.zeros((size, size), complex)
    for ij, (real, imaginary) in spec.items():
        result[ij] = scale_value * complex(float(real), float(imaginary))
    return result


def to_wick_polynomial(poly, lambdas, scale_value=1.):
    """Convert xi atoms to positive unit-Heisenberg atoms for old Wick only."""
    result = {}
    for monomial, coefficient in poly.items():
        value = scale_value * complex(float(coefficient[0]), float(coefficient[1]))
        for kind, species, _ in monomial:
            if kind == "s":
                value *= math.sqrt(float(lambdas[species]))
        result[monomial] = value
    return result


def numeric_model(model):
    return {**model,
            "currents": [to_wick_polynomial(j, model["lambdas"], c)
                         for j, c in zip(model["currents"], model["current_scales"])],
            "stress": to_wick_polynomial(model["stress"], model["lambdas"]),
            "generator_matrices": [numeric_generator(g, c, model["n"])
                                   for g, c in zip(model["generators"], model["generator_scales"])]}


def export_models(directory):
    """Save complete polynomials and readable provenance before numerical use."""
    import pickle
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    models = build_models()
    with (directory / "models.pkl").open("wb") as stream:
        pickle.dump(models, stream, protocol=5)
    (directory / "complete_readouts.json").write_text(
        json.dumps(_canonical({"models": models, "parent": common_parent()}), indent=1) + "\n",
        encoding="utf-8")
    manifest = {name: {**model["metadata"], "readout_hash": model["readout_hash"],
                       "current_terms": list(map(len, model["currents"])),
                       "stress_terms": len(model["stress"])} for name, model in models.items()}
    manifest["parent_hash"] = common_parent()["hash"]
    (directory / "model_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest
