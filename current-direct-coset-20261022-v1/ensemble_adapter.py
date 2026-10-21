"""Species-resolved adapter for the CURRENT finite neural moment engine.

The current readouts, shared-feature algebra, quadrature and DAG evaluator are
imported without modification. This adapter retains covariance-gain exponents
which the canonical compiler otherwise merges across identically distributed
species. No target correlator enters finite expectation evaluation.
"""
from __future__ import annotations
from collections import Counter, defaultdict
from dataclasses import dataclass
from fractions import Fraction as F
from itertools import product
from pathlib import Path
import hashlib
import math
import pickle
import sys
import time
import numpy as np
from scipy.sparse import csr_matrix

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
CURRENT = ROOT / "width-alpha-analysis" / "reciprocal-coset-analysis"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(CURRENT.parent))
sys.path.insert(0, str(CURRENT))
import shared_coefficients as core
from models import build_models, content_hash
from dag_engine import GraphBuilder, ArithmeticGraph, _prune, evaluate_dag
from radial_cache import CachedRadialEvaluator
from gaussian_paths import GaussianReadoutEvaluator


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def models():
    return {name: build_models()[old] for name, old in (("W", "A23"), ("C", "B23"))}


def operator(model, label):
    if label == "T":
        return model["stress"]
    i = int(label[1:]) - 1
    c = model["current_scales"][i]
    if c != 1:
        raise ValueError("This adapter is restricted to the SU(2)_3 sector.")
    return model["currents"][i]


class HolomorphicEvaluator(GaussianReadoutEvaluator):
    """Existing Gaussian Wick recursion with its unregulated elementary poles."""
    def __init__(self, positions):
        self.positions = tuple(positions)
        self.pair_cache, self.moment_cache = {}, {}

    def pair(self, atoms, compiled):
        first, second = atoms
        kind, group, dl, il = first
        other, g2, dr, ir = second
        if group != g2 or il == ir:
            return 0j
        if kind == other == "s":
            base, power = 1, 2
        elif (kind, other) == ("p", "q"):
            base, power = -1, 1
        elif (kind, other) == ("q", "p"):
            base, power = 1, 1
        else:
            return 0j
        return (base * (-1)**dl * math.factorial(power + dl + dr - 1)
                / math.factorial(power - 1)
                / (self.positions[il] - self.positions[ir])**(power + dl + dr))


@dataclass
class GainProgram:
    labels: tuple
    fields: tuple
    groups: tuple
    exponents: np.ndarray
    weights: csr_matrix
    graph: ArithmeticGraph
    observable: core.CompiledObservable
    degree_count: int
    metadata: dict

    def holomorphic_components(self, positions):
        ev = HolomorphicEvaluator(positions)
        values = np.array([ev.moment(core._atoms_from_groups(g), self.observable)
                           for g in self.groups], complex)
        return np.asarray(self.weights @ values)

    def integrate(self, evaluator):
        values, diag = evaluate_dag(self.graph, evaluator)
        moments = values.reshape(len(self.groups), self.degree_count, -1)
        components = np.stack([self.weights @ moments[:, j, :]
                               for j in range(self.degree_count)], axis=1)
        # Propagate the current graph's arithmetic indicator through the final
        # species aggregation; order refinement is retained independently.
        errs = diag["roundoff_indicator"].reshape(moments.shape)
        magnitude = abs(self.weights)
        indicator = np.stack([magnitude @ errs[:, j, :]
                              for j in range(self.degree_count)], axis=1)
        return np.asarray(components, complex), np.asarray(indicator, float), diag


def compile_gains(model, labels):
    """Mirror only the current compiler's product join, retaining species tags.

    Since every ensemble self-contraction of the derivative elementary fields
    is zero under the isotropic law, ensemble Wick subtractions remain zero
    under these species gains. Conditional self-contractions are NOT dropped.
    Canonical affine derivative terms remain in the unchanged polynomials.
    """
    start = time.perf_counter()
    labels = tuple(labels)
    polys = [operator(model, label) for label in labels]
    fields = tuple(model["fields"])
    findex = {field: i for i, field in enumerate(fields)}
    split = len(polys) // 2

    def halves(operators, offset, allowed=None):
        rows = defaultdict(list)
        for choice in product(*(p.items() for p in operators)):
            parity = frozenset()
            coefficient = core.ONE
            for mon, c in choice:
                parity ^= core._parity(mon)
                coefficient = core.multiply_coefficient(coefficient, core.rational_complex(c))
            if allowed is not None and parity not in allowed:
                continue
            atoms = tuple((kind, sid, d, offset+i)
                          for i, (mon, _) in enumerate(choice)
                          for kind, sid, d in mon)
            rows[parity].append((atoms, coefficient))
        return rows

    left = halves(polys[:split], 0)
    right = halves(polys[split:], split, left)
    tagged = {}
    products = 0
    for parity, rows in left.items():
        for aa, ca in rows:
            for bb, cb in right.get(parity, ()):
                groups = defaultdict(list)
                for kind, sid, d, insertion in aa+bb:
                    groups[(kind == "s", sid)].append((kind, d, insertion))
                exponent = [0]*len(fields)
                coefficient = core.multiply_coefficient(ca, cb)
                scalar = F(1)
                for (is_scalar, sid), atoms in groups.items():
                    if len(atoms) % 2:
                        raise AssertionError("Amplitude-parity join failed")
                    exponent[findex[("s" if is_scalar else "g", sid)]] = len(atoms)//2
                    if is_scalar:
                        scalar *= F(model["lambdas"][sid])**(len(atoms)//2)
                coefficient = core.multiply_coefficient(coefficient, (scalar, F(0)))
                group = tuple(sorted(tuple(sorted(atoms)) for atoms in groups.values()))
                key = tuple(exponent), group
                core._add_term(tagged, key, coefficient)
                products += 1
    tagged = {key: c for key, c in tagged.items() if c != core.ZERO}
    all_groups = tuple(sorted({g for e, g in tagged}))
    exponents = tuple(sorted({e for e, g in tagged}))
    if not all_groups:
        all_groups, exponents = ((),), ((0,)*len(fields),)
    gi, ei = {g:i for i,g in enumerate(all_groups)}, {e:i for i,e in enumerate(exponents)}
    ri, ci, vals = [], [], []
    for (e, g), c in tagged.items():
        ri.append(ei[e]); ci.append(gi[g]); vals.append(complex(float(c[0]), float(c[1])))
    weights = csr_matrix((vals, (ri, ci)), shape=(len(exponents), len(all_groups)))
    expression = {}
    for (e, g), c in tagged.items():
        core._add_term(expression, g, c)
    expression = {g:c for g,c in expression.items() if c != core.ZERO}
    observable = core.CompiledObservable(expression, len(labels), "shared", "draft", "shared", {})
    builder = GraphBuilder(observable)
    degree = max(1, max(sum(map(len, g))//2 for g in all_groups))
    outputs = []
    for g in all_groups:
        moment = builder.moment(core._atoms_from_groups(g))
        outputs.extend(moment + (0,)*(degree-len(moment)))
    nodes, outputs, refs = _prune(builder.nodes, outputs)
    metadata = dict(insertions=len(labels), exact_zero_degrees=[],
                    labels=labels, model=model["id"], readout_hash=model["readout_hash"],
                    compiler="current finite-feature GraphBuilder with species-gain tags",
                    raw_products=math.prod(len(p) for p in polys),
                    parity_products=products, tagged_terms=len(tagged),
                    canonical_groups=len(all_groups), gain_signatures=len(exponents),
                    nodes=len(nodes), build_seconds=time.perf_counter()-start,
                    adapter_sha256=sha(__file__), current_core_sha256=sha(core.__file__),
                    ensemble_subtractions="zero isotropic elementary same-insertion covariances; conditional internal contractions retained")
    graph = ArithmeticGraph(nodes, outputs, refs, metadata)
    return GainProgram(labels, fields, all_groups, np.asarray(exponents, float),
                       weights, graph, observable, degree, metadata)


def save_program(program, path):
    Path(path).write_bytes(pickle.dumps(program, protocol=5))


def load_program(path):
    program = pickle.loads(Path(path).read_bytes())
    if program.metadata["adapter_sha256"] != sha(__file__):
        raise ValueError("Gain adapter source changed; use a new compile version")
    if program.metadata["current_core_sha256"] != sha(core.__file__):
        raise ValueError("Current finite-moment source changed")
    return program


def value_jacobian(program, components, theta, width=np.inf):
    """components axes: gain signature, inverse-width degree, ...coordinates."""
    x = 0. if np.isinf(width) else 1./width
    integrated = np.zeros_like(components[:, 0])
    for row in np.moveaxis(components, 1, 0)[::-1]:
        integrated = x*integrated + row
    gains = np.exp(program.exponents @ np.asarray(theta))
    value = np.tensordot(gains, integrated, axes=(0, 0))
    jac = np.tensordot((gains[:, None]*program.exponents).T, integrated, axes=(1, 0))
    return value, np.moveaxis(jac, 0, -1)


def engineering_factor(pattern, positions):
    if len(pattern) == 2:
        return (positions[0]-positions[1])**sum(2 if p == "T" else 1 for p in pattern)
    if len(pattern) == 3:
        if pattern[0] == "T":
            return (positions[0]-positions[1])**2*(positions[0]-positions[2])**2
        return (positions[0]-positions[1])*(positions[1]-positions[2])*(positions[2]-positions[0])
    return (positions[0]-positions[1])**2*(positions[2]-positions[3])**2


def realify(z):
    return np.concatenate([np.asarray(z).real, np.asarray(z).imag], axis=0)


def geometry(jacobian, residual, derivative_error=0.):
    a = jacobian/np.sqrt(len(residual))
    b = residual/np.sqrt(len(residual))
    u,s,vt = np.linalg.svd(a, full_matrices=False)
    threshold = max(1e-9, 1e-9*s[0] if len(s) else 0., 10*derivative_error)
    keep = s > threshold
    basis = u[:,keep]
    projected = basis.T @ b
    perp = b-basis@projected
    norm2 = float(b@b)
    row = dict(singular_values=s.tolist(), rank=int(keep.sum()), rank_threshold=threshold,
               numerical_rank_1e8=int(np.sum(s>max(1e-8,(s[0] if len(s) else 0)*1e-8))),
               numerical_rank_1e10=int(np.sum(s>max(1e-10,(s[0] if len(s) else 0)*1e-10))),
               eigenvalues=(s[keep]**2).tolist(),
               condition_number=float((s[keep][0]/s[keep][-1])**2) if keep.any() else None,
               target_mass=(projected**2/max(norm2,1e-300)).tolist(),
               inaccessible_fraction=float(perp@perp/max(norm2,1e-300)) if norm2 else None,
               target_norm_squared=norm2,
               accessible_projection_parameter_cost=float(np.sum((projected/s[keep])**2)),
               cost_attains_full_target=bool(np.linalg.norm(perp)<1e-8*max(np.linalg.norm(b),1e-20)),
               derivative_error_indicator=derivative_error)
    return row, basis, projected, perp, vt[keep], s[keep]
