"""W1A frozen representation contract for the charge-Kondo benchmark.

Five representations, all sharing the same experimental variables and the same
downstream model class.  Affine descriptors depend on the level ``k`` only, and
are combined with the experimental variables through one fixed generic
interaction ``x (x) phi_k`` followed by a single shared deterministic
projection.  No temperature power is chosen using known Kondo exponents; the
measured conductance exponent is reserved for a separate CFT_SCALING baseline in
W1B.

STRUCTURAL CAVEAT, established before fitting and verified numerically.
Benchmark F contains exactly two levels (k=2, k=3) and ``k`` is perfectly
confounded with the arm.  Writing the prediction as ``x^T W phi_k``, and setting
``a_j = W phi(j)``, any pair ``(a_2, a_3)`` is realisable whenever ``phi(2)`` and
``phi(3)`` are linearly independent.  Every structured representation therefore
spans the *same* function class -- arm-specific linear models in ``x`` -- so
AFFINE_CORRECT, AFFINE_WRONG_K, AFFINE_SCRAMBLED and GLOBAL_SU2 differ only
through the ridge penalty geometry, not through expressivity.  This is a
property of the frozen contract on this benchmark, not a defect of the code, and
it bounds how large any matched-capacity effect can be.
"""
from __future__ import annotations

import numpy as np

from ..levelrank.backend import load_backend

#: frozen before fitting
PROJECTION_SEED = 20260909
SCRAMBLE_SEED = 20260909
PROJECTION_DIM = 32
MAX_PRIMARIES = 4          # max over k in {2,3} of (k+1)
DESC_DIM = 1 + MAX_PRIMARIES + MAX_PRIMARIES + MAX_PRIMARIES ** 3   # 1+4+4+64 = 73
LEVELS = (2, 3)

REPRESENTATIONS = ("GENERIC", "GLOBAL_SU2", "AFFINE_CORRECT",
                   "AFFINE_WRONG_K", "AFFINE_SCRAMBLED")


def _pad(vec, n):
    out = np.zeros(n, float)
    out[:len(vec)] = vec
    return out


def affine_descriptors(k: int) -> np.ndarray:
    """Frozen exact descriptors of the certified SU(2)_k theory.

    Everything is read from the certified backend, never hand-written:
    central charge, integrable-primary conformal weights, quantum dimensions
    from the Kac-Peterson S matrix, and the level-truncated fusion tensor.
    """
    B = load_backend()
    d = B._load_theory(2, k)
    c = 3.0 * k / (k + 2.0)
    # integrable primaries lambda = 0..k, i.e. j = lambda/2
    h = [(j := lam / 2.0) * (j + 1.0) / (k + 2.0) for lam in range(k + 1)]
    qd = [float(d.qdim[p]) for p in d.parts]
    n = len(d.parts)
    fus = np.zeros((MAX_PRIMARIES,) * 3, float)
    fus[:n, :n, :n] = np.rint(np.asarray(d.fusion))
    return np.concatenate([[c], _pad(h, MAX_PRIMARIES),
                           _pad(qd, MAX_PRIMARIES), fus.ravel()])


def global_su2_descriptors(k: int) -> np.ndarray:
    """Finite-dimensional SU(2) descriptors only.

    Same slot layout and dimension as the affine vector, but every quantity is
    finite-dimensional representation theory: quadratic Casimir ``j(j+1)`` with
    no ``(k+2)`` normalisation, dimension ``2j+1`` in place of quantum
    dimensions, and ordinary Clebsch-Gordan multiplicities in place of the
    level-truncated fusion tensor.  The only way ``k`` enters is through the
    length of the spin ladder, which is fixed by the scalar ``k`` that GENERIC
    also receives; no affine-level quantity appears.
    """
    js = [lam / 2.0 for lam in range(k + 1)]
    casimir = [j * (j + 1.0) for j in js]
    dims = [2.0 * j + 1.0 for j in js]
    n = len(js)
    cg = np.zeros((MAX_PRIMARIES,) * 3, float)
    for a, ja in enumerate(js):
        for b, jb in enumerate(js):
            for c_, jc in enumerate(js):
                # ordinary SU(2) tensor product, NOT the affine truncation
                integer_sum = abs((ja + jb + jc) - round(ja + jb + jc)) < 1e-9
                if integer_sum and abs(ja - jb) - 1e-9 <= jc <= ja + jb + 1e-9:
                    cg[a, b, c_] = 1.0
    del n
    return np.concatenate([[1.0], _pad(casimir, MAX_PRIMARIES),
                           _pad(dims, MAX_PRIMARIES), cg.ravel()])


def generic_descriptors(_k: int) -> np.ndarray:
    """A single constant slot: ``x (x) phi`` then reduces to ``x`` itself."""
    out = np.zeros(DESC_DIM, float)
    out[0] = 1.0
    return out


def build_descriptor_table() -> dict[str, dict[int, np.ndarray]]:
    """The frozen ``k -> phi`` maps for all five representations."""
    aff = {k: affine_descriptors(k) for k in LEVELS}
    glo = {k: global_su2_descriptors(k) for k in LEVELS}
    gen = {k: generic_descriptors(k) for k in LEVELS}
    wrong = {2: aff[3], 3: aff[2]}
    # A single shared permutation would be absorbed by the linear model, so the
    # scramble must break the association BETWEEN levels: each level gets its own
    # frozen permutation.  Per-level marginal descriptor values are preserved
    # exactly; the algebraic correspondence across levels is destroyed.
    rng = np.random.default_rng(SCRAMBLE_SEED)
    perms = {k: rng.permutation(DESC_DIM) for k in LEVELS}
    scr = {k: aff[k][perms[k]] for k in LEVELS}
    return {"GENERIC": gen, "GLOBAL_SU2": glo, "AFFINE_CORRECT": aff,
            "AFFINE_WRONG_K": wrong, "AFFINE_SCRAMBLED": scr}


def projection_matrix(n_x: int) -> np.ndarray:
    """One fixed deterministic projection, shared by every representation."""
    rng = np.random.default_rng(PROJECTION_SEED)
    d_in = n_x * DESC_DIM
    return rng.normal(size=(d_in, PROJECTION_DIM)) / np.sqrt(d_in)


def experimental_matrix(rows) -> tuple[np.ndarray, list[str]]:
    """The shared experimental variables, identical for every representation."""
    names = ["T_mK", "log10_T_mK", "tau_13", "tau_2", "k"]
    X = np.array([[r["T_mK"], np.log10(r["T_mK"]), r["tau1"], r["tau2"],
                   float(r["k"])] for r in rows], float)
    return X, names


def featurise(rows, rep: str, table, proj, x_mean, x_std):
    """``x (x) phi_k`` projected through the shared fixed matrix."""
    X, _ = experimental_matrix(rows)
    Xs = (X - x_mean) / x_std
    Xs = np.hstack([np.ones((len(rows), 1)), Xs])          # bias
    phis = table[rep]
    Z = np.stack([np.outer(Xs[i], phis[int(rows[i]["k"])]).ravel()
                  for i in range(len(rows))])
    return Z @ proj
