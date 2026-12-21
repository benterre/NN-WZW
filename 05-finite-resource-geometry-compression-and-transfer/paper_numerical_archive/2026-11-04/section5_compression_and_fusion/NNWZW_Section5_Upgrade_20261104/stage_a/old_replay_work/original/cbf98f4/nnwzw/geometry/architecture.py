"""AG0: formal architecture objects, frozen conventions, nuisance transforms.

One deterministic complex probe grid and one regulator are frozen here for the
whole canonical atlas.  Nothing in this module samples randomly.

Convention provenance
---------------------
* Current generators come from ``nnwzw.capacity.level_rank_capacity.su_generators``
  (the certified basis), normalised so ``tr(T^A T^B) = delta^{AB}/2``.  That is
  *verified*, not assumed, by :func:`generator_normalization`.
* Root data comes from the ``SimpleLieAlgebra`` class implemented in
  ``Wakimoto_claude.py``, which normalises the highest root to ``(theta,theta)=2``
  and derives ``h_vee`` from the root-sum identity.  For ``A_{N-1}`` every root
  then has length squared 2, so the simple-root Gram IS the Cartan matrix.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from ..capacity import level_rank_capacity as CAP

ROOT = Path(__file__).resolve().parents[2]

# ---- frozen canonical conventions -------------------------------------------
#: Deterministic real probe grid: M points on [-1, 1], no randomness.
#:
#: The grid MUST be real.  On the complex unit circle ``(z_i - z_j)^2`` is complex,
#: so ``H_eps`` is complex *symmetric* rather than Hermitian and is not a covariance
#: at all: its hermitised part carries negative eigenvalues (6 of 48 for SU(2)), which
#: makes spectral entropy, effective rank and Bures ill-defined and puts a pole in
#: ``d_eff(lambda) = sum_i lam_i/(lam_i + lambda)`` wherever the grid passes near
#: ``-lam_min`` (observed: d_eff = 112.5 for a 48-dimensional operator at
#: ``lambda = 1.334``, against ``-lam_min = 1.384``).
#:
#: On a REAL grid ``H_eps = G . G`` elementwise with ``G_ij = 1/sqrt(d^2+eps^2)``
#: the positive-definite inverse multiquadric, so ``H_eps`` is PSD by the Schur
#: product theorem and the current Gram is a genuine prior covariance.
#:
#: The frozen capacity campaign uses the unit circle, but its claim is the algebraic
#: Kronecker factorisation certificate, which is an identity in the points and holds
#: on either grid; the AG track additionally needs positivity, so it fixes a real grid.
PROBE_POINTS = 16
PROBE_RADIUS = 1.0
#: inherited (non-PSD) grid of the certified capacity campaign, kept for provenance
LEGACY_COMPLEX_GRID_NOTE = ("capacity campaign uses z_m = exp(2 pi i m / M); that grid "
                            "is not PSD and is not used for AG covariance geometry")
#: regulator softening coincident points, as in the frozen capacity campaign
EPSILON = 0.3
#: frozen log-spaced ridge grid; contains the capacity campaign's five points
LAMBDA_GRID = np.logspace(-3.0, 2.0, 41)
#: the certified theory atlas
ATLAS = ((2, 3), (2, 4), (2, 5), (3, 2), (3, 4), (4, 2), (4, 3), (5, 2))
#: certified level-rank edges
DUAL_EDGES = (((2, 3), (3, 2)), ((2, 4), (4, 2)), ((2, 5), (5, 2)),
              ((3, 4), (4, 3)))

CURRENT_NORMALIZATION = "tr(T^A T^B) = delta^{AB}/2  (certified su_generators)"
PROBE_GRID_DEFINITION = (
    f"x_m = linspace(-{PROBE_RADIUS}, {PROBE_RADIUS}, {PROBE_POINTS}); real, "
    f"deterministic, no sampling; chosen so H_eps = G.G is PSD (Schur product)")


def probe_grid() -> np.ndarray:
    return np.linspace(-PROBE_RADIUS, PROBE_RADIUS, PROBE_POINTS)


def theory_label(n: int, k: int) -> str:
    return f"SU({n})_{k}"


def generator_normalization(n: int) -> dict:
    """Verify the certified generator normalisation instead of assuming it."""
    gens = CAP.su_generators(n)
    kappa = CAP.killing_metric(gens)
    size = len(gens)
    return dict(dimension=size, kappa_is_half_identity=bool(
        np.allclose(kappa, 0.5 * np.eye(size), atol=1e-12)),
        kappa_scale=float(np.real(kappa[0, 0])),
        max_offdiag=float(np.max(np.abs(kappa - np.diag(np.diag(kappa))))))


def _simple_lie_algebra(rank: int):
    """Load the Wakimoto root-data class without executing the whole module."""
    src = (ROOT / "Wakimoto_claude.py").read_text()
    start = src.index("class SimpleLieAlgebra")
    end = src.index("\nclass ", start + 10)
    ns: dict = {"np": np, "math": math}
    exec(compile(src[start:end], "Wakimoto_claude.py", "exec"), ns)  # noqa: S102
    return ns["SimpleLieAlgebra"]("A", rank)


def root_data(n: int) -> dict:
    """``A_{N-1}`` root data, taken from the repository's own implementation."""
    alg = _simple_lie_algebra(n - 1) if n >= 2 else None
    if alg is None:
        raise ValueError("N must be >= 2")
    gram = alg.simple @ alg.simple.T
    cartan = np.array([[2 * gram[i, j] / gram[j, j] for j in range(alg.rank)]
                       for i in range(alg.rank)])
    return dict(rank=int(alg.rank), h_vee=float(alg.h_vee),
                simple_gram=gram, cartan=cartan,
                n_positive_roots=int(len(alg.positive)),
                rho_norm_sq=float(np.dot(alg.rho, alg.rho)))


def architecture_record(n: int, k: int) -> dict:
    """The AG0 architecture object for one theory."""
    rd = root_data(n)
    gn = generator_normalization(n)
    n_primaries = math.comb(n + k - 1, k)          # integrable weights of su(N)_k
    return dict(
        theory=theory_label(n, k), N=n, K=k,
        primitive_channels=CAP.primitive_channels(n, k),      # 2NK
        current_dimension=CAP.current_width(n, "su"),         # N^2-1
        boson_rank=n - 1,
        positive_root_count=n * (n - 1) // 2,                 # beta-gamma pairs
        n_integrable_primaries=n_primaries,
        dual_coxeter=rd["h_vee"],
        current_normalization=CURRENT_NORMALIZATION,
        generator_normalization_verified=gn,
        probe_grid=PROBE_GRID_DEFINITION,
        probe_points=PROBE_POINTS, epsilon=EPSILON,
        lambda_grid_size=len(LAMBDA_GRID),
        screening_count=n - 1,
    )


def simple_current_orbits(n: int, k: int):
    """Certified simple-current orbit count, read from the frozen backend when
    the theory is in the certified level-rank set; otherwise None."""
    try:
        from ..levelrank.backend import load_backend
        d = load_backend()._load_theory(n, k)
        return dict(n_orbits=len(d.orbits),
                    orbit_sizes=sorted(len(o) for o in d.orbits),
                    simple_current_order=int(d.simple_current_order))
    except Exception:  # noqa: BLE001
        return None


# ---- AG0 nuisance / invariance transformations -------------------------------

def perm_primitive_channels(mat: np.ndarray, n_blocks: int, block: int,
                            rng_seed: int = 0) -> np.ndarray:
    """Permute primitive channels = permute probe-point index inside each block."""
    rng = np.random.default_rng(rng_seed)
    p = rng.permutation(block)
    full = np.concatenate([p + b * block for b in range(n_blocks)])
    return mat[np.ix_(full, full)]


def perm_current_generators(mat: np.ndarray, n_blocks: int, block: int,
                            rng_seed: int = 1) -> np.ndarray:
    """Permute the current-generator label A."""
    rng = np.random.default_rng(rng_seed)
    q = rng.permutation(n_blocks)
    full = np.concatenate([np.arange(block) + b * block for b in q])
    return mat[np.ix_(full, full)]


def unitary_generator_basis(mat: np.ndarray, n_blocks: int, block: int,
                            rng_seed: int = 2) -> np.ndarray:
    """Unitary change of basis of the current generators: C -> (U (x) I) C (U (x) I)^dagger."""
    rng = np.random.default_rng(rng_seed)
    a = rng.normal(size=(n_blocks, n_blocks)) + 1j * rng.normal(size=(n_blocks, n_blocks))
    q, r = np.linalg.qr(a)
    u = q @ np.diag(np.diag(r) / np.abs(np.diag(r)))
    full = np.kron(u, np.eye(block))
    return full @ mat @ full.conj().T


def global_normalization(mat: np.ndarray, scale: float = 3.7) -> np.ndarray:
    """Global current normalisation applied BEFORE explicit renormalisation."""
    return scale * mat


def perm_simple_roots(gram: np.ndarray, rng_seed: int = 3) -> np.ndarray:
    rng = np.random.default_rng(rng_seed)
    p = rng.permutation(gram.shape[0])
    return gram[np.ix_(p, p)]
