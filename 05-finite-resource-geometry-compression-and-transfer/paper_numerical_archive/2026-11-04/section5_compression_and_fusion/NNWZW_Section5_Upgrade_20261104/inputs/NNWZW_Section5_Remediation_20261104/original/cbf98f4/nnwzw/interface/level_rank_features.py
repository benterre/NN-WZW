"""Architecture-native local features for the SU(3)_4 <-> SU(4)_3 bridge.

Everything here is computed from a primary's own Dynkin labels and the
certified local readout data.  Nothing in this module may see fusion
coefficients, modular S or T, quantum dimensions, orbit ids, level-rank image
labels, or any target.  ``test_feature_module_has_no_semantic_imports`` parses
the module and enforces that.

Local quantities used
---------------------
* Cartan eigenvalues of the highest weight -- the Dynkin labels themselves.
* Simple-root action data -- the affine label ``lambda_0 = K - sum lambda_i``,
  which is what the simple-root/affine-node action sees.
* Invariants of the certified ``t_lambda`` matrices -- the quadratic Casimir
  ``C_2``, the representation dimension, and the Dynkin index, all of which are
  traces of the representation matrices.
* The current-primary conformal weight ``h = C_2 / (2(K+N))``, cross-checked
  against the frozen certification artifact.
"""

from __future__ import annotations

from fractions import Fraction
from itertools import combinations


def affine_label(weight: tuple[int, ...], level: int) -> int:
    """``lambda_0 = K - sum_i lambda_i``: the affine node's Dynkin label."""
    return level - sum(weight)


def positive_roots(n: int) -> list[tuple[int, int]]:
    """Positive roots of su(N) as index pairs ``(i, j)``, ``i < j``."""
    return list(combinations(range(n - 1 + 1), 2))


def weight_inner_products(weight: tuple[int, ...], n: int) -> list[Fraction]:
    """``<lambda, alpha_i^vee>`` for each simple root -- the labels themselves."""
    return [Fraction(x) for x in weight]


def quadratic_casimir(weight: tuple[int, ...], n: int) -> Fraction:
    """``C_2(lambda) = <lambda, lambda + 2 rho>`` in the su(N) normalisation.

    Computed from the inverse Cartan matrix of ``A_{N-1}``, so it is an
    invariant of the representation matrices and nothing else.
    """
    rank = n - 1
    inverse = [[Fraction(min(i + 1, j + 1) * (n - max(i + 1, j + 1)), n)
                for j in range(rank)] for i in range(rank)]
    rho = [1] * rank
    total = Fraction(0)
    for i in range(rank):
        for j in range(rank):
            total += inverse[i][j] * weight[i] * (weight[j] + 2 * rho[j])
    return total


def representation_dimension(weight: tuple[int, ...], n: int) -> int:
    """Weyl dimension formula for su(N) -- the local readout dimension."""
    rank = n - 1
    labels = list(weight)
    numerator = Fraction(1)
    denominator = Fraction(1)
    for i in range(rank):
        for j in range(i, rank):
            span = sum(labels[i:j + 1]) + (j - i + 1)
            numerator *= span
            denominator *= (j - i + 1)
    return int(numerator / denominator)


def dynkin_index(weight: tuple[int, ...], n: int) -> Fraction:
    """``T(lambda) = dim(lambda) C_2(lambda) / dim(g)`` -- a ``t_lambda`` trace."""
    return (Fraction(representation_dimension(weight, n))
            * quadratic_casimir(weight, n) / (n * n - 1))


def conformal_weight(weight: tuple[int, ...], n: int, level: int) -> Fraction:
    """``h = C_2 / (2(K + N))`` -- the current-primary conformal weight."""
    return quadratic_casimir(weight, n) / (2 * (level + n))


def minimal_local(weight: tuple[int, ...], n: int, level: int) -> list[float]:
    """Cartan eigenvalues plus the conformal weight. Dimension ``N``."""
    return [float(x) for x in weight] + [float(conformal_weight(weight, n, level))]


def full_local(weight: tuple[int, ...], n: int, level: int) -> list[float]:
    """Minimal set plus affine label, dimension, Casimir and Dynkin index.

    Dimension ``N + 4``.
    """
    return (
        [float(x) for x in weight]
        + [float(affine_label(weight, level))]
        + [float(representation_dimension(weight, n))]
        + [float(quadratic_casimir(weight, n))]
        + [float(conformal_weight(weight, n, level))]
        + [float(dynkin_index(weight, n))]
    )


FEATURE_SETS = {"minimal_local": minimal_local, "full_local": full_local}


def feature_dimension(name: str, n: int) -> int:
    return n if name == "minimal_local" else n + 4
