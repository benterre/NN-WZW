"""Level-rank duality utilities: Young diagrams, quantum dimensions, central charge.

First low-rank diagnostic for ``U(2)_3 <-> U(3)_2`` (SU shadow
``SU(2)_3 <-> SU(3)_2``). This is a representation-theoretic shadow of
level-rank duality, not a full neural proof: it checks the Young-diagram
transpose bijection, the ``U(N)_K`` quantum dimensions under transpose, and the
``SU`` central-charge complement.

Quantum dimension (``q``-hook formula) for ``U(N)_K``:

    dim_q(lambda) = prod_{(i,j) in lambda} [N + j - i]_q / [h_{ij}]_q,
    q = exp(pi i / (N+K)),  [x]_q = sin(pi x / (N+K)) / sin(pi / (N+K)).
"""

from __future__ import annotations

import math


def partitions_in_box(n_rows: int, n_cols: int) -> list[tuple[int, ...]]:
    """All partitions that fit in an ``n_rows x n_cols`` box.

    A partition is a weakly decreasing tuple of positive parts with at most
    ``n_rows`` parts, each at most ``n_cols``. The empty partition ``()`` is
    included.
    """

    out: list[tuple[int, ...]] = [()]

    def rec(prefix: tuple[int, ...], max_part: int) -> None:
        if len(prefix) == n_rows:
            return
        for part in range(min(max_part, n_cols), 0, -1):
            new = prefix + (part,)
            out.append(new)
            rec(new, part)

    rec((), n_cols)
    return out


def transpose_partition(partition: tuple[int, ...]) -> tuple[int, ...]:
    """Conjugate (transpose) of a partition.

    ``mu_j = #{ i : lambda_i >= j }`` for ``j = 1 .. lambda_1``.
    """

    if not partition:
        return ()
    max_part = partition[0]
    return tuple(sum(1 for part in partition if part >= j) for j in range(1, max_part + 1))


def hook_lengths(partition: tuple[int, ...]) -> dict[tuple[int, int], int]:
    """Hook lengths ``h_{ij}`` for each cell ``(i, j)`` (1-based row, column)."""

    columns = transpose_partition(partition)
    hooks: dict[tuple[int, int], int] = {}
    for i, row_len in enumerate(partition, start=1):
        for j in range(1, row_len + 1):
            arm = row_len - j
            leg = columns[j - 1] - i
            hooks[(i, j)] = arm + leg + 1
    return hooks


def _q_integer(x: float, level_sum: int) -> float:
    """``[x]_q = sin(pi x / (N+K)) / sin(pi / (N+K))``."""

    return math.sin(math.pi * x / level_sum) / math.sin(math.pi / level_sum)


def quantum_dimension_u_level_rank(partition: tuple[int, ...], N: int, K: int) -> float:
    """``U(N)_K`` quantum dimension via the q-hook formula."""

    level_sum = N + K
    hooks = hook_lengths(partition)
    value = 1.0
    for i, row_len in enumerate(partition, start=1):
        for j in range(1, row_len + 1):
            content = j - i
            value *= _q_integer(N + content, level_sum) / _q_integer(hooks[(i, j)], level_sum)
    return value


def su_central_charge(N: int, k: int) -> float:
    """Affine ``SU(N)_k`` central charge ``c = k (N^2 - 1) / (k + N)``."""

    return k * (N ** 2 - 1) / (k + N)
