"""R5: level-rank branching inside the common NK-fermion Fock space."""
from __future__ import annotations

import itertools
from fractions import Fraction


def young_in_box(n_rows: int, n_cols: int):
    """Partitions with at most ``n_rows`` rows and parts at most ``n_cols``."""
    out = []
    for parts in itertools.product(range(n_cols, -1, -1), repeat=n_rows):
        if all(parts[i] >= parts[i + 1] for i in range(n_rows - 1)):
            out.append(tuple(p for p in parts if p > 0))
    return sorted(set(out), key=lambda p: (sum(p), p))


def transpose(part):
    if not part:
        return ()
    return tuple(sum(1 for r in part if r > c) for c in range(part[0]))


def casimir(part, n: int) -> Fraction:
    """``C_2(lambda) = 1/2 [ sum_i l_i (l_i + N + 1 - 2i) - |l|^2 / N ]``."""
    total = sum(part)
    s = sum(Fraction(l) * (l + n + 1 - 2 * (i + 1)) for i, l in enumerate(part))
    return (s - Fraction(total * total, n)) / 2


def conformal_weight(part, n: int, k: int) -> Fraction:
    return casimir(part, n) / (n + k)


def branching_row(part, n: int, k: int) -> dict:
    tpart = transpose(part)
    boxes = sum(part)
    h_left = conformal_weight(part, n, k)
    h_right = conformal_weight(tpart, k, n)
    h_u1 = Fraction(boxes * boxes, 2 * n * k)
    total = h_left + h_right + h_u1
    # the free-fermion weight of the corresponding Fock state
    fermion = Fraction(boxes, 2)
    return dict(
        young=str(part), transposed=str(tpart), boxes=boxes,
        h_SU_N_K=str(h_left), h_SU_K_N=str(h_right), h_U1=str(h_u1),
        h_total=str(total), h_fermion_candidate=str(fermion),
        difference=str(total - fermion),
        difference_is_integer=bool((total - fermion).denominator == 1),
        u1_charge=boxes)


def branching_table(n: int, k: int) -> dict:
    parts = young_in_box(n - 1, k)
    rows = [branching_row(p, n, k) for p in parts]
    tset = {transpose(p) for p in parts}
    target = set(young_in_box(k - 1, n))
    return dict(
        N=n, K=k, n_weights=len(parts),
        transpose_is_bijection_onto_dual_alcove=bool(tset == target),
        n_transposed=len(tset), n_dual_alcove=len(target),
        all_differences_integral=all(r["difference_is_integer"] for r in rows),
        rows=rows)
