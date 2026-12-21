#!/usr/bin/env python3
"""P1: search for a genuinely common level-rank observable (algebraic level only).

No ML performance claim is made here; P0C did not permit one.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from nnwzw.levelrank import backend as BK                # noqa: E402

OUT = ROOT / "campaigns" / "level_rank_common_observable_v1"
PAIR = ("SU(2)_3 <-> SU(3)_2", (2, 3), (3, 2))


def fusion_matrix(n, k):
    th = BK.load_backend()._load_theory(n, k)
    f = np.rint(th.fusion).astype(int)
    return f, [tuple(p) for p in th.parts]


def block_dimension(fus, a, b, c, d) -> int:
    """s-channel 4-point block-space dimension  sum_p N_ab^p N_pc^d."""
    return int(sum(fus[a, b, p] * fus[p, c, d] for p in range(fus.shape[0])))


def young_transpose(part, n_rows_target):
    """Transpose a Young diagram given as row lengths."""
    if not part or max(part) == 0:
        return tuple([0] * n_rows_target)
    cols = [sum(1 for r in part if r > c) for c in range(max(part))]
    cols = cols[:n_rows_target] + [0] * max(0, n_rows_target - len(cols))
    return tuple(cols[:n_rows_target])


def dynkin_to_rows(dynkin):
    """Dynkin labels -> Young row lengths (partition)."""
    d = list(dynkin)
    rows = []
    acc = 0
    for x in reversed(d):
        acc += x
        rows.append(acc)
    return tuple(reversed(rows))


def rows_to_dynkin(rows, rank):
    r = list(rows) + [0] * (rank + 1 - len(rows))
    return tuple(r[i] - r[i + 1] for i in range(rank))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    label, left, right = PAIR
    fl, pl = fusion_matrix(*left)
    fr, pr = fusion_matrix(*right)

    # ---- P1A/P1B: candidate blocks and the naive transposition transport ----
    rows = []
    for i, part in enumerate(pl):
        rowsL = dynkin_to_rows(part)
        tr = young_transpose([x for x in rowsL if x > 0], right[0] - 1)
        dyn = rows_to_dynkin(tr, right[0] - 1)
        j = pr.index(dyn) if dyn in pr else None
        dim_l = block_dimension(fl, i, i, i, i)
        dim_r = block_dimension(fr, j, j, j, j) if j is not None else None
        rows.append(dict(
            left_primary=str(part), left_index=i, left_young=str(rowsL),
            transposed_young=str(tr), right_dynkin=str(dyn),
            right_index=(-1 if j is None else j),
            right_in_alcove=bool(j is not None),
            block_dim_left_4pt=dim_l,
            block_dim_right_4pt=(-1 if dim_r is None else dim_r),
            dimensions_match=bool(dim_r is not None and dim_l == dim_r)))
    write = lambda p, r: (csv.DictWriter(open(p, "w", newline=""),
                                         fieldnames=list(r[0].keys())),)
    with (out / "candidate_blocks.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    matched = [r for r in rows if r["dimensions_match"]]
    mismatched = [r for r in rows if r["right_in_alcove"]
                  and not r["dimensions_match"]]

    (out / "candidate_blocks.json").write_text(json.dumps(dict(
        pair=label,
        observable_hierarchy=["four-point conformal blocks with transported "
                              "integrable weights",
                              "braid/monodromy data of those blocks",
                              "KZ solution spaces with fixed normalisation",
                              "modular/fusion observables as controls only"],
        preferred_object="non-trivial conformal-block vector, not an orbit index",
        block_dimension_formula="s-channel  sum_p N_ab^p N_pc^d",
        per_primary=rows,
        n_matched=len(matched), n_mismatched=len(mismatched)), indent=2) + "\n")

    # ---- P1C: KZ benchmark on the tractable side ----
    kz_rows = kz_benchmark(k=3)
    with (out / "kz_benchmarks.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(kz_rows[0].keys()))
        w.writeheader()
        w.writerows(kz_rows)

    blocker = dict(
        transport_map_constructed=False,
        reason=("the naive Young-transposition transport does not preserve the "
                "4-point block space: the su(2)_3 fundamental transposes to the "
                "su(3)_2 fundamental, but four su(3) fundamentals contain no "
                "singlet (3^{(x)4} has no invariant, since singlets need a "
                "multiple of three boxes), so the right-hand block space is empty "
                "while the left-hand one is 2-dimensional"),
        what_is_missing=("level-rank duality for SU(N)_K x SU(K)_N is a statement "
                         "about the coset including the U(1) factor and acts on "
                         "simple-current ORBITS, not on individual primaries; a "
                         "block-level transport therefore needs the U(1) charge "
                         "bookkeeping and the orbit-resolved correspondence, "
                         "neither of which is in the frozen backend"),
        not_inferred_from_dimension_matching=True)
    (out / "transport_map.json").write_text(json.dumps(blocker, indent=2) + "\n")

    with (out / "block_transport_results.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["quantity", "value", "status"])
        w.writeheader()
        w.writerows([
            dict(quantity="left block-space dimension (4 fundamentals)",
                 value=rows[1]["block_dim_left_4pt"], status="COMPUTED"),
            dict(quantity="right block-space dimension (transposed labels)",
                 value=rows[1]["block_dim_right_4pt"], status="COMPUTED"),
            dict(quantity="projective fidelity", value="",
                 status="NOT_AVAILABLE_transport_map_undefined"),
            dict(quantity="amplitude error", value="",
                 status="NOT_AVAILABLE_transport_map_undefined"),
            dict(quantity="phase-sensitive error", value="",
                 status="NOT_AVAILABLE_transport_map_undefined"),
            dict(quantity="monodromy residual", value="",
                 status="NOT_AVAILABLE_transport_map_undefined")])

    summary = dict(
        campaign="level_rank_common_observable_v1", pair=label,
        block_dimensions_computed=True,
        transport_map_constructed=False,
        kz_max_residual=float(max(r["kz_residual"] for r in kz_rows)),
        kz_status="PASS" if max(r["kz_residual"] for r in kz_rows) < 1e-8 else "FAIL",
        blocker=blocker["reason"],
        ml_claim_made=False,
        status="COMMON_OBSERVABLE_NOT_YET_READY")
    (out / "SUMMARY.json").write_text(json.dumps(summary, indent=2, default=float) + "\n")
    print(json.dumps(dict(n_matched=len(matched), n_mismatched=len(mismatched),
                          kz_status=summary["kz_status"],
                          kz_max_residual=summary["kz_max_residual"],
                          transport=summary["status"]), indent=2))
    return 0


def kz_benchmark(k: int):
    """Numerically integrate the su(2)_k KZ equation on four spin-1/2 points.

    (k+2) d/dz Psi = [ Omega_12 / z + Omega_13 / (z-1) ] Psi   on the 2-dimensional
    singlet subspace of (1/2)^{(x)4}.  The residual of the ODE is reported.
    """
    sx = np.array([[0, 1], [1, 0]], dtype=complex) / 2
    sy = np.array([[0, -1j], [1j, 0]], dtype=complex) / 2
    sz = np.array([[1, 0], [0, -1]], dtype=complex) / 2
    gens = [sx, sy, sz]

    def embed(op, site, n=4):
        out = np.array([[1.0 + 0j]])
        for s in range(n):
            out = np.kron(out, op if s == site else np.eye(2))
        return out

    def omega(i, j):
        return sum(embed(g, i) @ embed(g, j) for g in gens)

    total = sum(embed(g, 0) + embed(g, 1) + embed(g, 2) + embed(g, 3)
                for g in gens)
    casimir = sum((embed(g, 0) + embed(g, 1) + embed(g, 2) + embed(g, 3))
                  @ (embed(g, 0) + embed(g, 1) + embed(g, 2) + embed(g, 3))
                  for g in gens)
    ev, vec = np.linalg.eigh(casimir)
    singlet = vec[:, ev < 1e-9]
    dim = singlet.shape[1]
    o12 = singlet.conj().T @ omega(0, 1) @ singlet
    o13 = singlet.conj().T @ omega(0, 2) @ singlet

    def rhs(z, psi):
        return (o12 / z + o13 / (z - 1.0)) @ psi / (k + 2.0)

    z0, z1 = 0.35, 0.55
    psi = np.eye(dim, dtype=complex)
    steps = 20000
    h = (z1 - z0) / steps
    zs, psis = [z0], [psi.copy()]
    z = z0
    for _ in range(steps):
        k1 = rhs(z, psi)
        k2 = rhs(z + h / 2, psi + h / 2 * k1)
        k3 = rhs(z + h / 2, psi + h / 2 * k2)
        k4 = rhs(z + h, psi + h * k3)
        psi = psi + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        z += h
        zs.append(z)
        psis.append(psi.copy())
    rows = []
    for frac in (0.25, 0.5, 0.75):
        i = int(frac * steps)
        zc = zs[i]
        num = (psis[i + 1] - psis[i - 1]) / (2 * h)
        res = float(np.max(np.abs(num - rhs(zc, psis[i]))))
        rows.append(dict(level=k, external="four spin-1/2", block_space_dimension=dim,
                         z=float(zc), kz_residual=res,
                         normalization="Psi(z0) = identity (fixed, non-zero)",
                         solver="RK4, 20000 steps"))
    return rows


if __name__ == "__main__":
    raise SystemExit(main())
