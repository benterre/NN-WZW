"""AG4A.3/AG4A.4 and AG4B: bridge validation, bridge-free semantic distance,
screening scale/shape split, and the scale-free contraction statistic.
"""
from __future__ import annotations

import itertools

import numpy as np

from . import distances as D
from . import screening as SCR
from . import semantic as SEM
from ..levelrank import backend as BK

TOL = 1e-9


# --------------------------------------------------------------------------
# exact optimal transport over the vertices of the transport polytope
# --------------------------------------------------------------------------
def _spanning_trees(na: int, nb: int):
    """Every spanning tree of the complete bipartite graph K_{na,nb}.

    A basic feasible solution of a transport polytope has forest support, so
    enumerating spanning trees and solving each exactly enumerates the vertices
    (with duplicates, which are harmless).  Counts are tiny here: Scoins'
    formula gives na^(nb-1) nb^(na-1), e.g. 2025 for the largest unequal case
    (3,5) in this atlas.
    """
    edges = [(i, j) for i in range(na) for j in range(nb)]
    need = na + nb - 1
    for combo in itertools.combinations(edges, need):
        parent = list(range(na + nb))

        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        ok = True
        for i, j in combo:
            ri, rj = find(i), find(na + j)
            if ri == rj:                      # a cycle: not a tree
                ok = False
                break
            parent[ri] = rj
        if ok:
            yield combo


def _solve_tree(combo, mu: np.ndarray, nu: np.ndarray):
    """Leaf-peel the tree to get the unique transport plan on its support."""
    na, nb = len(mu), len(nu)
    rem_a, rem_b = mu.copy(), nu.copy()
    deg_a, deg_b = np.zeros(na, int), np.zeros(nb, int)
    for i, j in combo:
        deg_a[i] += 1
        deg_b[j] += 1
    remaining = list(combo)
    plan = np.zeros((na, nb))
    while remaining:
        for e in remaining:
            i, j = e
            if deg_a[i] == 1:
                val, other = rem_a[i], ("b", j)
                break
            if deg_b[j] == 1:
                val, other = rem_b[j], ("a", i)
                break
        else:
            return None                      # no leaf: not a tree
        i, j = e
        if val < -1e-12:
            return None
        plan[i, j] = max(val, 0.0)
        rem_a[i] -= plan[i, j]
        rem_b[j] -= plan[i, j]
        deg_a[i] -= 1
        deg_b[j] -= 1
        remaining.remove(e)
        del other
    if abs(rem_a).max() > 1e-9 or abs(rem_b).max() > 1e-9:
        return None
    return plan


def gw_cost(plan: np.ndarray, da: np.ndarray, db: np.ndarray) -> float:
    """``sum_{ikjl} (d_A(i,k) - d_B(j,l))^2 pi_ij pi_kl``."""
    diff = da[:, None, :, None] - db[None, :, None, :]
    return float(np.einsum("ijkl,ij,kl->", diff ** 2, plan, plan))


def _frank_wolfe(da, db, mu, nu, seed, iters=200):
    """Interior refinement, used only to check the vertex optimum is not beaten."""
    from scipy.optimize import linprog
    rng = np.random.default_rng(seed)
    na, nb = len(mu), len(nu)
    plan = np.outer(mu, nu)
    if seed:
        r = rng.random((na, nb)) + 1e-3
        for _ in range(80):                   # Sinkhorn onto the polytope
            r *= (mu / r.sum(1))[:, None]
            r *= (nu / r.sum(0))[None, :]
        plan = r
    aeq = np.zeros((na + nb, na * nb))
    for i in range(na):
        aeq[i, i * nb:(i + 1) * nb] = 1
    for j in range(nb):
        aeq[na + j, j::nb] = 1
    beq = np.concatenate([mu, nu])
    for _ in range(iters):
        diff = da[:, None, :, None] - db[None, :, None, :]
        grad = 2.0 * np.einsum("ijkl,kl->ij", diff ** 2, plan)
        res = linprog(grad.ravel(), A_eq=aeq, b_eq=beq, bounds=(0, None),
                      method="highs")
        if not res.success:
            break
        direction = res.x.reshape(na, nb) - plan
        best, best_g = 0.0, gw_cost(plan, da, db)
        for g in np.linspace(0.02, 1.0, 50):
            c = gw_cost(plan + g * direction, da, db)
            if c < best_g:
                best_g, best = c, g
        if best == 0.0:
            break
        plan = plan + best * direction
    return gw_cost(plan, da, db), plan


def gromov_wasserstein(da, db, mu, nu, refine_seeds=(0, 1, 2, 3, 4)) -> dict:
    """Exact GW over the vertices of the transport polytope.

    For equal cardinality with equal marginals the vertices are exactly the
    permutation couplings, so this is exhaustive permutation search.  For unequal
    cardinality the vertices are enumerated through spanning trees -- no padding
    is applied and the two spaces keep their own sizes.

    The GW objective is in general indefinite, so a vertex optimum is not a proof
    of global optimality; a Frank-Wolfe refinement from several starts is run and
    ``interior_beat_vertex`` records whether any interior coupling did better.
    """
    na, nb = len(mu), len(nu)
    best, best_plan, n_vertices = np.inf, None, 0
    if na == nb and np.allclose(mu, nu) and np.allclose(mu, mu[0]):
        for perm in itertools.permutations(range(nb)):
            plan = np.zeros((na, nb))
            plan[np.arange(na), perm] = mu
            c = gw_cost(plan, da, db)
            n_vertices += 1
            if c < best:
                best, best_plan = c, plan
        status = "EXACT_PERMUTATION_ENUMERATION"
    else:
        for combo in _spanning_trees(na, nb):
            plan = _solve_tree(combo, mu, nu)
            if plan is None:
                continue
            c = gw_cost(plan, da, db)
            n_vertices += 1
            if c < best:
                best, best_plan = c, plan
        status = "EXACT_TRANSPORT_POLYTOPE_VERTEX_ENUMERATION"
    interior_best = np.inf
    for s in refine_seeds:
        try:
            c, _ = _frank_wolfe(da, db, mu, nu, s)
        except Exception:                     # pragma: no cover - scipy fallback
            continue
        interior_best = min(interior_best, c)
    return dict(
        gw_squared=float(best), gw=float(np.sqrt(max(best, 0.0))),
        plan=best_plan, n_vertices_enumerated=n_vertices,
        solver_status=status,
        interior_refinement_best=float(interior_best),
        interior_beat_vertex=bool(interior_best < best - 1e-10),
        padding_applied=False)


# --------------------------------------------------------------------------
# AG4A.3 -- bridge-held-out validation on the four certified edges
# --------------------------------------------------------------------------
def _apply_perm(mat: np.ndarray, perm) -> np.ndarray:
    p = np.asarray(perm)
    return mat[np.ix_(p, p)]


def bridge_heldout(label: str, left_nk, right_nk) -> dict:
    """Score the frozen certified Theta on semantic observables it never saw.

    Theta is read from the frozen backend, where it is derived from transpose
    canonicalisation of the weights -- no modular data enters its construction.
    It is NOT re-identified here.  Fusion-tensor equality is not counted as a
    held-out validation, since it was used in certification.
    """
    pair = BK.load_pair(label, left_nk, right_nk)
    theta = tuple(int(x) for x in pair["theta"])
    lrec = SEM.theory_semantic_record(*left_nk)
    rrec = SEM.theory_semantic_record(*right_nk)
    q = lrec["md"]["Q"]
    pl, pr = lrec["p_orbit"], rrec["p_orbit"]
    dl, dr = lrec["d_intrinsic"], rrec["d_intrinsic"]
    ql = np.array(lrec["orbit_qdim"]["orbit_qdim_share"])
    qr = np.array(rrec["orbit_qdim"]["orbit_qdim_share"])

    def score(perm):
        p = np.asarray(perm)
        return dict(
            modular_probability=float(np.max(np.abs(pl - _apply_perm(pr, p)))),
            quantum_dimension=float(np.max(np.abs(ql - qr[p]))),
            intrinsic_distance=float(np.max(np.abs(dl - _apply_perm(dr, p)))))

    perms = list(itertools.permutations(range(q)))
    scored = [(perm, score(perm)) for perm in perms]
    theta_score = score(theta)

    # automorphisms of the TARGET semantic geometry: permutations that leave the
    # target's own modular-probability matrix invariant.  Scrambles are built from
    # deterministic NON-automorphism permutations only.
    autos = [perm for perm in perms
             if np.allclose(_apply_perm(pr, np.asarray(perm)), pr, atol=1e-9)]
    # When the target's own semantic geometry is fully symmetric (Q=2 here) every
    # permutation is an automorphism, so NO non-automorphism scramble exists and
    # the scramble control is vacuous for that edge -- recorded, not glossed over.
    scrambles = [perm for perm in perms if perm not in autos]

    out = dict(pair=label, Q=q, theta=list(theta),
               theta_is_identity=bool(theta == tuple(range(q))),
               n_permutations=len(perms), n_automorphisms=len(autos),
               automorphism_group=[list(a) for a in autos],
               n_scrambles=len(scrambles),
               exhaustive=True,
               theta_recomputed_from_modular_data=False,
               fusion_used_as_heldout=False)
    for key in ("modular_probability", "quantum_dimension", "intrinsic_distance"):
        vals = np.array([s[key] for _, s in scored])
        tv = theta_score[key]
        strictly_better = int(np.sum(vals < tv - 1e-12))
        ties = int(np.sum(np.abs(vals - tv) <= 1e-12))
        scr = np.array([score(p)[key] for p in scrambles]) if scrambles else np.array([])
        n_better = int(np.sum(scr < tv - 1e-12)) if scr.size else 0
        n_tied = int(np.sum(np.abs(scr - tv) <= 1e-12)) if scr.size else 0
        # A tie is a DEGENERACY of the observable, not a failure of the bridge:
        # e.g. SU(4)_2 has two orbits of equal quantum-dimension share, so the
        # qdim feature alone cannot separate them.  Kept distinct from "beaten".
        out[key] = dict(
            theta_discrepancy=float(tv),
            rank=strictly_better + 1,             # 1 = best
            n_tied_with_theta=ties,
            n_candidates=len(perms),
            is_optimal=bool(strictly_better == 0),
            best_discrepancy=float(vals.min()),
            worst_discrepancy=float(vals.max()),
            median_discrepancy=float(np.median(vals)),
            n_scrambles=len(scrambles),
            scramble_min=float(scr.min()) if scr.size else None,
            scramble_median=float(np.median(scr)) if scr.size else None,
            n_scrambles_strictly_better=n_better,
            n_scrambles_tied=n_tied,
            no_scramble_better=bool(n_better == 0),
            beats_every_scramble=bool(scr.size and n_better == 0 and n_tied == 0),
            observable_degenerate=bool(n_tied > 0),
            vacuous_no_scrambles=bool(scr.size == 0))
    return out


# --------------------------------------------------------------------------
# AG4A.4 -- bridge-free semantic distance for all 28 pairs
# --------------------------------------------------------------------------
def semantic_pair_distance(ra: dict, rb: dict) -> dict:
    """Bridge-free relational distance; invariant under semantic label permutation."""
    res = gromov_wasserstein(ra["d_intrinsic"], rb["d_intrinsic"],
                             ra["mu_orbit_size"], rb["mu_orbit_size"])
    uni = gromov_wasserstein(ra["d_intrinsic"], rb["d_intrinsic"],
                             ra["mu_uniform"], rb["mu_uniform"], refine_seeds=())
    qa = np.array(ra["orbit_qdim"]["orbit_qdim_share"])
    qb = np.array(rb["orbit_qdim"]["orbit_qdim_share"])
    return dict(
        D_sem_modular=res["gw"],
        D_sem_modular_uniform=uni["gw"],
        D_sem_qdim=_qdim_distance(qa, ra["mu_orbit_size"], qb, rb["mu_orbit_size"]),
        Q_a=len(ra["mu_orbit_size"]), Q_b=len(rb["mu_orbit_size"]),
        equal_sector_count=bool(len(ra["mu_orbit_size"]) == len(rb["mu_orbit_size"])),
        solver_status=res["solver_status"],
        n_vertices_enumerated=res["n_vertices_enumerated"],
        interior_beat_vertex=res["interior_beat_vertex"],
        padding_applied=False)


def _qdim_distance(qa, mua, qb, mub) -> float:
    """1-D Wasserstein between the weighted orbit quantum-dimension-share measures.

    Principled for unequal cardinality: the two measures live on the same real
    line of quantum-dimension shares, so no padding or size-matching is needed.
    """
    return D.wasserstein1_normalized(np.asarray(qa) * len(qa),
                                     np.asarray(qb) * len(qb))


# --------------------------------------------------------------------------
# AG4B.1 -- screening scale / shape split
# --------------------------------------------------------------------------
def screening_split(n: int, k: int) -> dict:
    """Split the frozen AG2 screening metric into SHAPE, SCALE and FULL.

    The underlying data is unchanged: ``G_scr = A_(N-1) / (N+K)``.
    """
    rep = SCR.screening_report(n, k)
    gram = np.array(rep["gram"])
    ev = D.spectrum(gram)
    trace = float(ev.sum())
    return dict(
        theory=rep["theory"], N=n, K=k, rank=rep["screening_rank"],
        denominator=rep["denominator"],
        full_spectrum=[float(x) for x in ev],
        shape_spectrum=[float(x) for x in ev / trace],
        scale_trace=trace,
        scale_per_generator=trace / len(ev),
        cartan_spectrum=rep["cartan_spectrum"])


def verify_K_enters_only_through_scale(n: int, ks) -> dict:
    """At fixed N, K must enter the simple-screening Gram only as an overall scale."""
    reps = [screening_split(n, k) for k in ks]
    base = np.array(reps[0]["shape_spectrum"])
    shape_dev = max(float(np.max(np.abs(np.array(r["shape_spectrum"]) - base)))
                    for r in reps)
    ratios = [r["scale_trace"] * (n + r["K"]) for r in reps]
    return dict(
        N=n, Ks=list(ks),
        max_shape_deviation=shape_dev,
        shape_is_K_independent=bool(shape_dev < 1e-12),
        trace_times_N_plus_K=[float(x) for x in ratios],
        scale_is_exactly_one_over_N_plus_K=bool(
            max(abs(r - ratios[0]) for r in ratios) < 1e-12))


def screening_pair_split(a: dict, b: dict) -> dict:
    fa, fb = np.array(a["full_spectrum"]), np.array(b["full_spectrum"])
    sa, sb = np.array(a["shape_spectrum"]), np.array(b["shape_spectrum"])
    return dict(
        SCREENING_FULL=D.wasserstein1_raw(fa, fb),
        SCREENING_SHAPE=D.wasserstein1_raw(sa, sb),
        SCREENING_SHAPE_intensive=D.wasserstein1_normalized(sa, sb),
        SCREENING_SCALE=abs(a["scale_trace"] - b["scale_trace"]),
        SCREENING_SCALE_per_generator=abs(a["scale_per_generator"]
                                          - b["scale_per_generator"]),
        rank_difference=a["rank"] - b["rank"])


# --------------------------------------------------------------------------
# AG4B.2 -- scale-free contraction statistic
# --------------------------------------------------------------------------
def percentile_ranks(values) -> np.ndarray:
    """0 = closest, 1 = farthest; average ranks for ties."""
    v = np.asarray(values, dtype=float)
    n = len(v)
    order = np.argsort(v, kind="mergesort")
    ranks = np.empty(n)
    ranks[order] = np.arange(n)
    for val in np.unique(v):                  # average ties
        m = v == val
        if m.sum() > 1:
            ranks[m] = ranks[m].mean()
    return ranks / (n - 1) if n > 1 else np.zeros(n)


def contraction_ranks(local_values, semantic_values) -> dict:
    r_local = percentile_ranks(local_values)
    r_sem = percentile_ranks(semantic_values)
    return dict(R_local=r_local, R_sem=r_sem, C_rank=r_local - r_sem)
