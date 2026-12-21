"""Semantic alignment: automorphisms, distortion, calibration complexity, gauge.

Two levels of description appear throughout, and keeping them apart is the
single most important invariant in this package.

**Alignment classes** live in ``S_Q / Aut(M_R)``.  Every *exact* tensor-level
quantity -- distortion, disagreement sets, m*, the m_eps phase diagram,
calibration survivors -- is constant on a class, so quotienting is correct and
is what makes the combinatorics finite and cheap.

**Concrete permutations** are what a *learned* transport actually consumes.
See the warning on :func:`canonical_class` and the module note in
``models.py``: an imperfect learned teacher need not be Aut(M)-invariant, so
two Aut-equivalent permutations can give different students even though their
exact tensor action is identical up to semantic automorphism.  Learned caches
must therefore be keyed by the concrete permutation, never by its class.
"""
from __future__ import annotations

import itertools
import math
import random
from fractions import Fraction

import numpy as np

# --------------------------------------------------------------------------
# permutation algebra
# --------------------------------------------------------------------------

def compose(p, q):
    """``p o q``: apply ``q`` first."""
    return tuple(p[q[i]] for i in range(len(q)))


def invert(p):
    return tuple(p.index(i) for i in range(len(p)))


def identity(q: int):
    return tuple(range(q))


def act(triple, perm):
    return (perm[triple[0]], perm[triple[1]], perm[triple[2]])


def canonical_class(perm, aut_right):
    """The class of ``perm`` in ``S_Q / Aut(M_R)``, as its smallest member.

    WARNING -- exact quantities only.  Aut-equivalent permutations have
    identical exact tensor action up to semantic automorphism, but an imperfect
    learned teacher need not be Aut(M)-invariant, so its transported
    pseudo-labels differ between representatives.  Never key a learned
    transport or student cache by this value; key it by the concrete
    permutation.  See ``models.py`` and
    ``tests/level_rank/test_concrete_permutation_semantics.py``.
    """
    return min(compose(s, perm) for s in aut_right)


# --------------------------------------------------------------------------
# automorphisms and the alignment hypothesis space
# --------------------------------------------------------------------------

def automorphisms(tensor: np.ndarray) -> list[tuple[int, ...]]:
    """``{sigma : M(sigma a, sigma b, sigma c) = M(a,b,c)}`` by exact enumeration."""
    q = tensor.shape[0]
    return [p for p in itertools.permutations(range(q))
            if np.array_equal(tensor[np.ix_(p, p, p)], tensor)]


def group_generators(group, q):
    """A small generating set, independently re-closed and compared with the
    enumerated group as a set.  The returned group is never trusted."""
    ident = identity(q)
    gens: list[tuple[int, ...]] = []
    for g in sorted(group):
        if g == ident or g in _span(gens, q):
            continue
        gens.append(g)
        if len(_span(gens, q)) == len(group):
            break
    return gens, _span(gens, q) == set(group)


def _span(gens, q):
    ident = identity(q)
    span = {ident}
    frontier = [ident]
    while frontier:
        x = frontier.pop()
        for h in gens:
            y = compose(h, x)
            if y not in span:
                span.add(y)
                frontier.append(y)
    return span


def alignment_entropy(n_classes: int) -> float:
    """``log2`` of a finite count of alignment classes.

    Not mutual information and not bits transmitted per observation; nothing in
    this package treats it as either.
    """
    return math.log2(n_classes)


# --------------------------------------------------------------------------
# distortion
# --------------------------------------------------------------------------

def distortion(m_left, m_right, perm):
    """Exact ``d0``/``d1``/``d2^2`` and the disagreement mask for one alignment."""
    q = m_left.shape[0]
    n = q ** 3
    diff = (m_left - m_right[np.ix_(perm, perm, perm)]).reshape(-1)
    return {
        "d0": Fraction(int((diff != 0).sum()), n),
        "d1": Fraction(int(np.abs(diff).sum()), n),
        "d2sq": Fraction(int((diff * diff).sum()), n),
        "mask": (diff != 0),
    }


def analyse(m_left, m_right):
    """Full exact alignment structure of one (possibly relabelled) tensor pair.

    Computed from scratch every time, so it is equally valid on gauge-relabelled
    tensors as on the canonical ones.
    """
    q = m_left.shape[0]
    aut_left = automorphisms(m_left)
    aut_right = automorphisms(m_right)
    keys = sorted({canonical_class(p, aut_right)
                   for p in itertools.permutations(range(q))})
    classes = {k: distortion(m_left, m_right, k) for k in keys}
    wrong = sorted((k for k in keys if classes[k]["d1"] != 0),
                   key=lambda k: (classes[k]["d1"], classes[k]["d0"], k))
    disagreements = (np.array([classes[k]["mask"] for k in wrong], bool)
                     if wrong else np.zeros((0, q ** 3), bool))
    greedy = greedy_cover(disagreements) if wrong else []
    m_star, cal, rejected = min_hitting_set(disagreements, greedy)
    return {
        "Q": q, "aut_left": aut_left, "aut_right": aut_right,
        "keys": keys, "classes": classes, "wrong": wrong,
        "n_classes": len(keys), "H_align": alignment_entropy(len(keys)),
        "disagreements": disagreements, "greedy": greedy,
        "m_star": m_star, "calibration_set": cal, "rejected_sizes": rejected,
    }


# --------------------------------------------------------------------------
# exact alignment-identification complexity
# --------------------------------------------------------------------------

def greedy_cover(disagreements: np.ndarray) -> list[int]:
    """Greedy calibration: repeatedly take the triple ruling out the most
    surviving wrong classes."""
    n, _ = disagreements.shape
    remaining = np.ones(n, bool)
    cols: list[int] = []
    while remaining.any():
        counts = disagreements[remaining].sum(0)
        j = int(np.argmax(counts))
        if counts[j] == 0:
            raise RuntimeError("disagreement sets do not cover")
        cols.append(j)
        remaining = remaining & ~disagreements[:, j]
    return cols


def min_hitting_set(disagreements: np.ndarray, witness: list[int]):
    """Exact minimum hitting set: ``m*``.

    ``witness`` is any valid cover.  Every strictly smaller size is enumerated
    exhaustively and rejected, so the returned value is certified rather than a
    mere upper bound.  The enumeration at ``m*-1`` *is* the impossibility proof.
    """
    n, t = disagreements.shape
    rejected: dict[int, int] = {}
    if n == 0:
        return 0, [], rejected
    upper = len(witness)
    for m in range(1, upper):
        if m == 1:
            hit = disagreements.all(0)
            if hit.any():
                return 1, [int(np.argmax(hit))], rejected
            rejected[1] = t
        elif m == 2:
            for i in range(t):
                rest = ~disagreements[:, i]
                if not rest.any():
                    return 1, [i], rejected
                ok = disagreements[rest].all(0)
                if ok.any():
                    return 2, [i, int(np.argmax(ok))], rejected
            rejected[2] = t * (t - 1) // 2
        elif m == 3:
            for i in range(t):
                r1 = ~disagreements[:, i]
                if not r1.any():
                    return 1, [i], rejected
                s1 = disagreements[r1]
                for j in range(i + 1, t):
                    r2 = ~s1[:, j]
                    if not r2.any():
                        return 2, [i, j], rejected
                    ok = s1[r2].all(0)
                    if ok.any():
                        return 3, [i, j, int(np.argmax(ok))], rejected
            rejected[3] = math.comb(t, 3)
        else:
            raise RuntimeError(f"witness of size {upper} exceeds the exhaustive cap")
    return upper, list(witness), rejected


def epsilon_phase_diagram(info, triples):
    """``m_eps`` as an exact piecewise-constant function of the tolerance.

    ``m_eps`` can change only when ``eps`` crosses a distinct wrong-class ``d1``
    value, so those values are exactly the breakpoints.  No preselected grid.
    """
    classes, wrong, dis = info["classes"], info["wrong"], info["disagreements"]
    levels = sorted({classes[k]["d1"] for k in wrong})
    rows = []
    for i, lower in enumerate([Fraction(0)] + levels):
        upper = levels[i] if i < len(levels) else None
        if upper is None:
            rows.append({"eps_lower": lower, "eps_upper": None, "m_eps": 0,
                         "calibration_set": [], "worst_surviving_d1": Fraction(0)})
            continue
        keep = [j for j, k in enumerate(wrong) if classes[k]["d1"] >= upper]
        sub = dis[keep]
        witness = greedy_cover(sub) if len(keep) else []
        m, cols, _ = min_hitting_set(sub, witness)
        alive = [k for k in info["keys"] if not any(classes[k]["mask"][c] for c in cols)]
        rows.append({
            "eps_lower": lower, "eps_upper": upper, "m_eps": m,
            "calibration_set": [triples[c] for c in cols],
            "n_surviving_classes": len(alive),
            "worst_surviving_d1": max((classes[k]["d1"] for k in alive), default=Fraction(0)),
        })
    return rows


# --------------------------------------------------------------------------
# target-side calibration
# --------------------------------------------------------------------------

class CalibrationOracle:
    """The only channel through which a generic method may read target-side
    semantic values.  Every read is logged and the declared budget is enforced,
    so target-label leakage is a raised exception rather than a silent bug."""

    def __init__(self, m_left_target, budget: int):
        self._m = m_left_target
        self.budget = budget
        self.reads: list[tuple[int, int, int]] = []

    def observe(self, triple):
        if len(self.reads) >= self.budget:
            raise RuntimeError("calibration budget exceeded")
        self.reads.append(triple)
        return int(self._m[triple])


def survivors(oracle, m_right, keys, triples):
    """Alignment classes still consistent with the observed target values."""
    alive = list(keys)
    for t in triples:
        value = oracle.observe(t)
        alive = [k for k in alive if int(m_right[act(t, k)]) == value]
    return alive


def pick_survivor(alive):
    """Deterministic choice among surviving classes: the lexicographically
    smallest class key.  Never inspects an error, so no target evaluation label
    can enter the alignment decision."""
    return min(alive)


def random_calibration_curve(info, triples, m, rng, exact_limit=400_000,
                             mc_samples=20_000, report_eps=(0.05, 0.10, 0.20, 0.30)):
    """Random-calibration statistics at budget ``m``.

    Enumerates every subset exactly when that is affordable, otherwise uses
    deterministic Monte Carlo and reports a 95% interval; the mode is recorded.
    """
    classes, keys = info["classes"], info["keys"]
    index = {t_: i for i, t_ in enumerate(triples)}
    total_subsets = int(math.comb(len(triples), m))
    exact = total_subsets <= exact_limit
    it = (itertools.combinations(triples, m) if exact
          else (tuple(rng.sample(triples, m)) for _ in range(mc_samples)))
    total = total_subsets if exact else mc_samples
    identified, survivor_counts, worst = 0, [], []
    hits = {e: 0 for e in report_eps}
    for combo in it:
        cols = [index[t_] for t_ in combo]
        alive = [k for k in keys if not any(classes[k]["mask"][c] for c in cols)]
        survivor_counts.append(len(alive))
        if len(alive) == 1:
            identified += 1
        w = max(float(classes[k]["d1"]) for k in alive)
        worst.append(w)
        for e in report_eps:
            if w <= e:
                hits[e] += 1
    p = identified / total
    half = 0.0 if exact else 1.96 * math.sqrt(max(p * (1 - p), 0.0) / total)
    return {
        "m": m, "mode": "exact" if exact else "monte_carlo", "samples": total,
        "p_exact_alignment": p,
        "p_exact_ci95_lo": max(0.0, p - half), "p_exact_ci95_hi": min(1.0, p + half),
        "mean_surviving_classes": float(np.mean(survivor_counts)),
        "median_surviving_classes": float(np.median(survivor_counts)),
        "expected_worst_surviving_d1": float(np.mean(worst)),
        **{f"p_worst_d1_le_{e}": hits[e] / total for e in report_eps},
    }


# --------------------------------------------------------------------------
# semantic gauge
# --------------------------------------------------------------------------

def relabel(tensor: np.ndarray, sigma) -> np.ndarray:
    """``M^sigma(a,b,c) = M(sigma^-1 a, sigma^-1 b, sigma^-1 c)``."""
    inv = invert(sigma)
    return tensor[np.ix_(inv, inv, inv)]


def theta_gauged(theta, sigma_left, sigma_right):
    """``Theta^sigma = sigma_R Theta sigma_L^-1``."""
    return compose(sigma_right, compose(theta, invert(sigma_left)))


def verify_gauge_covariance(m_left, m_right, theta, sigma_left, sigma_right):
    """Check the covariance formula *and* the intertwining property separately,
    on every tensor entry.  Returns ``(formula_ok, intertwines_ok, theta_sigma)``."""
    th = theta_gauged(theta, sigma_left, sigma_right)
    formula_ok = th == compose(sigma_right, compose(theta, invert(sigma_left)))
    ml = relabel(m_left, sigma_left)
    mr = relabel(m_right, sigma_right)
    intertwines = bool(np.array_equal(ml, mr[np.ix_(th, th, th)]))
    return formula_ok, intertwines, th


def gauge_ensemble(q: int, seed: int, n_sampled: int = 200, full_enum_limit: int = 1296):
    """Deterministic ``(sigma_L, sigma_R)`` ensemble.

    Full enumeration when the gauge group is small enough (Q <= 3), otherwise a
    deterministic sample.  The canonical labelling is never preferentially
    included; when the ensemble is exhaustive it appears as one ordinary member.
    """
    perms = list(itertools.permutations(range(q)))
    universe = len(perms) ** 2
    if universe <= full_enum_limit:
        return [(a, b) for a in perms for b in perms], "full_enumeration", universe
    rng = random.Random(seed)
    trials = [(perms[rng.randrange(len(perms))], perms[rng.randrange(len(perms))])
              for _ in range(n_sampled)]
    return trials, "deterministic_random_sample", universe
