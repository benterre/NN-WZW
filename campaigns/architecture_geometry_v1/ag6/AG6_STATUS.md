# AG6 — Status: finite-level information in higher connected moments

**Question.** Does finite-level information survive in higher connected moments of
the current prior even though covariance and PTK geometry are level-blind?

**Answer: yes, exactly and analytically, from third order onward.**

| Gate | Verdict |
|---|---|
| AG6A | **`THIRD_ORDER_LEVEL_SIGNAL_CERTIFIED`** |
| AG6B | **`FOURTH_ORDER_ADDS_NO_INFORMATION`** |
| AG6C | **`FULL_PRIOR_LAW_SIGNAL_WEAK`** |

All nine controls PASS. No stop condition fired. No training, no semantic target.

---

## The exact third-current tensor

    T3[a,b,c; z1,z2,z3] = (i K / 2) f^{abc} A_12 A_23 A_31 ,   A_mn = 1/(z_m - z_n)

* **`f^{abc}` only** — the symmetric `d^{abc}` is absent. This was derived, not
  assumed. The propagator is antisymmetric, so the two cyclic contraction orders
  carry opposite probe signs and the colour traces enter as a **commutator**. Had
  the probe factor been symmetric the same construction would have produced the
  anticommutator and hence `d^{abc}`, with `c(N) = 2(N^2-4)/N` instead of `2N`.
* **reality** — pure imaginary times a real structure constant, in the Hermitian
  generator convention.
* **K-dependence** — linear in `K`; `K^{-1/2}` after `J -> J/sqrt(K)`.
* **probe factor** — `A_12 A_23 A_31`, common to every theory.

Cross-check against the frozen affine certificate: its OPE
`J_A J_B ~ K tr(AB)/(z-w)^2 + J_[A,B]/(z-w)` carries the **commutator**, which is
exactly the structure the third-order calculation produces. The conventions agree;
`THIRD_ORDER_CONVENTION_MISMATCH` does **not** apply.

Monte Carlo converges to the exact tensor: relative max deviation `0.028`
(SU(2)_3) and `0.033` (SU(3)_2) at 300k draws.

## Scaling, invariant, and duality

Channel scaling is proven from the construction — cumulants are additive over the
`K` independent channels, so `cum_n(J_hat) = K^{1-n/2} cum_n(X)` — and verified
exactly: `||T3_hat|| K^{1/2}` and `I4_tilde K^2` are constant to `<1e-9` across
every available `K` at fixed `N`.

Whitening is exact with **no cutoff**: the covariance factorises as
`C = (K/2) I (x) H`, and the adjoint block `(K/2) I` is strictly positive, so the
retained rank is the full `N^2-1` and no pseudo-inverse is needed. The probe block
is common to the atlas and divided out.

    c(N) = 2 sum (f^{abc})^2 / (N^2-1) = 2N ,      I3_tilde = 2N / K

`c(N) = 2N` **confirmed** for N = 2..6, with `sum f^{abc}f^{abc} = N(N^2-1)` exact
to `1.4e-14` in the implemented generator convention.

### Dual-pair ratios — all five exact

| edge | predicted `N^2/K^2` | measured | match |
|---|---|---|---|
| SU(2)_3 \| SU(3)_2 | 0.444444 | 0.444444 | ✓ |
| SU(2)_4 \| SU(4)_2 | 0.250000 | 0.250000 | ✓ |
| SU(2)_5 \| SU(5)_2 | 0.160000 | 0.160000 | ✓ |
| SU(2)_6 \| SU(6)_2 | 0.111111 | 0.111111 | ✓ |
| SU(3)_4 \| SU(4)_3 | 0.562500 | 0.562500 | ✓ |

This is the central AG6 result: the normalised covariance is intensive-universal
and the PTK is `2 C_raw`, yet the **third connected moment carries an exact
`N/K` fingerprint** that separates every certified level-rank partner.

## Fourth order — level-sensitive but not independent

`Q4` is spanned exactly by the SU(N) invariant basis (residual `<5e-15` for every
theory), containing `delta delta`, `dd` and `ff` structures. The basis is
linearly dependent (Jacobi; and every `d` term vanishes for su(2), leaving 6 basis
elements of rank 3 instead of 9 of rank 5–6), so coefficients are reported with
their degeneracies rather than as a unique decomposition.

The scalar invariant obeys

    I4_tilde = C4_probe * N^2 / K^2 ,    I4_tilde = (3/64) I3_tilde^2

with `I4/I3^2 = 0.046875` **identical for all ten theories**. The `N^2/K^2` law is
probe-independent: on a deliberately asymmetric probe configuration the constant
changes (`3/16 -> 0.1023`) while `I4_tilde K^2/N^2` stays exactly constant.

So fourth order is level-sensitive but is an **exact deterministic function of
third order** — it adds no information at the scalar-invariant level. The
qualification worth keeping: the fourth-cumulant **tensor** contains `dd`
structures that are entirely absent at third order and that vanish identically for
su(2). Structure and scalar summary differ, and only the scalar summary is
redundant.

*Recorded correction:* an earlier verdict tested whether `I4/I3` varies across the
atlas and concluded that fourth order adds information. That is the wrong test —
the question is whether `I4` is a deterministic **function** of `I3`, and it is.

## AG6C — full prior law

Projected, whitened, 6-real-dimensional laws; exact analytic whitening; all
protocol choices frozen before any pairwise outcome was inspected.

Against the same-theory two-seed null (`MMD^2` null max `9.4e-5`), **22 of 45**
pairs separate on `MMD^2` and **9 of 45** on sliced Wasserstein — a real but
modest effect, hence `FULL_PRIOR_LAW_SIGNAL_WEAK`. Negative unbiased `MMD^2`
estimates are retained and reported, never clipped. The full Fourier grid and all
four bandwidths are reported, not the best one.

This weakness is expected and does not contradict AG6A: a 6-dimensional projection
of the full prior retains only a small part of an `O(K^{-1/2})` non-Gaussian
correction, whereas the AG6A invariant is exact and computed on the full tensor.
A positive AG6A never required AG6C to be dramatic.

### Gaussian null (C5)

Every theory's whitened projected law is decisively non-Gaussian, and the level
dependence matches the **analytically derived** powers — no exponent was fitted:

| N | K → K' | `C3` measured | `C3` analytic `sqrt(K'/K)` | `C4` measured | `C4` analytic `K'/K` |
|---|---|---|---|---|---|
| 2 | 3 → 4 | 1.222 | 1.155 | 1.334 | 1.333 |
| 2 | 3 → 5 | 1.397 | 1.291 | 1.704 | 1.667 |
| 2 | 3 → 6 | 1.434 | 1.414 | 2.362 | 2.000 |
| 3 | 2 → 4 | 1.303 | 1.414 | 2.204 | 2.000 |
| 4 | 2 → 3 | 1.143 | 1.225 | 1.536 | 1.500 |

Max relative error `0.082` (`C3`) and `0.181` (`C4`), consistent with Monte-Carlo
error on a cumulant norm at 40000 draws.

*Estimator note.* Squared tensor norms are estimated by **split sample**
(`<C_A, C_B>` over independent halves), which is unbiased. The naive plug-in
estimator carries a noise floor comparable to the signal and compresses every
ratio toward 1 — it gave `1.240` where the split-sample estimator gives `1.434`
against an analytic `1.414`. Estimator bias was not allowed to masquerade as
physics.

## Pairwise atlas — dual pairs are not extremal, and were not expected to be

| statistic | dual mean | control mean |
|---|---|---|
| `I3` difference | 3.073 | 2.080 |
| `I4` difference | 0.816 | 0.592 |
| `MMD^2` (bw 1.0) | 9.0e-5 | 1.2e-4 |
| sliced Wasserstein | 0.0156 | 0.0172 |
| characteristic function | 0.0081 | 0.0098 |

Dual pairs sit *inside* the control range on every full-law metric. The AG6 claim
is not that duals are nearest or farthest; it is that the third moment contains
finite-level information that covariance and PTK discarded — and it does, exactly.

## Controls

| control | result |
|---|---|
| second-order null | PASS — max intensive covariance distance `<1e-10` (frozen AG1 reproduced) |
| PTK null | PASS — `Theta = 2 C_raw` to `0.0` (frozen AG3, recomputed analytically) |
| same-direction odd moment | PASS — `T3(u,u,u) < 1e-12`, mixed `> 1e-9` |
| basis invariance | PASS — invariant norm unchanged under random adjoint rotations |
| generator normalization | PASS — raw tensor changes, `f -> s f` analytic law recovered |
| channel scaling | PASS — exact `K^{-1/2}` and `K^{-1}` |
| exact vs Monte Carlo | PASS — all four checks `<0.06` |
| no semantic leakage | PASS — AST check over imports and call names |
| frozen artifacts | PASS — AG0–AG5, ML0/ML1 and RealData hashes/verdicts unchanged |

*Recorded correction:* the leakage control initially FAILED because a word-based
scan matched the phrase "no semantic target" in this runner's own docstring. It is
now an AST check over actual imports and call names.

## Artifacts

`AG6_SPEC.md`, `third_current_tensor.json`, `third_order_invariants.csv`,
`fourth_order_invariants.csv`, `prior_law_metrics.csv`,
`pairwise_higher_order_atlas.csv`, `controls.json`, `SUMMARY.json`, and plots
`higher_order_invariants.png`, `prior_law_heatmaps.png`,
`non_gaussianity_vs_K.png`.

Runner: `scripts/run_architecture_geometry_ag6.py`.
