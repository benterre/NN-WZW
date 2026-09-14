# Primary-Level Diagnostic — the ML2 gate

**Purpose.** ML1 halted at ML1B because the semantic quotient collapses the
architecture-induced kernel to a constant. Before deciding on ML2 this asks the
prior question: at the **primary** level, where `K_primary` has full rank `N-1`,
do dual sides differ measurably in learning complexity at all?

**Outcome: no — not in any way attributable to duality. ML2 should not run.**

Exploratory and descriptive. No campaign verdict is issued here, and nothing in
AG0–AG5 or ML1 is modified.

---

## Why this needs intensive measures

There is **no bridge at the primary level**. The certified `Theta` is an
orbit-level bijection; dual partners have different numbers of primaries and
different RKHS dimensions:

| pair | left | right |
|---|---|---|
| SU(2)_3 ↔ SU(3)_2 | 4 primaries, rank 1 | 6 primaries, rank 2 |
| SU(2)_4 ↔ SU(4)_2 | 5, rank 1 | 10, rank 3 |
| SU(2)_5 ↔ SU(5)_2 | 6, rank 1 | 15, rank 4 |
| SU(3)_4 ↔ SU(4)_3 | 15, rank 2 | 20, rank 3 |
| SU(2)_6 ↔ SU(6)_2 | 7, rank 1 | 21, rank 5 |

So no paired like-for-like comparison exists, and any raw difference is
confounded with domain size. The diagnostic uses dimension-free measures on two
canonical bridge-free targets defined on each theory's own primaries: the
**conformal weight** `h_lambda` and the **quantum dimension** `d_lambda`.

Kernel ridge uses a **centered target with an unpenalised intercept**: a linear
kernel's RKHS contains no constant function, so without this the predictor is
forced through the origin and every score measures the offset rather than the
geometry.

## Result 1 — the quantum dimension is *exactly* unlearnable

Alignment and RKHS norm are **identically zero** for all ten theories. This is
not numerical: it is the ML1B orbit-mean identity reappearing one level up.

For any `f` constant on simple-current orbits,

    sum_lambda f_lambda q_lambda = sum_orbits f_o |o| qbar_o
                                 = qbar sum_o f_o |o|          (qbar_o = qbar, ML1B)
                                 = qbar sum_lambda f_lambda ,

hence `sum_lambda (f - fbar) q_lambda = 0` exactly.

Verified against 50 random `J`-invariant functions per theory: max residual
`8.0e-15`.

> **General obstruction.** *Every* simple-current-invariant target is exactly
> orthogonal to the linear-in-charge RKHS. Fusion multiplicities, quantum
> dimensions and every orbit-level semantic observable are `J`-invariant by
> construction, so they all lie in the kernel-blind subspace.

This is the single mechanism behind both failures — the quotient collapse in
ML1B and the zero alignment here. It is a structural identity, not an empirical
null.

*Recorded correction:* an initial reading attributed this to the centered charge
being `J`-**anti**-invariant. That holds only for SU(2); for `N >= 3` the charge
is not anti-invariant (deviation 0.63 for SU(3)_2, 2.55 for SU(6)_2) and the
orbit-mean identity above is the correct general mechanism.

## Result 2 — the conformal weight is partly learnable, but only through rank

`h_lambda = 1/2 |q|^2 + Q.q` is quadratic in the charge; only its linear part lies
in the RKHS, so alignment is non-zero (0.20–0.35) and differs between theories.

Relative MAE at 50% training fraction, ordered by RKHS rank:

| theory | N | rank | primaries | rel MAE @ f=0.5 |
|---|---|---|---|---|
| SU(2)_6 | 2 | 1 | 7 | 1.09 |
| SU(3)_4 | 3 | 2 | 15 | 0.98 |
| SU(4)_3 | 4 | 3 | 20 | 0.85 |
| SU(6)_2 | 6 | 5 | 21 | 0.73 |

Monotone. Across all ten theories, Spearman correlation of relative MAE with
RKHS rank is **−0.85**, and with primary count **−0.93**. A relative MAE at or
above 1.0 means the kernel predictor is no better than predicting the mean, which
is where every rank-1 (SU(2)) theory sits.

**Primary-level learning complexity is a function of `N` — through the RKHS
dimension `N-1` and the domain size — not of duality or local excursion.**

## Result 3 — dual pairs are not exceptional

`Delta_learn` = mean `|rel_MAE_A - rel_MAE_B|` over training fractions
{0.3, 0.5, 0.7, 0.9}.

**Fixed-budget B12 block** (all `2NK = 24`):

| edge | | Delta_learn |
|---|---|---|
| SU(2)_6 \| SU(6)_2 | **DUAL** | 0.3783 |
| SU(6)_2 \| SU(3)_4 | control | 0.2739 |
| SU(2)_6 \| SU(4)_3 | control | 0.2317 |
| SU(6)_2 \| SU(4)_3 | control | 0.1467 |
| SU(3)_4 \| SU(4)_3 | **DUAL** | 0.1273 |
| SU(2)_6 \| SU(3)_4 | control | 0.1044 |

The two dual edges **bracket** the controls rather than separating from them.

**All 45 pairs over the ten theories.** Dual `Delta_learn` values are
`0.365, 0.290, 0.193, 0.131, 0.010`, ranking **10th, 17th, 25th, 33rd and 45th of
45** — spread across the whole distribution, against a control range of
`0.018–0.584`.

**Matched on `|rank difference|`, which is the actual driver:**

| `|Δrank|` | n | dual mean | control mean |
|---|---|---|---|
| 0 | 8 | — | 0.1492 |
| 1 | 15 | 0.0702 | 0.1877 |
| 2 | 12 | 0.1930 | 0.2580 |
| 3 | 6 | 0.2903 | 0.3696 |
| 4 | 4 | 0.3653 | 0.4955 |

At matched rank difference the dual mean is **below** the control mean in every
stratum. If anything, dual partners are slightly *more* similar in learning
behaviour than non-dual pairs separated by the same rank gap — the opposite of an
architecture-induced learning asymmetry.

## Conclusion for ML2

Both levels are now closed, for one shared reason:

* **quotient level** — the kernel collapses to a constant; dual sides differ by a
  single scalar absorbed by the regularization path;
* **primary level** — the kernel is non-degenerate and dual sides do differ, but
  the difference is entirely explained by RKHS rank and domain size, dual pairs
  are not exceptional among all 45 pairs, and at matched rank difference they are
  slightly *more* similar than controls;
* **both** — every simple-current-invariant target, which is every semantic
  observable, is exactly orthogonal to the linear-in-charge RKHS.

**ML2 as specified should not run.** Its premise was a demonstrated
architecture-dependent learning effect; there is none to build on, and the
obstruction is structural rather than a matter of model capacity or tuning.

## Artifacts

Runner: `scripts/run_primary_level_diagnostic.py`. This note. No campaign verdict
files are written, and no frozen artifact is touched.
