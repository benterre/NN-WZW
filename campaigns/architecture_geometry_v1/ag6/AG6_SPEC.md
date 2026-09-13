# AG6 — Specification: connected higher moments of the current prior

**Question.** Does finite-level information survive in higher connected moments of
the current prior even though covariance and PTK geometry are level-blind?

Prior-distribution geometry only. No training, no semantic target, no
architecture metric chosen after seeing results. AG0–AG5 and ML0/ML1 are
read-only; AG6 writes only inside `ag6/`.

## AG6.0 — Frozen conventions

| Convention | Frozen value |
|---|---|
| Architecture | certified chiral bilinear readout (below) |
| Generators | `tr(T^a T^b) = delta^{ab}/2` (certified `su_generators`) |
| Normalised current | `J_hat = J / sqrt(K)` |
| Probe configuration | `z_m = exp(2 pi i m / 4)`, m = 0..3 (4 distinct points) |
| Propagator | `A_mn = 1/(z_m - z_n)`, `A_mm = 0` (normal ordering) |
| Atlas | 10 theories; 5 certified level-rank edges |

The implemented architecture, taken from the certified affine-current runner
rather than reconstructed:

    J_M(z) = sum_{r=1}^K : chi_{r,i}(z) M^i_j psi^j_r(z) : ,
    <psi^j_r(z) chi_{s,i}(w)> = delta_{rs} delta^j_i / (z - w)

certified against `J_A(z) J_B(w) ~ K tr(AB)/(z-w)^2 + J_[A,B](w)/(z-w)`.

**Predeclared scaling hypothesis.** Cumulants are additive over the `K`
independent channels, so for independent channel contributions `X_r`

    cum_n(J_hat_1,...,J_hat_n) = K^{1-n/2} cum_n(X_1,...,X_n)

giving `K^0`, `K^{-1/2}`, `K^{-1}` at `n = 2, 3, 4`. This is proven from the
implemented construction, not assumed, and the N-dependent prefactor is *not*
pre-assumed.

## AG6A — Exact connected three-current tensor

Connected cumulants of chiral bilinears are the sum over the `(n-1)!` cyclic
contraction orders. For `n = 3` the two orders carry **opposite** probe signs,
because `A` is antisymmetric, so the colour traces enter as a **commutator**:

    T3[a,b,c; z1,z2,z3] = (i K / 2) f^{abc} A_12 A_23 A_31

* **reality** — pure imaginary times a real structure constant, in the Hermitian
  generator convention;
* **K-dependence** — linear in `K`, hence `K^{-1/2}` after `J -> J/sqrt(K)`;
* **Lie structure** — `f^{abc}` **only**; the symmetric `d^{abc}` is absent. This
  is derived, not assumed: a *symmetric* probe factor would have produced the
  anticommutator and hence `d^{abc}`;
* **probe factor** — `A_12 A_23 A_31`.

Cross-checked against the affine certificate: the certified OPE carries the
commutator `[A,B]`, consistent with the `f^{abc}` third-order result.

**A3.** Because `f^{abc}` is antisymmetric, `T3(u,u,u) = 0` identically. The full
mixed tensor and independent random directions `u,v,w` are used; directions are
sampled independently of every current draw and independently of each other.

**A4 — exact whitening.** The covariance factorises as `C = (K/2) I_{N^2-1} (x) H`,
so whitening factorises. The **adjoint block `(K/2) I` is strictly positive with
no regulator**, so there is no pseudo-inverse, no eigenvalue cutoff and no
theory-dependent choice; retained rank is `N^2-1`. The probe block is common to
every theory and is divided out as `C_probe`.

**A5.** `I3 = ||T3_white||_F^2 / dim(g) = C_probe * c(N) / K` with

    c(N) = 2 sum_{abc} (f^{abc})^2 / (N^2-1) = 2N ,   I3_tilde = 2N / K .

`c(N) = 2N` is **confirmed** — and it holds precisely *because* `f` appears: had
the structure been `d`, the same construction would give `2(N^2-4)/N`.

**A6.** `sum f^{abc} f^{abc} = N(N^2-1)` verified exactly for N = 2..6 in the
implemented generator convention (`sum d^{abc} d^{abc} = (N^2-1)(N^2-4)/N` is
recorded alongside).

**A7.** `I3_tilde(N,K) / I3_tilde(K,N) = N^2 / K^2`.

## AG6B — Fourth connected cumulant

`Q4` is built from the exact cyclic formula, so covariance pairings are never
present rather than being subtracted numerically; the Monte-Carlo cross-check
does subtract all three pairings explicitly.

Invariant decomposition onto `{delta delta, dd, ff}` structures. The basis is
linearly **dependent** (Jacobi relates the three `ff` terms; every `d` term
vanishes for su(2)), so coefficients are not unique — the fit residual and the
detected degeneracies are reported rather than a fictitious unique answer.

Squared tensor norms estimated from Monte Carlo use a **split-sample** estimator
`<C_A, C_B>` over independent halves, which is unbiased and has no noise floor.

## AG6C — Full prior-law confirmation

Fixed-dimensional basis-invariant observable, no zero-padding of adjoint spaces:
three independent unit adjoint directions in each theory's **own** adjoint sphere,
evaluated at a frozen non-degenerate probe configuration, realified to 6 real
dimensions. One full prior draw is one statistical replicate; probe positions
within a draw are not replicates.

Whitening uses the **exact analytic** projected covariance, never an empirical
covariance from the test sample.

All predeclared before any pairwise outcome was inspected: Fourier radii
{0.5, 1, 1.5, 2, 3} × 16 directions; MMD bandwidths {0.5, 1, 2, 4} in standardized
units; 64 sliced-Wasserstein directions with a seed **independent** of the
observable directions; 20000 draws × 2 independent seeds.

MMD uses the unbiased U-statistic; **negative estimates are retained and
reported**, never clipped. The null is the same-theory two-seed distance.

**C5.** Each theory's whitened projected law is compared against its matched
Gaussian, and the level dependence is compared against the **analytically derived**
powers `K^{-1/2}` and `K^{-1}`. No exponent is fitted.

## Gate outcomes

AG6A: `THIRD_ORDER_LEVEL_SIGNAL_CERTIFIED` / `THIRD_ORDER_SIGNAL_COLLAPSES` /
`THIRD_ORDER_CONVENTION_MISMATCH` / `THIRD_ORDER_NUMERICALLY_UNRESOLVED`.
AG6B: `FOURTH_ORDER_LEVEL_SIGNAL_CERTIFIED` / `FOURTH_ORDER_ADDS_NO_INFORMATION` /
`FOURTH_ORDER_NUMERICALLY_UNRESOLVED`.
AG6C: `FULL_PRIOR_LAWS_DISTINGUISH_LEVEL` / `FULL_PRIOR_LAW_SIGNAL_WEAK` /
`FULL_PRIOR_LAWS_UNRESOLVED`. Independent.

## Controls

1. second-order null; 2. PTK null; 3. same-direction odd-moment; 4. basis
invariance; 5. generator normalization; 6. channel scaling; 7. exact-vs-MC;
8. no semantic leakage (AST-based, over imports and call names); 9. frozen-artifact
hashes.

## Stop conditions

Stop if the mixed three-current tensor vanishes; if whitening needs an arbitrary
theory-dependent choice; if the analytic conventions disagree with the frozen
affine certificate; if higher moments require changing the architecture or prior;
or if a comparison cannot be made invariantly across unequal current dimensions.
None fired.
