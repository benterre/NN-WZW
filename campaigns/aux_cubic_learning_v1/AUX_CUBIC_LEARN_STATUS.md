# AUX-CUBIC-LEARN — auxiliary finite-prior benchmark

> **NOT WZW-PHYSICAL.** P0 established that the sampler used here carries the
> opposite affine double-pole sign, is not projectively consistent, and is not
> identified by its holomorphic moments. This is a statement about two
> **auxiliary positive priors**, nothing more. It is **not** conformal-block
> learning, level-rank learning, WZW compression, or physical current
> classification.

Task: distinguish two auxiliary priors from a single draw. `N = 2`, three frozen
probe points, currents normalised as `J/sqrt(K)`. Whitening is label-free by
construction, since the normalised covariance is `K`-independent. Five seeds per
point, 40000 held-out draws per class.

## Population optimum (estimate, not closed form)

The cubic statistic's exact law is not elementary, so the Bayes accuracy is a
large-sample histogram estimate with a binomial standard error:

| case | Bayes accuracy using the cubic statistic | s.e. |
|---|---|---|
| K = 1 vs 8 | 0.6187 | 0.0005 |
| K = 2 vs 3 | 0.5246 | 0.0006 |

## Learning curves (accuracy, mean ± sd over 5 seeds)

**K = 1 vs 8**

| n/class | symmetry cubic | cubic + square | generic poly-3 | linear |
|---|---|---|---|---|
| 50 | **0.5567 ± 0.0015** | 0.5539 | 0.5421 ± 0.0100 | 0.500 |
| 100 | 0.5575 | 0.5578 | 0.5582 ± 0.0080 | 0.498 |
| 200 | 0.5573 | 0.5549 | **0.5821 ± 0.0088** | 0.503 |
| 1000 | 0.5575 | 0.5569 | **0.6454 ± 0.0042** | 0.500 |
| 5000 | 0.5576 | 0.5571 | **0.6963 ± 0.0018** | 0.500 |

**K = 2 vs 3**

| n/class | symmetry cubic | cubic + square | generic poly-3 | linear |
|---|---|---|---|---|
| 50 | **0.5096 ± 0.0142** | 0.5040 | 0.5057 ± 0.0024 | 0.501 |
| 100 | **0.5158** | 0.5030 | 0.5061 ± 0.0037 | 0.500 |
| 1000 | **0.5164** | 0.5158 | 0.5099 ± 0.0022 | 0.500 |
| 5000 | 0.5164 | 0.5164 | **0.5195 ± 0.0026** | 0.499 |

## What this does and does not show

The permitted claim is **partially supported, with an explicit crossover**.

* The symmetry-informed cubic statistic reaches its asymptote at `n = 50` — one
  feature, nothing to estimate — and at that sample size it beats generic
  degree-3 polynomial features in both cases.
* Generic polynomial features **overtake it**: at `n ≈ 100–200` for K = 1 vs 8,
  reaching 0.696 by `n = 5000`, and at `n ≈ 5000` for K = 2 vs 3. So the
  advantage is a small-sample advantage, not a uniform one, and the generic
  features ultimately exploit more of the signal than the single invariant does.
* Linear features on the raw coordinates stay at chance throughout, confirming the
  signal is genuinely of odd/higher order.
* The single-feature logistic rule is monotone in `S` and cannot express a
  non-monotone likelihood ratio; adding `S^2` as a declared secondary arm did not
  help, so the gap to the 0.619 Bayes value is not a simple curvature effect.

Stated plainly: **a symmetry-informed cubic statistic provides finite-sample
predictive information at small `n`, where generic polynomial features have not
yet learned to exploit the signal; it does not dominate them once data is
plentiful.**
