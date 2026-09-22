# Learning a shared frequency-dependent amplitude law

The repaired finite-ensemble experiment succeeds at correcting a prescribed amplitude perturbation, but it does **not** improve the canonical population mean on average. All 144 bounded trust-region fits lowered their sampled training loss and converged. All 72 perturbed starts improved the exact mean at fresh positions. Only 11 of 72 canonical starts did so; each model/alpha group's average canonical error increased. A separate exact-quadrature fit shows that finite-sample fitting error explains much of this failure, while the chosen parameter family and training positions also matter.

These are targets belonging to each representation's **own regulated Gaussian mean**, at momentum damping 0.3 and annulus endpoints 0.03 and 24. The A and B targets differ at this cutoff. Consequently this experiment supplies no common-CFT comparison of learning costs between A and B. It is also a conditional estimator experiment: scalar fields, Gaussian amplitudes and feature angles are integrated exactly; independent finite radial pools remain sampled. The exact finite-neural mean is preserved, but raw finite-neural fluctuations are not.

## The trained neural family

The underlying model, ghost sharing and Cartan current readout are unchanged. Both Gaussian amplitude coefficients of each ghost pair receive the same multiplier at frequency $p$. The scalar fields retain their canonical law. The multiplier is shared across all neurons and ghost pools:

```math
h_{\theta}(p)=\exp\!\left[\sum_{a=1}^{3}\theta_a b_a(p)\right],\qquad
\boldsymbol b(p)=\left(\frac{p}{1+p},\left(\frac{p}{1+p}\right)^2,
\exp[-(\log p)^2/2]\right).
```

Here $p$ is measured in the fixed reference-momentum units $p_0=1$; the three real learned parameters form $\theta$, and each satisfies $-0.15\le\theta_a\le0.15$. This is a frequency-dependent transformation of actual neural output weights. It changes their conditional variance and the elementary covariance during training. It is not a covariance-preserving parameter change or a scalar gain fitted to the current output.

The independent radial frequencies retain the exact finite law

```math
P_\alpha(p)=\frac{e^{-\epsilon p}(p/p_0)^{2\alpha}}{L_\alpha p},\qquad
L_\alpha=\int_{p_-}^{p_+}e^{-\epsilon p}(p/p_0)^{2\alpha}\frac{dp}{p}.
```

The symbols $p_-,p_+,\epsilon$ denote the two annulus endpoints and momentum damping. Architecture alphas are $0,0.48,1.04$. There are $m=128$ neurons per pool. The direct A Cartan has one active ghost pool, while the parent B Cartan has nine; denote this number by $n_g$.

For a position pair $(z,w)$, put $d=z-w$, $s=z+w$ and define the conditional feature contractions

```math
f(p)=2L_\alpha(p/p_0)^{-2\alpha}pJ_1(2|d|p)e^{-i\arg d},
```

```math
t(p)=2L_\alpha^2(p/p_0)^{-4\alpha}p^2
\left[J_2(4|s|p)e^{-2i\arg s}-J_2(4|d|p)e^{-2i\arg d}\right].
```

Here $J_1,J_2$ are Bessel functions. Multiplication of the neural amplitudes gives $f_h=h_\theta^2f$ and $t_h=h_\theta^4t$. The scalar contribution is

```math
a(z,w)=2S_2d^2e^{-2i\arg d}\int_{p_-}^{p_+}e^{-\epsilon p}pJ_2(2|d|p)\,dp,
```

where $S_2=5/2$ for A and $21/2$ for B. For one independent finite radial ensemble the exact conditional output used in the training forward pass is

```math
Y_\theta(z,w)=a(z,w)+\frac{d^2}{m^2}\sum_{g=1}^{n_g}
\left[-\left(\sum_{j=1}^{m}f_h(p_{gj})\right)^2
+\sum_{j=1}^{m}f_h(p_{gj})^2+\sum_{j=1}^{m}t_h(p_{gj})\right].
```

The indices $g,j$ label an independent ghost pool and its neuron. All repeated-feature terms are retained. The analytic training derivatives use $\partial_{\theta_a}f_h=2b_af_h$ and $\partial_{\theta_a}t_h=4b_at_h$. No exact finite population mean replaces this sampled forward pass.

The fixed label is the canonical, same-regulator Gaussian mean $a-n_gd^2(\mathbb E f)^2$, where the expectation uses $P_\alpha$. It is independent of alpha within one representation. Four complex positions use the fixed real metric $I_8/8$: the loss is the sum of the four squared complex residual magnitudes divided by eight. This is a selected Cartan metric and differs from the complete bank's $I_{104}/104$ normalization.

## Frozen protocol and executed repair

The protocol was saved and hashed before the pilots and final runs: SHA256 `c89a0e2df70d236c9a631a5cefc2b75f3c8bf02a3dfbdc92cf2512567bfcab10`. The exact positions, seeds and basis are in `results/population_learning_v2/protocol.json`. Four training pairs and four fresh pairs were fixed; fresh pairs include a new translation and rotation. The two starting states are canonical $\theta=0$ and the prescribed perturbation $(0.08,-0.06,0.04)$.

Independent 256-ensemble pilots compared measured conditional variance with its exact finite-law value. The frozen rule selected 512 training ensembles in all six model/alpha cells; none reached the allowed cap of 2048. Each pair of starting states shares its training frequencies. There are 12 independent training ensembles per model/alpha, and every fitted model receives 2048 new validation ensembles. The learned function of frequency is applied to those new neurons, rather than fitting their individual outputs.

The first implementation used a projected damped Gauss-Newton step. Clipping the step to a box increased training loss in 89 of 144 fits. Its results remain in `population_learning_v1`, explicitly labelled an optimizer failure. They are not evidence for a scientific null result. The repair uses a bounded trust-region least-squares method with analytic derivatives, at most 25 function evaluations, and tolerances $10^{-9}$. It was rerun on fresh random seeds with the same family, positions and sampling budgets. All 144 fits converged before that evaluation cap. [SciPy's least-squares documentation](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.least_squares.html) describes the implemented bounded solver.

## Results and what they mean

The following values are mean MSE across the 12 independent fits in each cell. “Exact fresh” evaluates each learned neural population law by a separate finite quadrature, after training. “Sampled fresh” uses the 2048 newly drawn conditional ensembles. The initial and final training numbers are from the actual sampled training forward passes.

| Model | Alpha | Start | Sampled train, before | Sampled train, after | Exact fresh, before | Exact fresh, after | Sampled fresh, after | Exact fresh improved |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| A | 0 | canonical | 6.950919e-05 | 1.556763e-05 | 2.2248e-06 | 5.146025e-05 | 7.370835e-05 | 0/12 |
| A | 0 | perturbed | 0.01581138 | 1.556763e-05 | 0.01375269 | 5.14605e-05 | 7.401447e-05 | 12/12 |
| A | 0.48 | canonical | 5.033335e-05 | 6.618415e-06 | 3.039658e-06 | 3.102009e-05 | 3.669188e-05 | 0/12 |
| A | 0.48 | perturbed | 0.01589551 | 6.618416e-06 | 0.01351126 | 3.102038e-05 | 5.748749e-05 | 12/12 |
| A | 1.04 | canonical | 0.001077649 | 0.0007404268 | 0.0005477137 | 0.0007331164 | 0.0007781612 | 2/12 |
| A | 1.04 | perturbed | 0.0170268 | 0.0007404268 | 0.01500169 | 0.0007331165 | 0.0007142717 | 12/12 |
| B | 0 | canonical | 0.001249716 | 0.0002470366 | 0.0001802088 | 0.0007644291 | 0.0008248885 | 2/12 |
| B | 0 | perturbed | 1.236183 | 0.0002470366 | 1.113968 | 0.0007644294 | 0.001042088 | 12/12 |
| B | 0.48 | canonical | 0.0007366479 | 0.0001638678 | 0.0002462123 | 0.0006005042 | 0.0007065537 | 1/12 |
| B | 0.48 | perturbed | 1.229625 | 0.0001638678 | 1.094412 | 0.0006005037 | 0.000727389 | 12/12 |
| B | 1.04 | canonical | 0.06961292 | 0.06069021 | 0.04436481 | 0.04612099 | 0.04612423 | 6/12 |
| B | 1.04 | perturbed | 1.300472 | 0.06069021 | 1.215137 | 0.04612099 | 0.04626691 | 12/12 |

The perturbed and canonical starts usually reach the same fitted function for a given training ensemble. Correcting the imposed perturbation is a strong improvement over its initial mean, but it does not imply that training improves an already canonical ensemble. Bounds are active in 117 of the 144 fits; boundary frequency alone does not show optimization failure, since the bounded solver converged and lowered the objective.

![Shared amplitude training and deterministic comparison](figures/population_learning.png)

Bars show the average fresh loss; the small dark points show all 12 exact fresh losses from independent training ensembles. Black diamonds show the separate quadrature-fit comparison. These points are replicate variation, not confidence intervals. Standard deviations are saved in `results/population_learning_v2/summary.json`.

## Competing deterministic reference

A separately labelled follow-up fits the identical three-parameter family to exact finite-law means at the **training** positions, then evaluates the held-out positions. This comparison is deliberately not counted as neural training. It uses a bounded solver with at most 100 evaluations and tighter $10^{-12}$ tolerances to distinguish a parameter-family limitation from noisy fitting. All 12 reference fits converge; the two starting states reach the same solution to numerical precision.

| Alpha | A canonical fresh MSE | A sampled-training fresh MSE | A quadrature-fit fresh MSE | Quadrature fit versus canonical |
|---|---:|---:|---:|---|
| 0 | 0.00000222480 | 0.0000514602 | 0.00000144069 | 35.25% improvement |
| 0.48 | 0.00000303966 | 0.0000310201 | 0.00000338650 | 11.41% deterioration |
| 1.04 | 0.000547714 | 0.000733116 | 0.000521065 | 4.87% improvement |

For the exact reference, B's residual is nine times A's at every position: the scalar target cancels, and its nine ghost pools use the same function $h_\theta$. Therefore the B reference losses are exactly 81 times the A losses, with the same fitted parameters. This is an identity for these own-regulator residuals; it is not equivalence of the regulated A and B observables.

At alpha zero, the family can improve held-out means, yet sampled training worsens them: fitting sampling fluctuations is a material obstruction at the declared budget. At alpha 0.48, the exact-reference training loss decreases while its fresh loss increases, so the restricted family and finite selection of training positions also contribute. At alpha 1.04, the exact fit removes only about 5% of the fresh mean error and reaches a parameter bound. That cell retains substantial finite-width bias. These results do not establish that a larger parameter family or another training objective would fail.

## Uncertainty, numerical checks and cost

Fresh validation is independent of the training frequencies. Its conditional variance is calculated by the exact finite-feature covariance formula with $f,t$ replaced by $f_h,t_h$. For each fit, the squared physical sampling error has expectation $\operatorname{tr}(W\Sigma_\theta)/S$, where $W=I_8/8$, $\Sigma_\theta$ is the real covariance of the conditional output and $S=2048$. Applying Markov's inequality to that nonnegative error gives a Chebyshev ball. Allocating failure probability $0.05/144$ per fit gives at least 95% simultaneous coverage across the 144 fresh checks, conditional on their learned parameters. All checks pass. The balls are deliberately conservative and do not certify a small quantum-mean error.

Independent order-20 and order-36 quadratures agree across all 144 learned laws: maximum mean difference $1.11\times10^{-14}$ and variance difference divided by one plus its magnitude $1.18\times10^{-15}$. Comparison with the saved order-28 validation means gives $1.10\times10^{-14}$. The deterministic reference's analytic gradient agrees with finite differences to $6.43\times10^{-9}$. These are floating-point numerical checks, not outward-rounded error proofs.

The repaired run's complete operating-system process measurement is **869.328 CPU seconds**, including imports, pilots, training-frequency generation, optimization, exact validation, new validation-frequency generation and reporting. Wall time was 895.899 seconds on the shared CPU host. Generating and preparing the distinct training ensembles took 69.678 wall seconds; generating and preparing the much larger fresh-validation ensembles took 540.190 wall seconds. These preparation times are included in the total, not added to it. All six pilots, 72 distinct training ensembles and 144 fresh-validation ensembles together use 213,319,680 sampled radial feature values. Amplitudes, angles and scalar pools were integrated rather than generated; their removed raw variance is not charged as if it were sampled.

The 12 deterministic-reference fits took 2.281 CPU seconds including imports and numerical checks; the final summary independently reintegrates all 144 learned laws and records its own additional CPU time. This is a comparison of different workloads, not a claimed 380-fold speedup. The failed 144-fit run consumed at least 835.969 CPU seconds in its recorded fit/validation phases, plus unmeasured training setup CPU; its full wall time was 971.356 seconds. Its expense is not omitted from the campaign record.

Live relay connection and bounded flush were confirmed for the failed run, repaired run and reference run. This confirms their reporting lifecycle, not the user's viewer display. Ten offline tests pass, including the finite-feature gradient, unchanged canonical mean, bounded solver loss reduction and an independent closed-Gaussian-kernel comparison.

## Reproduce

From the repository root, use fresh output directories. To reproduce the final figure and group tables from the delivered run, execute the summary command without changing its result paths.

```powershell
.venv/Scripts/python.exe level-rank-metric/same_theory/multirank/noise/population_learning.py --optimizer trust-region --seed-base 2026093000 --repeats 12 --output level-rank-metric/same_theory/multirank/noise/results/reproduced_population
.venv/Scripts/python.exe level-rank-metric/same_theory/multirank/noise/population_reference.py --output level-rank-metric/same_theory/multirank/noise/results/reproduced_reference
.venv/Scripts/python.exe level-rank-metric/same_theory/multirank/noise/summarize_population.py
.venv/Scripts/python.exe -m pytest level-rank-metric/same_theory/multirank/noise/test_noise.py -q
```

The failed optimizer remains reproducible with `--optimizer projected-gn --seed-base 2026092290 --legacy-seeds --repeats 12` and a new output directory. The reference was added after seeing the sampled result and is labelled as a diagnostic comparison, rather than part of the original frozen stochastic protocol.
