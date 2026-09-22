# Regulator dependence and controlled joint limits

The original full 52-complex-component metric is retained: after realification its weight is $W=I_{104}/104$. Every width bias is measured against the Gaussian mean of the **same finite regulator and readout**. Continuum error is reported separately. A is direct $SU(2)_3$ and B the same physical current factor in the full $SU(6)_1$ parent.

## Domain, integration and selection

The two paths, with positive parameter $t$, are

```math
\mathrm I:\quad p_-=t,\quad p_+=t^{-2},\quad\epsilon_p=t,
\qquad
\mathrm {II}:\quad p_-=t^2,\quad p_+=t^{-3},\quad\epsilon_p=t.
```

The exact finite $L_\alpha$ normalizer is retained on both. Finite radial integrals are computed as a Laplace–Bessel integral minus the infrared contribution, with an explicit absolute upper bound on the omitted ultraviolet tail. A wave vector in each exact recipe determines its actual separation or sum of insertion positions; damping is not silently held fixed after changing that variable.

The frozen selection domain is $t\in\{0.05,0.0125,0.003125\}$ on both paths, the original four configurations, and alpha grid $[-0.2,1.2]$ at spacing 0.02, with previous benchmark choices also included. This is a declared finite-domain numerical design, not a certified global alpha minimizer. The protocol hash is 82c90438f9adfe4ee9ef79eafb460f1d6f6b4f1cd57c0849f1bdca317ffef7c6.

Let $c_1(\alpha;\rho)$ denote the leading inverse-width coefficient vector, where $\rho$ specifies regulator and insertion settings. Absolute minimax selection minimizes $\max_\rho\|c_1(\alpha;\rho)\|_W$. Relative-regret selection divides each cell's norm by that cell's smallest grid norm before taking the maximum. These objectives are not interchangeable.

| Model | Cell minima, path I | Cell minima, path II | Absolute minimax alpha | Relative-regret alpha | Worst relative regret |
|---|---|---|---:|---:|---:|
| A | 0.86, 0.32, 0.16 | 0.86, 0.34, 0.18 | 0.18 | 0.40 | 1.6164 |
| B | 0.74, 0.32, 0.16 | 0.74, 0.34, 0.18 | 0.18 | 0.38 | 1.5133 |

Fresh configurations at intermediate $t=0.025,0.00625$ were evaluated only after selection. Reference momentum was independently changed from 1 to 7.3; the exact compensator cancels its effect. The results preserve the earlier ranking reversal: the main-regulator alpha near 1.04 is not robust as the continuum limit is approached. Three sampled path points do not prove that the optimal alpha tends to zero.

[Selection and held-out arrays](regulator_production_v1/results.json), [independent checks](regulator_checks/results.json), and [continuum/endpoint supplement](regulator_analysis_v2/results.json) contain the numerical evidence. Direct finite quadrature agrees inside the propagated endpoint error at overlapping finite cutoffs. Independent 60-digit Laplace and infrared-series evaluations at the smallest selection $t$ agree with the complete coefficients at relative-or-unit discrepancies below $1.5\times10^{-14}$.

A further [60-digit check at the final continuum point](regulator_final_precision/results.json) agrees within $2.55\times10^{-14}$ for the complete first-configuration coefficient vectors on both paths.

For very small $t$, a positive UV bound can underflow in binary64. The supplement propagates positive errors with arbitrary-precision arithmetic and stores their base-ten logarithms. A saved zero in an earlier floating-point bound means underflow, not an exactly absent endpoint. These endpoint estimates do not enclose every floating-point special-function error; precision comparisons are a separate check.

## Sufficient width growth

Write the exact finite expansion as $\mu_m-\mu_\infty=\sum_{j\ge1}c_j/m^j$, where $m$ is the common per-pool width. On a path with $p_-=t^h$, $h=1$ or 2, each repeated block of $2r$ elementary fields contributes a normalizer power $L_\alpha^{r-1}$ and radial exponent $\nu=n-2\alpha(r-1)$. The nonnegative integer $n$ is the block's total holomorphic momentum degree.

Bounding the oscillatory Bessel factor by one gives the conservative power

```math
b_{r,n}(\alpha,h)
=2(r-1)\max(\alpha,-h\alpha)
+\max\bigl(n-2\alpha(r-1),-h[n-2\alpha(r-1)],0\bigr),
\qquad r>1.
```

Logarithmic factors occur at zero exponents. Elementary separated chiral blocks $r=1$ remain bounded by their actual Laplace–Bessel limit and are treated separately; the formula is not applied to coincident Hermitian noise. For a term of inverse-width degree $j$ with repeated blocks indexed by $a$, a sufficient width exponent exceeds $\sum_a b_{r_a,n_a}/j$. Maximizing over the finite exact catalogue defines $\gamma(\alpha,h)$.

Each $b$, every recipe sum divided by $j$, and their maximum are convex functions of alpha. Therefore their maximum on $[-1/5,6/5]$ is attained at an endpoint. Exact rational endpoint evaluation gives the uniform bounds

```math
\gamma(\alpha,1)\le\frac{24}{5},\qquad
\gamma(\alpha,2)\le\frac{26}{5}.
```

Consequently $m=\lceil t^{-6.25}\rceil$ makes every checked chiral width correction vanish uniformly on that alpha interval, with slack for logarithms. This is sufficient, conservative and catalogue-specific; it is neither necessary nor a variance bound.

## A controlled common continuum budget

The supplement extends the same paths to $t=0.05/4^j$, $j=0,\ldots,7$, without changing the selected alpha 0.18. At the final $t=3.0517578125\times10^{-6}$:

| Model/path | Gaussian-to-continuum RMS | Worst scaled component | Width-only RMS on sufficient width path |
|---|---:|---:|---:|
| A/I | 0.000111546 | 0.00112614 | $2.47\times10^{-28}$ |
| A/II | 0.000111546 | 0.00112615 | $2.47\times10^{-28}$ |
| B/I | 0.000248327 | 0.00180307 | $2.70\times10^{-28}$ |
| B/II | 0.000248326 | 0.00180306 | $2.70\times10^{-28}$ |

Thus both representations satisfy a common RMS budget of 0.00025 and component budget of 0.002 in this bank. Their difference is bounded by the sum of their errors to the common continuum reference. The sufficient width is about $2.96\times10^{34}$ features **per pool**. These are analytic coefficient values, not a practical finite-network experiment. Their role is to separate mathematical convergence from achievable sampled cost.

![Regulator dependence and continuum control](regulator_analysis_v2/regulator_limits.png)

## Why raw noise needs a different limit

The [raw-noise calculation](noise/REPORT.md) derives conjugated moments independently. Its Gaussian current-product variance grows as $\epsilon_p^{-4}$ at separated points along cutoff removal. Sample count therefore must grow even after finite-width bias has vanished. At alpha two, additional inverse-width variance coefficients grow much faster. Chiral mean bounds alone cannot set a stochastic budget.

An additional closed Laplace–Bessel calculation evaluates the Gaussian raw Cartan block at the final path-I cutoff, where both representations meet the common continuum budget above. Its trace divided by 104 is $1.61044\times10^{22}$ for A and $6.45965\times10^{23}$ for B. Sampling RMS 0.001 then requires at least $1.61044\times10^{28}$ and $6.45965\times10^{29}$ independent raw draws in that Gaussian limit. These are necessary lower bounds before the other bank sectors, not an executed ensemble or a finite-width optimality theorem. The finite UV trace bounds have base-ten logarithms below -142255/-142252; independent infrared quadratures agree. See [controlled covariance](noise/results/controlled_gaussian_v1/results.json).

For alpha two on the path $p_-=c\epsilon_p$ with fixed $c>0$ and $\epsilon_pp_+\to\infty$, exact partition-by-power extraction gives the variance expansion $V=v_0+v_1/m+v_2/m^2+v_3/m^3$. At separated normalized Cartan probes the positive leading coefficients have orders $v_0\asymp\epsilon_p^{-4}$, $v_1\asymp\epsilon_p^{-8}$, $v_2\asymp\epsilon_p^{-14}$ and $v_3\asymp\epsilon_p^{-20}$. Here $\asymp$ denotes matching power order with positive finite leading constants. Absolute finite-width variance excess vanishes only with $m\gg\epsilon_p^{-8}$, while recovering the Gaussian floor in relative error requires $m\gg\epsilon_p^{-16/3}$. These statements concern alpha two and this declared raw Cartan law; they are not bounds for the full bank or a redefinition of the chiral interval [-0.2,1.2].

No experiment in this campaign is represented as a matched-continuum A/B neural-learning speed comparison. The main finite regulator has large continuum bias; the mathematically controlled small-cutoff settings have severe raw-noise requirements. Conditional integration can address a different estimator of the same mean, but deleting neuron diagonals would change a finite-network observable. Neither technique licenses replacing a raw-noise error bar by a deterministic coefficient tolerance.

## Commands

```powershell
.venv/Scripts/python.exe level-rank-metric/same_theory/multirank/regulators.py --output level-rank-metric/same_theory/multirank/regulators_reproduced
.venv/Scripts/python.exe level-rank-metric/same_theory/multirank/check_regulators.py --output level-rank-metric/same_theory/multirank/checks_reproduced
.venv/Scripts/python.exe level-rank-metric/same_theory/multirank/analyze_regulators.py --input level-rank-metric/same_theory/multirank/regulator_production_v1 --output level-rank-metric/same_theory/multirank/continuum_reproduced
```

The numerical extension completed. Its last relay session did not confirm terminal flush; that does not invalidate saved values, and no viewer confirmation is implied.
