# Exact finite-width corrections and alpha-dependent WZW representations

CPU study, September 2026. This continues the completed same-theory current-sector comparison. It retains the direct $SU(2)_3$ realization A and the physical $SU(2)_3$ sector of the **full** $SU(6)_1$ parent/coset realization B. It does not replace B by $SU(3)_2$, reopen the algebra campaign, or introduce charged blocks.

**The normalized elementary covariance is exactly independent of alpha, but the finite-width physical-current bias is not.** For the fixed 104-dimensional physical metric at width 8192, alpha approximately 1.046 reduces A's bias by 20.09-fold; alpha approximately 1.040 reduces B's by 35.97-fold. These are finite-law mean improvements computed from exact feature combinatorics and finite numerical integrals. They are not stochastic speedups or universal learning advantages.

The alpha-zero theorem survives for the stipulated coincident real-scalar fourth cumulant. It does **not** extend to the full current/stress objective. Differentiating the exact coefficient integrals gives a nonzero negative objective slope at alpha zero, confirmed independently by two small finite-difference steps. The best alpha for the tested Cartan estimator's mean-square error is instead near 0.48. Raw full-bank Monte Carlo remains poorly resolved at the executed sample budgets; the difficult alpha-two boundary has a demonstrably underestimated empirical variance.

The detailed [derivations](DERIVATIONS.md), [numerical tables](NUMERICAL_TABLES.md), [reproduction commands](REPRODUCING.md) and [collaborator summary](COLLABORATOR_SUMMARY.md) form part of this report.

## 1. Quantities actually compared

| Quantity | Definition and interpretation |
|---|---|
| Finite-law coefficient | Exact feature-index expansion of an unchanged current/stress polynomial; numerical integration only enters its finite radial coefficients |
| Elementary chiral covariance | Unconjugated two-point matrix of fields and derivatives; exactly alpha-independent at every width |
| Elementary Hermitian covariance | Covariance with complex conjugation; separately checked and also exactly alpha-independent |
| Physical width bias | Finite expectation minus **that representation's own Gaussian expectation at the same regulator** |
| Fixed physical RMS | Original 13 patterns at four configurations, engineering-scaled and realified, with metric $\mathsf W=I/104$ |
| Sector and worst-component errors | The same fixed coordinates, separated into two-current, three-current, four-current and stress sectors; zero targets use absolute errors |
| Connected-current correction | Four-current expectation minus the three products of its finite lower means, then compared with its own Gaussian composite-current value |
| Ward change | Finite-width Ward residual minus the regulated Gaussian Ward residual; restoring neither chirality nor the continuum is assumed |
| Estimator MSE | Finite-law bias squared plus the Hermitian sampling covariance contribution for the stated estimator and independent sample count |
| Matched cost | Actual new CPU measurements after requiring both a fixed physical-bias tolerance and a fixed exact-variance uncertainty tolerance |
| Bounded learning outcome | Held-out loss after fitting one real current-readout gain from finite-network conditional estimates; no claim about training all neural weights |

Write $\mu_{R,m}$ for the realified finite mean of model $R\in\{A,B\}$, $\mu_{R,\infty}$ for its same-regulator Gaussian mean, and $\mu_{\rm CFT}$ for the previously established continuum benchmark. The two errors are

```math
E_{{\rm FW},R}^2=(\mu_{R,m}-\mu_{R,\infty})^T\mathsf W(\mu_{R,m}-\mu_{R,\infty}),
\qquad
E_{{\rm CFT},R}^2=(\mu_{R,m}-\mu_{\rm CFT})^T\mathsf W(\mu_{R,m}-\mu_{\rm CFT}).
```

The saved arrays keep the decomposition

```math
E_{{\rm CFT},R}^2=E_{{\rm FW},R}^2+E_{{\rm cutoff},R}^2
+2(\mu_{R,m}-\mu_{R,\infty})^T\mathsf W(\mu_{R,\infty}-\mu_{\rm CFT}),
```

where $E_{{\rm cutoff},R}=\|\mu_{R,\infty}-\mu_{\rm CFT}\|_{\mathsf W}$. The cross term can produce accidental cancellation. It is not used to select the headline architecture. No width extrapolation, Gaussian-target feature U-statistic or Richardson correction enters the main maps.

At width 8192 the finite regulator dominates the continuum error:

| Model | Alpha | Width RMS | Cutoff RMS | Squared-error cross term | Total CFT RMS |
|---|---:|---:|---:|---:|---:|
| A | 0 | 0.0547445 | 4.92072 | 0.182266 | 4.93950 |
| A | 1.046 | 0.00272510 | 4.92072 | 0.00744233 | 4.92147 |
| B | 0 | 0.311807 | 4.17357 | 0.870886 | 4.28798 |
| B | 1.040 | 0.00866797 | 4.17357 | 0.0360557 | 4.17790 |

The cross-term column is a contribution to **squared** RMS; the other three error columns are RMS values. The large width-bias reductions therefore do not produce comparable reductions in total continuum error at this deliberately finite regulator. This is not a failure of the continuum embedding.

## 2. What was recovered and preserved

`COLLABORATOR_REPORT4.md` was read completely. It reports exact inverse-width polynomials for Cartan, three-current, four-current, connected four-current and stress–current–current observables, but supplies neither coefficients nor source. Searches of the repository and the supplied verifier archive did not locate that implementation. The reported result was therefore treated as a claim to check, and a new exact coefficient engine was implemented directly from the existing readouts.

The external `WZW-project-notes/WZW.tex` remains read only. Its SHA256 is unchanged:

```text
88905fdab37128aa4c4dde48e0ea8fed6f21a7dfc730ad7ccbf6577e6333e91b
```

The earlier detailed manuscript reading and [convention ledger](../finite_annulus/CONVENTION_LEDGER.md) remain the source of the literal-notes/canonical distinction. This continuation does not modify the manuscript, either original Wakimoto implementation, or historical evidence. Current source hashes are in [the controls record](results/controls_v1/results.json).

The existing Gaussian compiler cannot be reused as a finite-feature compiler. Its exact Gaussian charge balance and omission of same-insertion contractions would remove legitimate repeated-feature terms. The new compiler permits the weaker exact ghost charge symmetry modulo four and retains all other finite contributions. It agrees independently with every original Gaussian-limit probe.

An exact rational reconstruction checks the fixed readouts before any integration. It reproduces A's 4, 4 and 2 current terms and three stress terms, and B's 128, 128 and 12 current terms and **575 stress terms**. B's stress coefficients agree to $3.34\times10^{-16}$. Its finite polynomial is not shortened using continuum identities. A preliminary rational replay and this direct exact construction give identical radial formula dictionaries.

## 3. Exact finite-width results

For width $m$, architecture parameter $\alpha$ and fixed regulator/readout data $\rho$, the result has the finite form

```math
G_R(m,\alpha;\rho)=G_R(\infty;\rho)+\sum_{j=1}^{J_R}c_{R,j}(\alpha;\rho)m^{-j}.
```

The notation "Gaussian expectation" always means an expectation of the composite readout under Gaussian **elementary** fields; it does not assert that the current outputs themselves are Gaussian.

The finite integer $J_R$ and every coefficient are computed from feature partitions. No coefficient is fitted to Monte Carlo. [The exact formula catalogue](results/exact_readout/radial_recipes.json) gives rational multipliers and explicit finite radial integrals. The compressed coefficient arrays contain every evaluated power, alpha, regulator, component and position.

The degree is derived from the actual expression, not assumed to match across frames:

| Physical observable | A: retained width corrections | B: retained width corrections |
|---|---|---|
| Diagonal current two-point functions | $m^{-1}$ | $m^{-1}$ |
| $J^1J^2$ | $m^{-1}$; Gaussian value exactly zero | Same power, different coefficient |
| $J^1J^3$ | Exactly zero | Exactly zero |
| Mixed $J^1J^2J^3$ | $m^{-1},m^{-2}$ | $m^{-1},m^{-2}$ |
| $J^1J^1J^3J^3$ and four Cartans | $m^{-1},m^{-2},m^{-3}$ | $m^{-1},m^{-2},m^{-3}$ |
| Connected versions of those four-current observables | Same three powers | Same three powers |
| $J^1J^2J^1J^3$ | Exactly zero | Exactly zero |
| $TT$ | $m^{-1}$ | **$m^{-1},m^{-2},m^{-3}$** |
| $TJ^3$ | $m^{-1}$ | $m^{-1}$ |
| $TJ^1J^1$ and withheld $TJ^2J^2$ | $m^{-1},m^{-2}$ | $m^{-1},m^{-2}$ |

The collaborator's equal-degree statement is reproduced for the listed $JJ$, $JJJ$, $JJJJ$, connected $JJJJ$ and $TJJ$ sectors. It does not extend to the additional full-parent $TT$ test. A tiny apparent $m^{-2}$ term in floating $TJ^3$ calculations cancels exactly in the rational/harmonic calculation; it is not a new finite-width effect.

The original Cartan benchmark is recovered and strengthened. Let $d=z-w$, let $K_1,K_2$ be the finite derivative kernels, and let $S_\alpha$ be the repeated-feature integral defined in the derivations. Then

```math
\langle d^2J_A^3(z)J_A^3(w)\rangle
=\frac52K_2-K_1^2+\frac{d^2S_\alpha+K_1^2}{m},
```

```math
\langle d^2J_B^3(z)J_B^3(w)\rangle
=\frac{21}{2}K_2-9K_1^2+\frac{9(d^2S_\alpha+K_1^2)}{m}.
```

**The coefficient ratio is exactly nine for every alpha.** Other components do not share that ratio. The alpha-dependent raising/lowering correlator, mixed third moment, direct $TT$, four-Cartan cumulant and general $TJJ$ expressions are given explicitly in the derivations. The full parent formulas are finite sums in the exact catalogue.

The shared scalar/ghost pool control gives a nonzero mixed fourth cumulant proportional to $1/m$, while the independent-pool counterpart vanishes. Elementary covariance matching therefore still does not identify the finite law. This conclusion survives the alpha extension.

## 4. Protocol, numerical integration and minima

The [protocol](protocol.json) fixes the original physical metric and probe bank before alpha selection. Four new configurations include different separations, a translation and a rotation. Validation also adds three component patterns absent from the selection bank. Their weights and readouts are not adjusted after alpha selection.

| Setting | Lower momentum | Upper momentum | Momentum damping | Use |
|---|---:|---:|---:|---|
| Main | 0.03 | 24 | 0.30 | Architecture selection and headline maps |
| Second regulator | 0.015 | 36 | 0.22 | Transfer without retuning |
| Undamped annulus | 0.03 | 12 | 0 | Finite-annulus control without retuning |

These are deliberately finite regulators. For the main law, the product of damping and upper momentum is 7.2; it is **not** an effectively infinite annulus for high moments. All endpoint contributions are integrated. The nonzero-alpha endpoint bounds and their normalization dependence are recomputed in the controls, rather than borrowed from alpha zero.

The initial scan covers $[-2,2]$ in steps of 0.05, with widths $1,2,4,\ldots,65536$. Each main objective has one local minimum on that coarse scan and no boundary minimum. Every minimum is refined by **direct coefficient integration** on a 0.002 alpha grid spanning all candidate neighborhoods. Coarse cubic interpolation was initially used to propose candidates, but reevaluation showed a material error at very small widths; those proposals were rejected in favor of the direct grid. The saved `refined_v1` results document this diagnostic, not the accepted small-width minima.

Composite finite momentum quadrature of orders 20 and 28 is compared independently. Angular integrals are analytic and also checked by direct angle quadrature. Exact rational cancellation eliminates false nonzero powers before integration. In the remaining floating tables, extreme-alpha near-zero entries can lose relative precision even when the physical norm is stable. The near-optimal band uses the discrepancy near the selected solution, not a huge absolute error from an unrelated extreme-alpha cell. Numerical quadrature estimates are not rigorous interval-arithmetic enclosures.

These results are **best numerically resolved choices on the declared interval**, with alpha resolution 0.002. They are not an analytic global-optimality theorem over all real alpha. The scalar alpha-zero theorem is a separate proved result. A further positive-sector theorem is also available: the coincident fourth cumulant of the real directional derivative of order $d$ is uniquely minimized at alpha $d$. Independent angular/finite-integral checks verify orders zero, one and two. This supplies a simple analytic counterexample to extending scalar alpha-zero optimality to every derivative observable, without claiming a theorem for complex chiral currents.

## 5. Width/alpha maps and resource savings

![Full fixed physical bank](results/analysis_final/width_alpha.png)

The horizontal axis is $\log_2m$, and the vertical axis is alpha. Both panels use the same logarithmic bias scale. White curves select the refined minimum; the translucent band is within 5% plus the measured local numerical floor. Dashed white contours are fixed physical tolerances. Magenta is a $0.01$ contour for the scaled finite-width change in the first-configuration $TJJ$ Ward residual, a diagnostic separate from the main objective. Red rings show raw sampling locations; they are not confidence intervals on analytic cells. Color saturation above $10^{12}$ is intentional and indicated by the extended color bar. No cells are inferred by Monte Carlo fitting.

| Model | Width | Selected alpha | Bias at alpha zero | Bias at selected alpha | Reduction |
|---|---:|---:|---:|---:|---:|
| A | 8192 | 1.046 | 0.0547445 | 0.00272510 | 20.09 |
| B | 8192 | 1.040 | 0.311807 | 0.00866797 | 35.97 |

The optimum depends on width: it starts around 0.572 for A and 0.548 for B at width one, then approaches approximately 1.046 and 1.040. A single width-independent theorem would miss the competition between the first three inverse-width powers.

On the declared power-of-two width grid, a bias tolerance of 0.01 requires:

| Model | Alpha-zero width | Selected-alpha width | Total features at selected width | Width reduction |
|---|---:|---:|---:|---:|
| A | 65536 | 4096 | 8192 | 16-fold |
| B | 262144 | 8192 | 163840 | 32-fold |

Widths beyond 65536 in this table are inexpensive evaluations of the exact polynomial, not new neural sampling runs. These are the first accepted **grid** widths, not exact minima over all integer widths. Further tolerance rows are in the numerical tables.

Equal width is not equal resources: A has one scalar and one ghost pool; B has five scalar and fifteen ghost pools. Four real parameters specify each feature in either pool type, giving eight versus eighty parameters per common width index. The original protocol's preliminary nine/eighty-five count was corrected to eight/eighty in version 1.1; no objective or numerical coefficient changed.

![Bias versus total feature count](results/analysis_final/feature_budget.png)

The direct model is more economical on this tested full bank. This does not establish a universal ordering of dual representations, and the Cartan factor nine alone would not have proved it. The equal-width ratio map preserves regions where the ratio changes with alpha and width:

![Equal-width ratio](results/analysis_final/dominance.png)

The sector tradeoff is concrete. At width 8192, the chosen alpha increases the two-current RMS from $8.30\times10^{-5}$ to $4.47\times10^{-4}$ for A, and from $2.56\times10^{-4}$ to $2.12\times10^{-3}$ for B. The separate $TT$ errors increase as well. The large aggregate gains come predominantly from the four-current and $TJJ$ sectors under the frozen metric. A tighter constraint on current covariance or stress two-point accuracy would therefore select a different compromise.

Sector maps show why the aggregate optimum should not be assigned to every observable:

![Sector-dependent effects](results/analysis_final/sectors.png)

## 6. Validation, leading corrections and Ward behavior

Selected alphas transfer to untouched positions, component patterns and both additional regulators without retuning. At width 8192, the fresh 16-pattern bank gives:

| Model | Regulator | Alpha-zero RMS | Selected-alpha RMS | Reduction |
|---|---|---:|---:|---:|
| A | Main | 0.0435040 | 0.00324067 | 13.42 |
| B | Main | 0.261019 | 0.00868517 | 30.05 |
| A | Second | 0.124843 | 0.00922764 | 13.53 |
| B | Second | 0.806715 | 0.0294850 | 27.36 |
| A | Undamped finite annulus | 0.831809 | 0.100930 | 8.24 |
| B | Undamped finite annulus | 5.19911 | 0.599644 | 8.67 |

These validation RMS values use the analogous fixed engineering coordinates for the larger bank. They are not a fitted whitening or a change to the headline $I/104$ metric. Worst-component and separate-sector results are saved as well; an aggregate gain is not assumed to imply improvement in every entry.

![Untouched validation](results/analysis_final/heldout.png)

No tested alpha cancels the entire leading coefficient vector. Its minimum norm is approximately 22.331 for A and 70.989 for B, compared with 448.482 and 2554.132 at alpha zero. Consequently the selected full-bank bias still decays as $1/m$; the improvement is in its coefficient, not its asymptotic exponent. Exact-zero component controls vanish at every width, and the apparent extra $TJ^3$ power vanishes symbolically rather than revealing a faster trained convergence law.

A projected cancellation control sets the **real part** of the leading mixed-three-current coefficient to zero: alpha 1.440161 for A and 1.200602 for B at the first configuration. The real residual then scales exactly as $m^{-2}$, with coefficients about 1038.37 and 240.209. The imaginary leading coefficients remain 51.7972 and 22.3698, respectively. Thus the full complex observable still has a $1/m$ correction; a one-coordinate cancellation is not an improved full physical convergence exponent. The selected projected roots are also tested on untouched positions without retuning.

![Leading-width behavior](results/analysis_final/leading_scaling.png)

The Ward calculation differentiates the actual finite current polynomial, so its lower-correlator derivatives respect the finite momentum kernels. It reports changes from the regulated Gaussian Ward residual, not just differences from a continuum formula. Translated and rotated configurations are retained; sum-of-position terms can produce finite translation defects. Width suppresses these terms, but a smaller average bank error is not proof that all current/stress identities have been restored.

The translation test gives a useful counterexample to equating bias reduction with symmetry restoration. At width 8192, changing alpha from zero to 1.05 increases the translated-bank width-defect RMS from $4.86\times10^{-5}$ to $1.55\times10^{-4}$ for A and from $6.51\times10^{-4}$ to $2.00\times10^{-3}$ for B. The tested scaled rotation differences stay near numerical precision. Thus the improved average current bank can coexist with a larger finite translation defect.

![Changes in Ward residuals](results/analysis_final/ward_changes.png)

A bounded resource-allocation calculation allows separate scalar/ghost alphas in $\{0,0.5,1.05\}$ and five scalar-budget fractions. For A, the selected grid allocation remains equal widths with alpha 1.05. B selects scalar alpha 1.05, ghost alpha 0.5, scalar width 512 and ghost width 170 at a nominal budget of 5120 features (5110 used). Its discovery error is 0.281930 and fresh error 0.187170. This improves the **coarse** common-alpha choice on some comparisons, but does not beat the finely optimized common-alpha discovery error, approximately 0.28064 at width 256. No additional allocation advantage is claimed over that stronger baseline.

Uniform regulator removal remains a different limit. The derivations give sufficient width growth in terms of the actual coefficient bounds and minimum separation. Along the explicit path $p_-=t$, $p_+=t^{-2}$ and $\epsilon=t$, a conservative sufficient width grows faster than $t^{-4}$ at alpha zero and 1.04, up to logarithmic factors; the corresponding exponent thresholds are 12 at alpha -2 and $20/3$ at alpha two. The finite path checks are saved and do not establish monotone convergence at their three moderate regulator values. The observed optimum at one finite annulus is not regulator-independent optimality.

The extended path calculation then reaches a regime where the fixed-alpha ranking **reverses**. It uses a Laplace-Bessel expression with explicit propagated ultraviolet bounds and the exact finite normalizer; a separate 65-digit calculation agrees at the checked full-bank values to $2.3\times10^{-15}$ relative. No annulus is silently replaced by infinity.

| Model | Path parameter | Alpha-zero width RMS | Alpha-1.04 width RMS |
|---|---:|---:|---:|
| A | 0.0125 | 0.00483202 | 0.00880464 |
| B | 0.0125 | 0.00532396 | 0.00973144 |
| A | 0.003125 | 0.0000204941 | 0.000540750 |
| B | 0.003125 | 0.0000224354 | 0.000578656 |

Here $p_-=t$, $p_+=t^{-2}$, $\epsilon=t$ and $m=\lceil t^{-4.25}\rceil$, where $t$ is the path parameter. Alpha is not retuned. The widths in this control are analytic evaluations, reaching about $4.43\times10^{10}$ at the last point; no claim is made that those networks were sampled. The finite-endpoint error bounds at the displayed settings are negligible compared with the ordering gap. Thus the improvement transfers to the two moderate held-out regulators, but **does not persist uniformly through regulator removal**. This comparison does not prove alpha zero globally optimal there.

![Regulator-dependent reversal](results/controlled_path/regulator_path.png)

## 7. Finite neural ensembles, noise and tails

The raw experiment generates the literal normalized fields, derivatives, all current terms and all 575 parent stress terms. It uses widths one, two and 256, alphas $-0.5,0,1.05,2$, separate pilot/production seeds, and 4096 production networks per cell. Entire per-network physical-bank arrays are retained. The measured pilot variance exceeds the requested full-bank uncertainty budget in these cells; production is capped and labelled accordingly. These data do **not** certify precise full-bank means or a raw-law MSE optimum. Exact small-width validation instead comes from independent feature-assignment sums and angular integration, supplemented by these explicitly noisy raw draws.

For the Cartan expectation, exact amplitude/angle integration and independent scalar integration give a practical finite-law estimator. The repeated-feature diagonal is retained. Production tests widths 2048 and 8192, alphas of both signs, zero, the near-selected choice 1.05 and the difficult boundary 2. Sample counts are chosen from a separate variance pilot, with saved batch means and tails. The exact Hermitian variance is derived and checked by an independent two-radius quadrature.

Alpha two exposes a failure of ordinary empirical uncertainty estimates. For A at width 2048, 16384 draws give a measured real variance only about 0.00145 times the exact real variance, which is approximately 127970. The missing contribution is from rare radii with very large compensating weights. All moments exist at the finite endpoints; that does not make a short pilot reliable. Subsequent parent boundary runs use an explicit diagnostic guard and remain labelled unresolved. Increasing an already inadequate boundary sample budget is not treated as proof of convergence.

The explicit rare-radius integral sharpens this diagnosis. At alpha two, momentum below 0.06 has probability $4.35\times10^{-9}$ per feature but contributes approximately 94% of the exact real variance. For B at width 8192, 16384 networks still contain only about 5.26 such features on average. The exact variance would require approximately $7.15\times10^8$ independent conditional networks to reach real standard error 0.005. This is a tail diagnostic, not a proposed brute-force run. Alpha 1.04 assigns about $8.26\times10^{-5}$ probability to the same radius interval, whose contribution to real variance is only about 0.15% at this width.

The first sampling run was stopped after its saved cells when this tail diagnosis justified changing the boundary allocation. `sampling_v2` resumes from those saved arrays with new seeds for remaining cells and records the revised guard. Completed data are preserved; interrupted partial work is not labelled a finished run.

All 44 cells are now complete: 98304 raw networks and 112544 independent conditional finite-network estimates. Away from alpha two, empirical/exact real-variance ratios range from 0.920 to 1.075, and all displayed real mean deviations are within 1.36 exact standard errors. These descriptive checks support the conditional estimator in the tested ordinary-alpha range; they do not supply simultaneous Gaussian confidence coverage. The final B alpha-two run at width 8192 used 16384 estimates and still measured only 0.396 of the exact real variance, confirming the unresolved-tail label.

The conditional-estimator noise and bias optima differ sharply:

![Bias and exact Hermitian noise](results/analysis_final/bias_noise.png)

At width 8192 and $S=2048$, the one-position Cartan bias minimum is near alpha 0.20 on the displayed grid, while its variance/MSE minimum is near 0.48. The full-bank bias optimum near 1.04 is a different objective. The plotted covariance is that of the stated conditional estimator. It is not the raw current-law covariance and supplies no full-law MMD conclusion.

## 8. Measured cost and bounded learning

The new matched-cost experiment requires Cartan finite-mean RMS bias at most 0.003 and exact RMS uncertainty at most 0.0015. It compares alpha zero, 0.48 and 1.04 using fresh measured production runs, after selecting a width/sample-count pair from the declared pilot grid. Generation, conditional integration and composite evaluation are timed. For this estimator, alpha 0.48 uses 2.30 times less production CPU time in A and 2.18 times less in B than alpha zero at the stated tolerance gates. Including the measured width-selection pilots reduces these factors to 1.04 for A and 1.67 for B; the direct-model gain is therefore negligible for a single execution that pays all these pilots. Both accounting choices appear in [the numerical tables](NUMERICAL_TABLES.md), alongside variance checks and sample counts. Offline coefficient derivation and alpha-search costs are not included in either execution-cost comparison.

The first timing pilot was too short for the host's CPU timer: some small batches returned zero CPU time. Those selections were rejected. The accepted version lengthens each pilot until at least 0.25 CPU seconds or its recorded batch cap, and requires a resolved positive time. Both CPU and wall time are saved. Concurrent CPU work can inflate wall time; this is one reason to report actual CPU work as well. These are observed costs for the stated estimator and hardware, not an architecture-independent speedup theorem.

The headline uses **one fixed regulator**. Two-cutoff generation and extrapolation are absent because the present question forbids them in the main finite-law metric. The old 3.12 and 81.6 factors are not reused. A conditional Cartan timing result also cannot be relabelled the cost of sampling every raw parent observable.

A separate bounded learning experiment fits one real gain, clipped to $[0.5,1.5]$, from the mean of finite-network Cartan observations. Within each frame, alpha zero and 1.05 use the same width 64, 512 draws per position, fixed same-regulator Gaussian targets, one training configuration, two untouched configurations and twelve independent repetitions. Held-out predictions use fresh finite-law draws.

| Model | Alpha | Untrained held-out MSE | Trained held-out MSE | Repetition SE of trained MSE |
|---|---:|---:|---:|---:|
| A | 0 | 0.0002279 | 0.0002854 | 0.0000629 |
| A | 1.05 | 0.002273 | 0.002740 | 0.000249 |
| B | 0 | 0.002995 | 0.004921 | 0.001062 |
| B | 1.05 | 0.16049 | 0.15406 | 0.00477 |

This task gives **no learning advantage** to the full-bank architecture choice. It is a narrower, finite-ensemble calibration result, not a claim about all neural training. The gain can fit one position while failing to repair position-dependent finite corrections. Smaller bias for one physical bank therefore does not imply faster learning or lower held-out loss for another task.

## 9. What is established, and what remains limited

Established exactly under the fixed-law/readout assumptions: alpha-independent elementary chiral and Hermitian covariances; the common Gaussian limit within each representation; finite inverse-width polynomiality; all retained powers in the bank; exact-zero controls; the all-alpha Cartan factor nine; the scalar alpha-zero theorem; and the explicit conditional-estimator variance formula.

Established numerically on the declared regulators and probes: nonzero-alpha full-bank improvements, the width-dependent minima, transfer to the two finite validation regulators and its eventual reversal on the controlled removal path, the absence of a common leading-vector zero on the scan, matched-precision estimator costs, and the stated bounded calibration outcomes. These rely on controlled finite numerical integration and independent checks, not a theorem of universal architecture optimality.

Unresolved or deliberately not claimed: a precise raw full-parent-bank sampling covariance or MSE optimum; reliable ordinary sample uncertainty at alpha two; global optimality over all real alpha; regulator-independent minima; a full neural-weight training advantage; a local/unitary CFT interpretation of finite-width corrections; and a universal compression statement from level-rank equivalence.

The earlier same-theory continuum interpretation survives. The earlier warning that kernels erase information about finite laws survives. The stronger architecture conclusion is task-dependent: **preserving the limiting covariance leaves substantial freedom to reduce finite composite-current bias, but the best choice changes when noise, resources or the learning target changes.**

## 10. Verification and references

The final targeted suite includes normalization, both sampling signs, the logarithmic alpha-zero limit, reference-momentum invariance, both kinds of covariance, direct angular Wick checks, explicit width-one/two/three assignments, all original Gaussian probes, Cartan and raising/lowering formulas, exact readout preservation, independent Hermitian variance integration, Bessel recurrence and Progress Relay lifecycle checks. Exact degree verification and every completed production stage have separate machine-readable records. See [reproduction and evidence](REPRODUCING.md).

Progress Relay uses the specified local package in the project environment. Live known/unknown-total, failure and cancellation scenarios connected and completed their bounded shutdown checks. Some longer numerical runs connected but did not confirm terminal flush; those flags are preserved and reported in the final evidence table. Numerical completion is separate from remote-display confirmation. Viewer display has not been claimed on the user's behalf.

Primary references are [Halverson, Maiti and Stoner, arXiv:2008.08601](https://arxiv.org/abs/2008.08601), [Bach, JMLR 18(21), 2017](https://jmlr.org/papers/v18/15-178.html), and [Zhang, arXiv:2604.27050](https://arxiv.org/html/2604.27050v1). Their assumptions and their relation to this result are discussed in the derivations. Project-specific claims are supported by the preceding [same-theory report](../REPORT.md), [finite-annulus report](../finite_annulus/REPORT.md), and the collaborator's fourth report, with its supplied-code limitation stated above.
