# Multirank WZW architecture selection: completed calculations and limits

This continuation establishes quantitative architecture-design rules across 29 ordered rank/level pairs, resolves a substantial part of the raw-noise problem, and executes finite neural training and depth controls. The main conclusion is task dependence: **the best spectral law for finite-width bias is generally different from the best law for raw sampling, conditional estimation, or learning**. Same-theory equivalence fixes the continuum current algebra; it does not identify finite neural laws, finite stress readouts, their fluctuations or computational cost.

The strongest general results are the Cartan $k^2$ correction law, a restricted $k^4$ resource lower bound, global positive-moment optimality theorems, finite-width optimum drift, and explicit locality/positivity obstructions. An alternative parent stress removes its cubic inverse-width correction, but fails to improve the original full-bank metric. Exact raw Cartan covariance rules out proposed small raw-ensemble budgets. Actual four-parameter neural training succeeds on a coupled response task; it does not establish universal spectral or cross-theory learning superiority.

This is a completed extended investigation with stated unresolved mathematical and computational limits, **not a claim that the entire architecture-selection problem is solved**. Dense exact covariance for all 104 original real outputs, global classification of every composite-bias minimum, and a statistically resolved A/B learning comparison against a common continuum target remain open after the reductions and executed tests described below.

## Reading guide and quantities used

The requested dense two-dimensional figures are now provided in the [301 × 301 width/alpha atlas](width_alpha_atlas/README.md), with a [self-contained visual gallery](width_alpha_atlas/index.html). This addition evaluates the saved finite-width readouts and does not change the results below.

Detailed derivations, commands and arrays are split into:

- [Conventions](CONVENTION_LEDGER.md) and [baseline hashes](BASELINE_MANIFEST.json).
- [Multirank algebra and finite readouts](algebra/REPORT.md), [pair registry](algebra/results/registry.json), [algebra handoff](algebra/HANDOFF.md).
- [Spectral, depth, allocation and locality mechanisms](mechanisms/REPORT.md).
- [Raw uncertainty, tails, MSE and population-mean training](noise/REPORT.md).
- [Regulator paths and controlled continuum error](REGULATOR_REPORT.md).
- [Literal finite-network response learning](learning/REPORT.md).
- [Progress Relay verification](progress/REPORT.md), [reproduction guide](REPRODUCING.md), and [collaborator summary](COLLABORATOR_SUMMARY.md).

Let $N$ be the physical matrix size, $k$ its positive integer level, $m$ features per elementary pool, and $S$ independent neural draws. A denotes direct $SU(N)_k$; B denotes its current factor in the full $SU(Nk)_1$ parent. Derivative order $d$, neural mixing depth $D$, polynomial degree, cumulant order and Wakimoto recursion depth remain distinct.

The following quantities were fixed before their associated selections. No separate A/B whitening is used.

| Quantity | Construction and interpretation |
|---|---|
| Finite-width bias | Exact finite mean minus the Gaussian mean at the same cutoff and for the same readout; isolate each power of $1/m$ |
| Original physical RMS | Euclidean norm of 52 complex scaled correlator errors divided by $\sqrt{104}$; absolute level retained |
| Rank-aware extensive/intensive errors | Fixed analytic generator/position scales; sum over components versus equal averaging across sectors; retain sector and worst-component errors |
| Continuum error | Compare the regulated mean against the common WZW current/Ward target, separately from width bias |
| Raw covariance | Real covariance of literal complex finite-network outputs, requiring conjugated moments |
| Conditional covariance | Covariance after explicitly integrating amplitudes/angles or other variables; a different estimator of the same finite mean |
| Mean-estimator MSE | Squared width bias plus the chosen estimator's variance trace divided by independent sample count |
| Response geometry | Target projection onto the finite Jacobian column space, its condition number, output response-kernel drift and actual optimizer-gradient covariance |
| Learning evidence | Independent complete training repetitions, fresh draws/positions, fixed improvement threshold and multiplicity correction |
| Resource cost | Full pool features and parameters, estimator integrations, compilation, selection, generation, fitting and inference; analytic costs separated from executed timings |

For realified output $Y$, mean $\mu_m$, fixed positive metric $W$ and Gaussian target $\mu_\infty$, the fundamental unbiased-mean formula is

```math
\mathbb E\|\widehat\mu-\mu_\infty\|_W^2
=\|\mu_m-\mu_\infty\|_W^2
+\frac{\operatorname{tr}(W\Sigma_{\rm est})}{S}.
```

Here $\|v\|_W^2=v^TWv$, $\widehat\mu$ is the independent sample mean, and $\Sigma_{\rm est}$ is the covariance of its actual per-draw estimator. Connected correlators require the different nonlinear/U-statistic variance formula derived in the noise report. A neuron-index subtraction targeting the Gaussian mean is not relabelled an unchanged finite-network observable.

## 1. Baseline and physical conventions retained

The work continues commit 293b780715a00465b19d1909d7e1b0c6908d928d without resetting it. The independent direct-action program at repository root and unrelated working changes are outside this campaign. CPU was used throughout; disabled accelerators were not queried.

The working manuscript WZW.tex was read only. Its unchanged SHA256 is 88905fdab37128aa4c4dde48e0ea8fed6f21a7dfc730ad7ccbf6577e6333e91b. The prior manuscript/canonical discrepancy ledger remains authoritative: shared versus independent species frequencies, expectation subtraction versus affine normal ordering, ghost normalization and background-charge conventions have not been silently identified. No newly supplied collaborator implementation beyond the located reports was assumed to exist.

On fixed positive endpoints the canonical family is

```math
L_\alpha=\int_{p_-}^{p_+}(p/p_0)^{2\alpha}e^{-\epsilon_p p}\frac{dp}{p},
\qquad
P_\alpha(p,\theta)=
\frac{(p/p_0)^{2\alpha}e^{-\epsilon_p p}}{2\pi L_\alpha p}.
```

The density is relative to $dp\,d\theta$; $p_-,p_+$ are endpoints, $p_0$ a reference momentum, $\epsilon_p$ momentum damping and $\theta$ the uniform angle. Every feature has compensator $\sqrt{L_\alpha}(p/p_0)^{-\alpha}$, with the canonical scalar factor two and complex ghost prefactors. Distinct scalar and ghost pools are independent; the two ghost outputs within a pair are coupled. Changing $\alpha$ preserves all elementary chiral and Hermitian covariances, but changes finite higher moments.

Thirty-three baseline tests and the independent final-check replay passed. They reproduce width-8192 original-bank biases 0.00272510/0.00866797 near alpha 1.046/1.040, versus 0.0547445/0.311807 at zero. Direct $TT$ has inverse-width degree one; baseline parent $TT$ degree three. The Cartan factor nine and the regulator ranking reversal survive. The original finite-cutoff continuum errors, about 4.92/4.17, remain much larger than those width biases.

The actual comparison is within one theory:

```math
\operatorname{Com}\!\left(L_N(\mathfrak{su}(k)),
L_1(\mathfrak{su}(Nk))\right)=L_k(\mathfrak{su}(N)).
```

The symbols $L_\ell$ denote simple integrable vacuum affine algebras. [Ostrik–Sun's vacuum branching result](https://arxiv.org/pdf/1208.5131) supplies the needed positive-integer-level/simple-quotient hypotheses. The full parent can contain extension summands; it is not simply the bare tensor product. Swapping $N,k$ defines a second within-theory comparison. Recursive Wakimoto currents and affine normal products follow [de Boer–Feher, Section 5.3](https://arxiv.org/pdf/hep-th/9611083), including derivative terms and quantum shifts. Auxiliary indefinite zero norm alone is never the proof of physical equivalence.

## 2. Executed multirank scope

All 29 requested ordered pairs have executed coefficient results.

| Scope | Pairs | What is completed |
|---|---|---|
| Identity controls | (2,1), (3,1) | Exact direct/parent agreement |
| Core | (2,2), (2,3), (3,2), (2,4), (4,2), (2,5), (5,2), (3,3), (2,6), (6,2), (3,4), (4,3) | Full current/stress polynomial construction, exact algebra checks and a rank-aware selected physical bank |
| Extension | (2,7), (7,2), (2,8), (8,2), (4,4), (3,5), (5,3), (3,6), (6,3), (2,9), (9,2), (4,6), (6,4), (3,8), (8,3) | Exact Cartan reduction through connected fourth moments and tensor-embedding checks, reaching parent $SU(24)$ |

The core banks contain the full Cartan span, a dense direction, mixed Cartans, multiple root directions, a three-root cycle when available, and $TJ,TT,TJJ$. They are not every entry of every color tensor. Extension banks are explicitly Cartan sectors, not renamed small-$SU(2)$ full-rank results.

Every pair has 61 alpha values, two position configurations and analytic width evaluations. Parent compilation is shared where $Nk$ agrees. The first large expansion exposed a cache retaining about 27 GB; completed checkpoints were preserved, cache lifetime bounded, and the largest remaining sectors evaluated with the exact diagonal reduction. The reduction was checked against generic independent-pool compilation on whole independent pairs. Quadrature refinement across all pairs agrees within $2.87\times10^{-14}$ under the stated relative-or-unit scaling.

![Declared-grid pair minima](algebra/analysis/alpha_star_atlas.png)

For rank $r$, pool count is $F(r)=(r-1)(r+2)/2$. A pool feature has four real random parameters. Equal width therefore costs $mF(N)$ versus $mF(Nk)$ features; equal width is not equal resources. In the completed core selected banks, direct realizations have smaller optimized width bias at every tested equal-total-feature budget. That is a deterministic width-bias finding, not a raw-noise or learning speedup.

## 3. General mechanisms determining alpha

For a coincident real directional derivative of order $d$, its positive scalar feature moment of order $2q$ has alpha dependence

```math
M_{2q,d}(\alpha)\ \propto\
L_\alpha^{q-1}L_{qd-(q-1)\alpha},
\qquad q\ge2.
```

The omitted factor is positive and alpha-independent. Strict log-convexity of $L_\alpha$ proves the unique global optimum $\alpha=d$ for nondegenerate finite annuli. This extends to every positive even order; it says nothing automatic about neural depth or the absolute value of a connected cumulant. An explicit eighth-cumulant counterexample has zeros away from the positive-moment optimum.

For a real ghost projection at the origin the half-power momentum factor shifts the positive-moment optimum to $d+1/2$. Away from the origin, angle and radius couple: an executed undifferentiated case selects 0.487406 rather than 0.5.

The original full physical bank has a leading coefficient vector $c_1$ and subsequent $c_2$. If $a_0$ is a nondegenerate minimum of $F_0(\alpha)=\|c_1(\alpha)\|_W^2$, then

```math
\alpha_*(m)=a_0-
\frac{2\,\partial_\alpha\langle c_1,c_2\rangle_W|_{a_0}}
{mF_0''(a_0)}+O(m^{-2}).
```

The inner product uses the same fixed metric. The independently derived predictions are $1.0462542756-0.8652897455/m$ for A and $1.0397923411-2.6529063094/m$ for B. Six withheld widths verify the predicted second-order remainder. Degenerate minima, vanishing leading vectors and boundary minima require separate analysis.

Full-bank finite-width bias is proved coercive in both alpha tails at the fixed main annulus: an included Cartan component has nonzero endpoint coefficients certified with rational Bessel-series remainders. Thus it attains a finite minimum. This does **not** certify the global identity or uniqueness of its interior minimizer.

A different positive two-derivative task admits a stronger global result. The best power law gives objective 343.2303 and a globally enclosed minimizer in [0.497,0.502]. A positive mixture of alpha-zero and alpha-one laws gives 200.2978, only 0.789% above the variational lower bound 198.7291. All have the appropriate covariance-preserving compensator. This is improved positive architecture design; changing a law without compensation would be a different covariance problem. The relation to nonuniform random features is contextualized by [Bach's quadrature/random-feature analysis](https://jmlr.org/papers/v18/15-178.html), not used to assert optimality for nonlinear WZW composites.

[Zhang's scalar architectural analysis](https://arxiv.org/abs/2604.27050) motivates distinguishing bias and noise. Its alpha convention has the opposite sign in the corresponding massless power-law specialization. Its scalar optimality statement is not a theorem about separated Wakimoto currents.

## 4. Group amplification and finite readout improvement

For a traceless real diagonal generator $h$, let $w_{ij}=h_j-h_i$ be its positive-root weights. Tensor embedding repeats every nonzero physical root $k^2$ times. Therefore every root power tensor obeys

```math
S_q^B=k^2S_q^A,\qquad
S_q(h^{(1)},\ldots,h^{(q)})
=\sum_{i<j}\prod_{a=1}^q(h_j^{(a)}-h_i^{(a)}).
```

This exact counting law generalizes to unseen pairs. Scalar higher-power tensors have additional basis dependence; full higher current cumulants need not obey the same ratio. Under identical independent pool laws and equal width, the exact two-current Cartan correction has ratio $k^2$, giving the earlier factor nine.

With one common nonzero ghost correction $c_g$ and active widths $m_e$, the bias is $c_g\sum_e w_e^2/m_e$. For a fixed active-ghost feature budget $M=\sum_e m_e$,

```math
\sum_e\frac{w_e^2}{m_e}\ge
\frac{(\sum_e|w_e|)^2}{M}.
```

Continuous widths proportional to $|w_e|$ attain the bound. Replication multiplies its numerator by $k^4$. This is a rigorous restricted-class bias/resource statement. Separately, conditional sampling has an asymptotic $k^4$ active-work law under its own leading-variance assumptions. Neither is a universal raw stochastic speedup. All 232 conditional unequal-width allocation cases were executed with numerical convexity and supporting-plane checks.

For parent stress, retain baseline coset $T_C$ and form physical Sugawara $T_S$ from the **same** embedded currents with full affine normal products. The simple quotient identifies them, while their auxiliary polynomials differ. The admissible finite family is $T_\eta=(1-\eta)T_C+\eta T_S$, $0\le\eta\le1$.

The cubic $TT$ correction has exact factor $(1-2\eta)^2$ in eight independently completed pairs. At $\eta=1/2$ it vanishes before integration; degree three becomes degree two. Pure physical Sugawara retains degree three. Exact core coefficient catalogues also reveal a common group factor $N(N-1)k(k-1)/[2(N+k)^2]$. Exhaustive proof of that complete recipe identity for all ranks remains open.

The full-bank consequence is unfavorable:

| Original B bank, alpha 1.04, width 8192 | Coset | Midpoint | Physical Sugawara |
|---|---:|---:|---:|
| Width RMS | 0.00866797 | 0.00871215 | 0.00926233 |
| Fresh positions, original 52 components and fixed metric | 0.00950278 | 0.00963180 | 0.01001513 |

The three additional fresh patterns are checked separately: their RMS also worsens, from 0.00331552 to 0.00488467 at the midpoint. Midpoint $TT$ improves, but $TJJ$ worsens. Finite-cutoff Ward residuals rank these lifts differently again. A paired literal-network check also finds much larger empirical $TT$ noise for the midpoint, but its uncertainty bound is too loose to certify that variance ratio. The degree cancellation is real; an all-purpose finite architecture improvement is not established.

## 5. Raw noise, rare events and cost

Conjugated feature partitions produce an exact full eight-real-dimensional covariance for the original four complex Cartan probes, including all off-diagonal position terms. The raw covariance and conditional covariance are derived independently, and their positive omitted difference implements

```math
\Sigma_{\rm raw}=
\mathbb E[\operatorname{Cov}(Y\mid\mathcal R)]
+\operatorname{Cov}(\mathbb E[Y\mid\mathcal R]),
```

where $\mathcal R$ is the retained radial frequency collection. Conditional covariance is not reported as raw covariance.

At Gaussian infinite width the principal trace divided by the **full-bank** denominator 104 is 171.52242 for A and 6749.63849 for B. Thus RMS sampling uncertainty 0.003 requires at least 19,058,047 and 749,959,833 independent raw networks, respectively, before adding other current/stress components. At one million draws this subspace alone gives RMS at least 0.01310/0.08216. These are necessary counts for the specified independent raw sample mean and evaluated settings, not lower bounds against arbitrary estimators or all architectures.

A substantive full-bank attempt provides analytic positive envelopes for every original output, complete fresh empirical 104-by-104 covariance matrices, and finite-sample matrix-error bounds. The envelopes are too loose to resolve the entire population matrix, but the exact principal block already rules out the stated tight raw budget. No diagonal approximation substitutes for the missing dense result.

![Raw noise versus conditional integration](noise/figures/raw_noise_floor.png)

There are 16,384 newly sampled literal full-bank networks across four model/alpha/width cells. At alpha 0.5 their empirical Cartan traces agree with exact values to about 1–2%; at alpha two the empirical/exact ratios collapse by factors up to hundreds of millions. Finite moments exist: rare-event coverage is the failure.

For B at alpha two, width 8192, the band $p\in[0.03,0.045]$ appears in only about 0.0001163 of networks yet carries 96.05% of the centered second moment. Independent feature count respects coupled ghost outputs. Conditional amplitude/angle integration reduces the dangerous repeated-feature contribution to a bounded radial integrand. Four independent batches of 262,144 correctly weighted proposal draws preserve the alpha-two target law and achieve maximum observed relative error $3.31\times10^{-6}$; simultaneous Hoeffding intervals of about 1.04% relative radius contain the exact integral. The guarantee is for that integrated repeated-feature moment, not an unbounded raw-network output or the entire full-bank covariance.

Raw Cartan MSE optimization checks 401 alpha values and every integer width through 65536, excludes larger widths for those grid alphas by a variance lower bound, and performs bounded continuous refinements. At total feature budget $10^8$, selected designs are A alpha 0.3421, width 8, restricted RMS 0.007565; B alpha 0.3275, width 5, RMS 0.10981. The full model pool counts are charged. These are analytic allocation designs, not executed million/billion-network runs or global all-alpha certificates.

At the controlled path-I cutoff where both realizations have continuum RMS below 0.00025, a separate closed Gaussian calculation requires at least $1.61\times10^{28}$ A or $6.46\times10^{29}$ B raw draws for sampling RMS 0.001, from Cartan coordinates alone. This sharpens the common-target feasibility obstruction; it is not an executed ensemble or an optimality statement over all finite laws.

The Gaussian raw noise under regulator removal depends on both rank and level. For the normalized first simple-root Cartan, the leading B/A variance ratio is

```math
\left[\frac{k(3Nk+1)}{3N+k}\right]^2,
```

under the separated-point and controlled-cutoff hypotheses in the noise derivation. This supplies a concrete counterexample to treating every stochastic ratio as $k^4$.

## 6. Positive architecture design, depth and regulator tradeoffs

Species-specific exponents and widths were optimized using the full multivariate coefficient expansion in a declared bounded domain, frozen before fresh validation.

| Model | Scalar/ghost alpha | Scalar/ghost width | Full features | Fresh width RMS | Common-law fresh RMS |
|---|---|---|---:|---:|---:|
| A | 1.296209 / 0.903762 | 201 / 311 | 512 | 0.085080 | 0.086915 |
| B | 1.299382 / 0.708157 | 415 / 203 | 5120 | 0.197013 | 0.299985 |

This is an attained within-model improvement, modest for A and about 34.3% for B on this holdout. A/B budgets differ, some sectors worsen, and noise/learning optimality does not follow. Selection CPU cost is recorded separately, about 20.70/25.86 seconds.

Actual independent Gaussian matrix layers preserve the common joint elementary covariance but change finite laws. If hidden layer $j$ has width $n_j$, the one-pool $2q$ moment multiplier at depth $D$ is

```math
A_q(D)=\prod_{j=1}^{D}\prod_{\ell=0}^{q-1}
\left(1+\frac{2\ell}{n_j}\right).
```

Here $q$ is half the even moment order, not a field label. At equal hidden widths $m$, the fourth multiplier is $(1+2/m)^D$. There are 98,304 actual matrix-network draws at depths 0,1,3, with fourth moments within 1.64 exact standard errors of the predictions. A fixed hidden bottleneck prevents the usual Gaussian limit. An exactly function-law-preserving refactorization leaves statistics unchanged. A nonlinear amplitude rotation also preserves the Gaussian law exactly, whereas applying it pointwise to spatially correlated fields changes their kernel; 262,144 draws validate that negative kernel-matching control.

Two genuinely different regulator paths show moving optima and explicit ranking reversal. The finite-domain absolute minimax choice is alpha 0.18; relative-regret choices are 0.40/0.38. Exact rational power bounds prove sufficient common width growth $m=\lceil t^{-6.25}\rceil$ on alpha interval [-0.2,1.2] for the chiral bank. Continuum RMS eventually falls below 0.00025 for both realizations, but at analytically evaluated, enormous widths. This is a convergence result, not feasible raw sampling. Raw variance has a separate, more demanding joint-limit analysis in the noise report.

## 7. Learning conclusions

The [literal response experiment](learning/REPORT.md) trains four shared, normalized, non-Gaussian amplitude-shape parameters while preserving every elementary covariance. It uses finite Fourier networks and unchanged physical readouts, not an exact-expectation forward pass. Its teacher shares each sampled random input with the student, so this is stronger supervision than quantum mean labels.

All 240 fits pass the fixed empirical fresh-loss improvement threshold; preconditioned fits recover the teacher parameters to machine precision. A 12-of-12 success record yields a one-sided 95% lower success probability 0.7791 for the randomized training-and-finite-validation procedure, or 0.6070 simultaneously across all 20 groups. This is not a population-loss certificate for unbounded outputs. Conservative comparison across alpha arms finds no 5%-significant advantage after multiple comparisons; the strongest ordinary comparison narrowly misses, at adjusted probability 0.05078.

An additional [population-response bound](mechanisms/POPULATION_RESPONSE_BOUNDS.md) propagates recovered parameter errors through exact finite-law moment envelopes. Under an explicit $10^{-14}$ parameter-enclosure assumption, all A bounds are below $2.38\times10^{-14}$ and three B arms below $1.38\times10^{-9}$; B bank-bias remains inconclusive. The inequality is rigorous, while its floating evaluation and enclosure assumption are not an interval-training certificate.

True output response-kernel drift, target accessibility, optimizer-gradient covariance, transported coordinates and all-phase cost were independently checked. Two original diagnostic errors were corrected in a full replay, preserving original arrays. The output kernel changes appreciably, so a fixed-kernel training interpretation is not imposed.

A separate three-parameter **population-mean** task uses a sampled finite-frequency conditional current estimator and independent exact labels/checks. Its architecture, optimizer repair, fresh runs and limitations are described in the noise report. It changes a genuine positive radial-dependent amplitude law, and remains an estimator-based mean task rather than literal raw single-network supervision. Its within-representation Gaussian targets are not silently equated between A and B. This radial-amplitude experiment changes elementary covariance; matching selected Cartan means does not prove preservation of the full current algebra or stress Ward relations.

The repaired population study completes 144 bounded trust-region fits: A/B, three alphas, canonical/perturbed starts and 12 independent repetitions. Every fit converges and lowers its sampled training objective; all 144 fresh-mean checks lie within the stated simultaneous Chebyshev bounds. All 72 perturbed starts improve the independently integrated fresh population mean. Canonical starts improve only 11 of 72 individual fits, and their group-average fresh mean error worsens in all six cells.

| Alpha | A canonical fresh MSE | A sampled-trained mean MSE | A exact-quadrature-trained MSE | B canonical fresh MSE | B sampled-trained mean MSE |
|---|---:|---:|---:|---:|---:|
| 0 | $2.22480\times10^{-6}$ | $5.1460\times10^{-5}$ | $1.44069\times10^{-6}$ | 0.000180209 | 0.000764429 |
| 0.48 | $3.03966\times10^{-6}$ | $3.1020\times10^{-5}$ | $3.38650\times10^{-6}$ | 0.000246212 | 0.000600504 |
| 1.04 | 0.000547714 | 0.000733116 | 0.000521065 | 0.04436481 | 0.04612099 |

These losses use the eight-real Cartan metric $I_8/8$, not the full-bank $I_{104}/104$. The competing exact-quadrature fit uses the same parameter family, training positions and bounds; twelve such fits were executed separately. Its B population losses are exactly 81 times A's because the same shared-law residual is multiplied by nine. It improves alpha-zero fresh MSE by 35.25%, while alpha 0.48 worsens by 11.41% even without sampled training noise. Thus finite-sample fitting explains part of the failure, and restricted-family/position transfer explains another part. All reference fits converge, with independent integral agreement below $5.5\times10^{-15}$. The sampled campaign used about 869.3 CPU seconds, and the twelve reference fits about 2.28 seconds; unequal fit counts and access to exact integration prohibit treating that quotient as an architecture speedup.

The evidence supports successful learning in specified low-dimensional neural families and improved physical mean estimation. It does not yet establish a general rule that lower initial full-bank bias predicts faster or better learning, or a matched-continuum level-rank compression advantage.

## 8. Effective interactions and impossibility results

The finite-dimensional real characteristic functional has a controlled cumulant expansion. After restricting to the positive covariance support, the leading fourth correction gives a formal amputated interaction. [Halverson, Maiti and Stoner](https://arxiv.org/abs/2008.08601) motivate this viewpoint; a finite cumulant truncation is not automatically a global positive density or a real-source generating function.

Executed obstructions are stronger than merely declining a local interpretation:

- The scalar connected fourth kernel at distant squared-field insertions retains at least $8L_0^2/m$ in the Gaussian-amplitude class, violating cluster decay at fixed width.
- Its repeated-feature Fourier support has extra momentum delta constraints beyond total conservation. Under a regular finite local-derivative-vertex hypothesis, that support is incompatible with the claimed local interaction.
- Ghost sum-of-position terms produce explicit origin dependence on unused probes. A jointly translation-invariant action, measure and state cannot produce those literal observables.
- Physical radial Gram conditions fail Hermiticity at the finite Gaussian regulator; additional finite-width examples have negative Hermitian-part eigenvalues. Auxiliary sampling Gram positivity remains intact. Neither observation contradicts unitarity of the continuum simple quotient.

There is also an attainable positive-design lower bound. Within iid cosine features, uniform independent phase and independent symmetric amplitudes with variance one, no positive radial/amplitude redesign cancels both the coincident and distant-cluster scalar fourth-cumulant corrections. The best worst magnitude is

```math
\frac{12L_0^2}{5m}.
```

It is attained at alpha zero with amplitude fourth moment $8/5$, using probability $3/8$ at zero and $5/16$ at each of $\pm\sqrt{8/5}$. The Gaussian-amplitude subclass has optimum $8L_0^2/m$. This is a constructive improvement and impossibility theorem in a declared class; it is not universal across arbitrary correlated features or changed physical readouts.

## 9. What survives, what changed, and what remains

The original finite-width coefficients, Cartan benchmark, alpha-independent elementary covariances, and main-regulator bias improvements survive independent replay. Their scope is sharpened: these are not raw-noise improvements, continuum-error reductions or general learning guarantees. The failed one-gain experiment is not reinterpreted as success.

New general laws explain unseen Cartan pairs, positive derivative tasks and genuine random-depth moments. New finite-readout and spectral-family constructions show that admissible design freedom matters. Counterexamples prevent transferring a degree cancellation, a single-sector optimum, a covariance identity or a scalar-noise theorem to an entire current/stress task.

| Milestone | Executed result | Remaining scope |
|---|---|---|
| M1 | Baseline reproduced; core current/stress compiler and banks executed | Full color-tensor enumeration not claimed |
| M2 | All extension pairs, root laws, eight-pair lift checks, allocation and depth mechanisms | Arbitrary-rank exhaustive lift identity remains conjectural beyond checked catalogues |
| M3 | Exact raw principal matrices, full-bank bounds/empirical matrices, tail-controlled integration and restricted cost designs | Dense exact full-bank covariance and sharp stress-noise optimization remain unresolved |
| M4 | Two regulator paths, explicit common continuum budget, response learning and population-mean training with executed repair | No resolved cross-A/B common-continuum learning advantage |
| M5 | Locality/positivity obstructions, positive-class lower bound, independent reviews and end-to-end checks | No universal architecture ordering or global composite-alpha classification |

The next scientifically justified choice depends on the intended target. For estimating current means, use the exact group reduction and conditional integration, with explicitly charged work and the appropriate covariance. For designing a finite neural prior, preserve the full selected physical bank and optimize species laws/widths; do not select a stress lift from $TT$ alone. For learning, specify the population target and inference object before treating any prior metric as predictive.

Numerical outputs, source hashes, failures, repaired runs and commands are preserved. Remote progress had successful live lifecycle tests and many confirmed flushes, but intermittent protocol rejection remains unresolved; numerical completion and viewer confirmation are not conflated.
