# AG6 consistency review: current correlators, probability laws, and learning

Date: 14 September 2026. Scope: the supplied AG6 archive and its finite Gaussian current construction. This is a follow-up to Phase 1, not a certification of a continuum WZW neural-network ensemble.

## Findings and quantities to retain

The reduced cubic invariant is correct. The same-ensemble mean tangent identity can also be established. However, the supplied sampler has a negative chiral level in the conventions stated in its own specification. Its positive probability law is additional information that the chiral correlators do not uniquely determine. The connected fourth tensor at distinct Cauchy probes contains no independent symmetric-tensor contribution: it reduces to two products of antisymmetric structure constants.

The following quantities are the useful additions or corrections to the Phase 1 catalogue. Detailed constructions, definitions, and derivations follow below.

| Quantity | Construction | What it establishes | Limitation and reference |
|---|---|---|---|
| Pseudocovariance and Hermitian covariance | Calculate both nonconjugated and conjugated current products from the same sampler | Separates chiral OPE information from ordinary complex probability geometry | Neither matrix should silently replace the other; Sections 2–3 |
| Real covariance and its support | Stack real and imaginary parts; use the covariance on its exact support | Gives the matrix appropriate to positive Gaussian whitening and real-output learning | The complete square-probe field has one null direction per color; Section 3 |
| Reduced color cubic norm | Remove the spatial three-point factor, normalize the color metric, and divide the squared tensor norm by the number of generators | Gives the exact ratio-sensitive statistic $2N/K$ | This is not the norm of the entire real-whitened probability tensor; Section 4 |
| Matched cubic coefficient | Contract sampled mixed currents against the known antisymmetric tensor before estimating the expectation | Measures the coefficient with much less noise than estimating every tensor entry and squaring | Uses known Lie structure; this is a structural diagnostic, not an independent discovery of that structure; Section 7 |
| Fourth connected tensor in an independent invariant span | Use the six cyclic traces, then the Cauchy identity | Gives a fourth-order consistency relation and explains the scalar redundancy | A redundant fit containing symmetric tensors does not prove independent symmetric content; Section 5 |
| Mean real Jacobian Gram | Differentiate the actual quadratic readout with respect to standardized real Gaussian variables | Recovers twice the real covariance for this degree-two Gaussian construction | This is an ensemble mean in specified coordinates, not an automatic trained NTK statement; Section 6 and [Jacot et al.](https://arxiv.org/abs/1806.07572) |
| Exact characteristic function | Evaluate a determinant of the Hermitian quadratic-form matrix for each real Fourier direction | Compares the selected positive laws without Monte Carlo error | A finite Fourier grid is not a complete distance, and the selected laws depend on the representation; Section 8 |
| Whitened real cubic norm under a similarity change | Preserve all holomorphic trace cycles while changing the Gaussian readout, then whiten each real covariance | Demonstrates that even the complete holomorphic hierarchy need not determine ML prior geometry | This is a counterexample within finite stochastic representations, not a no-go theorem for NN-WZW; Section 9 |
| Target covariance and attainable cubic regression risk | Specify a prior-label target and compute the mean and variance of one mixed cubic feature | Demonstrates a precise learning consequence of information beyond second moments | The target is a label of the finite prior, not a conformal block; Section 10 |

## 1. Inputs, provenance, and what was executed

The input is `NN-WZW-integration-pre-discovery-levelrank-verifiers.zip`, 3,689,613 bytes, SHA-256:

```text
f6ba0c229998d02688417ac365cf4e032435fba2f7bca068c2f1f7fe2352b473
```

The archive contains 336 files. It was extracted into the separate `ag6_review/source` directory. The original archive and extracted file contents were preserved. `archive_manifest.json` records every extracted file hash. The saved AG6 summary records Git head `07720af2ff60e87cf4ec6c92f7ab4a4585aebb7c`; the archive hash, rather than that reported head alone, identifies the material actually reviewed.

Read in detail: `nnwzw/geometry/higher_moments.py`, the AG6 runner and tests, AG6 specification, status, controls and numerical summaries, the older tangent construction, and the relevant capacity definitions. The affine runner named `experiments/run_sun_neural_affine_current_certification.py` is absent from this archive. Its asserted positive-level convention is nevertheless explicit in the supplied AG6 specification and implementation docstring, and can be compared with the sampler directly.

Two independent mathematical reviews were performed in addition to the implementation review. Their notes are in `INDEPENDENT_MATH_REVIEW.md` and `INDEPENDENT_PROBABILITY_REVIEW.md`. Agreement among reviews is evidence of cross-checking, not external certification of the physics.

Executed on CPU:

- All 97 original AG6 tests, unchanged: pass.
- Seventeen additional mathematical and offline Progress Relay checks: pass.
- Independent matrix calculations for ranks 2 through 6, a finite-difference Jacobian check, full real covariance calculations, and exact characteristic functions.
- Four fresh current ensembles: two choices of rank and channel count, each with two independent seeds and 262,144 draws per seed. Total: 1,048,576 draws.
- Twenty-four polynomial logistic fits, with separate training and test observations, covering degrees one through three, two channel comparisons, and four seeds.
- A separate repair using one symmetry-defined cubic feature: eight training experiments and 1,600,000 held-out observations in total, plus exact population risk calculations.

The numerical protocols and source hashes were saved before their respective validation runs. The second protocol was written after the first learning result; it is explicitly a follow-up, evaluated on new seeds. Exact Lie-algebra formulas are benchmark and diagnostic inputs here. These files are not production estimators for the separate direct compact WZW program.

## 2. The actual finite probability law

Let $N$ be the fundamental matrix dimension, $K$ the positive integer number of independent channels, and $M$ the number of distinct probe positions $z_m$. Let $a=1,\ldots,D$ label generators, where $D=N^2-1$. Hermitian generators satisfy

```math
\operatorname{tr}(T^aT^b)=\frac12\delta^{ab},
\qquad [T^a,T^b]=if^{abc}T^c.
```

Here $f^{abc}$ are real antisymmetric structure constants, $\delta^{ab}$ is the Kronecker delta, and a dagger denotes conjugate transpose. Repeated Lie indices are summed when they occur in products. The imaginary unit is $i$.

AG6 draws independent circular complex Gaussian coordinates $\eta_{r,i,m}$ of mean zero and unit Hermitian variance, where $r$ labels channels and $i$ labels fundamental color. Its finite propagator and normalized currents are

```math
A_{mn}=\begin{cases}(z_m-z_n)^{-1},&m\ne n,\\0,&m=n,\end{cases}
\qquad
\widehat J^a_m=\frac1{\sqrt K}\sum_{r,i,j,p}
\overline\eta_{r,i,m}(T^a)_{ij}A_{mp}\eta_{r,j,p}.
```

The unnormalized current is $J=\sqrt K\,\widehat J$. This is an ordinary positive Gaussian probability measure with complex-valued outputs. In particular, the earlier concern that no positive sampler had been specified is resolved by the supplied AG6 files. This sampler is distinct from the older construction $\psi^\dagger T^a\psi$ with a real symmetric positive spatial covariance.

For compact notation let $E_m$ be the $M\times M$ matrix projecting onto probe $m$, and let $\otimes$ denote a tensor product. Flatten color and probe coordinates within each channel and define

```math
B_{a,m}=T^a\otimes(E_mA),
\qquad
\widehat J^a_m=K^{-1/2}\sum_r\eta_r^\dagger B_{a,m}\eta_r.
```

All these matrices are traceless, so the current means are exactly zero. For any list of $n$ such matrices $B_1,\ldots,B_n$, the connected nonconjugated cumulant is

```math
\kappa_n(\widehat J_1,\ldots,\widehat J_n)
=K^{1-n/2}\sum_{\pi\in S_{n-1}}
\operatorname{tr}(B_1B_{\pi(2)}\cdots B_{\pi(n)}).
```

$S_{n-1}$ denotes permutations of the remaining $n-1$ indices while index one stays fixed. This follows by expanding the logarithm of the Gaussian quadratic-form generating determinant. It proves channel scaling exactly. It is not a derivation of finite neural-width corrections: AG6 has Gaussian coordinates at a finite list of probes and contains neither the original annular weight sampler nor a width-extrapolation experiment.

## 3. Two second moments, one sign mismatch, and a singular full covariance

Define the pseudocovariance $P_{am,bn}=\mathbb E[\widehat J^a_m\widehat J^b_n]$ and Hermitian covariance $C_{am,bn}=\mathbb E[\widehat J^a_m\overline{\widehat J^b_n}]$. Direct Gaussian contraction gives

```math
P_{am,bn}=-\frac12\delta^{ab}A_{mn}^2,
\qquad
C_{am,bn}=\frac12\delta^{ab}\delta_{mn}
\sum_p|A_{mp}|^2.
```

The squared entry in $P$ is a complex square, not an absolute square. Both expressions are independent of $K$ after normalization. They agree with AG6's own `exact_projected_covariance` implementation. The old spatial covariance used in AG1/AG3 is not either of these matrices in general.

For the unnormalized current the double-pole coefficient is negative. Its simple-pole commutator and cubic sign are consistent with that negative coefficient. The supplied specification instead asserts a positive coefficient. Matching the commutator alone did not check the full convention. The standard bosonic bilinear construction has this negative level; compare [Gaiotto and Rapčák, Appendix A.3.2, equation A.38](https://arxiv.org/pdf/1703.00982). Fermionic constituents change Wick signs, but replacing the probability sampler with Grassmann variables would require a new sampling interpretation.

A direct numerical example avoids any terminology dispute. At $z_0=1$, $z_1=i$, for any unit-normalized generator, the actual normalized product has expectation $-i/4$, whereas the claimed positive-level convention requires $+i/4$. Fresh sampling agrees with the negative sign. Multiplying all currents by $i$ flips the double pole but also changes the simple-pole convention, so it is not a repair that preserves the stated algebra unchanged.

For learning with real data vectors, stack the real and imaginary parts of every current into $R$. Introduce Hermitian quadratic-form matrices

```math
H_{2\alpha}=\frac{B_\alpha+B_\alpha^\dagger}{2},
\qquad
H_{2\alpha+1}=\frac{B_\alpha-B_\alpha^\dagger}{2i},
\qquad
\Sigma_{uv}=\operatorname{tr}(H_uH_v).
```

$\alpha$ is a flattened color-and-probe index; $u,v$ label real coordinates. The real covariance is $\Sigma=\mathbb E[RR^T]$. Its blocks are obtained from $C$ and $P$: real-real is $\operatorname{Re}(C+P)/2$, imaginary-imaginary is $\operatorname{Re}(C-P)/2$, and real-imaginary is $\operatorname{Im}(P-C)/2$.

At the four square probes $1,i,-1,-i$, the eigenvalues per color are

```math
0,\quad\frac18,\quad\frac14,\quad\frac14,
\quad\frac38,\quad\frac38,\quad\frac12,\quad\frac58.
```

Thus the complete real field has rank $7D$ in dimension $8D$. For $N=2$, this is rank 21 in dimension 24. The zero mode is structural: on the unit circle, $\operatorname{diag}(z_m)A$ is Hermitian and therefore

```math
\operatorname{Im}\sum_m z_m\widehat J^a_m=0.
```

Full whitening must be defined on this support. In contrast, AG6's particular six-dimensional mixed projection can have strictly positive covariance; its numerical whitening is valid. The correction is to specify which covariance and which space are being whitened, rather than assert universal full-rank whitening.

![Fresh cubic measurements and full real covariance eigenvalues](C:/Users/benja/Documents/PhD/dCFT-NN/WZW-numerics/level-rank-metric/ag6_review/figures/moments_and_covariance.png)

Left: the matched cubic coefficient defined in Section 7; bars are approximate 95% intervals from independent blocks, and red marks are exact values. Right: the full $N=2$ covariance spectrum.

## 4. What the cubic invariant does establish

For three distinct probes define $F=A_{12}A_{23}A_{31}$. The two orientations of a three-cycle have opposite spatial factors. Consequently,

```math
\mathbb E[J^a_1J^b_2J^c_3]_{\mathrm{connected}}
=K F\operatorname{tr}(T^a[T^b,T^c])
=\frac{iK}{2}f^{abc}F.
```

No symmetric $d^{abc}$ term occurs. Here $d^{abc}=2\operatorname{tr}(T^a\{T^b,T^c\})$, and the braces denote an anticommutator. The sign agrees with the actual negative-level two-point function, not the asserted positive-level OPE.

After current normalization, division by $F$, and normalization of the color metric $\delta^{ab}/2$, the reduced color tensor is $\mathcal T^{abc}=i\sqrt{2/K}f^{abc}$. The reported statistic is precisely

```math
\widetilde I_3=\frac1D\sum_{a,b,c}|\mathcal T^{abc}|^2
=\frac{2}{KD}\sum_{a,b,c}(f^{abc})^2
=\frac{2N}{K}.
```

The last equality uses $\sum_{abc}(f^{abc})^2=ND$, verified from independently normalized generators. The five ratios under $N\leftrightarrow K$ are therefore $4/9$, $1/4$, $4/25$, $1/9$, and $9/16$. Their exact agreement is an algebraic calculation; it is not five independent stochastic extractions. The fresh stochastic checks below do independently extract the cubic coefficient for two of these models.

This quantity measures a ratio of rank and channel count. It distinguishes many models that are not level-rank partners. It does not detect duality itself or establish a map between the compared observable spaces.

For one repeated color direction $u_a$, antisymmetry gives $f^{abc}u_au_bu_c=0$. This does not make every scalar projection of the full field blind. A full real projection can assign different directions at different positions. The fixed full-space direction recorded in `exact.json` has third cumulant approximately $0.1639025590$ at $K=1$. The full real cumulant is symmetric under exchange of complete observation indices, as every ordinary random-vector cumulant must be.

## 5. Stronger fourth-order simplification

At four distinct points define two oriented cycle products

```math
p=A_{12}A_{23}A_{34}A_{41},
\qquad
r=A_{13}A_{32}A_{24}A_{41}.
```

The third reversal-class product, denoted $q=A_{12}A_{24}A_{43}A_{31}$, obeys $p+q+r=0$ for the Cauchy propagator. Combining reversal pairs in the six-cycle formula and using this identity gives the entire connected unnormalized tensor

```math
Q_4^{abcd}
=-\frac K2\left[
p f^{abe}f^{cde}+r f^{ace}f^{bde}
\right].
```

The index $e$ is summed over the generators. This is an equality of tensors, not a fit of scalar norms. It was checked for $N=2,\ldots,6$ at the square and irregular complex configurations, with maximum discrepancy below $1.8\times10^{-16}$ against the archived cyclic implementation.

AG6's least-squares expansion uses a linearly dependent collection of $\delta\delta$, $dd$, and $ff$ tensors. Nonzero coefficients in that collection do not establish an independent $dd$ component. For this separated-point connected tensor, the $ff$ form above is sufficient. More general regulators, contact terms, or other observables require their own analysis.

For the scalar used in AG6, color normalization contributes a factor four to $Q_4/K^2$. Let $\widetilde I_4$ denote its squared Frobenius norm divided by $D$. The two $ff$ tensors have squared norms $N^2D$ and mutual inner product $N^2D/2$. Hence

```math
\widetilde I_4
=\frac{4N^2}{K^2}
\left(|p|^2+|r|^2+\operatorname{Re}(p\overline r)\right),
\qquad
\frac{\widetilde I_4}{\widetilde I_3^2}
=|p|^2+|r|^2+\operatorname{Re}(p\overline r).
```

At the square, $p=1/4$ and $r=-1/8$, giving $3/64$. The scalar redundancy is correct at fixed probes. Its coefficient is spatial, not universal under changes of probe configuration. There is no reason to extend this experiment to fifth or sixth connected current tensors to establish the present distinction. The sixth raw moments calculated later are solely the variance calculation for a cubic learning statistic.

## 6. Repairing the tangent claim within the actual ensemble

Write each complex Gaussian coordinate as $\eta=(x+iy)/\sqrt2$, with $x,y$ independent standard real Gaussians. Let $\theta$ collect these real coordinates across channels, and define the sample Jacobian Gram

```math
\Theta_{uv}(\theta)=\sum_j
\frac{\partial R_u}{\partial\theta_j}
\frac{\partial R_v}{\partial\theta_j}.
```

$j$ labels scalar real Gaussian parameters. Every centered $R_u$ is a degree-two Gaussian polynomial. Differentiating the Hermitian quadratic forms and taking their Gaussian expectation gives

```math
\mathbb E[\Theta_{uv}]=2\operatorname{tr}(H_uH_v)=2\Sigma_{uv}.
```

This proof uses the AG6 sampler itself. The old AG3 result is unnecessary. An independent finite-difference Jacobian comparison has maximum error $8.69\times10^{-12}$, and fresh Monte Carlo checks verify the expectation.

The identity concerns an average over initialization and an explicitly specified Euclidean parameter metric. Individual finite-sample tangent matrices can fluctuate with $K$, and a parameter redefinition or training changes the question. A neural tangent kernel for a chosen trainable NN must use its actual weights, outputs, loss, and parameter metric; see [Jacot, Gabriel and Hongler](https://arxiv.org/abs/1806.07572). There is no general conclusion here that all kernel geometries or training dynamics erase level information.

## 7. Fresh measurements and estimator corrections

The cubic coefficient estimator uses known zero means and the complete antisymmetric color contraction:

```math
\widehat\beta=\frac1L\sum_{\ell=1}^{L}
\frac{\sum_{abc}f^{abc}\widehat J^a_{1,\ell}
\widehat J^b_{2,\ell}\widehat J^c_{3,\ell}}
{(iF/2)\sum_{abc}(f^{abc})^2},
\qquad \mathbb E[\widehat\beta]=K^{-1/2}.
```

$L$ is the number of independent prior draws and $\ell$ labels a draw. Spatial probes within one draw are not independent replicates. Each estimate used 32 independent blocks of 8,192 draws; reported errors below are one standard error of the real coefficient.

| $N$ | $K$ | Seed | Real coefficient | Standard error | Exact value |
|---|---|---|---|---|---|
| 2 | 3 | 2026091401 | 0.5760707 | 0.0030370 | 0.5773503 |
| 2 | 3 | 2026091402 | 0.5784122 | 0.0040689 | 0.5773503 |
| 3 | 2 | 2026091401 | 0.7058656 | 0.0018833 | 0.7071068 |
| 3 | 2 | 2026091402 | 0.7089251 | 0.0023794 | 0.7071068 |

The imaginary parts, whose exact means vanish, were retained and checked. Selected fourth connected moments, both complex second moments, the six-dimensional real covariance, and its mean tangent were measured on these same draws. The largest absolute standardized discrepancy over all recorded real and imaginary entries is 3.524, below the predeclared five-standard-error diagnostic limit. This is a consistency check over finite moments, not a simultaneous confidence guarantee or a continuum test.

The nonzero fourth control uses colors $(0,0,1,1)$ at the four positions, with generator indexing defined in the independent code. Its exact normalized expectation is $1/(16K)$. Measured real values were 0.0219649 and 0.0206124 for $K=3$, and 0.0298856 and 0.0316036 for $K=2$. Exact covariance pairings were subtracted from raw fourth products. No sample centering, empirical normalization, or clipping was used in these estimates.

Two corrections to AG6's uncertainty language are needed. First, its third-moment routine centers each batch by the batch mean, giving a small finite-batch bias. For $b$ independent observations with zero population mean, the expected sample-centered third moment is multiplied by $(b-1)(b-2)/b^2$. Second, an independent split product removes the variance floor of a squared norm only when the two tensor estimators are themselves unbiased. The implemented sample-centered third and fourth cumulants are not exactly unbiased; taking a square root also introduces bias. These effects are small at the saved batch sizes but invalidate the literal exact-unbiasedness description. If a squared-norm estimate is needed, known-zero-mean cubic estimates from independent blocks can be cross-multiplied, retaining any negative result rather than clipping it.

## 8. Probability-law comparisons without sampling noise

For real coefficients $t_u$, define $H(t)=\sum_u t_uH_u$. The characteristic function of the normalized real vector is exactly

```math
\varphi_K(t)=\mathbb E[e^{it^TR}]
=\det\left(I-\frac{i}{\sqrt K}H(t)\right)^{-K}.
```

$I$ is the identity on the flattened color-and-probe space. Hermitian diagonalization evaluates this expression without a determinant branch ambiguity. Real whitening is implemented by applying the inverse square root of $\Sigma$ to the list of $H$ matrices. Thus the repaired law comparisons require no MMD bandwidth selection or sample-size extrapolation.

On the same 80 Fourier vectors as AG6—16 fixed directions at five radii—the selected $N=2,K=3$ and $N=3,K=2$ laws have mean absolute characteristic-function difference 0.00729668 and maximum 0.01762988. This confirms a small but nonzero population difference for the archived projection. It is not a calibrated statement that the complete laws are close in every metric.

For a common, explicit alternative projection, embed the three Pauli generators into the upper-left $2\times2$ block of every fundamental representation and observe one at each of the first three probes. At fixed $K$, this projection has exactly the same law for every $N\ge2$: the unused color coordinates integrate out. The computed characteristic functions for $N=2$ and $N=3$ at $K=3$ differ by at most $1.17\times10^{-15}$. Comparing $K=3$ with $K=2$ instead gives mean difference 0.01003795. This is a transparent common observable, but it is not an established level-rank conformal-block map.

Several features of the archived two-sample experiment prevent treating its verdict as a calibrated test of full prior laws:

- It observes only a six-dimensional projection. Gaussian MMD can distinguish laws on that projected space, but projection has already discarded other information.
- It uses one random triple of color directions per rank. Basis-invariance of the direction distribution does not make one fixed realization an invariant comparison across ranks.
- The cross-theory samples reuse draw seeds. In equal-budget pairs, the same underlying normal draws can be reshaped into both models, coupling the samples. The usual independent-sample unbiased MMD formula then has a cross-term bias of order inverse sample size.
- Its null threshold is the maximum of a small set of same-theory seed comparisons. This is a descriptive reference, not a specified significance level. The runner declares a permutation count but does not perform a permutation test.
- Its sliced-Wasserstein calculation approximates a quantile integral using 512 quantiles, including extreme endpoints. It is a numerical approximation to the projected distance, not an exact empirical Wasserstein calculation.

Exact determinants resolve the selected population comparisons here. A future sampled two-sample study should use independent streams across models and an explicitly calibrated test if a significance claim is needed.

## 9. Same holomorphic hierarchy, different whitened probability laws

This is the strongest new conceptual result. Choose any invertible matrix $S$ on color-and-probe coordinates and replace every quadratic readout by $B'_\alpha=S^{-1}B_\alpha S$, keeping the standard positive Gaussian input. Cyclicity gives

```math
\operatorname{tr}(B'_{\alpha_1}\cdots B'_{\alpha_n})
=\operatorname{tr}(B_{\alpha_1}\cdots B_{\alpha_n}).
```

Every holomorphic cumulant, and therefore every holomorphic moment, is unchanged. Nonunitary similarities do not generally preserve conjugated traces, so the positive probability law changes. This is a change of stochastic representation, not a coordinate change accompanied by the appropriate transformation of the input measure.

A complete counterexample remains after real whitening. Use three real probes $0,1,2$, the three orthogonal Pauli color directions, and probe scales $(r,1,1)$ in $S$. The raw holomorphic mixed cubic is always $i/(4\sqrt K)$. Let $V_3$ denote the squared Frobenius norm of the complete third cumulant tensor of the six real, covariance-whitened outputs. Then

```math
d_1=\frac{5}{4r^2},\qquad d_2=r^2+1,\qquad d_3=\frac{r^2}{4}+1,
\qquad
V_3(r)=\frac{6}{K d_1d_2d_3}.
```

The $d_m$ here are scalar row-norm factors, unrelated to the Lie tensor $d^{abc}$. Direct enumeration of all 216 real cubic entries, followed by full real whitening, independently gives

```math
V_3(1)=\frac{1.92}{K},
\qquad
V_3(4)=\frac{0.9035294117647059}{K}.
```

The Frobenius norm is invariant under orthogonal identifications of the whitened real outputs. Thus the difference cannot be removed by an orthogonal change of their output basis. Matching even the full holomorphic hierarchy does not identify this aspect of the whitened positive prior law.

There is a related finite-probe issue. Adding a new point $z_*$ to AG6's matrix and redrawing the larger Gaussian vector changes the old Hermitian current variances by

```math
\Delta C_{am,am}=\frac12|z_m-z_*|^{-2}.
```

Old holomorphic correlators remain unchanged. For the square plus $z_*=0.3+0.4i$, the variance increments are approximately 0.769231, 1.111111, 0.270270, and 0.243902. Therefore these finite sampling prescriptions are not consistent marginals of one stochastic field as the probe set is freely enlarged. This does not invalidate a fixed finite experiment. It does prevent identifying that experiment with the original NN field evaluated on arbitrary additional data without another construction.

![Representation dependence and exact projected characteristic functions](C:/Users/benja/Documents/PhD/dCFT-NN/WZW-numerics/level-rank-metric/ag6_review/figures/representation_and_laws.png)

Left: two representations with identical holomorphic moments but different full real-whitened cubic norms. Right: exact projected characteristic-function differences for the archived comparison.

## 10. Learning: a failed generic fit and an executed symmetry-based repair

To test a learning consequence without pretending to have conformal-block data, use the common embedded Pauli projection at square probes. Its six real whitened coordinates are denoted $R_0,\ldots,R_5$. The label distinguishes two channel counts with equal class probabilities. All classes have exactly the same mean and covariance.

For balanced binary labels, every polynomial feature of degree at most two has the same expectation in each class. Consequently the constant predictor is a population optimum for squared loss, and the zero-score logistic predictor is a population optimum for convex logistic loss. This statement concerns those population losses and hypothesis classes. It does not imply that every possible quadratic threshold has chance classification accuracy.

First experiment: polynomial logistic regression with 6,000 training observations per class, 20,000 held-out observations per class, four seeds, a fixed ridge penalty 0.001, and degrees one, two and three. All 24 fits converged. Averaged held-out log losses were:

| Channel comparison | Degree 1 | Degree 2 | Degree 3 | Constant predictor |
|---|---|---|---|---|
| 2 versus 3 | 0.693286 | 0.694406 | 0.696472 | 0.693147 |
| 1 versus 8 | 0.693337 | 0.694267 | 0.693485 | 0.693147 |

There was no demonstrated log-loss gain. Degree-three accuracy for the wider comparison was about 54.54%, illustrating that log loss and threshold accuracy answer different questions. The result does not prove that cubic information is useless; it shows that this generic finite fit did not use it effectively enough under the specified loss.

The repair was to retain just the symmetry-defined mixed cubic

```math
g(R)=\operatorname{Im}\left[
(R_0+iR_1)(R_2+iR_3)(R_4+iR_5)
\right].
```

Direct Gaussian calculations give its mean $\mu_K$ and variance $v_K$:

```math
\mu_K=-\frac{8}{5\sqrt{5K}},
\qquad
v_K=4+\frac{756}{125K}+\frac{368}{125K^2}.
```

The variance was calculated by two routes, including an independent exact-arithmetic enumeration of the 720 Wick permutations for six quadratic insertions. The six-insertion calculation evaluates the variance of this cubic statistic; it is not a new high-order current-geometry campaign.

Let the target $Y$ be $-1$ for channel count $K_0$ and $+1$ for $K_1$, with equal probability. Set $\Delta=\mu_{K_1}-\mu_{K_0}$ and $V=(v_{K_0}+v_{K_1})/2+\Delta^2/4$. The best population predictor using an intercept and $g$ has squared risk

```math
\mathcal R_*=1-\frac{\Delta^2}{4V}.
```

The constant predictor has risk one. The exact reductions are 0.0003055277 for $K=2$ versus $3$, and 0.0059762460 for $K=1$ versus $8$.

The follow-up protocol fit the intercept and cubic coefficient from 6,000 observations per class, then tested on 100,000 new observations per class, using four new seeds. It also evaluated the population-optimal coefficients as a separately labelled benchmark. Results are reductions in squared error relative to the constant predictor:

| Comparison | Exact population reduction | Fitted cubic reduction, mean ± between-seed SE | Population coefficients on held-out data |
|---|---|---|---|
| 2 versus 3 | 0.00030553 | 0.00010399 ± 0.00018486 | 0.00031265 |
| 1 versus 8 | 0.00597625 | 0.00600554 ± 0.00013254 | 0.00600523 |

The trained benefit for the close pair remains unresolved at this training size. The population benchmark verifies that the predicted small benefit is present, and the wider trained comparison resolves a benefit. All four wider-comparison trained runs improve on the baseline. The first close-pair trained run is worse than the baseline and is retained in the average. No favorable seed selection was used.

The repair changed both the feature choice and the loss, so it does not establish a same-loss superiority over the generic logistic experiment. It establishes a narrower, exactly understood consequence: a mixed cubic feature can predict the finite-prior label when population degree-two regression cannot. It remains unrelated to a claim of optimal WZW architecture or neural-network compression.

![Generic polynomial fits and the symmetry-defined cubic repair](C:/Users/benja/Documents/PhD/dCFT-NN/WZW-numerics/level-rank-metric/ag6_review/figures/learning_controls.png)

Error bars show one standard error across four independently trained runs. Red horizontal marks on the right are exact population optima. The close-pair trained gain is not resolved.

## 11. Corrected verdicts and implications for the project

| Claim | Review conclusion |
|---|---|
| Mixed holomorphic cubic tensor is proportional to $f^{abc}$ | Established for the supplied finite sampler and propagator |
| Reduced color norm is $2N/K$ | Established algebraically and supported by fresh cubic coefficient measurements |
| Supplied sampler has the asserted positive affine level | Contradicted by its exact two-point function; the displayed bosonic construction has the negative sign |
| Earlier covariance and tangent results automatically apply | The earlier sampler differs; the mean real tangent identity has now been rederived and checked within AG6 |
| Full covariance whitening is nonsingular | False for the complete square-probe field; true for the specific six-dimensional projections tested |
| Fourth scalar is redundant at fixed probes | Established, with a spatially dependent coefficient |
| Connected fourth tensor contains independent extra $dd$ information | False for distinct Cauchy probes; an exact $ff$ reduction suffices |
| Selected projected positive laws differ | Established by exact characteristic functions |
| Weak sampled distances quantify the difference of the complete physical priors | Not established; projection, representation, coupling, and calibration matter |
| Chiral current correlators determine ML prior geometry | False without additional representation information; an explicit all-orders holomorphic counterexample was constructed |
| Cubic information can have a learning consequence | Established for a specified finite-prior regression target; trained close-pair improvement remains unresolved |
| Level-rank duality implies compression or equal training behavior | Not established |

The useful next project step is to fix the actual stochastic NN representation and a common observable map before treating architecture comparisons as physical. In particular, a construction should specify conjugated as well as holomorphic expectations, use one set of sampled parameters across changing data points, and reconcile the intended affine level. The original annular-network implementation may contain information absent from this finite Gaussian surrogate; the surrogate cannot be substituted for it merely because some holomorphic correlators agree.

There is no need to expand the high-order invariant catalogue further for this conclusion. The bounded follow-up has resolved the requested consistency questions, tested the immediate learning consequence, and exposed the dependency that prevents a justified positive-level WZW compression experiment. Selecting a physically consistent representation and conformal-block task is a new scientific construction, not a missing parameter sweep in AG6.

## 12. Reproduction, software, and saved evidence

Run commands from `C:\Users\benja\Documents\PhD\dCFT-NN\WZW-numerics`. Output directories must be new; use the names below only when they do not already exist. The verified environment was Python 3.14.3, NumPy 2.4.3, SciPy 1.17.1, Matplotlib 3.10.8, pytest 9.1.1, Progress Relay 0.1.0, tqdm 4.67.3, and Rich 15.0.0.

```powershell
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
.venv/Scripts/python.exe -m pip install -r level-rank-metric/ag6_review/requirements.txt
.venv/Scripts/python.exe -m pip install 'C:/Users/benja/Documents/Python/ProgressBarUpdate/dist/python/progressrelay-0.1.0-py3-none-any.whl[all]'
.venv/Scripts/python.exe level-rank-metric/ag6_review/relay_check.py --out level-rank-metric/ag6_review/results/relay_repeat.json
.venv/Scripts/python.exe level-rank-metric/ag6_review/verify_ag6.py --out level-rank-metric/ag6_review/results/smoke_repeat --smoke --require-connected
.venv/Scripts/python.exe level-rank-metric/ag6_review/verify_ag6.py --out level-rank-metric/ag6_review/results/validation_repeat
.venv/Scripts/python.exe level-rank-metric/ag6_review/followup_checks.py --out level-rank-metric/ag6_review/results/followup_repeat
.venv/Scripts/python.exe -m pytest level-rank-metric/ag6_review/test_verification.py -q -p no:cacheprovider
.venv/Scripts/python.exe level-rank-metric/ag6_review/make_figures.py --results level-rank-metric/ag6_review/results/validation_repeat --followup level-rank-metric/ag6_review/results/followup_repeat --out level-rank-metric/ag6_review/figures_repeat
```

The archive is automatically hash-checked and extracted by `verify_ag6.py`. To replay the supplied tests after extraction:

```powershell
$env:PYTHONDONTWRITEBYTECODE='1'
$env:PYTHONPATH=(Resolve-Path 'level-rank-metric/ag6_review/source/NN-WZW-integration-pre-discovery-levelrank-verifiers').Path
.venv/Scripts/python.exe -m pytest level-rank-metric/ag6_review/source/NN-WZW-integration-pre-discovery-levelrank-verifiers/tests/geometry/test_ag6_higher_moments.py -q -p no:cacheprovider
```

The short working note can be rebuilt with the installed LaTeX distribution:

```powershell
pdflatex -interaction=nonstopmode -halt-on-error -output-directory=level-rank-metric/ag6_review level-rank-metric/ag6_review/working_note.tex
pdflatex -interaction=nonstopmode -halt-on-error -output-directory=level-rank-metric/ag6_review level-rank-metric/ag6_review/working_note.tex
```

The three-page PDF was compiled twice and every page was rendered and visually inspected.

Progress Relay was already installed from the guide-specified local wheel; its installed provenance was verified. Existing private environment variables were present, and their values were never recorded. A separate live test verified connection, known and unknown totals, intentional task failure, cancellation, and bounded terminal flush. Both actual verification programs were exercised on small workloads and then full workloads; all recorded live runs connected and flushed. An offline lifecycle test prohibited network startup. These statements concern producer behavior; viewer display has not been confirmed by the user.

The first attempt to invoke pytest found it missing; that output is preserved as `results/original_pytest.txt`. It was installed in the project virtual environment and the replay then passed. The default sandbox command and image readers repeatedly failed to initialize because of an ACL helper error. Authorized commands used the alternate launcher; all numerical work remained on CPU. This was not an automatic-approval rejection or a scientific failure.

`results/validation_v1` contains exact results, independent block moments, characteristic functions, learning results, frozen source/protocol copies and relay status. `results/followup_validation_v1` contains the exact cubic-risk calculation and independent regression results. Small-run evidence is preserved separately. Individual Gaussian draws can be regenerated from the frozen source and seeds; block sufficient summaries are stored rather than millions of full current vectors. The figures were generated from these saved results and visually inspected. PNG and PDF versions are included.

## Sources and relation to the earlier report

1. The supplied AG6 archive, with the hash above, is the source of all claims being examined. Code and saved output were both read; passing its tests is reported separately from the mathematical conclusions.
2. [Gaiotto and Rapčák, *Vertex Algebras at the Corner*, arXiv:1703.00982](https://arxiv.org/pdf/1703.00982), Appendix A.3.2 and equation A.38: bosonic bilinear affine level convention. The finite-sampler sign is independently derived here.
3. [Jacot, Gabriel and Hongler, *Neural Tangent Kernel: Convergence and Generalization in Neural Networks*, arXiv:1806.07572](https://arxiv.org/abs/1806.07572): distinction between a specified trainable network's tangent kernel and an unrelated prior-coordinate Jacobian.
4. [Phase 1 report](C:/Users/benja/Documents/PhD/dCFT-NN/WZW-numerics/level-rank-metric/PHASE1_REPORT.md): the earlier metric catalogue and target-dependent feasibility analysis. This review qualifies its interpretation of the collaborator's finite current surrogates; it does not change the unrelated experiments or the direct compact WZW state.

All other displayed identities in this review are derived from the finite Gaussian quadratic-form representation, or explicitly identified as algebraic inputs and checked independently. None of the exact characteristic-function, representation-dependence, or auxiliary learning results is claimed as a new literature theorem about the continuum WZW model.
