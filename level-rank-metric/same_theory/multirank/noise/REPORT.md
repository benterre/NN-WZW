# Raw neural uncertainty, conditional integration, and rare spectral events

This calculation preserves the original 52 complex current/stress outputs and the metric $W=I_{104}/104$. A is the direct $SU(2)_3$ realization; B is the physical $SU(2)_3$ sector of the complete $SU(6)_1$ parent with the original coset stress. It uses the canonical positive finite annulus law with lower endpoint 0.03, upper endpoint 24, momentum damping 0.3, reference momentum 1, independent scalar and ghost species, and shared frequencies within each ghost pair. The manuscript and previous results are unchanged.

**The raw neural noise is much larger than the previously measured radial conditional noise.** At infinite width the four complex Cartan probes alone contribute 171.5224 for A and 6749.6385 for B to the full metric's variance trace. Consequently an independent raw sample mean needs at least 19.06 million or 749.96 million networks, respectively, for RMS sampling error 0.003, before including any other current or stress probe. These are necessary sample counts for an RMS criterion, not sufficient counts or lower bounds on every alternative estimator.

The full 104-dimensional covariance has **not** been exactly contracted. The delivered result consists of an exact eight-dimensional principal covariance, exact conditional and omitted-covariance matrices on that subspace, mathematical bounds covering every original bank entry, and fresh complete empirical covariance matrices with explicit loose uncertainty bounds. The complete symbolic expansion remains a computational obstruction. No diagonal approximation is presented as a complete covariance.

## 1. Definitions and finite-feature contraction

Let $Z$ be the vector of 52 complex outputs, $Y=(\operatorname{Re}Z,\operatorname{Im}Z)$ its 104 real coordinates, and $\mu=\mathbb E Z$. Define the Hermitian covariance $H$ and unconjugated covariance $P$ by

```math
H_{ij}=\mathbb E[(Z_i-\mu_i)\overline{(Z_j-\mu_j)}],\qquad
P_{ij}=\mathbb E[(Z_i-\mu_i)(Z_j-\mu_j)].
```

The real covariance is

```math
\Sigma=\frac12\begin{pmatrix}
\operatorname{Re}(H+P)&\operatorname{Im}(P-H)\\
\operatorname{Im}(P+H)&\operatorname{Re}(H-P)
\end{pmatrix}.
```

For a single independent field pool of width $m$, write $F_a=m^{-1/2}\sum_{j=1}^m X_{j,a}$, where $a$ identifies kind, derivative, position and conjugation. A joint moment with $n$ field factors is exactly

```math
\mathbb E\prod_{a=1}^nF_a
=m^{-n/2}\sum_{\pi}(m)_{|\pi|}
\prod_{B\in\pi}\mathbb E\prod_{a\in B}X_a.
```

Here $\pi$ runs over set partitions with even block sizes, $B$ is a block, $|\pi|$ its block count, and $(m)_b=m(m-1)\cdots(m-b+1)$. Gaussian amplitudes force odd blocks to vanish, but they do not justify dropping repeated-feature even blocks. Independent species moments multiply.

Let $L_\alpha=\int_{p_-}^{p_+}(p/p_0)^{2\alpha}e^{-\epsilon p}dp/p$, where $p_-,p_+,p_0,\epsilon$ are the endpoints, reference momentum and momentum damping. After exact amplitude pairing and Fourier phase integration, a block of $2r$ elementary factors contains radial terms

```math
L_\alpha^{r-1}\int_{p_-}^{p_+}
e^{-\epsilon p}(p/p_0)^{-2\alpha(r-1)}p^{v-1}
J_h(2|z_{\boldsymbol s}|p)e^{-ih\arg z_{\boldsymbol s}}\,dp.
```

Here $v$ is the total radial derivative and half-power degree; $h$ is the signed angular degree, with conjugated fields contributing the opposite angular degree; $\boldsymbol s$ is the Fourier sign vector; $z_{\boldsymbol s}=\sum_a s_a z_a$; and $J_h$ is the Bessel function. Conjugation also reverses the Fourier signs before conjugating their coefficients. This distinction is necessary even when all unconjugated tests pass.

An initial smoke check failed positive semidefiniteness because it conjugated coefficients without reversing those Fourier signs. The failure was diagnosed and repaired before the production calculations. A direct 2048-angle amplitude-Wick test now checks the conjugated eight-field integrand independently at three radial momenta. The failed smoke is recorded in `results/failures.json`.

## 2. Exact current principal covariance

Write a Cartan current as a sum of independent scalar and ghost contributions,

```math
J_H(z)=\sum_a u_a s_a(z)+\sum_b v_b p_b(z)q_b(z).
```

The coefficients $u_a,v_b$ come from the unchanged Wakimoto readout. Define $S_2=\sum_a u_a^2$, $S_4=\sum_a u_a^4$, $G_2=\sum_b v_b^2$ and $G_4=\sum_b v_b^4$. All coefficients in the evaluated Cartan sector are real. If $M_s(I)$ and $M_g(I)$ are joint moments of one scalar or one product $pq$ at the labelled insertion list $I$, its two-point function is $C(I)=S_2M_s(I)+G_2M_g(I)$. For four insertions the independent-summand identity is

```math
\mathbb E[J_1J_2J_3J_4]
=S_4M_s(1234)+G_4M_g(1234)
+\sum_{(ij)(kl)}\left[C(ij)C(kl)-S_4M_s(ij)M_s(kl)-G_4M_g(ij)M_g(kl)\right].
```

The sum contains the three pairings. Conjugated insertions are permitted. This reduces the raw covariance of the four $d^2J_H(z)J_H(w)$ outputs to exact moments of at most eight fields within one pool; $d=z-w$. It does not assume that the current itself is Gaussian.

For A the sums are $(S_2,S_4,G_2,G_4)=(5/2,25/4,1,1)$. For B they are $(21/2,8379/200,9,9)$. The entire eight-real covariance, including cross-position and real/imaginary terms, is saved for four alphas and widths 64, 256, 2048, 8192 and infinity. Order-20 and order-28 finite quadratures differ by at most $8.6\times10^{-12}$ relative to one plus the component magnitude. Every resulting covariance is positive definite. This is a numerical integration agreement check, not an interval-arithmetic proof of every last digit.

| Quantity | A | B |
|---|---:|---:|
| Gaussian-limit Cartan trace divided by 104 | 171.522420 | 6749.638491 |
| Necessary raw draws for RMS sampling error 0.003 | 19,058,047 | 749,959,833 |
| Necessary raw draws for RMS sampling error 0.01 | 1,715,225 | 67,496,385 |
| Minimum RMS sampling error at one million draws, using this subspace alone | 0.01310 | 0.08216 |
| Width-8192 trace divided by 104, alpha 0.48 | 171.581648 | 6750.537390 |

These Gaussian-limit floors are alpha-independent. The finite values remain close for ordinary alphas, but alpha 2 is exceptional: at width 8192 the same trace divided by 104 is $2.80109\times10^8$ for A and $2.52111\times10^9$ for B. The bound on the complete trace follows because omitted diagonal variances are nonnegative; it requires no assumption about omitted cross covariances. The one-million-draw impossibility statement refers to the stated raw independent sample mean and Gaussian-limit or evaluated finite settings. It is not a universal claim over every finite width and arbitrary alpha.

![Exact raw principal noise](figures/raw_noise_floor.png)

## 3. What conditional integration removes

Let $\mathcal R$ denote the sampled ghost radial frequencies; amplitudes, angles and independent scalar pools are integrated in the previous conditional estimator. Then

```math
\Sigma_{\rm raw}
=\mathbb E[\operatorname{Cov}(Y\mid\mathcal R)]
+\operatorname{Cov}(\mathbb E[Y\mid\mathcal R]).
```

Both matrices on the right are positive semidefinite. The new calculation evaluates the first matrix on the full eight-real Cartan subspace by subtracting two independently derived exact matrices, and checks its positivity.

For position pair $i$, let $f_i(p)$ and $t_i(p)$ be the previous exact radial pair and repeated-feature terms, $\mu_{f_i}=\mathbb E f_i$, $\mu_{t_i}=\mathbb E t_i$, and $d_i=z_i-w_i$. Define

```math
\delta f_i=f_i-\mu_{f_i},\qquad
h_i=(t_i-\mu_{t_i})/m-2(1-1/m)\mu_{f_i}\delta f_i.
```

For one ghost pool the conditional Hermitian cross covariance is

```math
H^{\rm cond}_{ij}=d_i^2\overline{d_j^2}
\left[\frac{\mathbb E[h_i\overline{h_j}]}m+
\frac{2(m-1)}{m^3}\left(\mathbb E[\delta f_i\overline{\delta f_j}]\right)^2\right].
```

Dropping the bars gives its unconjugated counterpart. Independent pool contributions add. The squared cross moment in the second term is a complex square, not an absolute square. These formulas follow from the order-two decomposition of the radial estimator and retain repeated-feature diagonals. [Hoeffding's original U-statistic paper](https://doi.org/10.1214/aoms/1177730196) supplies the general orthogonal decomposition.

At the first position pair, width 8192 and alpha 0.48, A's raw complex variance is 691.8320 while its conditional variance is 0.000234009. B's are 26695.7075 and 0.00210608. Thus the conditional estimator retains only $3.38\times10^{-7}$ or $7.89\times10^{-8}$ of the raw variance. At infinite width its radial conditional variance tends to zero while the raw variance remains positive. These are different estimators of the same finite-law mean, with very different fluctuations.

## 4. Entire-bank attempt and controlled bounds

The complete original bank was retained. Exact charge-state convolution counted surviving Hermitian monomial pairs before field partitions. Representative B counts are 568,082 for a diagonal two-current variance, 54,038,496 for a mixed three-current variance, 5,711,056,464 for the $J^1J^1J^3J^3$ variance, 259,086,419 for $TT$, and 111,107,561,216 for $J^1J^2J^1J^3$. Every original pattern was counted. These are uncombined expansion counts, not computational lower bounds; common subexpression methods may reduce them substantially. A zero chiral mean does not imply zero Hermitian variance.

Rather than erase finite terms, positive bounds were computed for all 52 outputs. For a scalar derivative of order $d$ in the algebraic scalar variable, a conditional variance envelope is $u(p)=4L_\alpha(p/p_0)^{-2\alpha}p^{2d+2}$. For a ghost derivative it is $u(p)=2L_\alpha(p/p_0)^{-2\alpha}p^{2d+1}$. If $F$ is the width-normalized field and $q$ a positive integer, conditional Gaussian integration gives

```math
\mathbb E|F|^{2q}\le (2q-1)!!\,
\mathbb E\left[\frac1m\sum_{j=1}^m u(p_j)\right]^q.
```

The right side is an exact positive Bell-polynomial sum in the one-feature moments of $u$. These moments reduce to finite normalizers $L_\beta$. Independence between species, Hölder within each species, and Minkowski over polynomial terms give bounds $b_i\ge\mathbb E|Z_i|^2$ and $c_i\ge\mathbb E|Z_i|^4$ for every unchanged readout.

```math
\operatorname{tr}\Sigma_{\rm raw}\le\sum_i b_i,\qquad
\mathbb E\|Y\|_2^4\le\left(\sum_i\sqrt{c_i}\right)^2.
```

These are full-vector trace and moment bounds, not an assertion that the covariance is diagonal. The resulting sufficient sample counts are enormous: at width 8192 and alpha 0.48, the whole-bank trace bounds are approximately $10^{18.23}$ for A and $10^{33.39}$ for B. They are mathematically useful envelopes but too loose to establish competitive attainable cost. Positive moment inequalities are exact; their saved numerical normalizers use finite quadrature rather than outward interval arithmetic.

Fresh literal neural draws supplied full empirical $104\times104$ matrices: 4096 networks per model at alpha 0.5, width 256, and at alpha 2, width 32. All raw complex outputs are saved. For an empirical second-moment matrix centred at the known exact mean, a finite-sample Frobenius error bound follows from

```math
\Pr\left(\|\widehat\Sigma-\Sigma\|_F>r\right)
\le \frac{\mathbb E\|Y-\mathbb EY\|_2^4}{Sr^2}.
```

Here $S$ is the number of independent neural draws, $r$ the chosen matrix error radius, and $\|\cdot\|_F$ the Frobenius norm. Its spectral implication follows from the operator norm being at most the Frobenius norm. The saved bounds are so wide that these complete empirical matrices are not resolved population covariance estimates.

Nevertheless the exact principal block provides a meaningful independent test. At alpha 0.5, empirical/exact Cartan trace ratios are 0.9851 for A and 1.0108 for B. At alpha 2 they are $1.85\times10^{-9}$ and $2.17\times10^{-6}$. The apparent alpha-two sampling precision is false: the rare radial events were scarcely observed.

## 5. Alpha-two tail: probability, variance share and valid integration

Consider the event that at least one of the 12 active B Cartan pools has a frequency in $[0.03,b]$. Each pool contains $m$ independent features. If the one-feature band probability is $\pi_b$, the network event probability is $1-(1-\pi_b)^{12m}$ and the probability of missing the band in $S$ networks is $(1-\pi_b)^{12mS}$. The nine ghost and three scalar pools are counted separately; the coupled ghost outputs do not double the independent feature count.

The variance share of this event was calculated by integrating the complementary conditional law exactly. Conditioning every feature to lie outside the band preserves the original feature compensator; its normalizing probability is divided out. Multiplying the resulting second moment by the probability that all features avoid the band gives the outside contribution. This is not a newly normalized neural architecture.

The following table is an illustrative width-8192, 16,384-network design; it is not the workload of the new raw alpha-two runs.

| B, width 8192 | One-feature probability | Network event probability | Fraction of centered second moment | Miss probability in 16,384 networks |
|---|---:|---:|---:|---:|
| $p<0.045$ | $1.18274\times10^{-9}$ | 0.000116262 | 96.05% | 0.1488 |
| $p<0.06$ | $4.35314\times10^{-9}$ | 0.000427839 | 99.59% | 0.0009017 |

For the **actually executed** alpha-two cells, $m=32$ and $S=4096$. The band $[0.03,0.045]$ has the same one-feature probability, but the active independent Cartan pool counts are 2 for A and 12 for B:

| Executed model | Expected band features in all 4096 networks | Probability of missing every band feature |
|---|---:|---:|
| A | 0.000310049 | 0.999689999 |
| B | 0.001860294 | 0.998141435 |

These actual-run probabilities explain why the raw alpha-two matrices do not recover their exact variance. They are saved separately in `results/raw_matrices_v1/rare_band_coverage.json`; the counts refer to active Cartan pools, not all 20 parent pools.

The finite-support raw variance exists. The problem is that a handful of radial events must describe almost all its second moment, compounded by unbounded Gaussian amplitudes. Empirical standard errors do not resolve that problem.

![Tail probability and missed raw variance](figures/tail_coverage.png)

A separate correctly weighted integration resolves the most dangerous repeated-feature moment. Let $F_8(p)$ be the conditional amplitude-and-angle average of $|p(z)q(z)p(w)q(w)|^2$ for one alpha-two feature. It has the form

```math
F_8(p)=L_2^4(p/p_0)^{-16}p^4 A(p),\qquad
A(p)=\sum_{\nu} a_\nu J_0(2r_\nu p).
```

The finite sum coefficients $a_\nu$ and radii $r_\nu$ come from exact Fourier/Wick contractions. At the first position pair it has five terms and $\sum_\nu|a_\nu|=384$. Choose the numerical integration proposal $P_{-4}$, leaving the target architecture $P_2$ unchanged. The likelihood ratio is

```math
\frac{P_2(p)}{P_{-4}(p)}=\frac{L_{-4}}{L_2}(p/p_0)^{12},\qquad
V(p)=L_2^3L_{-4}p_0^4 A(p).
```

The nonnegative weighted integrand $V$ has a known finite bound. Since $L_2\le6/(\epsilon^4p_0^4)$ and $L_{-4}\le p_0^8/(8p_-^8)$, a quadrature-independent bound is

```math
0\le V(p)\le B=384\,\frac{6^3}{8\epsilon^{12}p_-^8}.
```

The factor $B$ is a bound on an analytically amplitude-integrated scalar integrand. It is **not** a bound on an unintegrated Gaussian polynomial. Four independent batches of 262,144 proposal draws each gave maximum relative error $3.31\times10^{-6}$ against the exact integral $8.89074136\times10^{21}$. Using per-batch failure probability $0.05/4$, Hoeffding's bound gives four intervals with joint coverage at least 95%; all contain that integral. The radius is $9.25146\times10^{19}$, approximately 1.04% of the integral. The inequality is the bounded-variable result in [Hoeffding (1963)](https://doi.org/10.1080/01621459.1963.10500830).

For a moment partition with several distinct feature indices, there is one proposal ratio per distinct sampled feature. A repeated-index block receives one ratio, not one per elementary field. A full finite network sampled from a proposal requires the product ratio over its independent feature draws and pools. The present useful estimate is the former one-feature integral, not a full-network importance estimator or a stochastic architectural speedup.

## 6. Raw MSE and resource accounting

For an unbiased mean estimator with independent network count $S$, finite mean $\mu_m$ and same-regulator Gaussian mean $\mu_\infty$,

```math
\operatorname{MSE}=\|\mu_m-\mu_\infty\|_W^2+
\frac{\operatorname{tr}(W\Sigma)}S.
```

The final design calculation uses the restriction of the original $I_{104}/104$ metric to the four complex Cartan coordinates. It evaluates 401 alphas from -0.5 to 1.5, **every integer width from 1 to 65536**, and total feature budgets $10^8,10^{10},10^{12}$. It charges all $2m$ A or $20m$ B features, rather than just active Cartan pools. The exact two-current bias is proportional to $1/m$, and its raw variance is a cubic polynomial in $1/m$; values at widths 1, 2, 4 and infinity reconstruct those coefficients. A direct withheld-width check verifies the reconstruction.

For a fixed grid alpha, write the variance trace contribution as $v_0+v_1/m+v_2/m^2+v_3/m^3$, let $q$ be the number of full-model pools, and let $C$ be the feature budget. For every $m\ge M$, nonnegative width bias gives the lower MSE bound

```math
\operatorname{MSE}(m)\ge \frac{qM}{C}
\left(v_0-\frac{|v_1|}{M}-\frac{|v_2|}{M^2}-\frac{|v_3|}{M^3}\right).
```

Here $M=65536$; the bracket is positive in the evaluated alpha grid. This excludes all larger widths for that entire grid. A bounded continuous numerical alpha refinement then improves the selected designs. It does not prove that no other minimum exists between grid points or outside the alpha interval.

| Model | Total features | Refined numerical alpha | Integer width | Independent draws | Restricted RMS MSE |
|---|---:|---:|---:|---:|---:|
| A | $10^8$ | 0.342071 | 8 | 6,250,000 | 0.007565 |
| A | $10^{10}$ | 0.196172 | 30 | 166,666,666 | 0.001362 |
| A | $10^{12}$ | 0.143064 | 131 | 3,816,793,893 | 0.0002681 |
| B | $10^8$ | 0.327469 | 5 | 1,000,000 | 0.10981 |
| B | $10^{10}$ | 0.172176 | 17 | 29,411,764 | 0.020071 |
| B | $10^{12}$ | 0.139227 | 78 | 641,025,641 | 0.004042 |

These are analytic designs, not executed billion-network ensembles. The earlier coarse width grid placed B on its lower width-8 boundary; executing the refinement found width 5 and reduced its MSE. The ordinary-alpha raw-noise objective, conditional-noise objective and full-bank width-bias objective are different. In particular, the previous full-bank bias optimum near 1.04 does not determine the best raw Cartan design.

![Restricted raw MSE and work](figures/raw_cartan_design.png)

The actual 4096-network alpha-0.5 runs took 3.953 CPU seconds for A and 46.203 for B at width 256. Feature generation and derivatives account for 3.860 and 45.265 wall seconds; full composite evaluation for 0.080 and 1.877. These are workload-specific timings, not matched-physical-error speedups. The analytic importance experiment also counts its four proposal batches. No deterministic 3.12 factor is reused.

## 7. Selected larger-parent sectors

The conjugated calculation was extended to all 29 requested ordered pairs, through parent rank 24, for the normalized first simple-root Cartan. A subsequent exact coefficient calculation covers 106 normalized Cartan directions: every simple-root direction and a dense direction when the rank exceeds two. This is a selected physical sector, not a replacement for a full $SU(N)$ bank.

For direct rank $N$, level $k$, take $h=\operatorname{diag}(1/2,-1/2,0,\ldots,0)$. For the parent replace every entry by $k$ copies. In a rank-$r$ Wakimoto system of level $\ell$, the scalar coefficient square at recursion index $i$ is

```math
u_i^2=\frac{r+\ell}{(r-i)(r-i-1)}
\left[(r-i-1)h_i-\sum_{j>i}h_j\right]^2,
\qquad v_{ij}=h_j-h_i.
```

Indices begin at zero; $i$ runs through $r-2$. Therefore

```math
G_{2,A}=N/2,\quad G_{4,A}=(N+6)/8,\qquad
G_{2,B}=k^2G_{2,A},\quad G_{4,B}=k^2G_{4,A}.
```

The scalar sums differ as well: $S_{2,A}=(N+k)/2$ and $S_{2,B}=k(Nk+1)/2$. These are root/readout identities, not fitted exponents. Both level-one controls agree exactly between direct and parent frames. Saved arrays give the finite raw variance at four alphas and three widths for every pair and all 106 selected directions. The direction normalization is $2\operatorname{tr}(H^2)=1$; the coefficient sums are saved as exact rational strings. This tests basis-dependent finite corrections as well as the common leading self-variance. Because raw covariance combines the scalar and ghost pieces quadratically, it does not obey a universal simple $k^4$ variance-ratio law.

## 8. Raw uncertainty changes the regulator-width requirements

The Hermitian sampling law adds a constraint that chiral width-bias estimates cannot detect. Suppose $\epsilon\to0$, $p_-\to0$ and $\epsilon p_+\to\infty$, with fixed noncoincident insertion positions away from additional zero Fourier separations. Gaussian-limit local elementary moments obey $\mathbb E|s|^2\sim2\epsilon^{-2}$ and $\mathbb E|p|^2=\mathbb E|q|^2\sim2\epsilon^{-1}$. Cross-position elementary contractions stay lower order. Consequently, with $d=z-w$,

```math
\operatorname{Var}[d^2J_H(z)J_H(w)]
\sim |d|^4(2S_2+4G_2)^2\epsilon^{-4}
\quad (m=\infty).
```

For the selected simple-root generator the limiting parent/direct ratio is

```math
\left[\frac{k(3Nk+1)}{3N+k}\right]^2.
```

This is a raw positive-sampling variance, not a CFT radial-quantization norm. Equality of continuum chiral correlators does not identify this Hermitian sampling law. For $N=2,k=3$ the ratio tends to $40.1111$. The computed first-pair ratio is 38.5949 at the main annulus and 40.0479 at $\epsilon=0.05$; the four-pair metric averages a different finite-cutoff ratio.

For alpha two, write the exact raw variance polynomial as $V(m)=v_0+v_1/m+v_2/m^2+v_3/m^3$. Set $p_-=c\epsilon$, with fixed positive $c$, and retain $\epsilon p_+\to\infty$. Exact positive repeated-feature contractions give

```math
v_0\sim |d|^4(2S_2+4G_2)^2\epsilon^{-4},
```

```math
v_1\sim |d|^4\,6[64G_4+4G_2(2S_2+4G_2)]c^{-2}\epsilon^{-8},
```

```math
v_2\sim |d|^4\,(6912/5)G_4c^{-5}\epsilon^{-14},\qquad
v_3\sim |d|^4\,3888G_4c^{-8}\epsilon^{-20}.
```

Here $v_j$ is the coefficient of $m^{-j}$, and the previously defined $S_2,G_2,G_4$ are unchanged readout coefficient sums. The intermediate block expressions in this paragraph use $p_0=1$. With arbitrary reference momentum, the four-, six- and eight-field blocks carry $p_0^4,p_0^8,p_0^{12}$ respectively, which cancel against the corresponding powers of $L_2$ in the final constants. The eight-field block has positive leading moment $18L_2^3p_-^{-8}$; using $L_2\sim6\epsilon^{-4}$ gives $v_3$. For the six-field block, four surviving Hermitian pairs each contribute $2/\epsilon$, while the amplitude moment gives $(24/5)L_2^2p_-^{-5}$. Their product gives the $192L_2^2p_-^{-5}/(5\epsilon)$ coefficient before replacing $L_2$ by its asymptotic value. For the four-field block, the one-pool raw sum gives $80L_2p_-^{-2}\epsilon^{-2}$; subtracting its two-current products leaves $64L_2p_-^{-2}\epsilon^{-2}$. The covariance products of independent current summands restore $4G_2(2S_2+4G_2)L_2p_-^{-2}\epsilon^{-2}$. Scalar four-feature corrections are lower order here.

These coefficients were extracted **directly by feature-partition powers**, avoiding interpolation of enormous nearly cancelling finite-width values. The numerical record includes six regulators down to $\epsilon=0.0125$, finite endpoints, and ratios to each independently derived leading constant.

All displayed leading constants are positive for the nonzero Cartan readouts. Thus suppressing the absolute finite-width variance excess requires $m\epsilon^8\to\infty$; matching its Gaussian-limit noise *relatively* requires $m\epsilon^{16/3}\to\infty$. Neither condition removes the Gaussian noise floor itself. More generally, if $m\asymp\epsilon^{-a}$ and $S\asymp\epsilon^{-b}$, vanishing sampling MSE in this sector requires

```math
b>\max\{4,\;8-a,\;14-2a,\;20-3a\}.
```

The symbols $a,b$ in this last equation are width and ensemble-growth exponents; they are not architecture alpha. These are statements about this current variance along the declared path. They do not claim full-bank sufficiency, remove the separate mean-bias condition, or define a globally optimal regulator architecture.

![Raw variance under regulator removal](figures/regulator_raw_variance.png)

### A controlled cutoff with a common continuum error budget

The root study reaches its common continuum target at $t=3.0517578125\times10^{-6}$, with $\epsilon=p_-=t$ and $p_+=t^{-2}$. The reported complete-bank cutoff RMS errors are 0.000111546 for A and 0.000248327 for B. At this much smaller regulator, the raw Cartan noise is far larger than at the exploratory annulus.

The Gaussian-limit calculation uses closed Laplace–Bessel elementary pairs, subtracts the finite infrared interval, and bounds the omitted ultraviolet interval explicitly. In particular, for $b\ge0$ and $R=\sqrt{\epsilon^2+b^2}$,

```math
\int_0^\infty e^{-\epsilon p}J_0(bp)\,dp=1/R,\qquad
\int_0^\infty e^{-\epsilon p}J_1(bp)\,dp=\frac{b}{R(R+\epsilon)},
```

```math
\int_0^\infty p e^{-\epsilon p}J_0(bp)\,dp=\epsilon/R^3,\qquad
\int_0^\infty p e^{-\epsilon p}J_2(bp)\,dp=\frac{2}{R(R+\epsilon)}-\frac{\epsilon}{R^3}.
```

Here $b$ is twice the absolute Fourier-weighted position separation. The formulas at $b=0$ use their continuous values. Elementary ultraviolet errors are bounded using $|J_n|\le1$ and the exactly integrated exponential tail; polynomial Gaussian contractions propagate the bound to the Cartan variance. Sixteen- and 32-node infrared integrals agree to displayed floating precision. A separate test compares the closed-kernel result with direct finite-annulus quadrature at endpoints 0.03 and 160 and damping 0.3.

| Gaussian-limit quantity at the controlled cutoff | A | B |
|---|---:|---:|
| Cartan variance trace divided by 104 | $1.61043810129\times10^{22}$ | $6.45964616180\times10^{23}$ |
| Necessary independent raw draws for sampling RMS 0.001 | $1.61043810129\times10^{28}$ | $6.45964616180\times10^{29}$ |
| Base-10 logarithm of ultraviolet endpoint error bound on that trace | less than -142255 | less than -142252 |

These are finite-annulus Gaussian contractions with negligible bounded endpoint errors, evaluated in ordinary floating arithmetic. No raw networks were generated at this cutoff, and finite-width excess noise is excluded. The table compares a common continuum accuracy budget while exposing the independent raw-sampling obstruction; it does not establish a practical attainable full-bank cost. The asymptotic B/A noise ratio is $40.1111$, not a stochastic speedup.

## 9. Finite stress-lift noise control

The algebra calculation shows that the midpoint of the coset and physical Sugawara stress removes the cubic inverse-width term of $TT$. The literal midpoint has 1042 terms, compared with 575 for the baseline coset and 823 for the physical Sugawara readout. A paired run generated the same width-64, alpha-0.48 fields for all three readouts, with 2048 independent networks. All current outputs were bitwise identical; the coset polynomial agrees with the original sampler to $3.34\times10^{-16}$.

The empirical eight-real $TT$ covariance traces were $5.64175\times10^{11}$ for the coset, $7.06944\times10^{13}$ for physical Sugawara, and $5.48422\times10^{12}$ for the midpoint. The corresponding sampled ratios are about 125 and 9.72 relative to the coset. Saved positive fourth-moment envelopes are too wide to certify those as population variance ratios. This is an exploratory same-field noise check, with no speedup claim. It establishes neither that the midpoint is preferable nor that degree reduction alone lowers sampling cost; it provides a reason to keep variance as a separate requirement.

## 10. Connected correlator estimators

Connected four-current expectations are nonlinear functions of raw means. Plugging the same sample means into products introduces finite-sample bias. An unbiased estimator instead uses independent neural-draw indices for the products: average the four-current output, then subtract the three order-two U-statistics of the appropriate two-current outputs. Those indices label independent **whole networks**; this does not delete repeated neurons from an unchanged finite-network observable.

For one real component, let $B(X)$ be the raw four-current output of network $X$, and $h(X,X')$ the symmetric sum of paired two-current products from independent networks $X,X'$. Set $g_1(X)=\mathbb E[h(X,X')\mid X]-\mathbb E h$ and $g_2=h-\mathbb E h-g_1(X)-g_1(X')$. The variance of the unbiased connected estimator is

```math
\operatorname{Var}(\widehat\kappa)
=\frac{\operatorname{Var}(B-2g_1)}S+
\frac{2\operatorname{Var}(g_2)}{S(S-1)}.
```

For vector outputs the products become covariance matrices. This formula does not justify substituting the raw four-current variance alone. Those higher joint moments have not been evaluated for the entire parent bank in this study.

## 11. Population-mean learning and reproduction

The additional [population-learning report](POPULATION_LEARNING.md) trains three shared frequency-dependent neural amplitude parameters using sampled finite radial ensembles. It preserves the actual finite-law mean while explicitly using conditional integration. All 144 repaired fits lowered sampled training loss; all 72 prescribed perturbed starts improved fresh exact means, but canonical means worsened on average in all six model/alpha groups. A separate exact-quadrature fit of the same family distinguishes finite-sample fitting from position-generalization and family limitations. These are own-regulator targets, not a common-CFT A/B training comparison. The full failed run and fresh repaired run remain available, with all-phase CPU accounting.

### Reproduction and remaining limits

From the repository root, use the existing `.venv/Scripts/python.exe` interpreter. Each output directory must be new.

```powershell
.venv/Scripts/python.exe level-rank-metric/same_theory/multirank/noise/run_noise.py --output level-rank-metric/same_theory/multirank/noise/results/reproduced_covariance
.venv/Scripts/python.exe level-rank-metric/same_theory/multirank/noise/tail_importance.py --samples 262144 --output level-rank-metric/same_theory/multirank/noise/results/reproduced_importance
.venv/Scripts/python.exe level-rank-metric/same_theory/multirank/noise/raw_matrices.py --samples 4096 --output level-rank-metric/same_theory/multirank/noise/results/reproduced_raw
.venv/Scripts/python.exe level-rank-metric/same_theory/multirank/noise/larger_cartan.py --output level-rank-metric/same_theory/multirank/noise/results/reproduced_larger
.venv/Scripts/python.exe level-rank-metric/same_theory/multirank/noise/cartan_design.py --output level-rank-metric/same_theory/multirank/noise/results/reproduced_design
.venv/Scripts/python.exe level-rank-metric/same_theory/multirank/noise/design_refined.py --output level-rank-metric/same_theory/multirank/noise/results/reproduced_refined_design
.venv/Scripts/python.exe level-rank-metric/same_theory/multirank/noise/larger_directions.py --output level-rank-metric/same_theory/multirank/noise/results/reproduced_directions
.venv/Scripts/python.exe level-rank-metric/same_theory/multirank/noise/regulator_noise.py --output level-rank-metric/same_theory/multirank/noise/results/reproduced_regulators
.venv/Scripts/python.exe level-rank-metric/same_theory/multirank/noise/controlled_gaussian_noise.py --output level-rank-metric/same_theory/multirank/noise/results/reproduced_controlled_gaussian
.venv/Scripts/python.exe level-rank-metric/same_theory/multirank/noise/lift_noise.py --samples 2048 --output level-rank-metric/same_theory/multirank/noise/results/reproduced_lifts
.venv/Scripts/python.exe level-rank-metric/same_theory/multirank/noise/check_tail_coverage.py
.venv/Scripts/python.exe -m pytest level-rank-metric/same_theory/multirank/noise/test_noise.py -q
.venv/Scripts/python.exe level-rank-metric/same_theory/multirank/noise/make_figures.py
```

Array schemas are in `SCHEMAS.md`. Ten independent mathematical/software checks pass. Live relay connection and bounded terminal flush were confirmed for the repaired covariance smoke, first covariance production, raw matrix run, larger-parent run, the refined integer-width design, the stress-lift check, the regulator calculation, and the second importance run. Later sessions recorded connection/flush failure while preserving completed numerics; no viewer confirmation is claimed. The root report records the separate relay diagnosis.

What survives: finite alpha-dependent width bias, the ordinary-alpha conditional variance improvement, and the distinction between width-bias and sampling-cost objectives. What is strengthened: raw uncertainty now has exact Hermitian principal matrices, an explicit omitted conditional-variance term, rigorous statistical treatment of a dominant rare-feature integral, and direct evidence that ordinary raw bank sampling cannot meet the proposed tight error budgets. What remains open: the full 104-dimensional exact covariance, tight bounds for its higher-current/stress sectors, raw full-bank cost optima, and any inference that these selected mean-estimation findings alone predict general neural training performance.
