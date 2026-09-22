# Spectral design, finite width, genuine depth, and effective interactions

This work keeps the original direct A and full-parent B current/stress readouts and the original 104-real-component metric. It adds proofs and independently checked numerical mechanisms. The main annulus is still deliberately finite: momentum endpoints are $p_-=0.03$, $p_+=24$, damping is $\epsilon=0.3$, and reference momentum is $p_0=1$. Smaller same-regulator width bias is not a comparable improvement in continuum WZW error.

The main numerical records are [production/results.json](results/production/results.json), [obstructions/results.json](results/obstructions/results.json), and [allocation_production/results.json](results/allocation_production/results.json). The baseline coefficient recipes were read, never changed; their hash is recorded in each relevant protocol. All computations used CPU. The random-depth study contains **98,304 actual finite network draws** with literal Gaussian matrix multiplications.

## 1. Positive moments determine a derivative-dependent optimum

Write $d\mu(p)=e^{-\epsilon p}dp/p$ on the finite annulus and $x=p/p_0$. Define $L_a=\int x^{2a}d\mu$. The feature law is $x^{2\alpha}d\mu/L_\alpha$, the angular and scalar phase laws are uniform, and the amplitude is a real unit Gaussian. Let $D_e$ differentiate in a fixed real unit direction, $d$ be its nonnegative integer order, and $q\geq2$ be half the even moment order. Neural depth will be denoted $D$, a different variable.

For one scalar feature $\xi$, define $c_{2n}=\binom{2n}{n}/4^n$. Gaussian amplitude, phase and momentum-angle integration give

```math
M_{2q,d}(\alpha)
=\mathbb E[(D_e^d\xi)^{2q}]
=2^{2q(d+1)}(2q-1)!!\,c_{2qd}c_{2q}\,p_0^{2qd}
L_\alpha^{q-1}L_{qd-(q-1)\alpha}.
```

Every symbol on the right has been defined above; the double factorial is the product of positive odd integers through $2q-1$. This formula applies to a **real directional derivative**, not directly to a complex Wirtinger derivative or composite current.

Let $\ell(a)=\log L_a$. Differentiation under the finite integral gives $\ell''(a)=4\operatorname{Var}_a(\log x)>0$, where the variance uses density $x^{2a}d\mu/L_a$. The logarithmic derivative of the alpha-dependent factor is

```math
\frac{d}{d\alpha}\log\!\left[L_\alpha^{q-1}L_{qd-(q-1)\alpha}\right]
=(q-1)\left[\ell'(\alpha)-\ell'(qd-(q-1)\alpha)\right].
```

It is negative for $\alpha<d$, zero only at $d$, and positive above $d$. Thus **every one of these positive even moments has the same unique global minimizer $\alpha=d$**. This is stronger than a bounded scan. Endpoint Laplace asymptotics show growth proportional to an exponential in $2(q-1)|\alpha|\log(p_+/p_-)$ divided by a power $|\alpha|^q$, so the minimum is attained. The statement fails only in a degenerate single-radius limit, where strictness is lost.

The code verifies $d=0,1,2,3$ and $q=2,3,4$ with independent angular quadrature and finite radial integration. These are twelve separate moment laws. The strictness and global location come from the argument above, not the numerical minimizer.

Positive raw moments do not determine the best absolute connected cumulant. For the scalar eighth cumulant, normalization by $L_0^4$ gives $\kappa_8(\xi)=-630$ at alpha zero. Its absolute value instead vanishes at approximately $-0.10218072$ and $0.12457370$ on the main annulus. For the normalized width-$m$ sum, the cumulant is divided by $m^3$, so both zeros persist. This is an explicit counterexample to transferring positive-moment optimality to every cumulant objective.

### Ghost half-power: a theorem at the origin and a counterexample away from it

For the ghost output $\gamma$, take the real projection $\operatorname{Re}(e^{-i\eta}D_e^d\gamma)$, with fixed projection phase $\eta$. Let $\theta$ be the momentum angle, $u=2p\operatorname{Re}(e^{i\theta}z)$, and $A=\theta/2-\pi/4-\eta$. Conditional on momentum, its Gaussian variance is

```math
v=2^{2d+1}L_\alpha x^{-2\alpha}p^{2d+1}\cos^{2d}\theta
\left[\cos^2 A\cos^2(u+d\pi/2)+\sin^2 A\sin^2(u+d\pi/2)\right].
```

At $z=0$, the bracket is independent of radius. The preceding proof therefore gives the unique global optimum $\alpha=d+1/2$ for all positive even moments of this nonzero real projection. At nonzero position, the bracket depends on $p$ and the reduction no longer follows.

Executed fourth-moment examples, with $\eta=0$, are:

| Derivative order | Position | Numerical minimizing alpha |
|---|---|---:|
| 0 | origin | 0.50000001 |
| 0 | $0.07+0.02i$ | 0.48740616 |
| 0 | $0.4+0.1i$ | 0.48971700 |
| 1 | origin | 1.50000000 |
| 1 | $0.4+0.1i$ | 1.50033836 |

The nonzero-position results are numerical minima on the declared bounded intervals. They disprove a universal position-independent ghost half-power rule; they do not establish global uniqueness for arbitrary ghost projections.

## 2. A positive mixture improves on every power law for a declared task

Let $r(p)>0$ be a density relative to $d\mu$, with $\int r\,d\mu=1$. Replacing the radial law by $r\,d\mu$ and each elementary feature multiplier by $r^{-1/2}$ preserves **all elementary chiral and Hermitian covariances exactly**. It changes finite higher moments and is a new architecture, not importance sampling for an unchanged finite architecture.

For a positive weighted fourth-moment task, put $A(p)>0$ for the sum of the corresponding radial weights. Then

```math
F[r]=\int\frac{A(p)}{r(p)}d\mu(p)
\ \geq\ \left(\int\sqrt{A(p)}d\mu(p)\right)^2,
\qquad
r_*(p)=\frac{\sqrt{A(p)}}{\int\sqrt{A}\,d\mu}.
```

This is Cauchy–Schwarz, including its equality condition, and is a global variational certificate over all positive radial densities in this class. It is not a solution of a signed nonlinear current-bias problem.

The executed task is $\mathbb E[\xi^4]/18+\mathbb E[(D_e\xi)^4]/108$, so $A(p)=1+p^4$ at $p_0=1$. Three admissible designs give:

| Design | Selected parameter | Objective |
|---|---:|---:|
| Power law | alpha 0.49923956 | 343.2303479 |
| Positive mixture of alpha 0 and alpha 1 | weight 0.73500952 on alpha 1 | 200.2978118 |
| Variational optimum | density proportional to $\sqrt{1+p^4}$ | 198.7291265 |

The power-law gap is 72.713% above the lower bound; the two-component mixture is only 0.789% above it. Thus matching elementary covariance leaves useful design freedom beyond one exponent.

For the power family, $F(\alpha)=L_\alpha(L_{-\alpha}+L_{2-\alpha})$ is strictly log-convex and coercive. **The unique global minimizing alpha lies in $[0.497,0.502]$.** This numerical interval is certified by interval arithmetic: at its endpoints the derivative intervals are respectively $[-26.473,-13.613]$ and $[18.467,31.233]$. The computation uses 8,192 log-momentum boxes with interval exponential arithmetic, not an assumed quadrature tolerance. The sharper decimal minimizer is numerical; the stated enclosure is the certificate.

## 3. Width-dependent minima are predictable from the coefficient vectors

Let $\Delta(\alpha,m)=\sum_{j\geq1}c_j(\alpha)m^{-j}$ be the exact finite-width residual vector in the frozen bank. Define $\langle u,v\rangle_W=\operatorname{Re}\sum_i\overline{u_i}v_i/104$, where $i$ indexes the 52 complex entries, and $F_0(\alpha)=\langle c_1,c_1\rangle_W$. If $a_0$ is an interior isolated minimizer with $F_0''(a_0)>0$, expansion of the stationarity equation gives

```math
\alpha_*(m)=a_0-
\frac{2\,\partial_\alpha\langle c_1,c_2\rangle_W(a_0)}
{mF_0''(a_0)}+O(m^{-2}).
```

At literal infinite width every alpha has zero width bias; $a_0$ selects the leading coefficient norm, not a distinguished infinite-width law. A zero leading vector, degenerate minimum, multiple minima, or boundary optimum needs a separate expansion.

Analytic differentiation of the finite radial integrals, exact readout recipes and an independent baseline-engine replay give

```math
\alpha_{*,A}(m)=1.0462542756269-\frac{0.8652897454553}{m}+O(m^{-2}),
```

```math
\alpha_{*,B}(m)=1.0397923410565-\frac{2.6529063093659}{m}+O(m^{-2}).
```

The first two coefficient vectors alone determine these predictions. Subsequent stationary points were independently solved at widths 256, 512, 2048, 8192, 32768 and 131072. The residual multiplied by $m^2$ tends to about $-151.57$ for A and $-72.97$ for B. At width 8192 the integrated minima are 1.04614639 and 1.03946742, with RMS biases 0.00272510042 and 0.00866783775. These refine, rather than contradict, the prior 0.002 alpha-grid anchors. Integration orders 28 and 36 and the independent old engine agree below $7\times10^{-16}$ relative to the coefficient scale.

### Full-bank alpha tails: finite attainment is now proved

The original bank includes its Cartan two-point component, whose exact bias is $c_H/m$ in A and $9c_H/m$ in B. Put $d=z-w$, $s=z+w$, and

```math
F(p)=2d^2p^2\left[e^{-2i\arg s}J_2(4|s|p)
-e^{-2i\arg d}J_2(4|d|p)\right].
```

Here $J_2$ is the Bessel function. For each positive integer $n$, the finite kernel is

```math
K_n(|d|)=\frac{2|d|^n}{(n-1)!}\int_{p_-}^{p_+}p^{n-1}e^{-\epsilon p}J_n(2|d|p)\,dp.
```

Then $c_H=L_\alpha\int x^{-2\alpha}F(p)d\mu+K_1^2$, with $K_1$ the fixed finite two-point kernel. Endpoint Laplace asymptotics give

```math
c_H\sim\frac{e^{-\epsilon(p_++p_-)}}{4\alpha^2}
e^{2|\alpha|\log(p_+/p_-)}
\begin{cases}F(p_-),&\alpha\to+\infty,\\F(p_+),&\alpha\to-\infty.\end{cases}
```

For the first original position configuration, exact rational Bessel series with rigorous remainder bounds certify nonzero endpoint values. Approximately, $F(p_-)=2.71613\times10^{-6}-2.36663\times10^{-6}i$ and $F(p_+)=-13.04629-2.47662i$. No high-precision-only argument is used for nonvanishing: all finite series coefficients are rational and the omitted absolute tail is geometrically bounded.

Therefore both full-bank bias objectives are coercive and attain a finite minimum at every fixed positive width on this annulus. This resolves the possibility of a lower infimum only at infinite alpha. It **does not certify uniqueness or enclose every interior full-bank minimizer**. The positive-moment objective has the stronger interval certificate above; the full-bank locations remain constrained numerical selections.

## 4. Genuine neural depth, with every elementary covariance fixed

Insert $D$ independent Gaussian linear mixing layers into the amplitude map of each elementary pool. If the original amplitude dimension is $n_0$ ($m$ for a scalar, $2m$ for a coupled ghost pair), choose hidden widths $n_1,\ldots,n_D$. Let $W_j$ be an $n_j$ by $n_{j-1}$ matrix of independent standard Gaussians and $u$ an independent standard Gaussian vector of length $n_D$. The new amplitude vector is

```math
a_D=\frac{W_1^T\cdots W_D^T u}{\sqrt{n_1\cdots n_D}}
\ \overset{\mathrm{law}}=\ \sqrt R\,a_0,
\qquad
R=\prod_{j=1}^{D}\frac{\chi^2_{n_j}}{n_j}.
```

$a_0$ is a standard Gaussian vector independent of $R$, and the chi-squared variables are independent. A fresh $R$ is associated with each elementary pool; both outputs of a ghost pair share it. This is a different finite amplitude law with dependencies among features, not a coordinate relabelling of the original iid amplitudes.

Since $\mathbb E R=1$, every elementary joint covariance, unconjugated or Hermitian, is unchanged exactly at every width. Define

```math
A_q=\mathbb E[R^q]=\prod_{j=1}^{D}\prod_{\ell=0}^{q-1}
\left(1+\frac{2\ell}{n_j}\right).
```

Every degree-$2q$ moment from one pool is multiplied by $A_q$. For the fourth cumulant tensor, let $C$ be the realified covariance, $K$ the original finite fourth cumulant, and $\mathcal W(C)_{abcd}=C_{ab}C_{cd}+C_{ac}C_{bd}+C_{ad}C_{bc}$. Then

```math
K_D=A_2K+(A_2-1)\mathcal W(C).
```

With all hidden widths equal to $m$ and fixed $D$, $A_2=(1+2/m)^D$. If the original elementary cumulant is $K_\xi/m$, its leading coefficient becomes $K_\xi+2D\mathcal W(C)$. This is an actual neural-depth effect, independent of the earlier derivative-order theorem. All hidden widths must tend to infinity sufficiently fast; a fixed narrow bottleneck leaves a non-Gaussian scale mixture even when the Fourier width diverges.

The experiment used $m=16$, $D=0,1,3$, and 32,768 independent networks for each depth. It explicitly generated and multiplied the Gaussian matrices; it did not replace them by sampled scale factors. Measured scalar fourth moments were 212.098, 236.512 and 283.855, versus exact values 212.328, 238.869 and 302.319. Their deviations are 0.056, 0.410 and 1.638 exact standard errors. The standard errors use analytically known eighth moments; they are not bounded-variable confidence intervals. All 12-by-12 chiral and Hermitian covariance matrices were checked, including scalar, derivative, beta and gamma outputs at three positions.

The current readout also changes. For the origin/one-point Cartan probe, the normalized A mean is $\tfrac52K_2-A_2K_1^2+A_2K_1^2/m$. The original width correction of this particular origin probe is alpha-independent, even though the depth correction is not: its position-sum and position-difference Bessel terms cancel. This independently predicts means 0.376286, 0.357086 and 0.311186 for the three depths; the fresh measured means and larger complex-current uncertainties are retained in the obstruction record.

A signed-permutation linear layer followed by its inverse is the exactly function-law-preserving depth control. Its maximum output-amplitude discrepancy was exactly zero for every draw. Graph depth by itself is therefore not a statistical mechanism.

The random mixer increases parameter count and work. Its amplitude parameters are $n_D+\sum_{j=1}^D n_jn_{j-1}$ instead of $n_0$. It worsens each positive one-pool fourth moment at fixed Fourier width. These experiments establish a depth mechanism, not a depth-related computational advantage.

### Nonlinear controls: parameter law versus spatial activation

The map on an amplitude pair $(a,b)$ defined by a polar rotation through angle $\lambda(a^2+b^2)$ is nonlinear and preserves its entire standard Gaussian law: radius is unchanged and the independent uniform angle is shifted. Independent pairs remain independent. Composing two such maps with parameters 0.2 and 0.3 therefore preserves every finite field and current law, although individual outputs change. This is a **nonlinear parameter-map control**, not a theorem about nonlinear spatial hidden activations. Its preserved radius and fourth moments were checked on 262,144 draws.

A superficially similar spatial activation fails the common-kernel requirement. Let $(A(x),B(x))$ be two independent unit-variance Gaussian fields, each with correlation $\rho$ between two positions. Apply the radial rotation separately at each position with parameter $\lambda$. Every one-position marginal remains the same Gaussian, but the normalized cross-position kernel becomes

```math
\rho'=\frac{\rho}{[1+4\lambda^2(1-\rho^2)]^2}.
```

This follows by a two-complex-variable Gaussian quadratic integral. At $\lambda=0.2$ and $\rho=0.5$, the exact transformed kernel is 0.39859694. From 262,144 independent pairs the measured value was 0.39725218; a finite-sample **Chebyshev 95% interval** using exact variance is [0.39081434,0.40369002], excluding the original 0.5. The same test succeeds separately for correlations 0.2 and 0.8. These intervals have individual, not simultaneous, 95% guarantees. The amplitude and spatial controls are saved in [nonlinear_production/results.json](results/nonlinear_production/results.json).

For completeness, the estimator used was the average of the two real cross-products. Its exact second moment is $\tfrac12(1+\rho^2)+\rho^2/[1+16\lambda^2(1-\rho^2)]^3$; subtracting $(\rho')^2$ gives its variance. Thus the exclusion does not rely on a normal approximation or bounded Gaussian observations.

## 5. Effective interactions: predictions and obstructions

For a fixed realified vector $X_m$ with covariance $C$, finite moments and independent symmetric elementary features, write $\kappa_{4,\xi}$ for the fourth single-feature cumulant tensor. In a neighborhood of zero source, its characteristic function has

```math
\log\mathbb E[e^{it\cdot X_m}]
=-\frac12t^TCt+\frac{1}{24m}\kappa_{4,\xi}[t,t,t,t]+O(m^{-2}|t|^6).
```

$t$ is a real source vector. This is a local source expansion, not a claim of uniform convergence for all sources. To construct an amputated vertex, first restrict to the positive-eigenvalue support of $C$, remove redundant coordinates or zero modes, and invert there. The leading amputated connected tensor is $C^{-1}$ applied to each index of $\kappa_{4,\xi}/m$. Under a positive interaction sign in the action, the corresponding first-order quartic coupling has the opposite sign.

For a polynomial observable $P$ and centered Gaussian $G$ with covariance $C$, the leading prediction is

```math
\mathbb E[P(X_m)]
=\mathbb E[P(G)]+\frac{1}{24m}\sum_{a,b,c,d}
(\kappa_{4,\xi})_{abcd}\,\mathbb E[\partial_a\partial_b\partial_c\partial_dP(G)]
+O(m^{-2}).
```

The indices enumerate real coordinates. This gives unused-observable predictions, not a fit of one effective coupling to the bank. Executed scalar sixth-moment checks at three alphas and four widths verify the predicted remainder $\kappa_{6,\xi}/m^2$ after using only the fourth vertex.

The finite-dimensional construction does not automatically yield a local positive field theory. In the scalar sector the quartic effective action truncated in its exponent has a negative highest-degree term when the fourth cumulant is positive; it is then nonnormalizable as a global density. Polynomial current outputs can also lack nonzero real-source moment-generating functions. Their characteristic functions always exist; a formal cumulant series must not be promoted to a global positive likelihood.

### Translation, momentum support and clustering

The uniform scalar phase ensures translation invariance of the scalar law. However, for two positions separated by a real distance $R$ its finite connected fourth moment has the nonzero limit

```math
\lim_{R\to\infty}m\,\kappa_4(\phi(z),\phi(z),\phi(z+R),\phi(z+R))
=12L_\alpha L_{-\alpha}-4L_0^2\geq8L_0^2.
```

The proof first integrates the phase, producing the one-feature fourth moment $12L_\alpha L_{-\alpha}+6L_\alpha\int x^{-2\alpha}J_0(4pR)d\mu$, and then uses decay of the Bessel integrals at finite endpoints. Here $J_0$ is the order-zero Bessel function. Numerical curves over separations 0 to 200 reproduce the approach; the limit and inequality are analytic.

The Fourier transform of the repeated-feature term constrains all four momenta to the same sampled momentum up to signs. These extra momentum delta constraints remain after amputation on the annular covariance support. A regular finite local quartic derivative vertex has only total-momentum conservation and a polynomial momentum factor. Such a vertex cannot reproduce this additional singular support. This rules out an exact finite local operator basis with regular coefficients under those hypotheses. It also rules out clustering for the squared scalar observable at fixed finite width. It does not rule out a nonlocal theory, an explicitly global random coupling, finite-volume alternatives, or a different joint width/regulator limit.

The ghost law has a separate origin dependence: the finite Cartan correction contains $H_{2,\alpha}(2(z+w))$. At unused positions $z=0.73+0.18i$, $w=0.21-0.07i$, and translation $0.38-0.16i$, the A two-point change at width 256 and alpha zero is $-0.0026153+0.0012299i$; B changes by exactly nine times this amount. At alpha 1.04 the A change becomes $0.0050108+0.0223779i$. A translation-invariant action, integration measure and translation-invariant state would give invariant correlators, regardless of locality. These nonzero changes exclude that joint interpretation of the literal finite readout. Position-dependent or symmetry-breaking couplings are required.

### Auxiliary positivity differs from physical radial positivity

The sampled auxiliary Hermitian Gram matrix is positive semidefinite, as it must be. The canonical physical current adjoint instead requires, for positions inside the unit disk,

```math
G_{ij}=\overline z_i^{-2}\,
\mathbb E[J^3(1/\overline z_i)J^3(z_j)].
```

The conformal weight is one. A unitary vacuum representation with this adjoint requires a Hermitian positive semidefinite $G$. The continuum reference is $\tfrac32(1-\overline z_i z_j)^{-2}$ and passes, with minimum eigenvalue 0.00209105 on the four declared positions.

At the main finite annulus, the Gaussian-limit A and B matrices already have Hermiticity defects 0.233323 and 0.674404. At width 256 and alpha 1.04 these increase to 0.468865 and 3.864923; their Hermitian parts have minimum eigenvalues -0.036474 and -1.270777. Taking the Hermitian part is diagnostic only and does not repair the failed adjoint relation. This distinguishes the finite-regulator and finite-width obstructions. It does not contradict positive auxiliary sampling or continuum quotient unitarity, and it does not exclude a separately defined projected or differently regulated physical construction.

## 6. A positive architecture can improve a sector but cannot cancel its whole kernel

Allow a symmetric independent amplitude with variance one and fourth moment $\tau$, and any compensated positive radial density $r$. Put $B=\int r^{-1}d\mu\geq L_0^2$. The leading coincident and far-cluster fourth cumulants, before dividing by width, are

```math
C_{\mathrm{coincident}}=6\tau B-12L_0^2,
\qquad C_{\mathrm{cluster}}=4\tau B-4L_0^2.
```

Cancelling the first requires $\tau B/L_0^2=2$; cancelling the second requires that ratio to equal one. Thus **no architecture in this declared iid cosine/uniform-phase/independent-amplitude class can cancel the entire leading scalar fourth kernel**. This is a class-specific impossibility result; correlated features or changed activations are outside it.

The exact minimax result over these two sectors is

```math
\inf_{r,\tau}\max(|C_{\mathrm{coincident}}|,|C_{\mathrm{cluster}}|)
=\frac{12}{5}L_0^2.
```

It is attained by $r=1/L_0$ and $\tau=8/5$: choose amplitude zero with probability $3/8$, and each of $\pm\sqrt{8/5}$ with probability $5/16$. The executable check verifies variance one, fourth moment $8/5$, and the two coefficients $\mp12L_0^2/5$. The Gaussian-amplitude class has best worst coefficient $8L_0^2$, so this positive amplitude redesign improves the declared minimax task by a factor $10/3$. It is a changed neural law. Signed estimator subtraction and continuum-null readout changes are different interventions.

## 7. Constrained scalar/ghost exponents and unequal widths

The previous coarse three-value allocation search is replaced by constrained numerical optimization of the **full finite pool-polynomial expectation**, including mixed powers of the two inverse widths. Let $\alpha_s,\alpha_g$ be scalar and ghost exponents, $m_s,m_g$ their per-pool widths, and $n_s,n_g$ their pool counts. The feature budget is $n_sm_s+n_gm_g$; the domain is $\alpha_s,\alpha_g\in[-0.5,1.3]$ and scalar feature fraction in $[0.05,0.95]$. No current or stress readout is changed.

The A budget is 512 features with one scalar and one ghost pool; B has 5,120 features with five scalar and fifteen ghost pools. These give the prior common-width baseline of 256 within each representation. **The A/B budgets differ by ten**, so this table is a within-representation design comparison, not an equal-cost compression comparison.

The algorithm first integrates the exact pool polynomials at 181 alpha values, uses cubic interpolation only for proposals, performs differential evolution, then constrained direct-integral SLSQP. It checks neighboring integer widths and directly re-integrates the selected setting. Integration orders 28 and 36 agree to at most about $1.5\times10^{-14}$ in the residual entries. A hash of the frozen selection is written before evaluating the four predeclared FRESH position configurations. These positions are excluded from optimization; they are the previously established holdout, not newly discovered data.

| Model | Scalar/ghost alpha | Scalar/ghost widths | Discovery RMS | Holdout RMS |
|---|---|---|---:|---:|
| A, common optimized | 1.040764 / 1.040764 | 256 / 256 | 0.08648972 | 0.08691507 |
| A, species and widths | 1.296209 / 0.903762 | 201 / 311 | 0.07314181 | 0.08507998 |
| B, common optimized | 1.028628 / 1.028628 | 256 / 256 | 0.28064083 | 0.29998491 |
| B, species and widths | 1.299382 / 0.708157 | 415 / 203 | 0.16008488 | 0.19701264 |

This is an attained constrained numerical design, **not a global optimum certificate**. Both direct local optimizations terminated successfully. The scalar exponents are near the declared upper bound and should not be described as unconstrained optima. Measured selection CPU time was 20.70 seconds for A and 25.86 seconds for B, including discovery integration and optimization but excluding holdout evaluation and earlier development.

The worst holdout component falls from 0.620578 to 0.528454 for A and from 1.992746 to 1.514916 for B. Nevertheless, the sector table prevents an overbroad improvement claim: A's four-current and stress two-point RMS increase; B's $TJJ$ RMS increases from 0.131094 to 0.312781. Optimizing a sum does not enforce componentwise or sectorwise improvement. These are bias results; raw covariance, estimator uncertainty and learning must be assessed separately before making a cost or training claim.

## 8. Reproduction, evidence levels and remaining limits

Run from the repository root using the project interpreter:

```powershell
./.venv/Scripts/python.exe level-rank-metric/same_theory/multirank/mechanisms/run_mechanisms.py --output level-rank-metric/same_theory/multirank/mechanisms/results/new_production
./.venv/Scripts/python.exe level-rank-metric/same_theory/multirank/mechanisms/check_obstructions.py --production level-rank-metric/same_theory/multirank/mechanisms/results/new_production --output level-rank-metric/same_theory/multirank/mechanisms/results/new_obstructions
./.venv/Scripts/python.exe level-rank-metric/same_theory/multirank/mechanisms/allocate_species.py --output level-rank-metric/same_theory/multirank/mechanisms/results/new_allocation
./.venv/Scripts/python.exe level-rank-metric/same_theory/multirank/mechanisms/nonlinear_controls.py --output level-rank-metric/same_theory/multirank/mechanisms/results/new_nonlinear
./.venv/Scripts/python.exe -m pytest level-rank-metric/same_theory/multirank/mechanisms/test_mechanisms.py -q
```

Output directories must be new; scripts preserve earlier evidence. Exact recipes and proven inequalities are distinguished from numerical finite integrals and actual network sampling. Very large widths in the drift study are coefficient evaluations, not simulated large networks. The full-bank interior global-minimum question remains open even though finite attainment is proved. The nonlinear parameter-map control preserves the full law; the genuinely spatial nonlinear control fails its kernel match and is retained as a negative result. A new nontrivial nonlinear spatial family with the stipulated common kernel remains unestablished.

The main smoke and production runs verified a live Progress Relay connection and terminal flush. The smaller obstruction run completed numerically during a relay outage and recorded both connection and flush as false. The first species smoke failed before optimization because SciPy's legacy seed argument rejected a large integer; it was repaired by passing a NumPy Generator. Its preserved failure file identifies this software issue. The repaired species smoke completed but did not confirm terminal flush; production confirmed both connection and flush. Nonlinear smoke and production also confirmed connection and flush. Twenty-four offline mechanism tests passed, including independent exact-recipe replay for both allocation models. Viewer display is not claimed.

![Width drift, positive density designs and actual random depth](results/production/mechanisms.png)

## References and relation to existing results

- [Zhang, Optimal Architecture and Fundamental Bounds in Neural Network Field Theory, arXiv:2604.27050](https://arxiv.org/html/2604.27050v1). Its scalar momentum allocation motivates the positive-moment question. In the massless specialization its exponent convention is the negative of this project's alpha. The derivative, ghost, composite and depth extensions here require their own hypotheses.
- [Halverson, Maiti and Stoner, Neural Networks and Quantum Field Theory, arXiv:2008.08601](https://arxiv.org/html/2008.08601). The effective-interaction viewpoint motivates propagation of connected kernels to unused observables; locality and globally positive density are additional requirements addressed explicitly above.
- [Demirtas, Halverson, Maiti, Schwartz and Stoner, Neural Network Field Theories: Non-Gaussianity, Actions, and Locality, arXiv:2307.03223](https://arxiv.org/html/2307.03223). Reconstruction of actions from connected correlators supplies context for the characteristic/Edgeworth discussion. We retain finite-dimensional covariance support and source assumptions rather than assuming functional inverses exist everywhere.
- [Bach, On the Equivalence between Kernel Quadrature Rules and Random Feature Expansions, JMLR 18(21), 2017](https://www.jmlr.org/papers/v18/15-178.html). Optimized feature distributions are task-dependent; its kernel approximation guarantees are not automatically bounds on these nonlinear WZW current observables.

The displayed formulas and new numerical results in this document were derived from the project's literal finite law. These references are context and methodological checks, not substitutes for the executed calculations.

## Population response supplement

[POPULATION_RESPONSE_BOUNDS.md](POPULATION_RESPONSE_BOUNDS.md) derives and executes finite-law population response-loss bounds for all 120 preconditioned learning fits. With an explicitly assumed parameter-rounding enclosure of 1e-14, conservative segment-box bounds are below 2.38e-14 for every A arm. For B they are below 2.24e-11, 1.38e-9 and 9.00e-12 for the conditional-MSE, derivative-robust and species-positive arms respectively; the zero arm is below 0.003178, while the bank-bias arm remains loose at 77.99. These are analytic inequalities evaluated numerically, not interval-certified training. Bounds concern coupled physical responses on fresh finite neural draws. They neither rank achieved near-roundoff losses nor convert binomial empirical-gate confidence intervals into population-confidence intervals. Seven additional offline tests passed, and the actual population calculation verified its relay connection and terminal flush.

Independent paired-ghost review: the direct Minkowski envelope remains correct because each neuron pairs real amplitudes with relative complex phase ±i. Applying Minkowski to the squared modulus before summing neurons avoids an unnecessary square-root-of-two factor. Eight additional mixed-phase tests passed; all fifteen population tests pass, and the full 120-fit replay reproduced every saved bound exactly with connection and flush verified. See the explicit proof and review section in POPULATION_RESPONSE_BOUNDS.md.
