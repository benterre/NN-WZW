# Finite-width WZW representations: law, coefficients and uncertainty

This supplement fixes the mathematical meaning of the numerical study. A is the direct $SU(2)_3$ construction. B is the physical $SU(2)_3$ sector in the full $SU(6)_1$ construction, with its same-parent $SU(3)_2$ denominator and full coset stress tensor. Both use Wakimoto fields. The finite readouts are the canonical polynomials transported to smooth Fourier fields; they are not redefined by point splitting at finite cutoff.

## 1. The normalized family

Let $m$ be the number of features in each elementary pool and $S$ the number of independent networks. The radial endpoints obey $0<p_-<p_+<\infty$, momentum damping is $\epsilon\geq0$, and $p_0>0$ is a reference momentum. Write $q=p/p_0$, $W=pe^{i\theta}$, and $u(z)=Wz+\overline{Wz}$ for a complex position $z$. Define

```math
L_\alpha=\int_{p_-}^{p_+}q^{2\alpha}e^{-\epsilon p}\frac{dp}{p},
\qquad
P_\alpha(p,\theta)=\frac{q^{2\alpha}e^{-\epsilon p}}{2\pi L_\alpha p}.
```

The density displayed is relative to $dp\,d\theta$, with $\theta$ uniform on $[0,2\pi)$. Its area density is $q^{2\alpha}e^{-\epsilon p}/(2\pi L_\alpha p^2)$. The finite normalization is always retained. For zero damping,

```math
L_\alpha=p_0^{-2\alpha}\frac{p_+^{2\alpha}-p_-^{2\alpha}}{2\alpha}\quad(\alpha\ne0),
\qquad L_0=\log(p_+/p_-).
```

The second expression is the continuous limit of the first. At nonzero damping, the log-momentum integral is evaluated after subtracting its maximum exponent. Sampling uses exact rejection under a piecewise constant envelope in log momentum. Each bin's envelope is the exact maximum of $2\alpha\log(p/p_0)-\epsilon p$. There is no interpolated inverse distribution, batch normalization of weights or underflow fallback. Changing $p_0$ changes $L_\alpha$ by $p_0^{-2\alpha}$; it cancels from both the probability law and normalized fields.

Let $a_j,b_j,c_j$ be independent real unit Gaussians and $v_j$ independent uniform phases. Within a ghost pair, the two fields use the same $W_j,b_j,c_j$. The scalar and all distinct ghost/scalar species have independent pools in the main comparison. The fields are

```math
\phi_{\alpha,m}(z)=\frac{2\sqrt{L_\alpha}}{\sqrt m}
\sum_{j=1}^{m}q_j^{-\alpha}a_j\cos(u_j(z)+v_j),
```

```math
\gamma_{\alpha,m}(z)=\frac{\sqrt{-iL_\alpha}}{\sqrt m}
\sum_{j=1}^{m}q_j^{-\alpha}\sqrt{2W_j}
\bigl[b_j\cos u_j(z)+ic_j\sin u_j(z)\bigr],
```

```math
\beta_{\alpha,m}(z)=\frac{\sqrt{-iL_\alpha}}{\sqrt m}
\sum_{j=1}^{m}q_j^{-\alpha}\sqrt{2W_j}
\bigl[c_j\cos u_j(z)-ib_j\sin u_j(z)\bigr].
```

The square roots are $\sqrt{-i}=e^{-i\pi/4}$ and $\sqrt W=\sqrt p\,e^{i\theta/2}$ with the sampled angle. The algebra variables are $s=-i\partial\phi$, $p_{\rm gh}=-\beta$, $q_{\rm gh}=-\gamma$. Below, $p,q$ inside operator moments denote these ghost fields, whereas $p$ inside a radial integral denotes momentum. Derivatives are Wirtinger derivatives of the actual finite fields.

For any two components or derivatives of one feature, the compensating factor in their product is $L_\alpha q^{-2\alpha}$. Multiplication by the probability density cancels it exactly. The same cancellation holds when the second component is complex conjugated: the compensator is real and positive. Hence **both** unconjugated and Hermitian elementary covariance matrices are independent of $\alpha$. Zero feature means remove all unequal-feature terms, so this is exact for every $m$, not just asymptotic. The independent tests evaluate both covariance matrices separately from the literal feature formulas.

At fixed regulator and fixed finite $\alpha$, every feature moment is finite. The multivariate central limit theorem for real and imaginary parts gives a common Gaussian limit within each representation. The explicit moment polynomials below also prove convergence of every fixed polynomial readout. Equality of this Gaussian limit across alpha does not identify finite laws, and it does not identify A's and B's regulated composite means.

## 2. Finite readouts and conventions

For A, write $Q=\sqrt{10}$ and retain the level $k=3$. With the algebra fields just defined,

```math
E=-p,\qquad F=pq^2-Qsq+k\partial q,\qquad H=-\frac Q2s+pq,
```

```math
J^1=\frac{E+F}{2},\qquad J^2=\frac{E-F}{2i},\qquad J^3=H,
\qquad T_A=\frac12s^2+\frac{1}{Q}\partial s-p\partial q.
```

Equivalently $T_A=-\tfrac12(\partial\phi)^2-i\partial^2\phi/Q-\beta\partial\gamma$. These coefficients include the background charge. Subtraction of an entire expression's expectation, Wick ordering against a common covariance, conditional Wick ordering after seeing the frequencies, and affine normal products are different prescriptions. Only the previously fixed canonical readouts are used here. In particular conditional $pp$ and $qq$ contractions are retained in finite products.

B uses the actual recursive rank-six matrix and all 575 terms of its coset stress. An independent exact-arithmetic reconstruction works with $\xi_i=\sqrt{\lambda_i}s_i$, where $\lambda_i=(k_i+n_i)/[n_i(n_i-1)]$ at the recursion step of rank $n_i$ and level $k_i$. In these variables all matrix and stress coefficients are rational. The SU(3) generator-completeness identity evaluates the **same** denominator sum of affine normal products:

```math
\sum_{a=1}^{8}:D^aD^a:
=\frac12\sum_{i,j=1}^{3}:D_{ij}D_{ji}:
-\frac16:(\operatorname{Tr}D)^2:.
```

Here $D_{ij}$ is the sum of the corresponding entries of the two diagonal $3\times3$ blocks of the parent current matrix, and $D^a$ is its contraction with a generator normalized by $\operatorname{Tr}(t^at^b)=\delta^{ab}/2$. Its trace is the identically zero parent trace. Subtracting one fifth of this sum from the parent stress reproduces exactly the same 575 monomials; the largest coefficient difference from the floating implementation is $3.34\times10^{-16}$. This is an arithmetic verification of the full readout, not a replacement by a quotient polynomial.

The earlier manuscript convention ledger remains applicable. The manuscript's shared scalar/ghost frequency pool is a separate law; there is no manuscript definition that shares every parent pool. The manuscript's stress and expectation-subtraction ambiguities are not silently repaired or renamed. See [the preceding ledger](../finite_annulus/CONVENTION_LEDGER.md).

## 3. Exact feature-index expansion

Let $\xi_j$ be one iid vector feature, containing whichever fields and derivatives are needed at the chosen positions. For $X_m=m^{-1/2}\sum_{j=1}^m\xi_j$, multilinearity and independence give

```math
\kappa_r(X_m)=m^{1-r/2}\kappa_r(\xi_1).
```

$\kappa_r$ denotes a joint cumulant of order $r$. Simultaneous reversal of all amplitudes makes odd elementary cumulants vanish. For a list $A=(A_1,\ldots,A_d)$ of elementary factors from one pool, let $\mu(B)=\mathbb E\prod_{i\in B}\xi_{A_i}$ for a subset $B$ of its indices. Then

```math
M_m(A)=\sum_{\pi\in\mathcal P_{\rm even}(d)}
\frac{(m)_{|\pi|}}{m^{d/2}}\prod_{B\in\pi}\mu(B).
```

$\mathcal P_{\rm even}(d)$ consists of partitions into even-size blocks; $|\pi|$ is the number of blocks and $(m)_b=m(m-1)\cdots(m-b+1)$. This counts distinct feature assignments exactly. It remains valid at $m=1,2$, when falling factorials remove partitions with too many distinct features. Different pools multiply; shared pools must instead be represented by one joint feature vector.

For a block with $2r$ factors, all alpha dependence has the form

```math
\mu_{2r,\alpha}
=L_\alpha^{r-1}\int_{p_-}^{p_+}
e^{-\epsilon p}q^{-2\alpha(r-1)}F_{2r}(p)\frac{dp}{p}.
```

$F_{2r}$ includes amplitude Wick factors, scalar phase averaging, angles and derivatives. A repeated feature has **one** density damping $e^{-\epsilon p}$. Squaring a separately averaged kernel would change this expression.

The angular integral is analytic. Expand every sine/cosine into signs $\sigma_i\in\{-1,1\}$. For a scalar block, only $\sum_i\sigma_i=0$ survives phase averaging and the Gaussian amplitude factor is $(2r-1)!!$. For a ghost block, the amplitude vectors of $p$ and $q$ are respectively $(\sigma/2,-1/2)$ and $(-1/2,-\sigma/2)$; apply ordinary two-dimensional Gaussian Wick pairings to their dot products. Derivatives multiply a signed exponential by $(i\sigma W)^d$, where $d$ is its derivative order.

If $v_j$ is the resulting signed multiplicity of insertion position $z_j$, set $Z_v=\sum_jv_jz_j$. The elementary radial symbols stored in the exact catalogue are

```math
R_{r,n,v}(\alpha)=L_\alpha^{r-1}
\int_{p_-}^{p_+}e^{-\epsilon p}q^{-2\alpha(r-1)}
p^{n-1}J_n(2|Z_v|p)e^{-in\arg Z_v}\,dp.
```

$n$ is the integer angular power; $J_n$ is the Bessel function. If $Z_v=0$ and $n>0$, this symbol is exactly zero. Its multiplier, including $i^n$ from angular integration, is rational or an imaginary rational in the saved formula. The conversion to $x=2|Z_v|p$ uses damping $\epsilon/(2|Z_v|)$. If $Z_v=hd$, this is $\epsilon/(2h|d|)$; doubled and quadrupled harmonics therefore retain the factors of four and eight. No derivative holds this Bessel damping fixed while changing the separation.

The ghost symmetry $(p,q)\mapsto(ip,-iq)$ permits pruning only when the per-pool ghost charge is not zero modulo four. Ordinary Gaussian charge balance would be too restrictive: for example, four $p$ factors can have a nonzero single-feature moment. All scalar odd-count terms vanish. No remaining finite terms are removed by a magnitude threshold.

Put $t=1/m$. For compact readable formulas, $P_{42}$ means the sum over distinct partitions into a block of size four and a block of size two, with the product of their single-feature moments; analogous notation applies below. The species moments needed by the physical bank are

```math
M_2=\mu_2,
\qquad M_4=(1-t)P_{22}+t\mu_4,
```

```math
M_6=(1-3t+2t^2)P_{222}+(t-t^2)P_{42}+t^2\mu_6,
```

```math
M_8=(1-6t+11t^2-6t^3)P_{2222}
+(t-3t^2+2t^3)P_{422}
+(t^2-t^3)(P_{44}+P_{62})+t^3\mu_8.
```

Every partition is included once. For example, $P_{222}$ has 15 terms, $P_{42}$ has 15, $P_{2222}$ has 105, $P_{422}$ has 210, $P_{44}$ has 35 and $P_{62}$ has 28. The executable check independently sums all feature assignments for widths one, two and three, rather than calling the partition routine again.

For operator polynomial coefficients $a_\ell$ and pool-factor lists $A_{\ell f}$, the final formula is

```math
G_R(m,\alpha;\rho)=\sum_\ell a_\ell\prod_f M_m(A_{\ell f})
=G_R(\infty;\rho)+\sum_{j=1}^{J_R}\frac{c_{R,j}(\alpha;\rho)}{m^j}.
```

$R$ labels A or B; $\rho$ fixes the regulator, positions, sharing and readout. The coefficient is obtained by collecting powers of $t$ in the preceding finite expression. Polynomiality requires iid features, a fixed finite regulator and fixed readouts/subtractions. A fitted width-dependent rescaling or conditional re-Wick-ordering would define a different problem.

[The exact coefficient catalogue](results/exact_readout/radial_recipes.json) lists **every** rational multiplier, inverse-width power and radial product for all 16 implemented component patterns. Its coefficients come from an exact rational reconstruction of the readout formulas, not rational fitting to numerical integrals. The earlier floating replay gives an identical dictionary. Numerical integration begins only after these cancellations.

## 4. Explicit current formulas

Define the alpha-independent finite kernels, for a nonzero complex separation $d$, by

```math
K_n(|d|)=\frac{2|d|^n}{(n-1)!}
\int_{p_-}^{p_+}p^{n-1}e^{-\epsilon p}J_n(2|d|p)\,dp,
```

and define a repeated-feature integral with $r=2$ by

```math
H_{n,\alpha}(x)=L_\alpha e^{-in\arg x}
\int_{p_-}^{p_+}p^{n-1}e^{-\epsilon p}q^{-2\alpha}J_n(2|x|p)\,dp.
```

Use the finite integral's continuous extension at zero arguments. With $d=z-w$ and $s_+=z+w$, set

```math
S_\alpha(z,w)=2\bigl[H_{2,\alpha}(2s_+)-H_{2,\alpha}(2d)\bigr],
\qquad c_H=d^2S_\alpha+K_1(|d|)^2.
```

The exact Cartan formulas are

```math
\mathbb E[d^2J_A^3(z)J_A^3(w)]
=\frac52K_2-K_1^2+\frac{c_H}{m},
```

```math
\mathbb E[d^2J_B^3(z)J_B^3(w)]
=\frac{21}{2}K_2-9K_1^2+\frac{9c_H}{m}.
```

Thus the factor-nine coefficient relation holds for **every alpha**, not just zero. It is specific to this Cartan readout; it is not a universal ratio for the physical bank. The Gaussian difference remains $8(K_2-K_1^2)$ and is entirely a finite-regulator effect.

For A's nontrivial raising/lowering correlator,

```math
\mathbb E[E(z)F(w)]
=\frac{kK_2(|d|)}{d^2}
-\frac{2}{m}\bigl[H_{2,\alpha}(d)+H_{2,\alpha}(z+3w)\bigr].
```

At alpha zero these recover the previous exact finite-annulus formulas. The position sum is physical evidence of the specified finite feature law; it must not be removed by imposing translation invariance on the answer.

For a readable mixed third moment, write $M_g$ and $M_s$ for the finite ghost and scalar species moments just defined. Subscripts specify insertion positions, repeated symbols specify repeated factors, and a prime means one Wirtinger derivative. Define

```math
U_{ij\ell}=-M_g(p_i p_j q_j q_j p_\ell q_\ell)
-\frac{Q^2}{2}M_s(s_j s_\ell)M_g(p_i q_j)
-kM_g(p_i q'_j p_\ell q_\ell).
```

Then the actual direct-model mixed moment is

```math
\mathbb E[J^1(z_1)J^2(z_2)J^3(z_3)]
=\frac{U_{213}-U_{123}}{4i}.
```

In $U_{213}$ the ordered factors follow its indices, so the scalar pair is $(1,3)$ and the differentiated ghost is at position one. Substitution of $M_6,M_4,M_2$ displays its constant, $1/m$ and $1/m^2$ terms. The corresponding parent formula has 47 nonzero radial products versus 42 for A; all are printed in the exact catalogue.

For four Cartan currents, let $V=pq$. Independence of the elementary pools and zero Cartan means give

```math
\kappa_4(J_A^3)=\frac{25}{4}\kappa_4(s)+\kappa_4(V),
\qquad
\kappa_4(J_B^3)=\frac{8379}{200}\kappa_4(s)+9\kappa_4(V).
```

The parent scalar coefficient is $(21/10)^2+(63/20)^2+(21/4)^2=8379/200$. Here every cumulant is a mixed cumulant at the four positions, not a coincident scalar. In particular,

```math
\kappa_4(V)=M_g(p_1q_1p_2q_2p_3q_3p_4q_4)
-\sum_{(ij)(\ell h)}M_g(p_iq_ip_jq_j)M_g(p_\ell q_\ell p_hq_h).
```

The sum has the three pairings of four positions. The full four-point function is obtained by adding the three products of the **finite** Cartan two-point functions. Mixed current components use the same subtraction, separately for their actual lower correlators. A connected composite-current correlator need not vanish when the elementary fields are Gaussian. The residual is always relative to its own Gaussian composite-current value.

The direct stress formula is especially compact:

```math
\mathbb E[T_A(z)T_A(w)]
=\frac{\tfrac32K_2^2-\tfrac35K_4}{d^4}
+\frac1m\left[\frac72H_{4,\alpha}(2d)
+2H_{4,\alpha}(2s_+)-\frac{3K_2^2}{2d^4}\right].
```

For a readable direct $TJJ$ expression, define the ghost polynomial $G_i=-p_i+p_iq_i^2+kq_i'$. Extend $M_g$ by linearity to products of these polynomials. Positions are labelled $0,1,2$, with stress inserted at position zero. Independence and scalar sign symmetry give

```math
\langle T_0J^1_1J^1_2\rangle=\frac14\left[
\frac12 M_s(s_0^2)M_g(G_1G_2)
+\frac{Q^2}{2}M_s(s_0^2s_1s_2)M_g(q_1q_2)
-M_s(s'_0s_1)M_g(q_1G_2)-M_s(s'_0s_2)M_g(q_2G_1)
-M_g(p_0q'_0G_1G_2)
-Q^2M_s(s_1s_2)M_g(p_0q'_0q_1q_2)\right].
```

The first two terms vanish under the unconjugated isotropic two-point law, but displaying them makes the operator expansion and its assumptions explicit. The remaining moments use the finite partition expressions above, including their repeated-feature terms.

The coefficients are independently checked against direct finite momentum integration. For $TJJ$, substitute the three terms of $T_A$ and $J^1=(E+F)/2$ into the pool-moment formula; this yields 58 explicit radial products and degree two. The full parent $TJJ$ has 159 products and also degree two. The parent $TT$ has 68 products and degree three. The catalogue is an explicit finite-sum formula for these larger expressions, with no hidden Gaussian or continuum replacement.

## 5. Shared pools

Let $a=z_1-z_2$ and $b=z_3-z_4$. With a shared scalar/ghost frequency pool and independent amplitudes, the mixed connected moment is

```math
\langle s_1s_2p_3q_4\rangle_c
=\frac1m\left[-2H_{3,\alpha}(b+a)-2H_{3,\alpha}(b-a)
+\frac{K_2(|a|)K_1(|b|)}{a^2b}\right].
```

With independent pools it is exactly zero. Direct angular integration checks the shared expression at both signs of alpha and at the selected positive-alpha regime. No result for the independent parent silently uses this shared-pool rule.

## 6. What alpha-zero optimality actually proves

At one position the real scalar feature has second moment $2L_0$ and fourth moment $18L_\alpha L_{-\alpha}$. Therefore

```math
\kappa_4[\phi_{\alpha,m}(z)]
=\frac{18L_\alpha L_{-\alpha}-12L_0^2}{m}.
```

Cauchy–Schwarz in the positive measure $e^{-\epsilon p}dp/p$ gives $L_\alpha L_{-\alpha}\geq L_0^2$. Equality requires $q^{2\alpha}$ to be constant almost everywhere, hence alpha zero for a nondegenerate annulus. The cumulant is positive, and alpha zero is its unique global minimum. Its minimum is $6L_0^2/m$.

A positive-moment theorem also extends to **real directional derivatives**, but with a different optimum. Let $D$ differentiate along a fixed unit direction in the real two-dimensional input plane, and let $d\geq0$ be an integer derivative order. Define the angular averages $c_{2d}=\binom{2d}{d}/4^d$ and $c_{4d}=\binom{4d}{2d}/4^{2d}$. Direct Gaussian-amplitude, phase and angle averaging gives

```math
\operatorname{Var}(D^d\phi)=2^{2d+1}c_{2d}p_0^{2d}L_d,
```

```math
\kappa_4[D^d\phi_{\alpha,m}(z)]
=\frac{2^{4d}p_0^{4d}}{m}
\left[18c_{4d}L_\alpha L_{2d-\alpha}-12c_{2d}^2L_d^2\right].
```

Cauchy-Schwarz gives $L_\alpha L_{2d-\alpha}\geq L_d^2$, with equality only at $\alpha=d$ on a nondegenerate annulus. The variance is alpha-independent and the fourth cumulant is positive, so $\alpha=d$ is its unique global minimum. For example the first real derivative selects alpha one, even though the undifferentiated scalar selects zero. An independent 512-angle finite-integral check verifies orders zero, one and two on an alpha grid spanning both signs. This theorem concerns the stated coincident real scalar sector, **not** the complex chiral $s=-i\partial\phi$, separated current products, or the full physical-bank norm.

More generally Hölder's inequality gives $L_\alpha^{r-1}L_{-(r-1)\alpha}\geq L_0^r$. This orders the corresponding **positive** moment factors. It does not order signed Bessel integrals, sums of complex current coefficients or their squared residual norm. Derivative factors change the radial weight, and cancellation between different operator terms matters.

Let $\ell=\log(p/p_0)$ and $\bar\ell_\alpha$ its mean under the radial law. Differentiating a block coefficient with an alpha-independent integrand factor $F$ gives

```math
\partial_\alpha\mu_{2r,\alpha}
=2(r-1)L_\alpha^{r-1}
\int e^{-\epsilon p}q^{-2\alpha(r-1)}
(\bar\ell_\alpha-\ell)F(p)\frac{dp}{p}.
```

For the second derivative, multiply the same base integrand by

```math
4(r-1)^2(\bar\ell_\alpha-\ell)^2
+4(r-1)\operatorname{Var}_\alpha(\ell).
```

Neither derivative has a fixed sign for complex $F$. Product differentiation gives derivatives of all $c_{R,j}$. If $\Delta$ is the realified physical residual and $\mathsf W$ the fixed metric, the objective derivative is $2\Delta^T\mathsf W\partial_\alpha\Delta$. Direct differentiated-integral evaluation gives slopes -0.0411903168 for A and -1.2853404594 for B. Independent symmetric steps of $10^{-4}$ and $2\times10^{-4}$ give consistent, strictly negative derivatives at alpha zero for both full-bank objectives at width 8192. Thus alpha zero is not stationary for those particular objectives.

## 7. Bias, covariance and estimators

For a realified raw single-network observable vector $Y$, let $\Sigma=\operatorname{Cov}(Y)$, $\mu_m=\mathbb EY$ and $\mu_\infty$ its same-regulator Gaussian limit. For an unbiased mean of $S$ independent networks,

```math
\mathbb E\|\overline Y-\mu_\infty\|_{\mathsf W}^2
=\|\mu_m-\mu_\infty\|_{\mathsf W}^2
+\frac{\operatorname{Tr}(\mathsf W\Sigma)}{S}.
```

For a complex scalar $Y$, real/imaginary variances require both $\mathbb E|Y-\mathbb EY|^2$ and $\mathbb E(Y-\mathbb EY)^2$. An unconjugated chiral moment alone is insufficient. Conditional integration replaces $\Sigma$ by $\operatorname{Cov}(\mathbb E[Y\mid\mathcal F])$, preserves the mean, and reduces covariance in the positive-semidefinite order. Its outputs are not raw network-law samples and cannot support a full-law MMD claim.

For the Cartan conditional estimator define, for one sampled radius,

```math
f(p)=2L_\alpha q^{-2\alpha}pJ_1(2|d|p)e^{-i\arg d},
```

```math
t(p)=2L_\alpha^2q^{-4\alpha}p^2
\left[J_2(4|s_+|p)e^{-2i\arg s_+}-J_2(4|d|p)e^{-2i\arg d}\right].
```

After amplitudes and angles are integrated, one ghost pool contributes

```math
Y_g=\frac{d^2}{m^2}
\left[-\Bigl(\sum_j f_j\Bigr)^2+\sum_jf_j^2+\sum_jt_j\right].
```

The diagonal $t_j$ term is retained. Removing it and dividing the off-diagonal term by $m(m-1)$ instead would target a Gaussian expectation; it is not this finite observable. Independent scalar pools are integrated exactly. A has one active Cartan ghost pool and B has nine; all those sampled pools remain independent.

There is also an exact variance calculation for this conditional estimator. Put $\mu_f=\mathbb Ef$, $\mu_t=\mathbb Et$, $\delta f=f-\mu_f$, and

```math
h(p)=\frac{t(p)-\mu_t}{m}-2\left(1-\frac1m\right)\mu_f\delta f(p).
```

The Hermitian variance $V$ and pseudovariance $P$ of $Y_g$ are

```math
V=|d|^4\left[\frac{\mathbb E|h|^2}{m}
+\frac{2(m-1)}{m^3}\bigl(\mathbb E|\delta f|^2\bigr)^2\right],
```

```math
P=d^4\left[\frac{\mathbb Eh^2}{m}
+\frac{2(m-1)}{m^3}\bigl(\mathbb E(\delta f)^2\bigr)^2\right].
```

Thus $\operatorname{Var}(\Re Y_g)=(V+\Re P)/2$, $\operatorname{Var}(\Im Y_g)=(V-\Re P)/2$ and their covariance is $\Im P/2$. Multiply by nine for the sum of B's independent Cartan ghost pools. A separate two-radius integral at width two verifies this formula for five alphas, including both signs and the difficult boundary.

Connected-current means in the analytic maps use exact products of finite lower means. A plug-in product of sample means is generally biased by their covariance divided by $S$. Independent sample splits or a suitable distinct-network U-statistic can remove that **ensemble-estimation** bias while retaining the finite-network target. Their variance is the corresponding U-statistic variance; it is not automatically the sample-mean formula above. This is distinct from deleting repeated **features**, which changes the target.

## 8. Regulator removal and unequal resources

No finite annulus here is called infinite. For a radial symbol let $\nu=n-2\alpha(r-1)$. With its finite normalizer held fixed, a conservative omitted ultraviolet bound is

```math
|R^{\rm UV}_{r,n,v}|
\leq L_\alpha^{r-1}p_0^{2\alpha(r-1)}
\epsilon^{-\nu}\Gamma(\nu,\epsilon p_+),\qquad \epsilon>0.
```

$\Gamma(\nu,x)=\int_x^\infty t^{\nu-1}e^{-t}dt$ is well defined here even for negative $\nu$, because $x>0$. It follows from $|J_n|\leq1$. For the infrared end, $|J_n(2|Z_v|p)|\leq |Z_v|^np^n/n!$ gives a finite missing-interval bound only when $2n-2\alpha(r-1)>0$. The bound then contains $p_-^{2n-2\alpha(r-1)}/[2n-2\alpha(r-1)]$. Changing endpoints also changes $L_\alpha$: the difference of the powers of the two normalizers must be added. For alpha at or below zero, removing the infrared endpoint makes that normalizer diverge.

The executed bound table recomputes these quantities for nonzero alpha and for block sizes four, six and eight. At the main setting $\epsilon p_+=7.2$, high-moment ultraviolet tails cannot be dismissed. The actual coefficients integrate the stated endpoints and require no such dismissal. The undamped run is a finite-annulus control only.

For any specified regulator path $\rho(t)$ and finite physical bank, a sufficient uniform width condition is

```math
\sum_{j=1}^{J_R}\frac{\sup_{\rho\in\mathcal R(t)}\|c_{R,j}(\alpha;\rho)\|_{\mathsf W}}{m(t)^j}\longrightarrow0.
```

$\mathcal R(t)$ is the allowed regulator/position set at path parameter $t$, including its minimum separation. A stronger convenient condition is $m(t)/\max_j\sup_{\rho\in\mathcal R(t)}\|c_{R,j}\|_{\mathsf W}^{1/j}\to\infty$. Absolute feature-moment bounds give explicit conservative upper bounds for these coefficients. Gaussian cutoff convergence and Hermitian variance control are additional requirements. Fixed width while damping and the infrared endpoint vanish does not establish a uniform limit.

A concrete sufficient path is $p_-=t$, $p_+=t^{-2}$ and $\epsilon=t$, as $t\downarrow0$, with fixed noncoincident insertion positions and fixed alpha. Then the ultraviolet tail is exponentially suppressed because $\epsilon p_+=1/t$. The normalizer grows as at most $t^{-2|\alpha|}$ for nonzero alpha, and logarithmically at zero. Each repeated radial symbol with $r>1$ has a conservative power bound

```math
|R_{r,n,v}|\le C_{r,n,v}\,t^{-b_{r,n}(\alpha)}(1+|\log t|)^{r},
\qquad
b_{r,n}(\alpha)=2|\alpha|(r-1)+|n-2\alpha(r-1)|.
```

The constants $C_{r,n,v}$ are independent of sufficiently small $t$ but depend on the fixed positions and alpha. The logarithmic factor safely covers zero exponents and alpha zero. This bound follows by dividing the absolute radial integral at momentum one. Two-factor symbols ($r=1$) remain bounded for these separated chiral jets along this path; same-insertion chiral jet contractions are identically zero. That use of the damped derivative kernels is essential: applying the absolute bound to every Gaussian pair would give a weaker rate.

For each term of inverse-width order $j>0$ in the exact catalogue, sum $b_{r,n}$ over its repeated radial factors and divide by $j$. Let $\gamma$ be the largest such number over the fixed bank. Any width $m(t)=\lceil t^{-\gamma-\eta}\rceil$, with fixed $\eta>0$, suppresses all finite-width corrections on this path. The executed catalogue calculation gives the same conservative exponents in both representations:

| Alpha | Sufficient exponent threshold $\gamma$ |
|---:|---:|
| -2 | 12 |
| 0 | 4 |
| 1.04 | 4 |
| 2 | $20/3$ |

These are sufficient bounds, not necessary rates, optimal widths, or uncertainty guarantees. The constants depend on minimum separation. Finite checks at $t=0.3,0.2,0.1$ with $\eta=0.25$ are saved. In particular A's alpha-zero residual initially increases along those three points, despite the asymptotic bound. They do not demonstrate monotone numerical convergence or an already attained asymptotic regime. See `results/limits_tails/results.json` for every value.

To extend the numerical path without treating a poorly damped endpoint as infinite, `controlled_path.py` evaluates the Laplace-Bessel integral analytically and retains an explicit bound on the omitted ultraviolet piece. If $r_z=|Z_v|$, $\nu=n-2\alpha(r-1)$, $n+\nu>0$ and $\epsilon>0$, then

```math
\int_0^\infty p^{\nu-1}e^{-\epsilon p}J_n(2r_zp)\,dp
=\frac{r_z^n\Gamma(n+\nu)}{\Gamma(n+1)\epsilon^{n+\nu}}
{}_2F_1\left(\frac{n+\nu}{2},\frac{n+\nu+1}{2};n+1;-\frac{4r_z^2}{\epsilon^2}\right).
```

Here $\Gamma$ is Euler's gamma function and ${}_2F_1$ is the Gauss hypergeometric function. Expanding the Bessel function, integrating each power against the exponential where the series converges, and then continuing to positive real $r_z$ gives this identity. The short infrared integral is subtracted. The finite $L_\alpha$ is retained exactly, and the ultraviolet bound above is propagated through products and coefficient sums. It is an endpoint bound, not a bound on every floating-point operation. Independent finite quadrature checks the overlapping regime. A separate 65-digit computation, using a convergent Bessel series for the infrared integral and a high-precision finite normalizer, agrees with the full-bank double-precision RMS to $2.3\times10^{-15}$ relative in the checked crossover and smallest-regulator settings.

These extended path evaluations show the stated sufficient width growth suppressing the corrections. They also reverse the fixed-alpha ordering: at $t=0.0125$, A's width RMS is 0.004832 at alpha zero versus 0.008805 at alpha 1.04; B gives 0.005324 versus 0.009731. At $t=0.003125$, alpha zero is about 26 times better in both models. These huge widths are **coefficient evaluations**, not generated networks. The result disproves regulator-independent transfer of the fixed alpha 1.04 choice; it does not prove alpha zero optimal over all alphas on this path.

For independent scalar and ghost classes with widths $m_s,m_g$, the same partition construction gives a finite bivariate polynomial in $1/m_s,1/m_g$. Separate alphas enter only the corresponding pool moments. This justifies the bounded two-class allocation study without fitting twenty unrelated parameters. A has two pools, B twenty. Each pool feature uses four real parameters: $(p,\theta,a,v)$ for a scalar or $(p,\theta,b,c)$ for a ghost pair. Equal per-pool width therefore means eight versus eighty real parameters per common feature index.

## 9. Relation to the primary literature

[Halverson, Maiti and Stoner](https://arxiv.org/abs/2008.08601) derive finite-width connected corrections and their inverse-width scaling in neural field theories. Here the partition argument is applied to the actual complex Wakimoto feature vector and then to its fixed composite readouts; locality or unitarity of the resulting correction is not assumed.

[Bach](https://jmlr.org/papers/v18/15-178.html) studies random-feature sampling adapted to a kernel approximation objective. This motivates specifying a task and a norm before optimizing the feature distribution; it does not supply a theorem for the present complex composite-current objective.

[Zhang](https://arxiv.org/html/2604.27050v1) uses a real scalar Cos-Net family with momentum density proportional to a regulated propagator divided by an additional power of momentum squared plus mass squared. In the massless specialization that exponent has the opposite sign to ours. The main calculation fixes amplitude magnitude conditional on momentum; the Gaussian-amplitude variant introduces additional double-factorial moments. The paper's positive noise factors and perturbative scalar interaction cancellations do not order Wakimoto ghost/current bias. Its large-distance noise floor is distinct from the finite-width correction. The direct scalar theorem above is proved for our stipulated Gaussian amplitudes; the current conclusions are obtained from the implemented finite integrals, not imported from that paper.

The useful physics-for-AI statement is that elementary feature cumulants provide finite-width interaction vertices. Different fixed composite readouts transmit the same elementary architectural change differently. This statement concerns moments of a positive neural ensemble; it does not assert a local or unitary CFT deformation.
