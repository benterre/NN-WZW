# Distribution, fields, readouts and finite-width observables

This ledger concerns the completed same-theory comparison: direct $SU(2)_3$ (A) and the $SU(2)_3$ current subalgebra in the $SU(6)_1$ parent (B), with its previously constructed coset stress tensor. It does not reopen the level-rank algebra or charged-block calculations.

The external working manuscript `WZW-project-notes/WZW.tex` was read in full, **read only**. Its 105,530 bytes have SHA256 `88905fdab37128aa4c4dde48e0ea8fed6f21a7dfc730ad7ccbf6577e6333e91b`. [SOURCE_MANIFEST.json](SOURCE_MANIFEST.json) records it and the inspected implementations. Manuscript line references below refer to these bytes. No edits to that manuscript or either original Wakimoto implementation are part of this work.

## Convention ledger

| Item | Literal manuscript / original implementation | Canonical same-theory implementation |
|---|---|---|
| Radial law | Log-uniform annulus, optionally damped by momentum; manuscript 650–654 gives the exact damped normalizer | The damped law below, with its exact finite normalizer |
| Gaussian weights | Real centered Gaussians; notation alternates between a standard deviation and variance | Explicit variances $v_b,v_g$; numerical runs use both equal to one before field rescaling |
| Scalar phase | One independent uniform phase per scalar feature | Retained; integrated analytically when evaluating the stated conditional observable |
| Frequencies | One frequency/angle pool reused by scalar and ghost fields in the original `Wakimoto.py` SU(2) class and manuscript joint integrals | Independent elementary species in `same_theory`; separate scalar and ghost draws in `Wakimoto_claude.py` |
| Scalar sign | Positive chiral logarithm is claimed, while the real cosine construction and derivative covariance have the negative-log convention | Negative scalar logarithm; $s=-i\partial\phi_c$ has positive Heisenberg contraction |
| Ghost sign | Raw covariance has an imaginary prefactor; the stated positive unit ghost OPE does not directly follow | Both ghosts are multiplied by the same complex constant; $\beta_c\gamma_c=-1/(z-w)$ in the continuum |
| Current normalization | Raw fields are substituted directly into formulas containing $k$ | Normalize elementary fields first, then use the fixed canonical current coefficients |
| “Normal ordering” | Subtract the expectation of the whole expression, manuscript 1781–1798 | Distinguish centering, elementary Gaussian Wick ordering and affine normal products |
| Stress | Manuscript uses an ordinary commuting polynomial with denominator $2(k+2)$; original `Wakimoto.py` uses $2(k+1)$ | Full affine normal products produce the background-charge term and the canonical ghost coefficient |
| Finite-width statistics | Repeated frequencies contribute to products of conditional covariances | Retained in the new finite Cartan estimator; absent from the previous Gaussian-target U-statistic |
| Finite regulator | Smooth Fourier outputs are not holomorphic WZW fields at finite endpoints | Regulated Gaussian expectations and finite-network expectations are separately named throughout |

There is no manuscript definition of a general SU(6) shared-frequency construction. Sharing all parent pools would be a new ensemble. We do not silently identify it with B.

## 1. Positive law and exact normalization

Let $m$ be width, $p_-,p_+$ the strictly positive infrared and ultraviolet radii, $W=p e^{i\theta}$ a complex frequency, and $\epsilon_p>0$ momentum damping. Define $E_1(t)=\int_t^\infty e^{-u}du/u$ and $L=E_1(\epsilon_p p_-)-E_1(\epsilon_p p_+)$. The joint density **with respect to $dp\,d\theta$** is

```math
P(p,\theta)=\frac{e^{-\epsilon_p p}}{2\pi Lp}\,\mathbf1_{[p_-,p_+]}(p),\qquad
Z_{\epsilon_p}=2\pi L.
```

With respect to area measure $d^2W=p\,dp\,d\theta$, the density is $e^{-\epsilon_p|W|}/(Z_{\epsilon_p}|W|^2)$. The manuscript's `Unif_A` must therefore mean an indicator. If it means a normalized uniform area density, an additional area factor is required. This is a notation ambiguity, not a reason to replace its ensemble.

All $m$ frequencies have the product law. Scalar phases are independent uniform variables on $[0,2\pi)$; Gaussian amplitudes and phases are independent of frequencies. Where pools are shared, only the specified frequency variables are shared, not the amplitudes.

The new sampler proposes $p$ log-uniformly and accepts with probability $\exp[-\epsilon_p(p-p_-)]$. It samples this density directly. The original implementation instead normalizes products of importance weights by their sample mean within each batch. That ratio has finite-batch bias, and its product weights become poorly conditioned as width grows. Its underflow fallback to unit weights changes the law. Those procedures are not used here.

The small-damping expansion $L=\log(p_+/p_-)-\epsilon_p(p_+-p_-)+\cdots$ is an expansion at fixed endpoints. It cannot replace the exact normalizer when $\epsilon_p p_+$ is large or when the endpoint changes with damping.

## 2. Bessel variables and every derivative kernel

Let $d=z-w$, $r=|d|$, $n$ a positive integer and $h$ a positive harmonic number. Define

```math
I_n^{(h)}(r)=\int_{2hrp_-}^{2hrp_+}
 x^{n-1}e^{-\epsilon_p x/(2hr)}J_n(x)\,dx,
\qquad K_n(r)=\frac{I_n^{(1)}(r)}{2^{n-1}(n-1)!}.
```

$J_n$ is the Bessel function of the first kind. The momentum-to-Bessel conversion is $x=2hrp$, so $\epsilon_x=\epsilon_p/(2hr)$. Ordinary kernels use $h=1$; repeated-feature doubled harmonics use $h=2$ and damping $\epsilon_p/(4r)$. The coincident ghost fourth moment uses $x=8|z|p$ and damping $\epsilon_p/(8|z|)$. The original `BesselJ_integral` callers and `ExactStat.In` make these conversions; the manuscript often reuses the symbol epsilon without displaying them.

For integer $n$, the exact angular identities are

```math
\mathbb E_\theta[W^n\cos(2h\operatorname{Re}(Wd))]
 =i^n p^n e^{-in\arg d}J_n(2hrp)\quad(n\text{ even}),
```

```math
\mathbb E_\theta[W^n\sin(2h\operatorname{Re}(Wd))]
 =i^{n-1}p^n e^{-in\arg d}J_n(2hrp)\quad(n\text{ odd}).
```

The opposite-parity integrals vanish. Differentiating under the **finite** integral gives, with $\partial_z=(\partial_{\Re z}-i\partial_{\Im z})/2$,

```math
\partial_z\!\left[d^{-n}K_n(|d|)\right]
 =-n d^{-n-1}K_{n+1}(|d|),\qquad
\partial_w\!\left[d^{-n}K_n(|d|)\right]
 =+n d^{-n-1}K_{n+1}(|d|).
```

These are Wirtinger derivatives of non-holomorphic regulated kernels. They are not derivatives obtained by holding $r$ or $\epsilon_x$ fixed. Every edge in the saved same-theory programs is covered by this rule: the actual maximum pole order is four. Executable tests extend to order six and both harmonics. In particular, scalar first-derivative pairs use $K_2$, scalar second-derivative pairs use $K_4$, differentiated ghost pairs use $K_{1+a+b}$, and the repeated stress terms below use $K_4(2r)$.

The angular identities and differentiation conventions agree with [DLMF §10.6](https://dlmf.nist.gov/10.6) and [§10.22](https://dlmf.nist.gov/10.22). The new derivation checks integrate angles directly and compare separate momentum- and Bessel-variable integrals.

## 3. Fields, complex factors and physical currents

Write the unnormalized scalar and ghosts as $\phi_0,\beta_0,\gamma_0$. Let $a_j$ have variance $v_b$, and let the two real ghost amplitudes $b_j,c_j$ each have variance $v_g$. Let $\alpha_j$ be the scalar phase and $u_j(z)=2\operatorname{Re}(W_jz)$. A consistent indexing of the manuscript construction is

```math
\phi_0(z)=m^{-1/2}\sum_{j=1}^m a_j\cos(u_j(z)+\alpha_j),
```

```math
\gamma_0(z)=m^{-1/2}\sum_{j=1}^m\sqrt{2W_j}
 [b_j\cos u_j(z)+ic_j\sin u_j(z)],
\quad
\beta_0(z)=m^{-1/2}\sum_{j=1}^m\sqrt{2W_j}
 [c_j\cos u_j(z)-ib_j\sin u_j(z)].
```

Here $\sqrt{W_j}=\sqrt{p_j}e^{i\theta_j/2}$ with the sampled angle in $[0,2\pi)$. The fields are complex functions of a positive real probability space. Chiral products below have **no complex conjugation**.

The exact elementary expectations are

```math
\langle\partial\phi_0(z)\phi_0(w)\rangle=-\frac{v_b}{4L}\frac{K_1(r)}d,
\quad
\langle\partial\phi_0(z)\partial\phi_0(w)\rangle=-\frac{v_b}{4L}\frac{K_2(r)}{d^2},
\quad
\langle\beta_0(z)\gamma_0(w)\rangle=-\frac{i v_g}{L}\frac{K_1(r)}d.
```

The scalar–derivative sign is negative. The manuscript's positive expression and the original `exact_Jphi` function are inconsistent with differentiating their cosine construction. The ghost boxed formula omits $v_g$ unless unit variance is assumed.

Define positive $A_b=2\sqrt{L/v_b}$ and the principal complex square root $A_g=\sqrt{L/(i v_g)}$. Normalize by

```math
\phi_c=A_b\phi_0,\qquad \beta_c=A_g\beta_0,\qquad\gamma_c=A_g\gamma_0,
\qquad s=-i\partial\phi_c,\quad p_{\rm gh}=-\beta_c,\quad q_{\rm gh}=-\gamma_c.
```

The symbols $p_{\rm gh},q_{\rm gh}$ denote ghost fields, not the radial momentum. They are `p,q` in `freefields.py`. Thus $\langle ss\rangle=K_2/d^2$, $\langle p_{\rm gh}q_{\rm gh}\rangle=-K_1/d$, and the reverse ghost ordering has the opposite sign. Same-species ghost covariances vanish after averaging angles, although they do not vanish conditional on a finite frequency pool.

For nonnegative derivative orders $a,b$ with $a+b\geq1$, the normalized scalar covariance is $(-1)^a(a+b-1)!K_{a+b}/d^{a+b}$. For $\partial^a\beta_c$ and $\partial^b\gamma_c$, it is $-(-1)^a(a+b)!K_{1+a+b}/d^{1+a+b}$. These formulas define all derivative conventions used here.

The canonical rank-two currents, with level $k$ and $Q=\sqrt{2(k+2)}$, are

```math
e=\beta_c,\qquad h=iQ\partial\phi_c+2:\gamma_c\beta_c:,
\qquad f=-iQ:\partial\phi_c\gamma_c:-k\partial\gamma_c-:\beta_c\gamma_c^2:.
```

In raw manuscript fields their coefficients are respectively $A_g$; $iQA_b,2A_g^2$; and $-iQA_bA_g,-kA_g,-A_g^3$. This is the complete cutoff-dependent readout map. Substitution of raw fields with unit coefficients is a different readout, even if both are called Wakimoto currents.

For A, $k=3$ and the physical basis is $J^1=(e+f)/2$, $J^2=(e-f)/(2i)$, $J^3=h/2$. It agrees with the saved matrix implementation using $(\sigma_x,-\sigma_y,-\sigma_z)/2$; $\sigma_a$ are Pauli matrices. In that implementation $J^3=-\sqrt{10}s/2+p_{\rm gh}q_{\rm gh}$.

B uses the full recursive parent already constructed from [de Boer–Fehér, §5.3](https://arxiv.org/html/hep-th/9611083#S5.SS3). Each step replaces rank $n$, level $\ell$ by rank $n-1$, level $\ell+1$, with a new scalar coefficient $\sqrt{(\ell+n)/(n(n-1))}$. The same $A_b,A_g$ normalization applies to each independent species. B has five scalars and fifteen ghost pairs; the selected Cartan uses three scalar coefficient squares $2.1,3.15,5.25$ and nine ghost coefficient squares equal to one. It is not a three-feature surrogate for the full parent.

## 4. Centering, Wick ordering and the stress tensor

Centering $F\mapsto F-\mathbb E F$ removes only its mean. For a centered Gaussian vector $X$, Wick ordering also removes all internal contractions. For example, with $C_{UV}=\mathbb E[UV]$,

```math
:\beta\gamma^2:_C=\beta\gamma^2-C_{\gamma\gamma}\beta-2C_{\beta\gamma}\gamma.
```

At finite width the field law is a mixture of Gaussians conditional on features and phases. Wick ordering using the **conditional** covariance is a different, feature-dependent observable. Averaging the conditional covariance before defining the subtraction does not commute with averaging products. The old Gaussian correlator programs use elementary cross-Wick contractions, including only fields at different insertions. They are not literal finite-network products.

Affine normal products are the regular coefficients in point-split current OPEs. Even when the elementary fields have already been Wick ordered, their current products generate derivative terms. Writing ordinary commutative products as $hh,ef,fe$, the literal manuscript expression simplifies identically to

```math
T_{\rm notes,raw}=\frac{h^2/2+2ef}{2(k+2)}
 =-\frac12(\partial\phi_0)^2-\frac{k}{k+2}\beta_0\partial\gamma_0.
```

The same polynomial after elementary field normalization still has ghost coefficient $-k/(k+2)$ and no background charge. Subtracting its expectation cannot supply the missing terms.

For normalized fields, the regular terms give instead

```math
\frac12:hh:_{\rm aff}+:ef:_{\rm aff}+:fe:_{\rm aff}
 =-(k+2):(\partial\phi_c)^2:-iQ\partial^2\phi_c
   -2(k+2):\beta_c\partial\gamma_c:,
```

```math
T_{\rm WZW}=-\frac12:(\partial\phi_c)^2:
 -\frac{i}{\sqrt{2(k+2)}}\partial^2\phi_c-:\beta_c\partial\gamma_c:.
```

Equivalently the correction to the ordinary normalized numerator is $-iQ\partial^2\phi_c-4:\beta_c\partial\gamma_c:$. This explicitly identifies what was lost by centering the commuting polynomial. A focused executable normal-product check reconstructs this stress tensor from the three saved A currents. This is a convention check, not a new algebra campaign.

In raw coordinates, the canonical stress has coefficients $-A_b^2/2$, $-iA_b/Q$, and $-A_g^2$. Its boson background charge is $-i/Q$. The boson central charge is $1-6/(k+2)$, the ghost contribution is two, and their sum is $3k/(k+2)$. At $k=3$ the canonical central charge is 1.8; the normalized literal polynomial instead has fourth-pole coefficient twice equal to $1+2[k/(k+2)]^2=1.72$ and is not the same Virasoro stress tensor. The original source's $k+1$ denominator would give 2.6875 for this fourth-pole test after normalization. These values are diagnostics of different polynomials, not different measured WZW central charges.

At finite cutoff this canonical polynomial is a transported continuum readout on smooth neural fields. Repeating point splitting on those smooth finite fields has no chiral pole to subtract and need not reproduce the affine normal product.

B retains its previously derived full parent stress minus the normal-ordered SU(3) denominator stress. The current task does not replace that coset polynomial with the manuscript's rank-two commuting product.

## 5. Finite-frequency contractions and repeated terms

Use normalized ghosts and $s$. Conditional on a frequency pool, after integrating Gaussian amplitudes and the scalar phase where appropriate, define $d=z-w$, $s_+=z+w$ and

```math
B_m=-\frac{2L}{m}\sum_j W_j^2\cos(2\operatorname{Re}(W_jd)),\quad
U_m=-\frac{2iL}{m}\sum_j W_j\cos(2\operatorname{Re}(W_js_+)),\quad
V_m=-\frac{2L}{m}\sum_j W_j\sin(2\operatorname{Re}(W_jd)).
```

$B_m$ is the scalar $ss$ covariance, $U_m$ is each same-species ghost covariance, and $V_m$ is the $\beta_c\gamma_c$ covariance. The ghost current product has conditional mean $U_m^2-V_m^2$. Its equal-insertion self-contractions vanish for $\beta_c\gamma_c$.

Define the single-feature ghost diagonal $S(z,w)$ by

```math
S(z,w)=\frac L4\left[\frac{K_2(2|s_+|)}{s_+^2}
                         -\frac{K_2(2|d|)}{d^2}\right].
```

At zero arguments the finite integral supplies the continuous extension. The exact finite-width ghost-current mean is

```math
\mathbb E[U_m^2-V_m^2]
 =-\left(1-\frac1m\right)\frac{K_1(|d|)^2}{d^2}+\frac{S(z,w)}m.
```

Consequently the dimensionless Cartan expectations have Gaussian means $C_A,C_B$ and finite-width corrections

```math
C_A=\frac52K_2-K_1^2,\qquad C_B=\frac{21}2K_2-9K_1^2,
```

```math
\mathbb E[d^2J^3_A(z)J^3_A(w)]=C_A+\frac{d^2S+K_1^2}{m},\qquad
\mathbb E[d^2J^3_B(z)J^3_B(w)]=C_B+\frac{9(d^2S+K_1^2)}m.
```

Every $K_n$ in these equations uses the same exact finite law. The difference of Gaussian means is $8(K_2-K_1^2)$. The continuum limit has $K_1=K_2=1$; this finite-cutoff difference does not disprove the embedding.

For another current component, the literal normalized rank-two readout gives

```math
\langle e(z)f(w)\rangle_m
 =\frac{kK_2(|d|)}{d^2}
 -\frac Lm\left[\frac{K_2(|d|)}{d^2}
 +\frac{K_2(|z+3w|)}{(z+3w)^2}\right].
```

The second term is the conditional $\beta(z)\beta(w)\gamma(w)^2$ contraction; it would be erased by conditional Wick ordering. Interchanging the insertion positions gives the reverse ordering. Thus a finite-width Cartan calculation alone cannot establish equivalence of all current components.

The raw coincident ghost fourth moment, with $r_z=|z|$, is

```math
\mathbb E[\beta_0(z)^2\gamma_0(z)^2]
 =-\frac{\pi v_g^2}{16Z_{\epsilon_p}m z^2}
 \int_{8r_zp_-}^{8r_zp_+}xJ_2(x)e^{-\epsilon_p x/(8r_z)}\,dx.
```

The manuscript's line 1765 has 32 instead of 16 in the denominator: a factor of two is missing. The separated-current calculation at 1894 is consistent with the corrected coincident limit. The original helper also uses Bessel order one where order two is required. Independent angular integration checks the correction.

For the normalized quadratic scalar stress $T_b=-\tfrac12(\partial\phi_c)^2$ and ghost stress $T_g=-\beta_c\partial\gamma_c$, the repeated-feature contributions are

```math
\langle T_b(z)T_b(w)\rangle_m
 =\frac{1-1/m}{2d^4}K_2(|d|)^2
  +\frac{9L}{32m d^4}K_4(2|d|),
```

```math
\langle T_g(z)T_g(w)\rangle_m
 =\frac{1-1/m}{d^4}K_2(|d|)^2
  +\frac{3L}{8m}\left[\frac{K_4(2|d|)}{d^4}
                         +\frac{K_4(2|s_+|)}{s_+^4}\right].
```

These expressions use Gaussian amplitudes. Add the background-charge contribution $-3K_4(|d|)/[(k+2)d^4]$ for the canonical rank-two stress. Its cross term with the quadratic scalar vanishes by the odd Gaussian moment. The scalar–ghost stress cross term vanishes even for the shared pool: its angular factor is $\mathbb E W^4=0$. Independence is sufficient but not necessary for that particular cancellation.

For all higher polynomial products, first perform Gaussian pairings **conditional** on frequencies and scalar phases. Expand products of empirical covariances by partitions of their feature indices. A block of $b$ equal indices has one radial factor $e^{-\epsilon_p p}/(Lp)$, not $b$ independent damping factors. Products of trigonometric factors produce signed sums of insertion positions and the corresponding higher harmonics. This rule covers the zero terms as well as the displayed repeated terms; replacing each empirical covariance by its mean discards these partitions. It also explains why using the squared one-feature weight for a repeated-index term gives the wrong law.

## 6. Shared versus independent pools

Let $a=z_1-z_2$ and $b=z_3-z_4$ be nonzero differences with $a\pm b\ne0$. Define the connected mixed moment as $\langle s(z_1)s(z_2)\beta_c(z_3)\gamma_c(z_4)\rangle$ minus the product of its two elementary expectations. If the scalar and ghost pools are shared, it equals $D(a,b)/m$, where

```math
D(a,b)=-2L\left[\frac{K_3(|b+a|)}{(b+a)^3}
                   +\frac{K_3(|b-a|)}{(b-a)^3}\right]
       +\frac{K_2(|a|)K_1(|b|)}{a^2b}.
```

For independent pools this mixed connected moment is exactly zero. This is a direct counterexample to identifying finite ensembles from elementary covariances. It does not require extending the earlier higher-current campaign. The conditional boson integration used in the production cost experiment is valid for the report's independent pools; applying it while conditioning on a shared ghost pool would be incorrect.

Gaussian amplitudes are also substantive at finite width. At a single position, a scalar feature $a\cos\alpha$ has variance $v_b/2$ and fourth cumulant $3v_b^2/8$ for Gaussian $a$. Replacing it by $\sqrt{v_b}\cos\alpha$ keeps that variance but changes the cumulant to $-3v_b^2/8$. The summed field's cumulant is divided by $m$. Removing amplitudes is not an unchanged finite ensemble; setting them to zero gives the zero field.

## 7. Endpoint bounds and order of limits

The normalized missing UV tail has the conservative bound

```math
|R_n^{\rm UV}(r)|\leq
\frac{(2r)^n}{2^{n-1}(n-1)!}\,
\epsilon_p^{-n}\Gamma(n,\epsilon_p p_+).
```

$\Gamma(n,x)=\int_x^\infty t^{n-1}e^{-t}dt$ is the upper incomplete gamma function. This uses $|J_n|\leq1$. The missing IR interval is integrated independently. The endpoint bound is distinct from floating-point and quadrature errors; the latter are checked separately. The saved error field for the Abel route contains endpoint-plus-IR-integration error, not a rigorous bound on library rounding.

Use fixed positive damping while controlling both endpoints, then take damping to zero at fixed noncoincident positions. Uniform control near coincident positions additionally requires damping small compared with the smallest separation. For two-cutoff extrapolation, check endpoints at the smaller damping too. The controlled fine setting uses $p_-=10^{-5}$, $p_+=1.6\times10^6$ and damping $0.000125$ and $0.0000625$; their UV products are 200 and 100. Upper cutoff 80 instead gives 0.01 and 0.005. It is not an effectively infinite annulus.

The width limit must also be controlled. The normalized field factors grow with $L$ and the high momentum moments grow as damping decreases. Taking damping to zero at fixed width does not establish a Gaussian limit. The finite-width formulas above show explicitly which moments retain $L/m$ corrections; sampling variance can impose a stronger width requirement. The continuum statement is about suitably normalized correlators, not convergence of an unnormalized probability density on an infinite annulus.

## 8. Additional manuscript/source issues, kept explicit

| Location | Finding |
|---|---|
| Manuscript 469 | Bessel derivative identity mixes the arguments $x$ and $z$ |
| Manuscript discussion after the definition of $I_n$ | For real positive $n$, ordinary improper convergence requires $n<3/2$, rather than $n<2$; its integer-order conclusion is unchanged |
| Manuscript small-radius formula around 549 | The coefficient omits the factor $a^{2n}$ for bounds $ar p_-,ar p_+$; fixed momentum damping also requires retaining the damped radial moment, because $\epsilon_x$ changes with $r$ |
| Manuscript scalar potential covariance | The cosine law yields $\langle\phi_c(z)\phi_c(w)\rangle=2\int_{p_-}^{p_+}e^{-\epsilon_p p}J_0(2rp)dp/p$, with negative logarithmic dependence; a positive-log field would require a further imaginary rescaling and corresponding current changes |
| Manuscript ghost Gaussian notation/indexing | Variance notation and the range of paired amplitude indices are inconsistent; the explicit construction above resolves the indexing without changing the law |
| Manuscript 2092 | The coefficient of $(\partial\phi)^2(\partial\phi)^2$ in the expansion of $h^2h^2$ should be $4/\alpha_+^4$, not $4/\alpha_+^2$, with $\alpha_+=(k+2)^{-1/2}$ |
| Original `Wakimoto.py`, scalar batches | One stress insertion is assigned an additional division by width, unlike the other insertion |
| Original `Wakimoto.py`, default regulator | The default regulator uses the module-level epsilon, even though the class stores an epsilon argument; alternate regulator choices define different laws |
| Original `Wakimoto.py`, SU(2) stress | Denominator $k+1$ differs from both the manuscript's $k+2$ and the full canonical normal product |
| `Wakimoto_claude.py` | The raw plotting classes and normalized dynamics class use distinct normalization/stress conventions; only the latter contains the canonical background charge |
| Saved `same_theory` estimator | Infinite-interval Abel factors describe Gaussian expectations; the old Cartan U-statistic removes the finite diagonal and therefore targets a different expectation from the literal finite network |

These discrepancies are recorded rather than patched in the manuscript. Canonical WZW conclusions apply only after the stated field map and normal-product choice. Literal finite-network conclusions apply only to the explicitly specified positive law, pool sharing and readout.
