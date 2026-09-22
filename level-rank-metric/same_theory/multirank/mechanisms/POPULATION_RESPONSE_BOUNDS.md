# Population response bounds for the recovered finite neural laws

The completed preconditioned fits recover the teacher's four amplitude parameters to within $8.01\times10^{-17}$ in the recorded arrays. This permits an analytic population-loss bound without estimating a tiny difference by a noisy empirical average. The result concerns the actual finite-width neural responses to shared randomness, including the unchanged physical current and full stress polynomials. It is not a bound on a quantum expectation-learning task, a proof of convergence of the optimizer, or an alpha-ranking result.

The calculation covers all 120 preconditioned fits in `learning/production_v2/results.json`. Width per pool is 16, the annulus is $[0.03,24]$, momentum damping is 0.3, and the reference momentum is 1. The script records both input hashes. No new fits or target choices were made.

## Numerical conclusion and arithmetic qualification

The table gives the largest upper-bound evaluation across twelve fits in each arm. The loss is the equally weighted population mean squared complex error in three currents and the full stress. Bounds are uniform in the positions and therefore apply also to fresh positions. The last column uses the smaller box containing the straight parameter segment between teacher and fit.

| Representation | Alpha arm | Full parameter-box bound | Segment-box bound |
|---|---|---:|---:|
| A | zero | $5.46\times10^{-15}$ | $1.95\times10^{-16}$ |
| A | conditional_MSE | $7.52\times10^{-19}$ | $8.02\times10^{-20}$ |
| A | derivative_robust | $4.84\times10^{-18}$ | $4.08\times10^{-19}$ |
| A | species_positive | $3.60\times10^{-19}$ | $2.93\times10^{-20}$ |
| A | bank_bias | $9.81\times10^{-13}$ | $2.37\times10^{-14}$ |
| B | zero | $25.89$ | $0.003178$ |
| B | conditional_MSE | $9.70\times10^{-8}$ | $2.24\times10^{-11}$ |
| B | derivative_robust | $7.56\times10^{-6}$ | $1.38\times10^{-9}$ |
| B | species_positive | $4.59\times10^{-8}$ | $9.00\times10^{-12}$ |
| B | bank_bias | $7.27\times10^5$ | $77.99$ |

These are consequences of analytic inequalities **conditional on a stated parameter enclosure**. The calculation adds $10^{-14}$ to each reported Euclidean teacher–fit distance, assuming that this covers interpretation/rounding error of the stored parameters and teacher. This radius is deliberately much larger than the recorded parameter discrepancies, but it is an assumption, not a validated enclosure produced by interval training. All integrals and bound arithmetic are evaluated in ordinary floating point, with a multiplicative $1+10^{-10}$ allowance. That allowance is not a formal error certificate. The exact analytic inequalities below are rigorous; the displayed numbers should be described as conservative evaluations of those inequalities under the stated rounding assumption.

This establishes a route from parameter recovery to small population response error for every A arm and three B arms under that assumption. B's zero arm has a useful but much weaker bound. B's bank-bias arm remains inconclusive at stringent error: absolute-coefficient and maximum-momentum envelopes discard substantial cancellation. Its loose upper bound is not evidence that its population loss is large. Because the achieved fits lie near the arithmetic floor, differences between upper bounds cannot establish a learning advantage between alphas.

## Amplitude law and parameter derivatives

Let $a$ be a standard real Gaussian. Define constants $c_1,c_2,v_1,c_{12},h,v_2$ and orthonormal functions $B_0,B_1,B_2$ by

```math
c_1=e^{-1/2},\quad c_2=2e^{-2},\quad
v_1=\frac{1-e^{-2}}2-c_1^2,\quad
c_{12}=\frac{e^{-1/2}-e^{-9/2}}2-c_1c_2,\quad
h=\frac{c_{12}}{v_1},\quad
v_2=\frac{1-e^{-8}}2-c_2^2-\frac{c_{12}^2}{v_1},
```

```math
B_0(a)=a,\qquad B_1(a)=\frac{\sin a-c_1a}{\sqrt{v_1}},\qquad
B_2(a)=\frac{\sin(2a)-h\sin a+(-c_2+hc_1)a}{\sqrt{v_2}}.
```

For either scalar or ghost species, let $\eta=(\eta_1,\eta_2)$ denote its two amplitude parameters, and set $n_\eta=\sqrt{1+\eta_1^2+\eta_2^2}$. The literal trainable amplitude and its parameter derivative are

```math
H_\eta(a)=\frac{B_0(a)+\eta_1B_1(a)+\eta_2B_2(a)}{n_\eta},\qquad
\partial_{\eta_j}H_\eta(a)=\frac{B_j(a)}{n_\eta}
-\frac{\eta_j H_\eta(a)}{n_\eta^2},\quad j\in\{1,2\}.
```

All three basis functions are odd, centered and orthonormal under the Gaussian measure. Thus $H_\eta$ remains centered with variance one, and the derivative has squared norm $(1+\|\eta\|^2-\eta_j^2)/(1+\|\eta\|^2)^2\le1$.

Let $\tau_j$ bound $|\eta_j|$ along the teacher–fit segment. The full-box calculation takes $\tau_1=\tau_2=0.15$; the segment calculation takes the larger endpoint absolute coordinate plus $10^{-14}$. Pointwise linear-growth and Lipschitz bounds for $B_j$ have constants

```math
A_1=\frac{c_1}{\sqrt{v_1}},\quad D_1=\frac1{\sqrt{v_1}},\quad
A_2=\frac{|-c_2+hc_1|}{\sqrt{v_2}},\quad D_2=\frac{1+|h|}{\sqrt{v_2}},
```

```math
\ell_1=\frac{1+c_1}{\sqrt{v_1}},\qquad
\ell_2=\frac{2+|h|+|-c_2+hc_1|}{\sqrt{v_2}}.
```

Here $|B_j(a)|\le A_j|a|+D_j$ and $|B_j'(a)|\le\ell_j$. For an even integer $q\ge2$, define the Gaussian absolute norm $g_q=((q-1)!!)^{1/q}$ and the amplitude norm envelopes $b_{j,q},u_q,v_{j,q}$. Double factorial denotes the product of positive odd integers through $q-1$.

```math
b_{j,q}=A_jg_q+D_j,\quad
u_q=g_q+\sum_{j=1}^2\tau_jb_{j,q},\quad
v_{j,q}=b_{j,q}+\tau_ju_q.
```

Then $\|H_\eta\|_q\le u_q$ and $\|\partial_{\eta_j}H_\eta\|_q\le v_{j,q}$ by Minkowski's inequality. Likewise define their amplitude-variable Lipschitz envelopes

```math
\ell_H=1+\sum_{j=1}^2\tau_j\ell_j,\qquad
\ell_{\partial j}=\ell_j+\tau_j\ell_H.
```

Both amplitude functions and their parameter derivatives remain odd, which is needed for their conditional mean to vanish.

## Field envelopes with the exact finite-law normalization

Write the finite radial normalizer as

```math
L_\alpha=\int_{p_{\rm IR}}^{p_{\rm UV}}
e^{-\epsilon p}(p/p_0)^{2\alpha}\,\frac{dp}{p}.
```

Here $p_{\rm IR},p_{\rm UV}$ are the finite endpoints, $\epsilon$ is momentum damping, $p_0$ is the reference momentum, and $\alpha$ is the relevant species' sampling exponent. For derivative order $d\ge0$, put $e_s=d+1-\alpha$ for the scalar jet $s_d=-i\partial^{d+1}\phi$ and $e_g=d+1/2-\alpha$ for either ghost jet. Define

```math
R_e=p_0^\alpha\max(p_{\rm IR}^e,p_{\rm UV}^e),\qquad
F_s=2\sqrt{L_\alpha}R_{e_s},\qquad
F_g=\sqrt{2L_\alpha}R_{e_g}.
```

The scalar coefficient sum of absolute squares is at most $F_s^2$; the ghost sum is at most $F_g^2$. The complex phase prefactors have modulus one. For each ghost feature the two independent real amplitude coefficients have relative squares $\cos^2 u$ and $\sin^2 u$, whose sum is one, so no additional factor two is required. The common $1/\sqrt m$ feature scaling cancels the number $m$ of terms in the sum of coefficient squares. Trigonometric arguments are real even at complex spatial positions because they depend on $2\operatorname{Re}(Wz)$, with complex frequency $W$ and position $z$.

A direct Minkowski bound gives $\sqrt m F u_q$ for a field and $\sqrt m F v_{j,q}$ for its active parameter derivative, where $F$ is $F_s$ or $F_g$ as appropriate. This is saved independently in the numerical result.

For clarity, the ghost bound groups the two real amplitudes within each neuron before applying Minkowski across neurons. If $B$ and $C$ are its real transformed amplitudes (or the real derivatives of those amplitudes), and $u$ is the real phase, then

```math
|C\cos u-iB\sin u|^2=C^2\cos^2u+B^2\sin^2u,
```

```math
\|C\cos u-iB\sin u\|_q^2
\le \cos^2u\,\|C\|_q^2+\sin^2u\,\|B\|_q^2.
```

The last step is Minkowski in $L^{q/2}$, valid for $q\ge2$. Equal marginal norm bounds therefore give one amplitude norm per neuron, not an extra factor $\sqrt2$. Independence between $B$ and $C$ is not needed for this inequality. Their relative complex phase is essential; a generic sum of two real amplitudes would need a different argument. The shared complex frequency prefactor multiplies the entire pair and changes only its modulus. This establishes the factor used above at nonzero, mixed phases as well as at the origin.


A stronger bound follows by conditioning on frequencies and phases. A centered real function of independent standard Gaussians with Lipschitz constant $\sigma$ satisfies $\Pr(|X|>t)\le2e^{-t^2/(2\sigma^2)}$. This follows from the Gaussian logarithmic Sobolev inequality and the Herbst argument; see [Ledoux, Measure Concentration, Transportation Cost, and Functional Inequalities, Section 2](https://www.math.univ-toulouse.fr/~ledoux/Bonn.pdf). Integrating the tail gives the following norm multiplier, where $\Gamma$ is the gamma function:

```math
C_q=\left[2^{q/2+1}\Gamma(q/2+1)\right]^{1/q}.
```

For complex fields, applying Minkowski to the sum of squared real and imaginary parts combines the two real coefficient norms into the complex coefficient norm. Consequently, with $V_{f,q}$ the norm envelope for field $f$ and $G_{f,j,q}$ that of its derivative with respect to the full four-parameter coordinate $j$,

```math
V_{f,q}=\min\{\sqrt m F u_q,\ C_qF\ell_H\},\qquad
G_{f,j,q}=\min\{\sqrt m Fv_{j,q},\ C_qF\ell_{\partial j}\}.
```

Inactive scalar/ghost parameter derivatives are zero. At $q=2$, the concentration expression is replaced by the sharper $F$ for both the field and each active derivative, using the exact variance relations above. All of these statements hold conditional on arbitrary legal frequencies and phases and hence after averaging their positive finite-annulus law. They do not assume that the finite fields are Gaussian.

## Propagation to unchanged current and stress outputs

Let $Y_o(\vartheta)$ be output $o$ of the physical polynomial readout at four-vector parameter $\vartheta$, with coefficients $c_{o,M}$ and monomials $M$. The four outputs are indexed by $o=1,\ldots,4$. A monomial of degree $r$ contains field factors $f_1,\ldots,f_r$, including repetitions. With $j=1,\ldots,4$ denoting a parameter coordinate, Hölder's inequality gives

```math
\|\partial_{\vartheta_j}\prod_{a=1}^r f_a\|_2
\le\sum_{a=1}^r G_{f_a,j,2r}\prod_{b\ne a}V_{f_b,2r}.
```

No independence between monomial factors is assumed. Summing absolute coefficients defines a uniform output-gradient bound

```math
D_{o,j}=\sum_{M}|c_{o,M}|\sum_{a=1}^{|M|}
G_{f_a,j,2|M|}\prod_{b\ne a}V_{f_b,2|M|}.
```

Constant monomials have derivative zero. Integrating the derivative along the straight segment between the teacher $\vartheta_*$ and fitted parameter $\widehat\vartheta$, then using Cauchy–Schwarz in the four parameter coordinates, yields the population result

```math
\mathbb E\left[\frac14\sum_{o=1}^4
|Y_o(\widehat\vartheta)-Y_o(\vartheta_*)|^2\right]
\le\|\widehat\vartheta-\vartheta_*\|_2^2
\frac14\sum_{o=1}^4\sum_{j=1}^4D_{o,j}^2.
```

The expectation is over fresh independent finite-network input randomness, with the same randomness supplied to teacher and student. Position averaging preserves this bound because its constants are position-uniform. The script substitutes the recorded Euclidean error plus the stated $10^{-14}$ enclosure assumption. This argument bounds the mathematical readout law, not every floating evaluation's error on arbitrarily large Gaussian draws.

## Executed checks and reproduction

The main calculation verified the amplitude Gram matrix with independent 100-point Gaussian quadrature and evaluated all 120 preconditioned fits. Seven independent offline tests checked the absolute amplitude and parameter-gradient moments at orders 2, 4, 8 and 16, exact derivative variances, pointwise linear-growth and Lipschitz bounds, the scalar linear-output prefactor, and the ghost two-amplitude phase normalization. All passed. The actual bound calculation verified its live Progress Relay connection and bounded terminal flush; viewer display is not claimed.

```powershell
./.venv/Scripts/python.exe level-rank-metric/same_theory/multirank/mechanisms/population_bounds.py --output level-rank-metric/same_theory/multirank/mechanisms/results/new_population_bounds
./.venv/Scripts/python.exe -m pytest level-rank-metric/same_theory/multirank/mechanisms/test_population_bounds.py -q
```

The retained numerical evidence is `results/population_bounds/results.json`, with offline-test output in `results/population_bounds/tests.xml`. This supplement strengthens the conclusion beyond empirical validation for the listed recovered laws under explicit arithmetic assumptions. The separate binomial intervals continue to describe the probability of passing a finite-batch empirical gate; they have not been relabelled as population-confidence intervals.

### Independent paired-ghost review

A second reviewer queried whether counting two amplitudes per neuron required an extra square-root-of-two factor. The explicit pairwise identity and norm inequality above resolve this without changing the bound. Eight added tests use two-dimensional Gaussian quadrature of the actual non-Gaussian sine amplitudes and both parameter derivatives, at phase pi/4 and phase -0.7, with moment orders 2, 4, 8 and 16. Fourth moments also agree with an independently expanded two-variable formula. All fifteen population-bound tests pass. The complete 120-fit calculation was rerun in results/population_bounds_review, with live connection and flush verified, and its entire result JSON is identical to the original. No numerical result was superseded.
