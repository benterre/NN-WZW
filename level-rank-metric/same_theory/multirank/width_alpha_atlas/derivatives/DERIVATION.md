# Derivative correlators at the frozen finite annulus

This extension differentiates the actual finite-annulus neural correlators, including their Gaussian references, before applying the physical plotting scale. It does not replace the finite law by a meromorphic continuum correlator. The two procedures are different at fixed damping and finite endpoints.

## Observable and sampling conventions

Write an insertion point as $z_i=x_i+i y_i$. The descendant operator uses the holomorphic Wirtinger derivative:

```math
\partial_{z_i}=\tfrac12(\partial_{x_i}-i\partial_{y_i}).
```

Here $x_i$ and $y_i$ are real spatial coordinates. A derivative holds the conjugate coordinate $\bar z_i$ fixed in the Wirtinger sense. The finite correlator generally depends on both $z_i$ and $\bar z_i$, so a derivative along the real axis and an ordinary complex-step approximation are not interchangeable with this definition.

For a two-point function of fields $O_1,O_2$, the additional observables are $\langle\partial O_1(z_1)\partial O_2(z_2)\rangle$ and $\langle\partial^2 O_1(z_1)\partial^2 O_2(z_2)\rangle$. The operator $O_i$ is a selected current or the stated physical stress readout. Every derivative acts on its own insertion; no endpoint is eliminated using assumed translation invariance.

The radial sampling density at spectral parameter $\alpha$ is

```math
P_\alpha(p,\theta)=\frac{(p/p_0)^{2\alpha}e^{-\epsilon_p p}}{2\pi L_\alpha p},\qquad
L_\alpha=\int_{p_{\mathrm{IR}}}^{p_{\mathrm{UV}}}(p/p_0)^{2\alpha}e^{-\epsilon_p p}\frac{dp}{p}.
```

Here $p$ is positive radial momentum, $\theta$ is the uniform angular coordinate, $p_0$ is the fixed momentum scale, $\epsilon_p$ is momentum damping, and $p_{\mathrm{IR}},p_{\mathrm{UV}}$ are the exact finite endpoints. The unchanged atlas values are $p_{\mathrm{IR}}=0.03$, $p_{\mathrm{UV}}=24$, $\epsilon_p=0.3$, and $p_0=1$. No endpoint limit or damping conversion is introduced by differentiation.

The fixed annulus bounds every spatial derivative of an elementary feature by a finite power of $p_{\mathrm{UV}}$. Finite products of Gaussian amplitudes have finite moments. Therefore the finite derivative orders used here commute with expectation under this law.

## Exact radial differentiation

Each saved rational recipe is a sum of products of radial symbols

```math
R_{r,n,w}(\boldsymbol z;\alpha)=
\int_{p_{\mathrm{IR}}}^{p_{\mathrm{UV}}}
L_\alpha^{r-1}(p/p_0)^{-2(r-1)\alpha}e^{-\epsilon_p p}
 p^{n}J_n(2p|Z_w|)e^{-in\arg Z_w}\frac{dp}{p},
\qquad Z_w=\sum_i w_i z_i.
```

The integer $r$ is half the number of elementary fields sharing a repeated feature index, $n$ is both the Bessel order and explicit momentum power in the existing recipe, $w=(w_i)$ is its integer Fourier wave, $J_n$ is the Bessel function of the first kind, and $\boldsymbol z$ is the vector of insertion points. At $Z_w=0$, use the continuous Bessel value instead of an undefined polar angle.

For $Z=R e^{i\vartheta}$ and fixed $p$, the Bessel recurrence gives

```math
\partial_Z\big[J_n(2pR)e^{-in\vartheta}\big]
=\frac{e^{-i(n+1)\vartheta}}2
\left[2pJ_n'(2pR)-\frac{n}{R}J_n(2pR)\right]
=-pJ_{n+1}(2pR)e^{-i(n+1)\vartheta}.
```

Here $R=|Z|$, $\vartheta=\arg Z$, and $J_n'$ denotes differentiation with respect to its real argument. Consequently,

```math
\partial_{z_i}R_{r,n,w}=-w_iR_{r,n+1,w}.
```

The identity is continuous at $Z_w=0$. A zero Fourier wave is a position-independent factor and its derivative is exactly zero. The operation raises momentum power and angular harmonic together; keeping the old Bessel order would compute a different observable.

For a radial product $F=\prod_{a=1}^{A}R_{r_a,n_a,w^{(a)}}$, differentiation is

```math
\partial_{z_i}F=-\sum_{a=1}^{A}w_i^{(a)}
R_{r_a,n_a+1,w^{(a)}}\prod_{b\ne a}R_{r_b,n_b,w^{(b)}}.
```

Here $A$ is the number of radial factors and $a,b$ label them. Apply this product rule repeatedly, sort the resulting factors, and combine equal products with exact rational complex coefficients. Repeated factors receive their complete multiplicity. No terms are removed by a floating-point threshold.

The transformation preserves the feature-index partition structure, so it preserves the complete inverse-width polynomial. If $m$ is the positive integer network width per pool and $c_j$ is the original coefficient of $m^{-j}$, then the differentiated finite-width bias is

```math
\Delta_{d_1,d_2}(m,\alpha;\boldsymbol z)
=\sum_{j\ge1}\frac{\partial_{z_1}^{d_1}\partial_{z_2}^{d_2}
 c_j(\alpha;\boldsymbol z)}{m^j}.
```

The nonnegative integers $d_1,d_2$ are derivative orders. The coefficient $c_0$ is also differentiated to define the matched Gaussian reference, although it is excluded from the bias sum. A derivative may cancel a coefficient exactly, but it cannot create a higher inverse-width degree by adding more elementary fields.

Neither a stationary two-point Gaussian limit nor continuum translation symmetry licenses replacing $\partial_{z_1}\partial_{z_2}$ by $-\partial_{z_1}^2$ in an arbitrary finite neural moment. Some repeated ghost-feature waves can have $\sum_i w_i\ne0$. The implementation retains all such dependence on absolute insertion positions. For one radial factor the total derivative is $-\big(\sum_i w_i\big)R_{r,n+1,w}$; it vanishes only when that wave sum vanishes or the factor is otherwise zero.

## Fixed physical scale

Define $z_{12}=z_1-z_2$. For a two-point correlator with undifferentiated engineering weights $h_1,h_2$, use the fixed post-differentiation scale

```math
S_{d_1,d_2}(\boldsymbol z)=
\frac{z_{12}^{h_1+h_2+d_1+d_2}}{\nu_1\nu_2}.
```

The current has $h_i=1$, the stress tensor has $h_i=2$, and a current in generator direction $t_i$ has $\nu_i=\sqrt{2\operatorname{Tr}(t_it_i^\dagger)}$. A stress insertion has $\nu_i=1$. The symbol $t_i^\dagger$ is the Hermitian conjugate. These are the same generator conventions as the parent atlas. The derivatives act on the raw correlator, not on $S$. Differentiating a previously normalized plot value would also differentiate its scale and would change the observable.

Thus the scale is $z_{12}^4$ for $\partial H\,\partial H$, $z_{12}^6$ for $\partial^2H\,\partial^2H$ or $\partial T\,\partial T$, and $z_{12}^8$ for $\partial^2T\,\partial^2T$, before generator normalization. The same scale is applied to matched direct and parent values and to their numerical error indicators. The plotted scalar is the magnitude of the resulting complex bias.

## Independent checks and scope

[verification_math.py](verification_math.py) independently differentiates small $SU(2)$ and $SU(3)$ current/stress field polynomials before the original feature/Wick compiler, and requires exact rational equality with differentiation of compiled radial recipes. This covers $HH$, $EF$, and $TT$ with derivative orders $(1,1)$ and $(2,2)$.

A second check uses fourth-order central differences in the real $x$ and $y$ coordinates to form the Wirtinger derivative. It checks individual finite Bessel integrals, including high derivative orders and zero waves, and all five saved polynomial coefficients for representative direct and parent correlators at both position configurations and three independently evaluated alpha values. Two finite-difference step sizes are recorded; these comparisons are numerical consistency evidence, not rigorous interval error bounds.

Exact bank checks also retain the known Cartan $k^2$ relation for the first inverse-width coefficient and identity controls at $k=1$. Here $k$ is the physical current-algebra level. The enlarged high-rank stress construction has separate source and equivalence checks; these derivative identities alone do not establish that construction.

Run from the repository root:

```powershell
.venv/Scripts/python.exe level-rank-metric/same_theory/multirank/width_alpha_atlas/derivatives/verification_math.py --output level-rank-metric/same_theory/multirank/width_alpha_atlas/derivatives/verification_math
```

The command reports progress locally and through the existing Progress Relay configuration, remains on CPU, and writes its connection status, bounded terminal flush, numerical discrepancies, exact checks, and source hashes. Successful transport does not establish that the viewer displayed the updates.

The executed [independent verification](verification_math/results.json) passed all 12 exact field-jet identities, 24 complete coefficient comparisons, seven radial checks, and the 29-pair exact controls. The largest recorded scaled discrepancy is $1.128\times10^{-7}$ for a full-recipe finite difference and $2.495\times10^{-8}$ for a radial finite difference; the scale is $\max(1,|v|)$, where $v$ is the analytically differentiated value. These are finite-difference consistency discrepancies, not the coefficient quadrature error indicators used by the plots. Both the small live smoke and the full command connected and confirmed bounded terminal flush. The 11 offline lifecycle checks passed in [the test report](progress_lifecycle_tests.xml).

## Verification of every saved derivative grid

[verification_arrays.py](verification_arrays.py) independently replayed the nominal radial recipes through the existing finite-annulus expectation engine, then recomputed all error arrays by reverse-order summation of the complete complex polynomial, without importing the production grid helpers. It also checked coordinates, exact degree masks, physical scales, propagated numerical floors, discrete minima, near-optimal regions, identity pairs, and the exact Cartan scaling relation.

The [production verification](verification_arrays/results.json) passed for all **288 matched map sets across all 29 pairs**, with **301 alpha nodes by 301 distinct integer widths** in each A/B panel. All **52,186,176** saved scalar error values were independently recomputed. The largest discrepancy divided by the larger of one and the compared magnitude was $2.329\times10^{-13}$ for coefficient replay and $8.448\times10^{-15}$ for plotted error values. Every recipe degree is retained: the saved degree axis contains the Gaussian term and all inverse-width terms through $m^{-3}$.

All evaluated cells and all 173,376 width-column minima are resolved according to their saved empirical numerical floors. This statement concerns the numerical resolution rule, not sampling uncertainty or a rigorous quadrature bound. The largest scaled coefficient quadrature differences were $1.669\times10^{-12}$ between orders 32 and 40, and $1.749\times10^{-12}$ between order 40 and order 48 with halved interval length. The largest scaled coefficient error indicator, including the absolute-term roundoff allowance, was $1.952\times10^{-11}$.

The complete discrete optimum summary is retained in the verification JSON at widths 1, 32, 256, 8192, and 262144. For example, in the first position configuration of $SU(3)$ at level 4 and width 8192, the direct/parent minimizers are $0.253333/0.253333$ for $\partial H\,\partial H$, $0.84/0.84$ for $\partial^2H\,\partial^2H$, $0.84/0.826667$ for $\partial T\,\partial T$, and $1.44/1.253333$ for $\partial^2T\,\partial^2T$. These are minima on the evaluated alpha grid, not continuous-domain optimization claims.

Reproduce the full array verification from the repository root:

```powershell
.venv/Scripts/python.exe level-rank-metric/same_theory/multirank/width_alpha_atlas/derivatives/verification_arrays.py --input level-rank-metric/same_theory/multirank/width_alpha_atlas/derivatives --output level-rank-metric/same_theory/multirank/width_alpha_atlas/derivatives/verification_arrays_reproduced
```

## Selected-current scaling and alpha minima

The bounded [exact current check](current_scaling/results.json), reproduced by [current_scaling.py](current_scaling.py), compares complete rational bias recipes. Both current descendant orders retain only the $m^{-1}$ term. For the saved selected Cartan components, all 29 pairs satisfy

```math
\Delta_B^{HH}(m,\alpha)=k^2\Delta_A^{HH}(m,\alpha).
```

For the saved non-Cartan $EF$ components, all 14 supported pairs satisfy

```math
\Delta_B^{EF}(m,\alpha)=k\Delta_A^{EF}(m,\alpha).
```

Here $A$ denotes the direct realization, $B$ the parent realization, $k$ the physical level, and the superscript specifies either of the first- or second-derivative two-point observables in that generator sector. These equalities concern the complete finite-width bias relative to each realization's own Gaussian reference. They do not assert equality of Gaussian references, prior laws, or arbitrary untested current components, and are not presented as an all-rank theorem.

The sole inverse-width power makes each selected-current minimizing alpha independent of width. On the saved grids, the minimizer is also identical across all supported pairs and both realizations for a fixed observable and position configuration:

| Current observable | Configuration 1 | Configuration 2 | Supported pairs |
| --- | ---: | ---: | ---: |
| $\partial H\,\partial H$ | 0.253333 | 0.386667 | 29 |
| $\partial^2H\,\partial^2H$ | 0.840000 | 0.826667 | 29 |
| $\partial E\,\partial F$ | 0.880000 | 0.613333 | 14 |
| $\partial^2E\,\partial^2F$ | 1.186667 | 0.893333 | 14 |

These values identify discrete grid minima at the stated finite regulator and insertion positions. They are not universal recommended alpha values. Stress descendants retain additional inverse-width powers in the parent realization and can exhibit different behavior.
