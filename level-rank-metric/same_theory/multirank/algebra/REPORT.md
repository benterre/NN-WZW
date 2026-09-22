# Multirank current algebra, exact finite-width sectors, and finite stress lifts

This report extends the frozen SU(2) level-three comparison without changing its ensemble or original metric. It provides an exact selected-sector atlas for all 29 requested ordered pairs, full polynomial current and stress readouts for the 14 core/control pairs, a group-theoretic amplification law, and a constructive finite-readout improvement. The selected banks are not complete tensors over every color component. Large-parent results are exact Cartan reductions, not full off-diagonal/stress banks.

The regulator is deliberately the earlier finite annulus: $p_-=0.03$, $p_+=24$, momentum damping $\epsilon_p=0.3$, and reference momentum $p_0=1$. Every numerical width-bias comparison here uses the corresponding regulated Gaussian mean of that same readout. It does not measure total error relative to an unregulated WZW theory. All widths in coefficient plots are analytic evaluations, not simulated networks.

## Construction, source conventions, and the physical quotient

Let $N$ be the physical matrix size, $k$ its positive integer affine level, and $R=Nk$ the parent matrix size. Let $I^{(r,\ell)}$ denote the recursive matrix current for $\mathfrak{su}(r)$ at level $\ell$. The direct current is $J_A(t)=\operatorname{Tr}(tI^{(N,k)})$. The parent current is $J_B(t)=\operatorname{Tr}((t\otimes 1_k)I^{(R,1)})$. The denominator uses $D(u)=\operatorname{Tr}((1_N\otimes u)I^{(R,1)})$. Here $t$ and $u$ are traceless matrices of sizes $N$ and $k$.

The recursive current uses Section 5.3, equations (5.7)–(5.8), of [de Boer–Feher](https://arxiv.org/pdf/hep-th/9611083). At each recursion the smaller algebra's level increases by one. The code retains this shift and all derivative terms, with elementary ordering distinct from affine normal products. Its rational variables are $\xi_i=\sqrt{\lambda_i}s_i$, where $s_i$ has unit holomorphic double-pole contraction and $\lambda_i=(\ell+r)/[(r-i)(r-i-1)]$, with $i=0,\ldots,r-2$. This rational representation avoids reconstructing square-root coefficients from floating-point output.

The tensor embeddings obey

```math
[t\otimes1_k,1_N\otimes u]=0,\qquad
\operatorname{Tr}_{Nk}[(t\otimes1_k)(v\otimes1_k)]
=k\operatorname{Tr}_N(tv),\qquad
\operatorname{Tr}_{Nk}[(t\otimes1_k)(1_N\otimes u)]=0.
```

Here $v$ is another traceless $N\times N$ matrix. Thus the inherited levels are exactly $k$ and $N$, and the mixed singular OPE vanishes. These identities are checked with exact rational matrices; through the core atlas they are also checked directly with literal free-field singular contractions. Several independent simple-root directions and a three-root cycle are included when $N>2$.

The physical statement applies to simple, integrable vacuum modules at positive integer levels. [Ostrik–Sun, Theorem 4.1 and Corollary 4.2](https://arxiv.org/pdf/1208.5131) give a multiplicity-free vacuum branching with a bijection between the paired weights. The proof on page 14 explicitly identifies the vacuum-vacuum term as the only summand with a vacuum second factor. Taking vectors commuting with the denominator therefore gives

```math
\operatorname{Com}\bigl(L_N(\mathfrak{su}(k)),L_1(\mathfrak{su}(Nk))\bigr)
=L_k(\mathfrak{su}(N)).
```

The symbols $L_\ell(\mathfrak g)$ denote simple affine vacuum vertex algebras. The source's conformal embedding discussion requires the integrable setting; an unrestricted auxiliary Wakimoto Fock space does not satisfy those hypotheses. The parent generally contains non-vacuum paired summands, so replacing the parent with a bare tensor product loses extension data. The $k=1$ entries are identity controls, not new duality evidence. Swapping $N,k$ changes the physical theory and defines a different within-theory comparison.

For every core pair the code constructs the full denominator and coset stress, using affine normal products rather than elementary multiplication. If $M_{ij}=\sum_{a=1}^k I_{(i,a),(j,a)}$ and $D_{ab}=\sum_{i=1}^N I_{(i,a),(i,b)}$, the two separately labelled parent lifts are

```math
T_C=T_P-\frac{1}{2(N+k)}\sum_{a,b=1}^{k}:D_{ab}D_{ba}:_{\rm affine},
\qquad
T_S=\frac{1}{2(N+k)}\sum_{i,j=1}^{N}:M_{ij}M_{ji}:_{\rm affine}.
```

Here $T_P$ is the parent free-field stress, $T_C$ the baseline coset lift, and $T_S$ the physical Sugawara lift of the same embedded currents. All three current matrices are traceless; the implementation nevertheless retains the completeness formula's trace subtraction. Taylor terms from cross-contractions are included when constructing the affine normal product.

The quotient conformal vectors agree. Their auxiliary difference $Q=T_C-T_S$ need not vanish as a free-field polynomial. The source's conformal embedding and simple-vacuum branching prove physical equality. An observed zero auxiliary norm would not prove it, and is not the argument used here. Exact checks also show that $Q$ has regular OPE with selected physical and denominator currents.

## Exact Cartan reduction and all-pair amplification

Let $h=\operatorname{diag}(h_0,\ldots,h_{r-1})$ be a real traceless diagonal generator of a size-$r$, level-$\ell$ realization. Define $g_{ij}(z)=p_{ij}(z)q_{ij}(z)$ for each independent ghost pool with $i<j$. Then its literal finite current is

```math
J_h(z)=\sum_{i=0}^{r-2} a_i(h)\xi_i(z)
+\sum_{0\leq i<j<r} w_{ij}(h)g_{ij}(z),
\qquad
a_i(h)=(r-i-1)h_i-\sum_{j>i}h_j,
\qquad w_{ij}(h)=h_j-h_i.
```

The $\xi_i$ are independent scalar pools. Different ghost pairs are independent; the two outputs within one ghost pair share their feature law exactly as in the frozen ensemble. The coefficients above are obtained by summing the recursive diagonal current, not fitted from moments. The closed form makes the full Cartan span inexpensive even when the off-diagonal recursion expands into many terms.

For diagonal generators $h^{(1)},\ldots,h^{(q)}$, define the ordered positive-root tensor and scalar tensor

```math
S_q(h^{(1)},\ldots,h^{(q)})
=\sum_{i<j}\prod_{a=1}^{q}w_{ij}(h^{(a)}),
\qquad
A_q(h^{(1)},\ldots,h^{(q)})
=\sum_i\lambda_i^{q/2}\prod_{a=1}^{q}a_i(h^{(a)})
\quad(q\ \text{even}).
```

The independent-pool cumulant rule gives

```math
\kappa_q(J_{h^{(1)}}(z_1),\ldots,J_{h^{(q)}}(z_q))
=A_q\,\kappa_q(s(z_1),\ldots,s(z_q))
+S_q\,\kappa_q(g(z_1),\ldots,g(z_q)).
```

For odd $q$ the scalar term is zero. The symbols $s$ and $g=pq$ denote one representative scalar and ghost-pair output with the established normalized law. Their moments retain every finite-feature partition and every same-insertion term. The connected four-current expression subtracts the three population pair products; it is not a finite-sample connected estimator.

Under $h\mapsto h\otimes1_k$, each physical positive root appears exactly $k^2$ times, while roots within one replicated block have zero weight. Therefore, for all orders $q$ and all diagonal directions,

```math
S_q^{B}=k^2S_q^{A}.
```

This is a counting identity, independent of $\alpha$, width, endpoints, damping, or insertion positions. It was checked for orders 2, 3, 4, and 6 on all 29 pairs, and the 2/3/4-current reduction was compared against the generic species compiler on five independent pairs. This identity does not make every total higher cumulant scale by $k^2$: the scalar tensor $A_q$ changes differently. For example,

```math
A_2^{A}=(N+k)\operatorname{Tr}(hv),\qquad
A_2^{B}=k(Nk+1)\operatorname{Tr}(hv),\qquad
S_2^{A}=N\operatorname{Tr}(hv).
```

Here $h,v$ are any two physical diagonal generators. For even order $q>2$, the separate scalar coordinate power sums retain information about the chosen Wakimoto scalar basis. The exact Cartan three-current moment vanishes in this particular law; it remains in the catalogue as a symmetry check. Higher-rank root-cycle probes in the core banks have nontrivial three-current information.

For $d=z-w$, let $K_1$ and $K_2$ be the original dimensionless finite-annulus derivative kernels, defined by

```math
K_n(d)=\frac{2|d|^n}{(n-1)!}
\int_{p_-}^{p_+}p^{n-1}e^{-\epsilon_p p}J_n(2|d|p)\,dp,
\qquad n=1,2.
```

Here $J_n$ is the Bessel function of the first kind. The Gaussian Cartan means are

```math
d^2\langle J_h(z)J_v(w)\rangle_{A,\infty}
=\operatorname{Tr}(hv)[(N+k)K_2-NK_1^2],
```

```math
d^2\langle J_h(z)J_v(w)\rangle_{B,\infty}
=\operatorname{Tr}(hv)[k(Nk+1)K_2-Nk^2K_1^2].
```

Their finite-cutoff difference is $N(k^2-1)\operatorname{Tr}(hv)(K_2-K_1^2)$. It vanishes in the controlled continuum limit $K_1,K_2\to1$, but not at the finite main regulator. Taking $N=2,k=3,\operatorname{Tr}(h^2)=1/2$ reproduces exactly $C_A=(5/2)K_2-K_1^2$ and $C_B=(21/2)K_2-9K_1^2$.

Each Cartan two-current correction has degree exactly one unless its group coefficient or radial coefficient vanishes. If $c_g(\alpha;z,w)$ denotes the dimensionless one-ghost-pool correction, equal per-pool width $m$ gives

```math
\Delta_A=\frac{S_2^A c_g}{m},\qquad
\Delta_B=\frac{k^2S_2^A c_g}{m}.
```

This proves the previous factor nine as the case $k=3$. It applies to mixed diagonal directions and unequal physical ranks. It does not cover arbitrary off-diagonal currents, shared pools, altered finite readouts, or separately chosen laws in each root pool.

## Execution scope and degree catalogue

All 29 ordered pairs have finite coefficient arrays on 61 values of $\alpha\in[-1,2]$, two separated position configurations, and analytic evaluations at widths 64, 256, 1024, 8192, and 65536. The coefficient arrays retain powers through degree four as a storage convention; exact recipe catalogues determine the actual degrees, including exact zero rows.

The 14 core/control entries construct every matrix current and both complete stress polynomials. Their rank-aware selected banks contain adjacent Cartans spanning the full Cartan subalgebra, a fixed dense Cartan direction, mixed diagonal moments, an opposite-root pair, root–Cartan triples, four-root products, a three-root cycle for $N>2$, and $TT$, $TJ$, and $TJJ$ probes. This is not an enumeration of every color tensor entry. For all twelve nontrivial core pairs, direct $TT$ has degree one and baseline parent $TT$ has degree three. The two identity controls match exactly.

The 15 extension pairs execute exact Cartan moments through connected order four and exact tensor-generator embedding checks. The first seven also expanded the parent during the original run, but their completed finite banks remain Cartan-only. For the last eight, diagonal readouts are constructed directly, avoiding the expanding off-diagonal polynomial representation. No extension entry is labelled a completed full stress bank. This precise reduction, rather than an unexecuted promise of a larger sweep, is what reaches $SU(24)$.

`results/registry.json` records per-pair sectors, coefficient degrees, field counts, timings, embedding checks, and deterministic readout hashes. `results/recipes.pkl` stores exact rational radial recipes; `results/coefficients.npz` stores their integrated values. The primary coefficient compiler is inherited unchanged. The new independent-pool cumulant reduction is checked against it rather than replacing it without comparison.

For size $r$, the number of feature pools is $F(r)=(r-1)+r(r-1)/2=(r-1)(r+2)/2$. Each feature carries four real random parameters in the stipulated law. Thus equal per-pool width means $mF(N)$ versus $mF(Nk)$ features, and four times those numbers of parameters. It does not mean equal resources. These counts include all scalar and ghost pools, whereas the conditional allocation calculation below counts only the explicitly active ghost pools.

## Fixed metrics and selected-bank results

Each component uses the old engineering position scale. Each current additionally has the common analytic generator normalization $1/\sqrt{2\operatorname{Tr}(tt^\dagger)}$. No level-dependent whitening or separate normalization of the two realizations is used. The extensive quantity sums squared component errors, averaging only over positions and real/imaginary coordinates. The intensive quantity averages within each included sector and then equally across sectors. Sector errors and the worst component are saved alongside it.

The grid minima are numerical minima on the declared grid, not global certificates. Core and extension banks have different completed sectors, so their aggregate numbers must not be treated as one uniform full-bank benchmark. This explains why the new SU(2) level-three minimum differs slightly from the frozen 52-component benchmark: it is a new, explicitly labelled bank, and the original benchmark is preserved.

![Pair minima on the declared grid](analysis/alpha_star_atlas.png)

The root/stress banks consistently favor positive $\alpha$ near 1.05–1.15 at this finite regulator. The extension Cartan banks reach values near 1.20 on some level-heavy direct realizations. These are interactions between scalar power sums, replicated ghosts, and composite readouts; the law $\alpha=d$ for one coincident real derivative is not a theorem about these separated complex currents.

![Equal feature budgets in the core atlas](analysis/equal_feature_core.png)

Direct realizations have smaller optimized width bias at equal total feature budget for every tested nontrivial core pair and budget. This is a deterministic finite-width result. The plot includes neither raw sampling variance nor wall-clock speedup, and cannot establish universal compression or learning superiority.

## A finite stress lift removes the cubic width term

Keep the baseline $T_C$ unchanged, and define a distinct finite readout

```math
T_\eta=(1-\eta)T_C+\eta T_S,\qquad 0\leq\eta\leq1.
```

The interpolation parameter $\eta$ is called `lambda` in the saved arrays; it is unrelated to the scalar variances $\lambda_i$. Every member projects to the same physical conformal vector in the simple vacuum quotient. Its finite law, regulated Gaussian mean, construction cost, and sampling noise may differ.

The exact coefficient of $1/m^3$ in $\langle T_\eta(z)T_\eta(w)\rangle$ has the factor $(1-2\eta)^2$ in every tested pair. Taking the greatest common divisor of all its rational radial-coefficient polynomials finds precisely this common quadratic factor. At $\eta=1/2$ every cubic radial monomial cancels before any integration. The resulting $TT$ polynomial has degree two, not degree one. Pure physical Sugawara, $\eta=1$, retains degree three.

There is a concrete root explanation for the discovered cancellation. A parent ghost connecting $(i,a)$ and $(j,b)$ with $i\ne j$ and $a\ne b$ contributes a pure $(pq)^2$ coefficient $+1/(N+k)$ to $T_S$ and $-1/(N+k)$ to $T_C$. There are $N(N-1)k(k-1)/2$ such crossed roots. Let $U_3$ be the degree-three recipe of the single-pool moment $\langle(p^2q^2)(z)(p^2q^2)(w)\rangle$. The exact completed core catalogues satisfy

```math
c_{C,3}=\frac{N(N-1)k(k-1)}{2(N+k)^2}U_3.
```

All 21 surviving degree-three radial monomials obey this identity, including falling-factorial terms containing products of several lower feature moments. For the independently compiled stress cross moments, their corresponding coefficients are $+U_3,-U_3,-U_3,+U_3$ times the same group factor for $CC,CS,SC,SS$. Thus the midpoint cancellation is an identity of complete recipes, not a cancellation seen at one set of positions. The explicit computations establish this on the listed completed pairs. A proof that *all* other high-degree multivariate terms reduce to this universal recipe for arbitrary $N,k$ remains a separate generalization; the isolated-root argument alone does not prove that exhaustive statement.

![Finite stress interpolation](analysis/finite_lifts.png)

Removing the highest finite polynomial degree does not remove the leading $1/m$ error. At width 8192, the best two-position unscaled $TT$ grid designs lie near $\eta=0.23$–$0.32$ for the four discovery pairs, with $\alpha$ near 0.46–0.48. For $(2,3)$ the best grid value is approximately $5.695\times10^{-4}$, versus $8.783\times10^{-4}$ for the optimized coset endpoint and $1.576\times10^{-3}$ for optimized physical Sugawara. These figures use each lift's own regulated Gaussian reference. They are neither continuum-error gains nor raw-noise gains. The midpoint may require more elementary polynomial work than the baseline.

## Original full-bank and fresh Ward consequences of the stress lift

The midpoint identity was verified on eight complete pair computations: $(2,2),(2,3),(3,2),(3,3),(2,4),(4,2),(2,5),(5,2)$. Fresh insertion-swapped recipes require the exact harmonic identity $R(r,n,-v)=(-1)^nR(r,n,v)$ before symbolic coefficient comparison. A diagnostic that omitted this canonicalization falsely reported an obstruction; it is preserved as `cubic_obstruction_precanonical_invalid.json` and excluded from conclusions. Directly compiled discovery recipes were unaffected. `group_tensor_results.json` contains the corrected all-core group-factor and eight-pair midpoint checks.

A separate calculation returns to the **unchanged original 52-complex-component bank** and $W=I_{104}/104$, retaining every original current readout. Only the stress lift changes. The fresh bank uses the previous four fresh configurations, extra generator patterns, and $I_{128}/128$. Results at $m=8192$ are:

| Positions | Alpha | Coset full width RMS | Midpoint full width RMS | Physical Sugawara full width RMS |
|---|---:|---:|---:|---:|
| Original | 0 | 0.3118065184 | 0.3124966020 | 0.3133077924 |
| Original | 1.04 | 0.0086679702 | 0.0087121503 | 0.0092623314 |
| Fresh | 0 | 0.2610185847 | 0.2613830232 | 0.2618168025 |
| Fresh | 1.04 | 0.0086851713 | 0.0089359160 | 0.0095718095 |

The enlarged fresh bank is not identical to the original metric. Restricting its saved arrays to the original thirteen patterns at four fresh positions restores exactly $W=I_{104}/104$. The remaining three patterns are additional constraints, reported separately without changing the objective:

| Alpha, width 8192 | Fresh original metric: coset | Midpoint | Physical Sugawara |
|---|---:|---:|---:|
| 0 | 0.2891026479 | 0.2893051574 | 0.2895464257 |
| 1.04 | 0.0095027814 | 0.0096317966 | 0.0100151259 |

At alpha 1.04, the additional twelve complex probes have RMS values 0.00331552, 0.00488467, and 0.00734795 for coset, midpoint, and physical Sugawara, using their own $I_{24}/24$ descriptive normalization. Their worst absolute complex errors are 0.00807622, 0.01719607, and 0.02866031. Thus the midpoint's disadvantage survives fresh validation in the unchanged original physical metric; it also worsens the added constraints. These values are a direct summary of the saved coefficients, with no further fitting, integration, or readout change. The executable command is `.venv/Scripts/python.exe level-rank-metric/same_theory/multirank/algebra/summarize_lift_validation.py`; its source hash and results are in `lift_full_bank_results/fresh_fixed_metric.json`.

The frozen baseline is reproduced to numerical precision. The midpoint improves the isolated $TT$ sector but slightly **worsens the original full width-bias metric**, and worsens it more clearly on fresh positions. At alpha 1.04, original $TT$ sector RMS decreases from 0.00368998 to 0.00172342, while $TJJ$ rises from 0.00645281 to 0.00796702. On fresh positions, $TT$ decreases from 0.00275906 to 0.00133148 but $TJJ$ rises from 0.00408978 to 0.00743829. The $TJ$ and $TJJ$ degrees remain one and two; only $TT$ loses degree three.

Common continuum stress Ward targets were checked separately: the scaled values are $c/2=0.9$ for $TT$, zero for $TJ$, and $k/2=1.5$ for the tested normalized $TJJ$ components. Here $c=9/5$ and $k=3$. At this finite regulator their Gaussian residuals are substantial. For example, original coset/physical/midpoint $TT$ Gaussian residual RMS values are approximately 0.9910, 0.3902, and 0.6179. The original $TJJ$ values are 0.8304, 0.5558, and 0.6925. Thus different lifts can improve cutoff error while worsening width-only error. These are different objectives; the lift test does not erase the cutoff budget or claim a learning advantage. All numerical arrays and exact changed recipes are in `lift_full_bank_results/`.

## An exact resource lower bound and conditional MSE allocation

For one real diagonal generator, let $w_e$ be the nonzero root weight of ghost pool $e$, and give that pool an integer width $m_e$. Under one common spectral law, the exact dimensionless two-current bias is

```math
\Delta=c_g\sum_e\frac{w_e^2}{m_e}.
```

At a continuous active-ghost feature budget $M=\sum_e m_e$, Cauchy–Schwarz gives the attainable lower bound

```math
\sum_e\frac{w_e^2}{m_e}\ \geq\
\frac{(\sum_e|w_e|)^2}{M},
\qquad m_e=\frac{M|w_e|}{\sum_f|w_f|}
```

when these widths meet the lower-width constraints. Integer widths require rounding and possibly unused features. Repeating every active root $k^2$ times multiplies $\sum|w_e|$ by $k^2$. Consequently the optimum fixed-budget bias coefficient is amplified by $k^4$, and the parent needs $k^4$ active ghost features for the same nonzero bias in this restricted class. This is an exact architectural lower bound for the Cartan mean, not a stochastic speedup. It does not survive arbitrary per-pool spectral choices, sharing, readout changes, or a probe for which $c_g=0$. It also does not equate own-regulator targets with a common continuum target.

The conditional radial estimator analytically integrates Gaussian amplitudes, angles, and scalar pools while preserving the same finite-network mean. Its variance is not raw-network variance. For one pool, write its complex variance as $v(m)=v_1/m+v_2/m^2+v_3/m^3$, where the three coefficients come from the exact degree-two Hoeffding decomposition of the original radial statistic. Let $S$ be the number of independent conditional estimates. Then

```math
\operatorname{MSE}=|c_g|^2\left(\sum_e\frac{w_e^2}{m_e}\right)^2
+\frac1S\sum_e w_e^4
\left(\frac{v_1}{m_e}+\frac{v_2}{m_e^2}+\frac{v_3}{m_e^3}\right).
```

The mean-square error here is the squared complex error; dividing by two gives mean error per real coordinate. Pool independence is essential. The variance term's convexity on $m\geq1$ is equivalent to nonnegativity of $v_1m^2+3v_2m+6v_3$. This quadratic is positive for every integrated coefficient set used here. Convexity makes a supporting tangent a global lower bound for the continuous allocation objective. We report the resulting objective gap, feasibility, and a feasible integer allocation. This is a deterministic optimization certificate conditional on the numerical integral coefficients, not interval-certified quadrature.

All 232 cases, comprising 29 pairs, two realizations, and $\alpha\in\{0,0.48,1.04,2\}$, were executed at $M=8192$, $S=2048$. All solvers passed; the largest relative supporting-plane gap was below $4.3\times10^{-6}$ and the largest budget residual below $10^{-12}$. At $(N,k)=(3,4)$ and $\alpha=0.48$, direct continuous widths are approximately 1386.38 for each weight-$1/2$ root and 5419.25 for the weight-one root. Its integer MSE is $2.612\times10^{-7}$ versus $3.898\times10^{-7}$ for equal widths. The parent has 32 and 16 roots of those magnitudes and obtains integer MSE $2.870\times10^{-4}$ versus $3.706\times10^{-4}$ for equal widths. These are analytical conditional-estimator values, not sampled confidence intervals.

![Unequal widths at a fixed active-feature budget](analysis/conditional_allocation.png)

The familiar asymptotic conditional $k^4$ *work* law has a different derivation: at equal width, replicated independent ghosts multiply conditional variance by $k^2$, while matching the leading bias requires $m_B\simeq k^2m_A$. In the leading $1/m$ variance regime this leaves uncertainty per estimate comparable, but multiplies active-ghost work by $k^4$. Full-pool feature work instead scales as $k^2F(Nk)/F(N)$, not exactly $k^4$. Raw-bank noise, endpoint tails, setup work, and finite-width higher variance terms can change the actual cost ratio.

## Numerical checking, resource failures, and reproducibility

The atlas has 42 dedicated tests, including exact generic-versus-reduced Cartan moments, all-pair root sums, identity controls, affine normal ordering, and an independently integrated Cartan benchmark. Independent quadrature refinement is stored in `results/independent_checks.json`; orders 24 and 32 agree within $2.87\times10^{-14}$ under the reported relative-or-unit scaling. Exact recipes prove combinatorial cancellations; quadrature agreement checks the numerical integration, not every physical interpretation.

An inherited unbounded `ExactWick.partial` cache retained prior instances and raised the first atlas process to roughly 27 GB. Its 21 completed pair checkpoints were preserved. The jobs were stopped and repaired: cache lifetime is explicit, singular contractions without any possible elementary pairing are skipped, and singular-OPE caching is capped by periodic clearing after 20,000 entries. A subsequent large off-diagonal expansion was replaced by the exact diagonal reduction. The remaining eight pairs completed in about 19 seconds. Fresh large-lift attempts were likewise retained as incomplete until rerun with the bounded algorithm. None of these failures changes a saved completed coefficient cell.

The relay connection and terminal-flush results are recorded per completed command. Manually stopped attempts do not have confirmed terminal flushes. Viewer display was not verified by this calculation. Current low-memory runs use CPU only, and no manuscript or frozen baseline file is changed.

The commands below assume the repository root and its existing virtual environment. Output directories must be new, except for an explicitly requested checkpoint resumption.

```powershell
.venv/Scripts/python.exe level-rank-metric/same_theory/multirank/algebra/atlas.py --output level-rank-metric/same_theory/multirank/algebra/reproduced_atlas
.venv/Scripts/python.exe level-rank-metric/same_theory/multirank/algebra/finalize_algebra.py --input level-rank-metric/same_theory/multirank/algebra/reproduced_atlas
.venv/Scripts/python.exe level-rank-metric/same_theory/multirank/algebra/analyze_atlas.py --input level-rank-metric/same_theory/multirank/algebra/reproduced_atlas --output level-rank-metric/same_theory/multirank/algebra/reproduced_analysis
.venv/Scripts/python.exe level-rank-metric/same_theory/multirank/algebra/finite_lifts.py --output level-rank-metric/same_theory/multirank/algebra/reproduced_lifts
.venv/Scripts/python.exe level-rank-metric/same_theory/multirank/algebra/allocations.py --output level-rank-metric/same_theory/multirank/algebra/reproduced_allocations
.venv/Scripts/python.exe -m pytest level-rank-metric/same_theory/multirank/algebra/test_atlas.py -q
```

The portable interfaces are `atlas.build_pair(N,k)`, `atlas.generator_specs(N)`, `atlas.cartan_moment(...)`, `large_cartan.build_large_pair(N,k)`, and `allocations.noise_coefficients(...)`. Rational polynomial fields use `(kind,species,derivative)` keys; scalar variables are $\xi_i$, so multiplication by $\sqrt{\lambda_i}$ is required before passing them to a sampler expecting unit-contraction scalar fields. Parent and denominator reuse exactly the same species identifiers. No auxiliary null polynomial is silently dropped.

This work establishes exact group laws, finite-lift changes, and resource lower bounds in stated classes. It does not establish a universal spectral optimum, raw-covariance optimality, or a learning advantage. Those require the separate covariance, regulator, and training evidence in the enclosing campaign.
