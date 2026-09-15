# Phase 2c: physical current moments and positive measurements

**Completed follow-up:** [Fresh neural-prior learning and mixed ordered currents](NEURAL_FOLLOWUP.md) validates the fourth-feature benefit on 131,072 fresh held-out O9 networks and derives/measures mixed two-site third and fourth products. The original fixed-sea results below are retained separately.

Working report, 15 September 2026. This completes a bounded version of Phase 1's fourth experiment for the CAR reconstruction. It does not restore the discarded commuting Gaussian sampler, or identify Born measurement outcomes with classical values of a complete chiral field.

**The useful distinction is between three probability questions:** ordered quantum current correlators in a specified state; positive outcomes from a specified measurement; and the mixture of those outcomes across independently initialized neural projectors. Their higher cumulants differ. Each is constructed explicitly below.

The principal new result is that sharing one initialized neural projector across channels creates a fourth-cumulant contribution that survives increasing the channel count. Conditional channel independence does not imply independence after averaging over that shared initialization. The familiar inverse-channel scaling applies conditionally; it cannot automatically be assigned to the neural prior mixture.

## 1. Quantities and findings

| Quantity | Construction | What it measures |
|---|---|---|
| Ordered connected current tensor | Fermionic Wick cycles with the occupied/empty Hardy contractions | Positive-level chiral current information, including the antisymmetric cubic tensor |
| Positive occupation law | Born probabilities of finite Slater states, expressed as projector minors | A genuine jointly measurable real sector; no arbitrary Gaussian completion |
| Mixed measurement cumulants | Derivatives of a fermionic counting determinant | Third and fourth moments of commuting smeared charges, rather than ordered products |
| Hermitian ordered-product measurements | Spectrally measure the real and imaginary Hermitian parts of an ordered product on separate copies | Unbiased complex estimates of quantum products without a simultaneous current-value assignment |
| Conditional and mixture fourth cumulants | Condition on the neural projector, then apply total cumulance | Separates finite-channel fluctuations from shared initialization fluctuations |
| Gaussian MMD | Exact integration of a Gaussian kernel between specified noisy Born laws; independent permutation test | Distinction between those physical measurement distributions |
| Fourth-feature prediction risk | Fit an intercept and fourth Hermite polynomial to a channel-count label | A concrete learning consequence of higher measurement moments |

The counting determinant follows the finite fermionic trace identity developed by [Klich](https://arxiv.org/abs/cond-mat/0209642). The distinction between conditional and unconditional cumulants is the setting of [Brillinger's conditioning formula](https://www.ism.ac.jp/editsec/aism/pdf/021_1_0215.pdf). Gaussian MMD and its permutation interpretation follow [Gretton et al.](https://jmlr.org/papers/v13/gretton12a.html). The finite identities used here are also derived and checked directly.

Executed results:

- Independent occupation-basis Fock matrices agree with the finite Wick-cycle second, third, and fourth connected moments to $2.23\times10^{-16}$.
- At 128 occupied and 128 empty modes per flavor, the selected separated-point moments agree with their continuum expressions to relative error below $5.74\times10^{-12}$.
- All 56 occupation probabilities for a rank-three state in eight modes are positive, sum to one within $1.2\times10^{-16}$, and recover the projector diagonal. Mixed third and fourth moments agree with a separate four-outcome probability calculation within $5.6\times10^{-17}$.
- 8,192 independent initializations of the **actual supplied O9 FeatureNetwork** were sampled, with hidden widths eight and 32. For each, 32 Born shots were taken at each of three channel counts. Separate copies were used for ordered cubic-product measurements.
- The shared-initialization fourth-cumulant terms are $0.13510$ and $0.14824$, with approximate initialization standard errors $0.00454$ and $0.00504$. They are independent of channel count. These two finite widths do not establish a width limit or a resolved width effect.
- The fixed-sea Gaussian MMD test fails to resolve the close $K=2$ versus $K=3$ distinction: permutation probability $0.966$. A symmetry-defined fourth feature nevertheless learns a small, reproducible squared-risk improvement: mean $0.00027894$, compared with exact population improvement $0.00030082$.

![Current convergence, conditional versus neural-mixture cumulants, and fourth-feature learning](results/main_v1/current_results.png)

In the middle panel, dashed curves are conditional fourth cumulants averaged over initialized networks; solid curves include initialization mixing. Bars show two conditional shot-noise standard errors, keeping each network's shots together. In the right panel, bars show two held-out standard errors conditional on each fitted predictor. No panel establishes a conformal-block learning advantage.

## 2. The exact positive sampling law

Let $L$ be a finite one-particle dimension and $m$ the number of occupied modes per flavor. The $L\times L$ matrix $P_\theta$ is a rank-$m$ orthogonal projector, where $\theta$ denotes neural initialization. Here $L=8$ and $m=3$. The actual archived O9 network draws an eight-component real input $x$, first-layer matrix $W_1$, and second-layer matrix $W_2$ independently, with entries

```math
x_a\sim\mathcal N(0,1),\qquad
(W_1)_{ab}\sim\mathcal N(0,1/8),\qquad
(W_2)_{bc}\sim\mathcal N(0,1/h).
```

The hidden width is $h$, taking values eight and 32; $a,b,c$ index input, hidden, and output coordinates. Both bias vectors are zero. The real output is $o=\tanh(xW_1)W_2$, with $2m(L-m)$ entries. Its first and second halves are the real and imaginary parts of an $(L-m)\times m$ matrix $B_\theta$. Define

```math
A_\theta=\begin{pmatrix}0&-B_\theta^\dagger\\B_\theta&0\end{pmatrix},
\qquad P_\theta=e^{A_\theta}P_0e^{-A_\theta},
\qquad P_0=\operatorname{diag}(I_m,0).
```

A dagger means conjugate transpose, and $I_m$ is the identity on the initially occupied subspace. This is the supplied FeatureNetwork, imported from its preserved source and hash-checked. No direct Gaussian matrix is substituted for its output distribution. The maximum observed projector idempotence error was $2.51\times10^{-15}$.

Choose the fixed unitary discrete Fourier measurement basis $V$, with entries $V_{jr}=L^{-1/2}\exp(2\pi i jr/L)$ for $j,r=0,\ldots,L-1$. The one-particle occupation covariance in this basis is $C_\theta=VP_\theta V^\dagger$. Interpret $P_\theta$ as the occupied subspace of a pure Slater state. For a measured set $S$ of occupied sites, its exact Born probability is

```math
\Pr(S\mid\theta)=\det(C_{\theta,S,S}),\qquad |S|=m.
```

All other set sizes have zero probability. Here $C_{\theta,S,S}$ is the principal submatrix on $S$. Its determinant is nonnegative because $C_\theta$ is positive semidefinite. The probabilities sum to one by the Cauchy–Binet identity. For $N$ independent colors and $K$ channels, multiply these probabilities over the $NK$ flavor copies, conditional on the **same** initialized projector. Multiplying this conditional Born law by the Gaussian density of $(x,W_1,W_2)$ gives an explicit positive joint initialization-and-measurement law.

This is an additional physical choice: a filled finite CAR state and a measurement basis. The other Phase 2c experiment uses projector-dependent vacuum contractions for its readout. The shared projector geometry does not make these identical observables. Arbitrarily rotating the filled state also need not preserve the conformal vacuum. Continuum chiral benchmarks below use the unrotated Hardy sea, not a claim that every initialized O9 state is the WZW vacuum.

One draw of $\theta$ is one independent neural initialization. Repeated outcomes conditional on that draw are measurement shots, not additional independent networks. Saved errors respect this distinction.

## 3. Ordered chiral currents: third and fourth moments

Let $c_{r,i,q}$ be finite CAR annihilation operators, where $r=1,\ldots,K$ is a channel index, $i=1,\ldots,N$ a color index, and $q=-H,\ldots,H-1$ a mode index. The cutoff is $H$. Their only nonzero anticommutators are

```math
\{c_{r,i,q},c_{s,j,t}^\dagger\}=\delta_{rs}\delta_{ij}\delta_{qt}.
```

Every negative mode is occupied and every nonnegative mode empty. For positive radially ordered points $z_1>\cdots>z_n$, define

```math
\psi_{r,i}(z)=\sum_q c_{r,i,q}z^{-q-1},\qquad
\overline\psi_{r,i}(z)=\sum_q c_{r,i,q}^\dagger z^q,
\qquad J^a(z)=\sum_r:\overline\psi_{r,i}(z)(T^a)_{ij}\psi_{r,j}(z):.
```

Repeated color indices are summed; normal ordering is relative to the specified sea. The bar on the analytic field is notation for its creation-operator field, not ordinary complex conjugation at the same complex coordinate. Hermitian generators obey $\operatorname{tr}(T^aT^b)=\delta^{ab}/2$ and $[T^a,T^b]=if^{abc}T^c$, defining the real structure constants $f^{abc}$. The finite forward contraction is

```math
D^{(H)}_{ij}=\frac{1-(z_j/z_i)^H}{z_i-z_j}\quad(i<j),
\qquad D^{(H)}_{ji}=-D^{(H)}_{ij},\qquad D^{(H)}_{ii}=0.
```

It comes directly from the occupied and empty geometric mode sums. For $n\ge2$, the connected ordered moment of the normalized currents $\widehat J=J/\sqrt K$ is

```math
\langle\widehat J^{a_1}(z_1)\cdots\widehat J^{a_n}(z_n)\rangle_c
=(-1)^{n-1}K^{1-n/2}
\sum_{\pi\in S_{n-1}}
\operatorname{tr}(T^{a_1}T^{a_{\pi(n)}}\cdots T^{a_{\pi(2)}})
\prod_{j=1}^{n}D^{(H)}_{\pi(j),\pi(j+1)}.
```

Here permutations act on labels $2,\ldots,n$, while $\pi(1)=1$ and $\pi(n+1)=1$. The subscript $c$ removes disconnected products. Fermionic loop signs and the reversed color trace follow from pairing each creator with the next annihilator. Explicit Fock-space matrices provide an independent check without this loop formula.

Write $A_{ij}=(z_i-z_j)^{-1}$ for the infinite-cutoff contraction. The unnormalized second and third connected moments become

```math
\langle J^a(z_1)J^b(z_2)\rangle_c
=\frac K2\delta^{ab}A_{12}^2,
\qquad
\langle J^a(z_1)J^b(z_2)J^c(z_3)\rangle_c
=-\frac{iK}{2}f^{abc}A_{12}A_{23}A_{31}.
```

The cubic sign matters. With the positive double pole and the stated $+if^{abc}$ simple-pole convention, $A_{31}\to-A_{23}$ as $z_1\to z_2$; the displayed sign gives the required OPE. The older AG6 sampler's opposite cubic sign accompanied its negative double pole. The reduced squared cubic color invariant is still $2N/K$, since an overall sign does not change that norm. It remains a color-reduced ordered-correlator invariant, not the classical skewness of arbitrary Born data.

Define $p=A_{12}A_{23}A_{34}A_{41}$ and $r=A_{13}A_{32}A_{24}A_{41}$. The connected fourth moment is

```math
\langle J^a_1J^b_2J^c_3J^d_4\rangle_c
=\frac K2\left[p f^{abe}f^{cde}+r f^{ace}f^{bde}\right].
```

The index $e$ is summed, and $J^a_j=J^a(z_j)$. Equivalently it is $-Kp\operatorname{tr}([T^a,T^b][T^c,T^d])-Kr\operatorname{tr}([T^a,T^c][T^b,T^d])$. The reduction uses the Cauchy cycle identity. No independent symmetric $d$ contribution survives for these separated-point connected continuum currents. The reduction is not imposed on finite-cutoff contractions: those retain regulator effects, including nonzero same-color fourth moments that vanish in this continuum expression.

The selected numerical positions were $(1.6,1.3,1.05,0.85)$ and cutoffs $2,4,8,16,32,64,128$. Tests also compare continuum loop expressions against independent commutator expressions for random normalized traceless Hermitian matrices of dimensions two, three, and four.

## 4. Positive measurements do not supply simultaneous quantum-current values

For any finite ordered product $O$, the Hermitian operators $O_R=(O+O^\dagger)/2$ and $O_I=(O-O^\dagger)/(2i)$ can be measured on separate copies. If an operator has spectral projectors $\Pi_j$ and eigenvalues $o_j$, draw $o_j$ with probability $\operatorname{Tr}(\rho\Pi_j)$, where $\rho$ is the state density matrix and $\operatorname{Tr}$ is Fock-space trace. The complex estimator formed from separate sample means obeys

```math
\mathbb E[\overline O_R+i\overline O_I]=\operatorname{Tr}(\rho O).
```

The bars here denote sample averages. This supplies positive estimators for complex ordered correlators. It does not assign one complex current output whose ordinary products automatically give all quantum moments.

For an explicit small example, let $S_a=c^\dagger\sigma_a c/2$ be the three Hermitian spin components of two colors at one measurement site. The Pauli matrices are $\sigma_a$. If each color is occupied independently with probability $u$, put $s=u(1-u)$. Then

```math
S_xS_yS_z=\frac i8\Pi_{\rm single},\qquad
\langle S_xS_yS_z\rangle=\frac{i s}{4},\qquad
\Pr(\Pi_{\rm single}=1)=2s.
```

$\Pi_{\rm single}$ projects onto states with exactly one occupied color. Products of jointly real values of the three Hermitian spins have real expectations, so they cannot reproduce this imaginary ordered moment. This is a direct obstruction to that simultaneous measurement interpretation, not a general theorem excluding every positive representation with contextual or complex estimators.

At $u=3/8$, 262,144 independent spectral measurements of $\operatorname{Im}(S_xS_yS_z)$ gave $0.0586257\pm0.0001218$, against $0.05859375$ exactly. For the neural ensemble, the same channelwise product measurement was repeated on fresh copies; its estimates agree with conditional expectations within 1.2 shot-noise standard errors. This explicitly reconstructs a mixed quantum cubic while the jointly measured Pauli charge distribution below has zero classical third cumulant.

## 5. Mixed cumulants in a jointly measurable sector

Let $n_j=c_j^\dagger c_j$ be occupation of site $j$. Real weighted sums of these occupations commute. For weights $w_{aj}$, define $X_a=\sum_jw_{aj}n_j$ and $W(t)=\operatorname{diag}(\sum_a t_aw_{aj})$, with real parameters $t_a$. Their joint moment generating function is

```math
\mathbb E[e^{\sum_a t_aX_a}\mid\theta]
=\det[I-C_\theta+C_\theta e^{W(t)}].
```

$I$ is the $L$-dimensional identity. Differentiating its logarithm gives mixed cumulants. An explicit formula usable at orders three and four is

```math
\kappa(X_1,\ldots,X_n\mid\theta)
=\sum_{b=1}^{n}\frac{(-1)^{b+1}}{b}
\sum_{(B_1,\ldots,B_b)}
\operatorname{tr}\!\left[
\prod_{v=1}^{b}C_\theta\operatorname{diag}
\!\left(\prod_{a\in B_v}w_{aj}\right)\right].
```

The inner sum runs over ordered partitions of $\{1,\ldots,n\}$ into $b$ nonempty blocks. The products inside each diagonal matrix are entrywise in $j$; the outer product is matrix multiplication in block order. The formula follows by expanding the logarithm of the displayed determinant in powers of $C_\theta(e^{W(t)}-I)$ and taking the multilinear coefficient.

For the fixed rank-three Hardy sea transformed to eight sites, the four probabilities for $(n_0,n_1)=(0,0),(1,0),(0,1),(1,1)$ are approximately $(0.299556,0.325444,0.325444,0.0495558)$. The mixed cumulants are

```math
\kappa(n_0,n_0,n_1)=-0.0227672934560398,
\qquad \kappa(n_0,n_0,n_1,n_1)=-0.0222790122060398.
```

These are independently obtained from the four-outcome law. For a fixed diagonal color generator $T=\operatorname{diag}(t_1,\ldots,t_N)$, the corresponding normalized charge cumulants are multiplied by $K^{1-n/2}\sum_i t_i^n$. This follows from independent color and channel copies. An embedded Pauli generator has $\sum_i t_i^3=0$, so its third cumulants vanish; a traceless SU(3) Cartan generator can have a nonzero cubic sum. Commuting charge skewness therefore probes different color information from the ordered antisymmetric chiral tensor.

## 6. Shared neural initialization changes the fourth-cumulant law

Use the common embedded Pauli generator $T=\operatorname{diag}(1/2,-1/2,0,\ldots,0)$ and measure one site. Its law is independent of unused colors and therefore supplies the same declared observable in SU(2) and SU(3). This is an explicit subalgebra comparison, not the level-rank conformal-block intertwiner. Because the state is color symmetric, conjugating this generator by a color unitary leaves the complete measurement law unchanged. Its scalar cumulants are therefore invariant within that declared generator conjugacy class; they are not the norm of a full tensor spanning every SU(3) direction.

Conditional on initialization, let $u_\theta=(C_\theta)_{00}$, $s_\theta=u_\theta(1-u_\theta)$, and $\overline s=\mathbb E_\theta s_\theta$. If $A$ and $B$ are conditionally independent binomial counts with parameters $(K,u_\theta)$, define

```math
Z=\frac{A-B}{\sqrt{2K\overline s}}.
```

This is the Pauli charge with overall unit variance after initialization averaging. Its conditional mean is zero, its conditional variance is $s_\theta/\overline s$, and its conditional fourth cumulant is $s_\theta(1-6s_\theta)/(2K\overline s^2)$. Its unconditional fourth cumulant is

```math
\kappa_4(Z)=
\frac{\mathbb E_\theta[s_\theta(1-6s_\theta)]}{2K\overline s^2}
+\frac{3\operatorname{Var}_\theta(s_\theta)}{\overline s^2}.
```

The second term is the variance-of-conditional-variance contribution. Conditional channel independence is insufficient to remove it because all channels share $\theta$. If projectors were redrawn independently per channel, one would have a different architecture and a different cumulant calculation.

For the saved finite empirical initialization distributions, replace expectations by averages over 4,096 independent networks at each hidden width. The formula is then exact for that empirical mixture. It is not exact integration over the infinite Gaussian weight population.

| Hidden width | $K$ | Average conditional fourth cumulant | Initialization contribution | Full empirical-mixture cumulant | Measured cumulant ± shot SE |
|---:|---:|---:|---:|---:|---:|
| 8 | 2 | −0.37054 | 0.13510 | −0.23544 | −0.24193 ± 0.00764 |
| 8 | 3 | −0.24703 | 0.13510 | −0.11192 | −0.11332 ± 0.00943 |
| 8 | 8 | −0.09263 | 0.13510 | 0.04247 | 0.05056 ± 0.01269 |
| 32 | 2 | −0.36981 | 0.14824 | −0.22157 | −0.23045 ± 0.00780 |
| 32 | 3 | −0.24654 | 0.14824 | −0.09830 | −0.11211 ± 0.00953 |
| 32 | 8 | −0.09245 | 0.14824 | 0.05579 | 0.04304 ± 0.01275 |

The measured estimator averages $Z^4-6Z^2+3$, using the known zero mean and exact unit variance of the saved mixture. Network clusters, not individual shots, determine its uncertainty. The cubic classical moment remains exactly zero by color-exchange symmetry. The initialization contribution persists in the conditional central-limit limit: one obtains a variance mixture of Gaussian laws rather than a single Gaussian law.

## 7. A failed generic test and a learned fourth-moment consequence

For the fixed unrotated sea, $u=3/8$. The standardized Pauli charge at channel counts two and three has exactly equal mean zero and variance one. Its third moments vanish. Its fourth cumulant is $(1-6s)/(2Ks)$, where $s=u(1-u)$.

To avoid artificial perfect discrimination from distinct exact lattices of measurement outcomes, add a declared independent detector error $\epsilon\sim\mathcal N(0,\sigma^2)$ with fixed $\sigma=0.35$, and observe $X=(Z+\epsilon)/\sqrt{1+\sigma^2}$. This detector is part of the measurement task; it does not alter the CAR algebra. The two fourth cumulants become $-0.343913638$ and $-0.229275759$.

The exact Gaussian MMD squared at bandwidth one is $1.9364\times10^{-5}$. It is obtained by finite sums over the two binomial-difference laws and analytic Gaussian-noise integration. A fully independent two-sample calculation with 1,000 observations per class and 499 balanced permutations yields unbiased MMD squared $-0.00075722$ and permutation probability $0.966$. The negative unbiased estimate is retained. This test does not detect the difference at its fixed sample size; no bandwidth or favorable seed was selected afterward.

The predeclared targeted learner uses the fourth Hermite polynomial $g(X)=X^4-6X^2+3$. Give observations from $K=2$ label $Y=-1$ and those from $K=3$ label $Y=+1$, with equal class probabilities. Let $\mu_k=\mathbb E[g(X)\mid K=k]$ and $v_k=\operatorname{Var}(g(X)\mid K=k)$. Define $\Delta=\mu_3-\mu_2$ and $V=(v_2+v_3)/2+\Delta^2/4$. The best affine predictor using $g$ has risk

```math
\mathcal R_*=1-\frac{\Delta^2}{4V}=1-0.0003008204.
```

The baseline risk is one. Exact moments through order eight evaluate $V$ by finite sums and Gaussian moments. Degree-at-most-three polynomial features cannot improve population squared loss: their class-conditional expectations agree, so their covariance with the label vanishes. This statement is about affine regression on those features; it is not a claim about every nonlinear decision rule.

Four independent training repeats, each with 20,000 observations per class and 200,000 held-out observations per class, yield risk reductions $0.00028913$, $0.00026325$, $0.00031988$, and $0.00024352$. All are positive and each exceeds four of its conditional held-out standard errors. Their mean is $0.00027894$ with between-repeat standard error $0.00001654$. Training learned the intercept and feature coefficient; the population values were used only as a separately recorded check.

This is a modest but resolved learning consequence of the physical measurement law. It is not a conformal-block task, a trained O9 advantage, or a proof of neural compression. Under fixed-kernel square-loss learning with a common target and the same relevant second-order quantities, higher prior moments can still leave the mean predictor unchanged. A specified higher-order target or likelihood is necessary for the architectural distinction to matter to the learning problem under study.

## 8. Reproduction, checks, and limitations

Run from the repository root in the existing CPU project environment. Use new output directories:

```powershell
.venv/Scripts/python.exe level-rank-metric/phase2c/higher_currents/run_currents.py --output level-rank-metric/phase2c/higher_currents/results/reproduction_smoke --smoke --require-connected
.venv/Scripts/python.exe level-rank-metric/phase2c/higher_currents/run_currents.py --output level-rank-metric/phase2c/higher_currents/results/reproduction_main
.venv/Scripts/python.exe -m pytest level-rank-metric/phase2c/higher_currents/test_currents.py -q -p no:cacheprovider
```

The script saves its source, the frozen protocol, the exact supplied O9 source, and the unchanged shared progress wrapper before calculation. It checks the O9 source hash. Results include raw discrete laws, all numerical checks, learning repeats, individual network site probabilities and network-level fourth-feature estimates, figures, and output hashes. The main seeds and parameters were frozen in `protocol.json` before the smoke and main comparisons. `smoke_v1` is preserved; the subsequent main source additionally records explicit ordered-product Born measurements.

Thirteen offline mathematical tests pass: independent Fock contractions, random-color continuum commutator identities, positive DPP normalization and marginals, mixed third/fourth cumulants, exact channel scaling at fixed state, detector-noise normalization, and the nonzero mixture term in an independently enumerated finite mixture. The main figure was visually inspected.

The Progress Relay integration uses the existing `direct_wzw_progress` wrapper without changes. Both actual smoke and full programs verified connection with a bounded ten-second call and successful bounded shutdown. No credential values were recorded. These checks establish producer behavior, not viewer display.

Limits are explicit. This is a finite CAR measurement construction, not a recovered annular Wakimoto positive sampling law. Ordered chiral convergence and positive Born statistics belong to their declared states and observables; they are not silently interchanged. Independent neural initialization was measured, but this branch does not train those networks. The common Pauli observable ignores colors outside its embedded two-dimensional subspace and does not establish a level-rank observable equivalence. Finite hidden widths eight and 32 do not establish an infinite-width limit. The shared-projector cumulant term depends on sharing that initialization across channels; other ensemble factorizations must be derived separately.

The fourth experiment therefore has a concrete outcome: **positive physical data can be defined and sampled, and its higher moments can have a learning consequence, but neither its probability law nor its channel scaling is determined by the chiral current tensor alone.**
