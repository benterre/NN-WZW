# Equivalent WZW realizations, physical distance, and learning cost

Working research report, 16 September 2026. All computations used the project Python environment on CPU. No accelerator was queried or initialized. Numerical results are in [results](results); source and inherited-report snapshots are in [provenance](provenance/MANIFEST.json). The shorter handoff is [COLLABORATOR_SUMMARY.md](COLLABORATOR_SUMMARY.md), and commands are in [REPRODUCING.md](REPRODUCING.md).

## Answers to the three project questions

**Equivalent realizations can have different approximation directions and costs.** The direct $SU(2)_3$ Wakimoto realization and the embedded $SU(2)_3$ sector of a fully implemented $SU(6)_1$ Wakimoto parent agree on the fixed current/stress correlator bank to a distance of $3.86\times10^{-14}$. Their common current-word Gram matrices agree through grade four, including the first vacuum integrability null. Nevertheless, the chosen elementary-covariance calibration families have observable response ranks **2 and 8** at the exact theory. The direct response range lies inside the parent response range. These extra directions change approximate observable data; they are not conformal moduli of $SU(2)_3$.

**The coset identity does not yield a cost saving in the tested current task.** At a declared 1% tolerance on new correlators, excluded components and tighter spectator Ward checks, both implementations pass after a two-resolution cutoff repair and actual covariance training. Including construction, normal ordering, contraction compilation, initialization, training, 1,000 repeated banks and one fresh bank, direct A takes **0.349 s**, versus **1.087 s** for parent B, a factor **3.12**. Interpreter startup brings these to 1.100 s and 1.849 s. These are observations about these CPU implementations and this task. No lower bound or architecture optimality theorem has been proved.

**A distance built from actual currents identifies the tested equivalence and detects wrong readouts.** A stronger negative control uses the same parent auxiliary fields and preserves every current two-point entry, yet violates affine closure and changes mixed three/four-point data. For mixing angle $0.1$, its two-point discrepancy is below $2.3\times10^{-15}$, while the full fixed-bank distance is $0.01465$. A finite bank identifies an observable-data quotient, not a complete CFT.

![Final physical accuracy and CPU cost](results/report_figures/final_physical_comparison.png)

The left panel measures cutoff effects before training at spectator separations at least $0.02$. The middle panel uses frozen trained parameters and the stricter separation $0.012$. The right panel measures the selected complete current task; it excludes interpreter startup and the separate scientific validation suite. Plot values and metadata corrections are in [report_figures/summary.json](results/report_figures/summary.json).

## 1. What the existing work establishes

All six requested reports, their relevant available source, the original Wakimoto implementations and the local manuscript material were read. Their exact copies are retained, with SHA256 hashes. The newer collaborator report was treated as the newer state, rather than stopping at the earlier local-wedge obstruction.

| Part of the project | Status and consequence for this comparison |
|---|---|
| Direct Wakimoto | The source contains raw and normalized Fourier-field conventions. A below implements the normalized independent-sector convention and correct quantum stress tensor; the older raw implementation is not silently declared equivalent. |
| Common CAR/Fock algebra | Independent operator reference is available. Its deterministic current contractions agree with A/B. An operator vacuum calculation is distinct from positive classical sampling. |
| Paired $SU(2)_3/SU(3)_2$ blocks | Existing finite block correspondence and the frozen bridge remain useful. Bare $SU(3)_2$ is not the same observable theory as $SU(2)_3$. Four fitted outputs automatically have supervised rank at most four. |
| Actual coset realization | Newly implemented here using **all** recursive $SU(6)_1$ Wakimoto currents, the embedded physical currents, and the denominator from that same parent. This is not a CAR replacement. |
| Neutral O9 training | Phase 2c's successful subspace recovery used geometry-assisted refinement. It does not establish superiority of ordinary backpropagation or charged-block learning. |
| Charged affine sewing | [COLLABORATOR_REPORT2](provenance/COLLABORATOR_REPORT2.md) reports affine modules, Gram/null reduction, Ward couplings and $L_0$ propagation, correcting the earlier finite local-wedge approach. It reports sewn KZ residuals near $10^{-12}$ for $SU(2)$ and $10^{-14}$ for $SU(3)$, after a transpose-representation correction. Its frozen sewn-pairing and monodromy checks are still pending. The newer implementation was not found in the supplied archive, local source, or fetched integration branch at `b97ae7a`; these numerical claims were not independently rerun here. |
| Completed higher-current measurements | Their conclusion about distinct prior laws survives within the specified observable/sampling construction. The closed campaign was not rerun. It does not decide the present same-theory learning task. |

The exact P0 restriction concerns a specified commuting positive bilinear/Gaussian sampler class. It does not exclude every complex Wakimoto estimator. Likewise, the failed finite local-wedge charged ansatz cannot supply fractional conformal propagation, but that obstruction does not apply to the subsequently reported affine sewing construction.

The Phase 2b rank and cost corrections remain in force. Four output columns do not establish a special CFT rank, and retained feature rank does not count feature construction, coordinate transport, differentiation or sewing. In the older polynomial control, monomial conditioning was about $7\times10^{17}$ versus 6.81 after a Legendre change; this is useful evidence about coordinates, not evidence that a physical realization is cheaper. The earlier KZ-assisted repair explicitly used supplied physics.

Two narrow inherited higher-current reporting qualifications also remain: the pure structure-constant four-current reduction is a continuum statement, and a finite-cutoff formula can contain additional terms; fresh-neural and fixed-sea prediction gains must not be interchanged. This report makes no new claim about those Monte Carlo campaigns.

## 2. The same-theory pair and the implemented fields

### 2.1 Chiral algebra, embedding and reduction

Write $L_k(\mathfrak{su}(N))$ for the simple integrable affine chiral algebra at positive integer level $k$, with its vacuum and standard long-root-squared-two normalization. The comparison uses its vacuum current sector and the corresponding simple commutant:

```math
L_N(\mathfrak{su}(k))\subset L_1(\mathfrak{su}(Nk)),\qquad
\operatorname{Com}\!\left(L_N(\mathfrak{su}(k)),L_1(\mathfrak{su}(Nk))\right)
\simeq L_k(\mathfrak{su}(N)).
```

Here $\operatorname{Com}$ selects fields commuting with every denominator mode. The simple vacuum/branching conventions matter. The tensor product of the two embedded factors is a conformal subalgebra of the parent, and the parent can contain an extension by other branching sectors. It is not automatically the unextended tensor product. The embedding indices and the multiplicity-free branching/vacuum statements used here are supported by [Ostrik–Sun, Lemma 2.1 and Theorem 4.1](https://arxiv.org/abs/1208.5131). Global or TQFT level-rank identifications involve further choices; [Hsin–Seiberg](https://arxiv.org/abs/1607.07457) is relevant context, rather than a proof that two bare current algebras have identical correlators.

Let $t^a$ and $T^A$ be traceless Hermitian fundamental generators of $SU(2)$ and $SU(3)$, respectively, normalized by traces $\operatorname{tr}_2(t^at^b)=\delta^{ab}/2$ and $\operatorname{tr}_3(T^AT^B)=\delta^{AB}/2$. Indices $a,b,c$ run over the three physical currents, and $A,B,C$ over the eight denominator currents. The chosen physical basis is a fixed rotation of the Pauli basis: $(\sigma_x,-\sigma_y,-\sigma_z)/2$. In the parent, the embedded generators are $X^a=t^a\otimes I_3$ and $Y^A=I_2\otimes T^A$, where $I_n$ is the $n$-dimensional identity. Therefore

```math
\operatorname{tr}_6(X^aX^b)=\frac32\delta^{ab},\qquad
\operatorname{tr}_6(Y^AY^B)=\delta^{AB},\qquad
[X^a,Y^A]=0,\qquad \operatorname{tr}_6(X^aY^A)=0.
```

Writing $z_{ij}=z_i-z_j$ for separated insertion differences, the resulting physical and denominator currents, denoted $J^a$ and $K^A$, have singular OPEs

```math
J^a(z)J^b(w)\sim\frac{3\delta^{ab}}{2(z-w)^2}
 +\frac{i\varepsilon^{abc}J^c(w)}{z-w},\qquad
K^A(z)K^B(w)\sim\frac{\delta^{AB}}{(z-w)^2}
 +\frac{if^{ABC}K^C(w)}{z-w},\qquad J^a(z)K^A(w)\sim0.
```

Repeated Lie indices are summed; $\varepsilon^{012}=1$ in the code's zero-based physical labels, and $f^{ABC}$ denotes the denominator structure constants. These identities were obtained by contracting the actual field polynomials. The numerical polynomial engine removes coefficients below 2e-12, and diagram compilation removes coefficients below 2e-11; reported zero residuals at these stages are numerical checks, not arbitrary-precision symbolic proofs. The tests additionally exercise the ten simple positive/negative root generators of the full parent, not only the three extracted currents.

### 2.2 Direct A and the source normalization

Let $\phi$ be the normalized scalar field, $\beta,\gamma$ a normalized first-order bosonic pair, and $\partial$ the chiral/Wirtinger derivative. With $k=3$, A uses

```math
e=\beta,\qquad h=i\sqrt{2(k+2)}\,\partial\phi+2:\gamma\beta:,
\qquad f=-i\sqrt{2(k+2)}:\partial\phi\,\gamma:
-k\partial\gamma-:\beta\gamma^2:,
```

```math
J^0=(e+f)/2,\quad J^1=(e-f)/(2i),\quad J^2=h/2,\qquad
T_A=-\frac12:(\partial\phi)^2:
-\frac{i}{\sqrt{2(k+2)}}\partial^2\phi-:\beta\partial\gamma:.
```

The colons indicate elementary normal ordering. The elementary holomorphic contractions are $\langle\partial\phi(z)\partial\phi(w)\rangle=-(z-w)^{-2}$ and $\langle\beta(z)\gamma(w)\rangle=-(z-w)^{-1}$; the reversed species contraction has the opposite sign. The implementation uses $s=-i\partial\phi$, $p=-\beta$, $q=-\gamma$, so $\langle ss\rangle=(z-w)^{-2}$, $\langle pq\rangle=-(z-w)^{-1}$ and $\langle qp\rangle=(z-w)^{-1}$. The sign $s=-i\partial\phi$ is tested explicitly, including the background charge.

This is a CPU implementation of the normalized `SU2RandomFeatureDynamics` convention in the supplied newer Wakimoto source and the original Fourier feature family. It is **not** the unchanged old `WZWSU2` program: the older version has raw field normalizations, shared feature pools, and a commuting composite stress expression. Even after canonical elementary normalization, that old stress expression gives an apparent central coefficient 2.6875 at $k=3$, rather than 1.8. A dedicated test reproduces the discrepancy. Changing shared to independent pools also changes finite-width statistics. Both source files are retained as text and were never imported, avoiding their accelerator initialization. The older global exponential importance weight factorizes into the tilted radial law at fixed width, but its underflow fallback to unit weights changes that law. The new finite-width experiment samples the normalized tilted law directly.

### 2.3 Full parent B

The parent uses five independent Heisenberg fields and fifteen independent first-order pairs. The recursive matrix construction follows [de Boer–Fehér, Theorem 3 and section 5.3](https://arxiv.org/abs/hep-th/9611083). The following formulas specify the implemented recursion, including the level increment; they also make the computation reproducible without a group-label correlator lookup.

At a recursion step of matrix size $n$ and level $\ell$, let $I'$ be the already constructed $(n-1)$-dimensional current matrix at level $\ell+1$, let $y=\ell+n$, and introduce a new unit Heisenberg field $s$ and pairs $(p_i,q_i)$ for $1\leq i<n$. Set $\xi=\sqrt{y/[n(n-1)]}\,s$ and $P=\sum_i:p_iq_i:$. The blocks of the current matrix $I$ are

```math
I_{00}=(n-1)\xi-P,\qquad I_{0j}=-p_j,
```

```math
I_{i0}=:q_iP:+\sum_j:I'_{ij}q_j:-n:\xi q_i:+\ell\partial q_i,
\qquad I_{ij}=I'_{ij}-\xi\delta_{ij}+:q_ip_j:.
```

All products in this construction are elementary normally ordered. For any traceless matrix $X$, the current is $J_X=\operatorname{tr}(XI)$. The recursive stress is

```math
T_{n,\ell}=T_{n-1,\ell+1}
 +\frac{n(n-1)}{2y}\left(:\xi^2:+\partial\xi\right)
 -\sum_i:p_i\partial q_i:,
```

with a zero matrix/stress at $n=1$. B begins at $(n,\ell)=(6,1)$. The quantum shift $y=7$ remains constant through this recursion. This explicitly requested Wakimoto benchmark supplies these architectural coefficients; none of the forward evaluators reads an expected WZW correlator or central charge.

Construct $T_D=\frac15\sum_A:K^AK^A:$ using the **same parent**. Here the colons are the full current normal product, including regular Taylor terms from contractions, rather than ordinary multiplication of two current polynomials. Define $T_B=T_{6,1}-T_D$. Direct computation gives parent central charge 5, denominator central charge 3.2 and physical central charge 1.8. Both $T_AT_A$ and $T_BT_B$ have the Virasoro double/single-pole terms; both stresses act on physical currents with weight one.

There is an essential reduction qualification. The auxiliary polynomial $T_B-\frac15\sum_a:J^aJ^a:$ is not identically zero in the unreduced Wakimoto Fock presentation. It has zero vacuum norm and zero singular OPE with the physical currents in the tested functional. Equality with the physical Sugawara tensor is asserted in the simple unitary current quotient, supported by the conformal embedding, not as an equality of arbitrary auxiliary-field laws.

### 2.4 Ensemble law, regulator and normal ordering

For a finite neural realization of each elementary species, let $w$ denote width, $p_-$ and $p_+$ positive radial cutoffs, $\epsilon>0$ the damping length, and

```math
L=\int_{p_-}^{p_+}\frac{e^{-\epsilon p}}p\,dp,\qquad
P(p,\theta)\,dp\,d\theta=\frac{e^{-\epsilon p}}{Lp}\,dp\,\frac{d\theta}{2\pi}.
```

For each atom $j$, draw $p_j,\theta_j$ independently with this law, set $W_j=p_je^{i\theta_j}$ and $u_j(z)=2\operatorname{Re}(W_jz)$, and draw independent real unit Gaussian amplitudes $a_j,b_j,c_j$. Each boson also has an independent uniform phase $v_j$. Different elementary species and boson/ghost pools are independent. One canonically normalized positive sampling construction is

```math
\phi_w(z)=\frac{2\sqrt L}{\sqrt w}\sum_{j=1}^w c_j\cos(u_j(z)+v_j),
```

```math
\gamma_w(z)=\frac{\sqrt{-iL}}{\sqrt w}\sum_{j=1}^w\sqrt{2W_j}
 [a_j\cos u_j(z)+ib_j\sin u_j(z)],\qquad
\beta_w(z)=\frac{\sqrt{-iL}}{\sqrt w}\sum_{j=1}^w\sqrt{2W_j}
 [b_j\cos u_j(z)-ia_j\sin u_j(z)].
```

Take $\sqrt{2W_j}=\sqrt{2p_j}e^{i\theta_j/2}$ with $0\leq\theta_j<2\pi$; the overall sign is absorbed by the symmetric Gaussian amplitudes. The law of the real random variables is positive, while these outputs and their un-conjugated chiral moments are complex. This does not make a chiral Wick functional a positive measurement distribution. Derivative fields are derivatives of these features. The code integrates Gaussian amplitudes and the scalar phase conditionally for its finite-width Cartan test; it does not pretend to have sampled all full-current banks at finite width.

The exact large-width evaluators use elementary Gaussian cross-Wick contractions. Within-insertion contractions are subtracted by the declared normal-ordering prescription. At changed covariance, this means Wick subtraction for that covariance; fixed polynomial current coefficients do not imply that numerical Wick counterterms are independent of the law. At finite regulator the regularization of the already derived current/stress polynomials is fixed. No finite-cutoff affine identity is imposed to repair their outputs.

In the zero-infrared/infinite-ultraviolet Abel limit, a pole of order $n$ receives the real radial multiplier

```math
F_n(r,\epsilon)=\frac{\int_0^\infty x^{n-1}J_n(x)e^{-\epsilon x/(2r)}\,dx}
 {2^{n-1}(n-1)!},\qquad F_n(r,0)=1.
```

Here $r=|z-w|$, $x$ is a dimensionless integration variable, and $J_n(x)$ is the Bessel function, unrelated to a current carrying a Lie index. The finite-$\epsilon$ forward model uses this kernel, not the rational continuum answer. Its hypergeometric evaluation was checked against independent quadrature. These are regulated Gaussian expectation calculations; finite annulus, finite width and sampling errors are investigated separately below. The undifferentiated scalar has infrared issues in an infinite-domain limit, so this current-sector construction uses its derivatives and makes no charged-exponential claim.

C uses the existing CAR vacuum and deterministic fermion-loop contractions with three channels. It supplies a separate current-only reference; stress data for B were not borrowed from C. Seven radial current queries agree with the free-field construction to $2.39\times10^{-15}$ in the infinite-cutoff reference and $3.92\times10^{-12}$ at CAR cutoff 64. Timings for seven C queries are not compared to a 52-query stress/current bank.

## 3. Common observable interface and physical distance

### 3.1 Forward evaluation and data split

`PhysicalModel.evaluate(eta, epsilon, jacobian=True)` returns scaled realified complex correlators and derivatives. `PhysicalModel.correlator(pattern, positions, ...)` evaluates the already compiled operator pattern on new separated coordinates. Actual sparse current polynomials are expanded into cross-Wick diagrams. For diagram $d$, denote its fixed coefficient by $c_d$, its spatial contraction product by $b_d(\epsilon)$, and the number of contractions in elementary species $s$ by $n_{ds}$. If $\eta_s$ is that species' log covariance multiplier, the complex expectation is

```math
\mu_R(\eta,\epsilon)=\sum_d c_d b_d(\epsilon)
 \exp\!\left(\sum_s n_{ds}\eta_s\right),\qquad
\partial_{\eta_s}\mu_R=\sum_d n_{ds}c_d b_d(\epsilon)
 \exp\!\left(\sum_t n_{dt}\eta_t\right).
```

Here $R$ is A or B, and $s,t$ label independent elementary sectors. This expression follows their actual fields even when coefficients or contractions are changed and affine closure fails. At zero regulator, a separately implemented OPE/partial-fraction evaluator agrees with the literal diagrams. The latter remains valid for the non-holomorphic regulated contractions, where a holomorphic affine formula would be inappropriate.

The original bank has 13 ordered operator patterns at four complex radial configurations, or 52 complex / 104 real entries. It contains five current two-point patterns, two ordered mixed thirds, three fourths, $TT$, $TJ^2$ and $TJ^0J^0$. Explicit patterns/points are in `build_probes.py`. Points are distinct with decreasing radii; no contact term is inferred. Vacuum current correlators are meromorphic, so there is no charged block branch choice here. A positive real radial sub-bank is used for the independent CAR check.

For each two-point correlator, multiply by $z_{12}^{h_1+h_2}$, with current weight $h=1$ and stress weight $h=2$. Three currents use $z_{12}z_{23}z_{31}$; four currents use $z_{12}^2z_{34}^2$; $T(z_1)J(z_2)J(z_3)$ uses $z_{12}^2z_{13}^2$. These fixed engineering scales preserve absolute level normalization. Concatenate the real and imaginary parts into $m_R\in\mathbb R^{104}$.

Discovery uses the first configuration except pattern indices 1, 6 and 8; calibration uses the second configuration. Historical `model.test` is a discovery holdout: it includes three complex calibration entries among its withheld patterns. It must not be called independent after calibration is included in fitting. The new `heldout_after_calibration` attribute excludes this overlap. The headline results use four further positions, tighter Ward positions and **nine newly compiled component patterns excluded from the entire original bank**, with no refitting on them. The component test includes new fourth-current and $TJ^1J^1,TJ^2J^2$ patterns, not only symmetry-related permutations.

### 3.2 Metric, quotient and limits of identification

Fix $W=I_{104}/104$, where $I_{104}$ is the identity on the common realified bank. With the physical map fixed before comparisons, define

```math
d_{\rm probe}(R,S)^2=(m_R-m_S)^T W(m_R-m_S).
```

It is a pseudometric on realizations: different auxiliaries, coordinates or invisible spectators can give identical data. Since $W$ is positive definite, zero distance is exactly equality of this data vector. Thus it is a metric on realizations modulo equality of the selected observable data. No per-realization whitening or unrestricted fitted map is used. Individual training subsets use their own **fixed** RMS factor $1/n_I$, where $n_I$ is the number of real entries in that subset; these subset losses are not confused with the full-bank distance.

For a countable collection of physical probes $m_j$ with fixed positive metrics $W_j$, a bounded extension is

```math
d_\infty(R,S)=\sum_{j=1}^{\infty}2^{-j}
 \min\!\left(1,\|m_j(R)-m_j(S)\|_{W_j}\right),\qquad
\|v\|_{W_j}=(v^TW_jv)^{1/2}.
```

The truncated norm obeys the triangle inequality, and the positive summable weights make the sum a pseudometric. Separation requires that the probes determine the declared physical sector. For example, a dense set of separated analytic vacuum current correlators, with compatible analytic continuation and all common current-word matrix elements, can determine the generated vacuum current theory under its reconstruction assumptions. This does not automatically determine charged sectors, extension data, a modular invariant or a full non-chiral CFT. Metric completeness is another property: it requires the observable image to be closed in the corresponding complete product space, or an explicit completion. Separation alone does not establish completeness.

For noisy estimates $\widehat m_R=m_R+e_R$, the measurement errors $e_R$ introduce an additional covariance $\Sigma_R=\operatorname{Cov}(e_R)$. For unbiased independent estimates,

```math
\mathbb E\,d_{\rm probe}(\widehat m_R,\widehat m_S)^2
=d_{\rm probe}(m_R,m_S)^2+\operatorname{tr}\!\left[W(\Sigma_R+\Sigma_S)\right].
```

Paired estimates additionally subtract the two cross-covariance terms inside the trace. This noise correction does not redefine $W$. An unbiased correction of squared distance can be negative in one sample and is not itself a distance. A finite confidence interval covering zero cannot establish equivalence. We use $10^{-9}$ as a declared deterministic numerical equivalence tolerance for these scaled controls; finite-width intervals are reported separately. MMD between raw complex auxiliary outputs would need a common positive measurement experiment and is not used as a CFT distance here.

### 3.3 Executed controls

| Control | Fixed-bank distance or residual |
|---|---:|
| A versus actual B, literal Wick diagrams | $3.8602\times10^{-14}$ |
| A versus B, independent holomorphic OPE evaluation | $7.3270\times10^{-15}$ |
| Auxiliary rescaling, with law and readout transported | $5.0553\times10^{-14}$ |
| A current derivative coefficient changed by 1% | 0.0403613 |
| B current derivative coefficient changed by 1% | 0.0807225 |
| A boson-dependent current coefficients changed by 1% | 0.391978 |
| A added dimension-one $:pq:$ in one physical current, coefficient 0.01 | 0.0627970 |
| A stress background derivative coefficient changed by 1% | 0.00435224 |
| A ghost contraction changed by 1% | 0.169429 |

See [distance_pilot](results/distance_pilot) for all perturbation curves at $10^{-6},10^{-4},10^{-3},10^{-2},10^{-1}$. These perturbations change the specified current/stress OPE or their absolute normalization with the map held fixed. The background perturbation is detectable by stress data even though current-current data are unchanged. Distances tend continuously to zero with the perturbation, so there is no uniform positive gap for every wrong model.

Positive controls also verify nonorthogonal physical-basis transport and equivalent Gaussian feature splitting, including both conjugated and un-conjugated covariance. Adding independent unused spectators leaves the cross-Wick construction unchanged. An early orientation-reversal control preserves two-point data but changes thirds; it is retained as a **fixed-map convention test**, not an intrinsic inequivalence after all allowable maps.

The stronger [covariance-matched control](results/covariance_matched/results.json) avoids that issue. There are two parent boson directions unused by the physical $J^2$, and another boson direction orthogonal to its coefficient vector. Normalize these three Gaussian currents $G^a$ to have the same two-point tensor as $J^a$, with $\langle J^aG^b\rangle=0$. For mixing angle $\alpha$, set

```math
J_\alpha^a=\cos\alpha\,J^a+\sin\alpha\,G^a,\qquad
\langle J_\alpha^a(z)J_\alpha^b(w)\rangle=
\frac{3\delta^{ab}}{2(z-w)^2}.
```

The $G^a$ are defined linear combinations of the **existing** parent bosons; no new fitted adapter is introduced. The resulting current OPE fails closure on the three proposed currents. Closure is preserved under any invertible constant change of current basis, so a basis change cannot repair this failure.

| $\alpha$ | Maximum two-point error | Mixed-third distance | Fourth-current distance | Full-bank distance |
|---:|---:|---:|---:|---:|
| 0.01 | $6.7\times10^{-16}$ | 0.00015909 | 0.00024219 | 0.00053184 |
| 0.10 | $2.3\times10^{-15}$ | 0.0158174 | 0.0240198 | 0.0146549 |
| 0.30 | Numerical roundoff | 0.135865 | 0.202288 | 0.117504 |

Sector distances use their fixed sector RMS normalization; the full-bank column also includes stress probes. This is direct evidence that mixed higher moments add physical discrimination beyond covariance for the chosen readouts.

![Physical distance and regulator controls](results/final_comparison/physical_distance.png)

### 3.4 Descendants and null states

`DerivedModes` first derives the central form and bracket from the actual current OPE and refuses a nonclosing readout. It then constructs vacuum matrix elements in a common ordered current-word basis. With $J^a_n$ the Laurent modes and $|0\rangle$ the vacuum annihilated by nonnegative modes, its Gram entries are

```math
G_{uv}=\langle0|u^\dagger v|0\rangle,\qquad
(J_n^a)^\dagger=J_{-n}^a,
```

where $u,v$ are products of negative current modes of the same total grade, and their adjoints reverse the order. This fixes the physical involution independently of any auxiliary complex-field involution.

| Grade | Common word-space dimension | Physical Gram rank |
|---:|---:|---:|
| 1 | 3 | 3 |
| 2 | 9 | 9 |
| 3 | 22 | 22 |
| 4 | 51 | 42 |

At grade four the expected vacuum null is $(J^0_{-1}+iJ^1_{-1})^4|0\rangle$. All 16 ordered terms of this expression are included when evaluating its norm and overlap. Norms and overlaps are at roundoff, below $4\times10^{-13}$ and $5\times10^{-14}$, respectively. The largest A/B entry difference at grade four is $1.42\times10^{-13}$. The nine-dimensional kernel agrees with the first integrability reduction. Small negative eigenvalues of order $10^{-14}$ are numerical roundoff; the rank threshold is $10^{-8}$.

These are mapped **entries and mode actions**, not a comparison of spectra alone. Positivity and null decoupling are numerically tested through this grade; all-grade conclusions additionally use the simple integrable algebra assumptions. The differentiable 104-entry training bank does not include an invented affine Gram for off-algebra currents. At nonzero arbitrary covariance deformations, the interface refuses that identification. Extending finite regulated sampling to a physical descendant quotient would require a separately specified projection or approximate module construction.

## 4. Actual ensemble response and learning geometry

### 4.1 Trainable family and derivative

Each independent boson or ghost-pair sector has a real log covariance parameter $\eta_s\in[-0.3,0.3]$. Its covariance is multiplied by $e^{\eta_s}$; for a first-order pair the entire pair covariance is scaled together. A has two such parameters, B twenty. Current coefficients, the embedded basis, background charge and quantum level are fixed. Damping $\epsilon$ is a selected resource/accuracy setting, not a trainable WZW level.

For a positive latent law with density $P_\eta$ and observable $O_\eta$, differentiation under the integral gives

```math
\partial_\eta\mathbb E_{P_\eta}[O_\eta]
=\mathbb E_{P_\eta}\!\left[\partial_\eta O_\eta
 +O_\eta\partial_\eta\log P_\eta\right].
```

The identity assumes differentiability, common support or accounted boundary terms, and integrable domination. Here $O_\eta$ includes the specified Wick subtraction where needed. Equivalently one can scale base Gaussian amplitudes and differentiate the resulting readout. The diagram powers include this full expectation derivative; finite differences verify it to relative errors $2.13\times10^{-11}$ (A) and $5.01\times10^{-10}$ (B).

For a normalized complex/reweighted expectation $\mu=N/Z$, with $N=\mathbb E_q[w_\eta O_\eta]$, $Z=\mathbb E_q[w_\eta]\ne0$, fixed proposal law $q$ and complex weight $w_\eta$, the derivative is $(\partial N-\mu\partial Z)/Z$. Differentiating only the numerator is incorrect. The present normalized radial law has its normalization included from the outset. Random integration atoms are not trained, so their latent-variable Jacobian is not the reported training kernel. The connection to kernel-controlled square-loss dynamics is the actual output Jacobian of [Jacot–Gabriel–Hongler](https://arxiv.org/abs/1806.07572), applied here to ensemble expectations.

### 4.2 Coordinate-invariant statements

At a chosen parameter point define $D_R=\partial m_R/\partial\eta$. Let $M_R$ be a declared positive parameter metric, initially the identity in these log covariance coordinates. The pullback and output response operators are

```math
g_R=D_R^TWD_R,\qquad
H_R=W^{1/2}D_RM_R^{-1}D_R^TW^{1/2}.
```

For residual $r=W^{1/2}(m_R-y)$ against a fixed target $y$, loss $\mathcal L=\frac12r^Tr$ and metric gradient flow obey

```math
\dot\eta=-M_R^{-1}D_R^TW^{1/2}r,\qquad
\dot r=-H_Rr.
```

The second equation is exact along the flow with its current $H_R(\eta)$; replacing it by the initial constant operator is a local approximation. Under the invertible linear coordinate change $\eta=C\theta$, the derivative becomes $D_\theta=D_\eta C$, and the same update metric is $M_\theta=C^TM_\eta C$. These transformations leave $H$ unchanged. Replacing both metrics by identity changes the optimization rule, even though the function law is identical.

Let $A=W^{1/2}DM^{-1/2}=U\operatorname{diag}(s_j)V^T$ be a thin SVD with positive singular values $s_j$. The columns of $U$ span the accessible output range, and $P=UU^T$ is its orthogonal projector. For a desired scaled output displacement $b$, write $b_j=u_j^Tb$ and $b_\perp=(I-P)b$, where $u_j$ is column $j$ of $U$. Its inaccessible fraction is $\|b_\perp\|^2/\|b\|^2$. When $b$ is in range, the minimum local parameter cost is

```math
\min_{W^{1/2}D\,\delta\eta=b}\delta\eta^TM\delta\eta
=\sum_j\frac{b_j^2}{s_j^2}.
```

When it is not in range, the same expression is only the cost of its accessible projection. It is not the cost of attaining the full target. For ridge penalty $\lambda>0$ on the metric parameter norm, the linear residual bias squared is

```math
\|b_\perp\|^2+\sum_j\left(\frac{\lambda}{s_j^2+\lambda}\right)^2b_j^2.
```

The target spectral masses are $b_j^2/\|b\|^2$. The unregularized constant-kernel residual is $b_\perp+\sum_j e^{-s_j^2t}b_ju_j$ in continuous time; discrete gradient steps replace each exponential by $(1-\alpha s_j^2)^t$, with step size $\alpha$ and integer step count $t$. Null directions are handled in this metric-scaled identifiable range. An arbitrary Euclidean pseudoinverse in raw coordinates would not give these coordinate-invariant claims.

If observed data are drawn from the statistical experiment $Y\sim\mathcal N(m_R(\eta),\Sigma_0)$ with fixed positive noise covariance $\Sigma_0$, then $D_R^T\Sigma_0^{-1}D_R$ is the mean-model Fisher information. It equals $g_R$ only when $W=\Sigma_0^{-1}$. We did not equate a differently dimensional raw auxiliary-parameter Fisher matrix across realizations or identify its noise law with the Fourier sampling covariance.

### 4.3 Measured ranges, rates and coordinate control

At $\eta=0,\epsilon=0$, singular values of $W^{1/2}D$ are:

| Realization | Observable rank | Nonzero singular values |
|---|---:|---|
| A | 2 | 25.4716, 2.16834 |
| B | 8 | 67.8694, 5.30778, 1.25619, 0.666625, 0.147585, 0.0776171, 0.0354046, 0.00106939 |

The nonzero eigenvalues of $H$ are their squares. A's condition number on its observable range is about 138; B's is about $4.03\times10^9$ in the declared Euclidean metric. These numbers depend on the trainable family and metric, while range dimension and the transported-range comparison survive invertible coordinates. Both principal angles between A's range and B's range are below $4\times10^{-13}$ degrees. A constructed unit vector in the additional B range has inaccessible squared fraction 1 in A and $1.27\times10^{-31}$ in B. This establishes a difference of accessible **approximation errors**, without asserting a new physical deformation of the exact CFT.

At displaced initial parameters, ranks can increase: B has rank 9 in the first ideal-cutoff discovery fit and rank 10 in its finite-cutoff fit. Thus the rank-eight statement is local to the exact point, not a bound throughout parameter space.

The first matched start in `response_main` has discovery error 0.0437045 at zero cutoff. A puts 99.8871% of its target squared mass in the slower of its two discovery modes; B puts 98.9636% in its fastest discovery mode but retains small mass in very slow modes. Their local inaccessible fractions are $4.20\times10^{-5}$ and $1.20\times10^{-5}$. Accessible-projection costs squared are 0.001479 and 0.008431, respectively, and are explicitly flagged as insufficient for the full nonlinear displacement. For B at $\epsilon=0.01$, the ridge-bias fraction rises to $7.33\times10^{-4}$, despite an inaccessible fraction of $3.29\times10^{-5}$: slow accessible modes matter. Full spectral masses and ridge diagnostics are retained per trajectory in [response_main/results.json](results/response_main/results.json).

For $C=\operatorname{diag}(0.2,\ldots,5)$ with geometrically spaced entries, assigning Euclidean metrics in both coordinates changes the output kernel relatively by 9.9472 (A) and 2.5072 (B). Correct transport reduces discrepancies below $8\times10^{-17}$. Sixty-step transported trajectories agree to $4.1\times10^{-14}$ or better; untransported final parameters differ by about $10^{-4}$. The parameter box, step limits and any prior penalty must also be transported when claiming equivalence of constrained optimization problems.

The independent shrinking-perturbation check runs forty actual ordinary gradient steps at amplitudes $10^{-2},10^{-3},10^{-4}$. At amplitude $10^{-4}$, maximum prediction errors relative to the initial training residual are $6.10\times10^{-5}$ (A) and $1.39\times10^{-4}$ (B); relative kernel drifts are $3.91\times10^{-4}$ and $6.42\times10^{-4}$. Held-out prediction errors, also relative to the initial training residual, are $2.98\times10^{-4}$ and $1.69\times10^{-3}$. They decrease approximately tenfold as the initial perturbation is reduced tenfold. This supports the local response calculation, not a global frozen-kernel model.

![Response and learning controls](results/final_comparison/response_and_learning.png)

## 5. Training failures, executed repairs and independent validation

The labels always come from the exact reference current construction. Forward predictions and gradients come from the selected A or B approximation. No free output polynomial, fitted bridge or KZ readout is attached. Initialization matches the initial physical discovery-error scale using a scalar elementary covariance perturbation; repeated seeds vary this scale. They are **not** a survey of arbitrary twenty-dimensional initial directions.

The following failures are preserved rather than overwritten:

1. Unguarded preconditioning overshot for B. Starting-error matching from a single prescribed side also failed once the regulator introduced a nonzero error floor (`response_smoke`). A bracketed search over both sides and actual-loss backtracking repaired these failures.
2. Clipping a proposed step at the covariance box could stall; one early program raised at a constrained/roundoff stall (`response_repair`). The subsequent code distinguishes such termination from physics success. Bounded linear least squares allows an active coordinate to remain fixed while other coordinates move, instead of scaling every direction to zero.
3. Ordinary, fixed-metric, trust-limited and bounded local fits were compared on the small grid $\epsilon\in\{0,0.01,0.04\}$, with four matched starts and discovery-only versus discovery-plus-calibration information. Extra B directions did not produce uniform held-out improvement. Coarse calibration-only method selection still produced large errors on new positions: at $\epsilon=0.01$, selected absolute fresh-bank errors were 0.972 (A) and 1.484 (B). At $0.04$, they were 4.054 and 2.933. B's occasional lower coarse error cost more and does not establish a general advantage.
4. Reducing the cutoff to $0.0005$ yielded fresh-bank relative errors below 1% for both. However, untrained stress-current Ward residuals reached 9.85% (A) and 73.6% (B) at the tighter separation 0.02. A low RMS correlator error alone was too weak a physical acceptance test.
5. Applying extrapolation to parameters already trained to compensate a raw cutoff can undo that compensation. Those predictions remain in `extrapolation/trained_rows`. The successful repair trains through the final extrapolated estimator itself.

### 5.1 Cutoff repair and what it means

For fixed separated points and parameters, suppose the actual regulated expectation has expansion $m(\epsilon)=m(0)+a\epsilon+b\epsilon^2+O(\epsilon^3)$, where $a,b$ are vectors of cutoff coefficients. Define the fixed Richardson estimator

```math
m_{\rm ext}(\eta,\epsilon)=2m(\eta,\epsilon/2)-m(\eta,\epsilon)
=m(\eta,0)-\frac12b(\eta)\epsilon^2+O(\epsilon^3).
```

Both constituent evaluations use the actual regulated fields; coefficients 2 and $-1$ come from first-order cancellation, without fitting target values. The expansion is local away from contacts and is not uniform as insertions collide. The measured error decreases quadratically at small cutoff, independently tested in the suite.

This signed linear combination is an **estimator**, not a new positive current probability law or an exact finite-cutoff CFT. For scalar noisy estimates with variances $V_{1/2}$ and $V_1$ at the two cutoffs, its variance is $4V_{1/2}+V_1-4C$, where $C$ is their covariance. Independent estimates have $C=0$. A covariance analogue holds for the full vector. Its finite-width sampling cost and variance were not established by the deterministic timing experiment.

### 5.2 Final frozen fits

The final fit uses $\epsilon=0.000125$, four new seeds 62003, 64007, 66013 and 68023, both original discovery and calibration data, maximum 160 iterations, a coordinate step bound 0.02 and parameter box 0.3. Initial physical errors are $0.05U(0.9,1.1)$, with the same scalar draw $U$ for the paired implementations. The objective is the squared fixed-subset RMS residual plus $10^{-6}\|\eta\|^2$. Each local step solves bounded least squares with the actual expectation Jacobian, followed by actual-loss acceptance. The penalty fixes a prior in these covariance coordinates and must be transported under reparametrization. It is not a target-dependent output correction.

Validation uses four further separated configurations in `final_validation.NEW`, spectator separations 0.075, 0.027 and 0.012, and nine untouched component patterns compiled only after the parameters were frozen. The spectator tests compare actual three/four-current data to current Ward identities and actual $TJJ$ to the weight-one Ward identity using a Wirtinger finite difference of the model's own two-point function. At zero cutoff, current Ward residuals are below $1.6\times10^{-15}$ and $TJJ$ residuals about $5.4\times10^{-12}$, the latter limited by numerical differentiation.

Worst errors over the four starts are reported as **fractions**, not percentages:

| Model and estimator | New-position relative norm error | Excluded-component relative norm error | Three-current Ward | Four-current Ward | $TJJ$ Ward |
|---|---:|---:|---:|---:|---:|
| A, raw | $8.982\times10^{-4}$ | $1.346\times10^{-3}$ | $5.082\times10^{-3}$ | $7.686\times10^{-3}$ | **0.06149** |
| B, raw | $1.707\times10^{-3}$ | $3.366\times10^{-3}$ | $5.035\times10^{-3}$ | $5.130\times10^{-3}$ | **0.48697** |
| A, extrapolated and trained | **$3.575\times10^{-7}$** | **$4.855\times10^{-7}$** | $3.637\times10^{-7}$ | $1.337\times10^{-6}$ | **$3.519\times10^{-4}$** |
| B, extrapolated and trained | **$3.151\times10^{-6}$** | **$3.606\times10^{-6}$** | $3.566\times10^{-7}$ | $1.443\times10^{-5}$ | **$3.151\times10^{-3}$** |

The last two rows pass 1% on all these criteria: their maximum $TJJ$ residuals are 0.0352% and 0.315%. Zero-valued excluded two-point entries are assessed by absolute RMS error, which is zero to the arithmetic used, rather than divided by a zero target. Individual nonzero excluded sectors are also saved. The new-position bank has target RMS 11.9658 in its fixed engineering units. A bank norm is not a guarantee for every individual component; the separate Ward and component checks are therefore material parts of the result.

These are deterministic calibration experiments with repeated initial scales. They are not statistical generalization bounds, nor proof that ordinary neural training discovers an exact quotient. The progression used earlier held-out failures to design repairs, so those earlier positions became development evidence. The final tighter Ward configurations and newly excluded components supply further checks; an unlimited unseen-domain guarantee is not claimed.

### 5.3 Prospectively frozen confirmation with random parameter directions

After choosing the final method, a further confirmation saved and hashed its full protocol and every study Python source **before** reference evaluation or fitting. It used four new seeds (73013, 75017, 77023, 79031), independent random unit directions in each model's parameter space, the same matched starting-error rule, four new insertion configurations, and new Ward separations 0.065, 0.024 and 0.011. The model, penalty, optimizer and acceptance criterion were unchanged; there was no subsequent tuning. Thus this check goes beyond the scalar starting direction in the earlier comparisons.

All eight fits passed. Worst new-bank relative errors were $2.374\times10^{-7}$ (A) and $2.101\times10^{-6}$ (B). At the closer Ward probes the worst $TJJ$ residuals were **0.0455%** and **0.408%**. A required at most four iterations and B at most six. This strengthens the local robustness evidence, while remaining a small finite collection of initial directions rather than a universal convergence claim. The complete frozen protocol, source hashes, parameters and trajectories are in [frozen_confirmation](results/frozen_confirmation). The cost table below deliberately retains the original matched-scalar production timing scenario rather than mixing times from these different starting conditions.

## 6. Finite neural width, uncertainty and computational cost

### 6.1 Finite-width Cartan calculation

The finite-width experiment evaluates the two-point function of the actual Cartan readout $J^2$ at $z=1.3+0.1i$ and $w_0=0.3+0.05i$. We use $w_0$ for the second insertion here to distinguish it from width $w$. The annulus has $p_-=0.001$, $p_+=80$, $\epsilon=0.1$; widths are 32, 128 and 512, and four independent batches of 1,024 feature ensembles are retained for each case. The inverse radial CDF is numerically tabulated on 65,537 logarithmic points; the exact bias reference below uses continuous quadrature. No precision claim finer than that sampler approximation is made.

Let $d=z-w_0$ and $s_+=z+w_0$. Conditional on one ghost feature pool, denote the within-species two-point kernels by $C_{pp},C_{qq},C_{pq},C_{qp}$. Conditional Gaussian integration gives the normal-ordered Cartan ghost contribution $C_{pp}C_{qq}+C_{pq}C_{qp}=C_{pp}^2-C_{pq}^2$. Its expectation is not generally the square of the averaged elementary kernel. The repeated-feature contribution can be calculated exactly. If $\overline C_1$ is the continuum angular/radial mean of the signed first-order kernel, define

```math
S=2L\int_{p_-}^{p_+}p e^{-\epsilon p}
 \left[e^{-2i\arg s_+}J_2(4p|s_+|)
 -e^{-2i\arg d}J_2(4p|d|)\right]dp.
```

Then the ghost contribution has mean

```math
\mathbb E[C_{pp}^2-C_{pq}^2]
=-\overline C_1^{,2}+\frac{S+\overline C_1^{,2}}{w}.
```

The sign chosen for $\overline C_1$ does not matter in this squared expression. The integral $S$ is the one-feature difference of squared kernels, after averaging over the radial law and angle. An independent 512-radial by 1,024-angular quadrature agrees with its Bessel expression to $3.13\times10^{-13}$. The dependence on $z+w_0$ shows a finite-width translation effect which vanishes like $1/w$ for this law. This is not a statement about a translation-invariant continuum CFT.

After multiplying by $d^2$, A's width-32 bias relative to its own Gaussian cutoff limit is $-0.0112795-0.00222960i$. B's is nine times this, because its Cartan readout has nine squared ghost coefficients of unit size. At width 512 the respective biases are $-0.000704971-0.000139350i$ and $-0.00634474-0.00125415i$.

The angular U-statistic replaces a squared sample mean of scalar features $f_j$ by $[(\sum_j f_j)^2-\sum_j f_j^2]/[w(w-1)]$. Here $f_j$ are the analytically angle-integrated first-order radial features. It removes the same-feature term and targets the **Gaussian infinite-width expectation**. It is not an unbiased estimator of the original finite-width current law. This distinction is retained in all saved comparisons.

At width 512, aggregating 4,096 independent feature ensembles gives:

| Model / estimator | Real estimate | Real standard error | Measured CPU seconds |
|---|---:|---:|---:|
| A literal conditional finite-width | 2.22850 | 1.20350 | 1.383 |
| B literal conditional finite-width | -0.690509 | 3.14079 | 7.788 |
| A angular U-statistic | 1.70254 | 0.178389 | 4.544 |
| B angular U-statistic | 2.12800 | 0.467735 | 25.764 |

The corresponding Gaussian finite-cutoff targets are 1.4072056 and 1.5770109, whereas the ideal physical value is 1.5. The literal finite-width targets include the separately calculated complex corrections above. Full complex estimates, covariance matrices of their means and width curves are saved in [sampling_analysis](results/sampling_analysis). Gaussian-style error intervals are descriptive for these high-variance estimates. The runs do not resolve equality at the small physical errors reached by the deterministic evaluator. Extrapolated time-to-standard-error entries in that file assume independent variance scaling and are projections, not completed long runs.

There is a useful cancellation explanation. The sum of squared Cartan boson coefficients is 2.5 in A and 10.5 in B; the corresponding ghost sums are 1 and 9. Both give physical coefficient 1.5 only after cancellation. The parent uses three boson and nine ghost streams for this one observable, compared with one plus one in A. Field count does not alone prove a cost theorem, but the measured variance and repeated-feature bias are consistent with the extra cancelling contributions.

A stable deterministic Bessel-quadrature control uses the same two elementary integrals for each model. At $p_-=10^{-5}$, $p_+=2000$, $\epsilon=0.01$, it gives 1.4912361 (A) and 1.5110115 (B), with estimated integration errors $6.5\times10^{-8}$ and $4.1\times10^{-7}$, in 0.0295 s and 0.0335 s. These are **one Cartan query**. They cannot be compared as if they included the entire stress/current bank, or as if integration error included cutoff bias.

![Finite-width uncertainty and exploratory cost grid](results/final_comparison/sampling_and_cost.png)

The cost-error portion of this older figure shows the coarse exploratory grid, including unsuccessful physical approximations. The final accepted task is the first figure and the table below.

### 6.2 Matched physical accuracy and full measured task

The final cost scenario is one construction, same-parent denominator normal ordering, Wick compilation, starting-error matching, final corrected-estimator training, 1,000 banks of 52 complex correlators, and one new 52-correlator bank. Three fresh **sequential** worker processes per model use matched initial error scales 0.045, 0.050 and 0.055. The corrected estimator includes both cutoff evaluations and both derivatives whenever a Jacobian is requested. All timings are CPU wall times on the same host, with identical arithmetic and compilation rules. Fixed common reference labels are loaded before the within-worker clock; independently generating those shared benchmark labels is not charged to either implementation. The launch-to-exit timing includes the load. Arrays use NumPy complex128/float64; no mixed-precision or accelerator advantage is hidden.

| Measured phase, mean seconds | A direct | B parent |
|---|---:|---:|
| Current construction | 0.000169 | 0.001564 |
| Same-parent denominator normal ordering and coset subtraction | Below $10^{-6}$ | 0.031798 |
| Literal Wick compilation and fixed scales | 0.001794 | 0.445156 |
| Regulator setup and matched initialization | 0.058444 | 0.132819 |
| All optimizer work, including derivatives and acceptance evaluations | 0.008322 | 0.015137 |
| 1,000 repeated physical banks | 0.267411 | 0.396787 |
| Fresh bank | 0.012819 | 0.064012 |
| **Total within the worker** | **0.348965** | **1.087282** |
| Observed total range over three starts | 0.345608–0.351611 | 1.080690–1.093179 |
| Total including interpreter/import startup | 1.099547 | 1.849255 |

The starting fit search is counted, rather than supplying free perfectly matched initial parameters. A takes four accepted iterations and nine training forward/Jacobian calls; B takes five and eleven. Cost runs reproduce the final new-position errors to the shown precision. Tighter Ward and excluded-component validation are separate one-off scientific checks of the same frozen estimator, not charged to each production query. Charged sewing and a production neural sampler are not part of this current-vacuum workload.

The compiled original bank contains 220 diagrams in A versus 4,788 in B. Stored numerical diagram buffers total 20,320 bytes versus 1,042,816 bytes; these totals exclude Python object overhead and cached spatial terms. Dense exponent evaluation uses 440 versus 95,760 diagram-parameter products, and 220 versus 4,788 exponential terms per one-cutoff bank; the current implementation's analytic Jacobian uses the same diagram-parameter size. The measured mean process peaks, including interpreter, libraries and caches, are 79.6 MB and 103.1 MB in decimal units. Those process totals are not intrinsic model sizes.

Construction/compilation is one-off, while the last two query phases are repeatable after parameter changes without recompiling the current formulas. Dense covariance mixing and derivatives are included in forward/Jacobian timing. The exact physical map is encoded by fixed embedded matrices; there is no fitted observable transport to hide. For the separate finite-width experiment, feature generation, radial inversion, mixing and conditional contractions are counted in its own timings. The complete scientific validation and prior method search cost are development costs, excluded equally from the selected production-task comparison.

Among the tested options, the raw fine-cutoff fits can satisfy the bank-only criterion but fail the stricter Ward criterion. The corrected fit is the tested option passing the joint 1% criterion, and A is cheaper. At a stricter joint 0.1% criterion, A's measured corrected fit passes and B's does not; no B cost at that tolerance has been established here. The stated ranges describe three observed runs, not a confidence interval across machines or workload distributions. A full lower-cost search over common-subexpression elimination, alternative parent coordinates, quadrature rules and estimators remains open. The identity of chiral algebras does not by itself supply an optimality theorem.

## 7. What is established and what remains open

The current-sector experiment is completed for the declared bank, finite set of stronger validation probes and covariance calibration family. Both A and the actual B are executable; neither reads its correct answer from a group label. Their exact equivalence is supported by the explicit embedding, OPE calculations, independently evaluated current correlators and grade-four physical reduction. Incorrect constructions made from the same fields are separated, including a two-point-matched example. Their approximation tangent spaces differ, while pure coordinate changes disappear under transported optimization metrics. A is the less expensive tested realization for the accepted deterministic task.

The strongest practical lesson is the role of the target. Equivalent limiting observables do not imply identical finite approximations or learning costs. Extra auxiliary directions can help fit some errors and introduce poorly conditioned directions and additional cancellation. A low correlator RMS does not guarantee acceptable stress Ward behavior. Training through a fixed bias-corrected physical estimator repaired that failure without adding a free output fit.

The limits are substantive. Finite-width evidence covers one conditional Cartan task, not end-to-end finite neural training over the full bank. Sampling uncertainty remains large. Training changes approximate observable means and generally leaves exact affine closure; it does not move continuously among different exact $SU(2)_3$ theories. Gram quotients were evaluated only for closing exact currents. No universal CFT distance, all-grade numerical proof, charged learning claim or global architecture optimum is asserted.

The newer charged sewing source is the remaining external dependency. Once available, its own affine Gram/null machinery, Ward couplings and $L_0$ propagation should service the **existing frozen** pairing on independently sewn blocks, followed by monodromy checks. A differentiable map from a finite neural approximation or CAR projector into those charged amplitudes is still required before training charged blocks. Exact CAR relations at a finite projector do not imply exact learned WZW/KZ identities. None of this invalidates or blocks the completed current-sector comparison.

## 8. Verification and reference record

The final suite passed **25 tests**: 15 new scientific/interface tests and 10 existing offline Progress Relay tests. They cover the source sign/background convention, full-parent simple-root OPEs, same-parent stress construction, nonclosing wrong currents, common grade-four nulls, independent Abel quadrature, law derivatives, nonorthogonal metric transport, Gaussian feature splitting, newly positioned correlators, exclusion of calibration data and quadratic cutoff cancellation. Results are recorded in [final_tests.xml](results/final_tests.xml). The finite-width repeated-feature formula additionally passed the independent angular quadrature calculation. Figures were visually inspected.

Progress Relay 0.1.0 was installed from the guide-specified local wheel with adapters in the actual project virtual environment. All new executable experiments preserve local progress and use the existing single-reporter wrapper. Separate live completed, failed-worker and cancelled scenarios verified connection with a ten-second bound, local lifecycle states, flushing and shutdown; measured shutdown times were about 0.123, 0.008 and 0.060 seconds. Actual new scripts also connected and flushed. The saved records do not expose credentials. Viewer display is **not** confirmed by these producer-side tests and has not been claimed.

Source/result hashes, environment versions and the protocol ledger accompany the commands. The early failure files and frozen collaborator objects remain unchanged. Final timing metadata's old generic optimizer name is corrected in the new summary rather than rewriting the archived protocol. The final scripts explicitly record the prior penalty and training information.

The four external works actually used are [de Boer–Fehér, *Wakimoto realizations of current algebras: an explicit construction*](https://arxiv.org/abs/hep-th/9611083), [Ostrik–Sun, *Level-rank duality via tensor categories*](https://arxiv.org/abs/1208.5131), [Hsin–Seiberg, *Level/rank Duality and Chern-Simons-Matter Theories*](https://arxiv.org/abs/1607.07457), and [Jacot–Gabriel–Hongler, *Neural Tangent Kernel: Convergence and Generalization in Neural Networks*](https://arxiv.org/abs/1806.07572). Precise uses and their assumptions are stated where needed above. The response geometry, distance proofs, finite-width correction, implemented controls and measurements in this report are derived and tested for the present experiment rather than imported as conclusions from those papers.
