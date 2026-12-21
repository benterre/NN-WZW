# Level–rank validation and discovery program

**Living strategy and results document**  
**Project:** NN–WZW / `Wakimoto_claude.py`  
**Status:** exact representation-resolved validation and bounded scan complete; $10^8$-feature $SU(2)_3$ full-current, primary-Ward, and local-screening validation complete; $SU(3)_2$ screened blocks remain open  
**Last updated:** 2026-08-13

## 1. Objective

The project currently validates vacuum-sector data: Cartan-current two-point functions, the Wakimoto stress-tensor sectors, the affine level, and the Sugawara central charge. Those checks are necessary, but they do not test the representation pairing that constitutes level–rank duality.

The next objective is to test the conformal embedding

```math
\widehat{\mathfrak{su}}(N)_K\oplus
\widehat{\mathfrak{su}}(K)_N
\subset
\widehat{\mathfrak{su}}(NK)_1
```

at progressively stronger levels:

1. enumerate the integrable affine modules on all sides;
2. compute conformal weights, quantum dimensions, modular matrices, and fusion coefficients;
3. construct the Young-diagram/simple-current map and verify the phase-corrected level–rank identities;
4. construct the branching matrix of the conformal embedding and verify that it intertwines modular transformations;
5. verify non-trivial fusion-closed sectors and their braid data;
6. connect these exact targets to primary and screening observables in the random-feature Wakimoto realization;
7. search systematically for full, commutant, and sectorial correspondences without hiding unmatched sectors.

The base regression example is

```math
\widehat{\mathfrak{su}}(2)_3\oplus
\widehat{\mathfrak{su}}(3)_2
\subset
\widehat{\mathfrak{su}}(6)_1.
```

This example is deliberately non-trivial: $SU(2)_3$ has four integrable primaries whereas $SU(3)_2$ has six. The duality therefore cannot be a bijection of individual primary fields. It is a relation between simple-current equivalence classes, charge-refined sectors, conformal blocks, and the two mutual commutants in the parent theory.

## 2. What counts as validation

The implementation reports separate gates rather than one ambiguous “duality score.”

| Gate | Data | Required test | Current state |
|---|---|---|---|
| G0 | Lie/root data | ranks, dimensions, roots, $h^\vee$, Weyl vector, highest root, and comarks agree with tables and internal identities | passed for the implemented $A$–$G$ families, including $E_6,E_7,E_8$ |
| G1 | vacuum data | measured level and $c$ agree with affine/Sugawara values under width and cutoff extrapolation | pre-existing stochastic capability; not used to certify the exact scan |
| G2 | module data | complete integrable alcove; correct $h_\lambda$, quantum dimensions, conjugation, and simple currents | passed for all 47 scanned theories |
| G3 | modular data | $S$ unitary and symmetric; $S^2=C$; $(ST)^3=C$ up to numerical tolerance | passed for all 47 scanned theories |
| G4 | fusion | Verlinde coefficients are non-negative integers; vacuum, conjugation, commutativity, and associativity hold | passed for all 47 scanned theories |
| G5 | level–rank map | explicit diagram/orbit map; quantum dimensions, phase-corrected $S$, fusion, and unmatched labels reported | passed for eight bounded type-$A$ controls |
| G6 | conformal embedding | $c$-sum, integer branching grades, and the branching intertwiners $B S_{\rm child}=S_{\rm parent}B$ and $B T_{\rm child}=T_{\rm parent}B$ | passed for the three detailed controls below |
| G7 | dynamics | compatible braid/$F,R$ data, conformal-block dimensions, KZ monodromy, then screened correlators | categorical and KZ checks passed; $SU(2)_3$ full-current and local primary/screening Ward probes passed; contour-screened blocks remain open |
| G8 | continuum control | stability under random-feature count, momentum annulus, regulator, quadrature order, and held-out cross-ratios | feature-count convergence measured through $10^8$ per radial moment; cutoff/regulator extrapolation and held-out screened blocks remain open |

A candidate is called:

- a **full RCFT equivalence** only after all bulk modular, spectrum, and OPE data match;
- a **commutant/conformal-embedding duality** when the two chiral algebras are mutual commutants in a specified parent and the branching tests pass;
- a **sectorial duality** when a stated fusion-closed sector has matched fusion and braided data;
- a **spectral match** when only weights/degeneracies agree;
- an **observable coincidence** when only selected correlators or scalar invariants agree.

## 3. Exact affine data layer

### 3.1 Root datum and integrable weights

For a simple Lie algebra $\mathfrak g$, long roots are normalized to length squared two. Fundamental weights obey

```math
(\omega_i,\alpha_j^\vee)=\delta_{ij},
\qquad
\rho=\sum_i\omega_i.
```

If $\theta$ is the highest long root, an affine highest weight

```math
\lambda=\sum_i a_i\omega_i
```

is integrable at level $k$ precisely when

```math
a_i\in\mathbb Z_{\geq0},
\qquad
(\lambda,\theta^\vee)=\sum_i a_i a_i^\vee\leq k,
```

where $a_i^\vee$ are the comarks. Enumeration of this finite alcove is the foundation of every module-resolved test.

The root implementation will be extended from $A,B,C,D,G_2,F_4$ to $E_6,E_7,E_8$. Exceptional roots will be generated from their Cartan matrices by Weyl reflection closure, rather than stored as an unauditable list.

### 3.2 Conformal weights and modular data

For each integrable weight,

```math
h_\lambda=
\frac{(\lambda,\lambda+2\rho)}{2(k+h^\vee)},
\qquad
c=\frac{k\,\dim\mathfrak g}{k+h^\vee}.
```

The modular $S$ matrix is evaluated with the Kac–Peterson Weyl sum,

```math
S_{\lambda\mu}=\mathcal N
\sum_{w\in W}\epsilon(w)
\exp\!\left[
-\frac{2\pi i}{k+h^\vee}
\bigl(w(\lambda+\rho),\mu+\rho\bigr)
\right],
```

with the global phase and normalization fixed by $S_{00}>0$ and unitarity. The diagonal matrix is

```math
T_{\lambda\lambda}=
\exp\!\left[2\pi i\left(h_\lambda-\frac{c}{24}\right)\right].
```

Fusion follows from Verlinde:

```math
N_{\lambda\mu}{}^\nu=
\sum_\sigma
\frac{S_{\lambda\sigma}S_{\mu\sigma}S^*_{\nu\sigma}}
{S_{0\sigma}}.
```

The code must retain the unrounded complex residual before converting a coefficient to an integer. A fusion table fails validation if its distance to the nearest non-negative integer exceeds tolerance.

### 3.3 Scalability

For type $A$, a determinant form of the Weyl sum avoids explicit enumeration of $|W|=N!$ elements. For low-rank $B,C,D,G_2,F_4$, explicit reflection-group generation is small enough and provides an independent implementation. Large exceptional Weyl groups are not to be brute-forced: level-one exceptional data will use root-product/known closed forms and tiny-category identities, with explicit labels and assumptions recorded.

## 4. Type-A level–rank construction

### 4.1 Young diagrams and simple currents

An integrable $\widehat{\mathfrak{su}}(N)_K$ weight is represented by a Young diagram with at most $N-1$ nonzero rows and at most $K$ columns. Diagram transposition gives an $SU(K)$ diagram, after removal of full $K$-rows or $N$-columns that are determinant representations and after the appropriate affine simple-current action.

The center simple current acts most cleanly on affine Dynkin labels:

```math
(a_0,a_1,\ldots,a_{N-1})
\longmapsto
(a_{N-1},a_0,\ldots,a_{N-2}),
\qquad
a_0=K-\sum_{i=1}^{N-1}a_i.
```

The implementation will store:

- the reduced finite Dynkin label;
- its Young diagram and box number $r(\lambda)$;
- its full simple-current orbit and stabilizer;
- a canonical orbit representative;
- the transposed partner and any required simple-current shift.

This prevents the common but incorrect assertion that $SU(N)_K$ and $SU(K)_N$ possess the same number of primaries.

### 4.2 Phase-corrected modular identity

On compatible orbit representatives, the $SU$ modular matrices obey a relation of the form

```math
\widetilde S_{\widetilde\lambda\widetilde\mu}
=
\sqrt{\frac{N}{K}}
\exp\!\left[
\frac{2\pi i\,r(\lambda)r(\mu)}{NK}
\right]
S^*_{\lambda\mu},
```

subject to the documented choice of transpose, representatives, and center charge. The phase is not optional: dropping it can manufacture false failures or false matches. The code will evaluate the residual of this formula entry by entry and will report fixed points separately.

The corresponding $U(N)$ construction incorporates the Abelian charge and finite quotient; it is the cleaner primary-by-primary duality. It is a later extension, not something to silently substitute for the $SU$ statement.

### 4.3 Fusion and the $SU(2)_3$–$SU(3)_2$ benchmark

The base theories have spectra

```math
P_+^3(A_1)=\{0,1,2,3\},
\qquad
P_+^2(A_2)=
\{(0,0),(1,0),(0,1),(2,0),(0,2),(1,1)\}.
```

Expected conformal weights include

```math
h^{SU(2)_3}_{2}=\frac25,
\qquad
h^{SU(3)_2}_{(1,1)}=\frac35.
```

The fusion-closed subcategories $\{0,2\}$ and $\{(0,0),(1,1)\}$ both obey the Fibonacci fusion rule

```math
\tau\times\tau=1+\tau,
```

while their twists are complex conjugates. This is a clean, physically meaningful sectorial duality: the two categories have the same fusion and opposite chirality. The braid representation is therefore compared up to complex conjugation, not direct equality.

For the wider $SU$ level–rank relation, the code additionally compares simple-current orbit fusion and the charge-corrected modular phases.

## 5. Conformal-embedding validation

### 5.1 Branching matrix

Let $a$ label parent modules and $(\lambda,\mu)$ child product modules. Define an integer branching matrix

```math
B_{a,(\lambda,\mu)}=
\text{multiplicity of }
\mathcal H_\lambda^{SU(N)_K}\otimes
\mathcal H_\mu^{SU(K)_N}
\text{ in }
\mathcal H_a^{SU(NK)_1}.
```

Because the embedding is conformal, the branching functions are constants and $B$ must intertwine the modular representations:

```math
B(S_N\otimes S_K)=S_{NK,1}B,
\qquad
B(T_N\otimes T_K)=T_{NK,1}B.
```

Every nonzero branch must also have a non-negative integral grade,

```math
n_{a;\lambda\mu}
=h_\lambda+h_\mu-h_a\in\mathbb Z_{\geq0}.
```

For type $A$, $B$ is generated from affine Young-diagram branching. At grade zero this reduces to the skew Cauchy decomposition of $\Lambda^a(\mathbb C^N\otimes\mathbb C^K)$. Finite-dimensional Weyl dimensions supply a separate dimension check.

### 5.2 Mutual commutant interpretation

Passing the branching test says substantially more than matching central charges. It establishes that the same parent states carry paired modules of two commuting current algebras. In operator language, fields generated by one factor preserve the multiplicity space of the other. This is the mathematical content that the numerical project should eventually see through regular mixed OPEs and through equality of parent and child stress tensors.

The stochastic target is

```math
T_{SU(NK)_1}(z)-T_{SU(N)_K}(z)-T_{SU(K)_N}(z)
\longrightarrow 0
```

as an operator in the continuum limit, not merely equality of its central term.

## 6. Exceptional control: $G_2{}_1\times F_4{}_1\subset E_8{}_1$

The exceptional embedding supplies a second benchmark with no center bookkeeping. Its level-one modules are

```math
P_+^1(G_2)=\{0,\omega_1\},
\qquad
P_+^1(F_4)=\{0,\omega_4\},
\qquad
P_+^1(E_8)=\{0\}.
```

The parent vacuum branches as

```math
\mathcal H_0^{E_8{}_1}
=
\mathcal H_0^{G_2{}_1}\otimes\mathcal H_0^{F_4{}_1}
\oplus
\mathcal H_{\omega_1}^{G_2{}_1}\otimes
\mathcal H_{\omega_4}^{F_4{}_1}.
```

The non-trivial fields have conformal weights $2/5$ and $3/5$, so their product has integer weight one and can extend the child algebra to $E_8{}_1$. Both fusion rings are Fibonacci; their twists are conjugate; and their central charges add to eight.

Validation consists of:

1. exact root/comark and level-one spectrum checks;
2. Kac–Peterson $S$ and Verlinde fusion for $G_2$ and $F_4$;
3. the two-term branching matrix and modular intertwining;
4. the finite Lie-algebra branching $248=(14,1)\oplus(1,52)\oplus(7,26)$ at conformal grade one;
5. eventually, a random-feature OPE test showing that the $(7,26)$ extension fields close with the two current algebras.

Physically, this embedding realizes a pair of opposite-chirality Fibonacci sectors inside the holomorphic $E_8$ theory. It is a controlled bridge between exceptional current algebra, non-Abelian anyons, conformal blocks, and three-dimensional Chern–Simons/TQFT data.

## 7. Connecting exact targets to Wakimoto random features

### 7.1 Canonical $A_1$ construction now implemented

The new `SU2RandomFeatureDynamics` class uses the actual Fourier-feature boson and one $\beta\gamma$ pair, but rescales their measured long-distance propagators to the canonical convention

```math
\partial\phi(z)\partial\phi(w)\sim-\frac{1}{(z-w)^2},
\qquad
\beta(z)\gamma(w)\sim-\frac{1}{z-w}.
```

With $Q=1/\sqrt{2(k+2)}$, the complete quantum $A_1$ Wakimoto operators used by the code are

```math
e=\beta,
\qquad
h=i\sqrt{2(k+2)}\,\partial\phi+2{:}\gamma\beta{:},
```

```math
f=-i\sqrt{2(k+2)}{:}\partial\phi\,\gamma{:}
-k\,\partial\gamma-{:}\beta\gamma^2{:},
```

```math
T=-\frac12{:}(\partial\phi)^2{:}
-iQ\,\partial^2\phi-{:}\beta\partial\gamma{:}.
```

The signs of the background-charge and ghost terms matter. They were fixed by requiring that one Wick engine, when supplied with ideal canonical propagators, simultaneously gives the $hh$, $ef$, and $TT$ two-point normalizations; all three non-Cartan current Ward identities; and the primary and screening dimensions below. Self-contractions inside each normal-ordered insertion are forbidden explicitly.

At $k=3$, the production test measures

```math
h(z)h(w),\quad e(z)f(w),\quad T(z)T(w),
```

and the three independent current Ward ratios extracted from $\langle hef\rangle$, $\langle hfe\rangle$, and $\langle efh\rangle$. This goes beyond a Cartan or central-charge check: all terms in $e,h,f$ contribute to the same overdetermined set of observables.

### 7.2 Holomorphic projection and variance reduction

For separation $r=|z-w|$, define the finite-annulus moments

```math
I_n(r)=
\int_{2r\Lambda_{\rm IR}}^{2r\Lambda_{\rm UV}}
x^{n-1}J_n(x)
\exp\!\left[-\frac{\epsilon x}{2r}\right]dx.
```

Analytic integration over the Fourier angle projects onto the required holomorphic charge. The elementary covariances are then assembled from

```math
K_1(z)=\frac{I_1(|z|)}{z},
\qquad
K_2(z)=\frac{I_2(|z|)}{2z^2},
\qquad
K_4(z)=\frac{I_4(|z|)}{8z^4}.
```

This projection removes finite-sample channels such as $\langle\beta\beta\rangle$ and $\langle\gamma\gamma\rangle$ whose angular charge is exactly forbidden in the chiral theory but whose noisy realization otherwise contaminates high-degree Wick polynomials.

Naïve sampling from the original radial feature density $p(k)\propto e^{-\epsilon k}/k$ leaves the $I_4$ estimator weighted by $k^4$ and gives an unusably heavy ultraviolet tail. The implemented estimator uses, for each moment, the importance law

```math
q_n(k)=\frac{k^{n-1}e^{-\epsilon k}}
{\displaystyle\int_{\Lambda_{\rm IR}}^{\Lambda_{\rm UV}}
u^{n-1}e^{-\epsilon u}\,du},
\qquad n\in\{1,2,4\}.
```

Therefore

```math
I_n(r)=(2r)^n
\left(\int_{\Lambda_{\rm IR}}^{\Lambda_{\rm UV}}
k^{n-1}e^{-\epsilon k}\,dk\right)
\mathbb E_{q_n}\!\left[J_n(2rk)\right].
```

The expectation is unchanged; only its variance changes. One randomly shifted point is drawn in each equal-probability stratum of the truncated gamma law. Elementary covariances are pooled over all batches before nonlinear Wick ratios are formed, and delete-one-batch jackknife errors are computed from 100 independent shifts. The targets use a separate 24-point Gauss–Legendre calculation split into Bessel intervals of length $\pi$; they do not reuse stochastic samples or inverse-CDF tables.

This is a projected infinite-width covariance estimator of the random-feature ensemble. It is not a direct sample of one finite-$N$ network: the angular integral, Gaussian Wick contractions, and moment-specific importance laws have been performed analytically. That distinction is essential when interpreting the result.

### 7.3 Primary and local-screening Ward probes

For a highest spin $j$, the implemented local Fock-space vertex is

```math
V_j(w)=
\exp\!\left[i\sqrt{\frac{2}{k+2}}\,j\phi(w)\right].
```

The same Wick engine tests

```math
h(z)V_j(w)\sim\frac{2j}{z-w}V_j(w),
\qquad
T(z)V_j(w)\sim
\frac{j(j+1)}{k+2}\frac{V_j(w)}{(z-w)^2}+\cdots.
```

The first-kind screening current is

```math
S(w)=\beta(w)
\exp\!\left[-i\sqrt{\frac{2}{k+2}}\,\phi(w)\right].
```

Locally it is Cartan-neutral and has conformal weight one. The code tests both statements with a distant conjugate spectator. Because the finite regulator changes every propagator, the plotted target is the exact regulated finite-spectator Ward ratio rather than an unjustified horizontal continuum line.

This is not yet a physical screened WZW block. A bosonic exponential is a Wakimoto Fock-space vertex, and a local screening current is only the integrand of a contour charge. Identifying an integrable affine module requires charge-neutral contour integrals, Felder/BRST cohomology where appropriate, null-state decoupling, and a contour prescription. Those operations remain outside the present code.

### 7.4 Four-point blocks and braiding

For four affine primaries, the independent target is the Knizhnik–Zamolodchikov equation

```math
(k+h^\vee)\frac{dF}{dx}
=
\left(\frac{\Omega_{12}}{x}+
\frac{\Omega_{23}}{x-1}\right)F.
```

The implemented $SU(2)_3$ control constructs the two-dimensional singlet space inside $(\mathbb C^2)^{\otimes4}$, projects $\Omega_{12}$ and $\Omega_{23}$ into it, and numerically continues the fundamental solution around $0$ and $1$. The local monodromy eigenvalues agree with

```math
\exp\!\left[2\pi i\left(h_{\rm channel}-2h_{1/2}\right)\right].
```

The categorical braid data for the Fibonacci sectors of $SU(2)_3$ and $SU(3)_2$ agree up to orientation reversal. What remains is an independent contour-screened random-feature evaluation of those same blocks and its connection matrix between $s$ and $t$ channels.

### 7.5 Continuum program

The production run establishes convergence with the number of projected radial features at fixed
$\Lambda_{\rm IR}=10^{-3}$, $\Lambda_{\rm UV}=10^3$, and $\epsilon=0.03$. It does not by itself perform the full continuum fit

```math
O(M,\Lambda_{\rm IR},\Lambda_{\rm UV},\epsilon)
=O_{\rm CFT}
+aM^{-p}
+b\Lambda_{\rm IR}^{q}
+c\Lambda_{\rm UV}^{-r}
+d\epsilon
+\cdots.
```

Here $M$ is the number of projected radial samples per moment. Cutoff and regulator extrapolation should be done only for contour-screened observables, with fit windows fixed before held-out cross-ratios are opened.

### 7.6 Why the present field-counting code does not automatically give $A_2$ or an arbitrary WZW theory

The general code can allocate $\operatorname{rank}\mathfrak g$ bosons and one $\beta\gamma$ pair for every positive root. That is sufficient for the universal Cartan currents and stress tensor, because the root identity

```math
\sum_{\alpha>0}(\alpha,x)(\alpha,y)=h^\vee(x,y)
```

fixes their two-point functions. It is not sufficient to construct the full affine vertex algebra.

In a general Wakimoto realization the raising and lowering currents contain coordinate-dependent polynomials in all $\gamma^\alpha$, first-order differential operators on the big cell of the flag manifold, and quantum anomalous derivative terms. Their form depends on an ordering of positive roots and a choice of coordinates. For $A_2$ alone there are three ghost pairs, and the two simple-root currents mix with the highest-root ghost through cross terms. A wrong coefficient can leave every Cartan and central-charge test unchanged while violating $E_iF_j$, a non-simple-root OPE, or a Serre relation. The explicit constructions of de Boer–Fehér and Petersen–Rasmussen–Yu [references 9–10] supply the missing mathematics; they do not reduce to “one ghost pair per root” as a complete algorithm without implementing their polynomial matrices and normal-ordering corrections.

The same obstruction appears at the level of modules. Arbitrarily many exponentials and screenings generate a large free-field Fock complex, not an arbitrary rational WZW spectrum. Integrable modules arise only after charge neutrality, contour choices, null relations, and cohomological projection. Non-simply-laced algebras additionally distinguish long- and short-root screening charges; admissible and fractional levels can require further resolutions. Consequently, matching field count or central charge is not evidence that the engineered free fields realize the desired operator algebra.

A genuinely dynamical conformal-embedding test introduces one further constraint: both children must act inside the **same parent realization**. Independent $SU(2)_3$ and $SU(3)_2$ random networks can compare correlator invariants, but cannot demonstrate that their currents commute or that their stress tensors add as operators inside $SU(6)_1$. That requires an explicit free-field map for the embedding and random-feature representatives of its branching fields.

The next implementable route is therefore:

1. generate the big-cell differential-operator matrices symbolically from ordered positive roots;
2. add the level-dependent anomalous derivative matrix and prove all affine OPEs symbolically before sampling;
3. compile those verified polynomials into the existing Wick-monomial engine;
4. validate $A_2$ simple and non-simple currents, every Serre relation, and both screening currents against exact regulated targets;
5. only then construct charge-neutral contours and the $SU(6)_1$ branching operators.

This work was not silently approximated by a Cartan calculation. It remains the precise reason the current random-feature result stops at the $A_1$ local stage.

## 8. Discovery search

### 8.1 Theory catalogue

Build a bounded catalogue of WZW modular data for:

- $A_1$–$A_5$ at levels permitted by a configurable primary-count cap;
- $B_2$–$B_4$, $C_2$–$C_4$, and $D_4$ at low level;
- $G_2$ and $F_4$ at low level;
- selected $E_6,E_7,E_8$ level-one controls;
- later, twisted/folded affine algebras as a distinct catalogue.

For every theory store a versioned record containing root conventions, labels, $c$, $h$, $S,T$, quantum dimensions, fusion coefficients, simple currents, conjugation, and numerical residuals.

### 8.2 Cheap candidate generation

Candidate pairs first pass necessary filters:

```math
\Delta c\pmod 8,
\quad
\#\text{sectors},
\quad
\{h_i\pmod1\},
\quad
\{d_i\},
\quad
\mathcal D^2=\sum_i d_i^2,
```

allowing orientation reversal $h\mapsto-h$ where appropriate. For conformal embeddings, search triples $(\mathcal B,\mathcal C;\mathcal A)$ satisfying central-charge addition and plausible integral branching grades.

These filters generate candidates only. They never certify duality.

### 8.3 Sectorial matching

For each theory, enumerate fusion-closed subsets containing the vacuum, subject to a size cap. A proposed bijection $\tau:S\to S'$ is found by constrained bipartite matching using quantum dimension, twist, conjugation, and fusion fingerprints. It is then tested exactly:

```math
N_{ij}{}^k=
N'_{\tau(i)\tau(j)}{}^{\tau(k)}
\quad\text{for all }i,j,k\in S.
```

Two searches are kept separate:

- **oriented/braided:** twists and $S$ agree;
- **orientation-reversed:** twists and $S$ agree after complex conjugation.

The result record always includes the discarded sectors and the fraction of total squared quantum dimension retained,

```math
f_S=\frac{\sum_{i\in S}d_i^2}{\sum_i d_i^2}.
```

This makes a two-object accidental subring visibly different from a correspondence controlling most of the theory.

### 8.4 Fusion-ring isomorphism algorithm

Once scalar fingerprints reduce the candidate permutations, use backtracking with early pruning. When mapping a new sector, compare:

- its quantum dimension and twist class;
- its conjugate and Frobenius–Schur indicators when available;
- the characteristic polynomials and spectra of its fusion matrix;
- all fusion coefficients involving already mapped sectors.

This is a colored graph/ring isomorphism problem. Exhaustive permutation is forbidden beyond tiny categories.

### 8.5 Conformal-embedding inference

For a candidate parent $\mathcal A$ and children $\mathcal B\otimes\mathcal C$, solve for a sparse non-negative integer matrix $B$ subject to

```math
B S_{\mathcal B\otimes\mathcal C}=S_\mathcal A B,
\qquad
B T_{\mathcal B\otimes\mathcal C}=T_\mathcal A B,
\qquad
B_{0,(0,0)}=1.
```

$T$ first partitions child sectors by integral branching grade. The $S$ equation is then a sparse integer feasibility problem. Candidate solutions are checked against finite-dimensional grade-zero branching and, ultimately, OPE closure. This turns commutant discovery into a falsifiable calculation rather than a central-charge scan.

### 8.6 Ranking and multiple testing

Exploratory matches will be ranked by:

1. gate depth reached;
2. retained quantum-dimension fraction $f_S$;
3. number of independent fusion constraints;
4. modular and braid residuals;
5. stochastic held-out residuals;
6. novelty after comparison with known conformal-embedding tables and published level–rank families.

The catalogue size and number of attempted matches will be reported. Thresholds will be calibrated on shuffled/null catalogues so that a large scan does not convert chance coincidences into discoveries.

## 9. Code and artifact layout

The implementation is callable from `Wakimoto_claude.py`, with the exact affine machinery factored into `level_rank.py` and regression-tested by `test_level_rank.py`. This separation is deliberate: an exact modular identity must not inherit assumptions or noise from the Monte Carlo estimator it is meant to validate.

Implemented outputs:

```text
data/level_rank/
  validation_su2_3_su3_2.npz
  validation_su2_3_su3_2.json
  validation_g2_1_f4_1.npz
  validation_g2_1_f4_1.json
  validation_su2_7_g2_2.npz
  validation_su2_7_g2_2.json
  theory_catalogue.json
  sectorial_matches.json
  discovery_summary.json
  discovery_map.npz
  random_feature_su2_3_projected_N=128_features=1e+08.npz/.json
  random_feature_su2_3_projected_N=128_features=1e+08_convergence.npz

figures/level_rank/
  su2_3_su3_2_validation.pdf/.jpg
  g2_1_f4_1_validation.pdf/.jpg
  su2_7_g2_2_validation.pdf/.jpg
  sectorial_discovery_map.pdf/.jpg
  random_feature_su2_3_projected_N=128_features=1e+08.pdf/.jpg
  random_feature_su2_3_projected_N=128_features=1e+08_convergence.pdf/.jpg
```

Every figure is saved as a vector PDF and a 300-dpi JPEG. JSON contains human-readable labels and residuals; NPZ contains arrays such as $S$, fusion tensors, branching matrices, KZ residues, and monodromies. All exact outputs are deterministic.

Reproduce the results with:

```bash
python Wakimoto_claude.py exact-levelrank
python Wakimoto_claude.py discover-levelrank
python Wakimoto_claude.py rf-levelrank
python -m unittest -v test_level_rank.py
```

## 10. Implementation order and stop/go criteria

### Milestone M1 — exact $A_1/A_2$ engine — **complete**

- implement weights, $h$, $S,T$, fusion, simple-current orbits, and diagram transpose;
- pass generic modular/fusion identities;
- reproduce the published $SU(2)_3$ and $SU(3)_2$ spectra and fusion tables.

**Go criterion:** all exact identities pass below $10^{-10}$ and Verlinde coefficients round below $10^{-8}$.

### Milestone M2 — $SU(6)_1$ conformal embedding — **complete**

- construct the full affine branching matrix;
- verify integral grades and both modular intertwiners;
- verify finite grade-zero skew-Cauchy dimensions.

**Go criterion:** exact branch multiplicities and modular residual below $10^{-10}$.

### Milestone M3 — Fibonacci and KZ dynamics — **partly complete**

- identify the fusion-closed Fibonacci sectors;
- compare a standard unitary $F,R$ gauge, the braid relation, balancing phases, and orientation reversal;
- integrate a low-dimensional $SU(2)_3$ KZ system and compare local monodromy;
- local $SU(2)_3$ primary and screening Ward probes now pass in the random-feature representation;
- still required: derive the connection matrix numerically and reproduce the blocks with independently contour-screened Wakimoto integrals.

**Go criterion:** fusion exact; pentagon/hexagon and braid relations pass; independent KZ monodromy agrees.

### Milestone M4 — exceptional embedding — **complete at the exact RCFT level**

- add exceptional root systems;
- validate $G_2{}_1$, $F_4{}_1$, and $E_8{}_1$ data and branching;
- reproduce Fibonacci conformal-block dimensions.

**Go criterion:** two-term branching, modular intertwiners, and known finite branching all pass.

### Milestone M5 — Wakimoto primaries and screenings — **$A_1$ local stage complete; cohomology/blocks and $A_2$ open**

- complete $A_1$ currents and validate all three current Ward channels — **complete**;
- implement an $A_1$ highest-weight Fock vertex and first-kind screening integrand and validate charge/weight — **complete locally**;
- construct contour-screened $A_1$ blocks, null-state decoupling, and cohomological projection — **open**;
- derive and validate all $A_2$ current polynomials, non-simple-root currents, quantum corrections, and Serre relations — **open**;
- construct the $SU(6)_1$ branching fields needed to compare both children inside one random-feature parent — **open**.

**Go criterion:** exact affine charges/weights, KZ equations, and held-out blocks pass before any discovery claim uses neural correlators.

### Milestone M6 — bounded discovery scan — **complete for the declared catalogue**

- build the exact catalogue;
- recover known $A$ and $C$ level–rank pairs and the exceptional control blindly;
- run full and sectorial matching;
- inspect new candidates against the literature;
- reserve expensive stochastic dynamics for candidates surviving through fusion and modular gates.

**Go criterion:** known controls are recovered without hand-coded names and null scans have a measured false-positive rate.

## 11. Results log

This section is the default location for substantive implementation results. Each entry will state the code revision, parameter range, tolerances, data file, figures, passed gates, and failed gates.

### 2026-08-12 — design freeze

- Audited `Wakimoto_claude.py`: the general model samples only Cartan currents and stress-tensor sectors; the specialized $A_1$ class includes $E,H,F$ but not affine primaries or screenings.
- Chosen an exact-first architecture so stochastic observables have independently computed targets.
- Fixed the base interpretation: $SU(2)_3\leftrightarrow SU(3)_2$ is not a primary-by-primary bijection; simple-current/charge data and the $SU(6)_1$ parent are mandatory.
- No discovery result is claimed at this stage.

### 2026-08-13 — exact affine engine and regression suite

`level_rank.py` now computes integrable weights from comarks, conformal weights, finite Weyl dimensions, Kac–Peterson $S$, $T$, conjugation, quantum dimensions, simple currents, Verlinde fusion, and conformal-block dimensions. It generates low-rank Weyl groups explicitly, while using the known tiny pointed forms for $E_6{}_1$ and $E_7{}_1$ and the one-character form for $E_8{}_1$. Exceptional $E$ roots themselves are generated by reflection closure from the Cartan matrix.

The initial 13 exact regression tests passed. After adding the random-feature layer, the suite contains 15 tests: it additionally checks that the ideal-propagator Wick engine reproduces all ten $A_1$ Ward observables and that the independent finite-cutoff Bessel quadrature reproduces reference moments. Syntax compilation also passes.

### 2026-08-13 — $SU(2)_3\leftrightarrow SU(3)_2$ inside $SU(6)_1$

The two child central charges are $9/5$ and $16/5$, so their sum is the $SU(6)_1$ value $5$. The primary counts are four and six, confirming that the result is not a bijection of primary sets. The exact type-$A$ checks give:

| check | residual |
|---|---:|
| orbit fusion | $0$ |
| orbit quantum dimensions | $8.88\times10^{-16}$ |
| phase-corrected $S$ identity | $1.12\times10^{-15}$ |
| deliberately wrong phase sign | $5.26\times10^{-1}$ |
| $SU(6)_1$ branching $S$ intertwiner | $3.08\times10^{-15}$ |
| $SU(6)_1$ branching $T$ intertwiner | $4.04\times10^{-15}$ |
| integral branching grades | $6.66\times10^{-16}$ |

The affine branching matrix has shape $6\times24$ and exactly 12 nonzero multiplicity-one entries, two in each parent row. A useful implementation lesson was that restricting to Young diagrams in the finite $2\times3$ rectangle produces only nine branches and fails the $S$ intertwiner at order $10^{-1}$. Including all of Pauly's affine diagrams, including the double-rectangle representatives, restores the exact 12-term branching and machine-precision modular covariance. This is a substantive check of affine branching rather than a fitted central-charge equality.

The maximal closed non-Abelian subcategories are

```math
\{0,2\}\subset SU(2)_3,
\qquad
\{(0,0),(1,1)\}\subset SU(3)_2,
```

with $2\leftrightarrow(1,1)$ and $\tau^2=1+\tau$. They retain respectively $1/2$ and $1/3$ of the total squared quantum dimension. Their twists are conjugate: $h_2=2/5$ and $h_{(1,1)}=3/5$. The balancing residuals are $8.40\times10^{-16}$ and $4.99\times10^{-15}$. Repeated-$\tau$ sphere-block dimensions for $n=2,\ldots,10$ are

```math
1,1,2,3,5,8,13,21,34,
```

in both theories. For the independent four-fundamental $SU(2)_3$ KZ integration, the residue-to-weight residual is $1.30\times10^{-15}$ and the monodromy-eigenvalue residuals around $0$ and $1$ are $8.92\times10^{-14}$ and $4.21\times10^{-13}$.

![Exact SU(2)3–SU(3)2 validation](figures/level_rank/su2_3_su3_2_validation.jpg)

[Vector PDF](figures/level_rank/su2_3_su3_2_validation.pdf) · [JSON data](data/level_rank/validation_su2_3_su3_2.json) · [array data](data/level_rank/validation_su2_3_su3_2.npz)

### 2026-08-13 — $10^8$-feature $SU(2)_3$ dynamical validation

The production configuration used six separations $0.25\leq s\leq0.6$, a conjugate spectator at $y=-2$, spin $j=1$, $\Lambda_{\rm IR}=10^{-3}$, $\Lambda_{\rm UV}=10^3$, and $\epsilon=0.03$. Each of the $I_1,I_2,I_4$ radial moments received $10^8$ importance-stratified Fourier samples, organized as 100 independent batches of $10^6$; the total number of radial draws was $3\times10^8$. The retained `N=128` in the filename is relevant to the alternative finite-network estimators, but not to the projected estimator used here.

At the shortest separation, the measurements are:

| observable | measured | regulated target | jackknife error | maximum pull over six separations |
|---|---:|---:|---:|---:|
| $hh$ two-point | $0.92791444$ | $0.92791338$ | $1.83\times10^{-6}$ | $1.88$ |
| $ef$ two-point | $0.91026963$ | $0.91026898$ | $1.09\times10^{-6}$ | $1.94$ |
| $TT$ two-point | $0.80135413$ | $0.80134633$ | $4.39\times10^{-5}$ | $1.05$ |
| $h$ on $e$ Ward ratio | $0.84203139$ | $0.84210632$ | $1.04\times10^{-4}$ | $0.85$ |
| $h$ on $f$ Ward ratio | $0.94836618$ | $0.94843493$ | $6.28\times10^{-5}$ | $1.38$ |
| $e$ on $f$ Ward ratio | $0.83001841$ | $0.83001261$ | $5.15\times10^{-6}$ | $1.14$ |
| primary $h$ charge | $1.65947567$ | $1.65947564$ | $3.74\times10^{-7}$ | $0.66$ |
| primary $T$ weight | $0.31730248$ | $0.31730232$ | $2.87\times10^{-7}$ | $1.36$ |
| screening $h$ charge | $0.01322744$ | $0.01322823$ | $3.61\times10^{-6}$ | $0.83$ |
| screening $T$ weight | $0.76789011$ | $0.76789006$ | $1.86\times10^{-6}$ | $2.12$ |

All 60 real-part measurements lie within $2.12$ jackknife standard errors of the independently integrated finite-cutoff targets; the predeclared numerical gate was five. Imaginary residuals are consistent with zero. In the strict local OPE limit of the ideal, unregulated Wick engine, the same primary returns charge $2j=2$ and weight $j(j+1)/(k+2)=2/5$, while the screening returns charge zero and weight one. At the finite separation and spectator position used in the regression, the ideal coefficients include the known spectator geometry; the table additionally retains the Fourier regulator rather than pretending the continuum limit has already been reached.

![Random-feature SU(2)3 Ward validation](figures/level_rank/random_feature_su2_3_projected_N=128_features=1e+08.jpg)

[Vector PDF](figures/level_rank/random_feature_su2_3_projected_N=128_features=1e+08.pdf) · [JSON summary](data/level_rank/random_feature_su2_3_projected_N=128_features=1e+08.json) · [array data](data/level_rank/random_feature_su2_3_projected_N=128_features=1e+08.npz)

The cumulative prefixes of the same 100 batches show the actual sample-count behavior. The non-monotonic points are expected for randomized shifts; no curve has been smoothed or selectively dropped.

![Random-feature SU(2)3 convergence](figures/level_rank/random_feature_su2_3_projected_N=128_features=1e+08_convergence.jpg)

[Convergence vector PDF](figures/level_rank/random_feature_su2_3_projected_N=128_features=1e+08_convergence.pdf) · [convergence arrays](data/level_rank/random_feature_su2_3_projected_N=128_features=1e+08_convergence.npz)

This validates the local $SU(2)_3$ Wakimoto dynamics needed on one side of the base example. It does **not** complete a dynamical $SU(2)_3\leftrightarrow SU(3)_2$ comparison: no $A_2$ non-Cartan current set, $SU(3)_2$ screened primary, or $SU(6)_1$ branching field has yet been constructed in the random-feature layer.

### 2026-08-13 — $G_2{}_1\times F_4{}_1\subset E_8{}_1$

The code reproduces $h_{\omega_1}^{G_2}=2/5$, $h_{\omega_4}^{F_4}=3/5$, Fibonacci fusion on both sides, and the branching row

```math
B=(1,0,0,1).
```

The $S$ and $T$ intertwiner residuals are $5.17\times10^{-15}$ and $2.54\times10^{-15}$. Central-charge addition and the weight-one extension condition hold within $1.1\times10^{-14}$. The finite grade-one identity

```math
248=(14,1)\oplus(1,52)\oplus(7,26)
```

is reproduced exactly. Both sides give the same Fibonacci block dimensions listed above. This validates a non-simply-laced exceptional commutant with no type-$A$ center bookkeeping.

![G2–F4 exceptional validation](figures/level_rank/g2_1_f4_1_validation.jpg)

[Vector PDF](figures/level_rank/g2_1_f4_1_validation.pdf) · [JSON data](data/level_rank/validation_g2_1_f4_1.json) · [array data](data/level_rank/validation_g2_1_f4_1.npz)

### 2026-08-13 — blind sector recovery and $E_7{}_1$ branching

The sector search independently found that the even $SU(2)_7$ sector is orientation-reversed equivalent to all of $G_2{}_2$:

| $SU(2)_7$ | $G_2{}_2$ |
|---:|---:|
| $0$ | $(0,0)$ |
| $2$ | $(2,0)$ |
| $4$ | $(1,0)$ |
| $6$ | $(0,1)$ |

Using this map as the vacuum row, the modular $S$ equation uniquely infers the second non-negative integral row of the $E_7{}_1$ branching matrix. The final residuals are $4.03\times10^{-15}$ for $S$, $1.85\times10^{-14}$ for $T$, and $5.69\times10^{-15}$ for integer row inference. The child currents contribute $3+14=17$ grade-one states; the extension primaries contribute $81+35=116$, recovering $133$. The two grade-zero branches of the non-vacuum parent contribute $28+28=56$. This is a deliberately blind recovery control for the known conformal embedding $A_1{}_7\oplus G_2{}_2\subset E_7{}_1$, not a new duality.

![Blind SU(2)7–G2(2) recovery](figures/level_rank/su2_7_g2_2_validation.jpg)

[Vector PDF](figures/level_rank/su2_7_g2_2_validation.pdf) · [JSON data](data/level_rank/validation_su2_7_g2_2.json) · [array data](data/level_rank/validation_su2_7_g2_2.npz)

### 2026-08-13 — bounded duality search

The reproducible catalogue contains 47 validated theories:

- $A_1$ through level 8, $A_2$ through level 6, $A_3$ through level 4, and $A_4$ through level 3;
- $B_2,B_3,B_4$ and $C_2,C_3,C_4$ through level 3;
- $D_4$ through level 2, $G_2$ through level 4, and $F_4$ through level 2.

Fusion-closed subsets of two through six objects were matched with both orientations. The scan produced 472 raw isomorphisms, 461 after structural deduplication, and 26 matches with at least one non-invertible object. The high raw count is not evidence for hundreds of dualities: small Fibonacci and Ising subrings recur in many unrelated WZW categories.

All eight type-$A$ controls in range were recovered with zero fusion residual and modular-phase residuals at floating-point precision: $SU(2)_3/SU(3)_2$, $SU(2)_4/SU(4)_2$, $SU(2)_5/SU(5)_2$, $SU(3)_4/SU(4)_3$, $SU(3)_5/SU(5)_3$, plus the self-dual cases in range. Other top-ranked hits reduce to known structure: $B_2=C_2$ Lie-algebra isomorphism, level-one Ising categories, symplectic level–rank behavior, the $G_2{}_1/F_4{}_1$ pair, and the $SU(2)_7/G_2{}_2$ sector above.

The one-row $E_8{}_1$ modular-extension search found 21 multiplicity-free supports satisfying $bS=b$ and the $E_8$ $T$ phase. These include known controls such as $G_2{}_1\times F_4{}_1$, $SU(5)_1\times SU(5)_1$, triality-related $SO(8)_1\times SO(8)_1$ rows, and $SU(2)_4\times C_4{}_1$. This test is only a **necessary modular condition**. Some rows may fail finite branching, locality, fixed-point resolution, or OPE closure and therefore are not asserted to define extensions.

![Sectorial discovery map](figures/level_rank/sectorial_discovery_map.jpg)

[Vector PDF](figures/level_rank/sectorial_discovery_map.pdf) · [search summary](data/level_rank/discovery_summary.json) · [all sector matches](data/level_rank/sectorial_matches.json) · [theory catalogue](data/level_rank/theory_catalogue.json)

### Interpretation of the search

No new full level–rank duality is claimed. The scan did what a discovery pipeline must first do: it recovered known full/orbit relations, known exceptional commutants, and meaningful proper subsectors without being fed the partner names. It also showed why fusion alone is insufficient—ubiquitous two-object subcategories generate many exact but low-information matches.

The next research-quality discriminator is locality/dynamics. A candidate should advance only after a sparse branching row passes finite-dimensional branching and modular intertwiners, then after its $F,R$ or KZ data agree, and finally after independently constructed screened correlators pass held-out channel and continuum checks. The $A_1$ random-feature layer now passes full-current and local primary/screening Ward tests, but no candidate—including the base $SU(2)_3/SU(3)_2$ pair—has yet passed a two-sided contour-screened block comparison.

### What the current implementation does not prove

- It constructs complete non-Cartan currents only for $A_1$, not for $A_2$ or the exceptional algebras.
- It validates a local Fock vertex and screening integrand, but not BRST/Felder screening cohomology; no free-field Fock-space state is therefore identified numerically with an integrable WZW module.
- It does not evaluate contour-screened random-feature blocks or their cutoff/regulator continuum limit.
- The projected estimator validates the angular- and Wick-integrated infinite-width Fourier ensemble, not a single finite-width neural network realization.
- It does not place the two child current algebras inside a shared random-feature realization of the parent, so stochastic mutual-commutant regularity and the operator identity $T_{\rm parent}=T_{\rm child,1}+T_{\rm child,2}$ remain untested.
- It does not resolve all simple-current fixed points, global forms, spin structures, or full left–right modular invariants.
- The $F,R$ matrices use a standard Fibonacci gauge and are cross-checked against WZW twists and braid relations; they are not yet extracted independently from the random features.

These are proof boundaries, not hidden failures. Consequently, the exact code certifies rational chiral and conformal-embedding data, and the new random-feature code certifies the local $A_1$ Ward layer. A future NN result must still pass the remaining M5 and G8 gates before it can support a genuinely new dynamical duality claim.

## 12. Physical interpretation

The practical payoff is not another verification of a central-charge identity. Passing the branching and modular tests demonstrates that two different current algebras organize the same parent Hilbert space into reciprocal multiplicity spaces. Passing the braid/block tests demonstrates that the relation controls non-local exchange and sewing data, which is the information relevant to anyons, Chern–Simons line operators, boundary spectra, and topological quantum computation.

Sectorial matches can also be physically meaningful. The Fibonacci subcategories of $SU(2)_3$ and $SU(3)_2$, for example, retain the non-Abelian fusion and braid data responsible for universal topological computation even though the full WZW primary sets differ. Conversely, a match of $c$, a few $h$ values, or low-point scalar correlators alone has no such implication.

For new embeddings, a numerically inferred commutant would suggest an extended chiral algebra and a new organization of conformal blocks. In three dimensions it would suggest a relation between selected line-operator sectors of Chern–Simons theories; in condensed-matter language it could expose shared anyon sectors or alternative edge descriptions. Global form, spin structure, and Abelian quotient data must be restored before translating a chiral match into a full physical duality.

## 13. Primary references used by the implementation

1. V. G. Kac and D. H. Peterson, “Infinite-Dimensional Lie Algebras, Theta Functions and Modular Forms,” *Advances in Mathematics* **53** (1984) 125–264. [DOI](https://doi.org/10.1016/0001-8708(84)90032-X).
2. S. G. Naculich and H. J. Schnitzer, “Duality Between $SU(N)_k$ and $SU(k)_N$ WZW Models,” *Nuclear Physics B* **347** (1990) 687–742. [DOI](https://doi.org/10.1016/0550-3213(90)90380-V).
3. E. J. Mlawer, S. G. Naculich, H. A. Riggs, and H. J. Schnitzer, “Group-Level Duality of WZW Fusion Coefficients and Chern–Simons Link Observables,” *Nuclear Physics B* **352** (1991) 863–896. [DOI](https://doi.org/10.1016/0550-3213(91)90110-J).
4. T. Nakanishi and A. Tsuchiya, “Level-Rank Duality of WZW Models in Conformal Field Theory,” *Communications in Mathematical Physics* **144** (1992) 351–372. [DOI](https://doi.org/10.1007/BF02101097).
5. J. Fuchs and C. Schweigert, “Level-Rank Duality of WZW Theories and Isomorphisms of $N=2$ Coset Models,” *Annals of Physics* **234** (1994) 102–140. [arXiv](https://arxiv.org/abs/hep-th/9307107); [DOI](https://doi.org/10.1006/aphy.1994.1075).
6. C. Pauly, “Strange Duality Revisited,” *Mathematical Research Letters* **21** (2014) 1353–1366. [arXiv](https://arxiv.org/abs/1204.1186).
7. S. Mukhopadhyay, “Strange Duality of Verlinde Spaces for $G_2$ and $F_4$,” *Mathematische Zeitschrift* **285** (2017) 987–1007. [arXiv](https://arxiv.org/abs/1504.03757); [DOI](https://doi.org/10.1007/s00209-016-1736-4).
8. J. D. Carey, “Branching Rule Decomposition of the Level-1 $E_8^{(1)}$-Module with Respect to the Irregular Subalgebra $F_4^{(1)}\oplus G_2^{(1)}$,” *Ramanujan Journal* **63** (2024) 1149–1182. [arXiv](https://arxiv.org/abs/2206.00163); [DOI](https://doi.org/10.1007/s11139-023-00774-4).
9. J. de Boer and L. Fehér, “Wakimoto Realizations of Current Algebras: An Explicit Construction,” *Communications in Mathematical Physics* **189** (1997) 759–793. [arXiv](https://arxiv.org/abs/hep-th/9611083); [DOI](https://doi.org/10.1007/s002200050228).
10. J. L. Petersen, J. Rasmussen, and M. Yu, “Free Field Realizations of 2D Current Algebras, Screening Currents and Primary Fields,” *Nuclear Physics B* **502** (1997) 649–670. [arXiv](https://arxiv.org/abs/hep-th/9704052); [DOI](https://doi.org/10.1016/S0550-3213(97)00394-5).
11. H. J. Schnitzer, “Level-Rank Duality for a Universal Topological Quantum Computer,” [arXiv:1811.11861](https://arxiv.org/abs/1811.11861) (2018).
12. A. N. Schellekens and N. P. Warner, “Conformal Subalgebras of Kac-Moody Algebras,” *Physical Review D* **34** (1986) 3092–3096. [DOI](https://doi.org/10.1103/PhysRevD.34.3092).
13. E. Walter, K. M. Stadler, S.-S. B. Lee, Y. Wang, G. Kotliar, A. Weichselbaum, and J. von Delft, “Uncovering Non-Fermi-Liquid Behavior in Hund Metals: Conformal Field Theory Analysis of an $SU(2)\times SU(3)$ Spin-Orbital Kondo Model,” *Physical Review X* **10** (2020) 031052. Its supplemental material tabulates the $SU(2)_3$ and $SU(3)_2$ fusion rules used as an external cross-check. [arXiv](https://arxiv.org/abs/1908.04362); [DOI](https://doi.org/10.1103/PhysRevX.10.031052).
14. S. G. Naculich and B. H. Ripman, “Level-Rank Duality of Untwisted and Twisted D-Branes of the $so(N)_K$ WZW Model,” *Nuclear Physics B* **787** (2007) 135–151. This is a direct precedent for a duality restricted to specified brane sectors and their open-string spectra. [arXiv](https://arxiv.org/abs/0706.1957); [DOI](https://doi.org/10.1016/j.nuclphysb.2007.07.011).
