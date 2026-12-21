# Level–rank duality in WZW models: mechanism, scope, limits, and numerical opportunities

*Literature review and project-facing research note. Online sources were checked on 12 August 2026. The references below link to journal records, DOI records, or arXiv pages for real papers; no reference is included solely from a secondary citation.*

## Executive summary

Level–rank duality is **not**, in general, an isomorphism

```math
\widehat{\mathfrak g}_{k}\cong \widehat{\mathfrak g'}_{k'}
```

and it does not exchange the two current algebras as symmetry algebras of one and the same theory. Its cleanest mechanism is a **conformal embedding/commutant pair** inside a larger chiral theory. For the standard unitary series,

```math
\widehat{\mathfrak{su}}(N)_{k}\oplus
\widehat{\mathfrak{su}}(k)_{N}
\subset
\widehat{\mathfrak{su}}(Nk)_{1},
\tag{1}
```

with a minor but important $\widehat{\mathfrak u}(1)$/finite-quotient refinement in the free-complex-fermion $\widehat{\mathfrak u}(Nk)_1$ formulation. The two subalgebras commute and, after the appropriate extension/quotient, are mutual commutants. Decomposing a module of the parent algebra produces paired modules of the two smaller algebras. This pairing relates Young diagrams, conformal blocks, modular data, fusion multiplicities, braid matrices, and selected correlators. It usually does **not** identify the local currents, stress tensors, central charges, all primary fields one by one, or the two standalone full CFTs.

This distinction matters for the present code. Measuring the level and Sugawara central charge, and verifying a sum rule such as

```math
c[\mathfrak{su}(N)_k]+c[\mathfrak{su}(k)_N]=Nk-1
=c[\mathfrak{su}(Nk)_1],
\tag{2}
```

is a valuable test of the ingredients of (1), but it is **not yet a numerical confirmation of level–rank duality**. Equation (2) is an algebraic identity once the Sugawara formula has been recovered. The next decisive targets are representation-resolved characters/spectra, branching functions, modular $S,T$ data, fusion coefficients, and conformal blocks.

There is direct precedent for relaxing “duality” to a subset. Orthogonal WZW boundary theories have explicitly named **partial level–rank dualities**: only specified tensor or spinor branes participate, while their corresponding open-string spectra agree. More generally, the mathematical rank–level literature often proves pairings only for admissible labels and particular spaces of conformal blocks. A numerical search for sectorial or observable-level dualities is therefore well motivated, provided the matched data and the closure of the matched sector are stated precisely.

Finally, a stock of free bosons plus $\beta\gamma$ systems does not automatically define an arbitrary WZW model or arbitrary CFT. Wakimoto fields give a free-field **realization of an affine vertex algebra or its modules**. The physical WZW theory also requires the correct currents (including quantum normal-ordering terms), screening charges/BRST resolutions, integrable representations at allowed levels, left–right pairing, modular invariant, global form of the group, and locality. The present general-algebra implementation measures only Cartan-current two-point functions and stress-tensor sectors; it does not yet implement the full current algebra, screenings, primary spectrum, or full CFT.

## 1. What the affine algebra is doing

For a compact simple Lie algebra $\mathfrak g$, the holomorphic currents of the WZW model obey

```math
J^a(z)J^b(w)\sim
\frac{k\,\kappa^{ab}}{(z-w)^2}
+\frac{i f^{ab}{}_{c}J^c(w)}{z-w},
\tag{3}
```

or, in modes,

```math
[J^a_m,J^b_n]
=i f^{ab}{}_{c}J^c_{m+n}
+k\,m\,\kappa^{ab}\delta_{m+n,0}.
\tag{4}
```

The antiholomorphic currents furnish another copy. For the standard WZW fixed point, these are conserved chiral currents and hence generate an affine chiral symmetry in the CFT sense. The Sugawara tensor is

```math
T(z)=\frac{1}{2(k+h^\vee)}\,\kappa_{ab}:J^aJ^b:(z),
\qquad
c(\mathfrak g_k)=\frac{k\,\dim\mathfrak g}{k+h^\vee}.
\tag{5}
```

The wording “the WZW model does not exhibit the full Kac–Moody algebra as a symmetry” needs a careful qualification. If *symmetry* means a finite-dimensional group of transformations of classical fields, the affine algebra is not such an ordinary global group; only its zero modes reproduce the finite Lie algebra. If *symmetry* means a chiral algebra acting on the Hilbert space and imposing Ward identities, then the affine Kac–Moody algebra **is** an exact symmetry of the WZW CFT. Its nonzero modes take a state/operator to affine descendants, while affine primaries label the modules:

```math
\mathcal H_{\text{full}}
=\bigoplus_{\lambda,\bar\lambda}
M_{\lambda\bar\lambda}\,
\mathcal H^{(k)}_{\lambda}\otimes
\overline{\mathcal H^{(k)}_{\bar\lambda}}.
\tag{6}
```

Thus “operators are organized into Kac–Moody representations” and “the Kac–Moody algebra is a chiral symmetry” are complementary statements, not alternatives. What level–rank duality does **not** do is identify the generators $J^a_n$ of one affine algebra with those of the other.

The distinction between chiral data and a full local CFT is also essential. The pair $(\mathfrak g,k)$ fixes a chiral WZW vertex algebra and its integrable modules, but a full theory additionally chooses the left–right multiplicity matrix $M$, which must satisfy modular and locality constraints. The global form $G$ versus $G/Z$, discrete torsion, and allowed levels can change this completion even when the local Lie algebra is the same; see Gaberdiel’s analysis of WZW models for general simple groups [R13].

## 2. The mechanism: mutual commutants and branching

### 2.1 The unitary prototype

Take $Nk$ complex chiral fermions $\psi_{i\alpha}$, with $i=1,\ldots,N$ and $\alpha=1,\ldots,k$. Bilinears acting on the two indices generate commuting current algebras:

```math
J^{a}_{N}=:\!\psi^\dagger(t^a\otimes \mathbf 1_k)\psi\!:
\quad\Longrightarrow\quad \widehat{\mathfrak{su}}(N)_k,
```

```math
J^{A}_{k}=:\!\psi^\dagger(\mathbf 1_N\otimes T^A)\psi\!:
\quad\Longrightarrow\quad \widehat{\mathfrak{su}}(k)_N.
\tag{7}
```

The embedding index produces the exchanged levels. Their Sugawara tensors add to that of the neutral parent,

```math
T_{\mathfrak{su}(N)_k}+T_{\mathfrak{su}(k)_N}
=T_{\mathfrak{su}(Nk)_1},
\tag{8}
```

equivalently to (2), because

```math
\frac{k(N^2-1)}{N+k}
+\frac{N(k^2-1)}{N+k}=Nk-1.
\tag{9}
```

Inside the full complex-fermion algebra one should retain the charge sector:

```math
\widehat{\mathfrak{su}}(N)_k\oplus
\widehat{\mathfrak{su}}(k)_N\oplus
\widehat{\mathfrak u}(1)_{Nk}
\subset \widehat{\mathfrak u}(Nk)_1,
\tag{10}
```

with correlated center identifications. Suppressing this bookkeeping is harmless for (9) but not for a claimed equivalence of full theories or modular tensor categories. The same warning applies to $SU$, $PSU$, $U$, $SO$, $Spin$, and spin versus non-spin Chern–Simons theories.

### 2.2 Why a duality follows

A parent module branches schematically as

```math
\mathcal H^{\rm parent}_{\Lambda}
\cong \bigoplus_{\lambda\in\mathcal I_\Lambda}
\mathcal H^{\mathfrak{su}(N)_k}_{\lambda}
\otimes
\mathcal H^{\mathfrak{su}(k)_N}_{\tau(\lambda)},
\tag{11}
```

where $\tau$ is essentially Young-diagram transposition, supplemented by simple-current/center operations and charge selection rules. Integrable $\widehat{\mathfrak{su}}(N)_k$ weights correspond to diagrams fitting in an $(N-1)\times k$ rectangle. Transposition exchanges the row and column bounds and produces an $\widehat{\mathfrak{su}}(k)_N$ label after the appropriate identification of full columns/simple-current orbits.

Equation (11), rather than equality of current algebras, is the heart of the mechanism. The two factors are simultaneous labels for the same states in the parent theory. Each algebra is the other’s commutant in the relevant extension: acting with one preserves the multiplicity space carrying the other. The reciprocal decompositions induce pairings of conformal blocks. Naculich and Schnitzer derived the $SU$ correspondence using constrained fermions [R2]; Nakanishi and Tsuchiya formulated it through conformal embeddings and conformal blocks on the sphere [R5]; Pauly extended the $\mathfrak{sl}$ conformal-block result to higher genus by sewing [R11].

This is also why the commutant/coset statement

```math
\operatorname{Com}\!\left(
\widehat{\mathfrak{su}}(k)_N,
\widehat{\mathfrak{su}}(Nk)_1^{\,\mathrm{ext}}
\right)
\cong \widehat{\mathfrak{su}}(N)_k
\tag{12}
```

is more accurate than the bare assertion $\widehat{\mathfrak{su}}(N)_k\simeq\widehat{\mathfrak{su}}(k)_N$. Here “ext” reminds us that the needed charge/center extension must be specified. One member is recovered as a commutant of the other in a parent; the two members are not the same chiral CFT.

### 2.3 What is actually mapped

Depending on the family and global conventions, the established relations include:

- integrable weights or simple-current/cominimal orbits, often by tableau transposition;
- quantum dimensions and modular $S$-matrix entries, up to phases, complex conjugation, and orbit factors;
- conformal weights modulo integers, again with label-dependent phases;
- fusion multiplicities through the Verlinde formula;
- braid matrices and selected chiral conformal blocks;
- Chern–Simons Wilson-line/link observables and, with careful counterterms/global forms, 3d TQFTs;
- selected boundary states, open-string spectra, and D-brane charges.

For example, a typical modular relation has the schematic form

```math
S^{(N,k)}_{\lambda\mu}
=\mathrm{phase}(\lambda,\mu)\,
\bigl(S^{(k,N)}_{\tau(\lambda)\tau(\mu)}\bigr)^*,
\tag{13}
```

and hence

```math
N^{(N,k)}_{\lambda\mu}{}^{\nu}
=N^{(k,N)}_{\tau(\lambda)\tau(\mu)}{}^{\tau(\nu)}
\tag{14}
```

only after the applicable orbit/selection-rule qualifications. The foundational classical-family analysis is in [R3, R4].

## 3. Scope and limits

### 3.1 Classical series

The traditional families are

```math
\widehat{\mathfrak{su}}(N)_k
\longleftrightarrow
\widehat{\mathfrak{su}}(k)_N,
\tag{15}
```

```math
\widehat{\mathfrak{so}}(N)_K
\longleftrightarrow
\widehat{\mathfrak{so}}(K)_N,
\qquad
\widehat{\mathfrak{sp}}(n)_k
\longleftrightarrow
\widehat{\mathfrak{sp}}(k)_n,
\tag{16}
```

where $\mathfrak{sp}(n)$ here means the compact algebra with defining representation of dimension $2n$. The corresponding central-charge identities are

```math
c[\mathfrak{so}(N)_K]+c[\mathfrak{so}(K)_N]=\frac{NK}{2},
\tag{17}
```

```math
c[\mathfrak{sp}(n)_k]+c[\mathfrak{sp}(k)_n]=2nk.
\tag{18}
```

For $B$ and $D$, tensor/spinor sectors, even/odd rank and level, diagram automorphisms, fixed points, and global forms make the map substantially less uniform than (15). Fuchs and Schweigert emphasize that these WZW dualities are not isomorphisms of the WZW theories and that in $B,D$ cases simple-current orbits, rather than individual primaries, are mapped [R8]. Mukhopadhyay’s proof for odd orthogonal conformal blocks likewise applies to specified admissible labels on the pointed sphere [R12].

### 3.2 Non-simply-laced and exceptional algebras

Non-simply-laced algebras are **not excluded**. The symplectic $C_n$ series is a standard level–rank family, and odd orthogonal $B_n$ cases have established, qualified rank–level results. What fails is the idea that every Dynkin type admits a naive operation “exchange rank and level inside the same family.” Rank is discrete Dynkin data, while the level is an integer multiplying the invariant form; a dual partner exists because of a particular embedding/commutant, not because the two parameters are intrinsically symmetric.

Exceptional examples replace an infinite rank-exchange formula by sporadic conformal embeddings. A central example is

```math
(\widehat{G}_2)_1\oplus(\widehat{F}_4)_1
\subset (\widehat{E}_8)_1,
\qquad
\frac{14}{5}+\frac{26}{5}=8.
\tag{19}
```

The vacuum character branches as

```math
\chi^{E_8{}_1}_{\mathbf 1}
=\chi^{G_2{}_1}_{\mathbf 1}\chi^{F_4{}_1}_{\mathbf 1}
+\chi^{G_2{}_1}_{\mathbf 7}\chi^{F_4{}_1}_{\mathbf{26}}.
\tag{20}
```

The two nontrivial sectors have $h_{\mathbf7}=2/5$ and $h_{\mathbf{26}}=3/5$, so their product can extend the algebra at integer weight. Exceptional conformal embeddings have been used to obtain strange-duality maps for level-one Verlinde spaces [R14] and 3d TQFT dualities [R15]. This is an especially attractive direction for the present code because it already contains root data for $G_2$ and $F_4$, but it currently tests neither the paired characters (20) nor their OPE/extension.

### 3.3 Hard limits: why this is not equality of full WZW models

Several quick checks disprove a literal full-CFT identification in general:

1. **Central charges differ.** Usually $c(\mathfrak g_k)\neq c(\mathfrak g'_{k'})$; they add to a parent value. A unitary full-CFT isomorphism would require equal $c$.
2. **The current spaces differ.** There are $\dim\mathfrak g$ weight-one currents on one side and $\dim\mathfrak g'$ on the other.
3. **Labels need quotients.** The clean bijection is frequently between simple-current orbits or selected tensor sectors, not every primary.
4. **Conformal weights are often related only modulo $\mathbb Z$** and modular matrices only up to phases/conjugation.
5. **A chiral correspondence does not choose a bulk modular invariant.** Two theories with related chiral data can have different left–right completions.
6. **Global data matter.** Quotients by centers, spin structure, one-form symmetries, discrete theta terms, and gravitational counterterms are indispensable in 3d formulations; [R16] is a modern careful treatment.

Therefore the phrase “level–rank duality of WZW models” denotes a family of precise relations whose strength depends on context. At one end is a pairing of selected conformal blocks; at the other, after extensions/quotients and global data are supplied, it can yield an equivalence of cosets or TQFTs. It is not a blanket isomorphism of the two unextended WZW CFTs.

## 4. Partial, sectorial, and observable-level duality

Yes: the relaxed notion proposed for this project has clear precedents.

- In $\widehat{\mathfrak{so}}(N)_K$ boundary WZW models, Naculich and Ripman explicitly describe the duality as **partial**. Only equivalence classes of untwisted tensor D-branes generally map; for $\widehat{\mathfrak{so}}(2n)_{2k}$, only specified spinor $\varepsilon$-twisted branes map. The associated open-string spectra are isomorphic, while no simple relation was found for all charges [R10].
- In $B,D$ bulk data, maps may be naturally defined on simple-current orbits rather than individual primaries [R8].
- Rank–level theorems for conformal blocks are commonly stated for admissible tuples/labels and sometimes a fixed genus, rather than as equivalences of every observable [R5, R11, R12].
- Boundary dualities, coset equivalences, and TQFT dualities preserve different packages of data. They should not be conflated.

A useful hierarchy for numerical claims is:

| Claim | Minimum evidence |
|---|---|
| coincident scalar datum | one invariant, e.g. $c$ or a quantum dimension |
| spectral correspondence | label map plus degeneracies and $h,\bar h$ on a stated sector |
| fusion-subring correspondence | sector closed under fusion and matched $N_{ij}{}^k$ |
| conformal-block duality | matched block dimensions, monodromy/braiding, and sewing channel |
| chiral-algebra extension/commutant | branching functions plus stress-tensor equality and OPE closure |
| full CFT equivalence | spectrum, modular invariant, OPE coefficients/crossing, and global data |

For discovery, one may define a **sectorial duality** between $\mathcal T$ and $\mathcal T'$ as subsets $S,S'$ with a bijection $\tau:S\to S'$ that preserves a declared observable set. The strongest useful version requires closure:

```math
i,j\in S,\;N_{ij}{}^k\neq0\quad\Rightarrow\quad k\in S,
\tag{21}
```

and

```math
h_i-h'_{\tau(i)}\in\mathbb Z,
\qquad
N_{ij}{}^k=N'_{\tau(i)\tau(j)}{}^{\tau(k)},
\tag{22}
```

with compatible braiding/OPE data. If (21) fails, the honest term is an **observable coincidence** or **truncated spectral correspondence**, not a duality of a subsector.

## 5. What can be engineered with Wakimoto fields?

### 5.1 What the construction guarantees

For the standard Borel Wakimoto realization of a simple $\mathfrak g$, one uses

```math
r=\operatorname{rank}\mathfrak g
\quad\text{free bosons},\qquad
|\Delta_+|
\quad\beta_\alpha\gamma^\alpha\text{ pairs}.
\tag{23}
```

The free fields have OPEs of the form

```math
\phi^i(z)\phi^j(w)\sim-\delta^{ij}\log(z-w),
\qquad
\beta_\alpha(z)\gamma^\beta(w)
\sim\frac{\delta_\alpha{}^\beta}{z-w}.
\tag{24}
```

Polynomial/exponential composites can be chosen so that their OPEs realize $\widehat{\mathfrak g}_k$. The stress tensor is schematically

```math
T=-\frac12:\!\partial\boldsymbol\phi\cdot\partial\boldsymbol\phi\!:
+(\mathbf Q,\partial^2\boldsymbol\phi)
+\sum_{\alpha>0}:\!\beta_\alpha\partial\gamma^\alpha\!:
\tag{25}
```

and gives (5) for the appropriate background charge. Feigin and Frenkel constructed Wakimoto-module resolutions [R17, R18]. De Boer and Fehér gave an explicit generalized construction for each parabolic subalgebra of a simple Lie algebra, including the required quantum normal-ordering correction and screenings [R19]. Petersen, Rasmussen, and Yu gave universal current, screening, and primary-field formulae for simple affine algebras [R20].

Thus, in principle, the free-field technology covers all finite-dimensional simple Lie algebras, including non-simply-laced and exceptional types, as **affine current-algebra realizations**. Twisted affine algebras, superalgebras, noncompact real forms, and critical/admissible levels require separate constructions and can have nonunitary or logarithmic subtleties.

### 5.2 Why arbitrary field counts are not arbitrary theories

Choosing arbitrary numbers $(n_\phi,n_{\beta\gamma})$ fixes only a large free-field ambient vertex algebra. It does not select a root system, Cartan matrix, invariant form, level, or local operator algebra. Even the central charge

```math
c_{\rm free}=n_\phi+2n_{\beta\gamma}-12\,\mathbf Q^2
\tag{26}
```

is far from a theory identifier: infinitely many inequivalent CFTs share $c$.

To obtain a particular WZW theory one still needs:

1. **All currents and their OPE closure.** Cartan currents alone do not determine the raising/lowering-current OPEs or Serre relations. Quantum correction terms are essential [R19].
2. **The physical modules.** A Wakimoto Fock module is generally reducible and larger than an irreducible integrable WZW module. Screening complexes/BRST cohomology remove null and unphysical states [R17, R18].
3. **Primary fields and charge neutrality.** Nontrivial correlators require vertex operators and integrated screening currents; screening Ward identities produce the WZNW integral formulae [R21].
4. **Allowed level and unitarity.** For compact unitary WZW models, $k$ is a nonnegative integer (with stronger divisibility conditions for some non-simply-connected targets). Generic or critical levels describe different representation categories.
5. **A bulk completion.** One must choose left/right sectors, a modular invariant $M$, and enforce locality and crossing.
6. **Global target data.** The local affine OPE cannot distinguish all global forms and discrete choices [R13].

The concise answer is therefore:

> Bosons and $\beta\gamma$ pairs can provide a flexible ambient free-field realization of many affine vertex algebras and modules, but they cannot by field count alone engineer an arbitrary WZW model, and still less an arbitrary 2d CFT. The algebraic currents, screenings/cohomology, spectrum, modular invariant, and global data are part of the definition.

### 5.3 Audit of this repository’s present implementation

`WakimotoModel` currently constructs root data for $A,B,C,D,G_2,F_4$, samples $r$ bosons and one ghost pair per positive root, and measures:

- the Cartan-current two-point matrix;
- the boson, ghost, and background-charge parts of $\langle TT\rangle$;
- a reconstructed Sugawara central charge and level.

It does **not** currently construct the general $E_\alpha,F_\alpha$ currents, check every current OPE and the Serre relations, implement primary vertex operators, insert screenings, take BRST cohomology, enumerate integrable modules, compute characters/modular matrices/fusion, or choose a full modular invariant. Consequently:

- “generalized free-field stress tensor with the expected $c$” is supported;
- “Cartan sector consistent with $\widehat{\mathfrak g}_k$” is supported;
- “realizes the full WZW model for any simple $\mathfrak g$” is not yet demonstrated;
- “numerically confirms level–rank duality” is too strong for the present $c$-sum and level tests.

The existing results should presently be described as **numerical checks of Wakimoto/Sugawara data and central-charge identities associated with classical conformal embeddings**.

## 6. Weak points in the literature and opportunities for NN–WZW

The mature literature is strongest on exact rational data once the correct conformal embedding or dual pair is known. The opening for this project is not to re-measure closed-form central charges, but to become a **numerical discovery engine for candidate commutants and sectorial correspondences**.

### 6.1 Weak points/gaps

1. **Discovery is embedding-led.** Classical dualities were found from free-fermion realizations, conformal embeddings, tableau combinatorics, or quantum groups. There is no broadly used numerical search over pairs $(\mathfrak g,k),(\mathfrak g',k')$ based on correlator fingerprints.
2. **Exceptional and non-simply-laced data are sparse and low-level.** Sporadic embeddings are known, but systematic higher-level partner searches—especially mixing $B,C,F_4,G_2$, twisted algebras, or nontrivial cosets—are much less uniform than type $A$.
3. **Partial duality lacks a universal taxonomy.** Literature gives powerful examples (admissible conformal blocks, simple-current orbits, boundary sectors), but “which maximal fusion-closed subcategory or operator subset is shared?” is not usually posed as an algorithmic inference problem.
4. **Most checks use protected algebraic data.** Fusion and modular data can coincide while OPE coefficients, bulk modular invariants, or global forms differ. Numerically comparing actual multi-point functions could separate these possibilities.
5. **Free-field realizations are exact but operationally difficult.** Screening integrals, BRST resolutions, fixed-point resolution, and non-simply-laced normalizations become cumbersome. A stochastic implementation could test low-lying blocks without deriving every closed form, but only after screening and primary sectors are implemented.
6. **Finite-cutoff/finite-width errors can mimic structure.** Approximate equality of a few correlators is cheap. Discovery requires out-of-sample checks in position/cross-ratio, width/cutoff extrapolation, and algebraic closure tests.

These are practical weak points rather than claims that the exact representation-theoretic theorems are incomplete.

### 6.2 High-value search targets

#### A. Reproduce a nontrivial known benchmark

The best first benchmark is not another $c$-sum. Implement enough primary/screening machinery to test either:

```math
\mathfrak{su}(2)_3\ \leftrightarrow\ \mathfrak{su}(3)_2
\tag{27}
```

at the level of paired characters/fusion or four-point blocks, or the exceptional branching (20). Success would validate that the numerical ensemble sees module content rather than only free-field multiplicities.

#### B. Exceptional commutant search

Add $E_6,E_7,E_8$ root systems and scan known level-one embeddings as controls. For $G_2{}_1\times F_4{}_1\subset E_8{}_1$, test:

- $c$-sum and stress-tensor equality;
- the two branching sectors in (20), including degeneracies;
- the Fibonacci fusion rule $x\times x=1+x$ on both sides;
- mixed correlators/OPE closure of the extension field $(\mathbf7,\mathbf{26})$.

This is simultaneously non-simply-laced, exceptional, small enough to compute, and much stronger than current tests.

#### C. Sectorial-duality mining

For each candidate pair, construct a low-lying fingerprint for every accessible primary/module,

```math
F_i=(h_i,\bar h_i,d_i,S_{0i}/S_{00},
\{N_{ij}{}^k\}_{j,k\in S},
\text{sampled block/OPE data}).
\tag{28}
```

Use bipartite matching to propose $\tau$, then enlarge the matched set while enforcing fusion closure (21). Penalize unmatched sectors rather than hiding them. This directly searches for the relaxed notion requested here.

#### D. Commutant/coset inference

Given a parent $\mathcal A$ and a simulated subalgebra $\mathcal B$, search for fields with regular OPE with $\mathcal B$. Their algebra is a candidate commutant $\mathcal C$. Necessary checks are

```math
c_\mathcal A=c_\mathcal B+c_\mathcal C,
\qquad
T_\mathcal A=T_\mathcal B+T_\mathcal C,
\qquad
J_\mathcal B(z)\,\mathcal O_\mathcal C(w)\ \text{regular}.
\tag{29}
```

This reverses the historical logic: instead of inputting a known dual pair, infer a low-dimensional commutant from correlators.

#### E. Folded/twisted and Langlands-adjacent tests

Non-simply-laced algebras arise from diagram foldings and have long/short-root asymmetry. Once full currents and screenings exist, scan correspondences between folded/twisted sectors rather than assuming $B_n\leftrightarrow C_n$ at the same level. Keep this conceptually separate from Feigin–Frenkel/Langlands duality of $W$-algebras, which relates dual root data and reciprocally shifted levels and is not ordinary WZW level–rank duality.

#### F. Boundary/open-sector dualities

The strongest explicit precedent for partial duality lives in D-brane/open-string spectra [R10]. If boundary states are eventually accessible, reproduce an orthogonal tensor-sector map, then ask whether the NN approximation reveals larger or approximate matched sectors at finite level.

### 6.3 A falsifiable discovery protocol

A candidate should advance through the following gates:

1. **Cheap invariants:** $c$, number of low-lying sectors, conformal weights modulo integers, quantum dimensions.
2. **Representation map:** explicit labels/orbits and a one-to-one map, with unmatched labels reported.
3. **Closure:** fusion closure and matched fusion coefficients.
4. **Dynamics:** three-point/OPE coefficients or four-point conformal blocks in more than one channel.
5. **Modular/global completion:** $S,T$, modular invariant, center/orbifold/spin data.
6. **Continuum control:** convergence in network width, momentum cutoffs and regulator; held-out positions and cross-ratios.

A useful loss for exploration is

```math
\mathcal L(\tau,S)=
w_h\sum_{i\in S}d_{\mathbb R/\mathbb Z}(h_i,h'_{\tau(i)})^2
+w_N\sum_{i,j,k\in S}
\left|N_{ij}{}^k-N'_{\tau(i)\tau(j)}{}^{\tau(k)}\right|^2
+w_C\,\mathcal L_{\rm blocks}
+w_U\,|S^c|,
\tag{30}
```

where $w_U$ makes the amount of discarded spectrum explicit. A low value generates a conjecture; it does not prove a duality.

## 7. Recommended interpretation and next research milestone

The current code already has a useful calibration layer: it can recover current normalization, affine level, stress-tensor sectors, and Sugawara $c$ from random-feature ensembles. The next milestone should be to cross the line from **vacuum/current data** to **module-resolved data**.

The minimum scientifically decisive extension is:

1. implement the full Wakimoto currents for one tractable family (start with $A_1$, then $A_2$);
2. implement primary vertex operators and screening insertions;
3. measure low-point conformal blocks and extract braiding/fusion fingerprints;
4. reproduce one known level–rank map beyond central charge;
5. only then scan unknown pairs and partial sectors.

The exceptional $G_2{}_1$–$F_4{}_1$ pair is the best medium-term target. It directly answers the non-simply-laced question, has only two integrable sectors on each side, supplies a sharp character identity and fusion rule, and is already partially supported by the repository’s root-system machinery.

## References

**Foundations and WZW structure**

- **[R1]** V. G. Knizhnik and A. B. Zamolodchikov, “Current Algebra and Wess–Zumino Model in Two Dimensions,” *Nuclear Physics B* **247** (1984) 83–103. [DOI: 10.1016/0550-3213(84)90374-2](https://doi.org/10.1016/0550-3213(84)90374-2).
- **[R2]** S. G. Naculich and H. J. Schnitzer, “Duality Between $SU(N)_k$ and $SU(k)_N$ WZW Models,” *Nuclear Physics B* **347** (1990) 687–742. [DOI: 10.1016/0550-3213(90)90380-V](https://doi.org/10.1016/0550-3213(90)90380-V).
- **[R3]** S. G. Naculich, H. A. Riggs, and H. J. Schnitzer, “Group-Level Duality in WZW Models and Chern–Simons Theory,” *Physics Letters B* **246** (1990) 417–422. [DOI: 10.1016/0370-2693(90)90623-E](https://doi.org/10.1016/0370-2693(90)90623-E).
- **[R4]** E. J. Mlawer, S. G. Naculich, H. A. Riggs, and H. J. Schnitzer, “Group-Level Duality of WZW Fusion Coefficients and Chern–Simons Link Observables,” *Nuclear Physics B* **352** (1991) 863–896. [DOI: 10.1016/0550-3213(91)90110-J](https://doi.org/10.1016/0550-3213(91)90110-J).
- **[R5]** T. Nakanishi and A. Tsuchiya, “Level-Rank Duality of WZW Models in Conformal Field Theory,” *Communications in Mathematical Physics* **144** (1992) 351–372. [DOI: 10.1007/BF02101097](https://doi.org/10.1007/BF02101097).
- **[R6]** D. Altschuler, M. Bauer, and C. Itzykson, “The Branching Rules of Conformal Embeddings,” *Communications in Mathematical Physics* **132** (1990) 349–364. [DOI: 10.1007/BF02096653](https://doi.org/10.1007/BF02096653).
- **[R7]** A. N. Schellekens and N. P. Warner, “Conformal Subalgebras of Kac–Moody Algebras,” *Physical Review D* **34** (1986) 3092–3096. [DOI: 10.1103/PhysRevD.34.3092](https://doi.org/10.1103/PhysRevD.34.3092).

**Limits, sectors, conformal blocks, and global data**

- **[R8]** J. Fuchs and C. Schweigert, “Level-Rank Duality of WZW Theories and Isomorphisms of $N=2$ Coset Models,” *Annals of Physics* **234** (1994) 102–140. [arXiv:hep-th/9307107](https://arxiv.org/abs/hep-th/9307107); [DOI: 10.1006/aphy.1994.1075](https://doi.org/10.1006/aphy.1994.1075).
- **[R9]** S. G. Naculich and H. J. Schnitzer, “Level-Rank Duality of the $U(N)$ WZW Model, Chern–Simons Theory, and 2d qYM Theory,” *JHEP* **06** (2007) 023. [arXiv:hep-th/0703089](https://arxiv.org/abs/hep-th/0703089); [DOI: 10.1088/1126-6708/2007/06/023](https://doi.org/10.1088/1126-6708/2007/06/023).
- **[R10]** S. G. Naculich and B. H. Ripman, “Level-Rank Duality of Untwisted and Twisted D-Branes of the $\widehat{so}(N)_K$ WZW Model,” *Nuclear Physics B* **787** (2007) 135–151. [arXiv:0706.1957](https://arxiv.org/abs/0706.1957); [DOI: 10.1016/j.nuclphysb.2007.07.011](https://doi.org/10.1016/j.nuclphysb.2007.07.011).
- **[R11]** C. Pauly, “Strange Duality Revisited,” *Mathematical Research Letters* **21** (2014) 1353–1366. [arXiv:1204.1186](https://arxiv.org/abs/1204.1186).
- **[R12]** S. Mukhopadhyay, “Rank-Level Duality of Conformal Blocks for Odd Orthogonal Lie Algebras in Genus 0,” *Transactions of the American Mathematical Society* **368** (2016) 6741–6778. [arXiv:1211.2204](https://arxiv.org/abs/1211.2204); [DOI: 10.1090/tran/6691](https://doi.org/10.1090/tran/6691).
- **[R13]** M. R. Gaberdiel, “WZW Models of General Simple Groups,” *Nuclear Physics B* **460** (1996) 181–202. [arXiv:hep-th/9508105](https://arxiv.org/abs/hep-th/9508105); [DOI: 10.1016/0550-3213(95)00587-0](https://doi.org/10.1016/0550-3213(95)00587-0).

**Exceptional and modern TQFT extensions**

- **[R14]** A. Boysal and C. Pauly, “Strange Duality for Verlinde Spaces of Exceptional Groups at Level One,” *International Mathematics Research Notices* **2010** (2010) 595–618. [arXiv:0904.0912](https://arxiv.org/abs/0904.0912); [DOI: 10.1093/imrn/rnp151](https://doi.org/10.1093/imrn/rnp151).
- **[R15]** C. Córdova, P.-S. Hsin, and K. Ohmori, “Exceptional Chern–Simons-Matter Dualities,” *SciPost Physics* **7** (2019) 056. [arXiv:1812.11705](https://arxiv.org/abs/1812.11705); [DOI: 10.21468/SciPostPhys.7.4.056](https://doi.org/10.21468/SciPostPhys.7.4.056).
- **[R16]** P.-S. Hsin and N. Seiberg, “Level/Rank Duality and Chern–Simons-Matter Theories,” *JHEP* **09** (2016) 095. [arXiv:1607.07457](https://arxiv.org/abs/1607.07457); [DOI: 10.1007/JHEP09(2016)095](https://doi.org/10.1007/JHEP09(2016)095).

**Wakimoto realizations, resolutions, and screenings**

- **[R17]** B. L. Feigin and E. V. Frenkel, “Affine Kac–Moody Algebras and Semi-Infinite Flag Manifolds,” *Communications in Mathematical Physics* **128** (1990) 161–189. [DOI: 10.1007/BF02097051](https://doi.org/10.1007/BF02097051).
- **[R18]** B. L. Feigin and E. V. Frenkel, “Representations of Affine Kac–Moody Algebras, Bosonization and Resolutions,” *Letters in Mathematical Physics* **19** (1990) 307–317. [DOI: 10.1007/BF00429950](https://doi.org/10.1007/BF00429950).
- **[R19]** J. de Boer and L. Fehér, “Wakimoto Realizations of Current Algebras: An Explicit Construction,” *Communications in Mathematical Physics* **189** (1997) 759–793. [arXiv:hep-th/9611083](https://arxiv.org/abs/hep-th/9611083); [DOI: 10.1007/s002200050228](https://doi.org/10.1007/s002200050228).
- **[R20]** J. L. Petersen, J. Rasmussen, and M. Yu, “Free Field Realizations of 2D Current Algebras, Screening Currents and Primary Fields,” *Nuclear Physics B* **502** (1997) 649–670. [arXiv:hep-th/9704052](https://arxiv.org/abs/hep-th/9704052); [DOI: 10.1016/S0550-3213(97)00394-5](https://doi.org/10.1016/S0550-3213(97)00394-5).
- **[R21]** H. Awata, A. Tsuchiya, and Y. Yamada, “Integral Formulas for the WZNW Correlation Functions,” *Nuclear Physics B* **365** (1991) 680–696. [DOI: 10.1016/0550-3213(91)90515-Y](https://doi.org/10.1016/0550-3213(91)90515-Y).

## Bottom line

Level–rank duality exchanges neither ordinary global symmetry groups nor affine current generators. It pairs representation-theoretic multiplicity spaces produced by commuting affine algebras inside a common parent, and therefore relates selected modular, fusion, braid, block, boundary, or TQFT data. Its domain must always be specified.

The NN–WZW project can contribute once it measures those representation-resolved data. Its most credible discovery niche is a controlled search for **commutant pairs and maximal fusion-closed matched sectors**, especially for exceptional/non-simply-laced algebras. Central-charge sum rules are a useful calibration, but not the discovery observable.
