# Candidate dualities from large-width NN--WZW fingerprints

## A topology-aware discovery protocol with exact promotion gates

**Status, 13 August 2026.** The source-matched deterministic scan covers 8,192 simply-laced WZW theories, with $A_n$ and $D_n$ ranks through 64, $E_6,E_7,E_8$, and affine levels through 64. The calculation generates typed shortlists from a frozen bank of large-width NN-accessible probes. It does **not** promote any new pair to a duality. The direct $c$-matched shortlist is eliminated by the first exact spectrum gate, the central-charge complement channel is strongly degenerate, no adaptive random-feature refinement has been run, and the corrected cross-worldsheet shortlist has no invariant topology-changing interpretation. The conclusions are deliberately negative but useful: the screen finds low-cost similarities, and the exact gates prevent those similarities from being overinterpreted.

The machine-readable snapshot and raw arrays are in [the search summary](data/candidate_duality/summary.json), [the theory catalogue](data/candidate_duality/catalogue.json), [the direct-channel records](data/candidate_duality/direct_probe_coincidences.json), [the exact primary-count audit](data/candidate_duality/direct_primary_count_audit.json), [the complement audit](data/candidate_duality/commutant_stress_candidates.json), [the cross-worldsheet records](data/candidate_duality/cross_worldsheet_probe_coincidences.json), [the exact structural certificates](data/candidate_duality/exact_structural_certificates.json), and [the probe arrays](data/candidate_duality/probe_vectors.npz).

> **Claim.** The present NN--FT supplies an inexpensive, topology-aware screen for observable coincidences and possible commutant structures.
>
> **Non-claim.** A small distance in a finite probe bank does not identify primary fields, construct a conformal embedding, prove equality of fusion or braiding data, or establish a full CFT duality.

## 1. The role of the NN--FT

At infinite width the Gaussian network weights have already been integrated by Wick's theorem. The broad search evaluates the resulting deterministic kernels. Random Fourier features enter only in a later, scalable quadrature of the plane spectral integrals. Consequently, $N_{\rm RF}$ is an integration budget, not a finite neural-network width, training-set size, or number of dynamical degrees of freedom (Refs. 16 and 17).

The search compares a physics-engineered hybrid fingerprint,

```math
\mathbf p_\Sigma(\mathcal T)
=
\Big(
\mathbf p_{JJ},
\mathbf p_{\beta\gamma},
c_\phi,c_{\beta\gamma},c_Q,c_{\rm tot},
\boldsymbol\mu_{\rm Cartan}
\Big)_\Sigma,
```

for theory $\mathcal T$ on worldsheet $\Sigma$. The current and ghost blocks are NN-accessible oscillator kernels. The central charges and Cartan moments are exact Lie-theoretic metadata. This is therefore a **large-width NN-accessible fingerprint**, not an observable learned from data and not a complete set of CFT invariants.

With long roots normalized to length squared two,

```math
c(\mathfrak g,k)=\frac{k\,\dim\mathfrak g}{k+h^\vee}.
```

The Wakimoto stress sectors obey

```math
c_\phi+c_{\beta\gamma}+c_Q
=r+2|\Delta_+|-\frac{12\rho^2}{k+h^\vee}
=c(\mathfrak g,k).
```

This identity checks conventions and numerical bookkeeping. It is not independent evidence for a duality.

The production fingerprint has 32 real coordinates. Eight are the real and imaginary parts of the Cartan-current trace at four fixed points; sixteen are two ghost-source responses, reduced to the common local propagator on the plane and made Weyl-even with non-integral holonomies on a torus; four are the three Wakimoto sector charges and their sum; and four are Cartan Gram-matrix moments. The same-worldsheet bank uses the plane, the square torus $\tau=i$, and the hexagonal torus $\tau=e^{i\pi/3}$.

![Projection of the 8,192-theory standardized probe catalogue](figures/candidate_duality/probe_catalogue_projection.jpg)

The projection is descriptive only. It is a two-component SVD view of the standardized fingerprint bank, not a classifier and not an input to the rankings. A vector [PDF version](figures/candidate_duality/probe_catalogue_projection.pdf) is also available.

## 2. Freeze the metric before seeing a candidate

For catalogue $\mathcal C$, topology $\Sigma$, and coordinate $a$, the robust calibration is

```math
m_a^\Sigma
=\operatorname{median}_{\mathcal T\in\mathcal C}p_a^\Sigma(\mathcal T),
\qquad
s_a^\Sigma
=\frac{Q_{0.75}-Q_{0.25}}{1.349},
```

with a declared fallback for degenerate coordinates, followed by

```math
z_a^\Sigma(\mathcal T)
=\frac{p_a^\Sigma(\mathcal T)-m_a^\Sigma}{s_a^\Sigma}.
```

The catalogue, coordinate mask, centers, scales, topology set, and group weights are frozen before ranking and reused in any refinement. The primary metric gives equal total weight to current, Weyl-even ghost, stress-sector, and Cartan-shape groups. Local-OPE- and root-geometry-weighted distances are sensitivity analyses; they do not replace the declared primary score.

A same-worldsheet grouped distance can be written as

```math
d_{\mathcal S,w}^2(\mathcal T,\mathcal T')
=\frac{1}{|\mathcal S|}
\sum_{\Sigma\in\mathcal S}
\sum_g\frac{w_g}{|I_{\Sigma g}|}
\sum_{a\in I_{\Sigma g}}
\left|z_a^\Sigma(\mathcal T)-z_a^\Sigma(\mathcal T')\right|^2,
\qquad
\sum_g w_g=1.
```

Blind rank is fixed before literature labels or exact post-search audits are attached. The direct channels retain at most one level pair for each pair of finite algebras. The complement channel retains at most four level triples for each finite-algebra-plus-parent triple. These deduplication rules reduce repeated families, but they also mean that nearest-neighbor rank is catalogue- and retention-policy-dependent. The reported empirical lower-tail fractions are descriptive density diagnostics, not $p$-values or false-discovery rates.

## 3. Four typed searches, four different statements

The outputs are not interchangeable and must never be merged into a single leaderboard.

| Machine record | Physicist-facing name | Required screen | Legitimate interpretation |
|---|---|---|---|
| `direct_full_equivalence_candidate` | $c$-matched full NN-probe candidate | Exact $c$ match and small full-probe distance on the same three worldsheets | A candidate for exact comparison of two chiral theories; never an equivalence by itself |
| `oscillator_only_coincidence` | oscillator-only coincidence | Small distance after removing the stress-sector coordinates | Similarity of engineered Gaussian/free-field response; explicitly not duality evidence |
| `commutant_stress_candidate` | commutant stress-tensor screen | Exact $c_A+c_B=c_P$ plus cheap necessary structural gates | A possible conformal-embedding target requiring an explicit embedding and branching |
| `cross_worldsheet_probe_coincidence` | cross-worldsheet standardized response match | Small distance after separate calibration on two surfaces | A weak catalogue-relative morphology match; no direct CFT-equivalence meaning |

A direct candidate asks whether two theories look alike in one fixed observable bank. An oscillator coincidence asks only whether their Gaussian sectors respond similarly. A commutant screen asks whether two stress tensors could fit inside a parent. A cross-worldsheet match asks whether two theories occupy similar relative positions in two separately calibrated catalogues. None asks, by itself, whether the full theories are dual.

### What the literature already allows us to call a duality

The established level--rank relation is already more selective than equality of two WZW theories. Its basic type-$A$ mechanism is the conformal embedding

```math
\widehat{\mathfrak{sl}}_n{}_m
\oplus
\widehat{\mathfrak{sl}}_m{}_n
\subset
\widehat{\mathfrak{sl}}_{nm}{}_1.
```

The two child current algebras are commuting factors inside a parent theory. The relation pairs branching sectors, selected conformal-block spaces, fusion data, and braid data; it does not exchange the two affine current algebras as physical symmetries of one unchanged CFT. Nakanishi--Tsuchiya construct the sphere block pairing from this embedding, while Pauly extends the type-$A$ relation to arbitrary genus using sewing on the same pointed curve (Refs. 1 and 5). Ostrik--Sun give a particularly clean precedent for the relaxed target proposed here: only the degree-zero integrable subcategories are equivalent, and the braiding is reversed (Ref. 21). Fuchs--Schweigert likewise stress that rank--level relations are not isomorphisms of the WZW CFTs; in the orthogonal cases the natural map may act on simple-current orbits rather than individual primaries (Ref. 3). A **sectorial**, **orbit-level**, or **block-level** candidate is therefore a standard kind of mathematical question, provided its domain and closure are stated.

The level-one exceptional relations are also parent-mediated. Boysal--Pauly prove strange-duality isomorphisms for the four simply-laced $E_8{}_1$ pairs

```math
(A_1,E_7),\qquad(A_2,E_6),\qquad(A_4,A_4),\qquad(D_4,D_4)
```

on smooth curves of arbitrary genus; Mukhopadhyay proves the non-simply-laced $(G_2,F_4)$ case (Refs. 4 and 6). Mukhi--Poddar propose and strongly check bilinear four-point-block identities that recombine complementary level-one theories into $E_8{}_1$ current correlators (Ref. 27). These results motivate a bilinear or commutant score, not a direct distance between the two children.

There are also firm boundaries on what can count as new. Gannon classifies isomorphisms between simple affine fusion rings (Ref. 22). A new full fusion-ring coincidence outside that list should first be treated as a numerical bug, a different global-form convention, an extension, or a proper subcategory. Harvey--Wu Hecke relations connect RCFT character vectors at different central charges, but a Hecke-related character vector is not a dual CFT (Ref. 26). Mukhopadhyay--Wentworth show that a naive higher-genus odd-orthogonal strange-duality statement can fail even when nearby injective block maps and dimension relations survive (Ref. 25). These are useful precedents for reporting a partial map without inflating it into an equivalence.

Topology strengthens a well-posed comparison but does not license an arbitrary one. Complete genus-zero modular-functor data determine the higher-genus modular functor (Ref. 23), yet the present NN fingerprint is far from complete, so higher genus remains a valuable false-positive filter. A sharp example is $E_8\times E_8$ versus $\operatorname{Spin}(32)/\mathbb Z_2$: their genus-one vacuum amplitudes agree, the low-central-charge constraints keep the vacuum amplitudes equal through genus four, and the theories separate at genus five (Ref. 24). We found no established WZW duality identifying an unconstrained theory on genus $g$ with another theory on a different genus $h$. Such a comparison becomes meaningful only after specifying a sewing degeneration, a cover, or another map between the two moduli problems. The cross-worldsheet channel below is therefore kept as a deliberately weak resonance search.

## 4. What the 8,192-theory direct scan actually found

The source-matched run retains 200 exact-$c$ matches in the primary full same-worldsheet channel and 200 oscillator-only coincidences. The independent [exact primary-count audit](data/candidate_duality/direct_primary_count_audit.json) finds that every one of the 200 full-channel entries has unequal numbers of integrable affine primaries: 200 vetoes and zero survivors. There is therefore no surviving new direct candidate in the retained list.

The sharpest false-positive control is the blind rank-one pair $D_6{}_1$ versus $E_6{}_1$. Their central charges agree exactly and their standardized full-probe score is $3.7439646\times10^{-3}$, but the exact audit gives

```math
|\operatorname{Irr}(D_6{}_1)|=4,
\qquad
|\operatorname{Irr}(E_6{}_1)|=3,
```

and the pointed fusion groups have element orders

```math
D_6{}_1:\ (1,2,2,2),
\qquad
E_6{}_1:\ (1,3,3).
```

Therefore their fusion rings are non-isomorphic, and full chiral or full-CFT equivalence is impossible. This is the ideal false positive: exact $c$, a very close local fingerprint, stable response under the reserved holonomy perturbation, and an immediate exact veto.

The next two full-channel entries, $D_7{}_1/E_7{}_1$ and $D_8{}_1/E_8{}_1$, fail even more elementary primary-count comparisons, $4\neq2$ and $4\neq1$. The same obstruction persists throughout the retained top 200. No amount of RF sampling can repair a mismatch in the exact spectrum. This veto is typed: it rules out full equivalence of the two chiral spectra, but says nothing by itself against a commutant relation, a proper subsector correspondence, an oscillator coincidence, or a cross-topology response match.

The oscillator-only channel intentionally removes the stress-sector block. Its leading records need not have matching central charge, and the saved output marks every one as “not a duality test.” These coincidences may still be useful for shared approximations, transfer of numerical strategies, or identifying similar free-field response, but they carry no implication for primaries, lines, anomalies, or global phases.

## 5. The complement channel: why $c_A+c_B=c_P$ is highly degenerate

The commutant screen uses exact rational central-charge bins,

```math
c_A+c_B=c_P,
```

with a level-one ADE parent. After bounded per-finite-algebra retention, the source-matched audit contains 36,124 exact-$c$ records. Cheap necessary gates reject 7,552 and leave 28,572 screens: 27,364 pass only the rank and grade-one dimension capacities, while 1,208 also pass the applicable determinant test. The 800 entries exposed under `candidates` are only a bounded display; the audit population under `all_candidates` is the relevant denominator.

This abundance is not surprising. For simply-laced ADE at level one,

```math
c(\mathfrak g,1)=\operatorname{rank}\mathfrak g,
```

so the complement equation is often just a rank sum. All surviving triples have exactly zero central-charge residual. Their stored “blind rank” is consequently a deterministic lexicographic ordering after bounded per-algebra retention, not an evidence ranking for embeddings.

The cheap capacity conditions are

```math
r_A+r_B\le r_P,
\qquad
\dim\mathfrak g_A+\dim\mathfrak g_B\le\dim\mathfrak g_P.
```

For a full-rank, level-one, Dynkin-index-one ADE root-sublattice embedding, one additionally needs

```math
\frac{\det Q_A\,\det Q_B}{\det Q_P}
=\left[Q_P:Q_A\oplus Q_B\right]^2
```

to be the square of an integer. This is only a necessary condition. Its square root is a **lattice index**, not a Dynkin index. The gate correctly rejects accidents such as $A_1{}_1\oplus A_1{}_1$ inside $A_2{}_1$, but a determinant pass does not construct an embedding. Non-full-rank type-$A$ and type-$D$ level--rank embeddings lie outside this determinant test and pass only the capacity screen.

For an explicit finite embedding $\iota$, the induced affine levels must instead obey

```math
k_A=I_A k_P,
\qquad
k_B=I_B k_P,
```

where $I_A$ and $I_B$ are component Dynkin indices. An explicit finite embedding, the correct induced levels, and exact Sugawara-$c$ equality establish a **conformal embedding**. They do not by themselves establish a duality, a reciprocal branching theorem, or a mutual-commutant statement.

The numerical $c$-sum continuation is deliberately excluded from candidate refinement. Because the triples were selected using the same exact equation, observing its RF estimate approach zero would validate the quadrature and nothing more.

### Exact structural controls and unresolved triples

Literature labels are attached only after the blind ordering. Across all 28,572 surviving screens, 96 records receive a post-search known-control label; only 17 occur in the displayed top 800. A separate [exact structural-certificate file](data/candidate_duality/exact_structural_certificates.json) tests known positive and negative controls using rational and integer arithmetic; neither these certificates nor the literature labels enter the numerical rank.

For the non-full-rank tensor families, the validator certifies the standard level--rank embeddings (Refs. 1--3)

```math
\mathfrak{sl}(n)_k\oplus\mathfrak{sl}(k)_n
\subset \mathfrak{sl}(nk)_1
```

on $\mathbb C^n\otimes\mathbb C^k$, and

```math
\mathfrak{so}(2n)_{2m}\oplus\mathfrak{so}(2m)_{2n}
\subset \mathfrak{so}(4nm)_1
```

on $\mathbb R^{2n}\otimes\mathbb R^{2m}$. The certificates check commuting matrix actions, mutual finite-dimensional centralizers, trace/Dynkin indices, exact $c$ equality, and grade-one dimension decompositions. These exact controls show that a non-full-rank embedding must not be rejected merely because the root-lattice determinant gate is inapplicable.

For regular exceptional level-one subsystems, determinant integrality is followed by an explicit root-basis certificate. The validator requires the target block Cartan Gram matrix, root membership and Weyl closure, exact $c$ and component levels, mutual finite-root centralizers, and mutual equality of the **saturated** orthogonal-complement lattices. Schematically, both directions of

```math
\operatorname{Cent}_{\Phi_P}(\Phi_A)=\Phi_B,
\qquad
Q_P\cap (Q_A\otimes\mathbb R)^\perp=Q_B
```

must hold. The finite-root and saturated-lattice tests are distinct: the second rules out a hidden rootless finite-index extension. Only their conjunction earns the implementation label `mutual_affine_lattice_commutant` in this level-one root-lattice setting.

The eight positive exceptional controls in the current certificate file are

```math
\begin{aligned}
A_1{}_1\oplus A_5{}_1&\subset E_6{}_1,\\
A_1{}_1\oplus D_6{}_1&\subset E_7{}_1,\\
A_2{}_1\oplus A_5{}_1&\subset E_7{}_1,\\
A_1{}_1\oplus E_7{}_1&\subset E_8{}_1,\\
A_2{}_1\oplus E_6{}_1&\subset E_8{}_1,\\
A_3{}_1\oplus D_5{}_1&\subset E_8{}_1,\\
A_4{}_1\oplus A_4{}_1&\subset E_8{}_1,\\
D_4{}_1\oplus D_4{}_1&\subset E_8{}_1.
\end{aligned}
```

Their lattice indices are respectively $2,2,3,2,3,4,5,4$. These are validated conformal embeddings and mutual lattice-commutant controls, not new duality discoveries; the associated conformal-embedding and strange-duality literature also requires branching and conformal-block arguments (Refs. 4--7, 28, and 29). By contrast, $A_1{}_1\oplus A_7{}_1\subset E_8{}_1$ is a validated one-sided conformal inclusion: one proposed complement has index two in its saturated orthogonal lattice, so the pair is not mutual. This is a useful control showing that $c$ plus a finite embedding does not imply a reciprocal dual pair.

Among the five displayed $E_8{}_1$ mutual pairs, the four Boysal--Pauly strange-duality pairs are $A_1/E_7$, $A_2/E_6$, $A_4/A_4$, and $D_4/D_4$. The exact $A_3/D_5$ certificate is a known regular conformal pair, but it is not one of those four strange-duality theorems. The distinction matters: an exact mutual lattice commutant supplies the parent mechanism, while a strange-duality theorem additionally identifies the relevant Verlinde or conformal-block spaces.

The triple $A_2{}_1\oplus D_4{}_1\to E_6{}_1$ supplies a different negative control. It passes exact $c$ and the determinant gate with lattice index two, but an exhaustive Weyl-fixed search finds no **regular full-rank root-subsystem** embedding with the required block Cartan Gram matrix. That result is a hard rejection only within the declared regular-root class; it is not a theorem excluding every possible non-regular affine embedding.

The unlabelled complement records must be classified only as one of:

1. validated finite conformal embedding;
2. hard structural rejection in an explicitly stated embedding class; or
3. unresolved by the bounded validator.

They are not new commutant dualities. Promotion requires nonnegative integral affine branching,

```math
\chi^P_\Lambda(\tau)
=\sum_{\lambda,\mu}
B_\Lambda^{\lambda\mu}
\chi^A_\lambda(\tau)\chi^B_\mu(\tau),
\qquad
B_\Lambda^{\lambda\mu}\in\mathbb Z_{\ge0},
```

the modular intertwiners

```math
S_PB=B(S_A\otimes S_B),
\qquad
T_PB=B(T_A\otimes T_B),
```

integer local grades

```math
B_\Lambda^{\lambda\mu}\ne0
\quad\Longrightarrow\quad
h_\lambda+h_\mu-h_\Lambda\in\mathbb Z_{\ge0},
```

and ultimately a mutual-commutant statement such as

```math
\operatorname{Com}_{V_P}(V_A)=V_B,
\qquad
\operatorname{Com}_{V_P}(V_B)=V_A.
```

## 6. Topology is physical data, not a nuisance variable

A plane vacuum block and a torus trace are different state-sum problems:

```math
\mathcal F_{S^2}(z_i)
=\langle0|\prod_iV_i(z_i)|0\rangle,
```

whereas, schematically,

```math
\mathcal F_{T^2}(z_i;\tau,u)
=\operatorname{Tr}_{\mathcal H}
\left[
q^{L_0-c/24}
e^{2\pi i\,u\cdot H_0}
\prod_iV_i(z_i)
\right],
\qquad q=e^{2\pi i\tau}.
```

The torus object depends on its modulus, marking, holonomy, zero modes, and the entire state sum. The current search standardizes each topology against its own catalogue. Thus a cross-worldsheet score compares relative response positions,

```math
d_{\Sigma_L\to\Sigma_R}(\mathcal T,\mathcal T')
=\left\|
\mathbf z^{\Sigma_L}(\mathcal T)
-\mathbf z^{\Sigma_R}(\mathcal T')
\right\|_w,
```

not raw correlators and not surfaces. This score has no invariant CFT meaning by itself.

The physical bridge between topologies is factorization or sewing—for example, a controlled nodal or $q\to0$ degeneration—not arbitrary proximity of separately normalized vectors (Refs. 5, 9, and 10). The torus current and Kronecker ghost kernels validate oscillator ingredients, but they do not restore compact zero modes, non-Abelian holonomies, screening homology, or Felder/BRST projection (Refs. 8 and 13).

The torus ghost fingerprint is also tied to a marked Cartan/Wakimoto presentation. The present Weyl-even combination,

```math
\frac12\big[K_\tau(z,\alpha)+K_\tau(z,-\alpha)\big],
```

removes the root-sign convention but not every Borel, Weyl-frame, or holonomy-choice dependence. Discovery and reserved holonomies are separated, but their near-identical ratios in the audited run are only a weak sensitivity check because no positions, moduli, or Borel presentations were held out. A decisive confirmation must reserve those inputs as well.

### What the corrected cross-worldsheet scan found

After fixing the shared-mask mutation, the source-matched rerun uses all 32 declared coordinates. It retains 200 cross-worldsheet records: 162 square-torus $\to$ hexagonal-torus comparisons and 38 plane $\to$ square-torus comparisons. The first two are $D_6{}_7/E_6{}_7$ from square to hexagonal torus, with standardized score $3.559\times10^{-3}$ and $|\Delta c|=1.5604$, and $D_7{}_9/E_7{}_9$ on the same topology pairing, with score $1.2743\times10^{-2}$ and $|\Delta c|=5.3333$.

All 200 have nonzero central-charge difference: the minimum is $1$ and the median is $18.5997$. Central-charge equality is not a requirement of this typed morphology channel, but these values make clear why its short distances cannot be repackaged as direct equivalence evidence. Every record is stable within the declared factor-of-two threshold under the two alternative group-weight schemes and under the reserved holonomy perturbation. The latter remains only a weak sensitivity test, because it changes holonomy but not positions, modulus, catalogue bounds, or Borel presentation. Catalogue-bound stability is unresolved for all 200.

![Final source-matched candidate score landscape](figures/candidate_duality/candidate_score_landscape.jpg)

The left panel plots two differently typed standardized-distance lists; the lower orange curve is not evidence that cross-topology matches are more physical than same-worldsheet matches. The right panel counts the 17 post-search known-control labels and 783 unlabelled screens in the displayed complement top 800. It is not a recovery rate, since 79 additional labelled controls lie outside that retained display and labels never enter the ordering. A vector [PDF version](figures/candidate_duality/candidate_score_landscape.pdf) is available.

No cross-worldsheet pair is promoted. This channel remains a morphology screen unless a topology-changing sewing identity is proposed and tested.

## 7. Adaptive RF and regulator refinement

No production refinement was run. The saved [refinement records](data/candidate_duality/refinements.json) and [batch archive](data/candidate_duality/refinement_batches.npz) are empty, and the [refinement JPG](figures/candidate_duality/refinement_convergence.jpg) ([PDF](figures/candidate_duality/refinement_convergence.pdf)) contains axes only. It is an explicit “not run” artifact, not a convergence result. This is the correct stopping outcome here: every direct full-equivalence candidate already failed an exact necessary gate, and the other channels do not make direct-equivalence claims.

The implemented default ladder ends at $10^8$ projected samples **per radial moment**. If a future pair passes the exact promotion gates and remains sampling- or regulator-limited, the adaptive ladder can extend first to $10^9$ and then to $5\times10^9$ samples per moment while keeping memory bounded by chunking. Each reported total uses independent samplers for the three radial moments, so the actual number of radial draws is three times that headline count. Larger Monte Carlo budgets reduce quadrature noise; they cannot rescue a stable exact-spectrum or embedding obstruction.

A planned stage is

```math
\lambda_s=
\left(
N_{{\rm RF},s},B_s,
\epsilon_s,k_{{\rm min},s},k_{{\rm max},s},
t_s,\eta_{{\rm spec},s}
\right),
```

with continuation

```math
N_{\rm RF},B\to\infty,
\qquad
\epsilon,k_{\rm min},t,\eta_{\rm spec}\to0,
\qquad
k_{\rm max}\to\infty.
```

For independent plane batch $b$, compare the signed standardized vector

```math
\Delta_{s,b}=\mathbf z_{L,s,b}-\mathbf z_{R,s,b},
```

and retain

```math
\overline\Delta_s
=\frac1{B_s}\sum_b\Delta_{s,b},
\qquad
\operatorname{SE}_{s,a}
=\left[
\frac1{B_s(B_s-1)}
\sum_b
(\Delta_{s,b,a}-\overline\Delta_{s,a})^2
\right]^{1/2}.
```

The nonnegative norm $B_s^{-1}\sum_b\|\Delta_{s,b}\|$ is a descriptive residual, not an unbiased scalar equality test. Inference should use the signed vector, predeclared blocks, or a simultaneous confidence construction. Componentwise 95% exclusions remain diagnostics unless multiplicity is controlled.

Three errors must be separated:

1. plane RF quadrature error, sampled moments versus exact regulated moments;
2. regulator or continuum error, exact regulated target versus the continuum target; and
3. torus spectral error, deterministic heat-time and retained-mode convergence.

In the current plane construction, exact regulated moments normalize the sampled probes back to the continuum convention. The residual plane discrepancy therefore primarily measures quadrature precision. The regulated-to-continuum moment difference can audit the regulator model, but it is not an unremoved bias in the already normalized observable.

Torus--torus refinement is deterministic. Broadcasting one spectral vector across nominal Monte Carlo batches does not create stochastic evidence or an RF standard error. Its continuation axes are $t$, spectral tolerance, and retained mode count.

Recommended verdict language is deliberately asymmetric:

- **below current resolution:** the signed difference is unresolved relative to independent batch scatter or the deterministic regulator floor; this is not equality;
- **continue:** the observable is still moving materially under regulator removal or quadrature error is material;
- **probe-level rejection:** a signed nonzero residual has stabilized above both error sources; and
- **numerical-control pass:** an exact identity is recovered, validating the estimator only.

Adaptive stopping does not produce a naive post-selection $p$-value. The continuation schedule must be declared, raw batches preserved, and the final scientific check performed with fresh seeds and genuinely reserved positions, holonomies, moduli, and presentations.

## 8. The evidence ladder

**Promotion path:** typed NN screen $\longrightarrow$ structural gate $\longrightarrow$ exact affine spectrum and fusion $\longrightarrow$ explicit embedding or primary map $\longrightarrow$ $F,R$ data and conformal-block monodromy $\longrightarrow$ higher-genus factorization and sewing.

| Gate | Required evidence | Allowed verdict |
|---|---|---|
| G0 | Typed hypothesis, domain, topology, orientation, and proposed map | well-posed or ill-posed |
| G1 | Exact affine algebra, invariant-form convention, level, and global form | input validated or rejected |
| G2 | Integrable primaries, $c$, $h$, quantum dimensions, conjugation, and primary counts | spectrum survives or hard veto |
| G3 | Fusion coefficients, simple currents, fixed-point resolution, and closure | fusion survives or hard veto |
| G4 | Modular $S,T$, Verlinde consistency, and orientation convention | modular-data match in the stated domain |
| G5 | Explicit embedding, Dynkin indices, branching, and commutants; or an exact primary bijection | structural promotion or rejection |
| G6 | $F,R$ symbols up to gauge; pentagon and hexagon | braided or reverse-braided equivalence |
| G7 | KZ/KZB blocks, monodromy, crossing, and genuinely held-out worldsheets | block-level evidence |
| G8 | Modular invariant, left--right pairing, locality, factorization, and higher-genus sewing | full-CFT statement |
| G9 | Independently constructed two-sided NN blocks with controlled continuum extrapolation | NN--FT realization of the exact relation |

A direct chiral candidate needs a vacuum-preserving map $\phi$ satisfying at least

```math
\phi(0)=0,
\qquad
N_{ij}{}^k=N'_{\phi(i)\phi(j)}{}^{\phi(k)},
```

and, for braided or reverse-braided comparison,

```math
S'_{\phi(i)\phi(j)}
=
\begin{cases}
S_{ij},&\varepsilon=+1,\\
\overline{S_{ij}},&\varepsilon=-1,
\end{cases}
\qquad
\theta'_{\phi(i)}=\theta_i^\varepsilon.
```

Even identical $S,T$ data do not determine a modular category (Ref. 12), so $F,R$ and the pentagon/hexagon relations remain indispensable.

A full CFT additionally requires a specified modular invariant,

```math
Z(\tau,\bar\tau)
=\sum_{i,j}M_{ij}\chi_i(\tau)\overline{\chi_j(\tau)},
```

with

```math
M_{00}=1,
\qquad
M_{ij}\in\mathbb Z_{\ge0},
\qquad
[M,S]=[M,T]=0,
```

plus local OPE data and sewing. A chiral match is not automatically a duality of full, local two-dimensional theories.

## 9. KZ/KZB blocks and held-out validation

Up to convention-dependent overall factors, the genus-zero KZ equation (Ref. 18) is

```math
(k+h^\vee)\,\partial_{z_i}\mathcal F
=\sum_{j\ne i}\frac{\Omega_{ij}}{z_i-z_j}\mathcal F.
```

Transport along path $\gamma$ is

```math
\mathcal F(\gamma(1))
=\mathcal P\exp\left(\int_\gamma A_{\rm KZ}\right)
\mathcal F(\gamma(0)).
```

An RF calculation that imports the exact matrices $\Omega_{ij}$ and a shared leading-channel seed validates the numerical worldsheet kernel and path transport. It does not show independent emergence of the fusion space, channel basis, or absolute OPE normalization. If a chiral logarithm or branch prescription is supplied externally, the result holds only under that declared chiral completion.

Single-point normalization removes one overall scalar,

```math
a_\star
=\arg\min_a
\left\|a\mathcal F_{\rm RF}(x_0)-\mathcal F_{\rm ref}(x_0)\right\|.
```

All shape claims must then use a disjoint set $H$,

```math
E_H
=\max_{x\in H}
\frac{
\left\|a_\star\mathcal F_{\rm RF}(x)-\mathcal F_{\rm ref}(x)\right\|
}{
\max(\|\mathcal F_{\rm ref}(x)\|,\epsilon)
}.
```

For vector blocks, the channel basis and any mixing matrix must be fixed independently; one scalar cannot align an unknown basis. Held-out validation should vary cross-ratios, contours, KZ paths, branch transport, and—on the torus—$\tau$ and holonomy. Different paths should reproduce the expected monodromy, not merely a common endpoint value.

## 10. Physical implications, if later gates pass

A direct candidate that passes the exact chiral gates could indicate an equivalence of chiral algebras or modular tensor categories, possibly with reversed chirality. Turning that into equality of full CFTs requires global form, modular invariant, left--right pairing, locality, and sewing.

A validated commutant construction would organize a parent Hilbert space into reciprocal multiplicity spaces for two commuting affine algebras. This is the structural origin of familiar level--rank and strange-duality pairings; it is not an equality of their current generators.

A sector-restricted result must report closure and coverage. For fusion-closed sector $\mathcal C$,

```math
f_\mathcal C
=\frac{\sum_{i\in\mathcal C}d_i^2}
{\sum_{i\in\operatorname{Irr}}d_i^2}.
```

The unmatched sectors remain inequivalent.

Through the WZW/Chern--Simons correspondence (Refs. 14 and 15), exact fusion, braid, and modular relations can constrain line operators and topological phases. These implications depend on global form, spin versus non-spin structure, discrete theta data, background fields, and finite counterterms. An affine Lie-algebra label alone does not specify them.

The present result is therefore scientifically simple: **no new pair is promoted**. The NN--FT has instead demonstrated where low-cost similarities occur, produced a reproducible shortlist for exact falsification, and exposed which extra data a credible duality claim must supply.

## 11. Reproducibility and artifact ledger

The final release should preserve:

- catalogue bounds, conventions, source hash, and theory records;
- raw probes, robust centers and scales, coordinate masks, topology weights, and alternative weighting schemes;
- blind ranks before labels, all screened pairs/triples, and deduplication rules;
- discovery and reserved holonomies plus point, modulus, Borel, and catalogue-bound sensitivity;
- raw and standardized residuals separately;
- RF seeds, raw independent batches, regulator schedules, spectral tolerance, and retained modes;
- plane quadrature, plane normalization/regulator, and torus spectral diagnostics separately; and
- the first failed exact gate for every audited candidate.

Current artifact status:

| Artifact | Status |
|---|---|
| [summary JSON](data/candidate_duality/summary.json) | final source-matched broad-run manifest and provenance |
| [catalogue JSON](data/candidate_duality/catalogue.json) | 8,192-theory catalogue |
| [direct JSON](data/candidate_duality/direct_probe_coincidences.json) | source-matched full and oscillator-only rankings with primary and sensitivity metrics |
| [primary-count audit](data/candidate_duality/direct_primary_count_audit.json) | exact necessary gate: 200 direct full-equivalence vetoes, zero survivors |
| [complement JSON](data/candidate_duality/commutant_stress_candidates.json) | complete retained exact-$c$ and necessary-gate audit; labels are post-search |
| [exact structural certificates](data/candidate_duality/exact_structural_certificates.json) | exact tensor and exceptional-root positive controls plus a scope-limited regular-root negative control; independent of numerical rank |
| [cross JSON](data/candidate_duality/cross_worldsheet_probe_coincidences.json) | corrected full-32-coordinate, source-matched morphology screen |
| [probe NPZ](data/candidate_duality/probe_vectors.npz) | source-matched probe matrices, calibration statistics, and independent channel masks |
| [projection JPG](figures/candidate_duality/probe_catalogue_projection.jpg) / [PDF](figures/candidate_duality/probe_catalogue_projection.pdf) | final descriptive broad-bank projection |
| [score JPG](figures/candidate_duality/candidate_score_landscape.jpg) / [PDF](figures/candidate_duality/candidate_score_landscape.pdf) | final typed shortlist distances and retained top-800 complement-label accounting |
| [refinement JSON](data/candidate_duality/refinements.json) / [NPZ](data/candidate_duality/refinement_batches.npz) | empty; no production refinement run |
| [refinement JPG](figures/candidate_duality/refinement_convergence.jpg) / [PDF](figures/candidate_duality/refinement_convergence.pdf) | empty axes only; not a result |

## 12. Verified references

1. T. Nakanishi and A. Tsuchiya, “Level-rank duality of WZW models in conformal field theory,” *Communications in Mathematical Physics* **144** (1992) 351--372. [DOI](https://doi.org/10.1007/BF02101097).
2. E. J. Mlawer, S. G. Naculich, H. A. Riggs, and H. J. Schnitzer, “Group-level duality of WZW fusion coefficients and Chern--Simons link observables,” *Nuclear Physics B* **352** (1991) 863--896. [DOI](https://doi.org/10.1016/0550-3213(91)90110-J).
3. J. Fuchs and C. Schweigert, “Level-Rank Duality of WZW Theories and Isomorphisms of $N=2$ Coset Models,” *Annals of Physics* **234** (1994) 102--140. [arXiv](https://arxiv.org/abs/hep-th/9307107); [DOI](https://doi.org/10.1006/aphy.1994.1075).
4. A. Boysal and C. Pauly, “Strange duality for Verlinde spaces of exceptional groups at level one,” *International Mathematics Research Notices* 2010 (2010) 595--618. [arXiv](https://arxiv.org/abs/0904.0912); [DOI](https://doi.org/10.1093/imrn/rnp151).
5. C. Pauly, “Strange duality revisited,” *Mathematical Research Letters* **21** (2014), no. 6, 1353--1366. [arXiv](https://arxiv.org/abs/1204.1186); [DOI](https://doi.org/10.4310/MRL.2014.V21.N6.A8).
6. S. Mukhopadhyay, “Strange Duality of Verlinde spaces for $G_2$ and $F_4$,” *Mathematische Zeitschrift* **283** (2016) 387--399. [arXiv](https://arxiv.org/abs/1504.03757); [DOI](https://doi.org/10.1007/s00209-015-1603-8).
7. F. A. Bais and P. Bouwknegt, “A classification of subgroup truncations of the bosonic string,” *Nuclear Physics B* **279** (1987) 561--570. [DOI](https://doi.org/10.1016/0550-3213(87)90010-1).
8. D. Bernard, “On the Wess--Zumino--Witten models on the torus,” *Nuclear Physics B* **303** (1988) 77--93. [DOI](https://doi.org/10.1016/0550-3213(88)90217-9).
9. A. Tsuchiya, K. Ueno, and Y. Yamada, “Conformal field theory on universal family of stable curves with gauge symmetries,” MPIM Preprint Series 1989 (18). [MPIM archive](https://archive.mpim-bonn.mpg.de/id/eprint/2838/).
10. G. Moore and N. Seiberg, “Classical and quantum conformal field theory,” *Communications in Mathematical Physics* **123** (1989) 177--254. [DOI](https://doi.org/10.1007/BF01238857).
11. E. Verlinde, “Fusion rules and modular transformations in 2D conformal field theory,” *Nuclear Physics B* **300** (1988) 360--376. [DOI](https://doi.org/10.1016/0550-3213(88)90603-7).
12. M. Mignard and P. Schauenburg, “Modular categories are not determined by their modular data,” *Letters in Mathematical Physics* **111** (2021), article 60. [arXiv](https://arxiv.org/abs/1708.02796); [DOI](https://doi.org/10.1007/s11005-021-01395-0).
13. G. Felder and A. Varchenko, “Integral representation of solutions of the elliptic Knizhnik--Zamolodchikov--Bernard equations,” *International Mathematics Research Notices* 1995 (1995) 221--233. [arXiv](https://arxiv.org/abs/hep-th/9502165); [DOI](https://doi.org/10.1155/S1073792895000171).
14. E. Witten, “Quantum Field Theory and the Jones Polynomial,” *Communications in Mathematical Physics* **121** (1989) 351--399. [DOI](https://doi.org/10.1007/BF01217730).
15. P.-S. Hsin and N. Seiberg, “Level/rank Duality and Chern--Simons-Matter Theories,” *Journal of High Energy Physics* **09** (2016) 095. [arXiv](https://arxiv.org/abs/1607.07457); [DOI](https://doi.org/10.1007/JHEP09(2016)095).
16. A. Rahimi and B. Recht, “Random Features for Large-Scale Kernel Machines,” *Advances in Neural Information Processing Systems* **20** (2007). [Official proceedings](https://papers.nips.cc/paper/2007/hash/013a006f03dbc5392effeb8f18fda755-Abstract.html).
17. J. Lee, Y. Bahri, R. Novak, S. S. Schoenholz, J. Pennington, and J. Sohl-Dickstein, “Deep Neural Networks as Gaussian Processes,” *International Conference on Learning Representations* (2018). [Official Google Research record](https://research.google/pubs/deep-neural-networks-as-gaussian-processes/); [arXiv](https://arxiv.org/abs/1711.00165).
18. V. G. Knizhnik and A. B. Zamolodchikov, “Current algebra and Wess--Zumino model in two dimensions,” *Nuclear Physics B* **247** (1984) 83--103. [DOI](https://doi.org/10.1016/0550-3213(84)90374-2).
19. M. Wakimoto, “Fock representations of the affine Lie algebra $A_1^{(1)}$,” *Communications in Mathematical Physics* **104** (1986) 605--609. [DOI](https://doi.org/10.1007/BF01211068).
20. B. L. Feigin and E. V. Frenkel, “A family of representations of affine Lie algebras,” *Russian Mathematical Surveys* **43** (1988), no. 5, 221--222. [Math-Net](https://www.mathnet.ru/eng/rm2033); [DOI](https://doi.org/10.1070/RM1988v043n05ABEH001935).
21. V. Ostrik and M. Sun, “Level-rank duality via tensor categories,” *Communications in Mathematical Physics* **326** (2014) 49--61. [arXiv](https://arxiv.org/abs/1208.5131); [DOI](https://doi.org/10.1007/s00220-013-1869-9).
22. T. Gannon, “The automorphisms of affine fusion rings,” *Advances in Mathematics* **165** (2002) 165--193. [arXiv](https://arxiv.org/abs/math/0002044); [DOI](https://doi.org/10.1006/aima.2001.2006).
23. J. E. Andersen and K. Ueno, “Modular functors are determined by their genus zero data,” *Quantum Topology* **3** (2012) 255--291. [arXiv](https://arxiv.org/abs/math/0611087); [DOI](https://doi.org/10.4171/QT/29).
24. M. R. Gaberdiel and R. Volpato, “Higher genus partition functions of meromorphic conformal field theories,” *Journal of High Energy Physics* **06** (2009) 048. [arXiv](https://arxiv.org/abs/0903.4107); [DOI](https://doi.org/10.1088/1126-6708/2009/06/048).
25. S. Mukhopadhyay and R. Wentworth, “Generalized theta functions, strange duality, and odd orthogonal bundles on curves,” *Communications in Mathematical Physics* **370** (2019) 325--376. [arXiv](https://arxiv.org/abs/1608.04990); [DOI](https://doi.org/10.1007/s00220-019-03482-9).
26. J. A. Harvey and Y. Wu, “Hecke Relations in Rational Conformal Field Theory,” *Journal of High Energy Physics* **09** (2018) 032. [arXiv](https://arxiv.org/abs/1804.06860); [DOI](https://doi.org/10.1007/JHEP09(2018)032).
27. S. Mukhi and R. Poddar, “Universal Correlators and Novel Cosets in 2d RCFT,” *Journal of High Energy Physics* **02** (2021) 158. [arXiv](https://arxiv.org/abs/2011.09487); [DOI](https://doi.org/10.1007/JHEP02(2021)158).
28. A. N. Schellekens and N. P. Warner, “Conformal subalgebras of Kac--Moody algebras,” *Physical Review D* **34** (1986) 3092--3096. [DOI](https://doi.org/10.1103/PhysRevD.34.3092).
29. D. Altschuler, M. Bauer, and C. Itzykson, “The branching rules of conformal embeddings,” *Communications in Mathematical Physics* **132** (1990) 349--364. [DOI](https://doi.org/10.1007/BF02096653).
