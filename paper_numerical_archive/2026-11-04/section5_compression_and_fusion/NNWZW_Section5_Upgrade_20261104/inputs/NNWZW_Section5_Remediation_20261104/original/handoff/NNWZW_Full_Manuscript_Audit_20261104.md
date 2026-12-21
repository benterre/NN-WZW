# NNWZW: whole-manuscript audit, 4 November 2026

## Source and scope

Canonical source: `Pasted text(20261104-082256).txt`, 2,959 lines.
SHA-256: `2b5e542c2e650aa00b748e60a80e7fa8b0a897dad09501ce2094ec0c4bfd7219`.
All locations below refer to this source, not earlier excerpts. Commented text is excluded from the active-source findings. This is a defect and revision register, not an automatically applied rewrite. Preserve the Introduction's contribution list and reader-specific summaries, and both algebraic/fusion tables in Section 5.

The review checks internal definitions, claims, mathematical identities, experimental specifications, and source syntax. It does not independently reproduce the research campaigns, identify the contents of missing numerical records, inspect unavailable figure PDFs, or verify the bibliography. The JHEP style and bibliography dependencies are absent from this workspace, so there was no full TeX build.

## Priority assessment

The manuscript's main argument is identifiable and its principal scientific qualifications should remain. The most important problems are not general stylistic roughness:

1. Several edits use “large-width” where the stated result requires the continuum limit, including regulator removal.
2. The fermion kernel still has an undefined/incorrect complex sign factor; the response condition-number explanation omits a square.
3. Section 5's ordered-triple splitting does not guarantee separation of inputs to its permutation-invariant predictor. Actual split records must establish the scope of the generalization claim.
4. Compression specifications and transfer uncertainty/selection rules remain incomplete in the supplied manuscript.
5. The denominator normal-product prescription promised in Appendix A is not actually supplied there.
6. Appendix D's explicit pairing identities check algebraically, but its scope, conventions, and transitions need clarification.

## A. Confirmed mathematical and consistency corrections

### A1. Fermionic covariance angular factor (513–519)

The frequency law is rotationally invariant; the Cauchy kernel is rotationally covariant. Writing `sgn(z-w)` for a complex difference is undefined here and does not give the required phase under the usual phase convention. Set `r=|z-w|` and replace it with `r/(z-w)`.

Suggested wording and equation:

```latex
Averaging over the sampled frequencies gives
\begin{align}
\label{eq:fermionic_ensemble_kernel}
\bE_{\Theta_F}[\chi_L^A(z)\chi_L^B(w)]
&=2\delta^{AB}\frac{r}{z-w}
  \int_{p_-}^{p_+}e^{-\epsilon_Fp}\mathrm J_1(2pr)\,dp
\nonumber\\
&=\delta^{AB}\frac{F_1^{(\Lambda_F)}(r)}{z-w},
\qquad r=|z-w|.
\end{align}
```

Define `F_1=2r integral` explicitly. At separated points its limit is one. The angular average of `exp(i phi) sin(2pr cos(phi+theta))` is `exp(-i theta) J_1(2pr)`, fixing the phase and normalization.

### A2. Normalizer asymptotic (285–292)

`[1+O(1)]` does not state the claimed leading asymptotic coefficient. For fixed nonzero alpha use `[1+o(1)]`. This follows directly from the displayed integral: for alpha>0, t=epsilon_B p gives

`epsilon_B^(2alpha) Z_alpha = integral t^(2alpha-1) exp(-t-epsilon_B^2/t) dt -> Gamma(2alpha)`.

The substitution p->1/p handles alpha<0. Keep the warning about nonuniformity near alpha=0.

### A3. Width and continuum limits have become conflated (1101–1103; 1262–1266; 1324; 1342)

The table at 1137–1139 gives different regulated infinite-width correlators. Therefore the two presentations do not have a common fixed-regulator large-width correlator. Change:

- 1103: “in this continuum limit” to “The common continuum reference is ...”. The preceding calculation is at fixed regulator.
- 1262: “large-width identification” to “continuum identification”.
- 1266: “fixed large-width target” to “fixed continuum target”.
- 1324: specify that y_ref uses the regulator-free continuum correlators at theta=0, not just large width.
- 1342: “Independent continuum calculations at theta=0 give resolved response ranks 2 and 8 ...”. Do not assert this as a fixed-regulator width-limit result or an analytic rank theorem if only the reported numerical calculation supports it.

These are substantive corrections, not changes in preferred phrasing.

### A4. Condition number of H versus A (1344–1350; compare 2300)

For H=A A^T, its nonzero eigenvalues are s_j(A)^2. The condition number on the resolved range is `(s_1/s_r)^2`, not `s_1/s_r`. The displayed numbers are consistent with the squared ratio: approximately 731.026 and 7.76519e12 from the printed singular values. Correct the explanation; retain the numerical values.

Avoid calling these static sensitivities actual “local correction rates” without the gradient-flow assumptions. The existing qualification at 1422 should remain.

### A5. Regulator objective (1111)

The procedure minimizes error from the reference ratio one, not the ratio itself. Replace the opening with:

```latex
To select the regulator parameter, we report the mean
ratio and its relative root-mean-square deviation from one:
```

### A6. Casimir input convention (1565–1570)

The feature called C_2 is twice the quadratic Casimir in the current normalization. For SU(2), the displayed formula at lambda=1 gives 3/2, whereas summing `(sigma^a/2)^2` gives 3/4. The formula for h is consistent with the doubled feature because its denominator includes an extra two. The corresponding I feature is also doubled.

Do not silently rescale the inputs of an already completed experiment. Add:

```latex
Here $A_{N-1}$ is the Cartan matrix of $\mathfrak{su}(N)$.
The features denoted $C_2$ and $I_\lambda$ use twice the
Casimir and index normalization associated with
$\operatorname{tr}(t^at^b)=\delta^{ab}/2$; the factor of
$2$ in the formula for $h_\lambda$ accounts for this convention.
```

Verify that these are the actual recorded input formulas before finalizing this explanatory note.

### A7. Local SU(6) obstruction: changing modes alone does not escape it (843–866)

The invariant-space argument permits arbitrary `b in Sym^6(H)`. Consequently, adding spatial or angular-mode dependence within that same SU(6)-invariant six-fermion class changes the spatial factor, not the one-dimensional channel factor. The discussion should not suggest that nonlocality alone removes the obstruction.

Suggested replacement for the start of 866:

```latex
Within this $SU(6)$-invariant class, changing the spatial
or angular-mode dependence leaves only one independent
channel structure. Probes invariant only under
$SU(2)\times SU(3)$ can have additional channel structures.
```

Keep the ten-versus-seven dimension statement and the open status of recovering both blocks.

### A8. Definition of channel space and shorthand (511; 589–595; 739; 747; 845)

`tr_E` appears before E is defined in the current subsection. Introduce `E=C^N tensor C^K` and take M,P in End(E), using I=(j,a) to match the row convention. `Z_alpha` and `Z_{alpha,F}` are both used without an active local abbreviation. Explicitly relate them to `Z_alpha^(Lambda_F)` or harmonize to the latter. Appendix A separately defines a bosonic Z_alpha, so the sector qualification matters.

### A9. Falling factorial (717)

Use the finite product `(L)_r=prod_{j=0}^{r-1}(L-j)` and say it is zero when r>L for integer L. The Gamma quotient otherwise needs a reciprocal-Gamma/continuation convention at poles. Appendix D already gives the product form. The current three-feature collision expansion at 615 is correct and should not be reverted.

### A10. Scope of the current construction (628)

“Our construction is thus limited to this current algebra only” conflicts with the charged readouts explicitly constructed in Section 3. Replace with:

```latex
The bilinears generate the parent current algebra.
Section~\ref{sec:quantized_neural_transport} develops
charged readouts built from the same fermionic fields.
```

### A11. Stress-current notation (1430; 2551)

The grouped expressions `{J^X}^3` and `J^X{}^3` avoid some TeX syntax errors but still place two independent labels as successive superscripts. Define `J_X^3` as the Cartan current in presentation X and use it consistently in the two definitions of U_X. This is a notation correction, not a changed observable.

### A12. Discussion conflates commutator leakage and the affine cocycle (1719)

Equation 1515 controls the finite one-particle commutator defect; it does not establish preservation/failure of the affine central term. The main text correctly makes this distinction at 1522. Replace the relevant sentence with:

```latex
Isometric mode reduction preserves the retained CAR
but generally changes the current commutators. The
affine central term requires a separate check of normal ordering.
```

## B. Section 5: specification and interpretation

### B1. Ordered-triple test splits versus symmetric inputs (1574–1581; 1689–1706)

The displayed feature map is invariant under every permutation of its three inputs. Thus permuted primary triples give identical predictor features. Because all representatives are included, the same issue survives the orbit-level aggregation. Holding out ordered orbit triples alone does not ensure distinct inputs between fitting, validation and test sets.

This is a verified property of the architecture, not proof that a particular saved split has overlap. Inspect the actual partitions by unordered multisets of orbit labels and report whether groups cross partitions. Also specify source-to-target partition transport under each correspondence. A manuscript-only audit cannot establish that these checks passed.

There are 10 unordered multisets for 3 labels and 35 for 5 labels, compared with 27 and 125 ordered triples. These are counts of possible symmetry classes, not a reconstruction of the actual split.

If symmetry-equivalent groups cross partitions, preserve the numerical results but qualify them as tests on held-out ordered triples. Stronger claims about previously unseen predictor inputs require a grouped-split evaluation. Do not silently relabel the completed experiment as that stronger test.

### B2. Source/target split and model selection (1579; 1689)

The source and target partition relationship is insufficiently explicit. State whether the source teacher was fitted on the true counterparts of target test triples. The text explicitly excludes test triples from checkpoint selection but must also unambiguously specify their exclusion from fitting where intended. Explain which labels or teacher predictions define target checkpoint-selection MAE. Supply exact integer 60/20/20 counts for 27 triples and how rounding is done. State whether five split seeds times five initialization seeds means 25 fits per theory in the first experiment; the separate experiment uses one initialization per split.

These are requests for the existing protocol, not proposed changes to it.

### B3. Symmetric model on a nonsymmetric target (1581; 1706)

Keep this limitation. A clearer statement is:

```latex
The predictor assigns the same output to every permutation
of its three inputs. The five-orbit fusion target does not
have this symmetry, so this architecture cannot fit all of
its entries exactly. We retain the architecture used in the
reported comparison.
```

Do not replace the target by a dual-adjusted symmetric tensor without rerunning and separately reporting that different task.

### B4. Selection and uncertainty (1664; 1683)

The source-accuracy eligibility threshold is not given numerically, nor are the selection scores of all four pairs. Report both. The 95% intervals lack a method and resampling unit. Specify whether uncertainty is across independent fits/splits and how reused label permutations are clustered or averaged. A point difference of about .002 inside a .02 margin is not, by itself, a demonstrated statistical equivalence result. Use descriptive “the displayed means differ by ...” unless an appropriate uncertainty analysis supports equivalence.

### B5. Constant baselines use the wrong scoring set for direct comparison (1677–1683)

The transfer table excludes calibration entries (25/27 and 122/125); the constant baselines are computed on all 27 and 125 entries. Recompute the baseline on the same scored subsets or clearly label it as a full-table descriptive baseline. This does not itself overturn the qualitative comparisons. Based only on the supplied counts, the five-label excluded-set zero baseline lies between 50/122 and 54/122, still above .3422 and below .4816. Actual identical-mask baselines are the appropriate reported values.

### B6. Alignment enumeration and random identification (1642–1657; 1664)

Specify whether random observations are sampled with or without replacement, the distribution over possible alignments, and the rule for success modulo automorphisms. Clarify the quantifiers in the minimum m_* (one fixed separating set versus adaptive queries). Explain how Greedy obtains its queried entries and what information it is permitted to use. An exhaustive optimal set and a greedy query strategy are not automatically the same procedure.

### B7. Compression reproducibility (1555; 1588–1619)

The text refers to “stated” cutoffs and observables that are not actually specified sufficiently. Supply from the numerical records:

- reference mode content and M; meaning of m_- and m_+;
- charged observables, block channels and insertion/cross-ratio points, weights, fitting/evaluation partitions, and D;
- exact definitions/denominators for the two residuals reported as one;
- the O9 network and its map to an orthogonal projector, optimizer settings, seeds and budgets;
- the feasible rank and data access of the proxy, and what “all available nodes” means;
- the identities of the reported parameter-count ranges and failed initializations.

The current manuscript supports reported comparison values, not independent reconstruction of their full protocol. Do not invent these details.

### B8. Projector distances and score notation (1592–1608)

Define the score as eta_gap throughout: the equation says eta while text and table use eta_gap. State the norm for the distances 3.35 and .65. For orthogonal projectors an operator-norm difference cannot exceed one, so 3.35 must use a different norm or normalization; the source does not identify which. If Frobenius was used, write the F subscript after confirming the record. Keep the explicit warning that the proxy is not a proven optimum.

### B9. Grading-shell scan (1615)

Define the grading operator h, the U(1)_h action, and complete versus partial shells. Identify whether the counts are Hessian eigenmodes, a complete basis, or sampled tangent directions. No negative curvature among sampled directions is weaker than a positive-semidefinite Hessian. Keep the present limited “tested” scope unless the full spectral statement is documented.

### B10. Narrative structure (1495–1706)

The current order switches repeatedly: compression theory, transfer theory, compression protocol, fusion protocol, compression results, then transfer results. Group intact blocks rather than cutting them:

- Mode compression: 1495–1538, 1553–1555, 1586–1619.
- Fusion-label transfer: 1541–1548, 1557–1581, 1621–1706.

Use separate subsections for those two studies. Preserve the algebraic-count and alignment tables in the main text. Keep labels referenced elsewhere when moving blocks.

### B11. Local phrase replacements

- 1546: “specified semantic labels” -> “simple-current orbit labels”.
- 1548: “a certified correspondence” -> “the exact level--rank correspondence”; method names in tables may remain Certified/Blind.
- 1558: “semantic-learning dataset ... algebraic primary triples with fusion targets” -> “The prediction task uses triples of integrable representations, labelled by their orbit-averaged fusion multiplicities.”
- 1590: “on the campaign's loss scale” -> reference the explicitly defined compression loss once supplied.
- 1608: “campaign precision” -> “unrounded losses”.
- 1619: “Neither proxy is a certified capacity floor.” -> “Neither reference fit is a proven lower bound on the loss.”
- 1683 final sentence -> “Once the correspondence has been recovered from target observations, the two methods have similar reported errors. The exact correspondence avoids those calibration observations.” This is descriptive, not a replacement for uncertainty analysis.
- 1706: delete the catalogue of untested extensions; retain the concrete statement that no weights or sampled fields are transferred and the target-symmetry limitation.

## C. Section 6: synthesis rather than another inventory

### C1. Keep the existing result structure

The Discussion appropriately revisits the main constructions and their limits. Repetition here is not intrinsically a defect. Do not remove it wholesale or compress it into a list of caveats.

### C2. Add the missing substantive synthesis (after 1715)

The direct/coset mechanism is a main result but receives little explicit attention in the Discussion. A useful addition is:

```latex
In the stress-tensor comparison, much of the coset
error is already present at infinite width. The parent
and denominator contributions retain different regulator
corrections, so their subtraction does not remove the bias.
```

Tie this interpretation to the actual supporting calculation once the denominator prescription/evidence issue is resolved.

### C3. Make the state-space opening concrete (1717)

Replace only the first sentence with:

```latex
Angular projections of the fermionic neural fields
determine the mode pairing used in the CAR/Fock construction.
```

Avoid duplicating that sentence in the following clause. Retain the distinction between tested finite-grade sewing and the unproved direct neural-to-block identification.

### C4. Use previously defined terminology (1721)

Replace “cominimal labels” by “simple-current orbit labels”; the former is introduced only here. “Primitive fermion channel count” can be “number of elementary fermionic channels”. Both phrases should describe the objects already defined in Section 5.

### C5. End on the unresolved comparison (1723)

Keep the opening statement of the analytical problem. Replace the final broad commentary with a concrete numerical question, e.g.:

```latex
A complementary numerical question is whether either
presentation is preferable when approximation error and
sampling uncertainty are compared at equal measured
computational cost. The present equal-width and finite-rank
comparisons do not settle that question.
```

This is a targeted ending, not a proposed rewrite of the whole Discussion.

## D. Appendix D: mathematical scope, definitions and prose

### D1. Overall scope (2692)

Replace the opening metacommentary with:

```latex
This appendix derives finite-width moment bounds for
the fermionic ensemble and examines their regulator
dependence. It then compares the limiting parent Ward
identity with KZ transport in the row and column sectors.
```

### D2. Expectations and regulator notation (2695–2746)

Use Lambda_F, epsilon_F and Theta_F, or explicitly declare local abbreviations. Use E_calW for expectations of C_L and P_L,r, reserving E_W for one frequency as in Section 2. Define c(W) as the antisymmetric contraction matrix on the selected readouts. The Bessel bound at 2706 should use `mathrm J_n` to distinguish it from currents.

The bias and variance constants in Proposition D.1 are consistent with repeated-index counting and the complex-valued Efron--Stein estimate. Do not change them merely to shorten the proof.

### D3. Fixed moments versus descendant quantities (2706)

The proposition directly bounds a Pfaffian of bounded elementary entries. General fixed-grade Gram and charged three-point entries can be linear combinations with coefficient factors and differentiated/mode-normalized features. Say explicitly:

```latex
Applying the bounds term by term gives convergence for
any fixed finite family of polynomial mode observables,
including fixed-grade Gram and three-point entries.
The constants then also depend on their polynomial
coefficients and degrees.
```

No uniform-in-grade or uniform-in-regulator conclusion follows. Preserve those qualifications.

### D4. Hermitian regularization versus chiral sewing (2708–2713)

The resolvent bounds are correct for Hermitian G,H. Introduce them as a separate numerical stability statement and say that this regularized Hermitian inverse does not replace the complex-bilinear sewing form of Section 3. “Positive null regulator” can be “a fixed regularization parameter tau>0”. Stable rank and a positive gap remain necessary for taking tau to zero.

### D5. Complex covariance convention (2732–2737)

Define

`Cov_W(X,Y)=E_W[XY]-E_W[X]E_W[Y]`

explicitly, with no complex conjugation. This differs from the absolute-square variance in D.1. Relate c_W(d) to s_W(z,w). Define chi_i^A=chi_L^A(z_i) before using that abbreviation at 2727.

### D6. Missing invariant-tensor definitions (2748)

Define the direct/exchanged tensors u_n and v_n, for example through Kronecker contractions in `F_n tensor F_n tensor bar F_n tensor bar F_n`. U=u_N tensor u_K and V=v_N tensor v_K should be reserved for the parent tensors. In the proof at 2809, use u_n,v_n when discussing a single su(n) factor; the same U,V currently denote different tensor spaces.

The UV coefficient and dilation homogeneity agree with the one-feature angular integral. Keep the nonzero-separation conditions d,e,d+e,d-e and the range 0<alpha<1. State that the joint-width condition concerns generic insertion configurations where the coefficient does not vanish.

### D7. Current modes and the primary-state hypothesis (2768–2780)

Use `mathcal J_m(A)` for a mode and `mathcal J_{-1}^{R,a}` for the descendant current, consistently distinguishing mode number from matrix/current index. State that |v> is a row affine-primary state and that t_N^a denotes the zero-mode action on it. Define the identity factor in the central term or state it is suppressed.

The decomposition in 2782–2783 is an exact algebraic decomposition for specified insertion functionals; it is not an independently evaluated finite-neural KZ residual. Replace “bookkeeping” by a direct explanation of what each term checks.

### D8. Separate the two four-point problems (2788–2827)

The generic 2x2 matrices apply to external fundamentals and antifundamentals, not arbitrary KZ representations. Introduce the `(F_n,F_n,bar F_n,bar F_n)` sectors and charges `(1,1,-1,-1)` explicitly. This explains why their U(1) factor differs from that of the six-channel `(1,1,2,2)` charged construction.

Add paragraph headings such as “Fundamental four-point pairing” before 2788 and “The six-channel charged configuration” before 2818. State that the latter returns to Section 3's external representations. The constant Pi in the factorization of D is distinct from the constant bilinear P used in Section 3.

### D9. Explicit pairing algebra: checked and retained (2790–2827)

Symbolic substitution of the displayed generic residues gives

`D'-(f'/f)D-A_N D-D A_K^T = 0`

identically. Solving both displayed six-channel residue conditions gives P proportional to diag(1,-1). The nondegeneracy statement should concern a nonzero solution (the zero matrix also solves the homogeneous conditions).

In the proof, avoid using a both for the scalar 1/(NK) and for the summed generator index. Change the generator dummy index to A. Retain the fixed simply connected domain, branch of f, and invertible fundamental-matrix hypotheses.

### D10. Closing remark (2830–2833)

The present remark is explicitly conjectural and should remain so. A clearer title is “Direct neural sewing remains open”. Replace “grade-independent spectator factors” with a definition of the factors (other current sectors and their normalization) or omit that prediction if it is not used. Suggested conservative text:

```latex
\begin{remark}[Direct neural sewing remains open]
\label{rem:af6_conditional_factorization}
The preceding pairing identities concern the limiting
affine blocks. Identifying them with charged neural
correlators at all grades requires compatible probes,
normalized three-point couplings and matching null
quotients, together with control of the limiting
correlations. These steps have not been established
for the neural charged functionals considered here.
\end{remark}
```

Retain one sentence clarifying that parent-field corrections are not measured residuals of individually identified neural WZW blocks; do not repeat the same caveat twice.

## E. Whole-manuscript dependencies and source integrity

### E1. Missing promised denominator prescription (987; 1034–1047; Appendix A 1735–1822)

Appendix A provides general Wakimoto currents and the parent stress, but no explicit recipe for the finite denominator affine normal products promised at 987. The finite neural coset stress depends on that recipe. Restore a finite differential-polynomial coefficient-extraction prescription, and verify the saved numerical implementation against it. A reference to standard continuum Sugawara theory alone does not specify the finite readout used in the experiment.

Do not insert an invented polynomial or assert implementation agreement without the source record.

### E2. Introduction claims needing source reconciliation (175–179)

The SU(3)_2 order-of-magnitude comparison and 3.66/11.66 ms individual-network timings are not documented by the current Section 4 tables. The current timing table is for ensemble evaluations at L=256, a different workload. Supply the actual supporting result/method or remove the orphaned numbers. Do not silently substitute one timing experiment for another. The claimed direct/coset ordering reversal under sharing changes likewise needs an identifiable result; Appendix B documents sharing choices, not that particular ordering comparison in a displayed table.

### E3. Universal ordering versus scoped observations (179; 1264; 1270)

“The direct construction always outperforms the coset one” conflicts with the subsequent limitation to tested observables and settings. Use “In the reported benchmarks ...” and identify the tests. Keep the useful mechanism explanation and the explicit limit on its scope.

### E4. Remaining methods gaps in Appendices B/C

- 1999: supply the mixed covariance/asymptotic argument supporting the exceptional ISS continuum claim, or a precise source location.
- 2003: provide the numerical search rule and exact 64/16 point sets or a reproducible source for them.
- 2335: identify the three parameter directions used for the nearby-rank check.
- 2422–2425: state the objective/update rule for the separate forty-step calculation.
- 2504–2532: define the current component, insertion points, translation, Ward residual and normalization.
- 2567–2614: write formulas for the three estimators and identify the integrated and sampled variables/control term.
- 2620: define the observed RMS and the associated sampling record; distinguish it from the population bias B_X.
- 2674: supply the CPU model and the two floating-point type names. Do not infer them from the 53-bit mantissa statement.

### E5. Missing scalar-cumulant reference can be repaired explicitly (2542–2547)

The active `app:fw_mixed_cumulants` reference has no target. The definitions already present in Section 2 yield the missing calculation. At the origin, for distinct scalar species with independent Gaussian amplitudes and common frequencies, write `Z_beta=Z_beta^(Lambda_B)` locally. Then

```latex
\begin{align}
\kappa_{\rm shared\ phase}
 &=\frac{6Z_\alpha Z_{-\alpha}-4Z_0^2}{L},\\
\kappa_{\rm independent\ phases}
 &=\frac{4(Z_\alpha Z_{-\alpha}-Z_0^2)}{L}.
\end{align}
```

The difference is `2 Z_alpha Z_-alpha/L`. These follow by conditioning on frequencies/phases: the cross-species fourth cumulant is the covariance of the two conditional scalar variances. Use E cos^2(delta)=1/2 and E cos^4(delta)=3/8. With the manuscript's cutoffs, damping, alpha=1/2 and L=4096, direct radial integration gives 3.1557800895, 2.0894901611 and 1.0662899284, matching the quoted values. This is an independently derived repair, not a claim that the absent appendix was found. Remove the unresolved reference after inserting the local derivation, or restore the actual earlier appendix instead.

### E6. Static source findings

- Duplicate label `fig:fw_tt_W_R1`: 1204, 2903.
- Duplicate label `fig:fw_tt_C_R1`: 1211, 2910.
- Duplicate label `tab:charged_projector_fits`: 1609, 1610.
- Undefined reference `app:fw_mixed_cumulants`: 2547.
- Six active author-note calls on four lines: 1075, 1158, 1159, 1277.
- Acknowledgment placeholders at 1725.
- Brace and environment nesting checks pass after comments are removed. This is not a TeX compilation.

Repeated figure panels may be useful; rename their later labels rather than automatically deleting the panels. The two later figures occur after the bibliography command; verify their final placement in a complete build. Their captions retain “asymmetric draft ghosts” and references to subcaption intervals that are not supplied in the visible TeX subcaptions (2893). Restore precise architecture references and verify those visual annotations against the actual figures.

### E7. Small grammar/notation repairs

| Lines | Current problem | Minimal correction |
|---|---|---|
| 158 | “identities in idealized Gaussian free field” | “identities in the limiting Gaussian free-field theory” |
| 168 | “further enrich this identification” has no clear referent | “We also vary the neural parameter distribution.” |
| 175 | Semicolon before “distinguishing” creates a fragment | Use a comma, or begin “We distinguish ...” as a new sentence. |
| 179 | “prefered” | “preferred”; scope the claim as in E3. |
| 202 | “The bias and incomplete cancellation ... is identified” | “An analytic decomposition identifies the parent bias and the incomplete cancellation of regulator corrections.” |
| 294 | “Although, finite-width ...” | “Finite-width higher moments nevertheless depend on alpha.” |
| 404 | “Wick ordering, which ... are defined” | “Wick ordering, which ... is defined”. |
| 475 | “optimal regulator-removal path” unsupported optimality | “regulator-removal path used below”. |
| 503 | Branch independence attributed to the square of either feature | Attribute it to the paired common factor `(sqrt(2W))^2=2W`. |
| 605 | Comma splice, and undefined quantitative “substantially” nearby | Split the sentence; describe finite-width correlator corrections without a general magnitude claim. |
| 607 | “which sits above the first-order pole” | “The Lie bracket in the simple-pole term ...”. |
| 651 | “independent signed Wick contraction tell us ... should hold” | “Signed Wick contraction gives ...”. |
| 683 | last zero anticommutator switches k to l | use k consistently. |
| 693 | “Finally, we conclude this section with the following remark.” | Delete only this announcement. |
| 830 | “Note that, charge balance ...” | “Charge balance ...”. |
| 1010 | “acts on the same subspace” does not explain trace factor | “Tracing over the three-dimensional factor gives ...”. |
| 1064 | semicolon before “with an emphasis” | comma or a new sentence. |
| 1163 | repeats unchanged width/parameter count stated in 1161 | delete 1163. |
| 1177 | “complex deviations are squared” | “squared moduli are averaged”. |
| 1258 | “It becomes natural to expect ...” repeats established limit | delete final sentence. |
| 1301 | lambda denotes pattern/configuration pair, not configuration alone | “For each operator pattern and configuration, indexed together by lambda ...”. |
| 1312 | `$52*2=104$-component` | “a 104-component real vector”. |
| 1538 | D no longer linked to N_max after editing | add “D=N_max in the notation of Section 3”. |
| 1657 | “classes counts” | “the column headed ‘classes’ counts ...”. |
| 1689 | semicolon introducing 36/20 fragments | colon or parentheses. |
| 1721 | undefined “cominimal” | “simple-current orbit”. |
| 1933–1934 | theta_W is defined on a complex point but receives (r,theta) | write theta_W(z-w), theta_W(z+w), or define the polar shorthand. |
| 2300 | “at a representative finite-width result” | “at a representative finite width”. |
| 2620 | “does not a guaranteed coverage statement” | “does not provide a coverage guarantee”. |
| 2681 | missing spaces after `$3L$` and `$38L$` | insert spaces. |
| 2955 | “Color represent”; R_1 versus R^1 | “Colors represent”; use R^1 consistently. |

## Checks that support retaining the mathematics

The local audit confirmed, without rerunning the experimental campaigns:

- the displayed three-feature collision coefficients and reported MAE differences;
- the compression commutator defect and its stated Hermitian bound;
- the generic fundamental Ward matrix identity and the six-channel pairing solution;
- the condition-number values from the printed extreme singular values;
- the factor-of-two feature-Casimir convention;
- the recovered scalar-cumulant formulas and their three numerical values.

Appendix D's fixed-moment estimates, exclusion-factor argument and fixed-tau Hermitian resolvent bounds are consistent under their stated boundedness/Hermiticity hypotheses. This does not certify all-grade neural sewing, all numerical protocols, or missing implementation dependencies.

## Recommended order of revision

Correct A1–A6 and the source-label defects first. Resolve the Section 5 split/protocol questions and the finite denominator prescription from existing records next. Then group Section 5's two studies and apply the localized Appendix D and Discussion revisions. Leave the established Introduction reader guides and useful qualifications in place.
