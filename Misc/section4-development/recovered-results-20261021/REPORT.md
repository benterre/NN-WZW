# Recovered findings: direct Wakimoto, parent/coset, and neural approximation geometry

Recovered on 21 October 2026 from the working directory and all locally available Git branches. This is an evidence review, not a new numerical experiment or a claim that the whole WZW program is complete.

The main result you remembered is present: **the tested direct and parent/coset constructions agree on limiting physical current/stress observables, but their chosen finite approximation families have different response ranges, conditioning, fluctuations, and measured task costs.** The strongest direct comparison is the September same-theory study, not a comparison between bare SU(2) at level three and bare SU(3) at level two.

I independently recalculated the response singular values and range containment from the saved Jacobian arrays, and timing averages from the six saved worker records. They reproduce ranks 2 and 8, range-containment residual \(6.93\times10^{-15}\), and cost ratio 3.11572894. I did not rerun training, timing, sampling, scientific test suites, or remote progress checks. The [recovery audit](evidence_audit.json) records source hashes, calculations, historical test records, and the provenance of fourteen documents recovered from another branch.

## 1. Where the results were found, including the missing history

| Git checkpoint | Contribution | Evidence available now |
|---|---|---|
| d281577, 6da984e, 5569645, b4ec955, 9f3d37e | Initial architecture geometry, equal-budget controls, higher currents, and consistency review | [AG6 review](../level-rank-metric/ag6_review/REPORT.md), [Phase 1 report](../level-rank-metric/PHASE1_REPORT.md) |
| 8d2bb41, bf7e8ea | Target geometry, stable block prediction, neutral CAR subspace fitting, and higher-current measurements | [Phase 2b report](../level-rank-metric/phase2b/PHASE2b_REPORT.md), [Phase 2c report](../level-rank-metric/phase2c/PHASE2c_REPORT.md) |
| 6aab579, 10b5034 | Actual direct/parent Wakimoto implementation, distance, response geometry, calibrated comparison, and CPU cost | [Same-theory report](../level-rank-metric/same_theory/REPORT.md) |
| b75ef26 | Finite-annulus/manuscript reconciliation and sampled cost at matched precision | [Finite-annulus report](../level-rank-metric/same_theory/finite_annulus/REPORT.md) |
| ddc4906, 895739e, cbf98f4 | Affine sewing, charged compression/training, final interpretation, Hardy criticality | [Recovered claim ledger](history/FINAL_CLAIM_LEDGER.md), [charged-training interpretation](history/CHARGED_TRAINING_FINAL_INTERPRETATION.md), [same-theory addendum](history/SAME_THEORY_ADDENDUM.md) |
| 293b780 | Exact finite-width coefficients and alpha-dependent direct/parent comparisons | [Finite-width report](../level-rank-metric/same_theory/alpha_finite_width/REPORT.md) |
| 671252b and September 22 gallery commits | Multirank generalization, noise, depth, allocation, learning, and dense maps | [Multirank report](../level-rank-metric/same_theory/multirank/REPORT.md) |
| Working-directory work, October 1 | Independent Wakimoto sign and normal-product audit | [Sign audit](../../../02-neural-architectures-and-affine-current-algebras/REPORT.md) |
| Working-directory work, October 12–13 | Fresh manuscript-formula alpha/width maps and scalar-phase correction | [Recent implementation](../width-alpha-analysis/README.md), [results and correction](../width-alpha-analysis/RESULTS.md) |

The current branch is codex/same-theory-wakimoto, at 16542bc when inspected. The September 17 closure documents exist on another reachable history line at cbf98f4 and are absent from this checkout. Their recovered copies have exact Git bytes and a commit/blob/SHA-256 manifest. Existing code and evidence were not reset or overwritten.

Two tracked report paths are deleted locally: phase2b/REPORT.md and phase2c/REPORT.md. Their substantive reports remain available under PHASE2b_REPORT.md and PHASE2c_REPORT.md. The recent width-alpha-analysis directory is untracked in the current Git status; its October work must therefore be inspected in the working directory rather than inferred from the September commit log.

## 2. Which architectures were compared

Use \(n\) for the physical matrix size, \(K\) for affine level, \(m\) for network width per elementary pool, and \(S\) for independent draws. Historical reports use different symbols; the recent heatmaps use N for width.

The principal earlier pair was:

| Property | A: direct | B: parent/coset |
|---|---|---|
| Physical sector | SU(2) at level 3 | The same SU(2) at level 3 |
| Actual auxiliary implementation | SU(2) level-3 Wakimoto | Full recursive SU(6) level-1 Wakimoto |
| Elementary pools | 1 boson, 1 beta/gamma pair | 5 bosons, 15 beta/gamma pairs |
| Physical currents | Direct Wakimoto polynomials | Parent generators \(t^a\otimes I_3\) |
| Denominator | None | SU(3) level-2 currents from \(I_2\otimes T^A\), in that same parent |
| Stress | Canonical quantum Wakimoto stress | Parent stress minus the affine-normal-ordered denominator stress |
| Covariance calibration parameters | 2 | 20 |
| Main finite feature law | Independent elementary species pools; each ghost pair internally coupled | The same independence rule |

The relation is
\[
\operatorname{Com}\!\left(L_2(\mathfrak{su}(3)),L_1(\mathfrak{su}(6))\right)
\simeq L_3(\mathfrak{su}(2)),
\]
with the stated simple integrable vacuum-algebra conventions. The parent can contain extension sectors, so it is not identified with an unrestricted bare tensor product. Bare SU(3) at level 2 is a different current theory, used in the separate level-rank block studies.

The old alpha-zero radial law was proportional to \(e^{-\epsilon p}dp/p\) on a finite annulus, with uniform angle and canonically compensated Fourier features. Later September alpha studies changed the radial power while preserving elementary covariances. They retained independent species pools and the same direct/parent readouts.

The October implementation is a fresh implementation of explicitly supplied SU(n) formulas. Its main ensemble shares frequencies across scalar and ghost species; the October 13 paper convention also shares scalar additive phases. Its independent-pairs control has independent species banks and scalar phases. A beta/gamma pair remains coupled. It offers three regulator shapes and scores individual correlator population bias against continuum benchmarks. It does not import the old study. Thus the old response spectra and cost ratios cannot be assigned to the recent heatmaps without a new measurement of their actual family, estimator, and task.

Sources: [same-theory construction, sections 2–3](../level-rank-metric/same_theory/REPORT.md), [convention ledger](../level-rank-metric/same_theory/finite_annulus/CONVENTION_LEDGER.md), [October architecture and phase conventions](../width-alpha-analysis/README.md).

## 3. What physical equivalence was actually checked

The common bank contains 13 ordered operator patterns at four separated complex configurations: 52 complex, or 104 real, entries. It includes current two-, three-, and four-point functions, TT, TJ, and TJJ. Fixed engineering factors remove known coordinate powers while preserving absolute normalization. The metric is \(W=I_{104}/104\), with no separate fitted whitening for A and B.

The distance is
\[
d(A,B)^2=(m_A-m_B)^TW(m_A-m_B).
\]
This is a pseudometric on implementations and a metric after quotienting by equality of the selected observable data. Equality on a finite bank is not a complete-CFT identification theorem. A proposed countable extension needs separating probes and reconstruction assumptions; metric completeness additionally needs closure of the observable image.

The executed evidence is:

| Check | Saved result |
|---|---:|
| Literal Wick-diagram A/B bank distance | \(3.8602\times10^{-14}\) |
| Independent holomorphic OPE evaluator distance | \(7.3270\times10^{-15}\) |
| Correctly transported auxiliary rescaling | \(5.0553\times10^{-14}\) |
| Parent, denominator, physical central coefficients from the canonical construction | 5, 3.2, 1.8 |
| Grade 1 word dimension / Gram rank | 3 / 3 |
| Grade 2 | 9 / 9 |
| Grade 3 | 22 / 22 |
| Grade 4 | 51 / 42 |
| Largest grade-4 A/B Gram entry discrepancy | \(1.42\times10^{-13}\) |

The expected grade-four vacuum integrability null decouples numerically. Its norm is below \(4\times10^{-13}\), and overlaps below \(5\times10^{-14}\), under the recorded thresholds. These are entry and mode-action comparisons, not matching Gram spectra alone. All-grade interpretation uses the simple-integrable-algebra assumptions, rather than an all-grade numerical computation.

The parent coset stress and physical Sugawara stress are equal in the simple physical current quotient. Their difference is not identically zero as an auxiliary Wakimoto polynomial. This distinction later becomes important for finite stress readouts.

For noisy estimates, squared distance includes a noise trace: independent unbiased errors add \(\operatorname{tr}[W(\Sigma_A+\Sigma_B)]\), with cross-covariance corrections for paired estimates. A confidence interval containing zero does not prove equivalence; a noise-subtracted squared distance can be negative and is not itself a metric.

Sources: [physical distance and descendants](../level-rank-metric/same_theory/REPORT.md), [distance artifacts](../level-rank-metric/same_theory/results/distance_pilot/results.json), [source implementation](../level-rank-metric/same_theory/freefields.py).

## 4. Why agreement of two-point functions was insufficient

Several deliberately altered readouts are detected with the physical map held fixed:

| Modification | Fixed-bank distance |
|---|---:|
| A current derivative coefficient +1% | 0.0403613 |
| B current derivative coefficient +1% | 0.0807225 |
| A boson-dependent current coefficients +1% | 0.391978 |
| Add dimension-one pq to one A current, coefficient 0.01 | 0.0627970 |
| A stress background coefficient +1% | 0.00435224 |
| A ghost contraction +1% | 0.169429 |

These controls test the fixed observable interface; they do not imply a uniform positive distance gap for every wrong model. Distances vanish continuously as perturbations vanish.

The stronger control uses Gaussian currents formed from existing parent bosons:
\[
J_\vartheta^a=\cos\vartheta\,J^a+\sin\vartheta\,G^a,
\qquad
\langle J^aG^b\rangle=0,
\qquad
\langle G^aG^b\rangle=\langle J^aJ^b\rangle.
\]
At angle 0.1 every current two-point entry agrees within \(2.3\times10^{-15}\), yet mixed-third, fourth-current, and full-bank distances are 0.0158174, 0.0240198, and 0.0146549. The proposed currents fail affine closure. An invertible constant current-basis change preserves closure, so it cannot repair this example.

The later finite-annulus check qualifies the control: it is exactly covariance matched in the continuum, but the controlled finite-annulus two-point mismatch is \(3.80\times10^{-6}\). Its separate mixed-three-current discrepancy there is 0.0223722, versus 0.0223691 in that check's continuum configuration. These are different probe summaries from the earlier sector RMS values.

An older orientation-reversal example is only a fixed-map convention control. It should not be described as intrinsic inequivalence after allowing all appropriate maps.

Sources: [control definitions and tables](../level-rank-metric/same_theory/REPORT.md), [covariance-matched artifacts](../level-rank-metric/same_theory/results/covariance_matched/results.json), [finite-annulus summary](../level-rank-metric/same_theory/finite_annulus/results/summary.json).

## 5. Local response and approximation geometry

The trainable variables are real log covariance scales \(\eta_s\in[-0.3,0.3]\), one per boson or ghost-pair sector. Current coefficients, physical embedding, background charge, and quantized level stay fixed. These are calibration families of approximate observables, not continuous moduli of an exact WZW theory.

The literal compiled expectation has the form
\[
\mu_R(\eta,\epsilon)=\sum_d c_db_d(\epsilon)
\exp\!\left(\sum_s n_{ds}\eta_s\right).
\]
Here \(d\) indexes actual Wick diagrams and \(n_{ds}\) counts contractions of elementary sector s. Differentiation gives its actual expectation Jacobian, including the stipulated law and Wick-subtraction dependence. It is not a Jacobian with respect to untrained random integration atoms.

With \(D=\partial m/\partial\eta\) and a declared positive parameter metric M:
\[
g=D^TWD,\qquad
H=W^{1/2}DM^{-1}D^TW^{1/2}.
\]
For metric gradient flow and scaled residual r, \(\dot r=-H(\eta)r\). Replacing H by its initial value is a local approximation. In the metric-scaled SVD, the left singular vectors give accessible output directions, squared singular values give local rates, and residual outside that range is inaccessible at first order.

For an attainable displacement with singular coordinates \(b_j\), the minimum local parameter cost is \(\sum_j b_j^2/s_j^2\). If the target has a perpendicular component, that sum only prices its accessible projection. Ridge bias also depends on target mass in slow modes, not just rank or the largest eigenvalue.

The exact-point measurements, independently reproduced from saved arrays in this recovery, are:

| Quantity | A | B |
|---|---:|---:|
| Number of covariance parameters | 2 | 20 |
| Observable response rank | 2 | 8 |
| Nonzero singular values of \(W^{1/2}D\) | 25.4716, 2.16834 | 67.8694, 5.30778, 1.25619, 0.666625, 0.147585, 0.0776171, 0.0354046, 0.00106939 |
| Condition number of H on its nonzero range, M=I | 137.993 | \(4.02785\times10^9\) |

Both principal angles between A's two-dimensional range and B's range are below \(4\times10^{-13}\) degrees. An explicit unit displacement in B's additional range has inaccessible squared fraction approximately 1 for A and \(1.27\times10^{-31}\) for B. B therefore supplies more approximation directions, together with very slow directions in the declared metric. The rank-eight claim is local: B's measured rank rises to 9 and 10 in displaced discovery fits.

For the first matched discovery start, initial error is 0.0437045. A has 99.8871% of target squared mass in its slower discovery mode; B has 98.9636% in its fastest, plus small contributions in slow modes. Local inaccessible fractions are \(4.20\times10^{-5}\) and \(1.20\times10^{-5}\). Accessible-projection costs are 0.001479 and 0.008431; the saved flags correctly state that these do not attain the whole nonlinear target. At B's finite cutoff 0.01, ridge bias fraction \(7.33\times10^{-4}\) substantially exceeds its inaccessible fraction \(3.29\times10^{-5}\).

Coordinate controls distinguish architecture from optimization convention. Under \(\eta=C\theta\), transport \(M_\theta=C^TM_\eta C\), along with bounds, step constraints, and penalties. For diagonal scales from 0.2 to 5, resetting both coordinate metrics to identity changes H relatively by 9.9472 for A and 2.5072 for B. Correct transport agrees below \(8\times10^{-17}\); sixty-step physical trajectories agree within \(4.1\times10^{-14}\).

Forty ordinary gradient steps at successively smaller perturbations validate the local approximation. At amplitude \(10^{-4}\), relative linearization errors are \(6.10\times10^{-5}\) and \(1.39\times10^{-4}\); kernel drifts are \(3.91\times10^{-4}\) and \(6.42\times10^{-4}\). Errors shrink approximately tenfold when perturbations shrink tenfold. This supports local response analysis, not a globally constant-kernel description.

Sources: [response derivation and measured geometry](../level-rank-metric/same_theory/REPORT.md), [raw response results](../level-rank-metric/same_theory/results/response_main/results.json), [local dynamics](../level-rank-metric/same_theory/results/local_dynamics/results.json), [geometry implementation](../level-rank-metric/same_theory/physical.py), [recovery arithmetic](evidence_audit.json).

## 6. Training, Ward failures, and the actual source of improvement

The earlier campaign retained failed overshoots, constrained stalls, and coarse-cutoff fits. A small held-out bank error did not guarantee correct stress response. At damping 0.000125, raw fitted A/B had new-position relative errors \(8.98\times10^{-4}\) and \(1.71\times10^{-3}\), while tighter TJJ Ward residuals were 6.15% and 48.7%.

The executed repair evaluated and trained through the fixed estimator
\[
m_{\rm ext}(\eta,\epsilon)=2m(\eta,\epsilon/2)-m(\eta,\epsilon).
\]
It cancels a leading linear cutoff term at fixed separated positions. Both evaluations and derivatives are computed. It is a signed estimator, not a new positive finite neural law, and its variance must include covariance between its two evaluations. Applying it only after a raw fit can undo that fit's compensation.

The final original campaign used bounded covariance fitting with penalty \(10^{-6}\|\eta\|^2\), discovery plus calibration, and four matched initial-error scales:

| Worst result across four starts | A | B |
|---|---:|---:|
| New-position relative error | \(3.575\times10^{-7}\) | \(3.151\times10^{-6}\) |
| Entirely excluded-component relative error | \(4.855\times10^{-7}\) | \(3.606\times10^{-6}\) |
| Maximum tighter TJJ Ward residual | 0.0352% | 0.315% |

Both passed the declared joint 1% criterion. A passed the tested stricter 0.1% criterion; a B cost meeting that stricter criterion was not established. Four prospectively frozen random-direction starts then passed without retuning: worst new-bank errors \(2.374\times10^{-7}\) and \(2.101\times10^{-6}\), and closer TJJ residuals 0.0455% and 0.408%.

There was a split correction: historical PhysicalModel.test overlaps calibration in three complex entries. It is a discovery holdout, not independent once calibration is fitted. The final claims use further positions, tighter Ward tests, and nine newly compiled excluded patterns.

The subsequent finite-annulus five-arm comparison is essential to interpretation:

| Controlled-endpoint arm | A fresh relative error | B fresh relative error |
|---|---:|---:|
| Canonical untrained | \(1.93731\times10^{-4}\) | \(3.94481\times10^{-4}\) |
| Raw trained | \(6.93231\times10^{-5}\) | \(1.04871\times10^{-4}\) |
| Untrained extrapolated | \(5.97201\times10^{-9}\) | \(6.43243\times10^{-8}\) |
| Trained through extrapolation | \(4.25676\times10^{-9}\) | \(2.55179\times10^{-8}\) |

Most of that refined accuracy improvement already occurs without training. Training barely changes the tight Ward residuals: approximately 0.0269% for A and 0.2406% for B. A's excluded-component RMS slightly worsens after the extra training. These controlled-endpoint results use a different validation protocol from the original final-fit table; their numbers should not be interchanged.

Sources: [original training and confirmation](../level-rank-metric/same_theory/REPORT.md), [frozen confirmation records](../level-rank-metric/same_theory/results/frozen_confirmation/results.json), [later five-arm comparison](../level-rank-metric/same_theory/finite_annulus/REPORT.md).

## 7. Measured evaluation and complete-task costs

There are several distinct cost claims. Their numerators, workloads, accuracy gates, and estimators must remain attached.

### Deterministic compiled current/stress task

The original accepted task includes current construction, same-parent denominator normal ordering, Wick compilation, matched initialization, training through both cutoffs, 1,000 repeated banks of 52 complex correlators, and one fresh bank. Three fresh sequential workers per model were measured. Reference labels were loaded before the within-worker clock; startup-to-exit includes loading. Separate scientific validation and prior method development were not charged to either model.

| Mean measured seconds | A | B |
|---|---:|---:|
| Current construction | 0.000169 | 0.001564 |
| Denominator normal ordering/reduction | \(2.33\times10^{-7}\) | 0.031798 |
| Wick compilation and fixed metric | 0.001794 | 0.445156 |
| Regulator setup and matched initialization | 0.058444 | 0.132819 |
| All optimizer work | 0.008322 | 0.015137 |
| 1,000 repeated banks | 0.267411 | 0.396787 |
| Fresh bank | 0.012819 | 0.064012 |
| Complete within-worker task | **0.348965** | **1.087282** |
| Including interpreter/import startup | 1.099547 | 1.849255 |

The complete-task ratio is **3.11573**. The repeated-bank phase alone is about **1.484×**, or approximately 267 versus 397 microseconds per bank. Calling the whole-task 3.12 ratio a universal per-forward-evaluation ratio would be incorrect.

A separate earlier warm evaluator pilot measured 151 versus 191 microseconds per one-cutoff forward bank, and 262 versus 573 microseconds including the Jacobian. These are different timing conditions and exclude the full task's setup.

The original compiled bank has 220 diagrams for A and 4,788 for B; numerical buffers total 20,320 and 1,042,816 bytes. Dense diagram-parameter products number 440 versus 95,760. Mean whole-process peaks are 79.6 versus 103.1 MB, including interpreter, libraries and caches. A uses four fit iterations and nine forward/Jacobian calls; B uses five and eleven. These observations explain implementation costs; they are not complexity lower bounds or architecture-optimality theorems.

### Sampled finite Cartan task

The later finite-annulus estimator integrates amplitudes, phases, angles, and independent scalar pools, samples active ghost radial features, retains repeated-feature terms, and evaluates two cutoffs. Its matched gate requires real/imaginary SE at most 0.03 and physical error plus a descriptive 1.96-SE margin at most 0.1.

| Model | Per-pool width | Independent draws | Seconds | Real SE | Error plus margin |
|---|---:|---:|---:|---:|---:|
| A | 2048 | 2048 | 4.4547 | 0.026129 | 0.051593 |
| B | 2048 | 16384 | 363.2995 | 0.028038 | 0.068594 |

The observed ratio is **81.5537**. For this estimator B has nine independent ghost contributions: approximately nine times the per-draw work and nine times the variance, explaining an order-81 cost. This is one observable, one estimator, and chosen allocations. A fully deterministic one-dimensional integral is available for this narrow expectation task and is a legitimate competing method.

### Changing alpha within each representation

The September finite-width extension used a different single-regulator conditional Cartan gate: finite-mean RMS bias at most 0.003 and exact RMS uncertainty at most 0.0015. Alpha 0.48 reduced production CPU cost relative to alpha zero by 2.30× for A and 2.18× for B. Charging width-selection pilots reduced those factors to 1.04× and 1.67×. Offline coefficient derivation and alpha search were excluded from both cost accounting choices. An unresolved short-timer pilot was rejected.

These figures must not be combined into a single compression factor. No complete matched-continuum learning-cost advantage was established.

Sources: [raw six-worker timings](../level-rank-metric/same_theory/results/matched_refined_cost/results.json), [timing source](../level-rank-metric/same_theory/matched_cost.py), [corrected summary](../level-rank-metric/same_theory/results/report_figures/summary.json), [sampled cost](../level-rank-metric/same_theory/finite_annulus/results/summary.json), [alpha cost scope](../level-rank-metric/same_theory/alpha_finite_width/REPORT.md), [arithmetic replay](evidence_audit.json).

## 8. Regulator, normalization, and finite-ensemble qualifications

Canonical normalized currents cannot be silently identified with the old raw code or literal commuting stress. The October 1 exact audit resolves apparently inconsistent historical stress numbers at level three:

| Readout | Twice the calculated identity fourth-pole coefficient |
|---|---:|
| Correct canonical affine-normal-product stress | 1.8 |
| Canonically normalized literal commuting expression with k+2 denominator | 1.72 |
| Legacy normalized expression with k+1 denominator | 2.6875 |

The last two are diagnostics of inconsistent stress polynomials, not alternative WZW central charges. Mean subtraction cannot generate the missing background derivative and correct ghost coefficient. Omitting only the background gives an auxiliary Virasoro stress of c=3, but it fails current primarity. An elementary ghost-sign change requires complete transport of readouts; changing the sign alone fails affine closure. The full nonlinear Wakimoto ansatz is not covered by the pure commuting-bilinear sign obstruction.

Finite annuli also produce real representation differences before width effects. For normalized finite kernels:
\[
C_A=\tfrac52K_2-K_1^2,\qquad
C_B=\tfrac{21}{2}K_2-9K_1^2,\qquad
C_B-C_A=8(K_2-K_1^2).
\]
At IR 0.001, UV 80 and damping 0.1, these Cartan means are 1.40720561 and 1.57701086, although both tend to 1.5 in the continuum. At damping 0.000125 with the same UV 80, they become -7.48476 and -36.65845. Halving damping cannot recover the omitted high-momentum tail. A controlled fine check used UV 1,600,000, where the two damping/UV products are 200 and 100, with explicit endpoint control.

Elementary covariances can agree while finite laws differ. Shared scalar/ghost frequencies give a mixed connected fourth moment \(D/m\); independent pools give zero. A checked example has \(D=-66.3934014-106.9819640i\). The Cartan mean alone does not distinguish those sharing conventions.

At finite width, expectation-level Wick subtraction and feature-conditional Wick subtraction define different observables. The latter can erase repeated-feature effects. The original angular neuron U-statistic targets the infinite-width Gaussian composite expectation; it is not an unbiased estimator of the unchanged finite-network readout.

Sources: [convention ledger](../level-rank-metric/same_theory/finite_annulus/CONVENTION_LEDGER.md), [finite-annulus checks](../level-rank-metric/same_theory/finite_annulus/REPORT.md), [independent sign audit](../../../02-neural-architectures-and-affine-current-algebras/REPORT.md).

## 9. Exact finite-width geometry and alpha dependence

The finite-law engine derives, rather than Monte Carlo fits,
\[
G_R(m,\alpha)=G_R(\infty)+\sum_{j=1}^{J_R}c_{R,j}(\alpha)m^{-j}.
\]
The Gaussian elementary expectation is alpha-independent after canonical compensation, in both chiral and Hermitian covariance. Composite finite means need not be alpha-independent or Gaussian. The parent finite stress retains all 575 terms.

| Observable | Direct A retained powers | Parent B retained powers |
|---|---|---|
| Diagonal JJ | \(m^{-1}\) | \(m^{-1}\) |
| Mixed JJJ | \(m^{-1},m^{-2}\) | Same powers |
| Tested JJJJ and connected versions | Through \(m^{-3}\) | Through \(m^{-3}\) |
| TJJ | Through \(m^{-2}\) | Through \(m^{-2}\) |
| TT | \(m^{-1}\) | Through \(m^{-3}\) |

Some channels vanish exactly. The collaborator's equal-degree statement for the listed current sectors survives; extending it to full parent TT would be wrong.

For the independent-pool Cartan pair:
\[
\mathbb E[d^2J_A^3(z)J_A^3(w)]
=C_A+\frac{d^2S_\alpha+K_1^2}{m},
\]
\[
\mathbb E[d^2J_B^3(z)J_B^3(w)]
=C_B+\frac{9(d^2S_\alpha+K_1^2)}{m}.
\]
The width-correction factor nine is exact for every alpha under these assumptions. Sum-of-position dependence in \(S_\alpha\) demonstrates finite translation effects.

At the main finite regulator (IR 0.03, UV 24, damping 0.3), the original full bank at width 8192 gives:

| Model | Bias at alpha 0 | Bias at selected alpha | Reduction |
|---|---:|---:|---:|
| A, alpha 1.046 | 0.0547445 | 0.00272510 | 20.09× |
| B, alpha 1.040 | 0.311807 | 0.00866797 | 35.97× |

These are width-only RMS biases relative to each model's own Gaussian mean at the same regulator. Continuum RMS errors remain approximately 4.92 and 4.17. Most of that continuum error is regulator error.

At width-bias tolerance 0.01 on the declared power-of-two grid, alpha selection reduces A width from 65536 to 4096, and B from 262144 to 8192. Selected total feature counts are 8192 and 163840. Equal width is not equal resources: A has two pools, B twenty, and four real random parameters per pool feature.

The optimized full-bank gains predominantly improve JJJJ and TJJ. JJ and TT can worsen. At width 8192, JJ RMS rises from \(8.30\times10^{-5}\) to \(4.47\times10^{-4}\) for A and from \(2.56\times10^{-4}\) to \(2.12\times10^{-3}\) for B. A translated-bank defect also increases by about threefold. Aggregate improvement does not establish componentwise accuracy or restored symmetry.

Held-out positions and two moderate new regulators retain substantial gains. On the main fresh 16-pattern bank, reductions are 13.42× and 30.05×. But a controlled regulator-removal path reverses the fixed-alpha ranking. At path parameter 0.003125, width-only errors for alpha 0 versus 1.04 are \(2.05\times10^{-5}\) versus \(5.41\times10^{-4}\) for A, and \(2.24\times10^{-5}\) versus \(5.79\times10^{-4}\) for B. The enormous widths there were analytically evaluated, not sampled.

No tested alpha cancels the entire leading coefficient vector; full-bank bias remains order \(1/m\). A projected real component can cancel its leading term while an imaginary \(1/m\) term remains. The subsequent coefficient calculation predicts width-dependent optima:
\[
\alpha_{*,A}=1.0462542756-0.8652897455/m+O(m^{-2}),
\]
\[
\alpha_{*,B}=1.0397923411-2.6529063094/m+O(m^{-2}).
\]
At literal infinite width all alphas tie for zero width bias. The limiting numbers optimize the leading coefficient, not a uniquely preferred infinite-width law.

Sources: [exact finite-width report](../level-rank-metric/same_theory/alpha_finite_width/REPORT.md), [derivations](../level-rank-metric/same_theory/alpha_finite_width/DERIVATIONS.md), [later mechanism analysis](../level-rank-metric/same_theory/multirank/mechanisms/REPORT.md).

## 10. Multirank laws and admissible architecture changes

The multirank campaign executed coefficients for 29 ordered matrix-size/level pairs, reaching a parent SU(24). Twelve nontrivial core pairs received selected current/stress banks; fifteen extension pairs received Cartan-sector reductions; two identity controls agreed exactly. Selected banks are not exhaustive color tensors.

For a diagonal traceless generator and root weights \(w_{ij}=h_j-h_i\), the tensor embedding repeats each nonzero physical root \(K^2\) times. Therefore root-power tensors and the same-law equal-width Cartan correction are multiplied by \(K^2\). This generalizes the factor nine.

For fixed active-ghost feature budget \(M=\sum_e m_e\),
\[
\sum_e\frac{w_e^2}{m_e}\geq
\frac{(\sum_e|w_e|)^2}{M}.
\]
Continuous widths proportional to \(|w_e|\) attain the bound. Embedding replication multiplies that numerator by \(K^4\). This is a restricted-class bias/resource lower bound with a common nonzero ghost coefficient. Conditional estimator work has a separate asymptotic \(K^4\) law under its stated variance assumptions. Neither is a universal sampling or computational-complexity theorem.

The exact positive scalar one-feature moment of derivative order d has alpha dependence
\[
L_\alpha^{q-1}L_{qd-(q-1)\alpha}.
\]
Strict log-convexity proves the unique minimum alpha=d for every positive even moment \(2q\), on a nondegenerate finite annulus. Ghost real projections at the origin instead select d+1/2. Away from the origin that rule can fail: a checked undifferentiated example selects 0.487406. Absolute connected cumulants are different objectives; an eighth-cumulant example has zeros away from alpha zero.

A positive radial mixture can outperform every power law for a declared positive two-derivative task while preserving elementary covariances. Best power-law objective: 343.2303; a two-component mixture: 200.2978; variational lower bound: 198.7291. The best power-law minimizer is globally enclosed in [0.497, 0.502]. This is a positive-moment theorem, not a global optimization theorem for the signed full WZW bank. Full-bank coercivity and finite attainment were proved at the main annulus; uniqueness and all interior minima remain unresolved.

Species-specific exponents and widths yield within-model improvements. With A budget 512 features, fresh width RMS changes 0.086915 to 0.085080. With B budget 5120 features, it changes 0.299985 to 0.197013. Those unequal budgets are not an A/B matched-cost comparison, and some sectors worsen.

The parent stress lift \(T_\eta=(1-\eta)T_{\rm coset}+\eta T_{\rm Sugawara}\) retains the same simple physical quotient. In eight completed pairs, its cubic TT width coefficient has factor \((1-2\eta)^2\). The midpoint cancels that term exactly, reducing degree three to two. Yet original-bank B width RMS at alpha 1.04 and width 8192 worsens from 0.00866797 to 0.00871215, and fresh-bank error from 0.00950278 to 0.00963180; TJJ worsens. Degree reduction alone is not whole-task improvement. A full arbitrary-rank proof of every observed stress recipe identity remains open.

Sources: [multirank report](../level-rank-metric/same_theory/multirank/REPORT.md), [algebra report](../level-rank-metric/same_theory/multirank/algebra/REPORT.md), [mechanism report](../level-rank-metric/same_theory/multirank/mechanisms/REPORT.md).

## 11. Noise, rare events, and why small-bias architecture is not automatically efficient

The original width-512 conditional Cartan estimates, using 4096 independent feature ensembles, had real SE 1.2035 for A and 3.1408 for B. An angular Gaussian-target U-statistic reduced these to 0.1784 and 0.4677, while changing the target as described above. They did not reproduce the deterministic full-bank precision.

Later finite-annulus production retained the actual finite-law diagonal. At width 2048, A's 8192-draw real SE was 0.013122; B's 16384-draw SE was 0.028038. A separate manuscript-setting check resolved the imaginary finite-width term: exact means \(2.42608\times10^{-4}\) at width 2048 and \(6.06519\times10^{-5}\) at width 8192. Shared-pool measurements were \((2.30344\pm0.21830)\times10^{-4}\) and \((6.10597\pm0.27366)\times10^{-5}\), with one-SE errors. A reported independent-pool fluctuation at 2.37 SE was retained.

For any specified unbiased independent mean estimator,
\[
\mathrm{MSE}
=\|\mu_m-\mu_{\rm target}\|_W^2+
\operatorname{tr}(W\Sigma_{\rm estimator})/S.
\]
Conditional and raw estimators have different covariance. The law of total covariance explains the nonnegative variance removed by conditional integration.

At the September main regulator, the exact raw Gaussian-limit covariance of only four complex Cartan probes contributes variance trace divided by the full-bank denominator 104 of 171.52242 for A and 6749.63849 for B. RMS sampling error 0.003 therefore requires at least 19,058,047 and 749,959,833 independent raw networks before the other probes are included. These are necessary counts for that sample mean, not sufficient counts, completed runs, or lower bounds against other estimators.

At alpha two, ordinary empirical SE can catastrophically underestimate exact variance despite finite moments. In the conditional diagnostic, momentum below 0.06 has per-feature probability \(4.35\times10^{-9}\) but contributes about 94% of real variance. A later raw B diagnostic isolates a different band [0.03,0.045], appearing in approximately 0.0001163 of networks but carrying 96.05% of centered second moment. These refer to different estimator/tail decompositions and are not interchangeable.

Properly weighted, conditionally integrated tail sampling was executed and checked against bounded-integrand intervals. That repairs the selected integral estimate, not the uncertainty of every unbounded raw observable. Dense exact covariance for all 104 real outputs remains unresolved; complete empirical matrices and analytic envelopes do not substitute for it.

At the tested conditional Cartan task, bias optimum, MSE optimum, and full-bank optimum differ: approximately 0.20, 0.48, and 1.04 at the stated width/budget. A raw Cartan resource design gives still different choices near 0.33 and small widths. These are separate objectives.

Regulator removal worsens raw variance as well as moving the bias optimum. At a controlled Gaussian continuum budget, Cartan coordinates alone require analytic necessary counts of order \(1.61\times10^{28}\) and \(6.46\times10^{29}\) for RMS 0.001. The sufficient chiral-width construction uses about \(2.96\times10^{34}\) features per pool. These are mathematical feasibility diagnostics, not practical runs.

Sources: [finite sampling](../level-rank-metric/same_theory/finite_annulus/REPORT.md), [finite-width tails](../level-rank-metric/same_theory/alpha_finite_width/REPORT.md), [raw-noise report](../level-rank-metric/same_theory/multirank/noise/REPORT.md), [controlled regulator limits](../level-rank-metric/same_theory/multirank/REGULATOR_REPORT.md).

## 12. Learning experiments: what worked and what did not

The one-gain finite Cartan calibration did not show an advantage for the alpha selected from full-bank bias. Fresh MSE before/after training was 0.0002279/0.0002854 for A at alpha zero and 0.002273/0.002740 at alpha 1.05; B values were 0.002995/0.004921 and 0.16049/0.15406. Better bias for one bank did not predict better learning on this task.

A later literal finite-network response experiment learned four normalized amplitude-shape parameters while preserving every elementary covariance. Teacher and student shared random inputs; this is stronger supervision than expectation labels. At width 16 there were 32 A versus 320 B features. The frozen task used 128 training networks, 512 fresh validation networks, five spectral arms, and ordinary versus preconditioned optimization, for 240 fits.

All groups passed the declared empirical improvement gate in twelve repetitions. The one-sided lower success bound is 0.7791 per group and 0.6070 simultaneously over twenty groups. These bounds describe the randomized finite training/validation procedure, not population loss for unbounded outputs. Preconditioning recovered the teacher parameters to floating-point precision; alpha rankings at that numerical floor have no meaning.

The strongest ordinary alpha comparison had sign-test p=0.00317383, but conservative Holm correction gives 0.05078125. Therefore no 5%-significant alpha learning advantage survived the specified multiplicity correction. An earlier positive interpretation depended on floor-level comparisons and is superseded.

Initial target accessibility was 0.99330–0.99977 for A and 0.98964–0.99546 for B. True output-kernel drift was material: median approximately 0.126/0.129 for A ordinary/preconditioned, and 0.195/0.198 for B. A replay corrected an earlier parameter-Gram/output-kernel confusion and divided saved gradient covariances by four to restore optimizer-gradient units. Training losses and trajectories were unchanged. Transported-coordinate controls agreed.

Population-response bounds strengthen parameter recovery under an explicit \(10^{-14}\) numerical enclosure assumption, but do not give interval-certified optimization or an alpha ordering. The B bank-bias arm's bound remains inconclusive.

A separate three-parameter sampled population-mean study completed 144 bounded fits. All lowered sampled training loss; every perturbed-start fit improved its independent fresh population mean. Only 11 of 72 canonical starts improved, and all six canonical group means worsened. Exact-quadrature reference fits showed both sampling overfit and limited position transfer. Neither learning experiment established an A/B advantage at matched common continuum accuracy.

Sources: [one-gain experiment](../level-rank-metric/same_theory/alpha_finite_width/REPORT.md), [literal response learning and corrections](../level-rank-metric/same_theory/multirank/learning/REPORT.md), [population-mean learning](../level-rank-metric/same_theory/multirank/noise/REPORT.md).

## 13. Depth, effective interactions, and finite-law obstructions

Actual independent Gaussian matrix layers can preserve elementary covariance while changing finite higher moments. Their one-pool even-moment multiplier is
\[
A_q(D)=\prod_{j=1}^{D}\prod_{\ell=0}^{q-1}(1+2\ell/n_j).
\]
At equal hidden widths m the fourth multiplier is \((1+2/m)^D\). The study generated 98,304 literal matrix-network draws at depths 0, 1, and 3. Positive fourth moments increased with this depth; a fixed narrow bottleneck prevents Gaussian convergence. This was not a computational advantage. An exactly law-preserving refactorization changed no statistics.

A nonlinear rotation of Gaussian amplitude pairs can preserve their full joint parameter law. Applying a similar rotation separately to correlated spatial fields instead changes cross-position covariance. Matching one-point marginals is insufficient to preserve a field kernel.

The finite-width cumulant expansion supports formal finite-dimensional effective interactions, with explicit limitations:

* The scalar distant squared-field connected kernel retains a nondecaying contribution at fixed width in the Gaussian-amplitude class.
* Repeated-feature momentum support has constraints beyond total momentum conservation, obstructing a regular finite local-derivative vertex interpretation under the stated hypotheses.
* Ghost sum-of-position terms violate translation invariance for the literal observables.
* Finite physical radial Gram tests can fail Hermiticity or have negative Hermitian-part eigenvalues even though the auxiliary sampling Gram is positive.

These results concern regulated finite neural laws, not a contradiction of unitarity in the continuum simple quotient.

Within iid cosine features, independent uniform phases, and independent symmetric unit-variance amplitudes, no positive radial/amplitude redesign cancels both the coincident and distant-cluster scalar fourth corrections. The best worst magnitude is \(12L_0^2/(5m)\), attained by alpha zero with a specified three-point amplitude law of fourth moment 8/5. The Gaussian-amplitude subclass optimum is \(8L_0^2/m\). This is a restricted constructive lower bound, not an obstruction for every possible correlated neural architecture.

Source: [mechanisms, depth, and locality report](../level-rank-metric/same_theory/multirank/mechanisms/REPORT.md).

## 14. Related earlier geometry, higher moments, and charged-block findings

These are separate constructions and should accompany, rather than be merged into, the direct/parent cost result.

### Auxiliary current-law geometry

The AG6 consistency review diagnosed a negative chiral-level sign in its commuting Gaussian bilinear sampler. It distinguished un-conjugated pseudocovariance, Hermitian covariance, and real covariance. On four square probes the complete real covariance has rank \(7D\) in dimension \(8D\), so full whitening needs its support.

The reduced cubic color norm is exactly \(2n/K\). The separated Cauchy connected fourth tensor reduces to two products of structure constants; apparent independent symmetric-tensor content came from a redundant invariant basis. The fourth scalar is spatially proportional to the square of the cubic scalar. These are diagnostics of rank/channel structure, not tests of duality itself.

For this degree-two Gaussian readout in standardized real coordinates, the mean Jacobian Gram equals twice the real covariance. This is an initialization average for a particular model, not a general NTK theorem.

A nonunitary similarity preserves every holomorphic trace cycle while changing conjugated moments and even the fully real-whitened third tensor. The review gives squared whitened cubic norms \(1.92/K\) and \(0.9035294/K\) with the same holomorphic hierarchy. Thus chiral correlator equivalence alone does not specify the positive stochastic prior or ML geometry. That finite-probe sampler also changes old Hermitian marginals when a new probe is added; it cannot silently replace a field sampled once and queried at new points.

Source: [AG6 review](../level-rank-metric/ag6_review/REPORT.md).

### Target geometry and extrapolation

The early rank-four block oracle fits four output functions. Rank at most four is automatic, not a discovered physical rank. The degree-23 supervised representation can still approximate those particular functions far better than the first four monomials.

Monomial conditioning was about \(7\times10^{17}\), versus 6.81 in Legendre coordinates spanning the same polynomial space. Isotropic ridge after that change uses a different penalty unless transported. The actual CAR coefficient metric had tiny target-relevant eigenvalues, producing roughly 1% squared ridge bias despite near-complete accessibility; whitening concealed that cost.

Training accessibility did not ensure extrapolation: ordinary endpoint errors were 0.874 and 0.194. Enforcing the known KZ equation throughout the frozen input domain repaired them to about \(10^{-8}\), with fresh midpoint checks. Training-only equation constraints failed. This is equation-informed approximation using supplied physics, not discovery of KZ or a demonstrated neural speedup.

Source: [Phase 2b report](../level-rank-metric/phase2b/PHASE2b_REPORT.md).

### Neutral CAR fitting and a small higher-moment learning consequence

Geometry-assisted neutral rank-four subspace fitting passed 24/24 O9 and 24/24 direct-matrix fits. The final repair was a physical Grassmann-gradient step written into the neural output bias, not ordinary parameter backpropagation. O9 had 2188 versus 160 real trainable parameters. The neutral optimum was almost orthogonal to the earlier charged coefficient oracle; these were different tasks.

A positive O9-initialization/Born-occupation law gave meaningful real measurement comparisons. Shared initialization adds a variance-of-conditional-variance term to the fourth cumulant, so pure inverse-channel scaling fails after neural averaging. The added terms were approximately 0.1351 and 0.1482 at the two tested hidden widths, without establishing a width limit.

A fourth-Hermite-feature predictor can exploit a small channel-count distinction that equal mean/variance comparisons miss. The detailed fresh-neural study reports mean held-out risk gain **0.00017574**, between-repeat SE **0.00003429**, on 32,768 fresh training and 131,072 fresh held-out networks. This is a measurement-label task, not conformal-block training.

**Recovered reporting discrepancy:** the later Phase 4 closure and final claim ledger quote **0.000279 with SE 0.0000165** for the same named fresh-neural experiment while saying that no new run occurred. The saved four fresh-neural repeat gains are 0.0001576671, 0.0000897954, 0.0002499692, and 0.0002055181; their mean and between-repeat SE support the detailed report's 0.00017574/0.00003429. Use those source-backed numbers unless a distinct later dataset is located. The initial fixed-sea experiment separately reported 0.00027894; it must not be substituted for the fresh-neural result.

Sources: [Phase 2c report](../level-rank-metric/phase2c/PHASE2c_REPORT.md), [fresh-neural report](../level-rank-metric/phase2c/higher_currents/NEURAL_FOLLOWUP.md), [per-repeat data](../level-rank-metric/phase2c/higher_currents/results/neural_followup_main_v1/results.json), [conflicting historical closure](history/CAR_HIGHER_CURRENT_CLOSURE.md).

### Charged sewing: history closes an old dependency, with independence still qualified

The original same-theory report said newer affine-sewing source was unavailable at the inspected checkpoint b97ae7a. The later addendum explains that implementation landed at ddc4906. It supplies affine modules, Gram/null reduction, Ward couplings, and L0 propagation. Reported KZ series residuals are approximately \(5.5\times10^{-15}\) for SU(2) level 3 and \(1.2\times10^{-15}\) for SU(3) level 2.

Frozen pairing and monodromy gates subsequently closed in that line. The old contour residual was traced to chord-versus-arc integration; analytic and arc checks give approximately \(6.07\times10^{-16}\) and \(2.7\times10^{-14}\). The author reran the five gates. Independent reproduction by the same-theory collaborator remained explicitly pending; this recovery did not perform it.

A proved local finite-wedge ansatz obstruction remains valid in its restricted class and does not obstruct the affine-sewn construction.

Sources: [recovered addendum](history/SAME_THEORY_ADDENDUM.md), [sewing handoff](history/AFFINE_SEWING_HANDOFF.md), [final ledger](history/FINAL_CLAIM_LEDGER.md).

### Charged compression and Hardy geometry

Finite isometric compression preserves CAR, but the measured affine structure and central residuals were both 1.0. It is a reduced approximation to observables of an exact affine theory, not a finite exact WZW realization.

For the tested SU(2) charged approximation, Hardy/direct-Grassmann/oracle errors were 0.6881/0.3278/0.1123 at rank 14 and 0.5114/0.3098/0.2973 at rank 16. O9 gave 0.4372 and 0.2972. It never beat direct adaptation by the preregistered 10% margin, used roughly 24 times as many parameters, and diverged on some seeds. Geometry-assisted O9 was worse on that charged task, unlike its useful neutral-task repair.

The dual SU(3) side improved only 0.6538 to 0.6417, with oracle 0.6216: a capacity limitation. The SU(2) side had more unused attainable improvement: an optimization limitation. Exact target duality does not equate these chosen finite families. Complete cost advantage was not established; the recovered cost CSV leaves query and optimizer times blank, so the old partial 33–60% saving must not be revived.

Hardy stationarity at complete grading shells has an analytic U(1) mode-grading explanation. Numerical scans classified complete-shell tested points as local minima and partial-shell points as saddles, finding 13 negative coordinate directions on one SU(2) case and one on the SU(3) case. Random-direction probes had missed them. Stationarity at partial shells remained numerically observed without the same analytic explanation. An older extremely tiny autograd gradient came from a superseded singular normalization and is invalid evidence.

Sources: [charged final interpretation](history/CHARGED_TRAINING_FINAL_INTERPRETATION.md), [cost CSV](history/CHARGED_COST_ACCOUNTING.csv), [Hardy analysis](history/HARDY_CRITICALITY.md).

### Older semantic transfer findings

An earlier architecture-native bilinear count has invariant primitive count \(2nK\) under rank/level swap, but current-output dimension \(n^2-1\) and tensorized multiplication count \(n^2K\) differ. Those are analytic counts for that constructor, not measured Wakimoto timings. AG6's later covariance/sign corrections prevent importing every early regulated-kernel claim into the positive-level neural construction.

The alignment atlas found that identity labeling was already the certified bridge on three of four pairs, making an early no-alignment control misleading. Independent semantic relabelings repaired that control. Exact bridge transport remained correct; a frozen-MLP confirmation improved target MAE from blind 0.4345 to certified 0.2641 for SU(5) level 2 to SU(2) level 5, and 0.4816 to 0.3422 for SU(4) level 3 to SU(3) level 4.

Generic calibrated alignment achieved nearly the same predictions using respectively two and three target observations. This supports a task-specific calibration-label saving supplied by the certificate, not universal transfer superiority or neural compression. Only the two pairs passing the frozen source-learnability gate entered that learning confirmation. Initial null results remain historically meaningful for their different controls.

Sources: [recovered capacity audit](history/CAPACITY_AUDIT.md), [alignment atlas](history/ALIGNMENT_ATLAS.md), [gauge transfer](history/GAUGE_TRANSFER.md), [frozen-MLP confirmation](history/GAUGE_TRANSFER_CONFIRMATION.md), [initial bridge null](history/EARLY_BRIDGE_NULL.md).

## 15. Claims to retain, claims to retire, and verification scope

Retain these statements with their task and architecture attached:

1. The implemented direct and full-parent Wakimoto constructions agree on the tested limiting physical current/stress data and grade-four null quotient.
2. Their chosen covariance approximation families have different local response ranges and conditioning; this is approximation geometry, not WZW moduli.
3. The tested direct implementation costs less for both the declared deterministic full-bank task and the separate conditional sampled Cartan task.
4. Covariance equality alone does not identify nonlinear current data or positive stochastic geometry.
5. Finite composite-current corrections depend on spectral law, species sharing, normal ordering, stress lift, group embedding, and estimator.
6. An optimum for mean bias need not optimize sampling variance, resources, symmetry defects, or learning.
7. Adaptive finite subspaces and certified semantic maps can help particular tasks without establishing a neural parameterization advantage.

Retire these stronger interpretations:

* A universal direct/coset complexity ratio or optimal architecture follows from equivalence.
* The 3.12 complete-task ratio is a per-forward timing, or predicts the 81.6 sampled ratio.
* The old measured geometry or costs automatically apply to the October shared-frequency/shared-phase maps.
* Training alone caused the refined accuracy gains.
* Finite-width U-statistics, conditional estimators, Gaussian expectations, and raw networks are interchangeable.
* Equal elementary covariance, equal kernel spectra, or rank-four supervised compression establish equal physical prior laws or learning behavior.
* A correct current benchmark solves primary modules, screenings, global/nonchiral completion, or the separate direct-action WZW program.

Verification performed for this recovery: source and history inspection; exact-byte recovery of fourteen historical documents; SHA-256 inventory of sixteen primary local sources; NumPy replay of saved response Jacobians and six archived timing records; arithmetic check of the four fresh-neural risk gains; inspection of historical test XML. The XML records 25 original same-theory tests and 32 finite-annulus tests with no failures, errors, or skips. These are historical records, not newly executed tests.

No new progress-reporting Python script was created or modified. Historical connection/flush records are preserved, including incomplete flags in later runs. No legacy accelerator module was imported and no GPU was queried.
