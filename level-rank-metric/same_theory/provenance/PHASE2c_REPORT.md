# Phase 2c: what physical training and higher currents establish

15 September 2026. This report reconciles the collaborator's Phase 2a, the target-geometry results of Phase 2b, and two executed Phase 2c investigations. Detailed derivations and complete numerical evidence are in the [O9 training report](o9/REPORT.md), the [current-moment report](higher_currents/REPORT.md), and its [fresh-neural follow-up](higher_currents/NEURAL_FOLLOWUP.md). A [collaborator handoff](COLLABORATOR_SUMMARY.md) and labelled [working note](WORKING_NOTE.pdf) accompany them.

**The principal conclusion is task-specific.** A defined neutral CAR readout can be fitted successfully within O9 using geometry-assisted optimization. Higher physical measurement moments distinguish declared channel-count ensembles and can support a small learned prediction advantage. Neither result establishes the earlier charged-block training claim or level-rank computational compression.

## 1. Metrics used and why

| Quantity | How it is constructed | Meaning and qualifications |
|---|---|---|
| Missing one-particle norm | Average squared projection residual of fixed normalized physical probes | Direct physical training objective; no unconstrained polynomial readout |
| Projector recovery | Distance to the leading subspace of training-probe covariance | Tests whether optimization found the adapted subspace, separately from a small objective |
| Relative oracle excess and spectral gap | Compare fitted risk with the sum of discarded covariance eigenvalues | Relates physical loss to subspace distance; resolves weak directions that absolute loss can hide |
| Held-out kernel and four-point error | Fixed CAR contractions and their two-by-two determinants on excluded radii | Evaluates physical generalization; this is a neutral sector, not the earlier charged block |
| Rotation defect and internal-unitary null | Apply the known spatial rotation, or rotate a basis within the same subspace | Distinguishes changed physical geometry, broken symmetry and mere basis changes |
| Task-subspace overlap | Compare the new physical optimum with archived block coefficient projectors in the original coefficient inner product | Directly checks whether two approximation statements concern the same directions |
| Cost at observed accuracy | Include dense feature construction, retained contraction rank and fitting cost | Prevents a smaller rank from being mistaken for an established speedup |
| Ordered connected cubic/fourth tensors | Fermionic Wick cycles, independently compared with finite occupation-basis matrices | Chiral/operator information; not cumulants of jointly measurable real current values |
| Born occupation and charge cumulants | Positive Slater-state probabilities, or derivatives of their counting determinant | A declared real measurement sector suitable for distribution comparison |
| Total cumulance over neural initialization | Add covariance-of-conditional-covariance terms to averaged conditional cumulants | Detects dependence induced by sharing one random neural projector across channels |
| Gaussian MMD | Compare the specified noisy Born distributions using a fixed kernel and permutation test | Generic distribution distinction; failure to reject is not equality of laws |
| Fourth-feature prediction risk | Fit an intercept and fourth Hermite feature to a channel-count label | Tests whether a higher-moment distinction has a concrete learning consequence |

Each construction and its symbols are developed in the linked reports. The relevant methodological references are [Edelman–Arias–Smith for orthogonality-constrained optimization](https://arxiv.org/abs/physics/9806030), [Olshanski for CAR and determinant measures](https://arxiv.org/abs/2002.10723), [Klich for fermionic counting determinants](https://arxiv.org/abs/cond-mat/0209642), [Brillinger for conditioning and cumulants](https://www.ism.ac.jp/editsec/aism/pdf/021_1_0215.pdf), and [Gretton et al. for MMD](https://jmlr.org/papers/v13/gretton12a.html). The experiment-specific claims below come from the preserved calculations, not from attributing them to those papers.

## 2. O9 can fit a physical adapted subspace, with an explicit optimizer qualification

Let $P=QQ^\dagger$ be a rank-four projector in 24 modes, with $Q$ having orthonormal columns. Let $a(w)$ contain powers zero through 23 of the disk coordinate $w$, and let $h(z)$ contain inverse powers one through 24 of the outer coordinate $z$. The fixed physical readouts are

```math
G_P(z,w)=h(z)^TPa(w),\qquad K_P(u,w)=a(u)^\dagger Pa(w).
```

The dagger denotes conjugate transpose. The first expression is a finite CAR vacuum contraction; the second is its Hermitian radial-reflection counterpart. Neutral four-field amplitudes are determinants of these contractions. There are no fitted output coefficients after $P$.

For normalized evaluation vectors $q(w)=a(w)/\|a(w)\|_2$, the training covariance $C$ is the average of $q(w)q(w)^\dagger$ over training radii. The loss is $\operatorname{Tr}[(I-P)C]$, where $I$ is the identity. Its optimum is the leading rank-four eigenspace of $C$. Oracle eigenvectors are withheld from optimization.

The implementation faithfully reproduces the supplied O9 initialization and trains its actual parameters. Its unrestricted output bias also permits direct representation of every matrix available to the direct-$B$ control. Three retained pilots failed the original recovery conditions. Longer training and removal of wrapped exponential coordinates improved them, but did not make both pass.

The successful repair follows the physical loss gradient on the space of subspaces, orthonormalizes by QR, and writes the resulting projector back into the O9 output bias. Its descent property and final readout preservation are independently checked. **This is geometry-assisted fitting of the neural family. The final refinement is not ordinary parameter backpropagation.**

| Fresh-seed validation | O9 MLP | Direct matrix control |
|---|---:|---:|
| Number of fits | 24 | 24 |
| Pass before physical-gradient refinement | 18 | 20 |
| Pass after refinement | 24 | 24 |
| Largest final normalized projector error | $4.92\times10^{-4}$ | $1.26\times10^{-4}$ |
| Real trainable parameters | 2,188 | 160 |

The 48 fits span four independent initialization seeds, five fixed held-out intervals, and an angular control. The original thresholds were unchanged. The highest-radius exclusion has the weakest gap and exhausts the refinement budget; it still meets the declared recovery condition. All failures, intermediate stages and final parameters are retained.

![Training recovery, held-out loss and angular limitation](o9/results/comparison_v1/training_generalization.png)

Successful training does not guarantee successful extrapolation. On the lowest held-out interval, fitted rank-four missing norm is about $0.00161$, versus $0.00000345$ for first-four Hardy. On the highest interval it improves the first-four baseline from about $0.2235$ to $0.01151$, but mixed four-point relative error is still about $0.229$. The angularly uniform task selects the canonical Hardy subspace analytically and numerically. Real-axis adaptation breaks rotation covariance appreciably.

The earlier charged-block coefficient oracle and the present physical-probe optimum are almost orthogonal in the original coefficient geometry: normalized projector distances exceed $0.99999999999$. They are different tasks, not two implementations of one optimum. The neutral readout cannot be used as evidence that O9 learned the earlier charged conformal block.

## 3. Actual current moments require a state and a measurement specification

The positive construction uses the actual O9 Gaussian weight law to initialize a projector, interprets it as a finite filled Slater state, and measures occupations in a fixed Fourier basis. Conditional probabilities are nonnegative principal minors of the transformed projector and sum to one. The neural Gaussian density times these Born probabilities is an explicit positive joint law.

This filled-state measurement task is distinct from the positive-frequency vacuum-contraction task above. It also differs from fixed-sea continuum chiral correlators. A general initialized projector is not declared to be a conformal vacuum. The old commuting AG6 Gaussian sampler remains an auxiliary model with its previously diagnosed sign problem; it has not been relabelled as the positive-level CAR law.

For fixed Hardy sea currents, generators satisfy $\operatorname{tr}(T^aT^b)=\delta^{ab}/2$ and $[T^a,T^b]=if^{abc}T^c$, defining structure constants $f^{abc}$. With $K$ channels and $A_{ij}=(z_i-z_j)^{-1}$, the continuum connected cubic is

```math
\langle J^a(z_1)J^b(z_2)J^c(z_3)\rangle_c
=-\frac{iK}{2}f^{abc}A_{12}A_{23}A_{31}.
```

The subscript $c$ denotes the connected part. The sign follows the positive double pole and the stated simple-pole convention; it is opposite to the old negative-level commuting sampler's cubic sign. The color-reduced squared invariant remains $2N/K$, where $N$ is the number of colors, since squaring removes this sign. This is an ordered-correlator invariant, not automatically a classical skewness. More explicitly, remove the spatial factor from the normalized cubic to obtain $R^{abc}=-if^{abc}/(2\sqrt K)$ and use the reduced two-point color form $H^{ab}=\delta^{ab}/2$. For SU($N$), whitening each color index gives $W^{abc}=-i\sqrt{2/K}f^{abc}$. The intensive invariant is

```math
\widetilde I_3=\frac{1}{N^2-1}\sum_{a,b,c}|W^{abc}|^2=\frac{2N}{K}.
```

Here the sums run over all $N^2-1$ generators and use $\sum_{a,b,c}(f^{abc})^2=N(N^2-1)$. The whitening is of the positive reduced color form after separating the coordinate dependence, not of an asserted joint classical chiral covariance.

The connected continuum fourth tensor reduces to two products of structure constants; independent symmetric-generator contributions cancel through the Cauchy cycle identity. Finite regulators and positive measurement cumulants do not obey that reduction automatically. In particular, the old scalar fourth-order relation cannot substitute for deriving the physical tensor or measurement law.

Independent occupation-basis matrices agree with finite second/third/fourth Wick moments within $2.23\times10^{-16}$. The chosen separated-point continuum comparisons converge below $5.74\times10^{-12}$ relative error at 128 occupied and 128 empty modes per flavor. This is a tested fixed-point convergence statement, not a uniform continuum theorem.

Complex ordered products are estimated by measuring their Hermitian real and imaginary parts on separate copies. Commuting occupations supply a real sector for MMD. These procedures avoid assigning simultaneous classical values to noncommuting currents. Mixed finite-site cubic and fourth products are also measured across 8,192 fresh neural draws and checked against independent reduced Fock density matrices within $1.05\times10^{-17}$.

## 4. Shared initialization changes channel scaling

Let $\theta$ denote the shared initialized neural weights, $u_\theta$ the occupation probability at a selected site, $s_\theta=u_\theta(1-u_\theta)$, and $\bar s=\mathbb E_\theta s_\theta$. Conditional on $\theta$, let $A$ and $B$ be independent binomial counts with parameters $(K,u_\theta)$. The normalized embedded Pauli charge is $Z=(A-B)/\sqrt{2K\bar s}$. Its fourth cumulant is

```math
\kappa_4(Z)=
\frac{\mathbb E_\theta[s_\theta(1-6s_\theta)]}{2K\bar s^2}
+\frac{3\operatorname{Var}_\theta(s_\theta)}{\bar s^2}.
```

The second term is the variance of conditional variance. Sharing the same random projector couples channels after initialization is averaged out, even though their measurements are conditionally independent. The simple inverse-channel fourth scaling therefore does not describe this full neural mixture.

Across 4,096 actual O9 initializations at each of hidden widths eight and 32, the added term is about $0.1351$ and $0.1482$. It changes the sign of the fourth cumulant by channel count eight in the saved mixtures. These are finite-width observations, not evidence of a resolved width effect or a width limit. The mixed ordered two-site fourth tensor has its own initialization contribution, approximately $0.0001952$, independently estimated using two fresh Born groups per neural draw.

![Ordered-current convergence and physical measurement cumulants](higher_currents/results/main_v1/current_results.png)

## 5. A higher-moment distinction can matter to a specified learner

For a common embedded Pauli measurement, compare channel counts two and three. The classes have equal mean, second moment and third moment under the same initialized-neural law. Independent Gaussian detector noise is fixed before final variance normalization; it avoids exploiting disjoint exact outcome lattices.

A Gaussian MMD test on the fixed-sea control does not detect the small difference at the declared sample size: its permutation probability is $0.966$, despite a positive exact MMD squared of approximately $1.94\times10^{-5}$. This failure is retained.

The targeted learner fits an intercept and the feature $g(X)=X^4-6X^2+3$ to labels $-1$ and $+1$ for the two channel counts. Here $X$ is the noisy normalized measured charge. On fixed-sea data, mean held-out squared-risk reduction is $0.00027894$ across four repeats, compared with an exact population optimum of $0.00030082$.

The stronger follow-up uses **32,768 fresh training networks and 131,072 fresh held-out networks**, with disjoint initialization seeds and repeated Born shots kept together statistically. Mean held-out improvement is $0.00017574$, with between-repeat standard error $0.00003429$. All four point estimates are positive; one repeat alone falls below two standard errors. A separately calibrated finite empirical-mixture optimum is $0.00019389$, not an exact integral over all network weights.

![Held-out prediction from fresh initialized-neural measurements](higher_currents/results/neural_followup_main_v1/neural_mixture_learning.png)

This establishes a small learning consequence for the declared measurement-label task. It does not imply better conformal-block prediction or a trained O9 architectural advantage. Under fixed-kernel squared-loss learning, equal relevant kernels, targets and first moments can still give equal mean predictors despite different higher prior cumulants. The target or likelihood must use the higher-order information for it to matter.

## 6. Reconciled Phase 2 conclusions

| Earlier or proposed statement | What the combined evidence supports |
|---|---|
| Level-rank correspondence makes local neural priors equal | Unsupported. The observable map, operator state and measurement law must be specified; local distinctions can coexist with dual block structure. |
| The four-output target has a rank-four adapted representation | Phase 2b established the automatic output-rank ceiling and the importance of the coefficient metric. It is not a physical training result by itself. |
| O9 discovers an adapted physical subspace | Established for the new neutral CAR readout under the declared geometry-assisted fit; parameter-only results are less reliable. |
| O9 learned the earlier charged KZ oracle | Not established. Its charged projector-to-block map remains unspecified, and the new optimum is nearly orthogonal to it. |
| Lower rank means lower total cost | Not established. Dense feature construction, optimizer work, reuse and physical reconstruction costs matter. |
| Third order first detects level | Valid for the declared ordered chiral tensor after normalization. Some real measurements have zero classical cubic and distinguish levels first at fourth order. |
| Every normalized cumulant scales only with channel count | Conditional statement only. Shared neural initialization supplies additional mixture terms. |
| Higher moments explain learning | Demonstrated for a specified fourth-feature measurement-label task, including fresh neural draws. Still open for the original conformal-block task. |

The remaining charged-block question is a concrete mathematical dependency: specify the charged vertices and compensating bra/background, derive their projector-dependent amplitudes and fixed dual identification, then choose the corresponding likelihood or loss. The neutral determinant and finite-site measurements completed here do not remove that dependency. We should not report Phase 2 as a proof of level-rank compression.

## 7. Reproduction, verification and preserved evidence

The linked branch reports give all commands, formulas, sample counts and uncertainty conventions. The source commit remains `06aacac470dccc1634972655402eefe86928b424`; selected exact operator files and hashes are preserved in `SOURCE_MANIFEST.json` and `source/`. Existing Phase 1, AG6 and Phase 2b results are unchanged.

Core verification from the repository root:

```powershell
.venv/Scripts/python.exe -m pytest level-rank-metric/phase2c/o9/test_physical_readout.py level-rank-metric/phase2c/higher_currents/test_currents.py level-rank-metric/phase2c/higher_currents/test_followup.py test_direct_wzw_progress.py -q -p no:cacheprovider
.venv/Scripts/python.exe direct_wzw_progress_smoke.py --scenario complete --output level-rank-metric/phase2c/validation/replay_complete.json
.venv/Scripts/python.exe direct_wzw_progress_smoke.py --scenario worker_failure --output level-rank-metric/phase2c/validation/replay_failure.json
.venv/Scripts/python.exe direct_wzw_progress_smoke.py --scenario cancelled --output level-rank-metric/phase2c/validation/replay_cancelled.json
pdflatex -interaction=nonstopmode -halt-on-error -output-directory=level-rank-metric/phase2c level-rank-metric/phase2c/WORKING_NOTE.tex
pdflatex -interaction=nonstopmode -halt-on-error -output-directory=level-rank-metric/phase2c level-rank-metric/phase2c/WORKING_NOTE.tex
```

**53 independent mathematical and offline lifecycle tests pass.** An additional 23 Phase 2b checks also pass, for 76 checks across the two executed commands. All computations use CPU; the disabled GPU was neither queried nor enabled. Frozen protocols, historical failures, source snapshots, individual network data, final model parameters, numerical arrays and figures are retained. Plot and working-note rendering are visually checked. `VALIDATION.json` records final checks and source/output hashes.

Progress Relay was integrated through the existing project wrapper. Separate completion, worker-failure and cancellation tests connected and confirmed bounded flush. The initial actual-script smokes and initial current campaign also verified connection and shutdown. A later outage affected the long O9 validation and neural follow-up: their remote delivery was not verified, despite complete numerical output. The final small O9 smoke re-established initial connection and passed numerically, but its terminal flush was also unconfirmed. It does not retroactively establish delivery for the long runs. Viewer display is unconfirmed throughout.
