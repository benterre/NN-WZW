# Phase 2c collaborator handoff

15 September 2026. Read [the comprehensive reconciliation](REPORT.md), [O9 derivations and training](o9/REPORT.md), [current construction](higher_currents/REPORT.md), and [fresh-neural measurements and learning](higher_currents/NEURAL_FOLLOWUP.md).

## O9: a physical fit succeeds, with two essential qualifications

We defined an actual neutral finite CAR readout from the retained projector, with fixed field-evaluation vectors and no fitted output coefficients. Its training objective is the mean missing norm of normalized disk probes. The optimum is the leading eigenspace of the training-probe covariance, used only for evaluation.

Three successive parameter-only pilots failed the unchanged projector-recovery threshold. Longer training and principal-angle recentering helped but did not fully resolve the problem. The executed repair updates the physical subspace along its Grassmann gradient, orthonormalizes by QR, and writes the final projector back into the actual O9 output bias. Its descent and readout preservation are independently verified.

- Fresh validation: **48/48 pass after geometric refinement**; 24 O9 and 24 direct-matrix fits.
- Before refinement: **18/24 O9 and 20/24 direct-matrix fits pass**.
- Worst final O9 normalized projector error: **0.00049173**.
- All five original held-out intervals and an angular control were tested with four fresh initialization seeds.

Call this **geometry-assisted O9 fitting**, not ordinary backpropagation alone. The final refinement acts in coefficient space, then changes the network bias. O9 and direct-matrix fitting have the same representable projector family because the output bias is unrestricted.

The second qualification is physical scope: this neutral readout is **not the earlier charged KZ block**. Their coefficient-space optima have normalized distance exceeding 0.99999999999. The new experiment cannot substantiate the old charged-oracle training claim. That requires explicit charged vertices, a compensating bra/background and a projector-dependent block readout.

Held-out behavior is task-dependent. The lowest excluded interval is worse than Hardy despite successful optimization. The highest interval improves substantially over first-four Hardy but retains roughly 23% mixed four-point relative error. Uniform angular data select Hardy itself. Feature construction and geometric optimizer costs prevent a claim of total-cost or level-rank compression.

## Higher currents: a positive physical law, and a correction to channel scaling

We use the actual O9 Gaussian initialization law, a declared finite filled Slater state, and positive Born occupation probabilities. This is separate from fixed-sea ordered chiral correlators and from the neutral O9 fitting task. The old commuting Gaussian sampler is not substituted for this law.

Independent Fock calculations verify finite ordered second, third and fourth moments within $2.23\times10^{-16}$. The positive-level cubic has the opposite sign to the older negative-level sampler under the stated generator convention. Its reduced squared invariant remains $2N/K$, where $N$ is color rank and $K$ is channel count. The continuum connected fourth tensor reduces to products of antisymmetric structure constants; finite-regulator and measurement cumulants are separate quantities.

The important new architectural result is **shared-initialization mixing**. Define $u_\theta$ as a measured occupation probability for initialized network $\theta$, $s_\theta=u_\theta(1-u_\theta)$, and $\bar s=\mathbb E_\theta s_\theta$. For the unit-variance normalized embedded Pauli charge $Z$,

```math
\kappa_4(Z)=\frac{\mathbb E_\theta[s_\theta(1-6s_\theta)]}{2K\bar s^2}
+\frac{3\operatorname{Var}_\theta(s_\theta)}{\bar s^2}.
```

The last term survives increasing channel count. Conditional channel independence does not imply independence after averaging their common random projector. Actual initialized O9 ensembles give contributions approximately 0.135 and 0.148 at hidden widths eight and 32. This is not an infinite-width result.

Another 8,192 fresh networks provide mixed ordered two-site third/fourth measurements. Independent reduced Fock matrices verify their formulas to $1.05\times10^{-17}$. Two independent Born groups per network permit unbiased subtraction of conditional pair products. The ordered fourth tensor has its own initialization contribution, approximately 0.0001952. These are finite-site observables, not renamed separated-point continuum correlators.

## The higher-moment distinction has a measured learning consequence

A fixed-bandwidth MMD test fails to detect the close fixed-sea comparison at its declared sample size, even though the exact distributions differ. A fourth-Hermite-feature learner resolves a small squared-risk benefit when predicting channel count from noisy physical charges.

The stronger validation uses **32,768 fresh training networks and 131,072 independent held-out networks**. Mean risk reduction is **0.00017574 ± 0.00003429** across four independent repeats; the uncertainty here is the between-repeat standard error. All point estimates are positive, but one repeat alone does not clear two standard errors. Repeated shots are clustered by network. The separately calibrated empirical-mixture optimum is 0.00019389.

This is a concrete higher-order measurement-label task. It does not establish better conformal-block learning, faster internal O9 training or level-rank compression. Equal relevant fixed kernels can still yield equal mean predictors on a task that does not use the higher moments.

## Verification and next mathematical dependency

53 independent mathematical/offline progress tests pass. All work was CPU-only. Protocols, failed pilots, source snapshots, final neural parameters, individual neural draws, numerical arrays and reproduction commands are preserved. Progress Relay passed early live lifecycle tests; a later outage prevented verification of remote delivery for the long O9 and neural follow-up runs. Numerical work completed; viewer display is not claimed.

The next substantive dependency for the original compression question is a **complete charged projector-to-block map with its physical normalization and dual identification**. Phase 2c establishes neutral physical adaptation and learning from actual higher measurement moments. It should not be summarized as having trained the earlier charged-block oracle or proved level-rank compression.
