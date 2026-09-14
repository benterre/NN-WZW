---
title: Level-Rank Architecture Geometry and ML Diagnostics

---

# Level-Rank Architecture Geometry and ML Diagnostics
## AG0–AG5 + ML0/ML1 + primary diagnostic
**Status:** frozen through commit `07720af` (pushed)  
**Purpose:** concise record of what was tested, what was established, what failed structurally, and which ML-facing diagnostics remain scientifically worthwhile.

---

## 1. Core question

For certified level-rank pairs
$$
SU(N)_K \longleftrightarrow SU(K)_N,
$$
can we distinguish the underlying Wakimoto/CK architectures even when their semantic WZW data agree after the certified level-rank bridge?

The program separated three notions:

1. **Primitive-resource equivalence** — same channel budget $2NK$.
2. **Local architectural equivalence/inequivalence** — currents, screening/free-field geometry, primary realizations.
3. **Semantic equivalence** — simple-current-quotiented fusion/modular structure after the certified bridge.

The central two-axis result is:
$$
\boxed{D_{\rm local}>0,\qquad D_{\rm sem}=0}
$$
for certified level-rank dual pairs, while equal-budget nondual controls have
$$
D_{\rm local}>0,\qquad D_{\rm sem}>0.
$$

---

## 2. AG0 — definitions, invariances, and probe geometry

A canonical architecture record was frozen for the eight original certified theories:
$$
SU(2)_3,\ SU(2)_4,\ SU(2)_5,\ SU(3)_2,\ SU(3)_4,\ SU(4)_2,\ SU(4)_3,\ SU(5)_2.
$$

Recorded quantities included primitive channel count $2NK$, current dimension $N^2-1$, boson rank $N-1$, positive-root/$\beta\gamma$ count $N(N-1)/2$, primary/orbit counts, and normalization conventions.

A key correction occurred before freeze: the original complex unit-circle probe kernel was complex symmetric rather than Hermitian PSD, so covariance-based quantities such as Bures distance and effective dimension were not mathematically valid. AG0 was refrozen on a real probe grid where $H_\varepsilon$ is PSD.

**AG0 verdict:** PASS.

---

## 3. AG1 — current-prior geometry

For the current sector,
$$
C_{\rm raw}=\frac K2\,I_{N^2-1}\otimes H_\varepsilon,\qquad C_{\rm norm}=\frac12\,I_{N^2-1}\otimes H_\varepsilon.
$$

The analytic factorization was verified numerically to machine precision.

### Main result

After $J\mapsto J/\sqrt K$:

- the **intensive current spectrum is identical across the full atlas**;
- intensive spectral Wasserstein distance is zero for all 28 theory pairs;
- intensive effective-dimension curves are identical;
- extensive quantities differ only through the multiplicity $N^2-1$.

Thus normalized second-order current geometry is blind to the level $K$, and its only remaining theory dependence is the number of current directions.

A second correction was made during this gate: a quantile-interpolation implementation of spectral $W_1$ spuriously reported nonzero distances between repeated copies of the same spectral measure. It was replaced by an exact step-CDF implementation.

**AG1 verdict:** PASS.

---

## 4. AG2 — Wakimoto screening geometry

The implemented root/free-boson conventions give the simple-screening Gram matrix
$$
G_{\rm scr}^{N,K}\propto \frac{A_{N-1}}{N+K},
$$
with long roots normalized to length squared two.

The screening spectrum is
$$
\lambda_j=\frac{4}{N+K}\sin^2\!\left(\frac{\pi j}{2N}\right),\qquad j=1,\ldots,N-1.
$$

This sector does distinguish local architectures:

- screening rank $=N-1$;
- spectral shape depends on $N$;
- at fixed $N$, $K$ enters through the overall $1/(N+K)$ scale.

Hence dual partners are generally locally inequivalent even when their primitive budgets agree.

**AG2 verdict:** PASS.

---

## 5. AG3 — prior tangent kernel

The relevant coordinates are primitive Gaussian free-field coordinates, not trained parameters, so the object is a **prior tangent kernel (PTK)** rather than an NTK.

For the current sector,
$$
\Theta_{\rm PTK}=2\,C_{\rm raw}
$$
exactly.

This was derived analytically and checked numerically.

Therefore the PTK contains no architecture information beyond the current covariance.

**AG3 verdict:** `PTK_COLLAPSES_TO_PRIOR`.

---

## 6. AG4 — semantic geometry and local-to-semantic contraction

A semantic geometry was constructed from the modular $S$-matrix using
$$
p_a(b)= |S_{ab}|^2,
$$
then aggregated over frozen simple-current orbits.

The resulting orbit-level probability geometry was compared with Hellinger/Gromov-Wasserstein-type distances. Quantum dimensions were kept as a separate diagnostic.

### Bridge-held-out cross-certificate

The frozen level-rank bridge $\Theta$, obtained without modular-data fitting, ranked first among all orbit permutations on the modular-probability, quantum-dimension, and intrinsic-distance diagnostics for all four certified edges.

The strongest case was
$$
SU(3)_4\leftrightarrow SU(4)_3,
$$
where a nonidentity bridge ranked 1st out of 120 permutations.

### Semantic result

All four certified dual edges have
$$
D_{\rm sem}=0
$$
to numerical precision, while all nondual controls are strictly positive.

This verifies that the quotient modular geometries are isometric under level-rank duality.

### Contraction result

All certified dual edges have positive local-to-semantic rank contraction, but the magnitude is not exceptional in every matched stratum. In particular, one $N+K$-matched control can have a larger rank contraction than the weakest dual edge.

**AG4 verdicts:**
- `SEMANTIC_BRIDGE_HELDOUT_PASS`
- `DUALITY_CONTRACTION_MIXED`

Interpretation: exact semantic collapse is established; unusually large contraction magnitude is not a universal duality classifier.

---

## 7. AG5 — breaking the primitive-budget confound

Two theories were added:
$$
SU(2)_6,\qquad SU(6)_2.
$$

Together with
$$
SU(3)_4,\qquad SU(4)_3,
$$
they form a fixed-budget block with
$$
2NK=24
$$
for all four architectures.

There are six pairwise edges:

- two certified dual edges;
- four equal-budget nondual controls.

### Main result

The two dual edges have
$$
D_{\rm sem}\simeq 0,
$$
while all four equal-budget nondual controls have
$$
D_{\rm sem}=0.19725.
$$

The budget-conditioned semantic margin is therefore
$$
\Delta_{\rm budget}=0.19725>0.
$$

Crucially, local screening distances interleave: a nondual control lies between the two dual edges. Therefore **local distance magnitude is not a duality classifier**.

**AG5 verdicts:**
- `EQUAL_BUDGET_SEPARATION_PASS`
- `PRIMITIVE_BUDGET_CONFOUND_BROKEN`
- `TWO_AXIS_ARCHITECTURE_PICTURE_SUPPORTED`

---

## 8. ML0 — extending neural certification

The generic affine-current and primary-sector certifiers were run for
$$
SU(2)_6,\qquad SU(6)_2.
$$

Both passed the same frozen standards as the original theories:

- affine-current certification;
- primary-sector certification;
- negative controls;
- residuals at roughly $10^{-14}$.

No frozen tables were rewritten.

**ML0 verdict:** PASS.

---

## 9. ML1 — architecture-derived primary kernel

The implemented Wakimoto convention gives
$$
q_\lambda=\frac{\lambda}{\sqrt{k+h^\vee}},\qquad
Q=\frac{\rho}{\sqrt{k+h^\vee}},
$$
with
$$
h_\lambda=\frac12|q_\lambda|^2+Q\cdot q_\lambda.
$$

The natural linear primary kernel is
$$
K_{\rm primary}(\lambda,\mu)=\frac{(\lambda,\mu)}{k+h^\vee}.
$$

Before quotienting it is PSD and has rank $N-1$.

### Structural collapse after simple-current quotient

Orbit averaging sends the kernel to the Gram matrix of orbit-mean charges. Every simple-current orbit has the same mean charge, including fixed-point orbits.

Therefore every orbit kernel is exactly constant and rank one.

Across every certified dual pair, the quotient kernels differ only by an overall scalar; after the corresponding ridge-regularization rescaling they produce the same predictor.

**ML1 verdict:** `DUAL_LEARNING_GEOMETRY_NULL`.

ML1C–ML1H were not run, by predeclared stop condition.

---

## 10. Primary-level diagnostic

The primary-level diagnostic tested whether the ML1 quotient null was hiding a real pre-quotient learning asymmetry.

There is no primary-level level-rank bijection, so comparisons used intensive bridge-free quantities.

### General obstruction

For any simple-current-invariant target $f$,
$$
\sum_\lambda(f_\lambda-\bar f)\,q_\lambda=0.
$$

Equivalently, every centered simple-current-invariant target is orthogonal to the nonconstant linear charge RKHS.

This explains both:

1. the rank-one orbit-kernel collapse; and
2. the zero alignment of semantic quantities such as quantum dimension already at the primary level.

The obstruction applies to the whole class of simple-current-invariant semantic targets, including orbit-level fusion observables.

### What remains learnable

Conformal weight is quadratic in the charges, so a linear component is visible. Its learning performance tracks RKHS rank / primary count rather than duality.

Across all theory pairs, certified dual edges are not exceptional after matching rank difference.

**Primary-level conclusion:** no duality-specific learning asymmetry was detected; the natural linear Wakimoto kernel is structurally blind to the semantic targets of interest.

---

## 11. Final architecture/ML picture

The experiments establish:
$$
\boxed{\text{primitive equivalence}\;\not\Rightarrow\;\text{local architectural equivalence}
}
$$
and
$$
\boxed{\text{local architectural inequivalence}\;\not\Rightarrow\;\text{different semantic content}.
}
$$

For level-rank pairs:
$$
\boxed{D_{\rm local}>0,\qquad D_{\rm sem}=0.}
$$

But the ML experiments add:
$$
\boxed{D_{\rm local}>0\;\not\Rightarrow\;D_{\rm learning}>0}
$$
for an arbitrary learner/target.

The correct ML lesson is that **architecture geometry matters only through directions to which the learning task actually couples**.

---

# Forward metric map

The current covariance/PTK/linear-charge diagnostics are exhausted. The following metrics remain scientifically meaningful, but they answer different questions.

## A. Higher-order prior geometry — highest priority

AG1 only fixes the second-order covariance. The finite-$K$ current prior is not Gaussian: each current is a sum of $K$ bilinear Gaussian channel contributions.

For a real-Gaussian analogue
$$
X=\chi^T M\psi,
$$
with $A=MM^T$,
$$
\log \mathbb E[e^{tX}]=-\frac12\log\det(I-t^2A)
$$
and
$$
\kappa_{2m}(X)=(2m-1)!\,\mathrm{Tr}(A^m).
$$

For the normalized $K$-channel sum
$$
J_K=\frac1{\sqrt K}\sum_{r=1}^K X_r,
$$

$$
\kappa_{2m}(J_K)=
K^{1-m}(2m-1)!\,\mathrm{Tr}(A^m).
$$

Thus the first non-Gaussian invariant,
$$
\kappa_4(J_K)\propto\frac1K,
$$
retains explicit level information even though the covariance does not.

**Candidate diagnostics**
- normalized fourth-cumulant tensor;
- basis-invariant Frobenius norm of the fourth-cumulant tensor;
- random-projection kurtosis;
- characteristic-function distance;
- MMD between full prior-predictive distributions;
- sliced Wasserstein distance between invariant random-projection marginals.

These probe genuine finite-level / beyond-Gaussian architecture information.

## B. Target-conditioned spectral alignment

For any future task that is not killed by simple-current invariance, compare
$$
f=\sum_i f_i u_i
$$
against an architecture operator with eigenpairs $(\lambda_i,u_i)$.

Useful diagnostics:
- kernel-target alignment;
- target projection residual;
- RKHS norm $f^TK^+f$;
- cumulative target spectral mass above a threshold;
- target-weighted effective dimension.

These are more informative than architecture distance alone because they measure whether the task uses the directions in which two architectures differ.

## C. Fisher / task-conditioned information geometry

The prior PTK collapsed, but a trained, task-weighted Fisher matrix need not.

For a trainable architecture:
$$
F(\theta)=\mathbb E[\nabla_\theta \log p(y|x,\theta)
\nabla_\theta \log p(y|x,\theta)^T
].
$$

Possible comparisons:
- Fisher effective rank;
- Fisher spectral distance;
- Fisher-Rao norm/geodesic;
- Task2Vec-style Fisher embeddings.

This is only worthwhile once there is a genuinely trainable learner and a task that couples to local architecture directions.

## D. Representation similarity after training

If explicit trainable dual architectures are developed:
- linear CKA;
- SVCCA / PWCCA;
- generalized shape metrics / Procrustes-type distances.

These are descriptive representation metrics, not evidence of task relevance by themselves.

## E. Model stitching / transfer penalty

A stronger operational metric than CKA is the loss incurred when one architecture's intermediate representation is inserted into another through a constrained stitcher.

For level-rank duals this could test:
- whether a small adapter suffices despite local geometric inequivalence;
- whether stitching is asymmetric;
- whether the certified semantic bridge reduces stitching cost.

This becomes meaningful only with trained multi-layer models.

## F. Shared-invariance metrics

Simple-current, Weyl, basis/gauge, and regulator transformations provide unusually well-defined invariance groups.

A STIR-like shared-invariance metric could ask whether two trained dual architectures:
- respond differently locally;
- nevertheless share the same task-relevant invariances after the certified bridge.

This is particularly well matched to the level-rank setting.

## G. Bayesian evidence / description-length metrics

For two semantically equivalent architectures with explicit priors, compare:
- marginal likelihood / evidence;
- posterior-to-prior KL;
- PAC-Bayes complexity;
- posterior contraction.

These are direct measures of inductive bias: which architecture assigns more prior/posterior mass to the common target?

This is potentially more meaningful than raw representation distance, but requires a probabilistic learner beyond the current linear-kernel null.

---

## Recommended priority

1. **Higher-order current-prior cumulants / full prior-predictive distance.**
2. **Basis-invariant random-projection MMD or sliced Wasserstein.**
3. **Target-conditioned spectral metrics, but only for a scientifically natural non-$J$-invariant task.**
4. **Fisher/Task2Vec geometry once there is a trainable nonlinear learner.**
5. **Stitching/shared-invariance metrics once explicit learned intermediate representations exist.**
6. CKA/SVCCA as secondary diagnostics, not headline quantities.

The most promising immediate theoretical extension is therefore not another NTK-like object. It is the **non-Gaussian finite-$K$ prior geometry of the currents**, because that probes information which AG1 and AG3 provably discard.
# Level-Rank Architecture Geometry and ML Diagnostics
## AG0–AG5 + ML0/ML1 + primary diagnostic
**Status:** frozen through commit `07720af` (pushed)  
**Purpose:** concise record of what was tested, what was established, what failed structurally, and which ML-facing diagnostics remain scientifically worthwhile.

---

## 1. Core question

For certified level-rank pairs
$$
SU(N)_K \longleftrightarrow SU(K)_N,
$$
can we distinguish the underlying Wakimoto/CK architectures even when their semantic WZW data agree after the certified level-rank bridge?

The program separated three notions:

1. **Primitive-resource equivalence** — same channel budget \(2NK\).
2. **Local architectural equivalence/inequivalence** — currents, screening/free-field geometry, primary realizations.
3. **Semantic equivalence** — simple-current-quotiented fusion/modular structure after the certified bridge.

The central two-axis result is:
$$
\boxed{D_{\rm local}>0,\qquad D_{\rm sem}=0}
$$
for certified level-rank dual pairs, while equal-budget nondual controls have
$$
D_{\rm local}>0,\qquad D_{\rm sem}>0.
$$

---

## 2. AG0 — definitions, invariances, and probe geometry

A canonical architecture record was frozen for the eight original certified theories:
$$
SU(2)_3,\ SU(2)_4,\ SU(2)_5,\ SU(3)_2,\ SU(3)_4,\ SU(4)_2,\ SU(4)_3,\ SU(5)_2.
$$

Recorded quantities included primitive channel count \(2NK\), current dimension \(N^2-1\), boson rank \(N-1\), positive-root/\(\beta\gamma\) count \(N(N-1)/2\), primary/orbit counts, and normalization conventions.

A key correction occurred before freeze: the original complex unit-circle probe kernel was complex symmetric rather than Hermitian PSD, so covariance-based quantities such as Bures distance and effective dimension were not mathematically valid. AG0 was refrozen on a real probe grid where \(H_\varepsilon\) is PSD.

**AG0 verdict:** PASS.

---

## 3. AG1 — current-prior geometry

For the current sector,
$$
C_{\rm raw}=\frac K2\,I_{N^2-1}\otimes H_\varepsilon,\qquad C_{\rm norm}=\frac12\,I_{N^2-1}\otimes H_\varepsilon.
$$

The analytic factorization was verified numerically to machine precision.

### Main result

After \(J\mapsto J/\sqrt K\):

- the **intensive current spectrum is identical across the full atlas**;
- intensive spectral Wasserstein distance is zero for all 28 theory pairs;
- intensive effective-dimension curves are identical;
- extensive quantities differ only through the multiplicity \(N^2-1\).

Thus normalized second-order current geometry is blind to the level \(K\), and its only remaining theory dependence is the number of current directions.

A second correction was made during this gate: a quantile-interpolation implementation of spectral \(W_1\) spuriously reported nonzero distances between repeated copies of the same spectral measure. It was replaced by an exact step-CDF implementation.

**AG1 verdict:** PASS.

---

## 4. AG2 — Wakimoto screening geometry

The implemented root/free-boson conventions give the simple-screening Gram matrix
$$
G_{\rm scr}^{N,K}\propto \frac{A_{N-1}}{N+K},
$$
with long roots normalized to length squared two.

The screening spectrum is
$$
\lambda_j=\frac{4}{N+K}\sin^2\!\left(\frac{\pi j}{2N}\right),\qquad j=1,\ldots,N-1.
$$

This sector does distinguish local architectures:

- screening rank \(=N-1\);
- spectral shape depends on \(N\);
- at fixed \(N\), \(K\) enters through the overall \(1/(N+K)\) scale.

Hence dual partners are generally locally inequivalent even when their primitive budgets agree.

**AG2 verdict:** PASS.

---

## 5. AG3 — prior tangent kernel

The relevant coordinates are primitive Gaussian free-field coordinates, not trained parameters, so the object is a **prior tangent kernel (PTK)** rather than an NTK.

For the current sector,
$$
\Theta_{\rm PTK}=2\,C_{\rm raw}
$$
exactly.

This was derived analytically and checked numerically.

Therefore the PTK contains no architecture information beyond the current covariance.

**AG3 verdict:** `PTK_COLLAPSES_TO_PRIOR`.

---

## 6. AG4 — semantic geometry and local-to-semantic contraction

A semantic geometry was constructed from the modular \(S\)-matrix using
$$
p_a(b)= |S_{ab}|^2,
$$
then aggregated over frozen simple-current orbits.

The resulting orbit-level probability geometry was compared with Hellinger/Gromov-Wasserstein-type distances. Quantum dimensions were kept as a separate diagnostic.

### Bridge-held-out cross-certificate

The frozen level-rank bridge \(\Theta\), obtained without modular-data fitting, ranked first among all orbit permutations on the modular-probability, quantum-dimension, and intrinsic-distance diagnostics for all four certified edges.

The strongest case was
$$
SU(3)_4\leftrightarrow SU(4)_3,
$$
where a nonidentity bridge ranked 1st out of 120 permutations.

### Semantic result

All four certified dual edges have
$$
D_{\rm sem}=0
$$
to numerical precision, while all nondual controls are strictly positive.

This verifies that the quotient modular geometries are isometric under level-rank duality.

### Contraction result

All certified dual edges have positive local-to-semantic rank contraction, but the magnitude is not exceptional in every matched stratum. In particular, one \(N+K\)-matched control can have a larger rank contraction than the weakest dual edge.

**AG4 verdicts:**
- `SEMANTIC_BRIDGE_HELDOUT_PASS`
- `DUALITY_CONTRACTION_MIXED`

Interpretation: exact semantic collapse is established; unusually large contraction magnitude is not a universal duality classifier.

---

## 7. AG5 — breaking the primitive-budget confound

Two theories were added:
$$
SU(2)_6,\qquad SU(6)_2.
$$

Together with
$$
SU(3)_4,\qquad SU(4)_3,
$$
they form a fixed-budget block with
$$
2NK=24
$$
for all four architectures.

There are six pairwise edges:

- two certified dual edges;
- four equal-budget nondual controls.

### Main result

The two dual edges have
$$
D_{\rm sem}\simeq 0,
$$
while all four equal-budget nondual controls have
$$
D_{\rm sem}=0.19725.
$$

The budget-conditioned semantic margin is therefore
$$
\Delta_{\rm budget}=0.19725>0.
$$

Crucially, local screening distances interleave: a nondual control lies between the two dual edges. Therefore **local distance magnitude is not a duality classifier**.

**AG5 verdicts:**
- `EQUAL_BUDGET_SEPARATION_PASS`
- `PRIMITIVE_BUDGET_CONFOUND_BROKEN`
- `TWO_AXIS_ARCHITECTURE_PICTURE_SUPPORTED`

---

## 8. ML0 — extending neural certification

The generic affine-current and primary-sector certifiers were run for
$$
SU(2)_6,\qquad SU(6)_2.
$$

Both passed the same frozen standards as the original theories:

- affine-current certification;
- primary-sector certification;
- negative controls;
- residuals at roughly \(10^{-14}\).

No frozen tables were rewritten.

**ML0 verdict:** PASS.

---

## 9. ML1 — architecture-derived primary kernel

The implemented Wakimoto convention gives
$$
q_\lambda=\frac{\lambda}{\sqrt{k+h^\vee}},\qquad
Q=\frac{\rho}{\sqrt{k+h^\vee}},
$$
with
$$
h_\lambda=\frac12|q_\lambda|^2+Q\cdot q_\lambda.
$$

The natural linear primary kernel is
$$
K_{\rm primary}(\lambda,\mu)=\frac{(\lambda,\mu)}{k+h^\vee}.
$$

Before quotienting it is PSD and has rank \(N-1\).

### Structural collapse after simple-current quotient

Orbit averaging sends the kernel to the Gram matrix of orbit-mean charges. Every simple-current orbit has the same mean charge, including fixed-point orbits.

Therefore every orbit kernel is exactly constant and rank one.

Across every certified dual pair, the quotient kernels differ only by an overall scalar; after the corresponding ridge-regularization rescaling they produce the same predictor.

**ML1 verdict:** `DUAL_LEARNING_GEOMETRY_NULL`.

ML1C–ML1H were not run, by predeclared stop condition.

---

## 10. Primary-level diagnostic

The primary-level diagnostic tested whether the ML1 quotient null was hiding a real pre-quotient learning asymmetry.

There is no primary-level level-rank bijection, so comparisons used intensive bridge-free quantities.

### General obstruction

For any simple-current-invariant target \(f\),
$$
\sum_\lambda(f_\lambda-\bar f)\,q_\lambda=0.
$$

Equivalently, every centered simple-current-invariant target is orthogonal to the nonconstant linear charge RKHS.

This explains both:

1. the rank-one orbit-kernel collapse; and
2. the zero alignment of semantic quantities such as quantum dimension already at the primary level.

The obstruction applies to the whole class of simple-current-invariant semantic targets, including orbit-level fusion observables.

### What remains learnable

Conformal weight is quadratic in the charges, so a linear component is visible. Its learning performance tracks RKHS rank / primary count rather than duality.

Across all theory pairs, certified dual edges are not exceptional after matching rank difference.

**Primary-level conclusion:** no duality-specific learning asymmetry was detected; the natural linear Wakimoto kernel is structurally blind to the semantic targets of interest.

---

## 11. Final architecture/ML picture

The experiments establish:
$$
\boxed{\text{primitive equivalence}\;\not\Rightarrow\;\text{local architectural equivalence}
}
$$
and
$$
\boxed{\text{local architectural inequivalence}\;\not\Rightarrow\;\text{different semantic content}.
}
$$

For level-rank pairs:
$$
\boxed{D_{\rm local}>0,\qquad D_{\rm sem}=0.}
$$

But the ML experiments add:
$$
\boxed{D_{\rm local}>0\;\not\Rightarrow\;D_{\rm learning}>0}
$$
for an arbitrary learner/target.

The correct ML lesson is that **architecture geometry matters only through directions to which the learning task actually couples**.

---

# Forward metric map

The current covariance/PTK/linear-charge diagnostics are exhausted. The following metrics remain scientifically meaningful, but they answer different questions.

## A. Higher-order prior geometry — highest priority

AG1 only fixes the second-order covariance. The finite-\(K\) current prior is not Gaussian: each current is a sum of \(K\) bilinear Gaussian channel contributions.

For a real-Gaussian analogue
$$
X=\chi^T M\psi,
$$
with \(A=MM^T\),
$$
\log \mathbb E[e^{tX}]=-\frac12\log\det(I-t^2A)
$$
and
$$
\kappa_{2m}(X)=(2m-1)!\,\mathrm{Tr}(A^m).
$$

For the normalized \(K\)-channel sum
$$
J_K=\frac1{\sqrt K}\sum_{r=1}^K X_r,
$$

$$
\kappa_{2m}(J_K)=
K^{1-m}(2m-1)!\,\mathrm{Tr}(A^m).
$$

Thus the first non-Gaussian invariant,
$$
\kappa_4(J_K)\propto\frac1K,
$$
retains explicit level information even though the covariance does not.

**Candidate diagnostics**
- normalized fourth-cumulant tensor;
- basis-invariant Frobenius norm of the fourth-cumulant tensor;
- random-projection kurtosis;
- characteristic-function distance;
- MMD between full prior-predictive distributions;
- sliced Wasserstein distance between invariant random-projection marginals.

These probe genuine finite-level / beyond-Gaussian architecture information.

## B. Target-conditioned spectral alignment

For any future task that is not killed by simple-current invariance, compare
$$
f=\sum_i f_i u_i
$$
against an architecture operator with eigenpairs \((\lambda_i,u_i)\).

Useful diagnostics:
- kernel-target alignment;
- target projection residual;
- RKHS norm \(f^TK^+f\);
- cumulative target spectral mass above a threshold;
- target-weighted effective dimension.

These are more informative than architecture distance alone because they measure whether the task uses the directions in which two architectures differ.

## C. Fisher / task-conditioned information geometry

The prior PTK collapsed, but a trained, task-weighted Fisher matrix need not.

For a trainable architecture:
$$
F(\theta)=\mathbb E[\nabla_\theta \log p(y|x,\theta)
\nabla_\theta \log p(y|x,\theta)^T
].
$$

Possible comparisons:
- Fisher effective rank;
- Fisher spectral distance;
- Fisher-Rao norm/geodesic;
- Task2Vec-style Fisher embeddings.

This is only worthwhile once there is a genuinely trainable learner and a task that couples to local architecture directions.

## D. Representation similarity after training

If explicit trainable dual architectures are developed:
- linear CKA;
- SVCCA / PWCCA;
- generalized shape metrics / Procrustes-type distances.

These are descriptive representation metrics, not evidence of task relevance by themselves.

## E. Model stitching / transfer penalty

A stronger operational metric than CKA is the loss incurred when one architecture's intermediate representation is inserted into another through a constrained stitcher.

For level-rank duals this could test:
- whether a small adapter suffices despite local geometric inequivalence;
- whether stitching is asymmetric;
- whether the certified semantic bridge reduces stitching cost.

This becomes meaningful only with trained multi-layer models.

## F. Shared-invariance metrics

Simple-current, Weyl, basis/gauge, and regulator transformations provide unusually well-defined invariance groups.

A STIR-like shared-invariance metric could ask whether two trained dual architectures:
- respond differently locally;
- nevertheless share the same task-relevant invariances after the certified bridge.

This is particularly well matched to the level-rank setting.

## G. Bayesian evidence / description-length metrics

For two semantically equivalent architectures with explicit priors, compare:
- marginal likelihood / evidence;
- posterior-to-prior KL;
- PAC-Bayes complexity;
- posterior contraction.

These are direct measures of inductive bias: which architecture assigns more prior/posterior mass to the common target?

This is potentially more meaningful than raw representation distance, but requires a probabilistic learner beyond the current linear-kernel null.

---

## Recommended priority

1. **Higher-order current-prior cumulants / full prior-predictive distance.**
2. **Basis-invariant random-projection MMD or sliced Wasserstein.**
3. **Target-conditioned spectral metrics, but only for a scientifically natural non-\(J\)-invariant task.**
4. **Fisher/Task2Vec geometry once there is a trainable nonlinear learner.**
5. **Stitching/shared-invariance metrics once explicit learned intermediate representations exist.**
6. CKA/SVCCA as secondary diagnostics, not headline quantities.

The most promising immediate theoretical extension is therefore not another NTK-like object. It is the **non-Gaussian finite-\(K\) prior geometry of the currents**, because that probes information which AG1 and AG3 provably discard.
