# Phase 2b: target directions, finite subspaces, and transported predictors

**Working research report — 14 September 2026.** This completes Test Two on the collaborator's frozen SU(2) at level 3 / SU(3) at level 2 block family. Source checkpoint: `06aacac470dccc1634972655402eefe86928b424`. Final numerical records are `results/main_v2` and `results/followup_final`. Earlier results and unsuccessful repairs are preserved.

**Main finding.** A useful approximation advantage exists, but “rank four instead of rank sixteen” does not establish a special physical rank or a faster neural architecture. Four is an automatic upper bound for the supervised compression of the four output functions in this experiment. The actual coefficient-space CAR kernel can still make some of those functions expensive to learn. Endpoint extrapolation fails despite excellent training accessibility; a fixed, equation-informed repair succeeds, with its extra information explicitly accounted for.

## 1. Metrics used, their construction, and their interpretation

The following are the quantities needed for this experiment. They extend M1–M6, M14, M22 and M23 in the [Phase 1 catalogue](../PHASE1_REPORT.md). Unless explicitly stated otherwise, matrices and targets below are real on the chosen real cross-ratio interval. The implementation checks that discarded imaginary parts are below tolerance. Complex extensions replace Euclidean transposes by adjoints in regression, while the physical block pairing remains bilinear.

### 1.1 Inaccessible target fraction and spectral target mass

Let $F$ be an $n\times p$ training feature matrix, $Y$ an $n\times q$ target matrix, $n$ the number of training inputs, $p$ the feature count, and $q$ the output count. Subtract their training means to obtain $F_c$ and $Y_c$. Scale $F_c$ so that its mean squared row norm is one; call the resulting feature matrix $X$. Its singular-value decomposition is $X=U\Sigma V^T$. Retain singular values larger than $10^{-12}$ times the largest one. Write the retained singular values as $s_j$ and the corresponding left vectors as $u_j$.

```math
K=XX^T/n,\qquad \lambda_j=s_j^2/n,\qquad
w_j=\frac{\|u_j^T Y_c\|_2^2}{\|Y_c\|_F^2},\qquad
r_\perp=\frac{\|Y_c-UU^T Y_c\|_F^2}{\|Y_c\|_F^2}.
```

Here $K$ is the normalized training Gram matrix, $\lambda_j$ are its resolved eigenvalues, $w_j$ is the fraction of centered target energy in mode $j$, and $\|\cdot\|_F$ is the Frobenius norm. The retained matrix $U$ contains all resolved left vectors. Report the residual directly: evaluating it as one minus captured energy is inaccurate near zero. The cumulative sum of $w_j$, ordered by decreasing $\lambda_j$, shows whether target information lies in strongly or weakly weighted directions. All numerical ranks and inaccessible fractions depend on the declared cutoff. For orbit-kernel factorization, eigenvalues below $10^{-12}$ times the largest Gram eigenvalue are removed before feature centering; this is a separate numerical approximation from the feature-SVD cutoff. A small $r_\perp$ concerns these training inputs only. It is not an extrapolation guarantee. See [Bordelon–Canatar–Pehlevan](https://proceedings.mlr.press/v119/bordelon20a.html) and [Canatar–Bordelon–Pehlevan](https://www.nature.com/articles/s41467-021-23103-1).

### 1.2 Ridge bias and effective dimension

Use squared training loss divided by $n$, an isotropic coefficient penalty of strength $\alpha>0$, and a separately fitted, unpenalized output intercept.

```math
d_{\rm eff}(\alpha)=\sum_j\frac{\lambda_j}{\lambda_j+\alpha},\qquad
b^2(\alpha)=r_\perp+\sum_jw_j
\left(\frac{\alpha}{\lambda_j+\alpha}\right)^2.
```

The quantity $d_{\rm eff}$ measures the number of effectively resolved centered feature directions; add one if counting the scalar input intercept as a feature direction. The quantity $b^2$ is the squared centered training residual relative to centered target energy. It is an exact deterministic quantity for this regression problem, not an estimate of population risk. We evaluate all six fixed ridge values from $10^{-2}$ to $10^{-12}$ in steps of two powers of ten. No held-out error selects a value. See the spectral-learning references above and [Bach's spectral approximation perspective](https://jmlr.org/papers/v18/15-178.html).

### 1.3 Sample-space and coefficient-space projectors

For this subsection use the uncentered ambient design $F$ and its exact-arithmetic factorization $F=QR$, where $Q$ has orthonormal columns and $R$ is invertible. Let $Z=Q^TY$ and let $U_m$ contain the first $m$ left singular vectors of $Z$.

```math
\Pi_m=QU_mU_m^TQ^T,\qquad
V_m=R^{-1}U_m,\qquad
P_m=V_m(V_m^TV_m)^{-1}V_m^T.
```

The matrix $\Pi_m$ acts on sample coordinates. The matrix $P_m$ acts on the one-particle coefficient space; it is Hermitian and idempotent and is the appropriate CAR projector for that subspace. Their associated readout kernels are generally different:

```math
K_{\rm CAR}=FP_mF^T,\qquad K_{\rm white}=\Pi_m.
```

They have the same unregularized prediction span in exact arithmetic, but not the same eigenvalues or coefficient penalty. We measure both spectra, spectral target masses, readout coefficient norms, and overlaps with the first four Hardy coordinates. This adapts reduced-rank regression to the physical coefficient inner product. The rank bound follows directly from the singular-value decomposition; numerical care is essential for a Vandermonde design. See [Brubeck–Nakatsukasa–Trefethen](https://arxiv.org/abs/1911.09988).

### 1.4 Held-out block error and prediction sensitivity

Let $Y_*$ be the exact block target on a held-out interval and $\widehat Y_*$ its prediction. Let $L_*$ be the linear map from training labels to these predictions for a fixed fitted method.

```math
E_*=\frac{\|\widehat Y_*-Y_*\|_F}{\|Y_*\|_F},\qquad
a_*=\|L_*\|_{\rm op}.
```

The error $E_*$ measures approximation or prediction error on the specified interval. The amplification $a_*$ bounds response to label perturbations. If independent label noise has entry variance $\sigma^2$ and there are $q$ output columns, its expected contribution to relative squared prediction error is

```math
v_* = \frac{q\sigma^2\|L_*\|_F^2}{\|Y_*\|_F^2}.
```

The operator norm $\|\cdot\|_{\rm op}$ is the largest singular value. Here the equation-constrained fit represents the two channel rows as input rows, so $q=2$. This exact finite-design variance formula explains why training accessibility alone can be misleading. We also execute eight independent label perturbations per side and fold, at relative noise scale $10^{-7}$.

### 1.5 M6 extended to held-out predictors

Let $K_A,K_B$ be training Gram matrices on the same inputs and in the same output convention, and let $C_A,C_B$ be their test-to-training cross-kernels. In this subsection these symbols denote regression matrices, not the physical block pairing. For common target matrix $Y$, define

```math
A_\alpha=K_A+\alpha I,\qquad
E_\alpha=A_\alpha^{-1/2}(K_B-K_A)A_\alpha^{-1/2},\qquad
e_\alpha=\|E_\alpha\|_{\rm op},\qquad
Z_\alpha=A_\alpha^{-1/2}Y.
```

Here $I$ is the training-space identity and $\alpha>0$ is ridge strength. If $e_\alpha<1$, the predictor difference satisfies

```math
\|C_B(K_B+\alpha I)^{-1}Y-C_AA_\alpha^{-1}Y\|_F
\le
\frac{\|(C_B-C_A)A_\alpha^{-1/2}\|_{\rm op}
+e_\alpha\|C_AA_\alpha^{-1/2}\|_{\rm op}}
{1-e_\alpha}\|Z_\alpha\|_F.
```

This is an absolute Frobenius bound. Insert $(K_B+\alpha I)^{-1}=A_\alpha^{-1/2}(I+E_\alpha)^{-1}A_\alpha^{-1/2}$, subtract the predictors, and use the inverse bound $\|(I+E_\alpha)^{-1}\|_{\rm op}\le(1-e_\alpha)^{-1}$. It gives the requested sufficient condition: equal training and cross-kernels with common targets give equal predictors; controlled regularized discrepancies give a quantitative error bound. Equal training Gram matrices alone do not suffice. This derivation extends Phase 1 M6, informed by [Bach](https://jmlr.org/papers/v18/15-178.html).

### 1.6 Nonlinear physical transport and its tangent kernel

The supplied pairing is a constant $2\times2$ matrix $P$. The scalar charge factor is $f(x)=x^{1/6}(1-x)^{1/3}$. The normalized fundamental solution on side B is $B(x)$, and $C=f(0.1)P$ fixes the common identity normalization at the base point. Define

```math
M=f(x)PB(x),\qquad T_x(B)=M^{-T}C^T.
```

For a prediction perturbation $H$ of $B$, put $\Delta M=f(x)PH$, $D=\Delta M M^{-1}$ and $\rho=\|D\|_{\rm op}$. If $\rho<1$, then

```math
T_x(B+H)=(I+D)^{-T}T_x(B),\qquad
\frac{\|T_x(B+H)-T_x(B)\|_F}{\|T_x(B)\|_F}
\le\frac{\rho}{1-\rho}.
```

The first derivative is $DT_x[H]=-D^TT_x(B)$ and its relative Taylor remainder is bounded by $\rho^2/(1-\rho)$. The Jacobian matrix $J_x$ represents this derivative on four flattened real entries. A vector-valued readout kernel $\mathcal K_B(x,z)$ transforms locally as

```math
\mathcal K_{B\to A}(x,z)=J_x\mathcal K_B(x,z)J_z^T.
```

This adapts tangent-kernel reasoning to the actual nonlinear pairing. A Jacobian evaluated at exact blocks is an **oracle sensitivity measurement**. It is not the trained O9 neural tangent kernel. See [Jacot–Gabriel–Hongler](https://arxiv.org/abs/1806.07572) for the distinction between a parameter Jacobian kernel and a function-space kernel. An additional, slightly looser absolute inverse-perturbation bound is evaluated for all fitted predictors in `main_v2`; it uses $\|M^{-1}\Delta M\|_{\rm op}$ instead of $\|D\|_{\rm op}$.

### 1.7 Linear, quadratic, and Gaussian orbit features

For an orbit $O$ of affine Dynkin labels, let $q_a$ be the charge vector of label $a$. With rank parameter $N$ and level $k$, our charge convention is the finite Dynkin vector multiplied by a Cholesky factor of the inverse $A_{N-1}$ Cartan matrix and divided by $\sqrt{N+k}$. Form

```math
\mu_1(O)=\frac1{|O|}\sum_{a\in O}q_a,\qquad
\mu_2(O)=\frac1{|O|}\sum_{a\in O}q_aq_a^T,
```

```math
k_1(O,O')=\mu_1(O)^T\mu_1(O'),\qquad
k_2(O,O')=1+\operatorname{Tr}[\mu_2(O)^T\mu_2(O')],
```

```math
k_G(O,O')=\frac1{|O||O'|}\sum_{a\in O,b\in O'}
\exp\left[-\frac{\|q_a-q_b\|_2^2}{2\tau^2}\right],\qquad \tau=1.
```

Here $|O|$ is orbit size, $\operatorname{Tr}$ is matrix trace, and $\tau$ is the fixed Gaussian bandwidth. The first kernel loses the distinction between the two relevant orbits. The second retains a quadratic invariant; the third retains nonlinear charge information before averaging. This follows the invariant-kernel construction discussed in [Phase 1 M14](../PHASE1_REPORT.md).

These labels alone do not describe a varying cross-ratio. We therefore use an explicitly declared product readout kernel $k_x(x,z)k_O(O,O')$, with $k_x(x,z)=\exp[-(x-z)^2/(2\ell^2)]$ and fixed $\ell=0.2$. This is a benchmark kernel on position and channel labels, not a derivation of a CAR or Wakimoto NTK.

### 1.8 Equation-constrained accessibility

Let $R_0,R_1$ be the frozen KZ residues and let $\widehat B(x)$ be a matrix of polynomials of degree at most 23. Define its weighted equation residual

```math
\mathcal R[\widehat B](x)
=x(1-x)\widehat B'(x)-[(1-x)R_0-xR_1]\widehat B(x).
```

For training set $\mathcal T$ and a declared collocation set $\mathcal C$, minimize

```math
\frac1{|\mathcal T|}\sum_{x\in\mathcal T}
\|\widehat B(x)-B(x)\|_F^2
+\frac1{|\mathcal C|}\sum_{x\in\mathcal C}
\|\mathcal R[\widehat B](x)\|_F^2.
```

Both terms have fixed weight one; there is no hyperparameter search. The experiment first sets $\mathcal C=\mathcal T$, then tests the explicitly declared repair where $\mathcal C$ is the complete frozen input grid. The latter provides equation information across the held-out domain but **no held-out labels**. This is linear least squares with differential constraints, closely related to [Doumèche–Bach–Biau–Boyer](https://proceedings.mlr.press/v247/doumeche24a.html). It is a learning benchmark assisted by known physics, not an independent extraction of that physics from a neural ensemble.

## 2. What was inherited and what had to be repaired

I read the collaborator's [Phase 2a account](../PHASE2a_1_3.md), then recovered the actual handoff and implementation from the published checkpoint. The provided work establishes an operator/CAR route, a common block pairing, a subspace-moving family, and a supervised oracle comparison. Phase 2b accepts that block benchmark; it does not repeat the operator reconstruction or the unfinished monodromy convergence study.

The sector, pairing entries, 161 cross-ratios from 0.1 to 0.9, five contiguous intervals, ambient coefficient dimension 24, and supplied source files are preserved byte-for-byte. The test intervals contain 32, 32, 32, 32 and 33 points. Shared boundaries belong to the interval on their right, except that 0.9 belongs to the last interval.

Two export omissions required explicit treatment:

* The handoff requests preregistered wrong-bridge and random-label controls, but its files and Test One/Test Three script contain no definitions or seeds. `protocol.json` therefore freezes **new Phase 2b choices**: swap the two columns of $P$, keep identity normalization using the corresponding constant $C$, and shuffle training rows jointly across outputs with seed `20260914 + fold`. These are not represented as inherited preregistration.
* The export contains residue spectra and module hashes, but not the numerical residue matrices in the channel basis used for $P$. This machine's SVD chooses a different singlet basis. The first smoke run stopped before model comparison. The repair solves simultaneous unitary conjugacy of the independently built B residues to the basis required by the unchanged $P$ and the A residues. No block values enter. The intertwiner space has dimension one, unitary error is $8.48\times10^{-16}$, and residue residual is $8.91\times10^{-16}$. This makes the subsequent transport check a consistency check of integration and algebraic alignment, not another independent derivation of the pairing.

Both KZ systems are integrated using DOP853, with initial solution the identity at 0.1. A tighter-tolerance integration changes A and B by relative $2.81\times10^{-14}$ and $4.29\times10^{-14}$. Transport agrees to $3.88\times10^{-14}$. The newly fixed wrong bridge has relative error 0.290. Fixed unitary changes of matrix basis preserve the Frobenius target geometry reported here. Numerical residue matrices and the gauge change are now saved in `arrays.npz` to avoid repeating the export ambiguity.

## 3. Why the oracle saturates at four

The collaborator constructs $Y$ by flattening a $2\times2$ fundamental solution at each of 161 inputs. Thus $Y$ has four columns. For any such target, including unrelated random targets,

```math
\operatorname{rank}(Q^TY)\le4.
```

For all $m\ge4$, the reduced-rank oracle is consequently $QQ^TY$ in exact arithmetic. The four-column ceiling is a general linear-algebra fact. It cannot by itself reveal a special effective representation rank of this CFT.

There is still a meaningful approximation statement. The whole-grid singular values of the projected A target are approximately $(20.4442,3.52479,0.742477,0.0366032)$. Dropping the fourth direction gives relative error $1.763\times10^{-3}$; dropping the last two gives $3.581\times10^{-2}$. Those are actual target-dependent scales. The target energy strongly favors its first few supervised combinations, which are not the first few monomials.

| Whole-grid A approximation | Relative error |
|---|---:|
| First 4 Hardy coordinates | $1.4853\times10^{-2}$ |
| First 16 Hardy coordinates, stable evaluation | $1.8132\times10^{-6}$ |
| Rank-3 supervised oracle in the 24-dimensional span | $1.7632\times10^{-3}$ |
| Rank-4 oracle, stable 24-dimensional span | $5.4071\times10^{-9}$ |
| Full 24-dimensional stable polynomial readout | $5.4071\times10^{-9}$ |

For B, the stable rank-four error is $1.0978\times10^{-8}$. The rank-four advantage over the first four monomials survives. Its interpretation is **supervised compression of four fitted functions using an ambient degree-23 approximation**, not automatic savings in complete network evaluation.

![Whole-grid approximation and target spectral mass](results/main_v2/representation_spectrum.png)

The left plot separates polynomial degree from supervised rank. The right plot uses fold 1 and centered features; changing from monomial to Legendre coordinates preserves the span but changes isotropic ridge geometry.

## 4. Stable arithmetic changes the oracle floor, and the physical metric changes learnability

The frozen monomial design has condition number about $7.0\times10^{17}$ and default numerical rank 19, despite having 24 columns. Legendre polynomials on the same interval have condition number 6.81. Full unpivoted QR of the monomial matrix includes directions whose numerical interpretation depends on roundoff. The original $1.85\times10^{-8}$ A floor is therefore not an intrinsic architectural saturation scale. Our full-QR repetition gives $1.70\times10^{-8}$, whereas stable degree-23 approximation gives $5.41\times10^{-9}$.

The Legendre repair does not enlarge the polynomial space. However, ordinary isotropic ridge in Legendre coordinates is a different penalty from isotropic ridge on monomial coefficients. It must not be described as the identical CAR learner in better numerical coordinates.

We also converted the fitted polynomials back to genuine monomial coefficient vectors and built their orthogonal CAR projectors. The A coefficient norm is approximately $3.11\times10^{11}$; the B norm is $7.45\times10^{11}$. A straightforward float64 conversion and projector evaluation loses roughly $10^{-5}$–$10^{-4}$ relative accuracy. Even computing the coefficients in high precision and then evaluating them in float64 leaves errors of $3.34\times10^{-7}$ and $1.40\times10^{-6}$. Evaluating the same polynomial in 80-digit arithmetic agrees with stable Legendre evaluation to $2.5$–$2.7\times10^{-16}$. This identifies cancellation, rather than a failed approximation theorem.

The decisive comparison uses high-precision coefficient orthonormalization. Normalize both kernels so the eigenvalues of their sample Gram matrix divided by sample count sum to one. Use the **uncentered fitted polynomial target**, with no free intercept, for both kernels.

| Quantity | A CAR coefficient kernel | B CAR coefficient kernel | Whitened sample projector |
|---|---:|---:|---:|
| Largest eigenvalue | 0.975206 | 0.954283 | 0.25 |
| Second eigenvalue | 0.0247936 | 0.0457167 | 0.25 |
| Third eigenvalue | $1.8339\times10^{-11}$ | $4.4628\times10^{-11}$ | 0.25 |
| Fourth eigenvalue | $7.8830\times10^{-15}$ | $2.0167\times10^{-14}$ | 0.25 |
| Target mass in last two modes | 0.0101044 | 0.0123033 | Depends on basis within the degenerate space |
| Effective dimension at $\alpha=10^{-8}$ | 2.00183 | 2.00444 | Almost 4 |
| Relative squared ridge bias at $\alpha=10^{-8}$ | 0.0100694 | 0.0122080 | $1.60\times10^{-15}$ |

These tiny eigenvalues were independently reproduced using exact combinatorial polynomial coefficients and 110-digit Cholesky orthonormalization, rather than the implementation's recurrence and Gram–Schmidt procedure. Agreement was within $6.3\times10^{-16}$ relative error.

The fitted polynomial belongs to its own four-dimensional subspace, so its measured $r_\perp\sim10^{-31}$ is expected. **The original KZ target still has the nonzero polynomial approximation errors quoted above.** The roughly 1% squared ridge bias is the important distinction: the accessible subspace is not enough; its physical coefficient metric matters. A whitened projector can conceal the regularization cost of target-relevant directions.

## 5. Blocked prediction: accessibility is not extrapolation

All supervised directions below are fitted using training rows only. Four-direction reduced-rank regression coincides with the unconstrained ambient fit for a four-output target, including on held-out inputs; this is another consequence of the output ceiling.

| Held-out interval | Ordinary stable degree-23 fit, A | Training-only KZ constraint, A | Domain-wide KZ constraint, A |
|---|---:|---:|---:|
| $[0.10,0.26)$ | 0.874 | 0.696 | $7.35\times10^{-9}$ |
| $[0.26,0.42)$ | $1.06\times10^{-7}$ | $1.02\times10^{-7}$ | $6.11\times10^{-9}$ |
| $[0.42,0.58)$ | $1.91\times10^{-7}$ | $1.41\times10^{-7}$ | $5.84\times10^{-9}$ |
| $[0.58,0.74)$ | $3.17\times10^{-7}$ | $2.58\times10^{-7}$ | $6.48\times10^{-9}$ |
| $[0.74,0.90]$ | 0.194 | 0.155 | $9.43\times10^{-9}$ |

The unconstrained first fold has centered training $r_\perp$ around $10^{-17}$, yet its test error is order one. Interior intervals are interpolation gaps; endpoint intervals require extrapolation. The feature-to-prediction map, not just the training spectrum, is needed to distinguish them.

The first equation repair enforced residuals only at training inputs. It did not solve endpoint extrapolation. Its endpoint label-to-prediction operator norms remain around $7.6\times10^5$ and $1.13\times10^6$. This failure is retained in `followup_v1`.

The next fixed repair adds equation residuals at all 161 frozen input positions. It uses no additional target values and does not impose a held-out boundary label. Its label-to-prediction operator norms are 0.73–1.51 across both sides and all five intervals, compared with up to $9.01\times10^8$ without equation constraints. This is the quantitative explanation of its stability.

The result is confirmed on 160 fresh midpoints, assigned to the original held-out intervals. None enters fitting, collocation, feature selection, or parameter selection. Midpoint errors are $5.83\times10^{-9}$–$9.33\times10^{-9}$ for A and $1.25\times10^{-8}$–$1.75\times10^{-8}$ for B. These are fresh numerical queries on the same deterministic family, not independent CFTs or a statistical population sample.

![Failed and successful equation constraints on fresh midpoint queries](results/followup_final/differential_repair.png)

The wrong-equation control flips the sign of $R_0$ while preserving $R_1$. With domain-wide constraints its midpoint errors range from 0.0206 to 0.339, so arbitrary equation regularization does not produce the improvement. With eight independent training-label perturbations per side and interval at relative noise scale $10^{-7}$, all domain-wide KZ fits retain combined original/midpoint errors below $3.75\times10^{-8}$. Unconstrained fits reach errors above 12. The exact variance formula in Section 1.4 is saved alongside each model; noise perturbations are numerical stability controls, not width fluctuations of a neural ensemble.

This repair does not discover the KZ equation. It uses that equation as known input and solves a finite polynomial approximation problem. It provides a stable target representation and a useful reference learner for a later neural experiment.

## 6. What the orbit baselines reveal

Use the independently constructed residue-zero eigenbasis to expose the two s-channel rows of A. Their labels are $j=0,1$ on SU(2), paired with $6,\bar3$ on SU(3). In affine Dynkin coordinates the orbit representatives are $(3,0),(1,2)$ and $(0,2,0),(1,0,1)$ respectively. The B-side orbit kernel is applied to these same matched A-coordinate targets; the targets are not rebuilt from charge labels.

Linear orbit means coincide. Even after supplying cross-ratio features, the linear channel kernel cannot distinguish the two rows. Its centered inaccessible fraction is approximately 0.984–0.994 and its relative held-out errors are 0.725–0.902 at ridge $10^{-8}$.

Quadratic moments distinguish the two orbits. We report both raw trace-normalized orbit Grams and a second convention that separates the constant component from the single contrast and gives that contrast unit variance. Let $G$ be any two-orbit Gram, $H_2=I_2-\mathbf1\mathbf1^T/2$, $I_2$ the two-dimensional identity, and $\mathbf1$ the two-component all-ones vector. When the contrast is nonzero,

```math
G_{\rm balanced}=\mathbf1\mathbf1^T+
\frac{2H_2GH_2}{\operatorname{Tr}(H_2GH_2)}=2I_2.
```

Thus balanced quadratic and Gaussian orbit kernels agree exactly, on both sides. This is a theorem about two points with a single normalized contrast. It is not new evidence of equality of physical neural kernels. Before this balancing, kernel eigenvalues and predictions can differ; all raw results are retained.

For the balanced quadratic and Gaussian product kernels, A errors at ridge $10^{-8}$ are $(0.0416,0.000973,0.000378,0.00177,0.0683)$ across the five intervals. The two feature families have identical predictions. Quadratic invariants suffice to repair the linear null for this channel-label task. Gaussian features cannot reveal extra channel distinctions that do not exist in a two-orbit space, although their spatial kernel remains relevant.

![Train-only polynomial fits and orbit-channel baselines](results/main_v2/blocked_predictions.png)

## 7. What M6 and the nonlinear transport establish

The predictor theorem was checked on both reference orientations for five folds and four ridge strengths, comparing fixed spatial bandwidths 0.2 and 0.202. This is a controlled kernel perturbation example, not a physical dual-NTK measurement. All 40 inequalities pass; $e_\alpha$ ranges from 0.0264 to 0.2051, and the largest actual-error/bound ratio is 0.0824. A separate test exhibits identical training Grams with unequal cross-kernels and unequal test predictions.

For the actual block pairing, fitting A directly and transporting a fitted B are distinct procedures. At ridge $10^{-8}$ with 16 monomial features, the final-interval direct A error is 0.115 and transported B error is 0.210; their relative prediction discrepancy is 0.211. Equality of feature kernels does not remove the nonlinear reconstruction step. By contrast, applying the same scalar learner to A targets and already transported exact B targets gives agreement up to integration and solver error, as it should.

The absolute inverse-perturbation bound passes at every tested point in all 90 fitted configurations; its largest contraction parameter is 0.8304. The sharper derivative formula was checked at all 161 points by finite differences, with maximum relative derivative discrepancy $8.23\times10^{-10}$ and no violation of the second-order remainder bound. Pushing the four-monomial readout kernel through the oracle transport Jacobian changes it by relative Frobenius norm 3.04. The Jacobian norm reaches 4.36. These results quantify transport sensitivity; they do not supply an O9 parameter-space NTK.

## 8. Consequences for architecture and cost claims

The finite CAR family can contain the adapted coefficient subspace in exact arithmetic. However, the supplied block benchmark evaluates a freely fitted polynomial readout. The handoff does not provide a map from a CAR projector, through a specified many-body observable, to those fitted block entries. Consequently, the experiment establishes finite-subspace/readout approximation statements, not a complete physical neural forward model.

The Test Three operation count also needs correction. Its $4m$ counts final readout multiplications per query, conditional on already having the $m$ features. Generic adapted degree-23 features require approximately $24m$ additional dense coefficient-mixing multiplications. At $m=4$, that is about 112 multiplications including the final readout, before generating monomials. A first-16 Hardy readout costs about 64 under the same convention. Fusing feature generation and the readout gives a generic $24\times4$ coefficient matrix, approximately 96 multiplications with precomputed monomials, or four degree-23 Horner evaluations. These are transparent illustrative counts, not hardware timing claims.

The original script also adds a whole-grid transport estimate to a per-query readout count. Hence its 33%–60% savings cannot be retained as complete evaluation-cost savings. A different implementation may exploit recurrence, sparsity, or structure, but that must be demonstrated and charged consistently. Training, feature construction, coefficient storage, precision, and transport costs also matter.

The useful conclusion is more specific: **the first few Hardy coordinates are poorly chosen for these supervised target functions; the adapted span improves approximation, but coefficient geometry, numerical precision, and information supplied during fitting determine whether that span is useful.**

## 9. Reproduction, checks, and retained limitations

Run from the repository root with the existing project `.venv`. Dependencies used are Python 3.14.3, NumPy 2.4.3, SciPy 1.17.1, Matplotlib 3.10.8, mpmath 1.3.0, pytest 9.1.1, and the locally installed Progress Relay 0.1.0. Existing shared progress helpers are reused. Private relay configuration comes from process environment variables; no credentials are saved in this study.

```powershell
.venv/Scripts/python.exe level-rank-metric/phase2b/run_test_two.py --output level-rank-metric/phase2b/results/reproduction_main
.venv/Scripts/python.exe level-rank-metric/phase2b/followup.py --output level-rank-metric/phase2b/results/reproduction_followup
.venv/Scripts/python.exe -m pytest level-rank-metric/phase2b/test_test_two.py level-rank-metric/phase2b/source/tests/test_phase2_test1_test3.py -q
```

Use a new output directory on every run. `followup.py` intentionally reads the preserved, hash-checked `main_v1` benchmark arrays, whose block labels and polynomial coefficients are unchanged by the later residual-reporting correction. Original scripts for earlier versions are preserved under `versions`; they document earlier calculations and are not standalone entry points from that subdirectory. To replay an archived version, place it at the corresponding entry-point location in an isolated copy of the study, preserving its bytes and the relative source tree. Source provenance is in `SOURCE_MANIFEST.json`; extra files required by original regression tests are in `TEST_FIXTURE_MANIFEST.json`. The Phase 2b `VALIDATION.json` records final source/output hashes.

All 45 tests pass. The checks include generic nonphysical rank-ceiling examples, direct primal versus spectral ridge solutions, tiny nonzero projection residuals, cross-kernel bounds, the two-orbit normalization identity, coefficient versus sample projectors, inverse sensitivity, analytic versus complex-step derivatives, no-held-out-label fitting, source hashes, and the collaborator's original Test One/Test Three regressions. A bounded independent mathematical review confirmed the critical derivations and reproduced the high-precision CAR spectrum through a different construction.

Live Progress Relay tests verified known and unknown totals, failure, cancellation, connection within the explicit ten-second check, and bounded final flush. The actual smoke and full research scripts connected and flushed. This confirms producer behavior only; viewer display has not been confirmed by the user.

Limitations remain substantive. This is one sector and one cross-ratio interval, with a fixed finite ambient polynomial space. There is no finite-width neural ensemble, no O9 optimization, no result about training discovering the adapted projector, and no total-cost compression theorem. The successful equation repair is assisted by already known KZ residues. Monodromy convergence remains with the collaborator. The next neural experiment should use an explicit projector-to-observable readout, preserve the physical coefficient metric, and compare against the stable polynomial and equation-informed baselines established here. Repeating higher-moment tests of the discarded commuting sampler would not address the remaining question.


The two-page labelled working note is `WORKING_NOTE.tex` / `WORKING_NOTE.pdf`. To rebuild it from the study directory:

```powershell
pdflatex -interaction=nonstopmode -halt-on-error WORKING_NOTE.tex
pdflatex -interaction=nonstopmode -halt-on-error WORKING_NOTE.tex
```

The figures are generated by the two research entry points. Both PDF pages and all three final report figures were rendered and visually checked; no clipping or typesetting overflow was found. The working note is a compact companion, not a replacement for the qualifications and reproducibility details in this report.
