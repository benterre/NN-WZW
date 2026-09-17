# Level-rank duality and neural architecture: metrics and feasibility

**Phase 1 working report — 13 September 2026.** Literature review, mathematical problem formulation, and four reproducible CPU demonstrations. This report does not claim that a trained level-rank pair has been constructed. The original [collaborator report](<Level-Rank Architecture Geometry and ML Diagnostics.md>) is preserved.

**Recommendation.** Study the cost of learning a specified common observable, after fixing its level-rank map. Begin with nonlinear kernels on simple-current orbits and target-dependent kernel measurements. In parallel, derive higher connected current correlators for the actual network ensemble. A general claim that level-rank duality compresses networks is presently unsupported. A narrower claim about particular tasks, finite widths, and specified resource costs is feasible and testable.

## 1. Metric catalogue

The catalogue comes first so that individual quantities can be used without reading the whole discussion. “Established” means that a definition or result is available in the cited literature, within its hypotheses. “Adaptation” denotes a construction proposed here for this project; it is not a novelty claim. A useful diagnostic need not satisfy the mathematical axioms of a distance.

### Notation and measurement conventions

Compare architecture $A$ for $SU(N)_k$ with architecture $B$ for $SU(k)_N$, where $N,k\geq2$ are integers. The Lie-algebra rank of $SU(N)$ is $N-1$. Use $m$ for network width and $n$ for the number of data points; neither is the level $k$. Let $\theta_A\in\mathbb R^{p_A}$ be the trainable parameters and $\rho_A$ their initialization law. Specify exactly which parameters are trainable.

An input $x$ may contain marked-point positions, representation labels, a conformal-block channel, and branch information. A fixed map $T$ identifies the chosen inputs on the two sides. An output map $U_x$ identifies their chosen observable spaces. Write $f_A(x)$ and $U_xf_B(Tx)$ in common real coordinates, splitting real and imaginary parts when necessary. A map between selected block spaces is extra mathematical data; it is not implied by matching their dimensions.

Unless otherwise stated, matrices below are real and symmetric. Let $K\succeq0$ denote an $n\times n$ kernel matrix on matched inputs. Define the sample-normalized matrix $\bar K=K/n$, and let $\alpha>0$ be the regularization parameter for a **mean** squared loss. Its eigenvalues and orthonormal eigenvectors are $s_j\geq0$ and $u_j$. Write $y\in\mathbb R^n$ for centered scalar targets, $I$ for the identity matrix, $\mathbf1$ for the all-ones vector, $\operatorname{tr}$ for trace, $\|\cdot\|_F$ for the Frobenius norm, and $\|\cdot\|_{\rm op}$ for the largest singular value. The symbol $\dagger$ on a matrix below denotes its Moore–Penrose pseudoinverse; use $*$ for complex conjugate transpose if working without realification.

An intercept should be fitted separately. Centering is performed with $H=I-\mathbf1\mathbf1^T/n$. When inputs have unequal weights, replace uniform averages and centering by those of the declared probability measure. In particular, uniform sampling of representation labels and uniform sampling of simple-current orbits are different experiments.

### M1. Effective dimension, leverage scores, and effective rank

**Established; useful as a capacity curve, insufficient alone.** Effective dimension measures the number of directions that survive ridge regularization. Ridge leverage scores locate the data points contributing those directions. Construct

```math
S_\alpha=\bar K(\bar K+\alpha I)^{-1},\qquad
d_{\rm eff}(\alpha)=\operatorname{tr}S_\alpha
=\sum_j\frac{s_j}{s_j+\alpha},\qquad
\ell_i(\alpha)=(S_\alpha)_{ii}.
```

$S_\alpha$ is the smoothing matrix and $\ell_i$ is the leverage of input $i$. Thus $d_{\rm eff}=\sum_i\ell_i$. The collaborator's $d_\Theta(\lambda)$ uses an unnormalized matrix: for $K=\Theta$, set $\lambda=n\alpha$. Always record this factor.

Also report the participation rank $(\sum_js_j)^2/\sum_js_j^2$ and entropy rank $\exp[-\sum_jp_j\log p_j]$, where $p_j=s_j/\sum_ls_l$. Both require nonzero trace. They summarize spectral concentration, not learnability. Compare raw scale, trace-normalized shape, and per-output-component dimension separately. Dividing by current multiplicity removes a real cost, so keep the extensive quantity too. No single ridge value should determine the result. References: [Caponnetto–De Vito][R4], with the [Sutherland correction][R5]; the use of leverage for feature selection is developed by [Bach][R30].

### M2. Target alignment and the target spectral distribution

**Established family; high priority.** A target can lie in a fast, slow, or inaccessible direction of the same kernel. For nonzero $y$, define

```math
w_j=\frac{|u_j^Ty|^2}{\|y\|^2},\qquad
\mu_y=\sum_jw_j\delta_{s_j},\qquad
A(K,y)=\frac{y^T\bar Ky}{\|\bar K\|_F\|y\|^2}.
```

$w_j$ is the fraction of target energy in eigenvector $u_j$; $\delta_s$ is a unit point mass at eigenvalue $s$. The probability measure $\mu_y$ includes zero eigenvalues. Its cumulative mass shows which spectral directions the task needs. The alignment $A$ is a one-number summary; use it together with $\mu_y$, since averaging can hide a small difficult component. For several outputs, sum the squared coefficients over output columns with a fixed output norm. References: [Arora et al.][R6], [Canatar–Bordelon–Pehlevan][R7].

### M3. Unlearnable target fraction and interpolation cost

**Established linear algebra and RKHS quantities; essential companion to M2.** Measure the part of the target outside the kernel's range before reporting an RKHS norm:

```math
r_\perp(y)=\frac{\|(I-KK^\dagger)y\|^2}{\|y\|^2},\qquad
C_{\rm fit}(y)=y^TK^\dagger y\quad\text{if }y\in\operatorname{range}K.
```

$r_\perp$ is the inaccessible fraction on these inputs. When interpolation is possible, $C_{\rm fit}$ is the squared norm of the minimum-norm interpolant in the reproducing kernel Hilbert space, abbreviated RKHS. If interpolation is impossible, its required exact-interpolation cost is infinite. The finite value $y^TK^\dagger y$ then describes only the projected target and must not be called the cost of learning $y$. In particular, it is zero for a target entirely in the nullspace. This corrects a potentially misleading interpretation of the collaborator's reported zero “RKHS norm.” References: [Arora et al.][R6], [Rasmussen–Williams, Chapter 2][R25].

### M4. Ridge bias, noise sensitivity, and accessible target energy

**Adaptation of standard spectral regression identities; high priority.** For a fixed noiseless target $y_*$ and independent zero-mean label noise of covariance $\sigma^2 I$,

```math
\mathbb E\frac{\|S_\alpha(y_*+\varepsilon)-y_*\|^2}{n}
=\frac{\|(I-S_\alpha)y_*\|^2}{n}
+\frac{\sigma^2}{n}\operatorname{tr}(S_\alpha^2).
```

$\varepsilon$ is the noise vector and $\sigma^2$ its per-coordinate variance. This is a **fixed-design prediction identity on the sampled inputs**, not a generalization theorem. Use held-out inputs to measure test error. With correlated Monte Carlo label noise, replace the variance term by $\operatorname{tr}(S_\alpha\Sigma_\varepsilon S_\alpha^T)/n$, where $\Sigma_\varepsilon$ is the full noise covariance.

A bounded target-accessibility summary is $a_y(\alpha)=y^TS_\alpha y/\|y\|^2$. It weights regularized directions by target energy, in contrast to $d_{\rm eff}$. It is not itself a dimension or a test-risk estimate. These formulas follow directly by expanding the squared error and are the project's proposed way of reporting the spectral ideas in [R6–R7][R7].

### M5. Actual NTK, learning time, and optimizer-dependent tangent kernel

**Established; meaningful only after a training rule exists.** Let $J_\theta$ be the Jacobian of the stacked real predictions with respect to the trainable parameters. For Euclidean gradient descent, the empirical neural tangent kernel is $\Theta=J_\theta J_\theta^T$. With a symmetric positive-semidefinite parameter update matrix $M_\theta$, it is instead

```math
\Theta_M=J_\theta M_\theta J_\theta^T,\qquad
\dot r(t)=-\Theta_M r(t)/n.
```

$r(t)$ is the prediction-minus-target residual and $t$ is continuous gradient-flow time for loss $\|r\|^2/(2n)$. The equation holds instantaneously; using a matrix fixed at initialization requires a justified linearization. In that case, with eigenpairs $(\nu_j,v_j)$ of $\Theta_M/n$,

```math
\|r(t)\|^2=\sum_j e^{-2\nu_jt}|v_j^Tr(0)|^2.
```

Use target-dependent time to a stated error, not merely the minimum positive eigenvalue. Record parameter coordinates, learning rates of each parameter group, and output normalization. A Jacobian with respect to auxiliary Gaussian integration variables describes training only if those variables are actually optimized by this rule. References: [Jacot–Gabriel–Hongler][R1], [Yang][R2], [Chizat–Oyallon–Bach][R8].

### M6. Transported kernel discrepancy and regularized operator discrepancy

**Adaptation; directly relevant to dual learning.** After matching inputs and outputs, let $\bar K_A,\bar K_B$ act on the same sample space. Report their relative Frobenius difference and also

```math
E_\alpha=(\bar K_A+\alpha I)^{-1/2}
(\bar K_B-\bar K_A)(\bar K_A+\alpha I)^{-1/2},\qquad
e_\alpha=\|E_\alpha\|_{\rm op}.
```

$E_\alpha$ measures perturbations relative to the regularized directions of $A$. If $e_\alpha<1$, elementary matrix order gives

```math
(1-e_\alpha)(\bar K_A+\alpha I)
\preceq\bar K_B+\alpha I
\preceq(1+e_\alpha)(\bar K_A+\alpha I).
```

This controls regularized inverse sensitivity. It does not establish test equivalence without cross-kernels between training and test points. A small raw Frobenius difference may hide a large change in a weak target-relevant direction. The estimate is asymmetric; report both reference choices if neither architecture is privileged. This construction follows the spectral approximation perspective of [Bach][R30]; the displayed bound is derived here.

### M7. Finite-width fluctuations, tangent-kernel drift, and tangent hierarchy

**Established motivation; proposed measurements.** At fixed level, regulator, data and training parameterization, compare independently initialized width-$m$ kernels $\Theta_m^{(b)}$, where $b$ labels an independent initialization. Measure

```math
V_m=\frac{\mathbb E_b\|\Theta_m^{(b)}-\mathbb E_b\Theta_m^{(b)}\|_F^2}
{\|\mathbb E_b\Theta_m^{(b)}\|_F^2},\qquad
D_m(t)=\frac{\|\Theta_m(t)-\Theta_m(0)\|_F}{\|\Theta_m(0)\|_F}.
```

$V_m$ measures initialization variability; $D_m$ measures drift under training. Add the difference between trained predictions and their initialization-linearized predictions on held-out inputs. Check width dependence empirically; do not assume every composite current has a universal inverse-width correction. Higher tangent tensors describe derivatives of the kernel and may explain drift, but are considerably more costly. References: [Huang–Yau][R3], [Yang][R2], [Halverson–Maiti–Stoner][R28].

### M8. Connected third and fourth moments of current outputs

**Established cumulants; proposed invariant summaries.** For a centered real output vector $X$ of dimension $d$, define $C_{ab}=\mathbb E[X_aX_b]$ and

```math
T_{abc}=\mathbb E[X_aX_bX_c],\qquad
Q_{abcd}=\mathbb E[X_aX_bX_cX_d]
-C_{ab}C_{cd}-C_{ac}C_{bd}-C_{ad}C_{bc}.
```

Indices label both current components and fixed probe positions. Whiten $X$ on the supported covariance subspace using a covariance estimated on separate data, then calculate $\|T\|_F$ and $\|Q\|_F$, their per-component counterparts, and selected contractions. Whitening makes the supported covariance the identity; record the retained dimension and eigenvalue cutoff. Norms are invariant under orthogonal changes of whitened coordinates but still depend on dimension. Biased estimates of squared tensor norms need independent sample splits or explicit bias corrections. Connected current moments can remain nonzero when the elementary fields are Gaussian. References: [Halverson–Maiti–Stoner][R28], [Conformal Fields from Neural Networks][R29]; the specific tensor summaries are proposed here.

**Important qualification.** A scalar kurtosis of one current direction discards a tensor three-point function. The antisymmetric Lie-algebra structure can make a repeated-direction third moment vanish even when mixed current three-point functions are nonzero. Inspect the mixed three-point tensor before concluding that the fourth moment is the first available distinction.

### M9. Projected kurtosis and characteristic-function distance

**Established distribution summaries; low-cost adaptation.** For a unit vector $u$ and centered output $X$, let $Z_u=u^TX$. Its excess kurtosis is $\mathbb E[Z_u^4]/\mathbb E[Z_u^2]^2-3$ when the denominator is positive. Sample projection directions independently of the ensembles. Keep each direction's result; pooling all directions into one scalar mixture can lose information.

For matched $d$-dimensional output laws $P,Q$, define

```math
D_\varphi^2(P,Q)=\int_{\mathbb R^d}
|\varphi_P(t)-\varphi_Q(t)|^2w(t)\,dt,\qquad
\varphi_P(t)=\mathbb E_{X\sim P}e^{it^TX}.
```

$t$ is a Fourier argument and $w$ a fixed integrable positive weight. Characteristic functions are bounded, making this attractive when high moments are noisy. A finite set of arguments produces a diagnostic rather than an identifying distance. With a suitable spectral weight this is an MMD of M10. Reference: [Sriperumbudur–Fukumizu–Lanckriet][R11].

### M10. Maximum mean discrepancy of prior or posterior predictions

**Established; high priority once the observable space is fixed.** For independent $X,X'\sim P$ and $Y,Y'\sim Q$,

```math
\operatorname{MMD}_h^2(P,Q)
=\mathbb E h(X,X')+\mathbb E h(Y,Y')-2\mathbb E h(X,Y).
```

$h$ is a comparison kernel on **whole sampled output vectors**, distinct from the network kernel $K$. A Gaussian $h$ on finite-dimensional real coordinates is characteristic, so the population quantity vanishes exactly when the two laws agree. Choose its bandwidth on a separate pilot, or predeclare several bandwidths and adjust the testing procedure. Use U-statistic estimates and whole-ensemble-label permutations; individual probe positions in one network draw are not independent replicates. The unbiased squared estimate can be negative. If dimensions differ, first map to common observables or state exactly which invariant summary is being compared. References: [Gretton et al.][R10], [Sriperumbudur et al.][R11].

### M11. Sliced Wasserstein and exact spectral Wasserstein

**Established; attractive computationally, with invariance qualifications.** On common $d$-dimensional outputs,

```math
\operatorname{SW}_2^2(P,Q)
=\int_{S^{d-1}}W_2^2((u^T)_\#P,(u^T)_\#Q)\,d\omega(u).
```

$S^{d-1}$ is the unit sphere, $\omega$ its uniform probability measure, $(u^T)_\#P$ the projected law, and $W_2$ the one-dimensional Wasserstein distance using squared displacement. Finite second moments are required. Approximate with independently chosen directions and quantile comparisons. A common rotation of both laws leaves this quantity unchanged; **independent rotations of the two representations need not**. For basis-independent comparisons, fix a physical basis map or minimize over the permitted basis transformations, and describe the information removed.

For spectral comparisons, form an empirical probability measure that assigns each eigenvalue its actual multiplicity divided by matrix dimension. Compute one-dimensional Wasserstein exactly by merging cumulative weights. Do not interpolate repeated eigenvalues as if they were distinct quantile knots: that was the collaborator's corrected error. Spectral Wasserstein loses eigenvectors and therefore target alignment. Reference: [Kolouri et al.][R12].

### M12. Covariance Bures–Wasserstein distance

**Established; useful for Gaussian output laws only after a common output map.** For positive-semidefinite covariances $C,D$ of the same dimension,

```math
d_{\rm BW}^2(C,D)=\operatorname{tr}C+\operatorname{tr}D
-2\operatorname{tr}(C^{1/2}DC^{1/2})^{1/2}.
```

For centered Gaussian distributions this equals squared Wasserstein distance. For non-Gaussian laws it compares only second moments. Include the squared difference of means if the full Gaussian distance is wanted. It vanishes in the collaborator's normalized current sector once component multiplicity is accounted for. Padding output spaces with zeros invents a correspondence; projecting to a specified common observable has a clearer interpretation. Reference: [Bhatia–Jain–Lim][R13].

### M13. Gromov–Wasserstein distance between representation geometries

**Established; relevant when there is no pointwise correspondence.** Let $D^A_{ii'}$ and $D^B_{jj'}$ be within-model distances, and let $a_i,b_j$ be input masses summing to one. Set

```math
\operatorname{GW}^2(A,B)=\min_{\pi\in\Pi(a,b)}
\sum_{ii'jj'}|D^A_{ii'}-D^B_{jj'}|^2\pi_{ij}\pi_{i'j'}.
```

$\Pi(a,b)$ is the set of nonnegative couplings with row sums $a$ and column sums $b$. Distances can come from a PSD kernel, $D_{ii'}^2=K_{ii}+K_{i'i'}-2K_{ii'}$, or from Hellinger distances between probability vectors. GW compares intrinsic geometry and can accommodate different numbers of points. It may find a correspondence unrelated to the physical duality. Report the cost of the **fixed physical map** separately from a fitted optimum. Entropic regularization changes the numerical objective, and local optimization does not certify the global minimum. Reference: the user's [Chowdhury–Mémoli paper][R9].

### M14. Nonlinear orbit kernels and orbit distinguishability

**Established kernel construction; recommended project adaptation.** Let $q_a$ be the charge vector associated with representation label $a$, and let $O$ denote its simple-current orbit. Form a probability measure $\mu_O=|O|^{-1}\sum_{a\in O}\delta_{q_a}$ and define

```math
K_{\rm orb}(O,O')=
\frac{1}{|O||O'|}\sum_{a\in O}\sum_{b\in O'}
\exp\!\left[-\frac{\|q_a-q_b\|^2}{2\tau^2}\right].
```

$\tau>0$ is a bandwidth fixed before evaluation. This is the inner product of kernel mean embeddings of the orbit distributions. Its associated squared distance is $K_{\rm orb}(O,O)+K_{\rm orb}(O',O')-2K_{\rm orb}(O,O')$. It retains information beyond the common charge mean. Apply M1–M4 to this kernel and **orbit-invariant targets**. There is no need to abandon those targets merely because a linear kernel failed. Orbit averaging must follow the nonlinear feature map. A nonlinear function of already averaged charges remains constant. References: [Mroueh–Voinea–Poggio][R14], [Sriperumbudur et al.][R11], [Mei–Misiakiewicz–Montanari][R15]. The strict-rank result and the finite examples are given below.

### M15. Symmetry residual and the dimension retained by an invariant learner

**Adaptation; measures which information the learner preserves.** Let $g$ range over a finite symmetry group $\mathcal G$, with uniform measure, and let $R_g$ be its specified action on outputs. Define

```math
E_{\mathcal G}(f)=\mathbb E_{x,g}\|f(gx)-R_gf(x)\|^2.
```

For invariant scalar targets $R_g=I$. For equivariant currents it is generally not the identity. Use the same input law and output normalization on both sides. A small residual is meaningful only together with prediction accuracy, since a constant or zero output can satisfy it trivially. When the group permutes the sampled inputs, average its permutation matrices to obtain a projector $P_{\mathcal G}$; the invariant kernel is $P_{\mathcal G}KP_{\mathcal G}^T$. Its effective dimension describes the invariant directions retained at a given regularization. References: [Mroueh et al.][R14], [Mei et al.][R15].

### M16. Model Fisher information and Fisher–Rao response

**Established; useful after specifying a likelihood.** For predictive density $p_\theta(y\mid x)$ and input law $\nu$,

```math
F(\theta)=\mathbb E_{x\sim\nu}\mathbb E_{y\sim p_\theta(\cdot\mid x)}
[\nabla_\theta\log p_\theta(y\mid x)\nabla_\theta\log p_\theta(y\mid x)^T],
\qquad ds^2=d\theta^TF(\theta)d\theta.
```

$F$ measures local distinguishability of predictive distributions and $ds^2$ is the Fisher–Rao line element. Under regularity, a small parameter displacement produces expected predictive KL divergence $ds^2/2$ to leading order. Raw eigenvalues and Euclidean effective ranks of $F$ depend on parameter coordinates. The line element transforms correctly under smooth invertible changes of coordinates; a cross-architecture geodesic requires a specified common statistical manifold.

For Gaussian regression with fixed noise variance $\sigma^2$, $F=J_\theta^TJ_\theta/(n\sigma^2)$. Its nonzero eigenvalues are those of $\Theta/(n\sigma^2)$. Thus Fisher is **not automatically new information beyond the NTK**, even after training. With classification it weights output directions by predictive uncertainty. Distinguish the model Fisher from an outer product of gradients evaluated at observed labels: the latter is the empirical Fisher and is generally different. References: [Liang et al.][R16], [Kunstner–Balles–Hennig][R17].

### M17. Fisher geometry relative to a parameter metric; Task2Vec

**Adaptation and established task embedding, respectively.** Supply a positive-definite reference metric $G_\theta$ for parameter perturbations, rather than silently using coordinatewise Euclidean units. The generalized eigenproblem

```math
Fv=\zeta G_\theta v
```

defines sensitivities $\zeta$ per unit allowed perturbation. Their effective dimension is $\sum_j\zeta_j/(\zeta_j+\alpha_F)$, where $\alpha_F>0$ is a chosen sensitivity threshold. This spectrum is unchanged by simultaneous congruence transformations of $F$ and $G_\theta$. A prior covariance can define a **local** reference metric on supported parameters, but does not canonically solve nonlinear coordinate changes, singular priors, or cross-model matching.

Task2Vec instead compares tasks through a common probe network and a Fisher-based embedding. Use one probe architecture for both tasks, or a justified common observable embedding. Comparing diagonal Fisher vectors of unrelated parameter spaces is not Task2Vec and has no natural coordinate correspondence. References: [Achille et al.][R18], [Kunstner et al.][R17]. The generalized-spectrum proposal is stated here.

### M18. CKA, SVCCA, PWCCA, and representation shape

**Established; secondary descriptive quantities.** Evaluate two representation matrices $Z_A\in\mathbb R^{n\times d_A}$ and $Z_B\in\mathbb R^{n\times d_B}$ on the same inputs. With centered Gram matrices $K_c=HZ_AZ_A^TH$ and $L_c=HZ_BZ_B^TH$, linear centered kernel alignment is

```math
\operatorname{CKA}(Z_A,Z_B)=\frac{\operatorname{tr}(K_cL_c)}{\|K_c\|_F\|L_c\|_F}.
```

It permits unequal feature dimensions and is invariant to orthogonal basis changes and isotropic rescaling. It is not invariant to arbitrary invertible feature transformations and is undefined when a centered Gram matrix is zero. SVCCA reduces singular directions before canonical correlation analysis; PWCCA weights canonical correlations by representation contributions. Fix truncation using separate data, since CCA can become uninformative when dimensions exceed sample size. Generalized shape distances explicitly optimize over permitted transformations and can satisfy distance axioms. None establishes equal predictions or equal training behavior. References: [Kornblith et al.][R19], [Raghu et al.][R20], [Morcos et al.][R21], [Williams et al.][R22].

### M19. Constrained transfer or model-stitching penalty

**Established operational idea; recommended once features are trainable.** Fix a representation $z_A$, a target-side readout $h_B$, and a limited adapter class $\mathcal A$. Fit $a\in\mathcal A$ on training data and measure on held-out data

```math
\Delta_{A\to B}=R(h_B\circ a\circ z_A)-R(h_B\circ z_B).
```

$R$ is the declared expected task loss, estimated on the test set; $z_B$ is the native representation. Report both directions, adapter parameter count and training cost. A powerful adapter can learn the task independently and make the test uninformative. This can be used for one-layer fields with a separately specified readout; it does not logically require a deep network. Reference: [Bansal–Nakkiran–Barak][R23].

### M20. Shared invariance under targeted perturbations

**Established motivation, adapted to known physics transformations.** STIR compares whether inputs that preserve one model's representation also preserve another's. Here, use known transformations—simple currents for appropriate scalar targets, Weyl changes, valid basis changes, or transported analytic continuations—before unconstrained adversarial searches. Measure $\mathbb E\|z_B(x')-z_B(x)\|^2$ subject to $\|z_A(x')-z_A(x)\|\leq\epsilon$, with a declared allowed perturbation set. The threshold $\epsilon$ controls how closely $A$ is held fixed. Use equivariance when the observable transforms nontrivially. This comparison is directional and can be sensitive to how $x'$ is found. Reference: [Nanda et al.][R24].

### M21. Bayesian evidence, posterior predictive distance, and PAC-Bayes complexity

**Established; applicable even to a linear probabilistic learner.** Let $\mathcal D$ be observed training data. Evidence is $p_A(\mathcal D)=\int p_A(\mathcal D\mid\theta)\rho_A(d\theta)$. For a zero-mean Gaussian prior over scalar predictions with covariance $C_A$ and Gaussian noise covariance $\Sigma$, write $V_A=C_A+\Sigma$ and

```math
-\log p_A(y\mid X)=\tfrac12y^TV_A^{-1}y
+\tfrac12\log\det V_A+\tfrac n2\log(2\pi).
```

$X$ here denotes the input dataset. Evidence trades data fit against prior concentration; unequal likelihoods, noise conventions, or output units confound its comparison. Equal transported full prior-predictive laws and equal likelihoods give equal posterior predictions and evidence, even with different parameter counts. An identical covariance suffices only for Gaussian laws.

For a posterior parameter law $Q$ and data-independent prior $P$, $\operatorname{KL}(Q\|P)$ enters PAC-Bayes bounds together with empirical risk and sample size. It is a distribution-sensitive complexity, not a bare architecture score. Use a bound suited to the actual loss and independent sample unit; unbounded correlator losses do not satisfy bounded-loss assumptions automatically. References: [Rasmussen–Williams][R25], [Alquier][R26].

### M22. Task-preserving compression and the cost–error frontier

**Operational definition proposed here, informed by compression bounds.** For declared cost $C$ and test-risk tolerance $\epsilon$, define

```math
C_A^*(\epsilon)=\inf_{m,\,\mathcal L,\,a}
\{C(A,m,\mathcal L,a):R(A,m,\mathcal L,a)\leq\epsilon\}.
```

$\mathcal L$ ranges only over the allowed training procedures and $a$ over allowed output adapters. Count their tuning cost too. In practice report the best tested configurations, not an uncomputed global infimum. A compression claim requires lower cost at comparable risk, uncertainty, and symmetry or block accuracy. Report parameters, stored random features, peak memory, forward operations, training wall time, and any contour integration or Monte Carlo sampling cost separately before choosing one objective. Also compare ordinary low-rank feature reduction and distillation at the same budget. Reference: [Arora–Ge–Neyshabur–Zhang][R27]. The chosen physics observable and its allowed error define the compression problem.

### M23. Block fidelity and differential-equation or monodromy residuals

**Physics-informed adaptations; needed for the proposed data.** For two nonzero transported complex block vectors $b_A(x),b_B(x)$ with a fixed positive Hermitian inner product,

```math
F_{\rm block}(x)=\frac{|b_A(x)^*b_B(x)|^2}{\|b_A(x)\|^2\|b_B(x)\|^2}.
```

This is projective fidelity: it ignores a scalar amplitude and phase at each $x$. Record amplitude error and phase-sensitive transport or monodromy error separately; otherwise a physically wrong phase can be invisible. A differential-equation residual is $E_{\rm KZ}=\mathbb E_x\|\mathcal D_{\rm KZ}b(x)\|^2$, where $\mathcal D_{\rm KZ}$ is the chosen Knizhnik–Zamolodchikov differential operator including representation matrices and level convention. A zero vector satisfies this equation, so normalized boundary or initial data are also essential. Exact equations used to construct training labels are allowed benchmarks for learning, but cannot simultaneously count as an independent derivation of the physics. Reference: [Pauly][R32] for the required structure of conformal-block maps; see also the repository's manuscript conventions.

### M24. Sampling cost and observable estimation error

**Standard statistical quantities, indispensable for this particular ensemble.** If a scalar observable has estimator variance $v/S$ from $S$ independent network draws, equal-error comparison depends on $v$, not just width or channel count. For correlated draws with autocorrelation $\rho_t$ at lag $t$, an asymptotic effective count is $S_{\rm eff}=S/(1+2\sum_{t\geq1}\rho_t)$ when the sum exists. Estimate it for the actual observable, retaining correlations between numerator and denominator in reweighted expectations. Compare elapsed CPU time to a stated standard error. A positive-law MMD comparison cannot be applied directly to a complex-weighted path integral as though its weights were sampling probabilities. These are proposed reporting requirements; no sampling-efficiency experiment on a WZW ensemble was run in Phase 1.

### Practical ordering

| Question | Measurements to lead with | Supporting measurements | Main limitation |
|---|---|---|---|
| Do common observables agree? | M23, M6, transported prediction error | M10, M13 | The physical map must be supplied |
| Do initialization laws differ? | M8–M11 | M12, M18 | Must use valid probability laws and common observables |
| Can the desired target be learned? | M2–M4, M14 | M1, M15 | Full rank can still be badly conditioned |
| Do training dynamics differ? | M5, M7 | M16–M17 | Coordinates, likelihood and optimizer matter |
| Can one ensemble be cheaper? | M22, M24, held-out risk | M19, M21 | Field counts are only one part of cost |

The central comparison should retain at least three numbers: a difference in the common physics observables, a difference in task performance, and a difference in cost. An architecture-distance scalar cannot replace all three.

## 2. What is the comparison actually claiming?

### 2.1 Four distinct notions of equivalence

An affine algebra realized by ensemble correlators does not by itself identify a supervised learning problem. One randomly initialized network is a sample of the field ensemble, not a complete set of WZW correlation functions. Distinguish:

1. **Algebraic correspondence:** selected representations, fusion data, or conformal-block spaces are related by a specified level-rank construction.
2. **Equality of an observable law:** after an observable map, two positive ensemble laws induce the same distribution of those observables.
3. **Equality of learning:** specified learners have the same predictions or risks on mapped data.
4. **Lower cost:** one implementation achieves the required risk and observable accuracy with fewer resources.

Each requires additional assumptions beyond the previous one. Equality of an algebraic invariant need not give equality of the complete random-field law. Equality of an initialization law need not give equality of Euclidean-gradient training. Equal predictors can require different computational effort.

For the simply connected $SU$ theories, even the numbers of integrable representation labels differ:

```math
L_{N,k}=\binom{N+k-1}{N-1},\qquad
L_{k,N}=\binom{N+k-1}{k-1}.
```

$L_{N,k}$ counts dominant affine labels at level $k$. For $SU(2)_3$ and $SU(3)_2$ these are four and six. Transposition of Young diagrams is used together with simple-current identifications and other convention-dependent data; there is no general one-to-one map of all individual labels. [Naculich–Schnitzer, Section 2][R31]

The known central charges also distinguish the full CFTs: $c_{N,k}=k(N^2-1)/(N+k)$ and $c_{k,N}=N(k^2-1)/(N+k)$, where $c$ is the Virasoro central charge. In the example they are $9/5$ and $16/5$. Their sum is $Nk-1$, compatible with the conformal embedding into $SU(Nk)_1$, rather than equality of the complete theories. These are cited mathematical facts, **not measured outputs**. No production estimator was modified or supplied these formulas.

For conformal-block data, specify the surface, puncture labels, allowed channels, common sector, pairing, basis normalization, scalar factors, and continuation paths. Rank-level theorems can involve a dual vector space and a level-one factor; Pauly's general theorem is not an unconditional equality of arbitrary block spaces. Specialize the construction to the proposed examples before numerical comparison. [Pauly][R32]

### 2.2 The statistical learning problem

Choose a common input space $\mathcal X$, input law $\nu$, input map $T$, output map $U_x$, and observable readout as in Section 1. Establish this correspondence independently of held-out targets. A clean first task is regression of a selected block amplitude, or a fixed linear functional of a block vector, on a compact set of cross-ratios away from singularities and branch cuts. Include channel labels whenever several independent blocks are present. Scalar simple-current-invariant observables give a separate task on representation orbits. Matching only fusion labels does not establish equality of position-dependent conformal blocks.

For a learner $f$, define

```math
R(f)=\mathbb E_{x\sim\nu}\mathbb E_{y\mid x}[\ell(f(x),y)].
```

$R$ is test risk, $y$ the target observation and $\ell$ the stated loss. Hold fixed input distribution, label noise, train/validation/test construction and output norm. If the bridge is nonunitary, transport the output metric as well; a coordinate change must not silently become a change of task.

Exact or numerically solved block equations can provide a controlled **learning benchmark**. Labels estimated from independent neural ensembles instead test the larger NN–WZW program but carry correlated Monte Carlo errors. The first route is appropriate for feasibility; it does not claim that a network discovered the CFT defining its labels.

### 2.3 Counting fields is not yet counting computation

The manuscript's standard Wakimoto realization has $N-1$ bosons and $N(N-1)/2$ first-order $\beta\gamma$ pairs. Counting the two fields in each pair separately gives $N^2-1$ formal scalar field slots. They are not automatically independent ordinary real neural outputs: ghost contractions, shared atom variables, derivatives, and complex coefficients matter. General current polynomials and quantum normal-ordering corrections add work. [de Boer–Fehér][R33]

The collaborator's CK/Gaussian-channel construction instead assigns $2Nk$ elementary channels, unchanged by exchanging $N$ and $k$. These are different resource conventions, not contradictory calculations.

| Pair orientation | Wakimoto scalar field slots | CK elementary channels | Interpretation |
|---|---:|---:|---|
| $SU(3)_2\to SU(2)_3$ | $8\to3$ | $12\to12$ | Field count can fall; channel count need not |
| $SU(6)_2\to SU(2)_6$ | $35\to3$ | $24\to24$ | A field-count ratio is not a runtime ratio |
| $SU(4)_3\to SU(3)_4$ | $15\to8$ | $24\to24$ | Cost depends on the actual observable |

For width $m$ per formal amplitude stream, the first count suggests $(N^2-1)m$ trainable amplitudes if momenta and phases are frozen. Optimizing frequencies and phases introduces parameters and can move the network away from its original prior-defined ensemble. Training a readout, updating variational ensemble weights, and moving the random-feature atoms are different projects.

At infinite width, parameter savings are not a finite resource statement. Compare operator approximation cost or finite-width implementations at fixed error. Quadrature samples used after analytically taking the infinite-width limit must not be relabelled as finite-width neurons. The existing manuscript explicitly makes that distinction.

## 3. What the collaborator established, and what changes here

The supplied document contains the same AG0–AG5/ML0–ML1 narrative twice, following a metadata header. Both portions were read. Its stated commit, `07720af`, exists locally. Selected source files and saved summaries were inspected from that commit without checking out another branch. The saved tangent summary explicitly calls its object a prior Jacobian kernel, not a training NTK. The earlier experimental tables were not all recomputed in this phase.

| Earlier finding | Interpretation retained | Consequence |
|---|---|---|
| Complex probe matrix was not Hermitian PSD | Chiral correlators are not automatically ordinary covariances | Use correct conjugation or realified outputs |
| Current covariance factors into component identity times a probe kernel | Normalized second-order shape is insensitive to level there | Another spectral scalar will not recover lost information |
| Prior tangent kernel is twice the current covariance | Those Gaussian-coordinate derivatives add no independent second-order geometry | Choose trainable variables before calculating a training NTK |
| Local root/screening geometry differs while mapped modular probability geometry agrees | Local distinctions can coexist with selected quotient invariants | Local distance does not imply a learning gap |
| Equal-$2Nk$ controls distinguish the mapped modular geometry | Channel budget was addressed for that comparison | Retain matched controls in later learning studies |
| Orbit-averaged linear charge kernel is constant | Nonconstant centered orbit targets are inaccessible | Change the kernel before changing a natural target |
| No duality-specific learning effect for that linear kernel | The tested learner was structurally unsuitable | This does not rule out nonlinear orbit learners |

Three additions change the forward direction. First, moving to a non-orbit-invariant task is an option but not necessary: M14 retains the original task and changes the nonlinear representation. Second, Fisher spectra can repeat NTK information under Gaussian regression. Third, the $1/k$ kurtosis law is correct for an independent real bilinear analogue but must not be identified with all Wakimoto current cumulants. Odd mixed moments and sampling positivity require attention.

This concerns the literature/metric branch. The direct-action research state still reports unresolved continuum normalization and interacting benchmarks. Nothing here upgrades that status or restarts production calculations.

## 4. Useful derivations and limitations

### 4.1 What the entire effective-dimension curve tells us

For a finite PSD matrix, $d_{\rm eff}(\alpha)$ is determined by its nonzero eigenvalues with multiplicity. Equality for every positive $\alpha$ determines that nonzero spectrum: the rational function has poles at negative eigenvalues with corresponding residues. It does not identify eigenvectors, and added zero directions are invisible. This follows directly from M1.

If transported kernels agree on all training and test inputs, initial predictions agree, and the same loss, regularization and optimizer are used in a valid fixed-kernel regime, their kernel predictors and gradient-flow trajectories agree. If one kernel is a positive scalar $c$ times the other everywhere, matching ridge by that factor and rescaling gradient-flow time recovers the same predictions. Here $c$ is a kernel scale, unrelated to central charge.

Equal effective-dimension curves, traces, CKA, or training Gram matrices alone are weaker. The executed two-coordinate control gives a factor of 100 in fitting time with identical effective-dimension curves. Test equivalence also requires cross-kernels.

### 4.2 Why the linear orbit kernel collapses

An integrable affine Dynkin label is an $N$-tuple $a=(a_0,\ldots,a_{N-1})$ of nonnegative integers summing to $k$. The simple current cyclically rotates these coordinates. Each coordinate averages to $k/N$. This holds for shorter orbits too, because repeated group elements repeat every distinct orbit element equally often.

Let $q_a$ be the finite charge vector, a fixed invertible linear transform of $(a_1,\ldots,a_{N-1})$. All orbit-mean charges equal one vector $\bar q$. Consequently

```math
K_{\rm lin,orb}(O,O')=\bar q^T\bar q.
```

The matrix has rank one at positive level and rank zero after centering. Every centered orbit-invariant target is orthogonal to linear charge features when averaging and centering use the same orbit-consistent measure. Uniform label weights satisfy this condition; arbitrary unequal weights within an orbit need not.

### 4.3 Nonlinear repair and strict positivity

Let $G$ be the Gaussian kernel matrix on all distinct charge points, and $P$ the matrix averaging labels into disjoint orbits. Row $O$ of $P$ has entries $1/|O|$ on that orbit and zero elsewhere. Gaussian kernels are strictly positive definite on finitely many distinct Euclidean points, and the charge map here is injective. Disjoint nonempty row supports give $P$ full row rank. For a nonzero real orbit-coefficient vector $v$,

```math
v^TPGP^Tv=(P^Tv)^TG(P^Tv)>0.
```

Thus the Gaussian orbit kernel has rank equal to the number of orbits, including shorter orbits, and centered rank one less. Merely invoking a characteristic kernel is not the whole proof: distinct measures need not have linearly independent embeddings, whereas the disjoint orbit measures here do.

This establishes possible interpolation of arbitrary orbit labels, not efficient learning or equal dual geometry. Very small eigenvalues can make effective dimension far smaller than algebraic rank. Select bandwidth using training/validation data. A quadratic feature map is a cheaper alternative, but lacks the Gaussian construction's general ability to distinguish all these finite orbits.

### 4.4 Higher moments: finite level and finite width

For independent standard real Gaussian vectors $\chi,\psi$, a real matrix $M$, $X=\chi^TM\psi$, and $A=MM^T$, conditioning on one vector gives

```math
\log\mathbb E e^{tX}=-\tfrac12\log\det(I-t^2A),\qquad
\kappa_{2r}(X)=(2r-1)!\operatorname{tr}(A^r).
```

$t$ is a real argument satisfying $I-t^2A\succ0$, $r\geq1$ an integer, and $\kappa_j$ the order-$j$ cumulant. For independent copies $X_s$ and $J_k=k^{-1/2}\sum_{s=1}^kX_s$,

```math
\kappa_{2r}(J_k)=k^{1-r}(2r-1)!\operatorname{tr}(A^r).
```

This is the collaborator's valid calculation. The scalar case $M=1$ has variance one and excess kurtosis $6/k$. Its characteristic function is $(1+t^2/k)^{-k/2}$ for real Fourier argument $t$. These formulas are rederived here and checked by sampling.

All odd joint cumulants of independent-two-family bilinears vanish: changing the sign of the first Gaussian family reverses every such observable while preserving its law. This cannot reproduce a nonzero nonabelian current three-point function. In a convention with

```math
J^a(z)J^b(w)\sim\frac{k\delta^{ab}}{(z-w)^2}
+\frac{i f^{ab}{}_{c}J^c(w)}{z-w},
```

$z,w$ are complex insertion coordinates, $J^a$ the currents, $\delta^{ab}$ the Kronecker symbol, and $f^{ab}{}_{c}$ the structure constants in an orthonormal invariant-form convention. Taking a further current expectation yields a mixed three-point coefficient proportional to $k f^{abc}$. Normalizing each current by $\sqrt{k}$ leaves a coefficient proportional to $f^{abc}/\sqrt{k}$. Signs and fixed factors depend on conventions. This follows from the stated OPE, not from a new measurement. [de Boer–Fehér][R33]

Conjugate and unconjugated moments must be distinguished. Hermitian covariance is positive for a positive sampling law with appropriate conjugation. A real probe grid can make a chosen surrogate kernel PSD without proving it is the original chiral WZW measure.

Finally, increasing the channel count $k$ is different from increasing the constituent network width $m$. Nonlinear composites of Gaussian limiting fields need not be Gaussian. A later study should vary level and width independently at fixed infrared and ultraviolet cutoffs before studying cutoff removal.

### 4.5 Initialization laws do not determine Euclidean training

For $f_\theta(x)=\theta x$ with $\theta\sim\mathcal N(0,1)$, use the equivalent parameterization $\theta=c\eta$, $\eta\sim\mathcal N(0,c^{-2})$, where $c$ is a fixed nonzero real scale. The function prior is unchanged, but the Euclidean NTK with respect to $\eta$ is $c^2xx'$ instead of $xx'$. Equal initialization correlators need not imply equal training speed.

Fisher–Rao response pairs the Fisher tensor with a tangent displacement; that pairing survives the coordinate change. Raw Fisher eigenvalues do not. With redundant parameters, specify how identifiable directions are handled: an arbitrary Euclidean pseudoinverse is not a universal solution to reparameterization invariance.

### 4.6 A starting NTK calculation for the actual annular feature family

The following calculation makes the distinction between prior covariance and trainable geometry explicit for a real elementary cosnet. It is derived here; it does not assume that this scalar field alone realizes WZW. Let

```math
f_m(x)=\frac1{\sqrt m}\sum_{r=1}^m a_r\cos(\omega_r^Tx+b_r).
```

$x\in\mathbb R^2$ is an input, $m$ the width, $a_r$ independent centered Gaussian amplitudes with variance $\sigma_a^2$, $b_r$ independent phases uniform on $[0,2\pi)$, and $\omega_r$ independent isotropic annular frequencies. All three families are independent. Write $u_r(x)=\omega_r^Tx+b_r$. If amplitude, phase and Cartesian-frequency parameters have scalar update coefficients $\eta_a,\eta_b,\eta_\omega\geq0$, their generalized empirical NTK is

```math
\Theta_m(x,x')=\frac1m\sum_r\left[
\eta_a\cos u_r(x)\cos u_r(x')
+a_r^2\sin u_r(x)\sin u_r(x')
\left(\eta_b+\eta_\omega x^Tx'\right)\right].
```

A zero update coefficient freezes its parameter group. These coefficients are part of the optimizer, not fitted kernel hyperparameters unless explicitly declared. At initialization, the law of large numbers and phase averaging give

```math
\Theta_\infty(x,x')=
\frac{\eta_a+\sigma_a^2\eta_b+\sigma_a^2\eta_\omega x^Tx'}2\,\Psi(x-x'),
\qquad
C_\infty(x,x')=\frac{\sigma_a^2}{2}\Psi(x-x').
```

$C_\infty$ is the elementary field covariance and $\Psi(\Delta)=\mathbb E_\omega\cos(\omega^T\Delta)$ its frequency characteristic function. For a purely log-uniform radial law between positive cutoffs $r_{\min}<r_{\max}$,

```math
\Psi(\Delta)=\frac1{\log(r_{\max}/r_{\min})}
\int_{r_{\min}}^{r_{\max}}J_0(r\|\Delta\|)\frac{dr}{r}.
```

$J_0$ is the Bessel function of the first kind of order zero and $\Delta=x-x'$. Changing the frequency sampling law changes the integration density. A multiplicative feature envelope also changes covariance normalization and NTK derivatives, and must be included explicitly. Training frequencies additionally differentiates such an envelope. The repository's factor-of-two convention in Fourier arguments must also be carried through. This is the random-feature construction of [Rahimi–Recht][R34] with an annular rather than Gaussian spectral law.

The displayed covariance also holds exactly at finite width after averaging over initialization; the empirical NTK needs the large-width limit to become deterministic. Amplitude-only training makes the limiting NTK proportional to that covariance. Cartesian-frequency training adds a position-dependent factor and generally breaks that proportionality. Optimizing log-radius and angle instead gives different derivatives and a different Euclidean NTK; it cannot be substituted into the Cartesian formula unchanged. Composite currents require the chain rule through the actual boson/ghost fields, their shared parameters, derivatives and normal ordering. Thus even the elementary formula supplies a concrete first calculation, but is not a derived NTK for the complete Wakimoto ensemble. The large-width limit here is an initialization limit; persistence during training still requires the conditions discussed in [R1][R1] and [R8][R8].

## 5. Executed demonstrations

The examples were selected and written before their main results were inspected. The effective [main protocol](results/main_v1/protocol.json) has SHA-256 `de652ec3e9079f1d8a914136e42ddb7086e87bd84ac69b53bf1dafd300ab1c8b`. Each run records source hashes, package versions, numerical arrays and a script snapshot. No example imports or executes a WZW sampler.

### 5.1 Equal spectrum, unequal target response

Use $K_A=\operatorname{diag}(8,0.08)$, $K_B=\operatorname{diag}(0.08,8)$, and $y=(1,0)^T$, where $\operatorname{diag}$ forms a diagonal matrix. The code uses unnormalized ridge $\lambda=0.1$ and the sum-loss clock $\dot r=-Kr$. M5's mean-loss clock differs by $n=2$.

| Quantity | A | B |
|---|---:|---:|
| Effective dimension at $\lambda=0.1$ | 1.43210 | 1.43210 |
| Squared ridge residual | 0.000152416 | 0.308642 |
| Time to squared residual 0.01 | 0.287823 | 28.7823 |
| Squared minimum interpolation norm | 0.125 | 12.5 |

![Equal spectra and unequal fitting dynamics](results/main_v1/01_equal_spectra.png)

Equality of the entire effective-dimension curve does not fix target-dependent fitting. This example does not establish held-out generalization or compare a dual pair. Raw matrices and curves: [spectrum_arrays.npz](results/main_v1/spectrum_arrays.npz).

### 5.2 Equal covariance, unequal higher moments

For each $k$, generate 16 independent replicates of 20,000 real scalar bilinear sums. Use the bias-corrected sample excess-kurtosis estimator. Errors are standard errors across replicate estimates, not exact confidence intervals.

| Channels $k$ | Mean variance | Excess kurtosis, mean ± SE | Exact $6/k$ |
|---:|---:|---:|---:|
| 2 | 0.99579 | 2.96098 ± 0.06234 | 3.0 |
| 3 | 1.00099 | 1.99422 ± 0.03285 | 2.0 |
| 4 | 0.99717 | 1.49940 ± 0.03095 | 1.5 |
| 6 | 0.99560 | 0.97892 ± 0.01735 | 1.0 |
| 12 | 1.00293 | 0.51510 ± 0.01338 | 0.5 |

![Bilinear higher moments and characteristic functions](results/main_v1/02_higher_moments.png)

Left: sample means with twice the SE. Right: derived characteristic functions, not empirical estimates. Results support the analogue and motivate higher moments; they do not derive WZW current cumulants. [cumulant_arrays.npz](results/main_v1/cumulant_arrays.npz) saves per-replicate statistics and one sample array per level. All samples can be regenerated from the recorded seed.

### 5.3 Executed repair of the linear orbit collapse

The charge metric uses the inverse Cartan matrix of $A_{N-1}$, long roots of squared length two, and charge scale $1/\sqrt{N+k}$. For finite Dynkin vectors $a,b$ and Cartan matrix $C$, their inner product is $a^TC^{-1}b/(N+k)$. This is known representation geometry chosen for a diagnostic, not an inferred quantum level shift. Gaussian bandwidth is fixed to one; numerical rank uses absolute tolerance $10^{-10}$.

| Theory | Labels | Orbits | Linear rank | Gaussian rank | Smallest Gaussian eigenvalue |
|---|---:|---:|---:|---:|---:|
| $SU(2)_3$ | 4 | 2 | 1 | 2 | 0.00876835 |
| $SU(3)_2$ | 6 | 2 | 1 | 2 | 0.00211675 |
| $SU(2)_6$ | 7 | 4 | 1 | 4 | $2.74710\times10^{-8}$ |
| $SU(6)_2$ | 21 | 4 | 1 | 4 | 0.000192649 |
| $SU(3)_4$ | 15 | 5 | 1 | 5 | $9.49683\times10^{-6}$ |
| $SU(4)_3$ | 20 | 5 | 1 | 5 | $8.33811\times10^{-5}$ |

![Nonlinear orbit kernels retain more directions](results/main_v1/03_orbit_kernel_repair.png)

Orbit-mean charge spreads are at most $1.12\times10^{-16}$. The Gaussian kernels retain every orbit direction, including shorter orbits. But $SU(2)_6$ has condition number about $1.22\times10^8$: rank alone overstates practical accessibility. This repairs exact information loss, without proving generalization or a duality-specific advantage. Matrices: [orbit_arrays.npz](results/main_v1/orbit_arrays.npz).

### 5.4 Finite-width learning with annular Fourier networks

This is a controlled learning example, not conformal-block training. Inputs are uniform on $[-1,1]^2$ with even noiseless target $y_*(x)=\cos(1.2x_1)+0.5\cos(2x_2)$; $x_1,x_2$ are input coordinates. Training and validation labels have independent Gaussian noise of standard deviation 0.05. Each replicate has 64 training, 64 validation and 512 test inputs.

Frequencies $\omega_r$ have uniform angles and log-uniform radii in $[0.2,4]$; phases $b_r$ are uniform on $[0,2\pi]$. There is no exponential radial envelope. At feature count $m$, compare

```math
\varphi_r(x)=\sqrt{2/m}\cos(\omega_r^Tx+b_r),\qquad
\bar\varphi_r(x)=\frac{\varphi_r(x)+\varphi_r(-x)}2
=\sqrt{2/m}\cos(\omega_r^Tx)\cos b_r.
```

$r=1,\ldots,m$ indexes features. The second map enforces simultaneous sign reversal $x\mapsto-x$. Only readout amplitudes are trained, with a free intercept. Frequencies and phases are fixed. Ridge regression is solved exactly; validation chooses among four prespecified ridges. The amplitude-training NTK is the feature Gram matrix. There is no feature learning.

Ten independent data/feature replicates are used. Within each, the models share data and frequency draws; widths are nested. Test errors use noiseless targets.

| Width | Ordinary test MSE, mean ± SE | Invariant test MSE, mean ± SE |
|---:|---:|---:|
| 16 | 0.001806 ± 0.000360 | 0.000473 ± 0.000073 |
| 32 | 0.001090 ± 0.000122 | 0.000505 ± 0.000084 |
| 64 | 0.001221 ± 0.000174 | 0.000539 ± 0.000074 |
| 128 | 0.001141 ± 0.000167 | 0.000633 ± 0.000109 |

![Finite-width learning on a known invariant target](results/main_v1/04_finite_width_learning.png)

The plot shows twice the SE. Symmetry averaging lowers mean held-out error at each tested width. There is no monotonic improvement with width, no claim of improvement on every seed, and no fitted significance threshold. Averaging changes feature norms and kernel scale; separate ridge selection helps but a finite ridge grid does not remove every scale effect. Readout parameter counts are equal, and no comparative runtime or memory measurement was made. Thus the result illustrates task-aligned invariance, not level-rank compression. Per-seed records: [results.json](results/main_v1/results.json). Representative predictions: [finite_width_arrays.npz](results/main_v1/finite_width_arrays.npz).

## 6. Recommended course of action after Phase 1

### First: settle the common observable and architecture family

Choose between a **learning project on mapped observables** and a **distributional project on local current ensembles**. They have different success criteria.

For learning, use $SU(2)_3\leftrightarrow SU(3)_2$ to establish notation and an explicitly mapped nontrivial block sector. Its two orbit labels per side are too few for a convincing statistical benchmark on orbits alone. Continuous cross-ratio dependence or the five-orbit pair $SU(3)_4\leftrightarrow SU(4)_3$ provides more structure, although five orbits is still small. Hold out whole orbits or block families when claiming generalization across them. Two members of one invariant orbit split between training and test do not establish independent label generalization.

Declare whether the model uses standard Wakimoto fields, CK channels, or a learned readout on fixed representations. An RBF on charge labels is a useful nonlinear baseline. To call it an architecture-derived NTK, still exhibit a finite trainable network whose parameter derivatives realize it under the stated prior and limit. A convenient kernel is not the physical ensemble by naming alone.

### Second: test whether the target occupies distinguishable directions

Compare the nonlinear orbit kernel, a lower-degree invariant feature baseline, and the existing linear null. Before extensive training, calculate $r_\perp$, target spectral mass, ridge bias and effective dimension. Use held-out target families or cross-ratio intervals, plus wrong-bridge and random-label controls. Do not tune a physical map on the target values later used to validate it.

A clean theoretical objective is a sufficient condition for equality or bounded difference of transported regularized predictors, using M6 and matched test cross-kernels. Then explain any observed learning difference through target alignment and finite-width variability. This remains useful even if the two best risks agree.

### Third: compare resources at fixed accuracy

Report equal-width and equal-total-cost experiments. Include equal-$2Nk$ nondual controls for CK and matched field/parameter budgets for Wakimoto. If a nondual control has no semantic map, use a shared generic target family rather than inventing one.

Before final evaluation, specify acceptable test-error differences and meaningful cost reductions. Use paired data splits, independent initializations, uncertainty across complete runs, and include output reconstruction, adapter training and tuning. Compare ordinary smaller-width, low-rank and distilled baselines. Equal dual performance may support learning equivalence; failure on an unmatched sector instead specifies the scope of the shared task.

### Alternative immediate physics task: actual higher-current moments

Write the exact positive sampling law, its complex current outputs, and the contractions representing chiral correlators. Derive mixed third and fourth moments for that construction. Identify a real/Hermitian observable sector for MMD, keeping chiral correlator residuals separate. Only then estimate invariant cumulants from independent neural draws.

The bilinear result is a control, not a replacement for this derivation. A higher-moment difference establishes local architectural distinction; explaining learning additionally requires a target or likelihood that uses it. Under fixed-kernel square-loss learning, higher prior moments may not affect the mean predictor under study.

### What would count as a useful outcome?

| Proposed result | Evidence needed | Present status |
|---|---|---|
| Nonlinear orbit features remove the exact linear null | Positivity argument and fixed-point examples | Established for the finite charge construction |
| Dual kernels give the same common-task predictor | Correct map and control of training/test kernels | Open for physical neural ensembles |
| Higher current moments distinguish local ensembles | Actual contractions and independent estimates | Analogue demonstrated; physics open |
| One dual learner trains faster | Matched coordinates/optimizer; observed trajectories | Open |
| Level-rank lowers cost at fixed accuracy | Risk–cost comparison with reconstruction and controls | Open |
| A universal optimal architecture follows | Uniform task class, cost model and optimality argument | Unsupported by current premises |

The most feasible project is **task-dependent architecture comparison under a fixed mathematical correspondence**. Equal learning despite unequal local geometry would also be informative, provided the target is nontrivial and representable. Phase 2 has not been started; the observable and architecture choice remains for discussion.

## 7. Reproduction, verification and saved files

Run the following from the repository root in PowerShell. These commands use the actual project virtual environment. Output names ending in `replay` are new directories: the script refuses to overwrite an existing result directory. Set the relay variables through the existing private environment; no credential belongs in a command or this report.

```powershell
# Verify the trusted local package and its required adapters.
.venv/Scripts/python.exe -m pip install --no-index "C:/Users/benja/Documents/Python/ProgressBarUpdate/dist/python/progressrelay-0.1.0-py3-none-any.whl[all]"

# Offline mathematical checks and existing progress lifecycle tests.
.venv/Scripts/python.exe -m unittest discover -s level-rank-metric -p test_metric_demonstrations.py -v
.venv/Scripts/python.exe -m unittest test_direct_wzw_progress

# Actual modified script, small live integration run.
.venv/Scripts/python.exe level-rank-metric/metric_demonstrations.py --output level-rank-metric/results/smoke_replay --smoke --require-connected

# Reproduce all main figures and numerical results.
.venv/Scripts/python.exe level-rank-metric/metric_demonstrations.py --output level-rank-metric/results/main_replay

# Separate live completion, worker-failure, and cancellation checks.
.venv/Scripts/python.exe direct_wzw_progress_smoke.py --scenario complete --output level-rank-metric/results/relay_complete_replay.json
.venv/Scripts/python.exe direct_wzw_progress_smoke.py --scenario worker_failure --output level-rank-metric/results/relay_failure_replay.json
.venv/Scripts/python.exe direct_wzw_progress_smoke.py --scenario cancelled --output level-rank-metric/results/relay_cancelled_replay.json
```

The commands actually executed used `smoke_v1`, `smoke_v2`, `main_v1`, `relay_complete.json`, `relay_failure.json`, and `relay_cancelled.json`. Both small script runs completed. The second was launched while the first output appeared incomplete because its asynchronous completion had not yet been retrieved; it was a repeated smoke, not a change of numerical protocol. Main results were produced once under the declared main protocol.

The local wheel was already installed; the installation check confirmed version 0.1.0 and its adapters without using a public package index. Python was 3.14.3, NumPy 2.4.3, SciPy 1.17.1, Matplotlib 3.10.8 and tqdm 4.67.3. Rich 15.0.0 and websockets 15.0.1 were present. Computations used NumPy/SciPy on CPU. No disabled GPU was queried or enabled. The existing original `Wakimoto.py` has GPU initialization at import, so it was read as text and never imported.

**Checks actually completed:** six mathematical/software tests passed. They compare the charge metric with an independently written fundamental-weight formula; include fixed-point orbits; check the Fisher/NTK eigenvalue relation; verify symmetry averaging; compare ridge training against augmented least squares; and exhibit the nullspace failure of an isolated pseudoinverse norm. Ten existing offline Progress Relay lifecycle tests also passed. Offline tests do not connect to the production relay.

The actual script's small live runs explicitly checked `wait_connected(timeout=10)`. The separate completion, intentional worker-exception and cancellation tests all connected, produced the expected local terminal states, and confirmed bounded flush. Their shutdown times were approximately 0.210, 0.116 and 0.234 seconds, within a five-second budget. The main run took approximately 5.68 seconds and confirmed its final flush; its shutdown took approximately 0.074 seconds. Ordinary computation does not require connectivity and uses the existing wrapper's nonblocking reconnect behavior. **Viewer display was not confirmed; only the user can confirm it.**

A separate mathematical review checked all four demonstrations and the Fisher and orbit-positivity arguments. It found no arithmetic errors and supplied the limitations now stated in Sections 4–5. This was a bounded review, not a repeat of the collaborator's full earlier experiments. Plots were checked visually. Native shell/image tools initially encountered a Windows sandbox initialization failure; permitted execution outside that broken helper supplied the reads, CPU runs and image inspection. No external publication, repository checkout change, or modification of production physics code was performed.

| File or directory | Contents |
|---|---|
| [metric_demonstrations.py](metric_demonstrations.py) | Four CPU demonstrations with one progress reporter at command entry |
| [phase1_protocol.json](phase1_protocol.json) | Declared parameters before the main run |
| [test_metric_demonstrations.py](test_metric_demonstrations.py) | Six offline mathematical checks |
| [results/main_v1/results.json](results/main_v1/results.json) | Numerical summaries, per-seed training records, source hashes and progress state |
| [results/main_v1](results/main_v1) | Four PNG/PDF figure pairs, numerical arrays, frozen effective protocol and script |
| [provenance/manifest.json](provenance/manifest.json) | Full collaborator commit ID and hashes of inspected excerpts and supplied report |
| [provenance](provenance) | Selected original definitions and saved summaries from `07720af` |
| [PHASE1_STATE.json](PHASE1_STATE.json) | Durable Phase 1 result and open questions |

The full source commit inspected was `07720af2ff60e87cf4ec6c92f7ab4a4585aebb7c`. Representative read-only reproduction commands are:

```powershell
git show 07720af:nnwzw/geometry/architecture.py
git show 07720af:nnwzw/geometry/tangent.py
git show 07720af:campaigns/architecture_geometry_v1/tangent_geometry.json
git show 07720af:campaigns/architecture_geometry_v1/ml1/PRIMARY_LEVEL_DIAGNOSTIC.md
git show 07720af:campaigns/architecture_geometry_v1/ag5/SUMMARY.json
```

## 8. Literature coverage and references

The search covered NTK limits and dynamics, spectral generalization, invariant kernels, distribution distances, representation comparison, Fisher geometry, Bayesian complexity, compression, and level-rank conformal-block structure. Sources were searched and checked on 13 September 2026, prioritizing author papers, journal pages and conference proceedings. This is a focused research search, not a systematic review of every publication.

Queries included `level rank duality SU N K conformal blocks Naculich Schnitzer simple current`, `kernel regression effective dimension target alignment Canatar Bordelon Pehlevan`, `Fisher Rao metric neural networks empirical Fisher limitations`, `Learning with Group Invariant Features`, `Generalized Sliced Wasserstein Distances`, `Task2Vec`, `Revisiting Model Stitching`, `Measuring Representational Robustness Shared Invariances`, and the exact combinations `"level-rank" "neural networks"` and `"Wakimoto" "neural"`. The last two mostly returned unrelated terminology; no directly relevant published neural level-rank compression theorem was located. That is a search outcome, not proof that none exists.

The supplied starting points are R1, R2, R3 and R9; effective-dimension theory is separately listed as R4. Two supplied labels need correction: arXiv:2006.14548 is **Tensor Programs II**, about NTK limits; Huang–Yau concerns the **neural tangent hierarchy**, not a generic generalization bound. R6–R7 address the missing target-dependent generalization question more directly. The supplied Oxford article is about mathematical measure networks; it does not automatically provide a neural-architecture encoding.

Core NTK, Fisher and conformal-block papers were read beyond their landing pages for the relevant hypotheses. Other entries were checked through author abstracts or proceedings descriptions and are used only for the methods described there. The Nature version of R7 failed a direct fetch through its authentication redirect; the accessible arXiv full paper was used. Recent adjacent papers R35–R36 were checked at abstract level only and support no numerical claim in this report.

### Kernel learning and dynamics

- **R1. Arthur Jacot, Franck Gabriel and Clément Hongler (2018), “Neural Tangent Kernel: Convergence and Generalization in Neural Networks.”** [Paper][R1]. Defines the NTK and derives limiting kernel dynamics under its stated network assumptions. Supports M5; it does not by itself cover every annular, ghost or composite-field parameterization.
- **R2. Greg Yang (2020), “Tensor Programs II: Neural Tangent Kernel for Any Architecture.”** [Paper][R2]. A systematic framework for deterministic infinite-width NTK limits, including conditions under which gradient-independence reasoning is valid. Check the actual Wakimoto architecture against those conditions.
- **R3. Jiaoyang Huang and Horng-Tzer Yau (2020), “Dynamics of Deep Neural Networks and Neural Tangent Hierarchy.”** [ICML paper][R3]. Higher-order dynamical equations beyond a frozen NTK; relevant if finite-width kernel drift is resolved.
- **R4. Andrea Caponnetto and Ernesto De Vito (2007), “Optimal Rates for the Regularized Least-Squares Algorithm.”** [Author manuscript][R4]. Effective dimension in kernel ridge theory. Read together with R5 rather than copying its original effective-dimension bound unchanged.
- **R5. D. J. Sutherland (2017), “Fixing an error in Caponnetto and de Vito (2007).”** [Correction][R5]. Repairs the effective-dimension bound; the main learning-rate result remains valid under the corrected argument.
- **R6. Sanjeev Arora, Simon S. Du, Wei Hu, Zhiyuan Li and Ruosong Wang (2019), “Fine-Grained Analysis of Optimization and Generalization for Overparameterized Two-Layer Neural Networks.”** [ICML paper][R6]. Label-dependent kernel quantities distinguish target difficulty. Its ReLU-network assumptions are not automatically assumptions of the physical model.
- **R7. Abdulkadir Canatar, Blake Bordelon and Cengiz Pehlevan (2021; preprint 2020), “Spectral Bias and Task-Model Alignment Explain Generalization in Kernel Regression and Infinitely Wide Neural Networks.”** [Full preprint][R7]. Spectral alignment and generalization; a central source for comparing the target's location in kernel eigenspaces.
- **R8. Lénaïc Chizat, Edouard Oyallon and Francis Bach (2019; preprint 2018), “On Lazy Training in Differentiable Programming.”** [Paper][R8]. Explains the role of scaling in linearized training. Helps distinguish kernel agreement from feature-learning behavior.
- **R30. Francis Bach (2017), “On the Equivalence between Kernel Quadrature Rules and Random Feature Expansions.”** [JMLR paper][R30]. Connects spectral approximation, sampling and feature budgets; especially relevant because this project uses both random features and quadrature.
- **R34. Ali Rahimi and Benjamin Recht (2007), “Random Features for Large-Scale Kernel Machines.”** [NeurIPS paper][R34]. The finite-feature baseline used here belongs to this family. Its annular frequency distribution defines its own kernel; it is not a Gaussian-frequency RBF approximation.

### Geometry, probability distributions and symmetry

- **R9. Samir Chowdhury and Facundo Mémoli (2019), “The Gromov–Wasserstein Distance between Networks and Stable Network Invariants.”** [Supplied article][R9]. Intrinsic comparison of weighted measure networks; use M13 with a declared neural or observable geometry.
- **R10. Arthur Gretton, Karsten M. Borgwardt, Malte J. Rasch, Bernhard Schölkopf and Alexander Smola (2012), “A Kernel Two-Sample Test.”** [JMLR paper][R10]. MMD and its estimators and tests.
- **R11. Bharath K. Sriperumbudur, Kenji Fukumizu and Gert R. G. Lanckriet (2011; preprint 2010), “Universality, Characteristic Kernels and RKHS Embedding of Measures.”** [Paper][R11]. Conditions under which mean embeddings distinguish laws, relevant to M9, M10 and M14.
- **R12. Soheil Kolouri, Kimia Nadjahi, Umut Şimşekli, Roland Badeau and Gustavo K. Rohde (2019), “Generalized Sliced Wasserstein Distances.”** [Paper][R12]. Projection-based probability distances and the conditions for them to be genuine distances.
- **R13. Rajendra Bhatia, Tanvi Jain and Yongdo Lim (2019; preprint 2017), “On the Bures–Wasserstein Distance between Positive Definite Matrices.”** [Paper][R13]. Covariance matrix geometry; it does not identify a non-Gaussian law from covariance alone.
- **R14. Youssef Mroueh, Stephen Voinea and Tomaso Poggio (2015), “Learning with Group Invariant Features: A Kernel Perspective.”** [Paper][R14]. Group averaging after nonlinear features; directly relevant to the orbit-kernel repair.
- **R15. Song Mei, Theodor Misiakiewicz and Andrea Montanari (2021), “Learning with Invariances in Random Features and Kernel Models.”** [Paper][R15]. Quantifies benefits of invariant learners in specified high-dimensional settings. No such rate is asserted for the low-dimensional toy or WZW data without checking assumptions.

### Information geometry and representations

- **R16. Tengyuan Liang, Tomaso Poggio, Alexander Rakhlin and James Stokes (2019), “Fisher-Rao Metric, Geometry, and Complexity of Neural Networks.”** [AISTATS paper][R16]. Fisher-based complexity and invariance. Homogeneous-network norm identities should not be copied to arbitrary Fourier, exponential or ghost constructions.
- **R17. Frederik Kunstner, Lukas Balles and Philipp Hennig (2019), “Limitations of the Empirical Fisher Approximation for Natural Gradient Descent.”** [Paper][R17]. Explains why observed-label gradient outer products generally differ from the model Fisher.
- **R18. Alessandro Achille, Michael Lam, Rahul Tewari, Avinash Ravichandran, Subhransu Maji, Charless Fowlkes, Stefano Soatto and Pietro Perona (2019), “Task2Vec: Task Embedding for Meta-Learning.”** [Paper][R18]. Fisher embeddings of tasks via a common probe; not a direct distance between arbitrary parameter spaces.
- **R19. Simon Kornblith, Mohammad Norouzi, Honglak Lee and Geoffrey Hinton (2019), “Similarity of Neural Network Representations Revisited.”** [ICML paper][R19]. CKA and limitations of highly invariant CCA comparisons.
- **R20. Maithra Raghu, Justin Gilmer, Jason Yosinski and Jascha Sohl-Dickstein (2017), “SVCCA: Singular Vector Canonical Correlation Analysis for Deep Learning Dynamics and Interpretability.”** [Paper][R20]. Singular-direction reduction followed by canonical correlations.
- **R21. Ari S. Morcos, Maithra Raghu and Samy Bengio (2018), “Insights on Representational Similarity in Neural Networks with Canonical Correlation.”** [Paper][R21]. Projection-weighted CCA and learned-representation comparisons.
- **R22. Alex H. Williams, Erin Kunz, Simon Kornblith and Scott W. Linderman (2021), “Generalized Shape Metrics on Neural Representations.”** [Paper][R22]. Metric constructions that make allowed representation transformations explicit.
- **R23. Yamini Bansal, Preetum Nakkiran and Boaz Barak (2021), “Revisiting Model Stitching to Compare Neural Representations.”** [Paper][R23]. Operational representation interchange through constrained learned adapters.
- **R24. Vedant Nanda, Till Speicher, Camila Kolling, John P. Dickerson, Krishna Gummadi and Adrian Weller (2022), “Measuring Representational Robustness of Neural Networks Through Shared Invariances.”** [ICML paper][R24]. STIR and shared-invariance comparison, adapted here to known symmetry actions.

### Bayesian comparison and compression

- **R25. Carl Edward Rasmussen and Christopher K. I. Williams (2006), “Gaussian Processes for Machine Learning,” Chapters 2 and 5.** [Chapter 2][R25]; [Chapter 5](https://gaussianprocess.org/gpml/chapters/RW5.pdf). Gaussian posterior prediction and marginal likelihood. Bayesian comparison already makes sense for finite linear readouts; a nonlinear network is not a prerequisite.
- **R26. Pierre Alquier (2024; preprint 2021), “User-Friendly Introduction to PAC-Bayes Bounds.”** [Paper][R26]. States the assumptions needed to interpret posterior-to-prior KL as part of a learning guarantee.
- **R27. Sanjeev Arora, Rong Ge, Behnam Neyshabur and Yi Zhang (2018), “Stronger Generalization Bounds for Deep Nets via a Compression Approach.”** [Paper][R27]. Connects explicitly represented compressed predictors with generalization; field counting alone is not that construction.

### Neural fields and level-rank mathematics

- **R28. James Halverson, Anindita Maiti and Keegan Stoner (2021; preprint 2020), “Neural Networks and Quantum Field Theory.”** [Paper][R28]. Finite-width non-Gaussian corrections and connected correlators. Its elementary-network limit must be distinguished from nonlinear current composites.
- **R29. James Halverson, Joydeep Naskar and Jiahua Tian (2025; preprint 2024), “Conformal Fields from Neural Networks.”** [Paper][R29]. Conformal field ensembles and multi-point functions; adjacent support for studying more than second moments, not a level-rank learning theorem.
- **R31. Stephen G. Naculich and Howard J. Schnitzer (2006; preprint 2005), “Level-Rank Duality of D-Branes on the SU(N) Group Manifold.”** [Paper, especially Section 2][R31]. The bulk review states affine-label and simple-current conventions used here. The report does not import its D-brane conclusions into this project.
- **R32. Christian Pauly (2012), “Strange Duality Revisited.”** [Paper][R32]. Precise conformal-block maps from conformal embeddings, including additional factors and labeling conditions. This is the mathematical template for defining a meaningful block-learning task.
- **R33. Jan de Boer and László Fehér (1997; preprint 1996), “Wakimoto Realizations of Current Algebras: An Explicit Construction.”** [Paper][R33]. General current formulas, quantum corrections, coordinate dependence and screening charges. Supports the distinction between counting fields and constructing the physical observables.
- **R35. Anindita Maiti, Keegan Stoner and James Halverson (2021), “Symmetry-via-Duality: Invariant Neural Network Densities from Parameter-Space Correlators.”** [Paper][R35]. Particularly relevant adjacent work on parameter-law symmetries, correlators and NTKs. Its parameter/function duality is different from WZW level-rank duality.
- **R36. Manas Dogra, James Halverson and Joydeep Naskar (2026), “Spinning Conformal Correlators from Neural Networks.”** [Preprint][R36]. Recent adjacent work on spinning fields and multi-point functions, checked at abstract level. It supplies no verified statement here about WZW level-rank compression.

[R1]: https://arxiv.org/abs/1806.07572
[R2]: https://arxiv.org/abs/2006.14548
[R3]: https://proceedings.mlr.press/v119/huang20l.html
[R4]: https://devitoernesto.github.io/pub_files/optimal_rates.pdf
[R5]: https://arxiv.org/abs/1702.02982
[R6]: https://proceedings.mlr.press/v97/arora19a.html
[R7]: https://arxiv.org/abs/2006.13198
[R8]: https://arxiv.org/abs/1812.07956
[R9]: https://academic.oup.com/imaiai/article/8/4/757/5627736
[R10]: https://jmlr.org/papers/v13/gretton12a.html
[R11]: https://arxiv.org/abs/1003.0887
[R12]: https://arxiv.org/abs/1902.00434
[R13]: https://arxiv.org/abs/1712.01504
[R14]: https://arxiv.org/abs/1506.02544
[R15]: https://arxiv.org/abs/2102.13219
[R16]: https://proceedings.mlr.press/v89/liang19a.html
[R17]: https://arxiv.org/abs/1905.12558
[R18]: https://arxiv.org/abs/1902.03545
[R19]: https://proceedings.mlr.press/v97/kornblith19a.html
[R20]: https://arxiv.org/abs/1706.05806
[R21]: https://arxiv.org/abs/1806.05759
[R22]: https://arxiv.org/abs/2110.14739
[R23]: https://arxiv.org/abs/2106.07682
[R24]: https://proceedings.mlr.press/v162/nanda22a.html
[R25]: https://gaussianprocess.org/gpml/chapters/RW2.pdf
[R26]: https://arxiv.org/abs/2110.11216
[R27]: https://arxiv.org/abs/1802.05296
[R28]: https://arxiv.org/abs/2008.08601
[R29]: https://arxiv.org/abs/2409.12222
[R30]: https://www.jmlr.org/papers/v18/15-178.html
[R31]: https://arxiv.org/abs/hep-th/0511083
[R32]: https://arxiv.org/abs/1204.1186
[R33]: https://arxiv.org/abs/hep-th/9611083
[R34]: https://papers.nips.cc/paper/2007/hash/013a006f03dbc5392effeb8f18fda755-Abstract.html
[R35]: https://arxiv.org/abs/2106.00694
[R36]: https://arxiv.org/abs/2608.15001
