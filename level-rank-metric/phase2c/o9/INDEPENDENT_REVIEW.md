# Independent review of the O9 physical readout

**15 September 2026.** This review covers `train_o9.py`, including canonical-coordinate recentering, the supplied Phase 2b report, and the collaborator's CAR/Hardy and O9 sources. It does not independently certify the final optimization outcomes; those belong to the saved research runs. The independent CPU test suite passes **23 tests**.

## Physical meaning and complex conventions

The forward model is an actual finite CAR vacuum contraction with fixed evaluation vectors. It has no fitted polynomial output coefficients. Let $L$ be the ambient mode count, $m$ the retained rank, $P=QQ^\dagger$ the rank-$m$ orthogonal projector, and $Q$ an $L\times m$ orthonormal basis matrix. Define $a(w)=(1,w,\ldots,w^{L-1})^T$ and $h(z)=(z^{-1},\ldots,z^{-L})^T$. If $c$ is a column of $m$ canonical annihilation operators, the fields are $\psi(z)=h(z)^TQc$ and $\bar\psi(w)=c^\dagger Q^\dagger a(w)$. Their vacuum contraction and its Hermitian counterpart are

```math
G_P(z,w)=h(z)^TPa(w),\qquad K_P(u,w)=a(u)^\dagger Pa(w),\qquad
G_P(1/\bar u,w)=\bar u K_P(u,w).
```

The training vectors are $q(w)=a(w)/\|a(w)\|_2$. If code array `q` stores their transposes as rows, its covariance is correctly `q.T @ q.conj()`, and its Gram readout is correctly `q.conj() @ P @ q.T`. Reversing either conjugation is a different complex task. Independent complex-valued probes confirm both conventions and the mean omitted-norm objective. Normalizing evaluation vectors changes the declared weighting of physical probes; it does not change the CAR coefficient inner product. The code also retains unnormalized readout errors.

The neutral four-fermion order is

```math
\langle\psi(z_1)\psi(z_2)\bar\psi(w_2)\bar\psi(w_1)\rangle
=\det[G_P(z_i,w_j)]_{i,j=1}^{2}.
```

An independently assembled three-mode Jordan–Wigner Fock representation verifies this sign and ordering. Equal left/right probe sets test a two-particle Gram determinant; mixed sets also test complex off-diagonal four-point contractions. These are not interchangeable validation statistics.

## Oracle recovery and coordinate repair

Let $C$ be the training mean of $q(w)q(w)^\dagger$, $\mathcal L(P)=\operatorname{Tr}[(I-P)C]$, and $P_*$ its leading rank-$m$ spectral projector. If the eigenvalues of $C$ are ordered decreasingly and $\delta=\lambda_m-\lambda_{m+1}>0$, then

```math
\mathcal L(P)-\mathcal L(P_*)\ge
\frac{\delta}{2}\|P-P_*\|_F^2.
```

Both projector distance and excess loss are necessary: a tiny spectral gap makes objective agreement a weak subspace-recovery statement. The implemented factor of one half is correct. Independent random subspaces satisfy the bound. The code uses oracle eigenvectors for comparison, not initialization or fitting. Real-axis folds construct $C$ from training probes only; there is no held-out KZ label or probe leakage into optimization.

The Torch implementation reproduces the supplied NumPy O9 initialization. Independent finite differences through the NumPy exponential agree with gradients for the full network and direct-$B$ comparison. In preliminary numerical checks, initial projectors differed by at most $5.6\times10^{-16}$, and output-bias gradient discrepancies were below $2.5\times10^{-10}$.

`canonical_b` depends only on the current projector. Its principal-angle construction preserves that projector while replacing wrapped exponential coordinates by coordinates whose singular values are at most $\pi/2$. Tests cover small, large, and multiply wrapped coordinates, the Hardy projector, and a fully orthogonal subspace at the cut locus. `rechart` preserves both models' physical readouts; for the MLP it changes the output bias while leaving the hidden parameters fixed. Resetting optimizer state after this coordinate change is appropriate. Recentring is a coordinate repair, not access to the oracle target.

The fixed-latent MLP has a freely trainable output bias, so it represents the same set of $B$ matrices as direct-$B$ optimization. Different optimization trajectories are possible because the induced parameter metrics differ. They are not evidence of different representational capacity. The internal-unitary null is verified independently: replacing $Q$ by $QU$ for unitary $U$ changes no readout.

## Geometry-assisted refinement is a distinct optimizer

The later repair first performs parameter-gradient updates, then optimizes an orthonormal coefficient basis directly, and finally writes the resulting subspace into the network's output bias. This is **geometry-assisted O9 fitting**, not a demonstration that ordinary parameter-gradient descent alone discovers the optimum. The saved `parameter_only` result is the appropriate evidence for the latter claim. The final projector is genuinely returned by the neural forward model, but the successful refinement steps themselves do not pass through its parameter Jacobian.

For an orthonormal basis $Q$ of the current subspace, define $T=(I-QQ^\dagger)CQ$. The refinement replaces $Q$ by an orthonormal basis of $Q+\eta T$, where $\eta=1$ is the fixed step size. The direction $T$ is minus one half of the Grassmann gradient of $\mathcal L$; independently differentiating the retracted loss gives derivative $-2\|T\|_F^2$ at zero step.

The stated step size also has an exact monotonicity justification. Set $D=T^\dagger T$, $M=Q^\dagger CQ$, and $R=(I+\eta^2D)^{-1}$. QR and symmetric orthonormalization generate the same updated projector. The increase in captured trace is

```math
\Delta\operatorname{Tr}(PC)
=\operatorname{Tr}\{R[2\eta D+\eta^2T^\dagger CT-\eta^2DM]\}
\ge(2\eta-\eta^2\|C\|_{\mathrm{op}})\operatorname{Tr}(RD).
```

Here $\|C\|_{\mathrm{op}}$ is its largest eigenvalue. Positivity and $\operatorname{Tr}C=1$ imply $\|C\|_{\mathrm{op}}\le1$, so $\eta=1$ cannot increase the loss in exact arithmetic. This does not alone prove convergence from every starting subspace: a nonglobal invariant subspace has $T=0$, and random initialization plus observed oracle agreement must still be checked. The computation uses matrix products with the training covariance, not its target eigenvectors. It is nevertheless an iterative spectral-subspace algorithm, with that information and cost explicitly counted.

The independent tests invoke the actual `fit` implementation with an offline task context, zero Adam learning rate, and no quasi-Newton steps to isolate the repair. They observe every QR iterate, verify decreasing loss and agreement with an independently specified leading subspace, then verify that the final network and its restored saved parameter state reproduce the last projector. For the MLP, hidden weights and the latent vector remain unchanged in this isolated experiment; the final output bias changes. No production relay is contacted.

A complete cost comparison must include these coefficient-space iterations. Forming $CQ$ costs order $L^2m$ for dense $C$, while orthogonalization costs order $Lm^2$. Moving the final basis into network parameters does not eliminate those training costs.

## Angular evaluation correction

The first inspected code subsampled a flattened array of 32 angles by a stride of 16. This retained only angles zero and $\pi$, rather than the declared angular law. Training covariance and trained-projector recovery were unaffected, but the angular evaluation was restricted. The corrected implementation subsamples radius rows and retains all 32 angles.

For $L=24$, all nonzero Fourier differences between the modes have magnitude below 32. Uniform averaging over 32 angles therefore makes $C$ exactly diagonal up to roundoff. Its positive diagonal entries strictly decrease for radii below one, so the first-$m$ Hardy subspace is the global optimum. The independent test verifies this and explicitly detects the faulty two-angle subsampling. The angular held-out and midpoint arrays coincide; they represent one fresh midpoint-radius evaluation, not two independent validations.

## Limits of the conclusion and cost

This is a **new neutral ambient CAR task**. It does not recover the four individual KZ solution entries used in Phase 2b. The supplied constant paired block does not uniquely determine those factors, and the source has not provided the charged vertex readout needed to connect them to the optimized projector. The listed charges $(1,1,2,2)$ require an explicit compensating charge/bra convention for a free-fermion vacuum evaluation. This issue is absent from the neutral task but remains open for the earlier sector.

Exact finite CAR does not imply exact affine current identities or WZW Ward identities for arbitrary learned $P$. General adapted subspaces can break rotation covariance; the angular control measures a real limitation of real-axis adaptation. The shared spatial projector also supplies no level-rank resource advantage by itself.

Full-$L$ truncation error is separate from rank-$m$ adaptation error. For the unnormalized full Hardy kernel the exact omitted series is $(\bar u w)^L/(1-\bar u w)$; its diagonal relative error is $|w|^{2L}$. This identity is independently tested. A fixed-$L$ comparison does not certify a continuum field.

Inference costs should include feature generation. A dense projector readout costs order $L^2$ per pair; compiling an orthonormal basis costs order $Lm$ per new feature vector and order $m$ per subsequent contraction. The first-$m$ Hardy features require only order $m$ recurrence work. Parameter counts and optimizer timings alone do not establish computational compression.

## Reproduction and references

```powershell
.venv/Scripts/python.exe -m pytest level-rank-metric/phase2c/o9/test_physical_readout.py -q
```

The tests use CPU tensors and synthetic data, create no Reporter, and do not connect to the production relay. They cover conjugation, frozen initialization, derivatives, reflection, contraction bounds, independent Fock signs, oracle recovery, angular averaging, original fold partitions, continuum tails, the internal-unitary null, canonical-coordinate preservation, the physical gradient direction, monotone QR refinement, and the final neural parameter lift. The finite-tail subtraction assertion allows floating-point absolute error because tails below machine precision cannot be recovered by subtracting two order-one kernels.

The mathematical background is consistent with [Edelman–Arias–Smith on Grassmann algorithms](https://arxiv.org/abs/physics/9806030), [Olshanski on CAR quasifree states and determinant correlations](https://arxiv.org/abs/2002.10723), and [Naculich–Schnitzer on dual conformal-block spaces](https://www.sciencedirect.com/science/article/pii/037026939090061A). The particular readout and bounds above are derived for this experiment; those papers do not certify its optimization results.
