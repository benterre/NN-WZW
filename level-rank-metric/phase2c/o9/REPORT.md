# O9 training with a physical CAR readout

Working report, 15 September 2026. The question is whether fitting the supplied O9 family can recover a task-adapted physical subspace. The answer is positive for the explicitly defined neutral CAR task below **with geometry-assisted optimization**. Ordinary parameter training is recorded separately. This does not establish recovery of the earlier charged conformal-block oracle.

## Quantities used

| Quantity | Construction and interpretation |
|---|---|
| Physical missing norm | Average squared component of a normalized one-particle probe outside the retained subspace. This is the actual training loss; no fitted output coefficients or KZ labels occur. |
| Projector distance | Frobenius distance from the optimum of the training covariance, divided by the square root of twice the retained rank. Measures subspace recovery independently of small objective values. |
| Relative excess loss | Training loss minus its spectral optimum, divided by that optimum. A second recovery condition; near-zero optimum losses make absolute tolerances misleading. |
| Physical kernel error | Relative Frobenius error in fixed Hermitian and radially reflected chiral contractions. Evaluated on held-out inputs with the trained projector frozen. |
| Neutral four-point error | Relative error in determinants of two-by-two contraction matrices. Both diagonal Gram minors and mixed bra/ket sets are evaluated. |
| Angular covariance defect | Projector distance after the known diagonal action of a spatial rotation. Detects a symmetry sacrificed by directional adaptation. |
| Internal-unitary null | Rotate a basis inside the same occupied subspace. All physical readouts remain exactly unchanged; this is not subspace learning. |
| Cost at matched observed error | Compare dense feature construction and subsequent contractions with the minimum Hardy rank reaching the observed held-out loss. These are descriptive operation counts, not a measured speedup or a rank-selection procedure. |

The geometry of optimization with orthogonality constraints is treated by [Edelman, Arias and Smith](https://arxiv.org/abs/physics/9806030). [Olshanski](https://arxiv.org/abs/2002.10723) develops connections between CAR states and determinant processes. The particular readout, objective, bounds and numerical findings below are derived and tested for this experiment; those references do not certify its results.

## 1. A fixed physical forward map

Let $L=24$ be the ambient mode count and $m=4$ the retained rank. A complex $L\times m$ matrix $Q$ has orthonormal columns and defines $P=QQ^\dagger$. The dagger denotes conjugate transpose. Define the column vectors $a(w)$ and $h(z)$ by

```math
a(w)=(1,w,\ldots,w^{L-1})^T,
\qquad h(z)=(z^{-1},\ldots,z^{-L})^T.
```

Here $w$ is a point inside the unit disk and $z$ is an outer radial point. Let $c$ be a column of $m$ annihilation operators obeying the canonical anticommutation relations, with vacuum annihilated by each entry. The retained fields and their vacuum contraction are

```math
\psi_P(z)=h(z)^TQc,\qquad
\bar\psi_P(w)=c^\dagger Q^\dagger a(w),\qquad
G_P(z,w)=\langle\psi_P(z)\bar\psi_P(w)\rangle=h(z)^TPa(w).
```

The bar on the field is analytic creation-field notation. It is not pointwise complex conjugation. This is the finite positive-frequency vacuum-contraction construction; it is not the filled-sea state used for current counting in the companion experiment. The Hermitian kernel is

```math
K_P(u,w)=a(u)^\dagger Pa(w),\qquad
G_P(1/\bar u,w)=\bar u K_P(u,w).
```

The second identity is derived by substituting the evaluation vectors; it is also tested on complex probes. A kernel is not silently declared to be a chiral correlator. The neutral ordered four-field amplitude follows Wick's rule:

```math
\langle\psi_P(z_1)\psi_P(z_2)\bar\psi_P(w_2)\bar\psi_P(w_1)\rangle
=\det[G_P(z_i,w_j)]_{i,j=1}^{2}.
```

The ordering and sign are independently checked with occupation-basis CAR matrices. There are no independently learned polynomial coefficients after the projector. Normalized versions use $q(w)=a(w)/\|a(w)\|_2$; this declares a distribution of normalized physical probes, while preserving the original coefficient-space inner product. Raw, normalized and reflected errors are all retained.

## 2. What is being optimized

The original 161 cross-ratio values are reused as **disk radii** for this new task. Their original five held-out intervals are preserved. This numerical reuse does not turn the neutral task into the earlier charged block observable.

For $n$ training probes $w_j$, define their covariance and the physical loss by

```math
C=\frac1n\sum_{j=1}^n q(w_j)q(w_j)^\dagger,\qquad
\mathcal L(P)=\frac1n\sum_{j=1}^n\|(I-P)q(w_j)\|_2^2
=\operatorname{Tr}[(I-P)C].
```

$I$ is the ambient identity and $\operatorname{Tr}$ is matrix trace. The matrix $C$ is positive semidefinite with trace one. If its eigenvalues are $\lambda_1\ge\cdots\ge\lambda_L$, the optimum $P_*$ projects onto its first $m$ eigenvectors and its loss is the sum of the remaining eigenvalues. That eigenspace is computed for evaluation only. No oracle eigenvector is supplied to initialization or optimization.

Define the gap $\delta=\lambda_m-\lambda_{m+1}$. A positive gap gives

```math
\mathcal L(P)-\mathcal L(P_*)\ge\frac\delta2\|P-P_*\|_F^2,
\qquad d(P,P_*)=\frac{\|P-P_*\|_F}{\sqrt{2m}}.
```

The subscript $F$ denotes Frobenius norm. To derive the bound, express $P$ in the eigenbasis of $C$. The total diagonal weight missing from its first $m$ entries equals the weight placed outside them, and is $\|P-P_*\|_F^2/2$. Moving that weight across the spectral gap costs at least the displayed amount. Small loss does not by itself imply a small subspace error when the gap is small.

For any two probes, write $e_P(w)=q(w)^\dagger(I-P)q(w)$. Positivity and Cauchy–Schwarz imply

```math
|q(u)^\dagger(I-P)q(w)|^2\le e_P(u)e_P(w).
```

Thus the root mean square kernel error on all probe pairs is bounded by their mean missing norm. The tests verify the pointwise inequality as well as the optimization bound. Relative errors of nearly vanishing four-point amplitudes need not inherit equally small relative bounds.

## 3. The actual O9 family and optimization failures

The supplied O9 network evaluates a fixed eight-dimensional latent input through a width-12 tanh layer and a real output layer. Split its output into real and imaginary entries of a $(L-m)\times m$ matrix $B$. The physical projector is

```math
A(B)=\begin{pmatrix}0&-B^\dagger\\B&0\end{pmatrix},
\qquad P(B)=e^{A(B)}P_0e^{-A(B)},
\qquad P_0=\operatorname{diag}(I_m,0).
```

All four trainable arrays of the MLP are optimized during parameter training. The latent input remains fixed. NumPy source initialization and the CPU Torch implementation agree to rounding error. A direct-$B$ model starts from exactly the same $B$ in each comparison. It has 160 real parameters; the MLP has 2,188, excluding its eight fixed latent values. The MLP output bias is unrestricted, so both models represent the same physical subspace family. No neural expressivity advantage over direct subspace optimization is claimed.

The original, frozen recovery conditions were $d\le0.01$, relative excess loss at most $0.05$, and projector idempotence error at most $10^{-10}$. These thresholds were never relaxed.

| Exploratory pilot | O9 distance | Direct-$B$ distance | Outcome |
|---|---:|---:|---|
| Adam 800, L-BFGS up to 400 iterations | 0.05359 | 0.10840 | Both fail |
| Longer L-BFGS, up to 2,400 iterations | 0.01315 | 0.01283 | Both fail distance condition |
| Principal-angle coordinate repair, three L-BFGS blocks | 0.01037 | 0.01234 | Both still fail |
| Same parameter stage, then physical-gradient refinement | $1.08\times10^{-8}$ | $1.08\times10^{-8}$ | Both pass |

The small integration smoke is separately preserved and is not a scientific success. Every pilot uses the same exploratory initialization. The main validation uses four fresh seeds.

Long optimization approached exponential coordinates with singular values close to $\pi$. A principal-angle inverse of the **current** projector replaces wrapped coordinates without changing $P$. Only the MLP output bias must change to realize the new $B$. This repair is checked at ordinary and cut-locus examples; it uses no optimum eigenspace. It helps but did not make the exploratory parameter-only pilot pass.

## 4. The executed geometric repair

Starting from the parameter-trained network's occupied basis $Q$, use the tangent direction $T$ and update

```math
T=(I-QQ^\dagger)CQ,\qquad Q_{\mathrm{new}}=\operatorname{qf}(Q+\eta T),\qquad\eta=1.
```

$\operatorname{qf}$ means the orthonormal factor of a thin QR decomposition. The direction $T$ is minus one-half of the Grassmann gradient of the loss. It uses only the training covariance and current subspace. The code stops when $\|T\|_F<10^{-11}$ or after 60,000 steps. It then converts the final projector to principal-angle coordinates and writes it into the network output bias. The final saved neural parameters reproduce the fitted physical projector.

**These final iterations occur in coefficient space, followed by one bias update.** They are a geometry-assisted fit of the O9 family, not ordinary backpropagation discovering the subspace by itself. Results before this refinement remain saved under `parameter_only` for every validation model.

A descent proof explains why this repair works without a line search here. Set $D=T^\dagger T$, $M=Q^\dagger CQ$, and $R=(I+\eta^2D)^{-1}$. The increase in captured trace equals

```math
\operatorname{Tr}\{R[2\eta D+\eta^2T^\dagger CT-\eta^2DM]\}
\ge(2\eta-\eta^2\|C\|_{\mathrm{op}})\operatorname{Tr}(RD)\ge0.
```

The operator norm $\|C\|_{\mathrm{op}}$ is at most one because $C$ is positive with trace one. Consequently the fixed step $\eta=1$ is safe. The argument proves descent, not global convergence from every exceptional stationary initialization. Independent tests capture the actual QR iterations, check decreasing loss, recover a separately specified optimum, and restore the saved MLP state.

## 5. Fresh-seed validation and held-out behavior

All 48 models pass after geometric refinement: 24 O9 MLP fits and 24 direct-$B$ fits, across four fresh seeds, five held-out intervals and the angular control. Before refinement, 18 of 24 O9 and 20 of 24 direct-$B$ models pass. The maximum parameter-only O9 distance is $0.08037$; its maximum final distance is $4.9173\times10^{-4}$. The corresponding final direct-$B$ maximum is $1.2612\times10^{-4}$. These are finite protocol results, not a general success-probability theorem.

| Held-out interval | First-four Hardy loss | Mean fitted O9 loss | O9 midpoint loss | Mixed four-point relative error | Matching Hardy rank |
|---:|---:|---:|---:|---:|---:|
| 1 | $3.4520\times10^{-6}$ | $1.6096\times10^{-3}$ | $1.5434\times10^{-3}$ | 0.11172 | 2 |
| 2 | $2.6407\times10^{-4}$ | $2.0620\times10^{-4}$ | $2.0563\times10^{-4}$ | 0.000989 | 5 |
| 3 | $4.6928\times10^{-3}$ | $5.6388\times10^{-5}$ | $5.8129\times10^{-5}$ | 0.005014 | 8 |
| 4 | $3.9856\times10^{-2}$ | $2.4148\times10^{-4}$ | $2.3878\times10^{-4}$ | 0.001912 | 12 |
| 5 | $2.2350\times10^{-1}$ | $1.1509\times10^{-2}$ | $1.0967\times10^{-2}$ | 0.22931 | 14 |

Loss means average the four independent fitted O9 networks. The matching Hardy rank is the minimum rank whose observed held-out missing norm is no greater than that mean. It is descriptive, not a test-selected production model. The lowest interval is a clear failure of generalization relative to even rank-two Hardy: the adapted rank-four projector improves its training objective but loses useful directions near the origin. At the upper endpoint, adaptation improves the first-four baseline but leaves a sizable physical error, particularly in the neutral four-point observable.

The fifth fold has the smallest gap, $8.2440\times10^{-5}$. All its O9 refinements reach the 60,000-step budget; they pass the declared criteria without meeting the stricter tangent stopping tolerance. Other real folds reach distances below $1.1\times10^{-8}$. Angular fits reach distance below $3.73\times10^{-10}$ from Hardy. Maximum idempotence error over all fits is $1.32\times10^{-14}$; the largest chart/bias reconstruction deviation is $1.47\times10^{-13}$. Tiny negative excess losses of rounding scale are retained, not interpreted as beating the oracle.

Median fitting times are 11.85 seconds for O9 and 8.48 seconds for direct-$B$ under this CPU run. These timings exclude evaluation and source loading and are not a controlled runtime benchmark. Real-axis projectors have rotation defects between 0.446 and 0.599. Full-$L$ versus infinite-kernel relative error is $5.0517\times10^{-4}$ on the real grid, with maximum diagonal relative error $0.0063627$ at its upper radius.

![Parameter-only versus geometric recovery, held-out behavior, and angular dependence](results/comparison_v1/training_generalization.png)

The five real-axis tests each exclude one original interval from covariance construction. Midpoints within that interval are additional evaluation inputs. They are not used in optimization. The angular control uses 32 uniformly spaced angles at each radius. Since $32>L-1$, every nonconstant Fourier difference averages to zero, making $C$ diagonal. Its entries strictly decrease for radii below one. The first four Hardy modes are therefore the exact optimum for that angular task.

An early review found that subsampling a flattened angular array would retain only two angles. This was corrected before any angular training experiment was executed: evaluation now subsamples complete radius rows, retaining all 32 angles. Angular held-out and midpoint arrays coincide and count as one new radial evaluation, not two independent validations.

For a rotation angle $\alpha$, define $D_\alpha=\operatorname{diag}(e^{ij\alpha})_{j=0}^{L-1}$. The reported defect is $\|D_\alpha P D_\alpha^\dagger-P\|_F/\sqrt{2m}$ at $\alpha=0.47$. General real-axis adapted subspaces need not be rotation invariant. Preserving CAR alone is insufficient to establish affine current identities, a conformal vacuum, or WZW Ward identities for those projectors.

## 6. Reconciliation with the earlier block oracle and compression

The earlier four-column block coefficient optimum and the new physical-probe covariance optimum solve different problems in the same ambient coefficient space. Their explicit comparison is saved in `results/comparison_v1/summary.json`. A near-optimal fit of the second is not evidence of finding the first.

Across both archived block sectors and all five new training folds, normalized projector distances between the old coefficient oracle and the physical-probe oracle range from $0.9999999999923$ to $0.9999999999992$. They are almost orthogonal in the original Euclidean CAR coefficient geometry. This is compatible with Phase 2b's huge monomial coefficients and cancellations: the charged block coefficient span occupies different directions from those that capture the present disk probes. The numerical comparison does not redefine either inner product.

The charged sector in the handoff lists fermion charges $(1,1,2,2)$. Their sum is six; a free-fermion vacuum evaluation requires a specified compensating bra/background or conjugation convention. The source provides no complete projector-dependent charged vertex readout extracting all four KZ entries. A constant paired block does not uniquely determine those factors. The neutral determinant constructed here supplies a valid physical learning task, but cannot fill that missing step by changing its name.

An internal unitary transformation $Q\mapsto QU$ with $U^\dagger U=I$ changes neither $P$ nor any of the defined readouts. The independent test establishes this null exactly up to roundoff. Actual learning moves $P$, while the null only changes its basis.

Compiling a dense $Q$ requires order $Lm$ work per new feature vector and order $m$ per subsequent contraction. First-$r$ Hardy features require order $r$ recurrence work and order $r$ per contraction, where $r$ is their retained rank. For $M$ input points and a complete ordered kernel matrix, illustrative dot-product counts are

```math
W_{\mathrm{adapted}}\approx MLm+M^2m,\qquad
W_{\mathrm{Hardy}}\approx Mr+M^2r.
```

These counts omit constants, polynomial-generation overhead, compilation and training. If $r>m$, repeated contractions amortize dense feature generation only once $M>(Lm-r)/(r-m)$ under this count model. If $r\le m$, that argument supplies no advantage. The saved comparison evaluates which Hardy ranks match the observed held-out physical error; it does not reuse the old rank-16 block claim for a new task. No wall-clock compression experiment or rank/level exchange advantage has been established. The common spatial projector acts on the same $NK$ flavor construction on both sides of the dual pair.

Finally, adaptation error at fixed $L$ is separate from the continuum tail. The full finite Hardy kernel differs from the Szegő kernel by $(\bar u w)^L/(1-\bar u w)$. Its diagonal relative error is $|w|^{2L}$. This tail is measured separately, not absorbed into the rank-four fit error.

## 7. Reproduction and evidence

Run from the repository root in the existing project virtual environment. All computations use CPU float64/complex128 arrays. No GPU is queried or enabled. Each result directory is new; old failures remain preserved.

```powershell
.venv/Scripts/python.exe level-rank-metric/phase2c/o9/train_o9.py --protocol level-rank-metric/phase2c/o9/validation_protocol.json --output level-rank-metric/phase2c/o9/results/reproduction_smoke --smoke --require-connected
.venv/Scripts/python.exe level-rank-metric/phase2c/o9/train_o9.py --protocol level-rank-metric/phase2c/o9/validation_protocol.json --output level-rank-metric/phase2c/o9/results/reproduction_validation
.venv/Scripts/python.exe level-rank-metric/phase2c/o9/summarize_o9.py --input level-rank-metric/phase2c/o9/results/reproduction_validation --output level-rank-metric/phase2c/o9/results/reproduction_comparison
.venv/Scripts/python.exe -m pytest level-rank-metric/phase2c/o9/test_physical_readout.py -q -p no:cacheprovider
```

To repeat a preserved pilot, use its named protocol (`protocol.json`, `optimizer_repair_protocol.json`, `chart_repair_protocol.json`, or `geometric_repair_protocol.json`) with `--pilot` and a new directory. A current-source replay includes later metadata; the original source snapshots preserve exact historical implementations.

Results include every final parameter array, pre-refinement recovery diagnostics, optimization history, frozen protocol, source snapshot, projectors and training covariances. The independent review documents conjugation, gradients, Fock signs, continuum tails, angular averaging, gauge invariance and the geometric repair. Separate Progress Relay tests establish live connection, known/unknown totals, failure/cancellation behavior and bounded flush. The long O9 validation nevertheless ended during a relay outage: its sampled connection status and terminal flush were false. Numerical results were preserved. The later small final-source smoke passed both numerical checks and re-established initial connection, but its terminal flush was also unconfirmed. It does not establish delivery for the long run. Viewer display remains unconfirmed.

This experiment demonstrates a usable physical readout and recoverable task adaptation within O9. Its failures and controls exclude stronger claims of ordinary-gradient reliability, universal generalization, charged-block recovery, continuum WZW certification, or level-rank computational compression.
