# Independent probability-law review of AG6

Date: 2026-09-14. This bounded review concerns the positive Gaussian representation implemented in `nnwzw/geometry/higher_moments.py` and its use in `scripts/run_architecture_geometry_ag6.py` in the supplied archive. It does not certify a positive-level WZW measure. No extracted source was changed.

## Main conclusions

1. The AG6 sampler is an explicit positive probability distribution of complex quadratic forms. Its holomorphic moments, Hermitian covariance, real covariance, characteristic function, and mean Jacobian Gram can all be computed without Monte Carlo.
2. On a fixed probe set, its mean real-coordinate Jacobian Gram equals twice its real covariance. Thus the earlier second-order relation has a valid replacement for this new sampler, provided the parameter coordinates and their normalization are specified.
3. The holomorphic moments do not determine this positive probability distribution. A family of nonunitary similarities preserves every holomorphic joint moment while changing its Hermitian covariance and even its covariance-whitened third cumulant tensor.
4. Reconstructing this sampler after adding probes changes the marginal distribution at old probes. It is a finite-set stochastic representation, not a demonstrated consistent stochastic field over arbitrary probe sets.
5. A degree-three prior-label regression task has a justified advantage over degree-two polynomial regression after whitening. This is a consequence for inference about the chosen represented laws, not a result about conformal-block learning or compression.

## The exact finite-dimensional law

Let $N$ be the color dimension, $K$ the number of independent channels, $M$ the number of probes, and $z_m$ the distinct complex probe positions. Let $T^a$ be Hermitian traceless generators normalized by $\operatorname{tr}(T^aT^b)=\delta^{ab}/2$. Define $A_{mn}=1/(z_m-z_n)$ for $m\ne n$, $A_{mm}=0$, and the probe projector $E_m$ with only its $(m,m)$ entry equal to one. The vector $\eta_r$ has $NM$ independent circular complex Gaussian components of variance one, independently for each channel $r$.

The normalized current and its one-channel matrix are

```math
B_{am}=T^a\otimes(E_m A),\qquad
X_{am}=\frac{1}{\sqrt K}\sum_{r=1}^K\eta_r^\dagger B_{am}\eta_r.
```

The trace of $B_{am}$ vanishes, so the current has zero mean. The matrix need not be Hermitian; the output is generally complex. For an output index $\alpha=(a,m)$, write $B_\alpha=B_{am}$ and define the two Hermitian matrices

```math
H_{\alpha,R}=\frac{B_\alpha+B_\alpha^\dagger}{2},\qquad
H_{\alpha,I}=\frac{B_\alpha-B_\alpha^\dagger}{2i}.
```

Let $R$ be the real vector containing the real and imaginary parts of all chosen currents, and let $j$ index these real coordinates. Thus $H_j$ denotes the corresponding matrix above. For a real vector $t$ of the same dimension as $R$, define $H(t)=\sum_jt_jH_j$. Diagonalizing this Hermitian matrix and integrating independent complex Gaussian components gives the exact characteristic function

```math
\varphi_R(t)=\mathbb E[e^{it^TR}]
=\det\left(I_{NM}-\frac{i}{\sqrt K}H(t)\right)^{-K}.
```

The identity matrix $I_{NM}$ acts on one channel's color-and-probe space. Numerically, evaluate the product over real eigenvalues of $H(t)$, or use the sum of principal scalar logarithms of $1-i\lambda/\sqrt K$ for its real eigenvalues $\lambda$. This avoids accidentally choosing a discontinuous logarithm of the determinant. For a centered quadratic form with nonzero trace, include the corresponding centering phase; all matrices used here are traceless.

The joint cumulant of $n$ outputs has a direct trace expression:

```math
\kappa_n(X_{\alpha_1},\ldots,X_{\alpha_n})
=K^{1-n/2}\sum_{\pi\in S_{n-1}}
\operatorname{tr}(B_{\alpha_1}B_{\alpha_{\pi(2)}}\cdots B_{\alpha_{\pi(n)}}).
```

Here $S_{n-1}$ denotes the permutations of slots $2,\ldots,n$; the first slot is fixed to remove cyclic duplication. Conjugated output arguments replace their matrices by conjugate transposes. Real output arguments replace the matrices by $H_j$. This formula supplies independent covariance, third-moment, fourth-moment, and characteristic-function consistency checks using one law.

## Covariance and what whitening means

Define the Hermitian covariance $C_{am,bn}=\mathbb E[X_{am}\overline{X_{bn}}]$ and the pseudocovariance $P_{am,bn}=\mathbb E[X_{am}X_{bn}]$. Direct multiplication gives

```math
C_{am,bn}=\frac{\delta^{ab}}{2}\delta_{mn}(AA^\dagger)_{mm},\qquad
P_{am,bn}=\frac{\delta^{ab}}{2}A_{mn}A_{nm}
=-\frac{\delta^{ab}}{2}A_{mn}^2.
```

Both are independent of $K$. The Hermitian covariance is diagonal in probe position, whereas the pseudocovariance has chiral off-diagonal dependence. They are different quantities. The source's `exact_projected_covariance` correctly distinguishes them before converting to real coordinates. Its informal statement that the representation kills every other second moment must be limited to unconjugated constituent-field contractions: many Hermitian second moments are nonzero.

For the real vector, its covariance is simply

```math
\Sigma_{ij}=\mathbb E[R_iR_j]=\operatorname{tr}(H_iH_j).
```

Whitening this probability law means using $\Sigma^{-1/2}$ on its positive subspace. This is not the same operation as stripping spatial factors from chiral correlators and normalizing their color indices.

## Real-coordinate Jacobian Gram

Use standard real Gaussian parameter coordinates $x_r,y_r$, with $\eta_r=(x_r+iy_r)/\sqrt2$. Let $\xi_r=(x_r,y_r)$ and let $\mathcal R(H)$ be the real symmetric matrix associated with a Hermitian matrix:

```math
\mathcal R(H)=
\begin{pmatrix}\operatorname{Re}H&-\operatorname{Im}H\\
\operatorname{Im}H&\operatorname{Re}H\end{pmatrix},\qquad
R_j=\frac{1}{2\sqrt K}\sum_{r=1}^K\xi_r^T\mathcal R(H_j)\xi_r.
```

The Jacobian Gram $\Theta_{ij}$ is the Euclidean inner product of the gradients of outputs $R_i,R_j$ with respect to all entries of the real parameter vectors $\xi_r$. Its expectation is

```math
\mathbb E[\Theta_{ij}]
=\operatorname{tr}(\mathcal R(H_i)\mathcal R(H_j))
=2\operatorname{tr}(H_iH_j)=2\Sigma_{ij}.
```

This equality is exact for the ensemble mean in these coordinates. It does not make the Jacobian Gram of every finite draw deterministic; its fluctuations depend on $K$. Rescaling the parameter coordinates, changing which parameters train, or introducing an optimizer metric can change the tangent quantity. The statement should always identify those choices.

## Same holomorphic moments, different whitened probability laws

Let $S$ be an invertible matrix on probe space, and let $\mathsf S=I_N\otimes S$. Define the alternative one-channel matrices

```math
B'_{am}=\mathsf S^{-1}B_{am}\mathsf S.
```

Every cyclic trace of a product of the $B'$ equals the corresponding trace of the $B$. Consequently every holomorphic joint cumulant, and hence every holomorphic joint moment, remains unchanged. With the same standard positive Gaussian distribution for $\eta$, the Hermitian products do not generally remain unchanged. A unitary similarity leaves the complete law unchanged; a nonunitary one need not.

For a positive diagonal probe matrix $S=\operatorname{diag}(s_1,\ldots,s_M)$, the constituent representation is $\chi_m=\overline{\eta_m}/s_m$ and $\psi_m=\sum_nA_{mn}s_n\eta_n$. Its required cross-contraction remains $\mathbb E[\psi_m\chi_n]=A_{mn}$. Its normalized current Hermitian variance is instead

```math
\mathbb E[|X_{am}'|^2]=\frac{d_m}{2},\qquad
d_m=\sum_n|A_{mn}|^2\frac{s_n^2}{s_m^2}.
```

Here the generator normalization is as above. This freedom is a choice of stochastic representation, not a change of Gaussian integration variables with its measure also transformed. It therefore gives different positive laws representing the same holomorphic moments.

### An exact counterexample that survives covariance whitening

Take $N=2$, probes $(z_1,z_2,z_3)=(0,1,2)$, and $S=\operatorname{diag}(r,1,1)$ with $r>0$. Observe generator $T^1$ at probe 1, $T^2$ at probe 2, and $T^3$ at probe 3, where the generators are the Pauli matrices divided by two. Denote these three complex currents by $X_1,X_2,X_3$. Their color directions are orthogonal, so their pseudocovariance vanishes and their Hermitian covariance is diagonal. In this example,

```math
(d_1,d_2,d_3)=\left(\frac{5}{4r^2},r^2+1,\frac{r^2}{4}+1\right),\qquad
\mathbb E[X_1X_2X_3]=\frac{i}{4\sqrt K}.
```

Let $Z_m=2X_m/\sqrt{d_m}$. The six real coordinates formed from the $Z_m$ have identity covariance. All third moments involving both conjugated and unconjugated currents at these three distinct probes vanish. The whitened holomorphic mixed moment is

```math
\mathbb E[Z_1Z_2Z_3]=\frac{2i}{\sqrt{K d_1d_2d_3}}.
```

Let $\mathcal K$ denote the full symmetric third cumulant tensor of the six real whitened coordinates, with all three indices summed in its Frobenius norm. Expansion into real and imaginary parts yields

```math
\|\mathcal K\|_F^2=\frac{6}{K d_1d_2d_3}.
```

The norm is invariant under orthogonal changes of the whitened output basis. It takes the following values:

| Probe scaling | Unwhitened holomorphic third moment | Full real whitened third tensor norm squared |
|---|---:|---:|
| $r=1$ | $i/(4\sqrt K)$ | $1.92/K$ |
| $r=4$ | $i/(4\sqrt K)$ | $0.9035294117647059/K$ |

An independent CPU calculation formed the six Hermitian matrices, computed their full covariance, whitened by its eigendecomposition, and evaluated all 216 third cumulants as $\operatorname{tr}(H_iH_jH_k+H_iH_kH_j)$. At $K=1$ it returned $1.9199999999999995$ and $0.9035294117647057$, respectively. This agreement checks the reduction without using its scalar formula in the tensor calculation. The root review retains the reproducible implementation and numerical evidence.

Thus equality of the complete holomorphic moment hierarchy is insufficient to identify even the covariance-whitened positive probability law of this architecture. This is a stronger limitation than the ordinary fact that second moments do not determine a non-Gaussian law.

## Dependence on the chosen set of probes

In the source, every requested probe introduces independent latent Gaussian coordinates, and $A$ is rebuilt from that probe set. Suppose a new probe at $z_*$ is added while all old positions remain fixed. For an old normalized current, its Hermitian variance increases by

```math
\Delta\mathbb E[|X_{am}|^2]=\frac{1}{2}|z_m-z_*|^{-2}.
```

This change is strictly positive. The old marginal law therefore differs from the marginal obtained by sampling only the old probes. Nevertheless all holomorphic moments of currents restricted to the old probes remain unchanged: their cyclic probe products contain only the observed old positions. The construction is consequently a valid representation for each finite set but does not, as implemented, provide compatible positive marginal laws across arbitrary finite sets.

A fixed master probe set can supply consistent marginals for its subsets by retaining all master latent coordinates. It does not by itself resolve extension to arbitrary new probes, the continuum limit, or the cost of enlarging the master set. These choices must be frozen before comparing learning or memory costs.

## A limited but exact learning consequence

Consider a balanced binary label $L\in\{-1,+1\}$ identifying two of these represented, covariance-whitened laws. The two classes have identical mean zero and identity covariance. Every real polynomial feature of total degree at most two therefore has the same class-conditional mean. Population least-squares regression of $L$ on any collection of those features has the constant optimum and mean squared error one.

Choose instead the mixed cubic feature

```math
g=\operatorname{Im}(Z_1Z_2Z_3).
```

Its conditional mean is $2/\sqrt{K d_1d_2d_3}$ in the exact example above. It differs when the class changes $K$, or when it changes the representation parameter $r$ between the displayed values. If $g$ is centered using its unconditional mean, the best affine regression on $g$ has risk

```math
\mathbb E[(L-\widehat L)^2]
=1-\frac{\operatorname{Cov}(L,g)^2}{\operatorname{Var}(g)}<1.
```

Here $\widehat L$ is the least-squares affine predictor and all moments refer to the balanced mixture. The variance is finite because $g$ is a polynomial of finitely many Gaussian coordinates. Exact sixth moments or independent samples can quantify the size of the improvement. The strict inequality establishes that a learning task can use the surviving higher-order information, but says nothing about the size of an advantage on a conformal-block target. It also shows why the stochastic representation must be specified: this advantage can change while all holomorphic correlators remain fixed.

## Consequences for interpretation

The AG6 source's six-dimensional projected-law diagnostics are genuinely diagnostics of sampled probability distributions, with an appropriate explicit real covariance. The reduced invariant $2N/K$ belongs to a different comparison: color-normalized holomorphic tensors with probe factors removed. It can be a useful invariant of those correlators, but does not uniquely determine the real whitened probability law.

Using a common embedded SU(2) triplet in different color dimensions provides a fair, concrete shared observable, but only the selected two-color subspace contributes to that projection. At fixed $K$, its law is then independent of the unused ambient color dimension. Any resulting comparison detects the channel dependence of that observable and must not be described as a general level-rank equivalence test.

Finally, generic finite-grid characteristic-function, MMD, and sliced-Wasserstein measurements have protocol-dependent sensitivity. With the exact determinant formula available, sampling uncertainty and information loss from the chosen projections can be separated. Weak observed distances are not evidence that every full-law diagnostic is intrinsically weaker than the Lie-adapted contraction.

## Exact cubic learning strength on AG6's square probes

Use probes $(1,i,-1,-i)$, and observe the first three with the three Pauli generators divided by two. Keep the fourth probe in the latent sampler. Let $X_m$ denote the three normalized currents. Their real covariance is $(5/16)I_6$, so full real whitening gives $Z_m=4X_m/\sqrt5$. Embedding the same generators into a larger color dimension adds unused coordinates and leaves this projected law unchanged at fixed $K$.

Define $W=Z_1Z_2Z_3$ and $g=\operatorname{Im}W$. The ordered probe factor is $A_{12}A_{23}A_{31}=-1/4$, so the imaginary part carries the signal without any data-dependent choice:

```math
\mu_K=\mathbb E[g]= -\frac{8}{5\sqrt{5K}}.
```

Let $B_m^{\mathrm w}$ be the one-channel quadratic-form matrix of $Z_m$, and define $D_m=\sqrt5 B_m^{\mathrm w}=4T^m\otimes(E_mA)$. Its entries are Gaussian integers. For six one-channel matrices $F_1,\ldots,F_6$, Wick's theorem gives

```math
\mathbb E\!\left[\prod_{j=1}^6\frac{1}{\sqrt K}\sum_{r=1}^K\eta_r^\dagger F_j\eta_r\right]
=K^{-3}\sum_{\sigma\in S_6}K^{c(\sigma)}\prod_{\gamma\in\mathrm{Cycles}(\sigma)}\operatorname{tr}\!\left(\prod_{j\in\gamma}F_j\right).
```

Here $S_6$ comprises all 720 permutations, $c(\sigma)$ counts their cycles, and each matrix product follows its cycle's order. Terms with a one-element cycle vanish because the matrices are traceless; at most three cycles contribute. This formula follows by pairing Gaussian factors or by expanding the determinant generating function. It includes all ways in which factors share channels.

For $\mathbb E[|W|^2]$, use $(D_1,D_2,D_3,D_1^\dagger,D_2^\dagger,D_3^\dagger)$. For $\mathbb E[W^2]$, use $(D_1,D_2,D_3,D_1,D_2,D_3)$. Restore the six factors of $1/\sqrt5$ after taking traces. The exact integer coefficients are:

| Moment | One cycle | Two cycles | Three cycles |
|---|---:|---:|---:|
| $125\mathbb E[|W|^2]$ | $480/K^2$ | $1384/K$ | $1000$ |
| $125\mathbb E[W^2]$ | $-256/K^2$ | $-256/K$ | $0$ |

Both a floating-point matrix calculation and a separate SymPy calculation with exact rational and imaginary-integer entries returned these coefficients. The exact calculation enumerated all 720 permutations and cached cyclic matrix traces; it did not insert the final moment coefficients.

Using $(\operatorname{Im}W)^2=(|W|^2-\operatorname{Re}W^2)/2$, the second moment and variance are

```math
\mathbb E[g^2]=4+\frac{164}{25K}+\frac{368}{125K^2},\qquad
v_K=\operatorname{Var}(g)=4+\frac{756}{125K}+\frac{368}{125K^2}.
```

| $K$ | Mean $\mu_K$ | Second moment | Variance $v_K$ |
|---:|---:|---:|---:|
| 1 | -0.715541752800 | 13.504000000000 | 12.992000000000 |
| 2 | -0.505964425627 | 8.016000000000 | 7.760000000000 |
| 3 | -0.413118223595 | 6.513777777778 | 6.343111111111 |
| 8 | -0.252982212813 | 4.866000000000 | 4.802000000000 |

For a balanced mixture of channel counts $K_a,K_b$ with labels $L=+1,-1$, respectively, define $\bar\mu=(\mu_{K_a}+\mu_{K_b})/2$, $\Delta\mu=\mu_{K_a}-\mu_{K_b}$, and mixture variance $V=(v_{K_a}+v_{K_b})/2+(\Delta\mu)^2/4$. The optimal intercept-plus-cubic predictor and its squared-error reduction are

```math
\widehat L=\frac{\Delta\mu}{2V}(g-\bar\mu),\qquad
1-\mathbb E[(L-\widehat L)^2]=\frac{(\Delta\mu)^2}{4V}.
```

| Balanced comparison | Mixture variance $V$ | Exact risk reduction | Resulting mean squared error |
|---|---:|---:|---:|
| $K_a=2$, $K_b=3$ | 7.053710659863 | 0.000305527744 | 0.999694472256 |
| $K_a=1$, $K_b=8$ | 8.950490332008 | 0.005976245996 | 0.994023754004 |

The degree-three advantage is positive but small for this feature, even before finite-sample fitting error. A weak measured improvement at a few thousand training samples is consistent with the exact law. Other features or a likelihood-based rule may improve upon this one-feature regression; these numbers do not bound all classifiers.

For polynomial logistic regression with features of total degree at most two, equal class-conditional feature means also make the gradient vanish at the constant probability $1/2$. Convexity of logistic loss makes this a population optimum. This concerns the specified fitting objective: it does not imply that every quadratic-threshold classifier has chance zero-one accuracy, since that objective depends on more than feature means.
