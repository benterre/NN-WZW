# What level–rank duality can—and cannot—say about neural-network compression

**Research report, 19 August 2026**  
**Status:** literature audit, repository audit, analytic results, and reproducible numerical tests complete. The proposed full-current construction remains a research programme, not an established compression result.

## Executive answer

The strongest defensible conclusion is more precise—and more limited—than the premise with which this investigation began:

> **Level–rank duality does not imply that ordinary finite random-Fourier-feature (RFF) networks of different widths or field content have the same probability law. It does provide exact equality on declared observable algebras inside a conformal embedding. This gives a rigorous model of _task-relative architecture compression_, together with sharp obstructions to promoting it to full ensemble-law compression.**

For the standard type-​A embedding

```math
\widehat{\mathfrak{su}}(N)_K\oplus
\widehat{\mathfrak{su}}(K)_N
\subset
\widehat{\mathfrak{su}}(NK)_1,
\tag{1}
```

the child stress tensors add to the parent stress tensor,

```math
T_{N,K}+T_{K,N}=T_{NK,1},
\qquad
c_{N,K}+c_{K,N}=NK-1.
\tag{2}
```

Consequently all vacuum plane/sphere correlators made only from the aggregate stress tensor agree exactly, and one self-adjoint Gaussian-light-ray smearing has exactly the same shifted-Gamma measurement law on both sides. In a Wakimoto/RFF implementation with a common number $w$ of spectral atoms per free-field channel, the two bare children use

```math
w\bigl(N^2+K^2-2\bigr)
\tag{3}
```

Gaussian coefficient streams, whereas a direct parent Wakimoto realization uses $w[(NK)^2-1]$. This is an exact compression of the **Virasoro observable package**, not of the full parent current algebra or of a finite-RFF estimator distribution.

There is also an exact accounting identity:

```math
(NK)^2-1-\bigl(N^2+K^2-2\bigr)
=(N^2-1)(K^2-1).
\tag{4}
```

The apparent saving is precisely the dimension of the missing grade-one parent-current sector $(\mathrm{adj}_N,\mathrm{adj}_K)$. If every missing current is restored as an independent primitive channel, the saving disappears. A nontrivial compression of the **full** parent algebra would therefore have to generate this complement compositionally, paying in nonlinear evaluation, extension/intertwiner data, screening integrals, or correlations rather than in primitive field channels.

Two no-go results delimit the search:

1. For a fixed iid finite-variance neuron law, exact equality in law of $D^{-1/2}\sum_{j=1}^D X_j$ at two distinct widths forces $X_j$ to be Gaussian. Ordinary random-phase RFF neurons are not Gaussian. Their covariance is width-independent, but their fourth and higher cumulants are not.
2. A naive low-rank reconstruction of the missing $(\mathrm{adj}_N,\mathrm{adj}_K)$ currents from independent Gaussian outer products matches the two-point metric but has excess kurtosis $6/R$, zero cubic invariant, and matrix rank at most $R$. Requiring a full-support law eliminates its storage advantage.

The most promising publishable direction is therefore **not** “level–rank compresses a whole random network.” It is:

> **OPE-certified observable-preserving architecture substitution:** choose a parent observable algebra, compile it through different level–rank factorizations, prove equality of its protected correlators, and quantify a Pareto trade-off between primitive channels and the extension/screening complexity needed for OPE closure. The first nontrivial target is an unbiased structured sketch of the complement metric and cubic WZW invariant, with rigorous Ward-identity error bounds.

The ingredients—conformal embeddings, infinite divisibility, characteristic-function arguments, Tchakaloff cubature, and tensor sketches—are individually known. What appears potentially new is their combination into a precise resource theory for chiral-algebra-preserving architecture substitution. No claim of publication-level novelty should be made before the complement construction is implemented and compared against lattice-boson and free-fermion baselines.

## 1. What “the same statistics” can mean

The ML and CFT literatures use similar words for mathematically different objects. The following hierarchy prevents accidental overclaiming.

| Level | Equality being claimed | What it controls | What it does **not** control |
|---|---|---|---|
| 0 | Similar task performance | test loss/accuracy | functions, priors, kernels, or laws |
| 1 | Same represented function | one deterministic input–output map | initialization ensemble or training law |
| 2 | Same expected kernel | second moment such as $\mathbb E[f(x)f(x')]$ | finite-width higher cumulants |
| 3 | Same limiting NNGP/NTK | infinite-width prior or lazy-training kernel | finite-width law; generally not feature learning |
| 4 | Same finite list of moments/probes | declared observables only | held-out observables or full process law |
| 5 | Same law of one self-adjoint observable | all bounded statistics of that measurement | joint process or other operators |
| 6 | Same restricted state on an observable algebra | every correlator in a closed subalgebra | the ambient theory |
| 7 | Same finite-dimensional distributions | cylinder law; with declared path space, regularity/separability can promote this to a process measure | training dynamics unless included |

Level–rank duality naturally lives at levels 4–6: selected conformal blocks, branching data, modular/fusion information, or the restriction of a parent state to commuting chiral subalgebras. Ordinary RFF kernel approximation usually lives at level 2. An infinite-width neural-network Gaussian-process statement lives at level 3 or 7 only in the limit. Confusing these levels was the main conceptual hazard in the original question.

We will use **architecture compression** to mean a reduction in primitive random/learnable channels or parameters. It is always accompanied by a declaration of:

- the retained observable class;
- whether equality is exact or asymptotic;
- whether it concerns the target field, a Monte Carlo estimator, or a quantum measurement law;
- whether correlations, fixed deterministic bases, extension data, and evaluation cost are counted;
- whether the claim holds before or after training.

## 2. What the present NN–WZW repository actually establishes

The repository already contains unusually careful warnings that matter for this project.

### 2.1 The large number of “features” is an integration budget

The production calculations first integrate the Gaussian network coefficients by Wick's theorem. Angular integrals are also performed analytically in the projected estimator. The remaining $N_{\rm RF}$, sometimes as large as $10^8$, counts radial/spectral quadrature samples. It is **not** the width of a sampled finite neural network and is not a number of trainable parameters. See [NN_WZW_CANDIDATE_DUALITY_SEARCH.md](NN_WZW_CANDIDATE_DUALITY_SEARCH.md) and [NN_WZW_GLOBAL_WORLDSHEETS.md](NN_WZW_GLOBAL_WORLDSHEETS.md).

Thus convergence with $N_{\rm RF}$ demonstrates convergence of a numerical integral toward an infinite-width covariance/composite-field target. It cannot be used as evidence that two finite architectures have equal ensemble laws.

### 2.2 The current dynamical evidence is one-sided

The repository contains:

- exact affine/modular/fusion/branching validation for the $SU(2)_3$–$SU(3)_2$ level–rank pair;
- a specialized $SU(2)_3$ Wakimoto implementation with non-Cartan currents and local primary/screening Ward checks;
- a later $SU(2)_3$ one-screen Pochhammer-contour benchmark and a projected-kernel version after an explicitly chosen branch-aware chiral completion;
- general-algebra Cartan and stress-sector calculations.

It does **not** contain a dynamical $SU(3)_2$ RFF realization, a two-sided comparison of screened blocks, or a shared $SU(6)_1$ realization in which the two child algebras can be checked to commute. The Pochhammer benchmark uses four $SU(2)_3$ fundamentals $j=1/2$, whereas the simplest matched Fibonacci object is $j=1$ on the $SU(2)_3$ side. Accordingly, the exact RCFT data and the neural calculation have not yet met in the same representation-resolved level–rank observable.

### 2.3 The child theories are not equal standalone theories

For example,

```math
c[SU(2)_3]=\frac95,
\qquad
c[SU(3)_2]=\frac{16}{5},
\tag{5}
```

and they have three and eight affine currents respectively. They cannot define the same raw field law. What is true is the parent embedding

```math
SU(2)_3\times SU(3)_2\subset SU(6)_1,
\tag{6}
```

with $c_{\rm left}+c_{\rm right}=5=c_{SU(6)_1}$. Even the parent vacuum module branches nontrivially:

```math
\mathcal H^{SU(6)_1}_{0}
\cong
\mathcal H^{SU(2)_3}_{0}\otimes\mathcal H^{SU(3)_2}_{(0,0)}
\oplus
\mathcal H^{SU(2)_3}_{2}\otimes\mathcal H^{SU(3)_2}_{(1,1)}.
\tag{7}
```

The second summand starts at grade one and supplies the missing parent currents. A pair of independently sampled child RFF systems does not contain the intertwining/OPE data that turns this direct sum into the $SU(6)_1$ extension.

This distinction—subalgebra plus extension versus equality of raw networks—is the foundation of the rest of the report.

## 3. ML literature: the closest notions of architecture compression

The literature was searched specifically for reductions in architecture or latent randomness that preserve an ensemble statistic. Quantization, low-bit weights, and merely editing a trained network were excluded from the central comparison.

### 3.1 A compact taxonomy

| Literature direction | Object preserved | Exact? | Relation to this project |
|---|---|---:|---|
| Random Fourier features | Expected stationary kernel, with finite-sample error bounds | Kernel expectation exact; realized kernel approximate | Directly explains why covariance can ignore width while higher cumulants do not |
| Sparse/low-rank pseudo-iid networks | Limiting NNGP under moment assumptions | Asymptotic in width | Closest initialization-level analogue; does not give finite-width equality in law |
| Randomly pruned NTK | Limiting/rescaled NTK and finite-width closeness bounds | Asymptotic/approximate | Training-level analogue only in the lazy regime |
| Reverse-engineered shallow kernels | A target dot-product kernel as an NNGP **or** NTK | Exact at the infinite-width kernel level | Shows depth can collapse after discarding finite-width and generally one of NNGP/NTK |
| Net2Net/network morphisms | One deterministic function under a parameter map | Exact for that function | Uses singular correlated parameters; not equality of natural initialization priors |
| Functional-prior matching/distillation | Selected function-space statistics | Usually approximate | Operationally close, but lacks a protected exact algebra |
| GP/Karhunen–Loève/rank factorization | Gaussian law on a finite probe set | Exact | Gives the sharp finite-probe latent-rank baseline |
| Kernel quadrature/Tchakaloff coresets | A finite span of integrals/moments | Exact on that span | Useful but cannot justify held-out or full-law equality |
| Permutation-invariant moment compression | Finite-degree symmetric observables; analytic dynamics approximately | Exact for finite polynomial degree, asymptotic more broadly | A major 2026 novelty baseline for any Tchakaloff-based NN claim |
| Lévy/stable random features | Convolution-semigroup or stable laws | Exact when width-dependent roots are sampled | The correct general framework for exact additive width invariance |
| Tensor sketches/compact bilinear pooling | Polynomial-kernel or bilinear features in expectation/approximately | Usually unbiased or approximate | Natural machinery for the $(\mathrm{adj}_N,\mathrm{adj}_K)$ complement |
| Equivariant/invariant architecture synthesis | Symmetry constraint or equivariant function class | Often exact by construction | Genuine parameter sharing, but not equality of initialization laws or restricted quantum states |
| Fusion/representation-diagram networks | Clebsch–Gordan/fusion contractions and equivariant hypothesis classes | Exact symmetry; learned function approximate | Direct novelty baseline for any “fusion-tree compiler” language |

### 3.2 What is already known

Rahimi and Recht introduced RFFs as Monte Carlo features whose inner product estimates a shift-invariant kernel. This is a second-moment statement, not equality of random function laws. [“Random Features for Large-Scale Kernel Machines,” NeurIPS 2007](https://proceedings.neurips.cc/paper/2007/hash/013a006f03dbc5392effeb8f18fda755-Abstract.html).

Nait Saada, Naderi, and Tanner prove that broad pseudo-iid sparse and low-rank initializations converge to the same Gaussian-process recursion as dense iid networks after variance matching. Their theorem is asymptotic at fixed depth; the explicitly verified low-rank examples keep rank proportional to width, and their moment conditions do not establish vanishing-density sparsity. [“Beyond IID weights: sparse and low-rank deep Neural Networks are also Gaussian Processes,” ICLR 2024](https://proceedings.iclr.cc/paper_files/paper/2024/hash/d5c0da29fd036772f48ea7f7cb9f77fa-Abstract-Conference.html).

Yang and Wang show an analogous infinite-width equivalence for appropriately rescaled randomly pruned NTKs, together with finite-width closeness estimates whose required width worsens with sparsity. This is not equality of the finite network law. [“On the Neural Tangent Kernel Analysis of Randomly Pruned Neural Networks,” AISTATS 2023](https://proceedings.mlr.press/v206/yang23b.html).

Simon, Anand, and DeWeese construct a one-hidden-layer activation realizing any positive-semidefinite dot-product kernel as either an NNGP or an NTK. This is an important depth-compression precedent; the construction does not generically preserve both kernels simultaneously, nor a finite-width prior or feature-learning trajectory. [“Reverse Engineering the Neural Tangent Kernel,” ICML 2022](https://proceedings.mlr.press/v162/simon22a.html).

Classical Gaussian-process linear algebra supplies an exact result on a finite input bank: if the covariance matrix is $K$, then $r=\operatorname{rank}K$ independent Gaussian latents suffice and are necessary within the class of affine Gaussian generators. On a continuum, a globally finite feature representation exists only for a finite-rank covariance operator. This is exact, but task/probe relative.

Positive cubature is also classical. Tchakaloff's theorem replaces a measure by a positive atomic measure that integrates a declared finite-dimensional polynomial space exactly; kernel quadrature generalizes the optimization viewpoint. See Bayer and Teichmann, [“The proof of Tchakaloff's theorem”](https://arxiv.org/abs/math/0502473), and Bach, [“On the Equivalence between Kernel Quadrature Rules and Random Feature Expansions”](https://jmlr.csail.mit.edu/beta/papers/v18/15-178.html). Most importantly for novelty, Wang, Luo, Poggio, Chuang, and Ziyin now apply moment/Tchakaloff compression directly to permutation-invariant neural objects: finite-degree symmetric polynomials are preserved exactly, while broader analytic functions and learning dynamics are compressed with asymptotically vanishing error. [“A universal compression theory for lottery ticket hypothesis and neural scaling laws,” ICLR 2026](https://openreview.net/forum?id=vxkzW4ljeX).

Finally, tensor random projections and compact bilinear pooling approximate outer-product features with reduced storage, but introduce a variance or collision error. See [Sun, Guo, Tropp, and Udell 2021](https://arxiv.org/abs/2105.00105) and [Gao et al., CVPR 2016](https://openaccess.thecvf.com/content_cvpr_2016/html/Gao_Compact_Bilinear_Pooling_CVPR_2016_paper.html). These methods are more relevant to the missing level–rank extension currents than ordinary pruning is.

There is also mature prior art on exact symmetry-aware architecture synthesis. Matrix-valued equivariant kernels, compact-group convolution, Wigner–Eckart parameterizations, and general equivariant-layer constructors build parameter sharing from representation theory; invariant scalar products/contractions can generate universal equivariant polynomial maps. Representative primary sources are [Reisert and Burkhardt, JMLR 2007](https://jmlr.org/papers/v8/reisert07a.html), [Kondor and Trivedi, ICML 2018](https://proceedings.mlr.press/v80/kondor18a.html), [Lang and Weiler, ICLR 2021](https://openreview.net/forum?id=ajOrOhQOsYx), [Finzi, Welling, and Wilson, ICML 2021](https://proceedings.mlr.press/v139/finzi21a.html), and [Villar et al., NeurIPS 2021](https://proceedings.neurips.cc/paper/2021/hash/f1b0775946bc0329b35b823b86eeb5f5-Abstract.html). Li et al.'s [fusion-diagram neural networks](https://arxiv.org/abs/2211.07482) are the closest collision with the proposed fusion-tree direction. These works certify equivariance or an invariant hypothesis class; they do not claim equality of a parent quantum state on a closed affine/OPE observable algebra.

### 3.3 The gap that remains

No primary source found in this search establishes the following broad object: two different, naturally and independently initialized **finite** random-feature architectures with fewer primitive parameters and exactly the same full random-function law. Nearby results either:

- preserve only the kernel or NTK;
- take an infinite-width limit;
- preserve one deterministic function using correlated/singular parameters;
- match finitely many moments or probes;
- or allow the per-neuron law to change with width through convolution roots.

This gap does not mean such a theorem is waiting to be proved for ordinary RFFs. Section 5 gives a sharp reason it generally cannot hold.

## 4. The precise ML–CFT dictionary

### 4.1 What is genuinely identical

There are four useful exact correspondences.

1. **A restricted state is a task-specific collection of statistics.** A CFT vacuum state restricted to an observable subalgebra assigns every product of operators in that subalgebra. This is the noncommutative analogue of retaining the joint law of a chosen feature family rather than the whole model.
2. **The conformal embedding is an architecture substitution rule.** Equation (1) gives two different generating descriptions inside a common parent. Once extension data are included, either description targets the same parent VOA. Before extension, only the declared child/aggregate sector is shared.
3. **Ward identities are exact test suites.** Rather than comparing test accuracy, one compares a closed, often infinite, family of identities: current OPEs, Virasoro Ward recursion, null-state equations, braiding, and modular intertwiners. They can certify much more than a finite empirical moment bank.
4. **Central-charge additivity is convolution additivity for one positive observable.** For a Gaussian light-ray smearing of the chiral stress tensor, the vacuum measurement law forms a Gamma convolution semigroup with “time” $c/24$. This is a literal equality of probability laws, not merely a formal chiral correlator identity.

Classical invariant theory can also generate an infinite polynomial invariant algebra from finitely many contractions, and equivariant ML exploits that fact. The WZW-specific distinction is a **proved** generating set together with fixed OPE coefficients, vacuum, associativity/locality, and representation/quotient data: these can certify the restricted quantum state and all correlators in a closed chiral sector. A finite numerical Ward bank alone does not prove that closure.

### 4.2 What is only analogous

Several tempting identifications fail.

| NN/RFF object | CFT object | Why the identification is incomplete |
|---|---|---|
| Network width | number of Wakimoto free fields | Width duplicates sampled atoms; free-field count is fixed Lie-algebra data |
| Initialization probability law | Euclidean/chiral correlators | Chiral correlators need not be moments of a positive classical measure |
| Covariance kernel | holomorphic contraction $1/(z-w)$ | A complex chiral contraction is not by itself a Hermitian positive-semidefinite covariance |
| Neuron removal | passing to a commutant/subalgebra | A subalgebra discards observables but extension fields can restore them compositionally |
| Same central charge | same model law | It fixes the vacuum Virasoro sector, not currents, primaries, modular invariant, or topology |
| Monte Carlo estimator | quantum field/observable | Two unbiased estimators of one correlator can have different estimator laws and variances |
| Level–rank pair | two interchangeable whole networks | The children are paired labels/mutual commutants within a parent, not identical raw theories |

In particular, equality of holomorphic $n$-point functions should not casually be called equality of a classical ensemble law. For a declared Gaussian process, a positive augmented real covariance for $(\Re f,\Im f)$, including the pseudocovariance/conjugate data, is sufficient. For a non-Gaussian process, positive two-point data are only necessary: one needs positivity of the full moment functional $\omega(P^\ast P)\ge0$, consistency, and an appropriate reconstruction/moment-determinacy result (or reflection positivity in a Euclidean-QFT setting). The spectral measure of a self-adjoint quantum observable is the other explicit route used below.

### 4.3 The correct common target

The most useful formulation is a three-part object

```math
(\mathcal O,\omega,\mathcal C),
\tag{8}
```

where $\mathcal O$ is the retained observable algebra, $\omega$ is its state (all correlators or a positive measurement law), and $\mathcal C$ is a declared cost model. Two architectures are equivalent for the task when their pullbacks of $\omega$ to $\mathcal O$ agree; one is compressed only if its total cost in $\mathcal C$ is smaller. The cost must include deterministic extension data and evaluation work, not only sampled Gaussian coefficients.

For the present project the natural sequence of targets is

```math
\text{one smeared }T
\subset
\text{Virasoro vacuum algebra}
\subset
\text{child current algebras}
\subset
\text{extended parent algebra}.
\tag{9}
```

Each inclusion makes the equality stronger and the possible compression smaller.

## 5. Exact finite-width RFF equality: a sharp no-go

### 5.1 Width-invariance theorem

Let $X_1,X_2,\ldots$ be iid random vectors in $\mathbb R^m$ with a fixed distribution and finite second moment, and define

```math
Y_n=\frac1{\sqrt n}\sum_{j=1}^n X_j.
\tag{10}
```

**Theorem 1.** If $Y_D\overset d=Y_E$ for two distinct positive integers $D\neq E$, then $X_1$ is centered Gaussian, possibly supported on a proper subspace. Conversely, centered Gaussian atoms make $Y_n$ width-invariant for every $n$.

**Proof sketch.** Equality of means gives $\mathbb EX_1=0$. Suppose $E>D$, put $a=\sqrt{E/D}>1$, and let $\phi$ be the characteristic function of $X_1$. Equality in distribution gives

```math
\phi(at)^D=\phi(t)^E.
\tag{11}
```

The characteristic function is nonzero near the origin; (11), iterated toward the origin, propagates nonvanishing to all $t$. A continuous logarithm $\psi=\log\phi$ can therefore be chosen on $\mathbb R^m$, and continuity removes any $2\pi i$ ambiguity:

```math
\psi(at)=a^2\psi(t).
\tag{12}
```

Finite variance gives $\psi(s)=-\tfrac12s^\top\Sigma s+o(\lVert s\rVert^2)$ near zero. Writing $\psi(t)=a^{2r}\psi(t/a^r)$ and taking $r\to\infty$ yields $\psi(t)=-\tfrac12t^\top\Sigma t$, the Gaussian characteristic exponent. ∎

The hypotheses matter: the atoms are iid, their law does not depend on width, the normalization is $\sqrt n$, the second moment is finite, and equality concerns the full finite-probe vector law. Correlated features, width-dependent laws, stable normalizations, quadrature estimators, and equality of only selected moments are not covered.

### 5.2 Specialization to ordinary Gaussian-weighted RFFs

Write a finite-probe RFF atom as $AU$, with $A\sim N(0,1)$ independent of the random feature vector $U\in\mathbb R^m$, and

```math
Z_D=\frac1{\sqrt D}\sum_{j=1}^D A_jU_j.
\tag{13}
```

Then

```math
\operatorname{Cov}(Z_D)=\mathbb E[UU^\top],
\qquad
\kappa_4(t^\top Z_D)
=\frac3D\operatorname{Var}\!\left[(t^\top U)^2\right].
\tag{14}
```

Thus the familiar width-independent RFF covariance coexists with an explicit $1/D$ non-Gaussian correction. Exact equality at different widths is possible only when $UU^\top$ is deterministic almost surely, in which case the mixture is already Gaussian.

For the scalar random-phase cosine atom

```math
Z_D=\frac1{\sqrt D}\sum_{j=1}^D A_j\cos B_j,
\qquad B_j\sim\mathrm{Unif}(0,2\pi),
\tag{15}
```

one finds

```math
\operatorname{Var}Z_D=\frac12,
\qquad
\kappa_4(Z_D)=\frac{3}{8D},
\qquad
\text{excess kurtosis}=\frac{3}{2D}.
\tag{16}
```

Its exact characteristic function is

```math
\phi_D(t)
=\left[
e^{-t^2/(4D)}I_0\!\left(\frac{t^2}{4D}\right)
\right]^D,
\tag{17}
```

where $I_0$ is the modified Bessel function. This supplies a direct witness that the finite-width law differs from its Gaussian limit even though the covariance is identical.

![Finite-width RFF no-go: covariance, kurtosis and characteristic-function witness](figures/ml_compression/finite_width_rff_no_go.png)

The simulation uses 1.92 million output samples **per width** over $D=1,2,4,8,16,32,64,128$; widths share partial sums, while samples within a width are independent. It verifies the $3/(2D)$ excess-kurtosis law. The characteristic-function curves are analytic evaluations of (17), and their plotted gap is a lower-bound witness for total variation:

```math
d_{\rm TV}(\mathcal L(Z_D),N(0,1/2))
\ge \frac12\sup_t|\phi_D(t)-e^{-t^2/4}|.
\tag{18}
```

The implication for NN–WZW is immediate: integrating Gaussian weights before performing spectral quadrature can give an exact Gaussian covariance target, but a sampled finite RFF network generally has width-dependent higher statistics. Level–rank identities do not remove those cumulants.

### 5.3 If the neuron law may change with width

There is a complete alternative characterization. A target finite-probe law $\mu$ can be represented at every width as a sum of iid width-dependent atoms,

```math
F_m=Z^{(m)}_1+\cdots+Z^{(m)}_m,
\qquad
Z^{(m)}_j\stackrel{\rm iid}{\sim}\nu_m,
\qquad
F_m\sim\mu,
\tag{19}
```

iff $\mu$ is infinitely divisible, $\nu_m^{*m}=\mu$ for every $m$. If every atom is merely a rescaled copy of one fixed law, the target must be stable; finite variance and $\sqrt m$ scaling single out the Gaussian under standard regularity assumptions.

This does permit exact width-invariant architectures, but it changes the prior with width and can hide substantial sampling cost in one “neuron.” Moreover, every nondegenerate infinitely divisible distribution on $\mathbb R^m$ has unbounded support. A nonconstant bounded finite-probe RFF output therefore cannot possess iid convolution roots at every width.

This infinite-divisibility lens is the cleanest general ML statement generated by the investigation. It is classical probability rather than a new theorem, but it turns “same statistics at different widths” into a falsifiable design criterion.

## 6. An exact positive result: stress-sector compression

### 6.1 Equality of all vacuum Virasoro correlators

The Sugawara central charge of $SU(N)_K$ is

```math
c_{N,K}=\frac{K(N^2-1)}{K+N}.
\tag{20}
```

It follows algebraically that

```math
c_{N,K}+c_{K,N}=NK-1=c_{NK,1}.
\tag{21}
```

For the conformal embedding (1), equality of central charges strengthens to the operator identity (2). In the product vacuum, the two child factors commute and factorize. The Virasoro Ward identity then implies

```math
\left\langle\prod_{i=1}^n
\bigl(T_{N,K}+T_{K,N}\bigr)(z_i)\right\rangle
=
\left\langle\prod_{i=1}^nT_{NK,1}(z_i)\right\rangle
\tag{22}
```

for every $n$ on the plane/sphere with canonical vacuum normalization. This is exact equality of the restricted vacuum state on the Virasoro algebra.

It is important not to oversell (22). Vacuum stress correlators are fixed by $c$, so any two suitable theories with the same central charge share this Virasoro data. Level–rank duality supplies a structured family and a common-parent operator interpretation, but the stress equality alone is not unique to level–rank.

### 6.2 A literal probability law

Chiral correlators are not automatically moments of a classical probability distribution. There is, however, a rigorous positive observable. Fewster and Hollands computed the vacuum probability distribution of a self-adjoint smeared chiral stress tensor. For the normalized Gaussian light-ray test function

```math
f_\tau(u)=\frac{e^{-(u/\tau)^2}}{\tau\sqrt\pi},
\tag{23}
```

the measurement $X_c=T(f_\tau)$ has a shifted-Gamma law with support $[-\sigma_c,\infty)$,

```math
X_c=G_c-\sigma_c,\qquad
G_c\sim\Gamma(\alpha_c,\text{rate }\beta),\qquad
\alpha_c=\frac c{24},\quad
\beta=\pi\tau^2,\quad
\sigma_c=\frac{\alpha_c}{\beta}.
\tag{24}
```

Its moment-generating function is

```math
M_c(s)=e^{-s\sigma_c}\left(1-\frac{s}{\beta}\right)^{-c/24},
\qquad s<\beta.
\tag{25}
```

Therefore

```math
M_{c_1+c_2}(s)=M_{c_1}(s)M_{c_2}(s),
\qquad
X_{c_1}+X_{c_2}\overset d=X_{c_1+c_2}
\tag{26}
```

for independent commuting tensor factors with the same smearing. This is precisely a Gamma convolution semigroup, with central charge acting as the additive “time.” See Fewster and Hollands, [“Probability distributions for the stress tensor in conformal field theories”](https://arxiv.org/abs/1805.04281).

![Shifted-Gamma convolution for the SU(2)_3 and SU(3)_2 stress sectors](figures/ml_compression/stress_shifted_gamma_convolution.png)

The numerical check samples the two child laws and the $c=5$ parent law independently. It compares their empirical distributions, cumulants, characteristic/moment-generating functions, and a standard two-sample Kolmogorov–Smirnov statistic. This is a validation of the analytic identity, not the source of the claim.

Limitations are sharp:

- this is one chiral light-ray component, not the full two-dimensional energy density;
- it is a quantum spectral law of a self-adjoint observable, not the Monte Carlo law of the repository's complex projected estimator;
- it guarantees the aggregate $T_A+T_B$, not the separate child stress tensors or currents;
- it follows from $c$-additivity and factorization, so level–rank is one distinguished realization rather than the unique cause.

### 6.3 Same-​$c$ degeneracy as a novelty control

The repository's exact catalogue of 8,192 simply-laced WZW theories contains many distinct theories with the same rational central charge. There are 452 repeated exact-​$c$ groups in that finite catalogue. Every member of such a group has the same one-observable law (24), although their current-algebra dimensions can differ by more than two orders of magnitude.

![Same central charge does not mean the same WZW theory](figures/ml_compression/same_central_charge_degeneracy.png)

This negative control is crucial. Any proposed ML result that uses only the stress distribution should be advertised as **Virasoro-sector compression parameterized by central charge**, not as a uniquely level–rank phenomenon.

## 7. Resource accounting in the level–rank family

### 7.1 Bare Wakimoto channel counts

A Wakimoto realization of $SU(L)$ uses $L-1$ bosons and one $\beta\gamma$ pair for every positive root,

```math
P_L=\frac{L(L-1)}2.
\tag{27}
```

In the repository convention, each bosonic spectral atom carries one Gaussian coefficient; each ghost atom carries two coefficients, shared to form $\beta$ and $\gamma$. At a common spectral width $w$, this gives

```math
\begin{aligned}
\#\text{Gaussian coefficients}[SU(L)]
&=w[(L-1)+2P_L]=w(L^2-1),\\
\#\text{momentum atoms}[SU(L)]
&=w[(L-1)+P_L]
=w\frac{(L-1)(L+2)}2.
\end{aligned}
\tag{28}
```

Counting coefficient, radius, angle, and phase-type draws in the implemented prior gives $2w(L-1)(L+2)$ real random scalars. These are implementation-dependent counts; equations (3)–(4), by contrast, expose the representation-theoretic structure.

For $M=NK$, the child product uses

```math
C(N,K)=N^2+K^2-2
\tag{29}
```

Gaussian coefficient streams per spectral atom, while the direct parent uses $M^2-1$. For the basic $2\times3$ example:

| architecture | bosons | $\beta\gamma$ pairs | Gaussian coefficients per $w$ | momentum atoms per $w$ | real draws per $w$ |
|---|---:|---:|---:|---:|---:|
| direct $SU(6)_1$ Wakimoto | 5 | 15 | 35 | 20 | 80 |
| bare $SU(2)_3\times SU(3)_2$ | 3 | 4 | 11 | 7 | 28 |

The $24w$-coefficient difference equals

```math
\dim(\mathrm{adj}_2,\mathrm{adj}_3)=3\times8=24.
\tag{30}
```

This exact equality generalizes as (4). At grade one, the bare children retain the aggregate stress sector while deleting exactly the parent current directions that transform in the bifactor adjoint representation; the full extension also contains higher-grade states/modules generated from this sector.

### 7.2 Different factorizations of one parent

Fix $M$ and vary the factorization $M=NK$. Every factorization gives the same parent central charge $M-1$, hence the same aggregate vacuum Virasoro state, while $C(N,K)$ varies. Balanced factors minimize the continuous Wakimoto channel count. They also tend to make the branching/extension bookkeeping larger.

For $M=60$:

| $N\times K$ | Gaussian streams $C$ | momentum atoms | real draws | parent-vacuum branches $B_0$ | missing grade-one currents |
|---:|---:|---:|---:|---:|---:|
| $2\times30$ | 902 | 466 | 1,864 | 16 | 2,697 |
| $3\times20$ | 407 | 214 | 856 | 77 | 3,192 |
| $4\times15$ | 239 | 128 | 512 | 204 | 3,360 |
| $5\times12$ | 167 | 91 | 364 | 364 | 3,432 |
| $6\times10$ | 134 | 74 | 296 | 504 | 3,465 |

The direct parent Wakimoto representation has 3,599 coefficient streams. The affine VOA $L_1(\mathfrak{sl}_{60})\cong V_{A_{59}}$ has a lattice realization with 59 compact bosons, so it beats every product-Wakimoto factorization on raw latent count. Lattice momenta, cocycles, and vertex-operator readout still carry cost. This baseline prevents the factorization compiler from being advertised as globally optimal: it is meaningful only within a declared architecture class or when access to child-current observables is itself valuable.

The number of summands in the parent vacuum branching is

```math
B_0(N,K)=\frac1N
\sum_{d\mid\gcd(N,K)}
\varphi(d)
\binom{N/d+K/d-1}{N/d-1}.
\tag{31}
```

Equivalently, its level–rank symmetry is manifest in

```math
B_0(N,K)=\frac1{N+K}
\sum_{d\mid\gcd(N,K)}\varphi(d)
\binom{(N+K)/d}{N/d}.
\tag{31a}
```

It counts integrable $SU(N)_K$ diagrams with zero $N$-ality and includes the vacuum; $B_0-1$ summands are nontrivial. It is a spectral bookkeeping measure, not by itself a parameter or FLOP count. The numerical scan in this project found a monotone Pareto pattern—balanced factors save continuous channels but have more vacuum branches—for all composite $M\le5000$ with multiple nontrivial factorizations; an independent audit extended the no-counterexample scan to $M\le100{,}000$. This remains empirical evidence, not a theorem.

![Fixed-parent factorization trade-off and grade-one accounting](figures/ml_compression/fixed_parent_factorization_tradeoff.png)

### 7.3 Why restoring the full parent can erase the saving

The parent grade-one algebra decomposes as

```math
\mathfrak{su}(NK)
\cong
(\mathfrak{su}(N),\mathbf1)
\oplus
(\mathbf1,\mathfrak{su}(K))
\oplus
(\mathrm{adj}_N,\mathrm{adj}_K).
\tag{32}
```

The complement has conformal weight

```math
h_{\mathrm{adj}_N}^{SU(N)_K}
+h_{\mathrm{adj}_K}^{SU(K)_N}
=\frac{N}{N+K}+\frac{K}{N+K}=1.
\tag{33}
```

Since $SU(NK)_1$ is generated at weight one, these complement fields, together with their intertwiners/OPEs, generate the remaining vacuum branches. If each is supplied as an independent primitive RFF channel, equation (4) says that the direct parent count is recovered exactly. A branch label is not enough: the cost lies in representing the fields and their operator products.

This gives the first robust “no free lunch” statement specific to the level–rank architecture: **Virasoro compression is real, while restoring every complement current as an independently parameterized primitive channel erases the saving.** Composite, fermionic, lattice, correlated, or implicit readouts may still reduce latent storage while paying evaluation/intertwiner cost.

## 8. Can the missing currents be generated cheaply?

The exact identity (4) suggests a natural ML ansatz: generate the $pq$ complement currents, with

```math
p=N^2-1,\qquad q=K^2-1,
\tag{34}
```

from low-rank products of $p$- and $q$-dimensional child features.

### 8.1 Algebraic targets

Choose generators normalized by $\operatorname{tr}(t_a t_b)=\delta_{ab}/2$, and a complement basis $X_{aA}=\sqrt2\,t_a\otimes T_A$. Its two- and three-point invariant tensors are

```math
g_{aA,bB}=\delta_{ab}\delta_{AB},
\tag{35}
```

and

```math
F_{aA,bB,cC}
=\frac1{\sqrt2}
\left(f^{(N)}_{abc}d^{(K)}_{ABC}
+d^{(N)}_{abc}f^{(K)}_{ABC}\right).
\tag{36}
```

The metric has Kronecker separation rank one. For $N,K\ge3$, the cubic tensor has separation rank two; it has rank one if exactly one factor is $SU(2)$, and vanishes in the $SU(2)\times SU(2)$ case. A candidate sketch must therefore be judged against at least both (35) and (36), not covariance alone.

### 8.2 Independent outer-product ansatz

Consider

```math
X_R=\frac1{\sqrt R}\sum_{r=1}^{R}u_rv_r^\top,
\qquad
u_r\sim N(0,I_p),\quad v_r\sim N(0,I_q),
\tag{37}
```

with independent factors. This uses $R(p+q)$ Gaussian coordinates instead of $pq$.

It matches (35) exactly, but three obstructions appear.

1. For a real smearing of one fixed Hermitian matrix direction, a normalized component has characteristic function and excess kurtosis

   ```math
   \phi_R(t)=\left(1+\frac{t^2}{R}\right)^{-R/2},
   \qquad
   \gamma_2=\frac6R.
   \tag{38}
   ```

   It is not the direct iid-Gaussian latent baseline at finite $R$; a WZW current sector itself also carries nonzero cubic data and is not being asserted to be a classical Gaussian vector.
2. The matrix $X_R$ has rank at most $R$. If the target classical probe law has an absolutely continuous full-support density on $\mathbb R^{p\times q}$, exact equality requires $R\ge\min(p,q)$. But then

   ```math
   R(p+q)\ge\min(p,q)(p+q)>pq,
   \tag{39}
   ```

   so the storage advantage has vanished.
3. Gaussian factors have identically zero third cumulant, and hence cannot reproduce (36). For centered non-Gaussian independent factors, a single pure product contributes a separation-rank-one cubic tensor, while iid averaging suppresses every fixed third cumulant as $R^{-1/2}$. An ordinary static commuting random vector has a symmetric third cumulant, whereas the internal tensor (36) is antisymmetric. The correct classical target, if one exists, must therefore be the full ordered position-dependent three-current correlator (whose spatial factor compensates the exchange sign), or else a genuinely noncommutative output—not a raw same-point third moment. Reproducing that target while removing (38) requires coherent correlations, width-dependent skewness, or a genuine extension intertwiner.

The multivariate characteristic function makes the mismatch explicit. For a test matrix $T\in\mathbb R^{p\times q}$,

```math
\mathbb E e^{i\operatorname{tr}(T^\top X_R)}
=\det\!\left(I_p+\frac{TT^\top}{R}\right)^{-R/2},
\tag{40}
```

whereas an iid Gaussian $p\times q$ target gives $e^{-\lVert T\rVert_F^2/2}$.

![No-go diagnostics for an independent factorized complement](figures/ml_compression/factorized_extension_no_go.png)

For the $M=60$ factorizations, the minimum full-support factor rank gives storage ratios $R(p+q)/(pq)$ of approximately $(1.003,1.020,1.067,1.168,1.354)$ from $2\times30$ through $6\times10$. Strictly compressive choices retain a positive kurtosis floor. The near equality for a very unbalanced factorization is an arithmetic boundary, not useful exact compression.

This is a no-go only for the independent low-rank classical ansatz and a full-support target law. It does not rule out a free-fermion or lattice-boson realization, nor equality of protected CFT correlators without a positive full-support classical law. Its value is to prevent a deceptively easy covariance match from being mistaken for a full solution.

### 8.3 A constructive target that survives the no-go

The algebra suggests a more specific programme. Build a correlated sketch $\widehat X_{aA}$ that:

- is exactly unbiased for the complement metric (35);
- is exactly unbiased for the two separated terms in the cubic tensor (36);
- controls fourth-order collision terms with an explicit $R^{-1}$ or better bound;
- preserves the child-current Ward identities at finite probe sets;
- counts hash tables, deterministic structure tensors, screening evaluations, and random bits in addition to latent coordinates.

TensorSketch-style hashing is a plausible mechanism, but existing compact bilinear methods preserve polynomial features only approximately. The WZW structure constants give a far more rigid target than a generic bilinear kernel, which may permit symmetry-adapted cancellations. Establishing or disproving such a sketch is the hardest and most promising next step.

## 9. Finite-observable compression: what works exactly

When the retained task is finite, exact compression is much easier. This is useful operationally but must remain clearly separated from full-law claims.

### 9.1 Exact Gaussian law on a finite probe bank

Let a positive real RFF kernel be evaluated at $m$ probes, with covariance matrix $K\succeq0$. A linear Gaussian generator $Y=L\xi$, $\xi\sim N(0,I_r)$, has covariance $LL^\top$, so

```math
r\ge\operatorname{rank}K,
\tag{41}
```

and an eigendecomposition or Cholesky factor attains equality. This gives exact equality of the complete $m$-probe Gaussian law, not just a few moments.

If the columns must themselves be legal Fourier atoms rather than arbitrary eigenvectors, push the spectral measure through the finite feature map and apply conic Carathéodory/Tchakaloff to the symmetric covariance entries. At most $m(m+1)/2$ positive atoms are needed when no probability-normalization constraint is imposed, and one additional affine constraint suffices when it is.

The implemented experiment uses an eight-probe annulus bank. It recombines 20,000 legal candidate Fourier atoms into a small positive rule that matches all declared covariance entries to machine precision. Its held-out behavior is good but not exact, as it should be.

![Exact finite-probe Gaussian-law compression with legal Fourier atoms](figures/ml_compression/finite_probe_gp_coreset.png)

This result is useful for compiling a fixed numerical Ward test suite. It is not a global kernel representation and it does not apply directly to the non-Hermitian chiral kernel $1/(z-w)$ without first forming a valid real/conjugate covariance.

### 9.2 Positive recombination of projected radial moments

The repository's projected estimator repeatedly integrates a small collection of radial functions. A positive recombination can replace a large candidate bank by at most the dimension of the declared integrand span. The experiment matches regulated moments $I_1,I_2,I_4$ for several separations using nonnegative weights.

![A small positive rule matches the selected projected moments but can fail off-design](figures/ml_compression/finite_probe_positive_cubature.png)

The selected constraints are reproduced to numerical precision, but a deliberately held-out dense radius grid can have large normalized errors when too few design probes are used. Increasing the declared probe bank rapidly improves the dense-grid result:

![Accuracy–size trade-off for positive projected-moment cubature](figures/ml_compression/finite_probe_cubature_tradeoff.png)

This experiment serves two purposes:

1. it offers an immediate way to reduce the $10^8$-sample **quadrature** cost of repeated fixed probe calculations;
2. it demonstrates, visually, why finite moment matching is not equality of a process law.

The result should not be advertised as a new generic neural compression theorem. Classical Tchakaloff/kernel-quadrature theory already supplies the mechanism, and the 2026 permutation-invariant compression work uses the same moment-compression idea directly for neural systems. The WZW-specific opportunity is instead to choose a generating Ward/OPE set whose closure certifies a larger algebra.

## 10. Complete idea ledger

Every idea raised during the search was challenged by at least one agent other than its proposer. The table records the original motivation, what was actually tested, and why the idea was retained, narrowed, or rejected.

| # | Idea | What was attempted | What worked | What failed / decisive limitation | Disposition |
|---:|---|---|---|---|---|
| 1 | Treat $N_{\rm RF}$ as architecture width and compare level–rank sizes | Traced sampling and Wick integration through the repository | Located a scalable quadrature problem | $N_{\rm RF}$ is radial integration budget after the infinite-width expectation | Rejected as a reading of existing results |
| 2 | Ordinary widths have the same RFF law because their covariance agrees | Derived cumulants and exact characteristic function; simulated $D=1\ldots128$ | Covariance is exactly width-independent | Excess kurtosis is $3/(2D)$; Theorem 1 forbids exact fixed-law equality | Rejected; converted into a no-go theorem |
| 3 | Sparse/low-rank pseudo-iid networks supply the desired theorem | Audited the ICLR 2024 hypotheses and examples | Same limiting NNGP after variance matching | Infinite-width only; demonstrated savings are constant-factor in the verified families; no finite-law result | Useful ML analogue, not a solution |
| 4 | Random pruning preserves the trained ensemble | Audited the AISTATS 2023 NTK result | Rescaled pruned networks share the limiting NTK | Lazy/infinite-width statement with finite approximation bounds, not full training law | Context only |
| 5 | Collapse depth while preserving statistics | Compared reverse-engineered one-layer NNGP/NTK constructions | Any PSD dot-product kernel can be realized shallowly at infinite width | Generally realizes NNGP **or** NTK, not both; no finite-width prior equality | Strong novelty baseline |
| 6 | The two standalone level–rank children are interchangeable | Compared central charges, current counts, spectra, and branching | Selected blocks/categories and commutant data are paired | $c$, current dimensions, and primary sets differ; not the same raw theory | Rejected globally |
| 7 | Compress the parent to the bare child product | Derived channel counts and stress Ward identities | Exact aggregate Virasoro sector with large primitive-channel saving | Parent vacuum already needs nontrivial extension fields; mixed/full-current observables are absent | Retained as observable-relative compression |
| 8 | Use one Gaussian-smeared stress measurement as an exact probability example | Derived shifted-Gamma parameters, MGF semigroup; sampled 200,000 laws | Exact $X_{c_1}+X_{c_2}\overset d=X_{c_1+c_2}$; KS and log-MGF checks pass | One self-adjoint observable only; generic to same $c$, not unique to level–rank | Rigorous positive result, deliberately narrow |
| 9 | Use all vacuum stress correlators | Applied Virasoro Ward recursion and product factorization | Exact restricted state on the Virasoro vacuum algebra | Says nothing about currents, primaries, torus data, or full probability positivity | Strongest exact sector result |
| 10 | Choose among factorizations $M=NK$ as an architecture compiler | Derived Wakimoto counts and branch formula; scanned $M\le5000$ | Balanced factorizations reduce continuous channels; unbalanced ones reduce branch count | Branch count is not computational cost; lattice $SU(M)_1$ is cheaper on raw latents | Retained as a Pareto/resource programme |
| 11 | Restore the extension with one primitive channel per current | Decomposed the grade-one parent algebra | Exact identity: saving = missing complement dimension | Restoring all as primitives exactly erases the saving | Negative theorem / baseline |
| 12 | Generate complement currents from independent low-rank outer products | Derived scalar and matrix characteristic functions, support rank, cubic tensor; simulated | Exact Kronecker two-point metric with $R(p+q)$ factors | Excess $6/R$, rank deficiency, zero Gaussian cubic; full support costs more than direct | Rejected in naive form; motivates correlated sketch |
| 13 | Symmetry-aware tensor sketch for the complement | Decomposed metric and cubic invariant into Kronecker tensors; compared tensor-sketch literature | Cubic target has only separation rank two generically | No construction yet closes the full OPE or preserves finite law | **Highest-potential open idea** |
| 14 | Exact finite-probe GP coreset | Positive recombination of 20,000 legal feature atoms on eight probes | 22 legal nodes reproduce covariance and Gaussian log characteristic function to $≈2.2\times10^{-14}$ | Held-out 11-probe covariance error is $6.16\times10^{-3}$; not global | Immediate practical tool, known mathematics |
| 15 | Compress the repository's radial quadrature | Positive recombination for $I_1,I_2,I_4$ | 60,000 order-specific candidates reduce to 21 nodes for the construction bank at machine precision | Held-out normalized errors reach (0.41,1.17,5.23) with the smallest bank | Useful only with declared/expanded probe bank |
| 16 | Make cubature global by adding probes | Swept 4, 6, 10, 16, 24 design observables per order | Worst dense-grid normalized error falls from 21.3 to 0.0367 while using 15 to 74 nodes | Still an approximation between nodes; Tchakaloff neural compression is prior art | Engineering path, not core novelty |
| 17 | Match a finite bank of conformal blocks or Ward residuals | Formulated complex observables as real/imaginary constraints | Tchakaloff gives finite positive rules for any declared bank | Does not imply monodromy, OPE closure, or unseen cross-ratios; current $SU(3)_2$ side absent | Future benchmark after two-sided blocks exist |
| 18 | Compare full network laws with MMD/characteristic functions | Derived analytic characteristic witnesses for scalar and matrix ansätze | Gives falsifiable held-out distributional tests | A small MMD on chosen probes is not a theorem; positivity of chiral kernels remains | Retained as diagnostic only |
| 19 | Use level–rank alternatives as control variates/variance reduction | Examined shared-parent coupling requirement | Correlated child/parent estimators could cancel protected-sector noise | Independent children have no canonical coupling; estimator law is distinct from CFT state | Promising numerical method after an explicit embedding map |
| 20 | Distill/training-time equivalence from the duality | Compared NNGP, NTK, functional-prior, and ensemble-distillation literature | Protected observables could become regularizers or distillation targets | No training rule is present in NN–WZW; level–rank alone says nothing about feature-learning dynamics | Deferred |
| 21 | Use fusion trees as compressed latent architectures | Compared paired conformal-block dimensions, tensor-network intuition, and fusion-diagram NN prior art | Fusion bases can compress a fixed invariant sector | Representation/fusion-block networks already exist; affine OPE/BRST state preservation is still absent | Retain only in the WZW-specific closed-sector form |
| 22 | Search same-​$c$ theories for cheaper architectures | Scanned the exact WZW catalogue | Found 452 degeneracy groups and dimension ratios $>100$ | Same $c$ preserves only Virasoro vacuum data | Essential negative control |
| 23 | Use infinite divisibility for exact width substitution | Characterized iid convolution roots; connected to the Gamma stress law | Gives an iff criterion for exact additive width invariance | Width-dependent atoms and unbounded support; sampling complexity may be hidden | Strong general framework, classical ingredients |
| 24 | Compare against free fermions/lattice bosons | Counted parent realizations | Shows full parent equivalence may exist with radically different latent primitives | $SU(M)_1$ lattice uses only $M-1$ bosons, beating product Wakimoto counts | Mandatory baseline; narrows any novelty claim |
| 25 | Interpret level–rank as a non-Abelian kernel trick | Compared the rectangular free-fermion index with $XX^\ast/X^\ast X$ | Nonzero Gram spectra and their traces/determinants agree pathwise | Same $NK$ base entries; only computational compression; traceless currents already break the Gram identity | Retained only as analogy and design control |

## 11. What has actually been learned about ML

### 11.1 Three statements that can be made now

**Statement A — covariance equivalence is a weak compression criterion.**  
Ordinary Gaussian-weighted RFFs can have exactly width-independent covariance while retaining an explicit $1/D$ hierarchy of higher cumulants. Exact finite-width equality under the usual iid/finite-variance scaling is Gaussian-rigid. ML work that claims “same statistics” from a kernel match should specify that it means second order or an infinite-width Gaussian limit.

**Statement B — exact architecture equivalence is naturally observable relative.**  
The CFT language gives a rigorous way to formulate task-relative equivalence: equality of states on a subalgebra. Level–rank conformal embeddings produce a nontrivial family in which the aggregate Virasoro state is exactly preserved while primitive current channels change. This is stronger than matching finitely many test moments, but weaker than a full network law.

**Statement C — exact additive width invariance is controlled by infinite divisibility.**  
If unrestricted width-dependent iid additive neuron laws are allowed, convolution roots give exact equivalence. Requiring those roots to belong to a prescribed RFF/neuron family is an additional constraint. The shifted-Gamma stress law is a concrete CFT example in which the additive conserved quantity $c$ is the semigroup parameter. A nonconstant **bounded-output** feature family cannot realize a nondegenerate all-width semigroup; Gaussian-weighted cosine neurons themselves are unbounded, so this support obstruction does not apply to them.

### 11.2 A level–rank-specific resource theorem

Within the common-width product-Wakimoto architecture class, equations (29) and (4) can be summarized as follows.

**Proposition 2 (observable saving and extension debt).** For $M=NK$, the common-width Wakimoto bookkeeping identity says that replacing a direct $SU(M)_1$ architecture by the bare level–rank child pair reduces the number of Gaussian coefficient streams by

```math
w(N^2-1)(K^2-1).
\tag{42}
```

Independently, at the target WZW CFT/formal Wakimoto level, the aggregate vacuum Virasoro state is unchanged. This state equality has not been proved for two sampled finite-$w$ RFF systems. The deleted number is exactly the dimension of the grade-one complement needed to restore the full parent current algebra. Thus any full-parent implementation must pay this “extension debt” either as primitive channels or through structured composition/intertwiner cost.

The proposition is elementary once the embedding is known, but it is the cleanest answer to the user's architecture question. It identifies exactly which statistics survive the deletion and exactly which operator directions were removed.

### 11.3 What cannot yet be claimed

The work does not establish:

- equality in law of two finite NN–WZW/RFF networks;
- compression of both $SU(2)_3$ and $SU(3)_2$ dynamical RFF implementations, because the latter is absent;
- a cheaper realization of the entire $SU(NK)_1$ theory;
- equality of trained neural-network ensembles or feature-learning dynamics;
- positivity of the repository's complex chiral kernels as classical GP covariances;
- novelty of finite-probe cubature or of infinite divisibility themselves.

## 12. Deepest surviving direction: OPE-certified observable-preserving substitution

### 12.1 The compiler, stated precisely

Fix a parent $SU(M)_1$, an observable target $\mathcal O$, and a factorization $M=NK$. A compiler would output:

1. a primitive stochastic/free-field architecture;
2. readout formulas for the requested observables;
3. extension/intertwiner/screening data needed for closure;
4. a certificate that the induced state agrees with the parent on $\mathcal O$;
5. a resource vector rather than a single parameter count.

A useful resource vector is

```math
\mathcal C=(C_{\rm latent},C_{\rm stored},C_{\rm eval},C_{\rm random},
C_{\rm extension},\varepsilon_{\rm Ward}),
\tag{43}
```

where the last entry is zero for an exact algebra and otherwise records the worst certified Ward/OPE residual. This prevents a complicated deterministic extension map from being declared “free” merely because it contains no trainable weights.

The compiler has three honest modes:

- **Virasoro mode:** output the bare child product; equations (21)–(22) certify exactness.
- **Child-current mode:** retain both affine child algebras and their chosen integrable sectors; screening/BRST machinery is part of the cost.
- **Parent mode:** adjoin the branching fields and certify the full $SU(M)_1$ OPE. No compression claim is made until the extension cost is counted.

### 12.2 The shared-parent/free-fermion oracle

The natural oracle for parent mode is the standard rectangular free-fermion realization. Arrange $M=NK$ complex fermions as $\psi^{iA}$, $i=1,\ldots,N$, $A=1,\ldots,K$. For $R,S\in\mathfrak u(NK)$, the bilinears $j_R={:}\psi^\dagger R\psi{:}$ obey

```math
j_R(z)j_S(w)\sim
\frac{\operatorname{tr}(RS)}{(z-w)^2}
+\frac{j_{[R,S]}(w)}{z-w}.
\tag{43a}
```

They generate $\widehat{\mathfrak u}(NK)_1$ with central charge $NK$; projecting out the total $\widehat{\mathfrak u}(1)$ current (or working in the appropriate neutral/quotiented sector) gives $\widehat{\mathfrak{su}}(NK)_1$ with central charge $NK-1$. Taking $R=t_a\otimes I_K$ or $R=I_N\otimes T_A$ gives the commuting $\widehat{\mathfrak{su}}(N)_K$ and $\widehat{\mathfrak{su}}(K)_N$ currents; the mixed traceless bilinears furnish $(\mathrm{adj}_N,\mathrm{adj}_K)$. The spin-$1/2$ fermions live in the fermion super-VOA and should be distinguished from the neutral affine vacuum module generated by the weight-one bilinears.

This construction proves an important conceptual point: the complement need not be represented by $pq$ independent primitive fields. It can be generated compositionally from $M$ complex fermions ($2M$ Majorana fields). Emitting every current still costs $\Omega(M^2)$ output/evaluation, and CAR/fermionic Gaussian statistics are not an ordinary positive classical Gaussian RFF law. It is therefore a valid latent-versus-readout trade-off, but not yet a conventional real-valued neural-network compression.

The faithful finite-dimensional precursor is skew Howe/Cauchy duality,

```math
\Lambda^\bullet(\mathbb C^N\otimes\mathbb C^K)
=\bigoplus_{\lambda\subseteq K^N}
V^{(N)}_\lambda\otimes V^{(K)}_{\lambda^{\mathsf T}},
\tag{43b}
```

which directly produces the Young-diagram transposition used in level–rank branching. This—not the numerical Gram identity below—is the representation-theoretic shadow of the rectangular fermion indices.

There is a precise classical-to-affine antecedent. Up to sign and normalization conventions, $ZZ^\ast$ and $-Z^\ast Z$ are moment maps for the commuting $U(N)$ and $U(K)$ actions on $\mathrm{Mat}_{N\times K}(\mathbb C)$. Balleier and Wurzbacher identify this as a [symplectic Howe pair](https://doi.org/10.1007/s00209-011-0878-7) whose quantization gives representation-theoretic Howe duality; [Hasegawa's affine commuting pairs](https://doi.org/10.2977/prims/1195172705) and Nakanishi–Tsuchiya's fermionic WZW construction are its Fock-space relatives. This chain is valuable background, not new mathematics.

The same rectangular index structure also suggests a deliberately weaker ML control. For any numerical $Z\in\mathbb C^{N\times K}$,

```math
ZZ^\ast\quad\text{and}\quad Z^\ast Z
\tag{44}
```

have exactly the same nonzero eigenvalues, so

```math
\operatorname{tr}\!\left[(ZZ^\ast)^r\right]
=\operatorname{tr}\!\left[(Z^\ast Z)^r\right],
\qquad
\det(I_N+tZZ^\ast)=\det(I_K+tZ^\ast Z).
\tag{45}
```

This is the primal–dual Gram/kernel trick: it is pathwise equality after pushing the same matrix to its nonzero spectral observable algebra. More generally, $\operatorname{tr}f(ZZ^\ast)-\operatorname{tr}f(Z^\ast Z)=(N-K)f(0)$. When $N>K$, a spectral task can store a $K^2$ Gram output instead of an $N^2$ one and diagonalize it in $O(K^3)$ instead of $O(N^3)$. Separately initialized matrices agree in distribution only when the exchanged law satisfies $Y\overset d=Z^\ast$; common fan-in normalizations $ZZ^\ast/K$ and $Z^\ast Z/N$ rescale their nonzero spectra by $N/K$. The base array still contains $NK$ entries, so the gain is computational, not parameter compression. Moreover, the traceless Gram-like matrices already lose equality for $N\ne K$:

```math
\operatorname{tr}\!\left[\left(ZZ^\ast-\frac{s}{N}I_N\right)^2\right]
=T_2-\frac{s^2}{N},\qquad
\operatorname{tr}\!\left[\left(Z^\ast Z-\frac{s}{K}I_K\right)^2\right]
=T_2-\frac{s^2}{K},
\tag{45a}
```

where $s=\operatorname{tr}ZZ^\ast$ and $T_2=\operatorname{tr}[(ZZ^\ast)^2]$. Fermionic normal-ordered current operators are not numerical Gram matrices and do not admit an SVD proof. Equation (45) is therefore only a finite-dimensional analogy/control—not a consequence, realization, or proof of affine level–rank duality.

The primal–dual evaluation viewpoint is classical; see the [duality diagram in data analysis](https://doi.org/10.1214/10-AOAS408). In modern neural linear algebra, the same $JJ^\top/J^\top J$ switch is used to choose weight-space or function-space computation for Jacobians; see [Maddox et al., AISTATS 2021](https://proceedings.mlr.press/v130/maddox21a.html). These precedents confirm that the Gram control is a computational baseline, not the proposed novelty.

Non-Abelian invariant contraction is already established in equivariant ML. The WZW-specific open problem is whether one can factor or sketch the complement without materializing all $pq$ current components **while simultaneously** certifying its metric, ordered cubic correlator, affine OPE/Jacobi closure, and lower total resource cost.

### 12.3 An asymptotic trade-off worth proving fully

For fixed $M$, the bare continuous count

```math
C(N,M/N)=N^2+\frac{M^2}{N^2}-2
\tag{46}
```

decreases as a divisor $N\le\sqrt M$ approaches balance. At $M=n^2$, the balanced factorization has

```math
C(n,n)=2M-2,
\qquad
B_0(n,n)\sim\frac{4^{\sqrt M}}{2\sqrt\pi\,M^{3/4}}.
\tag{47}
```

By contrast, for $N=2,K=M/2$,

```math
C(2,M/2)=\frac{M^2}{4}+2,
\qquad
B_0(2,M/2)=\left\lfloor\frac M4\right\rfloor+1.
\tag{48}
```

Thus balance changes the bare-channel compression factor from about $4$ to about $M/2$, but changes the number of vacuum extension summands from linear to $e^{\Theta(\sqrt M)}$. This does not yet convert $B_0$ into time or memory, but it identifies a concrete complexity frontier for screening/extension algorithms. Proving monotonicity of $B_0$ across divisors—or finding the first counterexample beyond the independently verified $M\le100{,}000$—is a clean combinatorial subproblem.

### 12.4 Minimal publishable experiment

The $SU(2)_3\times SU(3)_2\subset SU(6)_1$ case is small enough for an end-to-end test and already has exact repository oracles. A credible experiment should proceed as follows.

1. **Shared-parent oracle.** Implement the six-complex-fermion parent currents and verify all $35$ current two- and three-point OPE coefficients without fitting.
2. **Child extraction.** Construct the $3+8$ child currents as explicit bilinear readouts and verify mutual regularity and $T_{2,3}+T_{3,2}=T_{6,1}$ in the same realization.
3. **Complement target.** Construct the $24$ mixed currents and validate (35)–(36), then the singular terms of their four-point/current OPE closure.
4. **Compressed/sketched readout.** Attempt a correlated two-channel tensor sketch reflecting the two separated terms in (36). Derive unbiasedness and finite-​$R$ variance before simulation.
5. **Held-out algebra tests.** Freeze all normalizations and hash/random laws before evaluating unseen generator triples, four-point cross-ratios, and Jacobi/associativity residuals.
6. **Representation-resolved bridge.** Build the $(2,(1,1))$ extension primary and a contour-screened block in the Fibonacci $j=1$ sector on both child sides. This closes the gap left by the present $j=1/2$, one-sided contour benchmark.
7. **Cost comparison.** Compare direct Wakimoto, product Wakimoto plus extension, six free fermions, five lattice bosons, and the sketch under the full vector (43).

The kill criteria are equally important. The sketch should be abandoned as a full-algebra compression if it only matches (35), needs $R\ge\min(p,q)$ for the claimed law, tunes on the held-out Ward bank, or loses its advantage after extension tables/evaluation are counted.

### 12.5 What a successful paper could claim

If steps 1–7 succeed, a paper could credibly claim:

- a WZW-specific formalization and implementation of OPE-certified observable-preserving architecture substitution;
- a level–rank family with proven protected-sector equality and explicit resource trade-offs;
- a structured stochastic compiler for non-Abelian extension observables, with Ward-identity error bounds;
- a sharp separation between kernel/covariance matching and full OPE/statistical matching;
- an open-source benchmark that includes positive and adversarial negative controls.

Without the structured complement construction, the present results are better viewed as a rigorous research note and roadmap than as a completed compression paper.

## 13. Novelty assessment

### 13.1 Known ingredients

The following are established and must be credited rather than claimed as new:

- type-​$A$ level–rank conformal embeddings, branching, and block/fusion dualities;
- the free-fermion and lattice realizations of level-one affine algebras;
- RFF kernel approximation and finite-width central-limit corrections;
- Gaussian finite-probe rank factorization;
- Tchakaloff/Carathéodory positive recombination and kernel quadrature;
- the shifted-Gamma stress distribution and its $c$-additivity;
- infinite-divisibility/convolution-semigroup characterizations;
- primal–dual Gram/Wishart and symplectic/representation Howe dualities;
- equivariant kernels/layers, invariant contractions, and fusion-diagram neural architectures;
- tensor sketching and compact bilinear pooling;
- asymptotic NNGP/NTK equivalences of sparse, low-rank, or pruned networks.

### 13.2 Results of this investigation

The following results were derived, specialized, or assembled here and are not claimed to be individually deep new mathematics:

- the fixed-atom finite-width Gaussian rigidity theorem in the exact RFF-compression language;
- the explicit cosine-RFF characteristic function, cumulant witness, and total-variation lower-bound diagnostic;
- the exact Wakimoto channel-saving/grade-one-complement identity (42);
- the vacuum-branch formula (31), factorization sweep, and continuous-versus-extension Pareto picture;
- the factorized-complement characteristic function, kurtosis/support no-go, and cubic invariant obstruction;
- reproducible positive-law, finite-probe GP, and projected-moment controls.

The potentially original contribution is deliberately narrower than a generic “symmetry compiler.” Gram/Howe duality, non-Abelian harmonic analysis, invariant contractions, equivariant-layer synthesis, and fusion-based neural architectures are all prior art. The gap found in the bounded search is their **affine-chiral combination**: compile a WZW parent state through a conformal embedding, include extension/BRST/intertwiner debt in the resource model, and certify equality of all correlators in a closed OPE sector. No primary source was found making that full connection, but absence from a bounded search is not proof that none exists.

### 13.3 Publication verdict

| Claim | Present status | Publication assessment |
|---|---|---|
| “Different finite ordinary RFF widths have the same law” | False except the Gaussian-rigid case | Publishable only as a clarifying no-go if placed in a broader result |
| “Level–rank compresses the Virasoro observable sector” | Exact and proven | Correct but too generic/elementary alone |
| “Central charge is a convolution-semigroup parameter for smeared stress” | Exact, previously known distribution | Useful bridge, not new alone |
| “The bare saving equals the missing grade-one complement” | Exact | Clean resource identity, likely a lemma rather than a paper |
| “Independent low-rank outer products compress the full complement law” | False | Strong negative control |
| “A correlated symmetry-aware sketch preserves a useful WZW algebra at lower cost” | Open | **Potentially publishable if constructed with bounds and baselines** |
| “Fixed-parent factorizations form a provable latent/extension Pareto family” | Formula and finite scan complete; cost theorem open | Potential supporting theorem |

## 14. Safeguards against attractive mistakes

The investigation used the following safeguards, which should remain part of future work.

1. **Typed claims.** Every equality is labelled kernel, limit, moment bank, one-observable law, restricted algebra, or full law.
2. **Independent challenge.** Repository/physics, probability/mathematics, and ML-literature agents independently reviewed each central claim; objections were resolved in the formula or written as a limitation.
3. **Analytic before Monte Carlo.** Every plotted “exact” effect has a closed-form target. Simulations validate code paths; they do not establish the theorem.
4. **Positive-law boundary.** Complex holomorphic contractions are never silently treated as classical covariances. The shifted-Gamma measurement and the real finite-probe GP are the explicit positive controls.
5. **Held-out probes.** Cubature nodes are judged on radii not used in construction. The large failure of a tiny bank is displayed rather than hidden.
6. **Exact structural gates.** Branch counts, current dimensions, central charges, and complement identities use integer/rational checks independent of stochastic calculations.
7. **Baseline architectures.** Direct Wakimoto, lattice bosons, free fermions, arbitrary Gaussian rank factorization, and known tensor sketches are all included.
8. **Cost completeness.** Deterministic bases, correlations, extension/OPE tables, screenings, random bits, and evaluation work must be counted.
9. **No post-selection leakage.** A future conformal-block experiment must freeze contours, regulators, normalizations, and sketch distributions before held-out cross-ratios are opened.
10. **Falsification first.** Fourth cumulants, characteristic functions, support rank, cubic tensors, and Jacobi/OPE closure are used because covariance alone is too easy to match.

## 15. Reproducibility

The new analysis is self-contained in [nn_wzw_ml_compression.py](nn_wzw_ml_compression.py), with regression tests in [test_nn_wzw_ml_compression.py](test_nn_wzw_ml_compression.py). From the repository root:

```powershell
.\.venv\Scripts\python.exe nn_wzw_ml_compression.py --quiet
.\.venv\Scripts\python.exe -m unittest test_nn_wzw_ml_compression.py -v
```

The full run used seed `20260819`, 64 Monte Carlo batches of 30,000 cosine-RFF samples, 200,000 stress samples, and 20,000 cubature candidates. All six regression tests passed, including explicit Gram/traceless-projection and level–rank branch-symmetry controls. Key machine-readable outputs are:

- [data/ml_compression/results.json](data/ml_compression/results.json): consolidated configuration and results;
- [data/ml_compression/projected_moment_coreset.json](data/ml_compression/projected_moment_coreset.json): nodes, weights, construction and held-out errors;
- [data/ml_compression/finite_probe_gp_coreset.json](data/ml_compression/finite_probe_gp_coreset.json): exact finite-probe Gaussian rule;
- [data/ml_compression/factorized_extension_no_go.json](data/ml_compression/factorized_extension_no_go.json): scalar/matrix characteristic and storage checks;
- [data/ml_compression/same_central_charge_groups.json](data/ml_compression/same_central_charge_groups.json): exact-​$c$ degeneracy catalogue.

Every plot is available as both PNG and vector PDF under [figures/ml_compression](figures/ml_compression).

### 15.1 Numerical headline values

- The cosine-RFF variance stays within $8.6\times10^{-4}$ of $1/2$ over all tested widths, while measured excess kurtoses track $3/(2D)$; at $D=128$, the analytic value is (0.01171875) and the estimate is $0.01279\pm0.00325$.
- For the shifted-Gamma child sum versus direct parent, the two-sample KS statistic is (0.002645) with $p=0.485$; the exact log-MGF additivity residual is $4.2\times10^{-17}$.
- The eight-probe GP covariance has rank eight. Twenty-two positive legal atoms reproduce the construction covariance with maximum residual $2.19\times10^{-14}$, compared with 20,000 candidates; the 11-probe held-out relative covariance error is $6.16\times10^{-3}$.
- Seven nodes per projected moment order reproduce the six construction radii plus normalization at machine precision. Their held-out normalized errors are (0.407,1.168,5.231) for $I_1,I_2,I_4$, illustrating severe off-design failure. Expanding to 24 design observables per order uses 74 total nodes and lowers the worst 130-radius-grid error to (0.0367).

### 15.2 Repository audit notes

These issues predate the present script and should be considered before reusing older numerical paths:

- some Monte Carlo figure paths in `Wakimoto_claude.py` close a figure before the save helper is called;
- some quoted Monte Carlo central-charge standard errors treat a finite-MC reference shape as exact and omit its calibration uncertainty/correlation;
- legacy `Wakimoto.py` contains hard-coded device/model assumptions and regulator/normalization branches that make it unsuitable as an oracle without a separate cleanup;
- the older validation document says no contour-screened block exists, but the later global-worldsheet implementation adds a one-screen $SU(2)_3$ Pochhammer benchmark; the remaining accurate limitation is no BRST/Felder projection, no $SU(3)_2$ counterpart, and no shared-parent embedding.

The new compression script does not call those affected plotting or legacy-estimator paths.

## 16. References and primary sources

### Level–rank duality, conformal embeddings, and Wakimoto realizations

1. S. G. Naculich and H. J. Schnitzer, [“Duality Between $SU(N)_k$ and $SU(k)_N$ WZW Models”](https://doi.org/10.1016/0550-3213(90)90380-V), *Nuclear Physics B* **347** (1990) 687–742.
2. T. Nakanishi and A. Tsuchiya, [“Level-Rank Duality of WZW Models in Conformal Field Theory”](https://doi.org/10.1007/BF02101097), *Communications in Mathematical Physics* **144** (1992) 351–372.
3. D. Altschuler, M. Bauer, and C. Itzykson, [“The Branching Rules of Conformal Embeddings”](https://doi.org/10.1007/BF02096653), *Communications in Mathematical Physics* **132** (1990) 349–364.
4. C. Pauly, [“Strange Duality Revisited”](https://arxiv.org/abs/1204.1186), *Mathematical Research Letters* **21** (2014) 1353–1366.
5. B. Feigin and E. Frenkel, [“Representations of Affine Kac–Moody Algebras, Bosonization and Resolutions”](https://doi.org/10.1007/BF00429950), *Letters in Mathematical Physics* **19** (1990) 307–317.
6. J. de Boer and L. Fehér, [“Wakimoto Realizations of Current Algebras: An Explicit Construction”](https://arxiv.org/abs/hep-th/9611083), *Communications in Mathematical Physics* **189** (1997) 759–793.
7. J. L. Petersen, J. Rasmussen, and M. Yu, [“Free Field Realizations of 2D Current Algebras, Screening Currents and Primary Fields”](https://arxiv.org/abs/hep-th/9704052), *Nuclear Physics B* **502** (1997) 649–670.
8. C. J. Fewster and S. Hollands, [“Probability distributions for the stress tensor in conformal field theories”](https://arxiv.org/abs/1805.04281), *Letters in Mathematical Physics* **109** (2019) 747–780.

### Random features, kernels, and neural architecture equivalence

9. A. Rahimi and B. Recht, [“Random Features for Large-Scale Kernel Machines”](https://proceedings.neurips.cc/paper/2007/hash/013a006f03dbc5392effeb8f18fda755-Abstract.html), NeurIPS 2007.
10. T. Nait Saada, A. Naderi, and J. Tanner, [“Beyond IID weights: sparse and low-rank deep Neural Networks are also Gaussian Processes”](https://proceedings.iclr.cc/paper_files/paper/2024/hash/d5c0da29fd036772f48ea7f7cb9f77fa-Abstract-Conference.html), ICLR 2024.
11. H. Yang and Z. Wang, [“On the Neural Tangent Kernel Analysis of Randomly Pruned Neural Networks”](https://proceedings.mlr.press/v206/yang23b.html), AISTATS 2023.
12. J. B. Simon, S. Anand, and M. DeWeese, [“Reverse Engineering the Neural Tangent Kernel”](https://proceedings.mlr.press/v162/simon22a.html), ICML 2022.
13. T. Chen, I. Goodfellow, and J. Shlens, [“Net2Net: Accelerating Learning via Knowledge Transfer”](https://arxiv.org/abs/1511.05641), ICLR 2016.
14. F. Bach, [“On the Equivalence between Kernel Quadrature Rules and Random Feature Expansions”](https://jmlr.csail.mit.edu/beta/papers/v18/15-178.html), *JMLR* **18** (2017) 1–38.
15. C. Bayer and J. Teichmann, [“The proof of Tchakaloff's theorem”](https://arxiv.org/abs/math/0502473), *Proceedings of the AMS* **134** (2006) 3035–3040.
16. H.-Y. Wang, D. Luo, T. Poggio, I. L. Chuang, and L. Ziyin, [“A universal compression theory for lottery ticket hypothesis and neural scaling laws”](https://openreview.net/forum?id=vxkzW4ljeX), ICLR 2026.
17. Y. Sun, Y. Guo, J. A. Tropp, and M. Udell, [“Tensor Random Projection for Low Memory Dimension Reduction”](https://arxiv.org/abs/2105.00105), 2021.
18. Y. Gao, O. Beijbom, N. Zhang, and T. Darrell, [“Compact Bilinear Pooling”](https://openaccess.thecvf.com/content_cvpr_2016/html/Gao_Compact_Bilinear_Pooling_CVPR_2016_paper.html), CVPR 2016.
19. R. L. Wolpert, M. A. Clyde, and C. Tu, [“Stochastic expansions using continuous dictionaries: Lévy adaptive regression kernels”](https://arxiv.org/abs/1112.3149), *Annals of Statistics* **39** (2011) 1916–1962.

### Howe duality, Gram duality, and equivariant architecture synthesis

20. M. Balleier and T. Wurzbacher, [“On the geometry and quantization of symplectic Howe pairs”](https://doi.org/10.1007/s00209-011-0878-7), *Mathematische Zeitschrift* **271** (2012) 577–591.
21. K. Hasegawa, [“Spin module versions of Weyl's reciprocity theorem for classical Kac–Moody Lie algebras—an application to branching rule duality”](https://doi.org/10.2977/prims/1195172705), *Publications of the RIMS* **25** (1989) 741–828.
22. O. De la Cruz and S. Holmes, [“The duality diagram in data analysis: examples of modern applications”](https://doi.org/10.1214/10-AOAS408), *Annals of Applied Statistics* **5** (2011) 2266–2277.
23. W. J. Maddox et al., [“Fast Adaptation with Linearized Neural Networks”](https://proceedings.mlr.press/v130/maddox21a.html), AISTATS 2021.
24. M. Reisert and H. Burkhardt, [“Learning Equivariant Functions with Matrix Valued Kernels”](https://jmlr.org/papers/v8/reisert07a.html), *JMLR* **8** (2007) 385–408.
25. R. Kondor and S. Trivedi, [“On the Generalization of Equivariance and Convolution in Neural Networks to the Action of Compact Groups”](https://proceedings.mlr.press/v80/kondor18a.html), ICML 2018.
26. L. Lang and M. Weiler, [“A Wigner–Eckart Theorem for Group Equivariant Convolution Kernels”](https://openreview.net/forum?id=ajOrOhQOsYx), ICLR 2021.
27. M. Finzi, M. Welling, and A. G. Wilson, [“A Practical Method for Constructing Equivariant Multilayer Perceptrons for Arbitrary Matrix Groups”](https://proceedings.mlr.press/v139/finzi21a.html), ICML 2021.
28. S. Villar et al., [“Scalars are universal: Equivariant machine learning, structured like classical physics”](https://proceedings.neurips.cc/paper/2021/hash/f1b0775946bc0329b35b823b86eeb5f5-Abstract.html), NeurIPS 2021.
29. Z. Li et al., [“A framework for designing universal equivariant multilayer perceptrons”](https://doi.org/10.1088/2632-2153/ad4a04), *Machine Learning: Science and Technology* **5** (2024), including fusion-diagram neural blocks.
30. A. Pearce-Crump, [“Schur–Weyl duality for neural networks”](https://doi.org/10.3233/FAIA240655), ECAI 2024.

## Final conclusion

NN–WZW level–rank duality teaches a useful lesson about ML compression, but it is not the originally presumed one. The lesson is that **architecture equivalence is always relative to an observable algebra**. On that formulation, the level–rank family supplies exact, nontrivial examples: many different child factorizations preserve the same aggregate Virasoro state, and the Gaussian-smeared stress gives an honest convolution identity of probability laws. The primitive-channel saving is exactly calculable.

The same algebra also exposes the bill. The channels omitted by the bare child pair are precisely the grade-one extension currents. Ordinary finite RFF widths retain width-dependent cumulants, and naive factorized reconstruction matches only covariance. Full-parent compression therefore requires a structured, correlated, symmetry-aware representation whose OPE closure is certified and whose extension cost is counted.

That is the research opportunity. The publishable target is not a broad assertion that dual networks have the same statistics; it is a WZW-specific, OPE-certified substitution and resource theorem showing exactly **which** statistics survive, **why** symmetry protects them, and **what** must be paid to enlarge the protected sector.
