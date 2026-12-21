# Does level–rank duality tell us anything about learning in NN–WZW networks?

**Status:** research report, 21 August 2026  
**Companion code:** [`nn_wzw_level_rank_learning.py`](nn_wzw_level_rank_learning.py)  
**Aggregated results:** [`data/level_rank_learning/results.json`](data/level_rank_learning/results.json)  
**Figures:** [`figures/level_rank_learning/`](figures/level_rank_learning/)  

## Executive answer

Yes—but only after making “the same physics” and “learning” precise.

The strongest direct statement is an **equivalence theorem**, not a monotone “smaller learns faster” theorem:

> If two NN–WZW realizations induce the same full pushforward probability measure on a declared level–rank-protected **function** and the dataset likelihood sees only that function, then their function-space Bayesian posteriors and posterior predictives are identical for every paired dataset; Bayes risks and learning curves agree after averaging under the common data law. A realization with fewer latent Wakimoto fields might perform the same inference with less memory or computation, but it is not statistically better and lower cost is not automatic.

Ordinary gradient descent is different. Equality of physical output statistics does not determine the parameter Jacobian, neural tangent kernel (NTK), Fisher metric, conditioning, or implicit bias. Two networks can have exactly the same initialization law and arbitrarily different gradient-descent time scales. Therefore level–rank duality alone does **not** say that the smaller network trains faster.

There is a second, conditional positive result. Suppose both finite learners realize the same protected hypothesis class, while a larger learner is also allowed to fit additional unmatched directions. A correctly projected smaller learner then estimates fewer nuisance coefficients, so it can require fewer samples in the noisy finite-data regime. This is a standard bias–variance effect; the completed block/observation transport would certify zero **structural** bias in the protected continuum task, while finite-feature approximation error must still be checked. It is not an intrinsic advantage of the $SU(2)$ parameterization: an $SU(3)$ learner supplied with the same exact protected projector has the same statistical benefit. If the labels contain even a small unmatched component, the advantage crosses over and the larger model wins.

For the concrete Wakimoto inventory at width $w$,

```math
p_{SU(2)}=3w,\qquad p_{SU(3)}=8w
```

when only Gaussian amplitudes are trained. This is a 62.5% amplitude-parameter reduction. Counting every real atom scalar used by the repository gives $8w$ versus $20w$, a 60% reduction. These counts are real, but they do not by themselves prove a learning advantage.

The decisive limitation is that the present repository does not yet contain the physical objects needed to test the desired $SU(2)_3\to SU(3)_2$ substitution. It has the correct exact Fibonacci-sector data and a local $SU(2)_3$, $j=1$ Ward benchmark, but its contour-screened block is $j=1/2$, and there is no dynamical non-Cartan $SU(3)_2$ NN–WZW realization or explicit screened-coordinate realization of the known conformal-block pairing. The numerical learning experiments in this report are therefore deliberately labelled **oracle tangent-space controls**, not two-sided WZW simulations.

The credible publishable target is:

> Construct the $SU(2)_3$ spin-one and $SU(3)_2$ adjoint NN–WZW conformal-block learners, realize and normalize the known projectively flat $SU(6)_1$-induced strange-duality pairing in their screened coordinates, and derive a finite-regulator error/resource theorem (or no-compression lower bound) with complete screening/intertwiner cost accounting.

The present work establishes the learning logic, exact conditional theorems, negative controls, experiment harness, and quantitative success/failure criteria for that target. It does **not** claim that the final physical two-sided experiment has already been completed.

## 1. The physics statement that a learning problem is allowed to use

### 1.1 The standalone theories are not identical

The phrase “$SU(2)_3$ and $SU(3)_2$ have the same physics” is too strong if it refers to the raw local WZW theories. They differ already in elementary invariants:

```math
c[SU(2)_3]=\frac95,\qquad c[SU(3)_2]=\frac{16}{5},
```

and have three versus eight affine currents, four versus six integrable primaries, and different conformal weights. No learner can replace one by the other on a dataset that exposes these unmatched observables.

What is exact is sectorial. The type-(A) conformal embedding is

```math
\widehat{\mathfrak{su}}(N)_K\oplus
\widehat{\mathfrak{su}}(K)_N
\subset
\widehat{\mathfrak{su}}(NK)_1.
```

For $N=2,K=3$, the degree-zero subcategories

```math
\operatorname{Irr}(\mathcal C_2^0)=\{0,\ell=2\;(j=1)\}
\quad\text{and}\quad
\operatorname{Irr}(\mathcal C_3^0)=\{(0,0),(1,1)\}
```

are braid-reversingly equivalent Fibonacci categories. Their nontrivial object obeys

```math
\tau\times\tau=1+\tau,\qquad d_\tau=\varphi.
```

The unitary-gauge $F$-matrix can be chosen equal, whereas twists and $R$-matrices are complex conjugated because the equivalence reverses braiding. The local conformal weights are not equal:

```math
h_{\ell=2}=\frac25,\qquad h_{(1,1)}=\frac35.
```

The repository validates the fusion, quantum dimensions, block dimensions, reversed modular phases, and braid data to floating-point precision in [`data/level_rank/validation_su2_3_su3_2.json`](data/level_rank/validation_su2_3_su3_2.json). This is consistent with [Ostrik and Sun’s categorical theorem](https://arxiv.org/abs/1208.5131).

There is also prior correlator-level work: [Mahanta and Maharana](https://doi.org/10.1007/JHEP10(2019)061) relate modular-averaging orbits and OPE-coefficient ratios for a class of fundamental/anti-fundamental $SU(N)_k$ and $SU(k)_N$ genus-zero correlators. This is important physics precedent, but it neither constructs the present adjoint/Fibonacci NN–WZW feature maps nor implies equality of finite stochastic learners.

The parent vacuum branching starts as

```math
\mathcal H^{SU(6)_1}_{0}
=
\mathcal H^{SU(2)_3}_{0}\otimes\mathcal H^{SU(3)_2}_{(0,0)}
\oplus
\mathcal H^{SU(2)_3}_{2}\otimes\mathcal H^{SU(3)_2}_{(1,1)}.
```

The second summand begins at grade one. Its finite representation is $(\mathbf3,\mathbf8)$, of dimension 24. These are precisely the parent-current directions missing from the two child current algebras. The matched fields are paired extension data; they are not duplicate local fields that can simply be deleted.

### 1.2 A level–rank-compatible dataset

Let $a=2,3$ label the two theories. For the simplest risk-transfer statement, a dataset is **level–rank-compatible** only if it comes with:

1. a measurable bijection $D_X:\mathcal X_2\to\mathcal X_3$ between the compared statistical domains (a non-injective map is allowed only if all compared outputs are constant on its fibres); for the canonical holomorphic block pairing below the moduli point is the same and one takes $D_X=\mathrm{id}$, while any conjugation/orientation operation belongs to the separately defined real observation map;
2. protected output spaces $\mathcal Y_a(x)$;
3. after fixing projective gauge, a measurable loss-isometric map
   ```math
   U_x:\mathcal Y_2(x)\to\mathcal Y_3(D_Xx);
   ```
4. data laws related by the corresponding pushforward; and
5. a transported loss,
   ```math
   \ell_3(U_xy,U_x\widehat y)=\ell_2(y,\widehat y).
   ```

After splitting complex outputs into real and imaginary parts, complex conjugation is an ordinary orthogonal transformation. If only a projective map is available, the loss must itself be phase-invariant; otherwise phase-sensitive conformal blocks require a fixed gauge, local-coordinate convention, parent-line trivialization, normalization, and a proof or definition of the transported output metric.

Examples that can qualify are protected fusion probabilities, transported braid/monodromy observables, or representation-resolved conformal-block measurements after constructing the full strange-duality pairing. Raw current components, central charge, untransformed conformal weights, and arbitrary $SU(3)_2$ labels do not qualify.

This definition matters because a branching matrix is not a neural parameter map. The repository’s $6\times24$ matrix $B$ satisfies modular intertwining relations such as

```math
B(S_2\otimes S_3)=S_6B,
```

but it does not map eight $SU(3)$ Wakimoto coefficient streams to three $SU(2)$ streams.

### 1.3 What “training an NN–WZW network” means here

The current production calculations integrate the Gaussian coefficients by Wick’s theorem. Their very large $N_{\rm RF}$ is a spectral/radial quadrature budget, not a sampled finite-network width and not a number of trainable parameters.

To ask a learning question we therefore introduced a new, explicitly **scalarized surrogate** regime:

- an annular scalar cosine dictionary is frozen;
- one trainable real coefficient is assigned to each formal Wakimoto amplitude slot;
- only the exact $3D/8D$ coefficient-slot count and annular radial law are retained; and
- boson versus beta–gamma algebra, shared momenta, derivatives, nonlinear currents, screenings, BRST/Felder projection, and the absent $SU(3)_2$ dynamical construction are not silently imitated.

Gaussianity describes coefficient initialization, or a Bayesian prior before conditioning; fitted ridge coefficients are not Gaussian vacuum draws. The surrogate retains a WZW-motivated spectral dictionary and exact amplitude-slot bookkeeping under the stated convention, not the Wakimoto field prior. End-to-end training of amplitudes, frequencies, and phases is a different model. Unconstrained training of genuine base Wakimoto fields will generally leave the WZW vacuum ensemble, so the original Ward and level–rank identities need not survive.

For $SU(L)$, there are $L-1$ bosons and $L(L-1)/2$ beta–gamma pairs. At $w$ atoms per free-field copy, the number of real Gaussian coefficient streams is

```math
w\left[(L-1)+2\frac{L(L-1)}2\right]=w(L^2-1).
```

The relevant inventories are:

| resource at width $w$ | $SU(2)_3$ | $SU(3)_2$ | ratio $SU(2)/SU(3)$ |
|---|---:|---:|---:|
| bosons | 1 | 2 | $1/2$ |
| beta–gamma pairs | 1 | 3 | $1/3$ |
| trainable amplitude coefficients | $3w$ | $8w$ | $3/8$ |
| independent momentum families | $2w$ | $5w$ | $2/5$ |
| all real atom scalars in the repository convention | $8w$ | $20w$ | $2/5$ |

The $3w/8w$ saving is the right count for frozen RFFs plus learned amplitudes. The $8w/20w$ count applies only if all sampled scalar atom variables are treated as optimizable.

## 2. What the ML literature says about fewer trainable parameters

### 2.1 Parameter count is not one notion of efficiency

The literature distinguishes quantities that are often conflated:

| question | controlling object | does fewer raw parameters guarantee improvement? |
|---|---|---|
| approximation error | target alignment and hypothesis class | no |
| finite-sample generalization | effective dimension, norms, margin, kernel spectrum | no |
| finite-RFF approximation | atom count, sampling law, leverage scores, fourth moments | no |
| optimization steps | Jacobian/NTK/Fisher spectrum and parameterization | no |
| FLOPs per step | actual contractions, sparsity, memory traffic | no |
| memory | parameters, gradients, optimizer state, activations | often, but not always |
| ideal Bayesian learning | protected function prior and likelihood | no dependence on redundant latent coordinates |

Worst-case VC bounds can grow with parameter count. For piecewise-linear networks with $W$ weights and $L$ layers, nearly matching bounds scale polynomially in $W,L$; see [Bartlett et al., JMLR 2019](https://jmlr.org/papers/v20/17-612.html). But norm-based Rademacher bounds can be width-independent or even size-independent under stronger assumptions; see [Golowich, Rakhlin, and Shamir, COLT 2018](https://proceedings.mlr.press/v75/golowich18a.html). Raw count is therefore neither a universal generalization measure nor an optimizer model.

### 2.2 Overparameterization removes monotonicity

[Belkin et al.](https://doi.org/10.1073/pnas.1903070116) showed that test error can peak near interpolation and decrease again as model size grows: double descent. [Bartlett, Long, Lugosi, and Tsigler](https://doi.org/10.1073/pnas.1907378117) characterized benign minimum-norm interpolation using effective ranks of the covariance. Extra directions can hurt, do nothing, or help depending on their spectrum and the optimizer’s implicit bias.

Optimization is equally non-monotone. Sufficient overparameterization can make restrictive neural problems provably tractable or accelerate convergence ([Allen-Zhu, Li, and Song, ICML 2019](https://proceedings.mlr.press/v97/allen-zhu19a.html); [Du and Hu, ICML 2019](https://proceedings.mlr.press/v97/du19a.html)), but there are teacher–student models in which overparameterization changes exponential convergence into a polynomially slow rate ([Xu and Du, COLT 2023](https://proceedings.mlr.press/v195/xu23a.html)). Thus the slogan “fewer parameters trains faster” is false without specifying the geometry.

### 2.3 Random features: the relevant scale is effective dimension

Random Fourier features preserve a stationary kernel in expectation, not the exact law of a finite random network ([Rahimi and Recht, NeurIPS 2007](https://proceedings.neurips.cc/paper/2007/hash/013a006f03dbc5392effeb8f18fda755-Abstract.html)). For random-feature ridge regression, [Rudi and Rosasco](https://papers.nips.cc/paper/2017/hash/61b1fb3f59e28c67f3925f3c79be81a1-Abstract.html) show that standard $O(n^{-1/2})$ rates can be reached with $O(\sqrt n\log n)$ features under their assumptions; faster rates can require more or task-adapted features.

For a finite design $\Phi$, the ridge effective dimension is

```math
d_{\rm eff}(\lambda)
=\operatorname{Tr}\!\left[K(K+n\lambda I)^{-1}\right]
=\sum_i\frac{\mu_i}{\mu_i+n\lambda},
\qquad K=\Phi\Phi^\top.
```

Nyström/data-column leverage sampling can reduce kernel-ridge complexity toward the statistical dimension ([El Alaoui and Mahoney, NeurIPS 2015](https://proceedings.neurips.cc/paper/2015/hash/f3f27a324736617f20abbf2ffd806f6d-Abstract.html)). For Fourier features, spectral/statistical-dimension bounds and data-dependent frequency sampling play the analogous role ([Avron et al., ICML 2017](https://proceedings.mlr.press/v70/avron17a.html); [Li et al., ICML 2019](https://proceedings.mlr.press/v97/li19k.html)). Finite random-feature models also display interpolation transitions and double descent ([Mei and Montanari, *CPAM* 2022](https://doi.org/10.1002/cpa.22008)), so a comparison must sweep $p/n$, not report one favorable point.

Structured-feature work is a direct baseline for the proposed $V_2,V_3$ comparison. [Fastfood](https://proceedings.mlr.press/v28/le13.html) replaces dense Gaussian projections by structured transforms to reduce time and memory while approximating the same kernel. [Orthogonal Random Features](https://proceedings.neurips.cc/paper/2016/hash/53adaf494dc89ef7196d73636eb2451b-Abstract.html) correlate projection directions to lower Gaussian-kernel approximation error; [Simplex Random Features](https://proceedings.mlr.press/v202/reid23a.html) proves an MSE optimum within a stated class of geometrically coupled unbiased features. Thus “same mean kernel with lower finite-feature variance/cost” is already a mature research program. A publishable NN–WZW result must derive its variance reduction from the screened level–rank structure and compare against these generic variance-reduction mechanisms.

These theorems assume positive kernels and specific iid, bounded, or geometrically coupled feature laws. A screened nonlinear chiral Wakimoto estimator may be complex, dependent, biased at finite regulator, or fail classical positive-definiteness. The cited RF results are therefore baselines and analogies until those hypotheses are verified for a declared real protected observable.

An especially relevant negative control is [Ruben et al., ICML 2025](https://proceedings.mlr.press/v267/ruben25a.html): under their random-feature ensemble assumptions and a fixed total parameter budget, splitting capacity among independently trained smaller models cannot beat the ridge-optimized single large model, while leading overparameterized risk can depend mainly on total feature count. Merely grouping the same number of Fourier atoms into three rather than eight field labels is not a learning theorem.

### 2.4 Symmetry-aware learning is the closest prior art

The closest literature is invariant/equivariant learning, not post-training compression.

[Mei, Misiakiewicz, and Montanari, COLT 2021](https://proceedings.mlr.press/v134/mei21a.html) prove, for their high-dimensional group-invariant random-feature and kernel models, savings of a factor $d^\alpha$ in both samples and hidden units for groups of degeneracy $\alpha$. [Elesedy and Zaidi, ICML 2021](https://proceedings.mlr.press/v139/elesedy21a.html) prove a strictly positive noisy-linear-regression generalization gain when an equivariant projector removes directions orthogonal to the intertwiner space. More recently, [Soleymani et al., COLT 2026](https://proceedings.mlr.press/v336/soleymani26a.html) give polynomial-time learning under exact known finite or infinite invariances and certain symmetry-discovery guarantees.

These results make a generic claim that “physical symmetry reduces RFF width/sample complexity” non-novel. Level–rank duality is also not an ordinary group action. Their conclusions apply only after we construct a finite protected projector/intertwiner and identify the relevant effective dimension.

Important cautions already exist in this literature:

- approximate symmetry produces a bias–variance trade-off ([Huang, Levie, and Villar, NeurIPS 2023](https://proceedings.neurips.cc/paper_files/paper/2023/hash/6cde6435e111671b04f4574006cf3c47-Abstract-Conference.html));
- symmetry does not make broad equivariant classes automatically easy for correlational statistical-query learners ([Kiani et al., ICLR 2024](https://proceedings.iclr.cc/paper_files/paper/2024/hash/6e5112eaa45f8c30b242c5f576213a92-Abstract-Conference.html));
- parameter-efficient equivariance can increase FLOPs unless the contractions are designed carefully ([Bökman, Nordström, and Kahl, ICML 2025](https://proceedings.mlr.press/v267/bokman25a.html));
- tensor-product and fusion-diagram architectures already use representation theory for parameter sharing ([Li et al., 2022/2024](https://arxiv.org/abs/2211.07482)).

The WZW-specific novelty would therefore be an explicit finite-regulator realization of the known conformal-block pairing, plus a separately proved compatible real observation law and resource/error bound—not the generic idea of symmetry-aware parameter sharing or an equality of the standalone CFT states.

### 2.5 Why pruning, distillation, and low-rank training are not the same problem

Compression-based generalization bounds often compress an already trained model ([Arora et al., ICML 2018](https://proceedings.mlr.press/v80/arora18b.html)). Lottery-ticket methods identify privileged masks or initializations; they do not provide a natural equality of finite initialization ensembles. Dynamic sparse training can reduce training FLOPs empirically, but changes the connectivity during optimization. Distillation first trains or queries a teacher and matches it approximately. Low-rank and parameter-efficient fine-tuning keep a large frozen base or change the hypothesis class.

There are also genuinely smaller architectures trained from scratch. [HashedNets](https://proceedings.mlr.press/v37/chenc15.html) randomly tie weights through a hash function. Tensorized layers replace dense tensors by low-rank tensor networks ([Novikov et al., NeurIPS 2015](https://papers.nips.cc/paper/2015/hash/6855456e2fe46a9d49d3d3af4f57443d-Abstract.html)). [Li et al.](https://arxiv.org/abs/1804.08838) train a large architecture within a fixed random low-dimensional parameter subspace to measure an objective's intrinsic dimension. [Liu et al., ICLR 2019](https://openreview.net/forum?id=rJlnB3C5Ym) show in several settings that the architecture uncovered by structured pruning can be trained from scratch as well as or better than inheriting the pruned weights. These results show that architecture and inductive bias can matter more than inherited parameter values, but their equality/performance claims are empirical or task-dependent rather than natural finite-ensemble identities.

These are valuable engineering baselines, but none supplies what a completed level–rank compiler could supply: an **a priori, exact, representation-resolved certificate that a declared transported output is preserved**, after the required normalization and observation hypotheses are separately established.

### 2.6 Closest work on preserving priors, kernels, or dynamics

Several results come closer to the desired “different architecture, same statistics” formulation.

[Nait Saada, Naderi, and Tanner, ICLR 2024](https://proceedings.iclr.cc/paper_files/paper/2024/hash/d5c0da29fd036772f48ea7f7cb9f77fa-Abstract-Conference.html) prove that a class of pseudo-IID dense, structured-sparse, orthogonal, and low-rank networks converges to the same Gaussian-process recursion, after the appropriate variance matching, as widths tend to infinity at fixed depth. This is an initialization-level analogue of the Bayesian statement in Section 3.2. It is asymptotic rather than equality of finite-network laws, and it does not establish a common trained law or general NTK. Their explicit low-rank scaling keeps rank proportional to width, and their moment hypotheses do not justify a vanishing-density network, so the theorem gives a structured constant-factor resource reduction rather than a generic subquadratic one.

[Yang and Wang](https://arxiv.org/abs/2203.14328) show that randomly pruned fully connected networks have, after rescaling, the same infinite-width NTK as the dense network and give finite-width approximation bounds. This is closer to training dynamics, but again the equality is a limit and comes from random pruning rather than an exact protected-sector duality.

[Simon, Anand, and DeWeese, ICML 2022](https://proceedings.mlr.press/v162/simon22a.html) construct a one-hidden-layer fully connected network whose engineered activation realizes any positive-semidefinite dot-product kernel as either its NNGP or its NTK. Thus a deep infinite-width kernel can be compressed in depth for Bayesian inference or lazy training. The construction does not generically match a target NNGP and NTK simultaneously, so it does not imply equality of both the prior and gradient dynamics.

[Wang et al., ICLR 2026](https://arxiv.org/abs/2510.00504) use finite moment matching to compress permutation-invariant functions and, under analytic assumptions, approximate learning dynamics with polylogarithmic width. This is important prior art for moment-based compression. Matching a finite collection of symmetric moments is nevertheless distinct from the proposed, separately proved affine block transport plus finite-regulator error/resource certificate.

These works narrow the novelty claim. “Same GP,” “same NTK,” “moment-preserving compression,” and “fewer features for a symmetry” are all established ideas. The WZW-specific question is whether an explicit rank–level conformal-block compiler can independently establish one of these equalities on a nontrivial protected output while reducing the **total** cost of its finite NN–WZW realization. Abstract duality alone does not establish equality of the finite priors or kernels.

## 3. Exact statements about learning

### 3.1 Risk transfer on a protected task

Let $h_2$ be a predictor on the $SU(2)_3$ protected output, and define

```math
(\mathcal T h_2)(D_Xx)=U_xh_2(x).
```

If $D_X$ and $U_x$ satisfy Section 1.2 and the data law, action class, and loss are transported, then a change of variables gives

```math
R_3(\mathcal T h_2)=R_2(h_2).
```

Population risks are equal. Empirical risks are pointwise equal for a paired dataset obtained by transporting each sample; two independently drawn paired-domain datasets have equal empirical-risk **distributions**, not identical realized values. Bayes-risk equality additionally requires transported priors/action spaces. This is a coordinate/isomorphism statement, not a new sample-efficiency theorem. If $\|h_2-h_2^*\|_{L^2}=\epsilon$, then under squared loss to the conditional mean the transported squared-error excess is $\epsilon^2$ as well.

The missing ingredient is the actual $x$-dependent $U_x$ for the NN–WZW conformal blocks. A label transpose or modular branching matrix alone is insufficient.

### 3.2 Exact Bayesian posterior equivalence

Let architecture $a$ have parameter prior $\pi_a$ and a measurable protected output map $F_a:\Theta_a\to\mathcal H$ into a common function space, expressed in common duality coordinates. Suppose

```math
(F_2)_\#\pi_2=(F_3)_\#\pi_3=\mu
```

as full joint probability measures on protected functions, not merely as pointwise marginals. If the common likelihood $L(\mathcal D\mid f)$ depends only on $f$ and has finite nonzero evidence, then Bayes’ rule gives the same function posterior for either latent realization:

```math
\mu(df\mid\mathcal D)
=\frac{L(\mathcal D\mid f)\,\mu(df)}
{\int L(\mathcal D\mid g)\,\mu(dg)}.
```

Therefore the following are exactly equal for every paired dataset:

- marginal likelihood;
- posterior over the protected function;
- posterior predictive law under a common future-observation model;
- posterior mean and Bayes act under a transported decision loss.

Consequently, after averaging over the same prior-predictive data law, the Bayes risk and ideal Bayesian learning curve are equal as well.

This standard identity answers the narrowest version of the user’s question. If “same output statistics” means the same full positive function law, then ideal function-space learning is also the same. Parameter posteriors, approximate-inference mixing, and implementation cost can still differ. The theorem leaves only possible representational/computational differences; it does not guarantee that the smaller realization is cheaper. In statistical decision language this is an equivalence of experiments, closely related to Blackwell's comparison theory ([Blackwell, 1953](https://doi.org/10.1214/aoms/1177729032)); the WZW content would be the nontrivial construction of the sufficient protected output and its transport.

The hypotheses are demanding. Equality of a few correlators, a covariance, or an infinite-width limit is insufficient. Chiral CFT correlators are not automatically moments of a positive classical process. Architecture-dependent hyperpriors, penalties, or any noise/likelihood that fails to factor identically through $f$ also break the statement.

### 3.3 Identical protected kernels

For Gaussian processes or kernel ridge regression, the previous result becomes finite linear algebra. If

```math
K_3(Dx,Dx')=U_xK_2(x,x')U_{x'}^\dagger
```

for train–train and test–train probes, with transported labels/output metric and the same regularization, kernel-ridge predictions are transported exactly. Gaussian-process predictive covariances additionally require transported test–test kernels and the same likelihood/noise. A redundant 48-column factorization and an 18-column reference factorization can therefore give the same Gram matrix and predictor; no minimality claim is needed.

If the projected NTKs, initial predictions, labels, and losses intertwine **throughout the trajectories**, square-loss gradient-flow predictions agree in function space. Equality only at initialization is sufficient in an exactly linear model or a controlled lazy/infinite-width regime in which the kernel remains constant; it is not sufficient for general feature learning. Equality of the NNGP/prior kernel alone does not imply equality of the NTK.

### 3.4 Same output law does not determine gradient descent

For $s_m>0$, let

```math
f_m(x)=s_m\sum_{i=1}^{m}\theta_i\phi(x),
\qquad
\theta_i\stackrel{\rm iid}{\sim}
N\!\left(0,\frac{1}{m s_m^2}\right).
```

The exact Gaussian initialization law of $f_m$ is independent of $m$ and $s_m$, but the scalar NTK is

```math
\Theta_m(x,x')=m s_m^2\phi(x)\phi(x').
```

Choosing $s_m=1$, $m^{-1/2}$, or $m^{-1}$ makes the NTK scale as $m$, $1$, or $m^{-1}$ while leaving the output law unchanged. In continuous-time gradient flow this rescales the convergence time. With a fixed discrete learning rate, a sufficiently large NTK can instead make gradient descent unstable. This is the simplest no-go theorem for deducing optimization speed from level–rank output statistics. More generally, [Thomas, Dann, and Brunskill](https://proceedings.mlr.press/v80/thomas18a.html) emphasize that the same function class in different representations can produce different outcomes under the same parameter-space learning rule.

Natural-gradient or correctly transformed geometric flows remove some coordinate dependence, but finite updates and metric-reset conventions require care ([Kristiadi, Dangel, and Hennig, NeurIPS 2023](https://proceedings.neurips.cc/paper_files/paper/2023/hash/395371f778ebd4854b88521100af30ad-Abstract-Conference.html)). Level–rank duality presently supplies neither an invertible parameter reparameterization nor an equality of Fisher metrics.

### 3.5 Exact nuisance/leakage crossover

The cleanest conditional sample-efficiency benchmark is an oracle nested linear model. Training and test rows are iid standard Gaussian; the protected $x_s\in\mathbb R^p$ and unmatched $x_u\in\mathbb R^q$ blocks are independent and orthogonal in population. With fixed $\beta,\gamma$, no intercept, and unregularized OLS,

```math
y=x_s^\top\beta+\alpha x_u^\top\gamma+\varepsilon,
\qquad \varepsilon\sim N(0,\sigma^2).
```

let $A=\alpha^2\|\gamma\|^2$. For $n>p+q+1$, expectation over the training design, training noise, and a fresh test covariate gives the following error to the noiseless conditional mean. The full OLS learner has

```math
R_{\rm full}=\sigma^2\frac{p+q}{n-p-q-1}.
```

The protected learner treats the omitted component as noise while training and cannot predict it at test time:

```math
R_{\rm small}=A+(\sigma^2+A)\frac{p}{n-p-1}.
```

The inequality simplifies exactly to

```math
\boxed{R_{\rm small}<R_{\rm full}
\quad\Longleftrightarrow\quad
A<\frac{\sigma^2q}{n-p-q-1}.}
```

In the amplitude-only bookkeeping $p=3w,q=5w$. At exact compatibility $A=0$, the smaller learner has strictly less estimation variance when $\sigma>0$ and $q>0$. As unmatched label energy grows, its omission bias wins and the larger model becomes necessary. Including fresh test noise adds the same $\sigma^2$ to both risks and does not change the comparison.

This theorem is generic statistics. A WZW contribution would be the non-generic proof that $A=0$, or a computable small $A$, for a declared protected block. The actual physical $SU(3)$ feature space has not been proved to split into nested $SU(2)$ coordinates plus five nuisance streams; that nesting is an oracle used only for the controlled experiment below.

### 3.6 The finite-feature criterion that field counting misses

Suppose architecture $A$ uses $m_A$ coefficient streams and $D_A$ atoms per stream, every coefficient has equal cost, and its total amplitude budget is $P=m_AD_A$. Define $V_A$ to be the **whole-architecture** width-normalized variance constant, including every within- and cross-stream covariance. If a protected empirical kernel is unbiased and has the $1/D_A$ variance law

```math
\operatorname{Var}(\widehat K_A)=\frac{V_A}{D_A},
```

then at fixed $P$

```math
\operatorname{RMS}(\widehat K_A-K)=\sqrt{\frac{m_AV_A}{P}}.
```

Under exactly these assumptions, an $SU(2)$-sized implementation has smaller RMS error at fixed amplitude budget precisely when

```math
\boxed{3V_2<8V_3.}
```

After a transported observable has been constructed, level–rank duality may identify a common continuum target $K$; it does not determine either finite-feature mean/kernel or the constants $V_2,V_3$. Computing those quantities for the actual paired screened blocks is a concrete WZW-specific research target. Assuming unbiased estimators and $V_2=V_3$ gives the often-quoted proxy improvement $\sqrt{3/8}\simeq0.612$, but that is a hypothesis, not a theorem. Bias, unequal per-atom or contour cost, correlations not absorbed into $V_A$, or variance scaling other than $1/D_A$ all alter this preliminary accounting identity.

More generally, for a linearized protected observable $O=\sum_a c_a\mu_a$, independent stream variances $v_a/D_a$, atom costs $q_a$, and budget $\sum_aq_aD_a=P$, the optimal allocation is

```math
D_a=\frac{P|c_a|\sqrt{v_a/q_a}}
{\sum_b|c_b|\sqrt{v_bq_b}},
```

with minimum variance

```math
\operatorname{Var}_{\min}(\widehat O)
=\frac{\left(\sum_a|c_a|\sqrt{v_aq_a}\right)^2}{P}.
```

For nonlinear Wakimoto composites this is only the delta-method leading term; covariances, screening integrals, and BRST constraints must be included.

## 4. Numerical strategy and safeguards

### 4.1 Questions tested

The numerical suite was designed to separate six statements that are easy to conflate:

1. **Function-space equivalence:** do identical protected kernels or priors give identical learning?
2. **Nuisance removal:** does excluding unmatched directions help in finite noisy data?
3. **Duality leakage:** when does signal outside the protected sector reverse that benefit?
4. **Optimization geometry:** do identical initialization statistics determine gradient-descent speed?
5. **Resource fairness:** is a three-versus-eight stream advantage still present at fixed total atom budget?
6. **Physical realizability:** which of the foregoing tests is already an NN–WZW statement, and which assumes the still-missing level–rank compiler?

The finite-feature controls use the repository's annular radial density

```math
p_\epsilon(k)\propto \frac{e^{-\epsilon k}}{k},
\qquad k\in[0.05,12],\qquad \epsilon=0.35,
```

with random angle and phase. A scalar feature is $\sqrt2\cos(2k\,x\!\cdot\!\widehat n+b)$. Independent scalar columns are assigned the Wakimoto-inspired amplitude-slot labels $3D$ for $SU(2)$ and $8D$ for $SU(3)$. They reproduce the one-column annular law and amplitude count, but not the physical $2D/5D$ shared atom-family structure or beta–gamma covariances. The controls deliberately do **not** pretend to reproduce nonlinear current composites, screening contours, or the missing $SU(3)_2$ realization.

For the main oracle experiment, the first $3D$ columns of an $8D$ design are declared protected and the remaining $5D$ columns unmatched. This is an optimistic tangent-space model of a future intertwiner, not a consequence of level–rank duality. We use it because it makes every causal statement testable: the large learner can be left unconstrained, or projected onto exactly the same columns as the small learner.

### 4.2 Statistical protocol

The main learning curves use $D=6$, hence 18 versus 48 scalar coefficients, and 48 paired random seeds. Worldsheet points are iid uniform on $[-1,1]^2$. Standard-Gaussian teacher coefficients are normalized, and 4,096 independent calibration points set the protected target to unit calibration standard deviation. Gaussian label noise has standard deviation $0.25$. Ridge regularization is selected separately for each model on 512 validation points over $\{0\}\cup\operatorname{logspace}(-6,0.5,15)$; neither side is forced to use the other's hyperparameter. Test error is measured against the noiseless protected target on 2,048 new points. Tables quote mean $\pm1$ standard error; plotted bands show $\pm2$ standard errors across paired seeds.

The leakage sweep uses 64 paired seeds, $n=128$, and noise $\sigma=0.15$. On 4,096 calibration points the unmatched response is centered, ridge-projected out of the 18-column protected span with penalty $10^{-10}$, and normalized. The target is $(s+\alpha u)/\sqrt{1+\alpha^2}$; the same label-noise draw is reused across $\alpha$ within each paired seed. A separate 24-seed sweep over $n\in\{32,64,128,256\}$ and noise $\sigma\in\{0,0.1,0.25,0.5\}$ checks that the result is not an interpolation artifact. [`data/level_rank_learning/results.json`](data/level_rank_learning/results.json) stores aggregated paired-seed means/standard errors, median selected ridges, effective-dimension summaries, and exact controls; the deterministic source code records the seed schedule but the JSON does not retain individual seed records.

### 4.3 Independent checks

The project used three independent lines of review—ML literature, WZW representation theory, and experiment design—and then cross-checked claims between them. The following controls are built into the code:

- an exact redundant-feature construction with the same Gram matrix;
- an oracle-projected large learner that must reproduce the small learner pointwise;
- independently tuned regularization;
- an unmatched-sector leakage control;
- a fixed-total scalar-column relabelling null control;
- a noiseless limit;
- analytic OLS, Bayesian, and kernel identities checked against numerics;
- regression tests for the implemented matrix, quadrature, counting, and analytic identities; and
- a scope warning in both the source and JSON output forbidding interpretation as a physical two-sided $SU(2)_3/SU(3)_2$ simulation.

The calculations are closed-form linear algebra or small Monte Carlo ensembles. A CUDA GPU was available and verified, but using it would not improve either precision or runtime, so the final reproducible suite runs on CPU.

## 5. Results

### 5.1 Same protected kernel: exact equality, not a statistical advantage

As a generic finite-matrix control, independent of the annular RFF construction, we generated an iid standard-normal 18-column reference matrix $\Phi$ and a redundant 48-column factorization $\widetilde\Phi$ with

```math
\widetilde\Phi\widetilde\Phi^\top
=\Phi\Phi^\top.
```

The maximum Gram residual was $1.42\times10^{-14}$. Kernel-ridge predictions agreed to $6.47\times10^{-15}$. For a Gaussian-process likelihood, posterior means agreed to $1.61\times10^{-13}$, posterior covariances to $2.84\times10^{-14}$, and log marginal likelihoods to $1.79\times10^{-12}$.

This is the finite-dimensional version of the Bayesian theorem. Once both learners are genuinely restricted to the same protected function geometry, the compact factorization is not more sample-efficient; it gives the **same** predictor with fewer latent coordinates. This is a generic null control, not evidence that either physical NN–WZW side has this factorization.

### 5.2 An exact positive WZW learning example: aggregate stress

There is one honest positive probability law that can already be used without inventing an $SU(3)_2$ feature map. For the Gaussian light-ray smearing

```math
f_\tau(u)=\frac{e^{-(u/\tau)^2}}{\tau\sqrt\pi}
```

of a self-adjoint chiral stress tensor, Fewster and Hollands showed that the vacuum measurement law is shifted Gamma, with shape $c/24$, rate $\pi\tau^2$, and lower endpoint $-c/(24\pi\tau^2)$ ([Fewster and Hollands, 2019](https://doi.org/10.1007/s11005-018-1124-6)). At $\tau=1$ its moment-generating function is

```math
M_c(s)=
\left[
\frac{e^{-s/\pi}}{1-s/\pi}
\right]^{c/24},\qquad s<\pi.
```

Because the exponent is additive in $c$,

```math
M_{c_2+c_3}(s)=M_{c_2}(s)M_{c_3}(s).
```

For the conformal embedding,

```math
c[SU(2)_3]+c[SU(3)_2]=\frac95+\frac{16}{5}=5=c[SU(6)_1].
```

In the product vacuum the child factors commute and are independent, and the same smearing is used on both. Thus the sum of child stress measurements has exactly the same law as the parent stress measurement. At $\tau=1$ we conditioned on three conditionally independent sensor readings $(-0.02,0.08,0.12)$ of **one common latent stress draw**, each with Gaussian noise $\sigma=0.15$. The common-likelihood-prefactor-stripped evidence, posterior mean, and posterior variance residuals were $2.77\times10^{-11}$, $6.31\times10^{-11}$, and $1.40\times10^{-11}$; analytically they are identical.

At common formal Wakimoto width, the child product has $11w$ amplitude streams and direct $SU(6)_1$ has $35w$, a saving of $24w$. This is a genuine WZW/CFT measurement-law equality and an exact Bayesian control. It is **not yet** an NN–WZW architecture substitution, because no equality of the two sampled finite-feature estimator laws has been proved. Its limitations are equally important:

- it compares the **child product** with the parent, not $SU(2)_3$ with $SU(3)_2$;
- it preserves one aggregate Virasoro observable, not the full current algebra;
- the stress law follows from central-charge additivity and is not unique to level–rank duality; and
- it is an exact CFT measurement-law identity, not an equality of sampled finite-RFF estimator laws.

A direct shifted-Gamma sampler is also a cheaper baseline than either Wakimoto inventory for this one-dimensional statistic. The example validates the probabilistic and Bayesian logic, not a competitive implementation claim.

It is therefore an exact positive-law sanity control for the proposed learning logic, but not an end-to-end NN–WZW implementation or the final publishable result.

### 5.3 Protected learner versus an unconstrained larger learner

The first panel below compares the 18-parameter protected oracle with the 48-parameter unconstrained oracle on a target supported entirely on the declared protected columns. The 48-parameter model is given its own validation-selected ridge penalty.

![Oracle protected learning curves and duality-leakage crossover](figures/level_rank_learning/oracle_learning_and_mismatch.png)

| training samples $n$ | protected 18-param MSE | unconstrained 48-param MSE | protected $d_{\rm eff}$ | unconstrained $d_{\rm eff}$ |
|---:|---:|---:|---:|---:|
| 24 | $0.02249\pm0.00181$ | $0.05518\pm0.00557$ | $7.97$ | $11.71$ |
| 64 | $0.00930\pm0.00084$ | $0.01704\pm0.00141$ | $8.66$ | $14.14$ |
| 128 | $0.004386\pm0.000308$ | $0.007923\pm0.000452$ | $9.14$ | $15.19$ |
| 256 | $0.002274\pm0.000180$ | $0.003798\pm0.000232$ | $9.59$ | $15.81$ |

The protected model first reaches mean test MSE below $10^{-2}$ at the tested grid point $n=64$; the unconstrained model first does so at the tested point $n=96$. At $n=128$ the paired MSE gap is $0.00354\pm0.00042$. The oracle-projected large model agrees exactly with the small model, so the effect is not caused by the nominal architecture label. It is caused by allowing the larger fit to spend effective degrees of freedom on nuisance features.

This result supports a conditional answer: if level–rank duality supplies a correct task projector, enforcing it can improve finite-sample estimation relative to an unconstrained learner. The gain belongs to the restriction, not to the label $SU(2)$: the physical $SU(3)$ learner could use the same protected projector, in which case this statistical gap disappears. The experiment also does not show that the physical $SU(2)$ construction is nested inside the physical $SU(3)$ construction.

### 5.4 Noise and sample size: where the gain comes from

![Noise and sample-size sweep for the oracle protected learner](figures/level_rank_learning/protected_noise_sample_sweep.png)

In the noiseless, well-specified regime both models become effectively exact once the data identify the target. At $n=128$, their MSEs are approximately $2.2\times10^{-18}$ and $4.3\times10^{-11}$, the latter being a numerical-conditioning residue rather than a meaningful generalization gap. The noiseless error bands are roundoff-dominated and clipped at $10^{-20}$ for log plotting. With noise $\sigma=0.1$, the errors become $0.000788\pm0.000078$ and $0.001321\pm0.000084$; at $\sigma=0.5$ they are $0.01542\pm0.00213$ and $0.02505\pm0.00188$.

The pattern is consistent with nuisance-variance reduction in finite noisy identification, not better approximation of a protected target. It is not a quantitative test of the OLS formula: these designs are correlated cosine features fitted with validation-selected ridge, whereas Section 3.5 assumes iid Gaussian design and unregularized OLS.

### 5.5 Duality leakage creates a measurable crossover

At mismatch amplitude $\alpha=0$, the small and large MSEs at $n=128$ are

```math
0.001829\pm0.000106,
\qquad
0.003276\pm0.000173.
```

At $\alpha=0.03$ the larger-minus-smaller paired gap remains positive,

```math
0.000630\pm0.000127,
```

whereas at $\alpha=0.05$ it is negative,

```math
-0.000864\pm0.000151.
```

The mean difference changes sign between $0.03$ and $0.04$, with a statistically clear reversal by $0.05$. The figure shades the conservative interval $0.03$–$0.05$, from the last clear small-model win to the first clear large-model win; it is wider than the raw mean sign-change bracket. This is a qualitative analogue, not a numerical validation, of the exact OLS threshold in Section 3.5. In a real application, a held-out estimate of unmatched-sector energy should therefore be part of model selection; “approximately dual” is not automatically close enough.

### 5.6 Fixed total budget: a null result

We took one dictionary of 96 scalarized coefficient columns and relabelled it as $3\times32$ or $8\times12$. The feature matrices and ridge predictions agreed pathwise, with residual exactly zero. This tautological regrouping does not reproduce physical beta–gamma shared atom families; it only shows that a count label is not a statistical advantage when an unrestricted scalar readout receives the literally identical dictionary.

At equal per-stream width, the $SU(2)$ bookkeeping is smaller. At equal total scalar amplitude budget, the surrogate gives it more columns per labelled stream. Whether a physical realization improves approximation depends on its bias, full covariance, and screening costs, not the labels. This is why the conditional $3V_2<8V_3$ calculation is only a first target beyond the bare ratio $3/8$.

### 5.7 Output statistics do not determine training dynamics

![Identical output law with different parameterization-dependent gradient dynamics](figures/level_rank_learning/parameterization_dynamics.png)

The analytic families in Section 3.4 have the same Gaussian initialization law, while their NTKs scale as $m$, $1$, or $1/m$. The plotted recursions themselves all start deterministically at $f=0$; they visualize the resulting kernel-gradient time constants rather than sampling that common prior. When work is measured by the crude proxy “steps times number of parameters,” conclusions change again. The analytic recursion illustrates the no-go: no statement about vanilla gradient-descent speed follows from output-law equality unless level–rank duality is supplemented by an NTK, Fisher, learning-rate, or optimizer intertwiner.

## 6. Complete idea ledger

The following table records every serious route considered, what was attempted, and its disposition.

| idea | what was attempted | result | status |
|---|---|---|---|
| Replace raw $SU(3)_2$ by raw $SU(2)_3$ | Compare field counts and invoke “same physics” | False globally: central charges, current algebras, primaries, and local weights differ | rejected |
| Replace a declared Fibonacci sector | Identify $\ell=2\leftrightarrow(1,1)$ and reversed braiding | Abstract projective block pairing is known; explicit screened/loss-isometric statistical transport is missing | strongest target |
| Exact Bayesian equivalence | Apply Bayes' rule to a common protected pushforward prior | Standard identity; equal ideal function learning, with implementation cost undetermined | conditional sanity theorem |
| Exact kernel/KRR equivalence | Factor one generic Gram matrix with 18 and 48 coordinates | Generic linear-algebra control; no physical NN–WZW factorization established | exact null control |
| Fewer parameters universally improve SGD | Hold output law fixed and vary parameter scaling | NTK and time scale vary arbitrarily | falsified |
| Protected versus nuisance directions | Oracle-nest $3D$ scalar columns inside $8D$ and fit noisy data | Classical nuisance-removal baseline; no physical nesting established | works conditionally |
| Approximate duality | Add unmatched target signal | Bias–variance crossover near $\alpha\simeq0.04$ | works; mandatory negative control |
| Fixed total atom budget | Relabel one identical 96-column dictionary as three or eight streams | Identical predictions by construction; says nothing about nonlinear physical fields | tautological null |
| Equal width per field | Give every stream $D$ atoms | $3D$ uses fewer amplitudes than $8D$, but comparison changes total budget | bookkeeping only |
| Finite-feature efficiency | Derive conditional equal-cost, unbiased $1/D$ accounting | Criterion $3V_2<8V_3$; structured-RF prior art exists and physical $V_a$ is unknown | promising input to cost theorem |
| Optimal feature allocation | Minimize linearized estimator variance at fixed cost | Closed-form allocation obtained | works; needs physical inputs |
| Natural gradient | Ask whether coordinate-invariant dynamics removes the NTK ambiguity | Conceptually possible; no parameter diffeomorphism or Fisher intertwiner is known | deferred |
| Cross-domain pooling | Transport independent samples from both dual domains to one canonical learner | Risk transfer and variance gain are standard once $U_x$ is known; duplicating samples gives no gain | promising after $U_x$ |
| Braid-word learning | Use only Fibonacci $F,R$ data | Valid duality control, but direct $2\times2$ Fibonacci matrices are a much cheaper exact baseline | rejected as headline |
| Naive finite-representation KZ solver | Use ordinary spin-one/$SU(3)$-adjoint invariant tensors | Classical invariant spaces include non-integrable channels; would not produce the two-dimensional Fibonacci block without null/BRST projection | unsafe |
| Reuse existing screened block | Treat the repository's Pochhammer benchmark as the paired $SU(2)$ side | It uses four $j=1/2$ insertions, not the matched $j=1$ object | rejected for dual test |
| Aggregate Virasoro stress | Use $c_2+c_3=c_6$ and the positive smeared-stress law | Exact CFT-law/Bayesian control; $11w/35w$ are unimplemented formal inventories | works, but not NN–WZW compression |
| End-to-end Wakimoto training | Train Gaussian amplitudes/frequencies directly | Generic updates leave the WZW vacuum and destroy the certificate | deferred pending Ward/KZ constraints |
| Same projected NTK | Compare lazy dynamics after protected projection | Equality would imply equal trajectories; actual two-sided projected NTKs are absent | high-priority measurement |
| Two-sided screened blocks and strange duality | Specialize the known parent pairing to two finite NN–WZW estimators | Abstract pairing is prior art; explicit regulator-compatible realization and cost/error theorem are absent | candidate publishable target |

## 7. Iterating on the future directions

### 7.1 Why the obvious shortcuts fail

The first follow-up was to ask whether the existing code already contained enough to compare training. It does not. The local $SU(2)$ Ward calculation uses the correct matched $j=1$ object but has no integrated contour block. The global screened calculation has a contour but uses $j=1/2$. All $SU(3)$ entries are exact representation-theoretic metadata rather than sampleable non-Cartan currents or screened primaries.

A naive four-point KZ implementation is not a safe shortcut. Four classical spin-one representations of $SU(2)$ contain a three-dimensional singlet space, while the integrable Fibonacci fusion problem at level three has only two admissible channels. The unwanted channel is removed by the correct affine integrable/null-state quotient; Felder-BRST screening is the intended Wakimoto route. The $SU(3)$ adjoint side has analogous and more severe multiplicities. Solving an unprojected finite-dimensional KZ system would yield a convincing-looking but wrong comparison.

A braid-only task is also insufficient as the main result. Once the category has been reduced to Fibonacci $F$ and $R$ matrices, the direct categorical representation uses essentially no trainable Wakimoto fields and dominates both proposed networks as a baseline. The task must retain nontrivial worldsheet dependence—screened blocks, KZ transport, or local operator data—while remaining inside the paired sector.

### 7.2 The constructive route: conformal-block strange duality

Rank–level strange duality gives the authentic block-level object, and its **abstract existence is prior art**. For four marked points, take the affine Young diagram $Y=(4,2)$ at every insertion. Its finite labels are $\pi(Y)=\ell=2$ and $\pi({}^tY)=(1,1)$, while the parent label is zero and the paired conformal grades add to one. The conformal embedding induces a nondegenerate projectively flat pairing ([Nakanishi and Tsuchiya](https://doi.org/10.1007/BF02101097); [Pauly](https://arxiv.org/abs/1204.1186))

```math
\mathcal P_x:
\mathcal V^{SU(2)_3}_{(2,2,2,2)}(x)
\otimes
\mathcal V^{SU(3)_2}_{((1,1),(1,1),(1,1),(1,1))}(x)
\longrightarrow
\mathcal L^{SU(6)_1}_{(0,0,0,0)}(x),
```

up to the usual conformal-block/covacua dual convention. The parent block $\mathcal L_6$ is a line. Equivalently,

```math
\mathcal V_2\simeq \mathcal V_3^\vee\otimes\mathcal L_6
```

projectively. The missing object is not this theorem; it is an explicit coordinate/screening realization of $\mathcal P_x$ in both finite NN–WZW constructions. A parent-line trivialization plus a Hermitian/Riesz identification can turn the pairing into an anti-linear coordinate map, but nondegeneracy alone does not make that map isometric for native metrics. Loss preservation must be proved or imposed by a transported metric.

This is not a constant label transpose. Because $h_{2}=2/5$ and $h_{(1,1)}=3/5$, local-coordinate factors and the parent section matter. Reverse braiding is encoded by the dual/inverse monodromy in the pairing; any explicit orientation reversal or complex conjugation used for a real statistical output is additional observation-layer data. A valid implementation must reproduce the paired monodromy, not merely the fusion dimension.

### 7.3 What was gained by pushing the question further

The attempted shortcuts produced four concrete advances:

1. **A precise logical endpoint:** the standard pushforward-Bayes identity says that a common protected function prior plus common likelihood gives identical datasetwise function posteriors and averaged Bayesian learning curves.
2. **A falsifiable finite-feature endpoint:** common mean is insufficient; actual efficiency is governed by $3V_2$ versus $8V_3$ and by screening cost.
3. **A robustness endpoint:** duality leakage has a measurable bias–variance threshold rather than an all-or-nothing slogan.
4. **A physical construction target:** the missing object is now identified as the explicit regulator-compatible realization of the known projective pairing in two screened NN–WZW estimators—not a map between bare Wakimoto coefficient lists.

These points turn a vague parameter-count intuition into a sequence of mathematical and numerical pass/fail tests.

## 8. The credible publishable target, in concrete terms

### 8.1 Proposed scientific claim

A defensible paper would not claim that level–rank duality makes every smaller-rank network learn faster or that it has discovered the abstract block duality. It would establish a **regulator-compatible observable-preserving NN–WZW substitution theorem and implementation** for one nontrivial affine-chiral learning task:

> Specialize the known $SU(6)_1$ projective block pairing to explicit, independently normalized finite screened $SU(2)_3$ spin-one and $SU(3)_2$ adjoint NN–WZW estimators; prove a common continuum target and a compatible real observation/loss model; derive finite-regulator bias, variance, and compute bounds; and determine whether either realization has lower total cost at fixed protected error. If the data-generating law is transported exactly, duality contributes zero **structural** transfer bias; finite-feature, calibration, and optimization errors remain.

The phrase “same physics” is thereby replaced by the typed maps

```math
\Theta_{2,D}\xrightarrow{F_{2,D}}\mathcal V_2
\xrightarrow{\widetilde{\mathcal P}_x}
\mathcal V_3^\vee\otimes\mathcal L_6,
\qquad
\Theta_{3,D}\xrightarrow{F_{3,D}}\mathcal V_3,
```

followed by declared real observation maps—including any chosen domain/orientation transport—from the block data into a common statistical output space $\mathcal Y$. The projective pairing is certified by the $SU(6)_1$ conformal embedding together with the Nakanishi–Tsuchiya/Pauly rank–level theorem; the map into $\mathcal Y$, its positive law, and its loss are not. Nothing need lift to a map between the two parameter spaces.

### 8.2 Why this is more than a known symmetry-learning result

Invariant and equivariant ML already shows that a correct projector can reduce sample complexity or variance. Representation-theoretic tensor networks already compile Clebsch–Gordan and fusion contractions. Gram-matrix dualities and kernel primal/dual evaluation are also classical. Those ingredients are baselines, not novelty.

On the physics side, Nakanishi–Tsuchiya and Pauly already establish the relevant abstract rank–level block pairing, while Mahanta–Maharana relate worldsheet-dependent modular-average contributions and OPE data for another class of dual WZW correlators. The proposed novelty is therefore not “level–rank acts on conformal blocks.” It is a finite screened NN–WZW realization with an independently normalized statistical observation map and a nonasymptotic resource/error theorem.

The potentially original target is their affine-chiral combination:

- the equivalence is between protected sectors of two **different affine algebras**, rather than invariance under one group action;
- beyond the known block-space/monodromy pairing, the construction would separately certify the transported observables, normalizations, real statistical law, and loss used by the task;
- the dual/inverse monodromy, projective connection, and correct integrable/null-state quotient are indispensable; any explicit orientation/conjugation used by the real observation model must be recorded separately, and screenings with Felder/BRST methods are the intended Wakimoto route rather than the only possible mathematical construction;
- the compiler must account for extension/intertwiner cost rather than counting only free fields; and
- the learning consequence is tested on local/worldsheet-dependent conformal blocks, not on category labels alone.

Categorical or strange duality by itself does **not** identify positive quantum states, OPE normalizations, NN pushforward priors, kernels, likelihoods, or losses. Those are additional deliverables, not consequences that may be assumed. In a bounded primary-source search we found no work combining WZW level–rank duality with a two-sided finite NN–WZW/RFF learner, an explicit protected block transport, and a learning/resource theorem. This should be phrased as “we found no primary source,” not as a proof that none exists.

### 8.3 Minimal mathematical deliverables

The following are the minimum ingredients for a theorem rather than an analogy.

**A. Two physical feature maps.** Construct regulated finite-feature maps

```math
F_{2,D}:\Theta_{2,D}\to\mathcal V_2,
\qquad
F_{3,D}:\Theta_{3,D}\to\mathcal V_3
```

for four $j=1$ and four adjoint insertions respectively. In the intended Wakimoto route, both must include the necessary screening contours and a correct Felder/BRST realization of the affine integrable/null-state quotient; another construction is acceptable only if it enforces the same quotient. The existing four-$j=1/2$ block cannot substitute for $F_{2,D}$.

**B. The protected transport.** Compute the known projective pairing explicitly in the chosen screened coordinates and construct

```math
\widetilde{\mathcal P}_x:
\mathcal V_2(x)\to
\mathcal V_3^\vee(x)\otimes\mathcal L_6(x).
```

Include parent-line trivialization, gauge, local-coordinate, normalization, and metric conventions, and state separately how any observation-layer orientation/conjugation acts. Verify the projective connection relation numerically or symbolically:

```math
\nabla^{\rm Hom}\widetilde{\mathcal P}
=\nabla_3^\vee\widetilde{\mathcal P}
-\widetilde{\mathcal P}\nabla_2
=\omega\,\widetilde{\mathcal P}
```

for a scalar one-form $\omega$. Equivalently, after gauge fixing, transported KZ parallel transport and braid generators must agree.

**C. A transported-observable certificate.** Demonstrate more than one fitted four-point curve. At minimum verify:

- the paired local-coordinate covariance, including the unequal conformal weights and grade-one parent factor;
- the parent-predicted relation between three-point/OPE normalizations in the paired channel;
- Ward identities and KZ residuals at held-out points;
- both independent four-point blocks;
- crossing/fusion transport; and
- reversed braid/monodromy matrices.

The tests must be held out from any common calibration constant. These checks are strong evidence, but they do not by themselves prove equality of all correlators or of a state. Such an upgrade requires a separate reconstruction argument showing that the tested generators, OPE coefficients, vacuum/state, locality/associativity data, and affine quotient generate the declared sector.

**D. A positive learning object.** Choose either a real observable derived from the blocks, a vector of real and imaginary block coordinates with a declared noise model, or a genuine positive measurement law. Holomorphic correlators alone are not classical probabilities. This choice is required before “posterior,” “data distribution,” or “test error” has a literal meaning.

### 8.4 Minimal ML deliverables

Once A–D exist, four complementary experiments answer different notions of learning.

1. **Function-prior/Bayesian test.** Derive, or estimate with a declared discrepancy and confidence bound, the protected pushforward priors. Finite-regulator equality is **not** predicted by abstract duality. Exact posterior equality may be claimed only if prior equality is derived; otherwise use approximate-posterior stability bounds. Lower cost per posterior sample is a separate empirical question.
2. **Kernel/effective-dimension test.** Compute $K_2$, transported $K_3$, their spectra, ridge effective dimensions, and kernel-ridge learning curves. If the kernels agree exactly, learning is identical. If only their CFT limits agree, quantify finite-$D$ convergence.
3. **Finite-feature efficiency test.** Estimate $V_2,V_3$ and the full covariance of the screened estimator, then test $3V_2<8V_3$ at fixed amplitude budget. Report error versus wall time, memory, and random draws, not only versus nominal width.
4. **Optimization test.** Compute projected NTKs/Fisher spectra for a declared trainable subset. Train with standard gradient descent and a geometry-aware control. Any speed difference must be explained by these spectra, not attributed directly to duality.

A fifth experiment should deliberately violate compatibility by adding an unmatched $SU(3)$ observable. The predicted result is the leakage crossover found in Section 5.5. This makes the claim falsifiable and identifies when the compressed learner should not be used.

### 8.5 The flagship learning experiment

A particularly clean design is cross-domain zero-shot transfer.

1. Generate or measure independent protected $SU(2)_3$ and $SU(3)_2$ examples at worldsheet configurations $x$ under matched transported design and noise laws.
2. Use the gauge-fixed parent pairing and declared real observation maps to express both in a common statistical output space.
3. Fit one $SU(2)$ NN–WZW block learner using frozen screened features and a learned readout.
4. Decode predictions back to the $SU(3)$ observable coordinates with the same pairing/trivialization.
5. Compare against a directly trained $SU(3)$ NN–WZW learner at matched error, matched amplitude budget, and matched wall-clock budget.

If the truth and likelihood are exactly related by the observation transport, the abstract duality contributes zero structural bias. Finite-$D$ approximation, gauge/calibration, and optimization bias remain. Pooling helps only for genuinely independent observations from the same transported conditional law; duplicating or deterministically translating one observation adds no information. The strongest empirical outcome would be that the $SU(2)$ implementation reaches the same transported posterior or test error with fewer random atoms/FLOPs even after including the cost of evaluating the pairing and screenings.

### 8.6 Resource accounting and the extension debt

The resource object must be a vector, not a single parameter count:

```math
\mathcal R=
(P_{\rm train},P_{\rm frozen},N_{\rm random},
\text{FLOPs},\text{memory},N_{\rm contours},
\text{intertwiner storage},\text{calibration error}).
```

The bare $3w$ versus $8w$ amplitude count omits nonlinear composites and screening evaluation. It also omits the cost of constructing the parent extension. In the child-product/parent embedding, the count difference $35-11=24$ numerically equals $\dim(\mathbf3,\mathbf8)$. This is a dimension identity, not a canonical bijection between Wakimoto amplitude slots and complement currents. If every missing parent current is restored as an independent primitive channel, the saving disappears. Composite or screened realizations may trade latent channels for evaluation cost instead, which is precisely why the full resource vector is needed.

Direct baselines must include:

- the native $SU(3)_2$ Wakimoto realization;
- the transported $SU(2)_3$ realization;
- the $SU(6)_1$ parent realization;
- direct free-fermion or lattice-boson realizations where applicable;
- a deterministic two-channel KZ/conformal-block solver with full worldsheet dependence; and
- standard invariant/equivariant or tensor-product feature maps.

The deterministic block solver may dominate even for worldsheet-dependent data once the correct quotient is known. Any efficiency claim must therefore either beat it, target an amortized/data-driven regime where repeated inference changes the comparison, or be explicitly scoped to the class of NN–WZW factorizations.

### 8.7 What outcomes would be publishable?

There are three worthwhile outcomes.

**Positive resource theorem.** After all costs are counted, the transported $SU(2)$ learner Pareto-dominates the alternative—no resource component is worse and at least one is strictly better—or minimizes a declared scalar cost such as wall time subject to fixed error and memory, over a stated regime. The paper would combine the conditional zero-structural-bias certificate with nonasymptotic bounds on $V_2,V_3$ and an end-to-end learning curve.

**Trade-off theorem.** The lower-rank side saves trainable/random-feature resources but pays a quantified screening or intertwiner cost. A phase diagram identifies which factorization is optimal as data size, regulator, accuracy, and hardware costs vary.

**No-free-lunch result.** OPE closure or extension debt forces the total resource cost to match or exceed the larger-rank realization. This would still be a valuable negative result: it would explain why categorical duality does not translate into architectural learning compression despite the free-field count.

Stress-only equality, a common fusion table, or the present oracle nesting is not enough for a full paper by itself. A credible hep-th computational paper requires at least one non-Virasoro, worldsheet-dependent protected sector and a two-sided implementation. A stronger ML-theory paper should formulate a reusable or family-level $SU(N)_K\leftrightarrow SU(K)_N$ cost/error theorem; one two-dimensional block case is otherwise likely a case study.

### 8.8 Executable work plan and stopping criteria

The next program should proceed in dependency order.

1. **Matched $SU(2)$ block:** extend the current screened construction from four $j=1/2$ insertions to the integrable two-channel four-$j=1$ block; verify null projection, KZ, crossing, and braid data.
2. **Dynamical $SU(3)_2$ side:** implement non-Cartan Wakimoto currents, adjoint vertex operators, screenings, and the required BRST/Felder quotient; test local Ward identities before any learning experiment.
3. **Parent pairing:** specialize and compute the known $SU(6)_1$ projective pairing in the chosen screened coordinates, fix its parent-line/projective gauge on a simply connected patch, and validate on held-out monodromies.
4. **Protected feature statistics:** compute means, covariance kernels, fourth-moment constants, and cross-probe covariance for both finite-$D$ estimators.
5. **Learning suite:** run Bayesian/GP, KRR, finite-RFF, zero-shot pooling, projected-NTK, and leakage experiments using the harness developed here.
6. **Resource audit:** benchmark memory, random draws, contour quadrature, FLOPs, and wall time against all direct baselines.

Stop and report a negative result if any of the following occurs:

- no common real statistical observation and likelihood compatible with the projective transport can be defined for the proposed dataset;
- the implemented two-sided block map fails held-out KZ/monodromy tests (an implementation failure, not a refutation of the abstract theorem);
- finite-feature variance or screening cost eliminates the $3/8$ amplitude advantage throughout the relevant accuracy range; or
- a simpler deterministic/categorical baseline dominates while retaining every declared observable.

These stopping criteria prevent the project from redefining “compression” after seeing the result.

## 9. Answer to the main question

**Does level–rank duality tell us anything about learning for NN–WZW networks? Yes, but its direct content is an abstract protected block pairing. Once a compatible observation law and finite realization are proved, that pairing can certify task equivalence and zero structural bias—not generic learning acceleration.**

Concretely:

1. If two NN–WZW constructions have the same protected function prior and the data see only that sector, their ideal Bayesian function-space learning is exactly identical. Any possible advantage is computational, and lower execution cost must be established using the full resource comparison.
2. If both produce the same protected kernel, KRR/GP predictions and learning curves are identical. Reducing redundant coordinates does not change statistical information.
3. If both finite models realize the same protected hypothesis class while the larger model is allowed unmatched nuisance directions, the smaller model can learn from fewer noisy samples. The completed block/observation certificate supplies zero structural bias in the protected task; finite-feature bias remains to be bounded. The resulting gain is ordinary variance reduction, is equally available to a correctly projected $SU(3)$ learner, and vanishes when both sides use the same protected class.
4. If labels leak outside the protected sector, the smaller model becomes biased and eventually loses. The exact linear threshold and the numerical crossover make this testable.
5. Equality of output statistics does not determine vanilla-GD behavior. NTK/Fisher geometry and normalization must be studied separately.
6. The bare $3w$ versus $8w$ count is not sufficient. At fixed feature budget, the decisive quantities are estimator variance, kernel spectrum, screening cost, and the intertwiner/extension debt.

We therefore succeeded in answering the logical ML question, proving the relevant conditional statements, and constructing controlled numerical evidence. We did **not** yet prove that $SU(2)_3$ Wakimoto features physically replace $SU(3)_2$ Wakimoto features in training. The main hurdle—and credible publication route—is an explicit finite-regulator two-sided realization of the **known abstract pairing**, followed by a positive observation model and a nonasymptotic resource theorem or extension-debt lower bound.

## 10. Reproducibility

Run the complete learning analysis with:

```powershell
.venv\Scripts\python.exe nn_wzw_level_rank_learning.py --quiet
```

Run the learning and earlier compression test suites with:

```powershell
.venv\Scripts\python.exe -m unittest -v test_nn_wzw_level_rank_learning.py test_nn_wzw_ml_compression.py
```

The analysis script writes:

- [`data/level_rank_learning/results.json`](data/level_rank_learning/results.json): assumptions, inventories, exact controls, and aggregated paired-seed summary statistics;
- [`figures/level_rank_learning/oracle_learning_and_mismatch.png`](figures/level_rank_learning/oracle_learning_and_mismatch.png);
- [`figures/level_rank_learning/protected_noise_sample_sweep.png`](figures/level_rank_learning/protected_noise_sample_sweep.png); and
- [`figures/level_rank_learning/parameterization_dynamics.png`](figures/level_rank_learning/parameterization_dynamics.png).

PDF companions are written beside all three PNGs. The code records fixed seeds and creates independent validation/test data. [`test_nn_wzw_level_rank_learning.py`](test_nn_wzw_level_rank_learning.py) checks stream counts, exact Gram/KRR/GP identities, the shifted-Gamma posterior, projection equality, fixed-budget null, OLS threshold, allocation formula, and a small noiseless sweep. Together with the earlier compression suite, 17 regression tests pass. The leakage curve is reproducible from its fixed seed schedule but is not itself unit-tested.

## 11. Selected references

### WZW and level–rank duality

- V. Ostrik and M. Sun, “Level-rank duality via tensor categories,” 2012, [arXiv:1208.5131](https://arxiv.org/abs/1208.5131).
- C. Pauly, “Strange duality revisited,” 2012, [arXiv:1204.1186](https://arxiv.org/abs/1204.1186).
- T. Nakanishi and A. Tsuchiya, “Level-rank duality of WZW models in conformal field theory,” *Communications in Mathematical Physics* 144 (1992), [DOI](https://doi.org/10.1007/BF02101097).
- C. J. Fewster and S. Hollands, “Probability distributions for the stress tensor in conformal field theories,” *Letters in Mathematical Physics* 109 (2019), [DOI](https://doi.org/10.1007/s11005-018-1124-6).
- R. Mahanta and A. Maharana, “Crossing, modular averages and $N\leftrightarrow k$ in WZW models,” *JHEP* 10 (2019) 061, [DOI](https://doi.org/10.1007/JHEP10(2019)061).

### Parameter count, interpolation, and optimization

- P. Bartlett, N. Harvey, C. Liaw, and A. Mehrabian, “Nearly-tight VC-dimension and pseudodimension bounds for piecewise linear neural networks,” *JMLR* 20 (2019), [paper](https://jmlr.org/papers/v20/17-612.html).
- N. Golowich, A. Rakhlin, and O. Shamir, “Size-independent sample complexity of neural networks,” *COLT* 2018, [paper](https://proceedings.mlr.press/v75/golowich18a.html).
- M. Belkin et al., “Reconciling modern machine-learning practice and the classical bias–variance trade-off,” *PNAS* 116 (2019), [DOI](https://doi.org/10.1073/pnas.1903070116).
- P. Bartlett et al., “Benign overfitting in linear regression,” *PNAS* 117 (2020), [DOI](https://doi.org/10.1073/pnas.1907378117).
- Z. Allen-Zhu, Y. Li, and Z. Song, “A convergence theory for deep learning via over-parameterization,” *ICML* 2019, [paper](https://proceedings.mlr.press/v97/allen-zhu19a.html).
- S. Du and W. Hu, “Width provably matters in optimization for deep linear neural networks,” *ICML* 2019, [paper](https://proceedings.mlr.press/v97/du19a.html).
- W. Xu and S. S. Du, “Over-parameterization exponentially slows down gradient descent for learning a single neuron,” *COLT* 2023, [paper](https://proceedings.mlr.press/v195/xu23a.html).
- A. Jacot, F. Gabriel, and C. Hongler, “Neural Tangent Kernel: Convergence and Generalization in Neural Networks,” *NeurIPS* 2018, [paper](https://papers.nips.cc/paper_files/paper/2018/hash/5a4be1fa34e62bb8a6ec6b91d2462f5a-Abstract.html).
- S.-I. Amari, “Natural gradient works efficiently in learning,” *Neural Computation* 10 (1998), [DOI](https://doi.org/10.1162/089976698300017746).
- T. Nait Saada, A. Naderi, and J. Tanner, “Beyond IID weights: sparse and low-rank deep neural networks are also Gaussian processes,” *ICLR* 2024, [paper](https://proceedings.iclr.cc/paper_files/paper/2024/hash/d5c0da29fd036772f48ea7f7cb9f77fa-Abstract-Conference.html).
- H. Yang and Z. Wang, “On the neural tangent kernel analysis of randomly pruned neural networks,” *AISTATS* 2023, [arXiv:2203.14328](https://arxiv.org/abs/2203.14328).
- J. B. Simon, S. Anand, and M. DeWeese, “Reverse engineering the neural tangent kernel,” *ICML* 2022, [paper](https://proceedings.mlr.press/v162/simon22a.html).
- H.-Y. Wang et al., “A universal compression theory for lottery ticket hypothesis and neural scaling laws,” *ICLR* 2026, [arXiv:2510.00504](https://arxiv.org/abs/2510.00504).
- P. Thomas, C. Dann, and E. Brunskill, “Decoupling Gradient-Like Learning Rules from Representations,” *ICML* 2018, [paper](https://proceedings.mlr.press/v80/thomas18a.html).
- A. Kristiadi, F. Dangel, and P. Hennig, “The Geometry of Neural Nets' Parameter Spaces Under Reparametrization,” *NeurIPS* 2023, [paper](https://proceedings.neurips.cc/paper_files/paper/2023/hash/395371f778ebd4854b88521100af30ad-Abstract-Conference.html).
- Z. Li, T. Wang, J. D. Lee, and S. Arora, “Implicit Bias of Gradient Descent on Reparametrized Models: On Equivalence to Mirror Descent,” *NeurIPS* 2022, [paper](https://proceedings.neurips.cc/paper_files/paper/2022/hash/dfa1106ea7065899b13f2be9da04efb4-Abstract-Conference.html).
- D. Blackwell, “Equivalent comparisons of experiments,” *Annals of Mathematical Statistics* 24 (1953), [DOI](https://doi.org/10.1214/aoms/1177729032).

### Random features and effective dimension

- A. Rahimi and B. Recht, “Random features for large-scale kernel machines,” *NeurIPS* 2007, [paper](https://proceedings.neurips.cc/paper/2007/hash/013a006f03dbc5392effeb8f18fda755-Abstract.html).
- A. Rudi and L. Rosasco, “Generalization properties of learning with random features,” *NeurIPS* 2017, [paper](https://papers.nips.cc/paper/2017/hash/61b1fb3f59e28c67f3925f3c79be81a1-Abstract.html).
- A. El Alaoui and M. Mahoney, “Fast randomized kernel ridge regression with statistical guarantees,” *NeurIPS* 2015, [paper](https://proceedings.neurips.cc/paper/2015/hash/f3f27a324736617f20abbf2ffd806f6d-Abstract.html).
- H. Avron, M. Kapralov, C. Musco, C. Musco, A. Velingker, and A. Zandieh, “Random Fourier Features for Kernel Ridge Regression: Approximation Bounds and Statistical Guarantees,” *ICML* 2017, [paper](https://proceedings.mlr.press/v70/avron17a.html).
- Z. Li et al., “Towards a unified analysis of random Fourier features,” *ICML* 2019, [paper](https://proceedings.mlr.press/v97/li19k.html).
- B. Ruben et al., “No Free Lunch from Random Feature Ensembles: Scaling Laws and Near-Optimality Conditions,” *ICML* 2025, [paper](https://proceedings.mlr.press/v267/ruben25a.html).
- Q. Le, T. Sarlós, and A. Smola, “Fastfood—computing Hilbert space expansions in loglinear time,” *ICML* 2013, [paper](https://proceedings.mlr.press/v28/le13.html).
- F. X. Yu et al., “Orthogonal random features,” *NeurIPS* 2016, [paper](https://proceedings.neurips.cc/paper/2016/hash/53adaf494dc89ef7196d73636eb2451b-Abstract.html).
- I. Reid et al., “Simplex random features,” *ICML* 2023, [paper](https://proceedings.mlr.press/v202/reid23a.html).
- S. Mei and A. Montanari, “The generalization error of random features regression: precise asymptotics and the double descent curve,” *Communications on Pure and Applied Mathematics* 75 (2022), [DOI](https://doi.org/10.1002/cpa.22008).

### Symmetry-aware learning and representation-theoretic networks

- S. Mei, T. Misiakiewicz, and A. Montanari, “Learning with invariances in random features and kernel models,” *COLT* 2021, [paper](https://proceedings.mlr.press/v134/mei21a.html).
- B. Elesedy and S. Zaidi, “Provably strict generalisation benefit for equivariant models,” *ICML* 2021, [paper](https://proceedings.mlr.press/v139/elesedy21a.html).
- N. Huang, R. Levie, and S. Villar, “Approximately equivariant graph networks,” *NeurIPS* 2023, [paper](https://proceedings.neurips.cc/paper_files/paper/2023/hash/6cde6435e111671b04f4574006cf3c47-Abstract-Conference.html).
- B. Kiani et al., “On the hardness of learning under symmetries,” *ICLR* 2024, [paper](https://proceedings.iclr.cc/paper_files/paper/2024/hash/6e5112eaa45f8c30b242c5f576213a92-Abstract-Conference.html).
- G. Bökman, D. Nordström, and F. Kahl, “Flopping for FLOPs: Leveraging Equivariance for Computational Efficiency,” *ICML* 2025, [paper](https://proceedings.mlr.press/v267/bokman25a.html).
- A. Soleymani et al., “Efficient Learning and Symmetry Discovery under Exact Invariances,” *COLT* 2026, [paper](https://proceedings.mlr.press/v336/soleymani26a.html).
- Z. Li et al., “Unifying O(3) Equivariant Neural Networks Design with Tensor-Network Formalism,” *Machine Learning: Science and Technology* 5 (2024) 025044, [DOI](https://doi.org/10.1088/2632-2153/ad4a04).

### Adjacent compression literature

- S. Arora et al., “Stronger generalization bounds for deep nets via a compression approach,” *ICML* 2018, [paper](https://proceedings.mlr.press/v80/arora18b.html).
- W. Chen et al., “Compressing neural networks with the hashing trick,” *ICML* 2015, [paper](https://proceedings.mlr.press/v37/chenc15.html).
- A. Novikov et al., “Tensorizing neural networks,” *NeurIPS* 2015, [paper](https://papers.nips.cc/paper/2015/hash/6855456e2fe46a9d49d3d3af4f57443d-Abstract.html).
- C. Li et al., “Measuring the intrinsic dimension of objective landscapes,” *ICLR* 2018, [arXiv:1804.08838](https://arxiv.org/abs/1804.08838).
- Z. Liu et al., “Rethinking the value of network pruning,” *ICLR* 2019, [paper](https://openreview.net/forum?id=rJlnB3C5Ym).

The repository's broader architecture-compression survey and no-go results are recorded separately in [`NN_WZW_ML_COMPRESSION.md`](NN_WZW_ML_COMPRESSION.md). The present report focuses on the narrower question of learning.
