# Direct matrix neural networks for WZW fields

Continuation: see [NN_WZW_RESEARCH_CONTINUATION.md](NN_WZW_RESEARCH_CONTINUATION.md) for the independent reproduction, corrected metric operator, interacting HMC/Stein tests, and working LaTeX report. The archived pole fits below remain rejected.


This report describes a direct neural representation of the group-valued WZW field and its first numerical tests. The new construction evaluates the interacting action on matrix-valued networks. It uses neither Wakimoto fields nor precomputed conformal correlators.

The result is a tested finite regulator. Its matrix geometry, local measure and action pass independent checks. A continuum WZW limit, a measured central charge, and a representation-resolved level-rank relation have not been established. The noncompact calculation identifies an obstruction to real-contour importance sampling; it does not produce an interacting noncompact ensemble. The final LaTeX paper is withheld because the conditions specified for its release have not been met.

## 1. Relation to the existing project

A WZW model is a two-dimensional sigma model whose field maps the worldsheet into a Lie group. The action combines the invariant kinetic term with the Wessâ€“Zumino term. At the WZW coupling, left and right multiplication give chiral conserved currents; their quantum operator products form affine current algebras. The central charge is the coefficient of the leading stress-tensor operator product, and measures the local conformal anomaly. These are the continuum properties that the numerical ensemble must recover, following the original construction of [Witten](https://doi.org/10.1007/BF01215276).

The original [README](README.md) and [paper](paper/nn_wzw_level_rank.tex) construct affine currents from neural free fields in the Wakimoto representation. The network ensemble supplies boson and first-order field correlators. Currents and composite operators are then assembled from these fields.

The existing central-charge estimator uses measured reference shapes for the free boson, first-order pair and background-charge sectors. Their known central-charge normalizations and field multiplicities enter the calibration. The README explains why a direct quartic fit to the statistical stress tensor fails: its ghost contractions have a different statistical convention from the desired chiral CFT. The calibrated result is a useful test of that representation. It is not an independent measurement from the full interacting group-field action.

The previous level-rank work also distinguishes conformal embeddings and selected conformal blocks from equality of two full theories. Its torus oscillator kernels do not by themselves supply compact zero modes, all primary sectors or modular sewing. We retain these distinctions. No output of the earlier Wakimoto or exact affine-data modules enters the new sampling or fitting pipeline.

## 2. The direct NN field

Let the worldsheet carry a metric and a triangular mesh. Choose real continuous features on that mesh and anti-Hermitian generators in a matrix representation of the compact target group. The network is

```math
X_\theta(x)=\sum_{m=1}^{M}\sum_{a=1}^{\dim G}
\theta_{ma}\,\phi_m(x)T_a,
\qquad
g_\theta(x)=\exp X_\theta(x).
```

The hidden features are fixed. Their output weights are integrated over, and the matrix exponential is the final nonlinear layer. Training a network against known WZW correlators is unnecessary. Interactions enter through the action weight and the measure on network configurations.

The code constructs generators directly as matrices. It supports $SU(N)$, $SO(N)$ and compact $Sp(r)$; the last group is represented by complex matrices of size $2r$. The arguments of `compact_group` mean matrix dimension for the first two families and quaternionic rank for the third. Thus `compact_group("SP", 2)` gives $Sp(2)$ in its four-dimensional complex representation.

The generator convention and the basic invariant trace are

```math
-\operatorname{Tr}_{\mathrm{def}}(T_aT_b)=\frac12\delta_{ab},
\qquad
\operatorname{tr}_{\mathrm b}=I_G\operatorname{Tr}_{\mathrm{def}}.
```

Here $I_G=1$ for $SU(N)$ and $Sp(r)$, $I_G=1/2$ for $SO(N)$ with $N\geq5$, and $I_G=1/4$ for $SO(3)$. The last factor follows by comparing the adjoint and fundamental matrices of the same $A_1$ algebra. It is checked independently in the tests. The available $SO(4)$ matrix construction has two simple factors and is marked semisimple.

The global form of the target matters. In particular, $SO(3)$ and $SU(2)$ have the same Lie algebra but are different targets. The code rejects odd bosonic $SO(3)$ levels in the stated basic-trace convention. A global logarithm also omits nontrivial $SO(N)$ winding sectors. Metadata records this omission and leaves global WZ validation false for every target. The winding-sector flag for a simply connected compact group records the absence of this target-homotopy obstruction; it does not certify finite-network coverage, global WZ consistency or a continuum limit. A matrix algebra test cannot establish the global group theory; see [GawÄ™dzki and Reis](https://arxiv.org/abs/math/0307010).

### 2.1 Features and representation comparisons

The implemented feature choices are:

- **Hat functions:** one piecewise-linear nodal feature for every free vertex.
- **Spectral functions:** eigenvectors of the finite-element Laplacian, orthonormal with respect to the lumped area measure.
- **Fourier functions:** real sine and cosine values on a regular flat torus, with aliases removed, followed by the same piecewise-linear interpolation.

At full width these are different bases of the same finite-dimensional function space. Let $B_{vm}=\phi_m(x_v)$ on free vertices. The nodal Lie-algebra coefficients are $q=B\theta$. If $B$ is square and invertible, changing basis while holding $q$ fixed gives the same field between vertices, the same action and the same Haar measure up to a constant Jacobian.

This is a useful control on a proposed representation comparison. A different answer at full width would indicate a numerical or measure error. It would not demonstrate new dynamics. The seeded-chain test also transports proposals through the inverse basis matrix and obtains the same sampled node fields in all three bases.

Hat features provide a simple reference with no basis-conditioning cost. Spectral and Fourier truncations may offer better compression of smooth fields. At reduced width, however, they define different configuration spaces. Their efficiency and physical accuracy must be compared at matched regulator errors, rather than by comparing width alone. The separate [direct_wzw_representations.py](direct_wzw_representations.py) module compares alternative matrix outputs. These comparisons do not establish a preferred representation of the continuum theory.

### 2.2 Quaternion and Cayley outputs

For $SU(2)$, write $X=i\,\mathbf u\cdot\boldsymbol\sigma$ and $r=|\mathbf u|$. The quaternion expression evaluates exactly the same exponential as the generic matrix routine,

```math
e^X=\cos r\,\mathbf 1+\frac{\sin r}{r}X.
```

It avoids an eigendecomposition and has a regular derivative at the origin. It is therefore an exact specialization whose local speed can be benchmarked without changing the field ensemble. In the generator convention above, $r$ is half the coefficient norm, with the corresponding permutation of Pauli axes.

The module also implements a different output map,

```math
g_{\mathrm C}(X)=(\mathbf 1+X)(\mathbf 1-X)^{-1}
=\frac{(1-r^2)\mathbf 1+2X}{1+r^2}.
```

This is a stereographic chart on $SU(2)$, excluding the single point $-\mathbf 1$ at infinite radius. Its normalized Haar density with respect to $d^3u$ is obtained from the round three-sphere metric,

```math
ds^2=\frac{4\,d\mathbf u^2}{(1+r^2)^2},
\qquad
p_{\mathrm C}(\mathbf u)=\frac{4}{\pi^2(1+r^2)^3}.
```

The code checks this density by numerical integration and tests both output derivatives independently. It also verifies the pointwise change to exponential coordinates. Applying this change only at mesh vertices does not preserve a linearly interpolated field between vertices. A Cayley action and its sampling measure must therefore be compared as a distinct finite regulator. The present microbenchmark tests the output maps and their geometry, not Cayley WZW correlators.

## 3. The measure is part of the construction

Exponentiating independent Gaussian weights does not produce the Haar functional measure. A field architecture and an action are therefore insufficient: the measure on network parameters must also be specified.

For the full-width compact regulator we begin with one Haar measure per free vertex and change variables to the network coefficients. The left-trivialized differential of the exponential is

```math
\mathcal D_X(Y)
=e^{-X}\left.\frac{d}{ds}e^{X+sY}\right|_{s=0}
=\int_0^1 e^{-tX}Ye^{tX}\,dt.
```

The pullback of the group volume is its real determinant on the Lie algebra,

```math
J_G(X)=\left|\det_{\mathfrak g}\mathcal D_X\right|.
```

This follows from the output map of the NN. It is not a CFT correlator or a level shift imported from the literature.

For $SU(N)$ write $X=iH$ and diagonalize the Hermitian matrix $H$. If its eigenvalues are $\lambda_i$, each off-diagonal complex direction contributes two real directions to the determinant. Evaluating the preceding integral gives

```math
J_{SU(N)}(X)
=\prod_{i<j}
\left[
\frac{\sin[(\lambda_i-\lambda_j)/2]}
{(\lambda_i-\lambda_j)/2}
\right]^2.
```

The ratio is defined by continuity when eigenvalues coincide. For the other implemented compact families, the code computes the differential on each generator and takes the real determinant of its projected matrix. Independent finite differences of `torch.linalg.matrix_exp` verify these determinants.

A logarithm cell is needed to avoid repeated counting. For $SU(N)$ we use traceless Hermitian matrices whose eigenvalue spread is below $2\pi$. This covers the group once almost everywhere. One can see uniqueness by choosing a cut in the eigenphase circle: the sums for successive cuts differ by $2\pi$, and exactly one set of lifts has zero sum. The excluded cut locus has measure zero. Requiring every $SU(N)$ eigenangle to lie between $-\pi$ and $\pi$ would incorrectly omit part of the traceless-log cell when $N>2$.

For compact $Sp(r)$ and $SO(N)$ the principal-log cell has eigenangles strictly between $-\pi$ and $\pi$. This statement concerns node values. It does not restore winding sectors of maps into a nonsimply connected group.

The full-width parameter integral is therefore

```math
\langle\mathcal O\rangle_{M,h}
=
\frac{\displaystyle
\int_{\mathcal C}d\theta\,
\prod_{v\ \mathrm{free}}J_G(X_\theta(x_v))\,
 e^{-S_{\mathrm{kin}}[g_\theta]-ik\Gamma[g_\theta]}
\mathcal O[g_\theta]}
{\displaystyle
\int_{\mathcal C}d\theta\,
\prod_{v\ \mathrm{free}}J_G(X_\theta(x_v))\,
 e^{-S_{\mathrm{kin}}[g_\theta]-ik\Gamma[g_\theta]}}.
```

The constant factor $|\det B|^{\dim G}$ cancels between numerator and denominator. Both the width $M$ and mesh scale $h$ remain regulators.

For a truncated feature space, the square change of variables is unavailable. The code rejects `measure="haar"` in that case. It instead permits an explicitly named Gaussian coefficient prior with a specified variance. This gives a well-defined finite NN ensemble, including the multiple exponential preimages with their prior weights. It is not silently interpreted as the full Haar measure. A geometric induced-volume measure would require the determinant of the pullback metric on the truncated configuration manifold and a separate continuum study.

Explicitly, the Gaussian option replaces the Haar Jacobian by

```math
\rho_{\mathrm G}(\theta)\propto
\exp\left[-\frac{1}{2\sigma^2}\sum_{m,a}\theta_{ma}^2\right]
```

in the same interacting action integral. All 24 reported ensembles use the full-width Haar option; no truncated-Gaussian sampling result is included in the numerical tables.

## 4. Action, extension and local observables

Let $A_\mu=g^{-1}\partial_\mu g$. Our Euclidean convention is

```math
S_E[g]=S_{\mathrm{kin}}[g]+ik\Gamma[g],
\qquad
S_{\mathrm{kin}}[g]
=-\frac{k}{8\pi}\int_\Sigma d^2x\,
\sqrt{h}\,h^{\mu\nu}
\operatorname{tr}_{\mathrm b}(A_\mu A_\nu).
```

The kinetic action is nonnegative for a compact group. The WZ term is real in this convention and enters as a complex phase in the Euclidean weight. Removing that phase changes the model.

The chosen NN supplies a radial extension $g_t(x)=e^{tX_\theta(x)}$ with $0\leq t\leq1$. Since its radial Maurerâ€“Cartan component is $X_\theta$, the extension integral becomes

```math
\Gamma[g_\theta]
=\frac{1}{12\pi}\int\operatorname{tr}_{\mathrm b}(g_t^{-1}dg_t)^3
=\frac{1}{4\pi}\int_0^1dt\int_\Sigma d^2x\,
\operatorname{tr}_{\mathrm b}
\left(X_\theta[A_x(t),A_y(t)]\right).
```

Spatial integration uses one or three barycentric quadrature points per face. Radial integration uses Gaussâ€“Legendre quadrature. Derivatives of the group field are evaluated through the exponential differential, without finite-difference differentiation of the sampled field.

This prescription defines a specific extension for each network. A global WZW construction must additionally show that changes of extension change $k\Gamma$ by an integer multiple of $2\pi$, with the correct target-dependent admissible levels. Radial quadrature convergence alone does not test this property.

The stored observables include the node matrix $g$, a face-averaged matrix current $J=-kA_z$, and the bare metric-response tensor

```math
\partial_z=\frac12(\partial_x-i\partial_y),
\qquad
T_{\mathrm{bare}}(z)=\frac{k}{2}
\operatorname{tr}_{\mathrm b}\bigl(A_zA_z\bigr).
```

The tensor normalization follows from variation of the kinetic action with respect to the metric. For a commuting generator direction it reduces to the corresponding free-scalar expression, which is tested independently. This does not establish the renormalized quantum stress tensor of the interacting continuum theory.

Each face has its own oriented orthonormal frame. The flat-torus correlator routine rotates currents and tensors to a common frame before averaging and uses only one triangle orientation for equal insertion footprints. On curved meshes the present pilot measures invariant matrix-field correlations. It does not average chiral tensors in unrelated frames or apply a global plane formula to the whole surface.

### 4.1 A finite-resolution symmetry defect

Pointwise left multiplication of node matrices is exact. Interpolation of their chosen logarithms is not equivariant under this operation at finite mesh spacing. Consequently the discretized action need not be exactly invariant under global left and right multiplication.

The construction tests measure this defect for a fixed smooth torus field at several mesh sizes. Its decrease is necessary evidence for this regulator. Restoration must eventually be demonstrated in the sampled ensembles, together with independence of the logarithm chart. The current check concerns selected smooth configurations only.

## 5. Sampling and correlators

The sampler performs random-walk Metropolis updates of one node's Lie-algebra coordinates. Full-width proposals are transported through the inverse feature matrix, so basis comparisons use the same node-space Markov law. The acceptance probability includes both the Haar Jacobian and kinetic action. Proposals outside the log cell are rejected.

The proposal scale adapts during warmup only. Independent random seeds are assigned to different chains. One iteration is one node proposal, not a sweep over all vertices. Thus a warmup of a few hundred iterations becomes inadequate as the number of vertices grows. Sample count, warmup and thinning must be interpreted in these units.

Observables are recovered by phase reweighting,

```math
\langle\mathcal O\rangle
=\frac{\langle\mathcal O e^{-ik\Gamma}\rangle_+}
{\langle e^{-ik\Gamma}\rangle_+},
\qquad
 dP_+\propto d\mu_{\mathrm{Haar}}\,e^{-S_{\mathrm{kin}}}.
```

The denominator is measured. It is never replaced by one, clipped away from zero or assigned an analytic value. The statistical module returns a failed inference when its phase signal is unresolved, even when a finite ratio can be formed numerically.

Equal contiguous blocks are deleted in turn to estimate the covariance of the ratio. The disconnected contribution to a stress-tensor correlator is recomputed inside every jackknife replicate. Both real and imaginary correlations are retained, including covariance between different separations.

The sampler saves matrix fields, currents, stress tensors, phases and action traces. Summaries include within-chain autocorrelation estimates, effective sample sizes and ordinary split $\widehat R$. The latter is not a rank-normalized diagnostic. A large mean phase is insufficient if the chains disagree or have explored only a small neighborhood of their initial states.

## 6. Worldsheets, boundaries and punctures

The implemented geometries are finite-element worldsheets with stated metrics:

| Worldsheet | Implemented regulator | Scope of the present calculation |
| --- | --- | --- |
| $\mathbb R^2$ | Finite square patch | Identity boundary condition; no infinite-volume limit |
| $S^2$ | Refined chordal triangulations of the round sphere | Geometry and invariant field correlators |
| $T^2$ | Intrinsic square flat torus | Periodic NN features and common-frame local correlators |
| Genus $2,3,4$ | Connected sums of triangulated tori | Specified piecewise-flat metrics, including cone curvature at seams |
| Surfaces with boundary | Removed triangular faces | One or more finite boundaries fixed to the identity |

The surface audit checks edge incidence, orientation, connected components, vertex links, boundary cycles and Euler characteristic. An Euler characteristic alone would not exclude a singular or nonmanifold mesh. For the connected oriented cases it verifies

```math
\chi=V-E+F=2-2g-b,
```

where $b$ is the number of boundary components. The higher-genus meshes are not constant-curvature uniformizations and do not scan the full moduli space of Riemann surfaces.

On every implemented boundary the group field is fixed to the identity. This permits a constant cap for the radial WZ prescription. More general conformal boundary conditions require target branes and a relative WZ boundary form. For compact WZW models these data are related to quantized conjugacy classes; see [Alekseev and Schomerus](https://arxiv.org/abs/hep-th/9812193).

A puncture is different from a finite boundary hole. The notation $\Sigma_{g,n}$ does not by itself specify the state or operator inserted at each puncture. Those labels, local coordinates and any monodromy prescription must be included. The current holes are marked as boundaries, with no puncture operator inserted. The pilot therefore does not realize the full punctured-surface problem.

## 7. Extracting a central charge without inserting it

A continuum measurement would start from a stress tensor normalized by independently measured Ward identities. One would then fit its connected two-point function at separations far above the UV scale and far below finite-size and curvature scales,

```math
\langle T(z)T(0)\rangle_{\mathrm c}
=\frac{c}{2z^4}+\cdots.
```

The fitting module takes measured correlators, separations and their covariance. It has no group, rank, level, dual Coxeter number or analytic central-charge input. The coefficient is fitted jointly to the real and imaginary data by generalized least squares. Uncertainties propagate through the measured jackknife replicates.

The pilot uses the bare tensor. Its quartic-fit coefficient is recorded only as a diagnostic. No known answer is used to rescale it. In particular, the quantum normalization is not supplied by replacing the level with a shifted level in a Sugawara expression.

On a torus, subtraction of the disconnected expectation does not remove every subleading term. Locally one must allow

```math
\langle T(z)T(0)\rangle_{\mathrm c}
=\frac{c}{2z^4}+\frac{2\langle T\rangle}{z^2}+O(1).
```

The code consequently compares the quartic fit with an exploratory fit containing complex quadratic-pole and constant amplitudes. This is a local expansion, not the exact global torus correlator. On the small pilot lattice there is no established window separating the UV scale from the circumference.

The current statistical fit gates require a resolved average phase, enough separation points and independent covariance directions, finite measured covariance, effective sample size at least $50$, maximum split $\widehat R\leq1.05$, and reduced chi-squared no larger than $5$. The default phase signal-to-noise threshold is $3$. These are declared numerical gates, not a theorem that a passing fit is a CFT. The experiment runner also checks whether the block length exceeds twice the estimated autocorrelation time and compares a smaller block size.

A central-charge claim additionally requires all of the following:

1. Equilibration from sufficiently different initial states and agreement of independent chains for relevant observables.
2. Stable blocked uncertainties and a resolved complex phase denominator.
3. Convergence in spatial quadrature, radial quadrature, mesh spacing and target chart treatment.
4. Measured translation and conformal Ward identities fixing tensor normalization and allowed operator mixing.
5. A stable local fit window, angular consistency and control of finite-volume terms.
6. Agreement across representations after matching their measure and regulator errors.

These requirements have not all been met. The fitting module therefore always leaves `central_charge_validated=False`. Synthetic estimator tests establish arithmetic and rejection behavior only; they are not substituted for matrix-NN data.

## 8. What level-rank tests must compare

The standard type-$A$ relation is organized by a conformal embedding,

```math
\widehat{\mathfrak{su}}(N)_k\oplus
\widehat{\mathfrak{su}}(k)_N
\subset\widehat{\mathfrak{su}}(Nk)_1.
```

The two child theories generally have different central charges and different numbers of primaries. Level-rank relates appropriately selected representations and conformal blocks, with center identifications and branching data. Equality of all correlators of the two standalone theories is not the expected statement. A precise modern treatment is given by [Ostrik and Sun](https://arxiv.org/abs/1208.5131).

An initial necessary check is the additive stress-tensor relation inside the parent theory. The new runner prepares independent child and parent samples and permits a central-charge closure test only after the input measurements are validated. It does not fill a missing measurement with an analytic formula. For a self-pair, a second independent child sample is required before using an independent-error closure test.

Even a successful central-charge closure would leave the representation map, primary correlators, fusion channels and monodromy to be checked. Higher-genus statements require the associated sewing maps. Their extension from genus zero is a nontrivial part of the established theory; see [Pauly](https://arxiv.org/abs/1204.1186). Changing the geometry of a local scalar kernel does not perform this sewing.

The present direct NN data therefore do not validate a level-rank duality on any of the tested surfaces.

## 9. A noncompact matrix NN and the real-contour obstruction

A WZW target needs a nondegenerate invariant bilinear form and a globally defined WZ phase. An arbitrary Lie group does not automatically supply both. Nonsemisimple examples can exist, but require these structures rather than the usual simple-algebra assumptions; [Nappi and Witten](https://arxiv.org/abs/hep-th/9310112) provide a concrete example.

For $SL(2,\mathbb R)$ the invariant target metric has indefinite signature. The same real-contour importance sampler used above is not available. This can be demonstrated directly with a single NN feature, without inserting a noncompact correlator formula. Let $f$ be a nonconstant finite-element feature and choose

```math
H=\frac12\begin{pmatrix}1&0\\0&-1\end{pmatrix},
\qquad
X_s(x)=s f(x)H,
\qquad
g_s(x)=e^{s f(x)H}.
```

All derivatives commute, so the WZ term vanishes. The kinetic action is

```math
\Gamma[g_s]=0,
\qquad
S_{\mathrm{kin}}[g_s]
=-\frac{k s^2}{16\pi}
\int_\Sigma d^2x\,\sqrt h\,|\nabla f|^2.
```

It tends to minus infinity as the NN coefficient grows. The phase is identically one along this family, so retaining the WZ phase does not cure this particular instability.

This diagnostic continues the displayed compact $-\operatorname{Tr}$ convention and gives invariant signature $(-,-,+)$ on the chosen real algebra basis. Reversing the overall sign of the invariant form moves the negative direction to the compact rotation generator

```math
R=\frac12\begin{pmatrix}0&1\\-1&0\end{pmatrix},
\qquad
\operatorname{Tr}(R^2)=-\frac12.
```

The same commuting one-feature construction is then unbounded along $X_s=s fR$. The obstruction survives either convention. This calculation does not fix the invariant-form or positive-level conventions of the AdS$_3$ string theory. The recorded numerical diagnostic evaluates the $H$ family from the actual mesh gradients and contains no sampled noncompact correlators. Replacing the invariant trace by a positive Frobenius norm would change the target metric and the theory.

A second direct output map uses the Iwasawa form

```math
g_\theta(x)=K(\alpha_\theta(x))
\begin{pmatrix}e^{\rho_\theta(x)}&0\\0&e^{-\rho_\theta(x)}\end{pmatrix}
\begin{pmatrix}1&u_\theta(x)\\0&1\end{pmatrix}.
```

This gives real unit-determinant matrices while exposing a compact angle, a noncompact radial field and a shear field. It is an alternative architecture, not a completed sampling prescription. The matrix output identifies angles differing by $2\pi$ and therefore forgets the lift needed for the universal cover.

The compact-target level-quantization argument must also be reconsidered: $SL(2,\mathbb R)$ retracts to a circle and has no corresponding third homotopy class. Quantization supplied by additional compact fluxes or a specified string background is separate information.

The AdS$_3$ string application requires the continuous and discrete sectors, spectral flow and the physical-state conditions described by [Maldacena and Ooguri, part I](https://arxiv.org/abs/hep-th/0001053). Its relation to boundary observables further involves the flowed correlation functions and factorization discussed in [part III](https://arxiv.org/abs/hep-th/0111180). None of these data has been reconstructed from the present NN ensemble. The Euclidean target $H_3^+=SL(2,\mathbb C)/SU(2)$ is a distinct coset target, not a positive-metric relabeling of the real $SL(2,\mathbb R)$ group.

A continuation of this part of the project needs a specified integration contour or continuation, a target-volume regulator, an operator prescription and the missing global sectors. The current calculation gives a reason that the compact sampler cannot simply be reused.

## 10. Independent structural tests

The new tests compare matrix exponentials against `torch.linalg.matrix_exp` and their derivatives against independent finite differences. They check the defining group constraints, Lie-algebra closure, Haar determinants, and regularity at coincident eigenvalues for $SU(2),SU(3),SU(4),SO(3),SO(5),SO(6),Sp(1),Sp(2)$.

For $SU(2)\simeq S^3$, a radial Haar check compares the pullback density with spherical volume and with an independently sampled normalized Gaussian vector in four dimensions. Further tests check zero action for constant fields, zero WZ term for commuting fields, positivity of the compact kinetic action, reversal of the WZ sign under orientation reversal or group inversion, and equality of the $SU(2)$ and $Sp(1)$ matrix actions.

There is also a geometric WZ test with an independently known integral. For the field $g=\cos r+i\sin r\,\mathbf n\cdot\boldsymbol\sigma$ on a round sphere, the radial extension sweeps a cap in $S^3$. Direct integration of its volume gives

```math
\Gamma_{\mathrm{cap}}(r)
=4\int_0^r\sin^2s\,ds
=2r-\sin(2r).
```

This is a target-space volume integral, not a WZW correlation-function input. At $r=1.1$ its value is $1.39150359618041$. The finite NN evaluated on successively refined chordal spheres gives:

| Faces | Computed WZ integral | Relative error |
| ---: | ---: | ---: |
| 32 | 1.02730935594 | 26.17% |
| 128 | 1.28677526709 | 7.526% |
| 512 | 1.36437050913 | 1.950% |

The error decreases under refinement. This validates the coefficient, orientation and a geometric convergence limit of the implemented extension integral. It does not establish extension independence for arbitrary sampled maps.

The dedicated matrix/action tests are in [test_nn_wzw_direct.py](test_nn_wzw_direct.py). Separate tests audit the surface topology and finite-element operators, statistical estimators and their failure cases. The final complete-suite count and any further audit corrections are recorded with the pilot below.

## 11. Numerical pilot results

The computations below were run on 9 September 2026 with CPU tensors. The main sweep contains **22 ensembles**: 15 compact group/level combinations on a 16-vertex torus, followed by seven sphere, plane, higher-genus and boundary cases. Every ensemble uses four dispersed chains, 512 warmup proposals per chain, 128 retained configurations per chain and eight proposals between retained configurations. These are pilot statistics.

Two additional $SU(2)$ ensembles at $k=2$ test longer chains and a finer mesh. Across the 24 ensembles, the computation made 225,280 single-node proposals and retained 14,336 network configurations. The main sweep took about 260 seconds; the additional runs took about 49 and 79 seconds, excluding process startup and figure rendering. Source versions, seeds and arrays are recorded in the run folders.

### 11.1 Compact-group fit attempts

The table lists the quartic coefficient of the **bare** tensor. Every fit is rejected. The quoted block errors are outputs of the estimator, not reliable confidence intervals for a central charge when mixing or fit-shape tests fail. Negative entries have been retained rather than replaced or rescaled.

| Target | Level | Bare quartic coefficient | Minimum ESS | Maximum split $\widehat R$ |
| --- | ---: | ---: | ---: | ---: |
| $SU(2)$ | 1 | $-0.725 \pm 0.024$ | 28.9 | 1.248 |
| $SU(2)$ | 2 | $0.605 \pm 0.055$ | 27.3 | 1.282 |
| $SU(2)$ | 3 | $1.040 \pm 0.033$ | 26.6 | 1.487 |
| $SU(3)$ | 2 | $1.024 \pm 0.063$ | 17.6 | 1.884 |
| $SU(6)$ | 1 | $-0.126 \pm 0.041$ | 12.8 | 3.321 |
| $SU(2)$ | 4 | $2.056 \pm 0.022$ | 20.2 | 1.699 |
| $SU(4)$ | 2 | $-1.228 \pm 0.194$ | 14.9 | 2.224 |
| $SU(8)$ | 1 | $0.937 \pm 0.026$ | 11.1 | 4.584 |
| $SU(3)$ | 3 | $-0.496 \pm 0.011$ | 14.4 | 2.008 |
| $SU(9)$ | 1 | $0.433 \pm 0.031$ | 12.0 | 5.116 |
| $SO(5)$ | 2 | $-0.959 \pm 0.038$ | 17.6 | 2.060 |
| $SO(6)$ | 2 | $0.241 \pm 0.077$ | 15.0 | 2.129 |
| $Sp(1)$ | 2 | $-0.524 \pm 0.040$ | 22.0 | 1.479 |
| $Sp(2)$ | 1 | $-0.192 \pm 0.038$ | 17.3 | 1.802 |
| $Sp(2)$ | 2 | $-1.049 \pm 0.163$ | 15.2 | 2.028 |

Every short torus ensemble fails the declared mixing gates. The larger matrix representations are especially poorly equilibrated at this fixed proposal budget. Agreement of a subset of bare coefficients would therefore not be evidence for a duality. Exceptional groups and general nonsemisimple matrix targets have not been implemented.

The runner sampled both children and the parent for the $(N,k)=(2,3)$ and $(2,4)$ embedding tests. Neither test is promoted because its inputs fail the central-charge requirements. The $(3,3)$ self-pair is recorded as untested because a second independent child ensemble was not generated. No affine spectrum, modular matrix, fusion rule or literature central charge was supplied to these decisions.

### 11.2 Longer chains and resolution

| Run | Torus grid | Samples per chain | Warmup | Proposals between samples | Minimum ESS | Maximum split $\widehat R$ | Bare coefficient | Reduced chi-squared |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Longer chains | 4 | 512 | 2048 | 16 | 143.9 | 1.0455 | $0.782 \pm 0.011$ | 64.27 |
| Finer mesh | 8 | 256 | 4096 | 32 | 31.2 | 1.2101 | $0.620 \pm 0.017$ | 31.24 |

The longer 16-vertex run passes the ESS and split-$\widehat R$ thresholds, and its block length exceeds twice the estimated autocorrelation time. Its quartic shape still fails strongly. Adding the quadratic-pole and constant terms gives a bare coefficient $0.719\pm0.026$, with reduced chi-squared $23.34$, also rejected. Changing the block size changes the estimated covariance and moves the quartic coefficient from $0.782\pm0.011$ to $0.408\pm0.038$. This sensitivity is recorded as a failure of stable inference; it is not a new determination of $c$.

The finer mesh still fails mixing and blocking checks. Its mean-phase magnitude is about $0.589$, compared with $0.867$ in the longer 16-vertex run. The default correlators use offsets of one or two cells, so the two grids do not hold the physical separations fixed. This comparison is a resolution diagnostic, not a matched continuum extrapolation. A wider mesh with fixed physical insertion distances, adequate mixing and measured Ward identities is needed.

The archived data are [the full sweep](output/direct_wzw/study/summary.json), [the longer run](output/direct_wzw/su2_long/summary.json), and [the finer mesh](output/direct_wzw/su2_n8/summary.json). Their audit files also contain nested fit-window checks on the same measured correlations.

### 11.3 Geometry and boundary runs

These cases use $SU(2)$ at level $2$. They evaluate invariant field correlations and retain the WZ phase; they do not infer a curved-worldsheet central charge.

| Surface | Genus | Boundaries | Vertices | Faces | Mean-phase magnitude | Maximum split $\widehat R$ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Sphere | 0 | 0 | 18 | 32 | 0.860 | 1.440 |
| Finite plane patch | 0 | 1 | 25 | 32 | 0.971 | 1.172 |
| Connected sum | 2 | 0 | 29 | 62 | 0.785 | 1.908 |
| Connected sum | 3 | 0 | 42 | 92 | 0.695 | 2.086 |
| Connected sum | 4 | 0 | 55 | 122 | 0.682 | 2.912 |
| Excised connected sum | 2 | 1 | 29 | 61 | 0.879 | 1.668 |
| Excised connected sum | 2 | 2 | 29 | 60 | 0.898 | 1.518 |

All listed meshes pass the manifold and orientation checks. All seven short geometry ensembles fail the declared chain-agreement gate. Their phase variation is a sampling diagnostic, not a universal genus dependence or a test of higher-genus duality. Boundary values are fixed to the identity along complete edges. Neither the one-hole nor the two-hole case includes a puncture operator.

### 11.4 Representation choice and numerical audit

The full hat, spectral and Fourier bases agree in their node fields to within $8.81\times10^{-16}$. Their action and measure agreement is at floating-point precision. Because they span the same interpolated space, this establishes a change-of-coordinates check. It does not select a superior continuum architecture.

| SU(2) output kernel | Median CPU time for 4,096 matrices |
| --- | ---: |
| Eigenvalue exponential | 3.746 ms |
| Quaternion exponential | 1.024 ms |
| Cayley map | 0.969 ms |

The quaternion output is an exact exponential specialization and was 3.66 times faster in this local benchmark, with maximum matrix error $1.86\times10^{-15}$. Cayley uses different coordinates; its timing is not a speedup claim for the same field regulator. Near the missing matrix $-\mathbf 1$, Cayley coordinates become large despite an isotropic differential. The benchmark is in [representations.json](output/direct_wzw/representations.json). The action sampler still uses the generic PyTorch exponential differential; the microbenchmark is not an end-to-end sampling speedup.

**All 75 new-code tests pass.** Strict Python syntax checks also pass. Every generated module and this report received an audit, with corrections to the $SO(3)$ trace, seam identification, frame rotations, boundary-feature validation, complex mixing diagnostics, covariance blocking and archive provenance. These corrections were made before the final results were accepted as reproducible software outputs.

The independent archive audit passes for all 24 ensembles. It reconstructed 192 representative saved configurations, using the first and last retained state of every chain. The maximum replay difference across saved fields, currents, tensors, actions and phases was $0$ in the recorded CPU environment. Group constraints and unit-modulus phases were checked over all saved configurations. This representative replay is not a rerun of every stored state.

On those replayed fields, increasing radial quadrature from order 4 to 8 changed a phase by at most $4.627\times10^{-6}$; order 8 to 16 changed it by at most $4.663\times10^{-14}$. These checks control the tested radial integration. Spatial quadrature, ensemble symmetry restoration and the continuum limit remain open.

The audit verifies source fingerprints and archives the corresponding source files. These are verified snapshots, not filesystem-immutable files. An altered archive or a source mismatch causes the audit to fail; it is not repaired by changing the manifest. The audit also contains intentional corruption tests. A software-audit pass does not override any failed physics gate.

The supported conclusion is therefore a reproducible direct compact NN regulator, with explicit evidence identifying why the present correlator fits cannot yet be promoted to WZW central charges. No full level-rank or AdS/CFT result is claimed.


The following figures are produced from the stored pilot outputs. Their coefficients and diagnostics must be read together with the failed or unresolved gates; the bare quartic coefficient is not a central-charge measurement.

![Finite-regulator symmetry, WZ quadrature and the noncompact instability](output/direct_wzw/study/figures/construction_checks.png)

The first figure separates a selected-field symmetry check, convergence of radial WZ quadrature, and the explicit unbounded noncompact direction. None uses a WZW correlator formula as its input.

![Average phases and chain agreement for the direct NN pilot](output/direct_wzw/study/figures/sampling_diagnostics.png)

The second figure shows the phase and chain diagnostics. Phase error bars use the RMS complex jackknife error; they are not confidence intervals for the modulus. The final two columns have one and two identity boundaries, respectively. A phase close to one does not compensate for poor chain agreement.

![Measured bare stress-tensor correlations and exploratory quartic coefficients](output/direct_wzw/study/figures/bare_tt_fits.png)

The third figure displays measured bare stress-tensor data and their exploratory fits. The left panel shows point estimates without error bars; the full covariance is retained in the JSON summary. The right panel shows the block errors of the quartic coefficients. The plot labels retain the absence of Ward normalization and central-charge certification.

## 12. Files and reproducibility

| File | Role |
| --- | --- |
| [nn_wzw_direct.py](nn_wzw_direct.py) | Matrix groups, NN fields, Haar measure, action, observables and sampler |
| [direct_wzw_surfaces.py](direct_wzw_surfaces.py) | Intrinsic meshes, topology audit and feature spaces |
| [direct_wzw_statistics.py](direct_wzw_statistics.py) | Complex reweighting, blocked covariance, chain diagnostics and fits |
| [direct_wzw_experiments.py](direct_wzw_experiments.py) | Reproducible experiment list, saved samples, summaries and figures |
| [direct_wzw_representations.py](direct_wzw_representations.py) | Alternative output maps and representation comparisons |
| [audit_direct_wzw.py](audit_direct_wzw.py) | Independent archive replay, source fingerprints and quadrature/window checks |
| [test_direct_wzw_experiments.py](test_direct_wzw_experiments.py) | End-to-end measurements, frames, diagnostics and provenance |
| [test_audit_direct_wzw.py](test_audit_direct_wzw.py) | Archive corruption, fingerprint and replay tests |
| [direct_wzw_requirements.txt](direct_wzw_requirements.txt) | Dependencies for the new direct-field pipeline |
| [test_nn_wzw_direct.py](test_nn_wzw_direct.py) | Independent matrix, measure and action tests |
| [test_direct_wzw_surfaces.py](test_direct_wzw_surfaces.py) | Surface and finite-element tests |
| [test_direct_wzw_statistics.py](test_direct_wzw_statistics.py) | Statistical arithmetic and rejection tests |
| [test_direct_wzw_representations.py](test_direct_wzw_representations.py) | Quaternion and Cayley output, derivative and measure tests |

The old exploratory scripts and their numerical data remain separate. The new pipeline depends on NumPy, PyTorch and Matplotlib. Its statistical estimator does not import any of the group-construction or benchmark modules.

There are two distinct Python environments on this machine. The system `python` used for the main pilot has PyTorch `2.11.0+cpu`. The existing `.venv/Scripts/python.exe` has PyTorch `2.12.1+cu130`. All calculations reported here use CPU execution. The matrix/action tests were also checked in the latter environment with CPU tensors. No accelerator is probed or selected by the default code path.

From the project directory, run:

```powershell
python -m pip install -r direct_wzw_requirements.txt
python nn_wzw_direct.py smoke --device cpu --samples 128 --burn 128 --thin 4 --chains 4 --output output/direct_wzw/smoke
python nn_wzw_direct.py study --device cpu --samples 128 --burn 512 --thin 8 --chains 4 --output output/direct_wzw/study
python nn_wzw_direct.py noncompact --device cpu --output output/direct_wzw/noncompact
python -m unittest test_nn_wzw_direct test_direct_wzw_surfaces test_direct_wzw_statistics test_direct_wzw_experiments test_direct_wzw_representations test_audit_direct_wzw -v
python audit_direct_wzw.py output/direct_wzw/study --snapshot-sources
```

To reproduce the two longer checks and the output-map benchmark:

```powershell
python nn_wzw_direct.py sample --family SU --size 2 --level 2 --surface torus --resolution 4 --samples 512 --burn 2048 --thin 16 --chains 4 --seed 20260910 --output output/direct_wzw/su2_long
python nn_wzw_direct.py sample --family SU --size 2 --level 2 --surface torus --resolution 8 --samples 256 --burn 4096 --thin 32 --chains 4 --seed 20260911 --output output/direct_wzw/su2_n8
python direct_wzw_representations.py
python audit_direct_wzw.py output/direct_wzw/su2_long --snapshot-sources
python audit_direct_wzw.py output/direct_wzw/su2_n8 --snapshot-sources
```

The `sample` command also exposes `--basis`, `--width`, `--measure`, and `--genus`. For a sphere, `--resolution` is the subdivision depth; for a torus or plane it is the number of cells per side. `--surface plane` fixes the boundary to the identity. A truncated basis requires `--measure gaussian`, whose interpretation differs from Haar sampling. Exceptional groups, general boundary branes and puncture insertions are not supported options.

The small defaults are for an end-to-end pilot. They are not a recommendation for converged production statistics. The command line exposes sampling lengths and chain count; the Python `DirectWZW` interface exposes mesh, group, basis, quadrature order and prior choices.

After the GPU is enabled, the CUDA-capable environment can be selected explicitly:

```powershell
.venv/Scripts/python.exe nn_wzw_direct.py study --device cuda --samples 4096 --burn 16384 --thin 32 --chains 4 --output output/direct_wzw/cuda_pilot
```

That example is a distinct future run, not a completed calculation or a guarantee of adequate statistics. Increasing sample counts does not remove mesh errors, the sign problem or missing global sectors. Single-node updates and small matrix batches may also limit GPU speedup. An `xpu` device may be passed when an installed PyTorch runtime and supported Intel hardware supply it; that execution path has not been tested here.

Each run saves raw arrays in compressed NumPy files and a strict JSON summary with parameters, seeds, software versions and source hashes. Nonfinite estimates are serialized as null, accompanied by failure reasons. The structural checks and figures can be regenerated from the same command. Raw samples permit alternative blocking and fit-window studies without rerunning the Markov chains.

## 13. What is established and what remains

The direct NN construction now provides a compact matrix-field regulator with an explicit local measure and a retained WZ phase. Independent tests verify its differential geometry and action. Equivalent full-width features give identical finite-regulator results, and the selected spherical-cap integral converges toward its geometric value.

These results do not yet identify the ensemble with continuum WZW theory. The next substantive step is to establish equilibrated compact samples, measured tensor Ward identities and simultaneous resolution and volume control. Only then can a central charge be inferred and used in a necessary level-rank closure check. Primary sectors and sewing remain necessary for the stronger duality claim.

The noncompact construction has reached an explicit obstruction rather than a sampled theory. A contour, regulator and global-state prescription must precede claims about $SL(2,\mathbb R)$ correlators or AdS/CFT. No final LaTeX report of conclusive results is released at this stage.
