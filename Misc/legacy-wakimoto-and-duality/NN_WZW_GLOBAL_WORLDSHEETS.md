# Large-width NN–WZW dynamics and global worldsheets

## Summary for NN–FT researchers

An NN–FT is defined by an architecture together with a probability distribution over its parameters. This gives a probability distribution over functions, which we interpret as a Euclidean field theory. In the present construction the fields are random Fourier sums,

```math
\phi_N(x)=\frac{1}{\sqrt N}
\sum_{a=1}^N c_a\,\sigma(k_a\cdot x+b_a).
```

For independent features, the $N\to\infty$ theory is a Gaussian process. Its correlators are fixed by the kernel

```math
K(x,y)=
\lim_{N\to\infty}
\mathbb E\big[\phi_N(x)\phi_N(y)\big].
```

The main question is therefore whether one can choose the feature distribution and field content so that this kernel, together with suitable composite operators, gives a WZW theory. Our answer is: **yes for a large and useful part of the free-field construction, but not from the Gaussian process alone.**

The random features reproduce the oscillator sector of the Wakimoto representation. Free bosons and $\beta\gamma$ systems are built as large-width fields, and their derivatives and Wick contractions give the WZW current correlators. In this sense, the architecture and parameter prior engineer the propagators, while the Wakimoto formulas engineer the currents and stress tensor. The large-width theory reproduces the tested current algebra, Sugawara correlators, and central charge without using finite-width interactions.

The same random-feature kernel also carries nonlocal CFT data. On the plane, inserting the measured kernel into the $SU(2)_3$ KZ equation reproduces the transport of four-point blocks. After supplying a branch-aware chiral completion, the kernel can also be used inside a Wakimoto screening integral. With $10^6$ Fourier samples, the resulting screened block agrees with the exact hypergeometric block at the few-parts-in-$10^3$ level. The error separates into random-feature quadrature error and a regulator-dependent chiral-completion error, both of which decrease in the expected limits.

The construction extends naturally to compact worldsheets. On a torus, plane Fourier modes are replaced by eigenmodes of the torus Laplacian. The resulting infinite-width spectral features reproduce the theta-function current kernel and the holonomy-twisted $\beta\gamma$ kernel. An eigenvalue-based mode cutoff is stable on square, sheared, and highly elongated tori. This provides the oscillator kernels needed for a torus NN–WZW model.

What has **not** been shown is equally important. A Gaussian random-feature ensemble does not by itself produce the full rational WZW model. The following data must still be supplied or constructed:

- compact Cartan zero modes and their charge lattice;
- non-Abelian holonomies on a compact worldsheet;
- screening contours and their monodromy data;
- Felder/BRST projection from Wakimoto Fock spaces to integrable affine modules;
- the pairing of chiral blocks into a modular-invariant physical correlator.

Thus the present NN–FT should be viewed as a scalable neural representation of the WZW free-field path integral, not as evidence that the full WZW spectrum emerges from an unconstrained Gaussian process. The practical gain is that the same large-width representation can evaluate local OPEs, KZ transport, screened blocks, and curved-worldsheet kernels with common numerical tools. This gives a concrete route toward testing full KZB equations, BRST projection, factorization, and possible new dualities in a setting where up to $10^8$ random features can be handled on a GPU.

**Project:** infinite-width random-Fourier Wakimoto models  
**Status:** plane null-vector/KZ transport, continuum and random-feature Pochhammer screening blocks, and torus oscillator kernels implemented and benchmarked; BRST projection, full torus WZW blocks, and genus $g>1$ remain open  
**Last updated:** 2026-08-13

## 1. Question and answer

The aim is not to study finite-width neural networks. It is to define a large-width random-feature field on a worldsheet $\Sigma$ and ask whether its covariance, Wakimoto composites, screening integrals, zero modes, and global consistency conditions reproduce a WZW model whose classical fields are maps

```math
g:\Sigma\longrightarrow G.
```

The answer from the present implementation is now sharper than the earlier local-OPE result:

1. On the sphere/plane, the projected random-Fourier current kernel can be inserted into the $SU(2)_3$ null-vector/KZ connection. At fixed regulator it reproduces the exact transported blocks to $4.77\times10^{-3}$, and the discrepancy scales linearly toward zero with the regulator.
2. A branch-tracked Wakimoto screening current integrated over an actual Pochhammer contour reproduces the known one-screen hypergeometric $SU(2)_3$ conformal block to $8.9\times10^{-11}$. This is a genuine contour-screening test, not a local dimension check.
3. Under an explicitly declared chiral completion, replacing both the screening's ghost pole and bosonic logarithm by a measured, branch-transported projected Fourier kernel gives the same complete block to $3.59\times10^{-3}$ with $10^6$ samples. A separate regulated-continuum calculation resolves the relevant scales into $2.77\times10^{-3}$ regulator bias and about $1.91\times10^{-3}$ spectral-quadrature error. These contributions are complex and need not add monotonically.
4. On a torus, continuous Euclidean plane waves must be replaced by discrete Laplace eigenmodes. These spectral features reproduce the theta-function current kernel to $2.39\times10^{-4}$ and a holonomy-twisted $\beta\gamma$ Kronecker kernel to $1.28\times10^{-5}$ at the smallest tested heat regulator. The independent spectral-cutoff residuals are at most $1.44\times10^{-9}$, while structural periodicity and quasi-periodicity residuals are below $7\times10^{-14}$.

These successes validate important additional ingredients, but they do not yet reconstruct the full physical WZW theory on a torus. Oscillator kernels are only one layer. Compact zero modes, non-Abelian holonomies, screening homology, and Felder/BRST projection carry indispensable global and representation-theoretic information.

## 2. What “large width” means here

In every benchmark the Gaussian network weights have already been integrated by Wick's theorem. The numerical objects are covariance kernels of the infinite-width ensemble. When sampling is used, randomness remains only as a scalable quadrature of the spectral measure; deterministic spectral sums and contour quadrature are used where they provide a cleaner benchmark.

On the plane, angular projection produces the chiral-form derivative kernel

```math
K_\epsilon(z)
=\frac{I_1(|z|)}{z},
```

where

```math
I_1(r)=
\int_{2r\Lambda_{\rm IR}}^{2r\Lambda_{\rm UV}}
J_1(x)e^{-\epsilon x/(2r)}\,dx.
```

As $\epsilon\to0$, $\Lambda_{\rm IR}\to0$, and $\Lambda_{\rm UV}\to\infty$,

```math
I_1(r)\longrightarrow1,
\qquad
K_\epsilon(z)\longrightarrow\frac1z.
```

At finite regulator $K_\epsilon$ depends on $|z|$ and is not holomorphic; holomorphicity is recovered only in the continuum limit.

On a compact surface, the analogous infinite-width construction is a random spectral series in eigenfunctions of its Laplace–Beltrami operator. This is the coordinate-free replacement for ordinary random Fourier features.

## 3. Plane benchmark I: random-feature KZ transport

### 3.1 Null-vector equation

For four spin-$1/2$ $SU(2)_3$ primaries, the two-dimensional singlet block obeys

```math
\frac{dF}{dx}
=\frac{2}{k+2}
\left(
\frac{\Omega_{12}}{x}
+\frac{\Omega_{23}}{x-1}
\right)F,
\qquad k=3.
```

The factor two converts generators normalized by $\operatorname{tr}(t_at_b)=\delta_{ab}/2$ to the long-root-squared-two convention used by the rest of the project. This equation is the decoupling condition for the Sugawara affine descendant; it constrains the full cross-ratio dependence rather than only a local OPE coefficient.

The random-feature test replaces the two rational kernels by independently measured projected kernels:

```math
\frac1x\longmapsto K_\epsilon(x),
\qquad
\frac1{x-1}\longmapsto-K_\epsilon(1-x).
```

The exact and measured connections transport the same channel-diagonal leading-power seed. Regular Frobenius-series corrections at the finite starting point are not supplied, so this deliberately tests propagation by the random-feature kernel rather than absolute OPE-normalized blocks. No finite-width field realization is sampled.

### 3.2 Results

The production parameters were

```math
\epsilon=0.003,
\qquad
\Lambda_{\rm IR}=10^{-4},
\qquad
\Lambda_{\rm UV}=10^4,
```

on $0.1\leq x\leq0.9$. The maximum relative matrix-block errors were:

| projected radial features | maximum block error |
|---:|---:|
| $10^4$ | $5.1900\times10^{-3}$ |
| $10^5$ | $4.7905\times10^{-3}$ |
| $10^6$ | $4.7705\times10^{-3}$ |

The plateau is physical regulator bias, not Monte Carlo failure. At $10^6$ features, a separate sweep gave:

| $\epsilon$ | maximum block error |
|---:|---:|
| $10^{-2}$ | $1.5839\times10^{-2}$ |
| $5\times10^{-3}$ | $7.9417\times10^{-3}$ |
| $3\times10^{-3}$ | $4.7717\times10^{-3}$ |
| $2\times10^{-3}$ | $3.1851\times10^{-3}$ |
| $10^{-3}$ | $1.5934\times10^{-3}$ |

The approximately linear dependence on $\epsilon$ is precisely what is expected from the regulated moment. Increasing the sample count past $10^5$ cannot remove it; the continuum extrapolation must vary the regulator.

![Plane random-feature KZ benchmark](figures/global_nn_wzw/plane_kz_random_feature.jpg)

[Vector PDF](figures/global_nn_wzw/plane_kz_random_feature.pdf) · [array data](data/global_nn_wzw/plane_kz_random_feature.npz)

### 3.3 Interpretation

This test shows that the large-width derivative kernel carries enough nonlocal information to propagate conformal blocks through a null-vector equation. It still uses the exact representation matrices $\Omega_{ij}$ and the shared leading-channel seed described above. It therefore validates the random-feature worldsheet kernel, not the independent emergence of fusion spaces or absolute OPE normalization.

## 4. Plane benchmark II: an actual screening contour

### 4.1 Wakimoto integral

Put three finite spin-$1/2$ highest-weight insertions at

```math
z_1=0,
\qquad z_2=x,
\qquad z_3=1,
```

with the outgoing state at infinity. One first-kind screening current

```math
S(t)=\beta(t)
\exp\!\left[-i\sqrt{\frac{2}{k+2}}\phi(t)\right]
```

balances the charge. Writing $a=1/(k+2)=1/5$, the screened vector is

```math
F_C(x)=x^{a/2}(1-x)^{a/2}
\int_Cdt\,[t(t-x)(t-1)]^{-a}
\sum_{i=1}^3\frac{e_i}{t-z_i}.
```

The three basis states are $|\downarrow\uparrow\uparrow\rangle$, $|\uparrow\downarrow\uparrow\rangle$, and $|\uparrow\uparrow\downarrow\rangle$. The $1/(t-z_i)$ factor is the $\beta\gamma$ Wick contraction; the multivalued power is the bosonic exponential expectation.

### 4.2 Why the contour matters

The relevant $s$-channel contour is a twisted Pochhammer cycle: the commutator of loops around $0$ and $x$. A naïve open integral from $0$ to $x$ diverges in one component and is not the conformal block.

The code evolves each logarithm along the contour,

```math
d\log(t-z_i)=\frac{dt}{t-z_i},
```

instead of reevaluating principal logarithms. This preserves the sheet through all four loops. It is the minimal numerical mechanism needed to represent braiding data.

### 4.3 Independent analytic target

Suppressing one common Pochhammer normalization, the exact components are

```math
J_1=x^{-2a}B(-a,1-a)
{}_2F_1(a,-a;1-2a;x),
```

```math
J_2=-x^{-2a}B(1-a,-a)
{}_2F_1(a,1-a;1-2a;x),
```

```math
J_3=-x^{1-2a}B(1-a,1-a)
{}_2F_1(1+a,1-a;2-2a;x),
```

with $F=x^{a/2}(1-x)^{a/2}(J_1,J_2,J_3)^T$. They obey

```math
J_1+J_2+J_3=0
```

and the three-site KZ equation

```math
(k+2)\frac{dF}{dx}
=2\left(
\frac{\Omega_{21}}x
+\frac{\Omega_{23}}{x-1}
\right)F.
```

### 4.4 Results

One $x$-independent complex normalization was fixed at the single calibration point $x=0.4$; this is the conventional normalization of the twisted cycle. Across the other 13 held-out points $0.15\leq x\leq0.8$:

- maximum relative block error: $8.92\times10^{-11}$;
- maximum global highest-weight residual: $6.63\times10^{-11}$;
- maximum direct finite-difference KZ residual: below $2\times10^{-8}$.

![One-screen Wakimoto contour block](figures/global_nn_wzw/su2_3_one_screening_contour.jpg)

[Vector PDF](figures/global_nn_wzw/su2_3_one_screening_contour.pdf) · [array data](data/global_nn_wzw/su2_3_one_screening_contour.npz)

Here $J_1+J_2+J_3=0$ is the total-raising/highest-weight Ward condition in the three finite-site weight-$+1/2$ sector. It becomes the full four-point singlet condition only after pairing with the specified outgoing spin-$1/2$ state at infinity. This is the first implemented test in the project that integrates a screening current over nontrivial twisted homology and recovers a complete cross-ratio-dependent WZW block.

### 4.5 End-to-end random-feature screening

The continuum result above isolates and validates the contour machinery. The stronger production test replaces its exact ghost pole by

```math
K_\epsilon(w)=\frac{I_1(|w|)}{w}
```

and constructs a branch-aware bosonic path functional,

```math
dL_\epsilon[\Gamma;w]=K_\epsilon(w)\,dw.
```

The screened integrand is then evaluated as

```math
\exp\!\left[-a\sum_{j=1}^3L_\epsilon(t-z_j)\right]
\sum_{i=1}^3 e_iK_\epsilon(t-z_i),
```

with the corresponding regulated external-vertex factor. The same measured radial moment $I_1(r)$ is used at every contour node, so all cancellations are correlated. Network weights are still analytically integrated: the derivative kernel comes from the infinite-width random-feature covariance, while the finite-regulator chiral path functional is the explicit completion described next. No finite network is sampled.

At finite regulator the one-form $K_\epsilon(w)dw$ is not closed, so it has no endpoint-only primitive and is not, by itself, a valid chiral Gaussian covariance. The code supplies an explicit chiral completion: a radial reference segment followed by an angular arc, after which the path functional is evolved continuously around the Pochhammer cycle. In the continuum limit $I_1\to1$, this prescription converges to a branch of $\log w$ and the spurious path-shape dependence disappears, leaving the physical monodromy.

For the infinite-cutoff regulated target,

```math
I_1^{(\infty)}(r)=
1-\frac{\epsilon}{\sqrt{\epsilon^2+4r^2}}.
```

The production run used

```math
\epsilon=10^{-4},
\qquad
\Lambda_{\rm IR}=10^{-6},
\qquad
\Lambda_{\rm UV}=2\times10^5.
```

Across nine cross-ratios, the maximum errors were:

| projected radial features | error vs exact block | RF error vs regulated contour |
|---:|---:|---:|
| $10^4$ | $4.888\times10^{-1}$ | $4.883\times10^{-1}$ |
| $10^5$ | $2.332\times10^{-2}$ | $2.468\times10^{-2}$ |
| $10^6$ | $3.581\times10^{-3}$ | $1.909\times10^{-3}$ |

The normalization for every row was fixed only at $x=0.405$, the nearest sampled point to $0.4$; all quoted maxima occur on the remaining eight held-out cross-ratios. The deterministic finite-regulator contour differs from the exact hypergeometric block by $2.761\times10^{-3}$ on that held-out set. The regulator and sampling corrections are complex vectors, so their norms are not expected to add arithmetically. The result is an end-to-end test—within the declared chiral completion—of large-width spectral quadrature, the ghost contraction, the exponential path weight, branch transport, and twisted-contour integration. It is not evidence that the chiral sheet data emerge from the real radial covariance alone.

![Random-feature Wakimoto screening block](figures/global_nn_wzw/su2_3_random_feature_screening.jpg)

[Vector PDF](figures/global_nn_wzw/su2_3_random_feature_screening.pdf) · [array data](data/global_nn_wzw/su2_3_random_feature_screening.npz)

The qualification is important: a real isotropic random field directly supplies $-\log|z|^2$, not the chiral sheet data. The harmonic conjugate and reference path are explicit parts of this chiral completion; they are not inferred from the radial covariance alone.

### 4.6 Chiral-completion sensitivity

Because $K_\epsilon(w)dw$ is non-closed at finite regulator, the result must converge not only as $\epsilon\to0$ but also become insensitive to the chosen representative of the twisted cycle. A deterministic regulated-continuum sweep gives the following maximum held-out errors for three cross-ratios:

| $\epsilon$ | loop fraction $0.04$ | $0.08$ | $0.12$ | $0.16$ | $0.20$ |
|---:|---:|---:|---:|---:|---:|
| $3\times10^{-4}$ | $2.010\times10^{-2}$ | $1.005\times10^{-2}$ | $6.716\times10^{-3}$ | $5.052\times10^{-3}$ | $4.055\times10^{-3}$ |
| $10^{-4}$ | $6.685\times10^{-3}$ | $3.347\times10^{-3}$ | $2.237\times10^{-3}$ | $1.683\times10^{-3}$ | $1.351\times10^{-3}$ |
| $3\times10^{-5}$ | $2.004\times10^{-3}$ | $1.003\times10^{-3}$ | $6.708\times10^{-4}$ | $5.047\times10^{-4}$ | $4.052\times10^{-4}$ |

The finite-$\epsilon$ contour-shape dependence is clearly visible, but every column decreases approximately linearly with $\epsilon$. This is the expected and necessary convergence pattern: the regularized construction is prescription-dependent, while the continuum chiral block is not.

![Chiral-completion sensitivity](figures/global_nn_wzw/screening_chiral_completion_sensitivity.jpg)

[Vector PDF](figures/global_nn_wzw/screening_chiral_completion_sensitivity.pdf) · [array data](data/global_nn_wzw/screening_chiral_completion_sensitivity.npz)

## 5. Torus NN architecture

### 5.1 Spectral features replace plane waves

Let

```math
\Sigma_\tau=\mathbb C/(\mathbb Z+\tau\mathbb Z),
\qquad
z=u+\tau v,
\qquad u,v\in[0,1).
```

The periodic features are

```math
\psi_{mn}(u,v)=e^{2\pi i(mu+nv)},
\qquad (m,n)\in\mathbb Z^2,
```

with eigenvalues

```math
\lambda_{mn}=
\frac{4\pi^2}{(\operatorname{Im}\tau)^2}
|n-m\tau|^2.
```

A heat-regularized infinite-width field is a Gaussian spectral series whose variances are functions of $\lambda_{mn}$. The constant oscillator mode $(0,0)$ is omitted and treated as separate global data. Numerically, modes are selected intrinsically by

```math
e^{-t\lambda_{mn}}\geq\eta,
\qquad \eta=10^{-14},
```

not by a rectangular bound on the integer labels. The retained region is therefore an eigenvalue ellipse that adapts to $\tau$ and is unchanged by integer shears of the lattice basis.

The exact scalar target is

```math
G_\tau(z)=
-\log\left|
\frac{\theta_1(z|\tau)}{\theta_1'(0|\tau)}
\right|^2
+\frac{2\pi(\operatorname{Im}z)^2}{\operatorname{Im}\tau}
+C(\tau).
```

The implemented current benchmark differentiates this kernel twice and compares the spectral sum with

```math
\partial_z^2\log\theta_1(z|\tau)
+\frac{\pi}{\operatorname{Im}\tau}.
```

### 5.2 The $\beta\gamma$ zero-mode obstruction

There is no elliptic meromorphic one-form with one simple pole and nonzero residue. Consequently, $1/z$ cannot simply be periodized into an untwisted ghost propagator. Introduce a non-integral Cartan holonomy $\alpha$. The exact twisted kernel is the Kronecker function

```math
\Phi(z,\alpha|\tau)=
\frac{\theta_1'(0|\tau)\theta_1(z+\alpha|\tau)}
{\theta_1(z|\tau)\theta_1(\alpha|\tau)},
```

with

```math
\Phi(z+1,\alpha|\tau)=\Phi(z,\alpha|\tau),
```

```math
\Phi(z+\tau,\alpha|\tau)
=e^{-2\pi i\alpha}\Phi(z,\alpha|\tau).
```

The implemented spectral sum shifts one lattice momentum by $\alpha$. This removes the zero mode and reproduces the Kronecker kernel. The limit $\alpha\to0$ is singular and must not be taken before zero-mode saturation or gauge fixing.

### 5.3 Results at $\tau=i$

For $\alpha=0.23$, 48 insertion points, and intrinsic spectral tolerance $\eta=10^{-14}$, the relative sup-norm

```math
\frac{\|K_{\rm spectral}-K_{\rm theta}\|_\infty}
{\|K_{\rm theta}\|_\infty}
```

is:

| heat regulator $t$ | current-kernel error | twisted-ghost error |
|---:|---:|---:|
| $0.02$ | $9.09\times10^{-1}$ | $3.73\times10^{-1}$ |
| $0.01$ | $7.15\times10^{-1}$ | $2.17\times10^{-1}$ |
| $0.005$ | $3.68\times10^{-1}$ | $7.36\times10^{-2}$ |
| $0.002$ | $2.90\times10^{-2}$ | $2.86\times10^{-3}$ |
| $0.001$ | $2.39\times10^{-4}$ | $1.28\times10^{-5}$ |

At $t=0.001$, 2,560 current modes and 2,569 twisted-ghost modes are retained. Repeating the calculation with the much looser tolerance $\eta=10^{-9}$ changes the current and ghost kernels by only $1.44\times10^{-9}$ and $5.13\times10^{-11}$ in relative sup norm. This is the truncation-accuracy diagnostic.

The two current periods and the ghost periodic/quasi-periodic transformations have absolute residuals

```math
6.79\times10^{-14},\quad
5.74\times10^{-14},\quad
9.14\times10^{-15},\quad
3.29\times10^{-14}.
```

![Torus spectral-feature kernels](figures/global_nn_wzw/torus_spectral_random_features.jpg)

[Vector PDF](figures/global_nn_wzw/torus_spectral_random_features.pdf) · [array data](data/global_nn_wzw/torus_spectral_random_features.npz)

These automorphy identities hold term by term and are therefore structural sanity checks, not estimates of truncation accuracy. The independent cutoff comparison above supplies the latter.

The real holonomy is reduced modulo one to $[-1/2,1/2)$ before mode enumeration. This prevents a finite truncation from spuriously distinguishing equivalent twists $\alpha$ and $\alpha+n$.

### 5.4 Non-square, elongated, and sheared tori

The intrinsic selector was also tested at fixed $t=0.001$ on:

| $\tau$ | current relative sup error | ghost relative sup error | current / ghost modes |
|---:|---:|---:|---:|
| $i$ | $1.35\times10^{-4}$ | $6.63\times10^{-6}$ | 2,560 / 2,569 |
| $0.3+2i$ | $2.63\times10^{-11}$ | $4.29\times10^{-13}$ | 5,130 / 5,134 |
| $0.3+20i$ | $3.61\times10^{-13}$ | $3.84\times10^{-15}$ | 51,334 / 51,328 |

The mode count grows automatically on the elongated torus. Describing the same lattice by $\tau=0.3+2i$ and $\tau+10$ changes the current and ghost sums by only $2.59\times10^{-15}$ and $8.96\times10^{-16}$. A fixed square index box fails this test because it is tied to a presentation of the lattice rather than its Laplace spectrum.

![Geometry-adaptive torus cutoff](figures/global_nn_wzw/torus_geometry_spectral_cutoff.jpg)

[Vector PDF](figures/global_nn_wzw/torus_geometry_spectral_cutoff.pdf) · [array data](data/global_nn_wzw/torus_geometry_spectral_cutoff.npz)

These results show that the infinite-width NN construction can be adapted to a compact worldsheet without abandoning spectral features: ordinary Fourier momenta become the discrete spectrum of the worldsheet Laplacian, and bundle holonomy becomes an explicit input.

## 6. The next decisive torus WZW test

The cleanest interacting analytic target is the maximal-spin torus two-point function found by Kirsch and Kucharski. At level $k$, $j=k/2$ has $h=k/4$, and its $k+1$ chiral blocks are

```math
f_l(z,\tau)=
\frac{\chi_l^{(k)}(z,\tau)}{E(z|\tau)^{2h}},
\qquad
l=0,\frac12,\ldots,\frac{k}{2},
```

where

```math
E(z|\tau)=\frac{\theta_1(z|\tau)}{\theta_1'(0|\tau)}
```

and

```math
\chi_l^{(k)}(z,\tau)=
\frac{
\Theta_{2l+1,k+2}(z,\tau)
-\Theta_{-2l-1,k+2}(z,\tau)
}{
\Theta_{1,2}(z,\tau)
-\Theta_{-1,2}(z,\tau)
}.
```

For $SU(2)_3$ there are four $j=3/2$ blocks,

```math
f_l(z,\tau)=
\frac{\chi_l^{(3)}(z,\tau)}{E(z|\tau)^{3/2}},
\qquad
l=0,\frac12,1,\frac32.
```

This one benchmark simultaneously tests prime-form position dependence, compact zero-mode sums, four affine sectors, screening/BRST projection, cycle monodromy, modular covariance, and factorization

```math
f_l(z,\tau)\underset{z\to0}{\sim}
z^{-3/2}\chi_l^{(3)}(\tau).
```

The oscillator kernels implemented here are the required foundation, but assembling only them would give a Wakimoto Fock trace, not the affine characters $\chi_l^{(3)}$. The next implementation must add:

1. compact Cartan momentum/holonomy sums;
2. torus screening contours built from prime and Kronecker kernels;
3. the Bernard–Felder complex and its alternating projection;
4. numerical KZB position and heat-equation residuals;
5. $S$ and $T$ modular transformations and the diagonal physical pairing.

## 7. BRST and null-state program

The plane KZ equation tests Sugawara descendant decoupling. The one-screen component sum tests global highest-weight projection. Neither proves Felder/BRST cohomology.

A physical integrable module is the degree-zero cohomology of a screening complex, not the entire Wakimoto Fock space. The next BRST benchmark should:

1. construct one finite portion of the Bernard–Felder complex for $SU(2)_3$;
2. implement the required powers of screening charges as branch-tracked contour operators;
3. verify $Q^2=0$ at the level of pairings;
4. show that a $Q$-exact insertion pairs to zero with every tested closed block;
5. reproduce the first several coefficients of an affine character as an alternating Fock-space trace.

For maximal spin $j=3/2$, the affine integrability null begins already with $J^+_{-1}|3/2,3/2\rangle$. Its vanishing is meaningful only after the quotient/cohomology is represented; it should not be imposed by deleting an ambient Fock state by hand.

## 8. Higher genus

For genus $g>1$, the basic global objects are the period matrix $\Omega$, the prime form $E(P,Q)$, normalized holomorphic one-forms $\omega_I$, and bundle holonomies. The scalar Green function is

```math
G(P,Q)=
-\log|E(P,Q)|^2
+2\pi\,\operatorname{Im}A(P,Q)^T
(\operatorname{Im}\Omega)^{-1}
\operatorname{Im}A(P,Q)+C,
```

where

```math
A(P,Q)=\int_Q^P\omega.
```

There is no universal plane-wave basis. Viable large-width features are:

- random Laplace eigenfunctions or heat-kernel features;
- automorphic Poincaré-series features on the universal cover;
- exact prime-form/Szegő/Kronecker kernels with stochastic screening integration.

The worldsheet complex structure, marking, and flat-bundle holonomies must be network inputs. A background-charge curvature coupling must also be included. It integrates to zero on the torus but modifies neutrality whenever $g\neq1$.

The global validation gates should be:

- mapping-class covariance under $\operatorname{Sp}(2g,\mathbb Z)$;
- KZB projective flatness over insertion, bundle, and complex-structure moduli;
- plumbing degeneration and factorization through a sum over integrable sectors;
- agreement with the Verlinde dimension

```math
\dim\mathcal V_g=
\sum_\lambda S_{0\lambda}^{\,2-2g}.
```

For $SU(2)_3$, this predicts four genus-one vacuum blocks and 20 genus-two vacuum blocks.

## 9. What the neural representation contributes

At infinite width, Gaussian oscillator correlators are determined by their covariance. The nontrivial numerical value of the NN formulation is therefore not that Wick's theorem becomes mysterious. It is that one scalable field representation can:

- approximate worldsheet Green kernels from spectral features;
- differentiate them cheaply to build full Wakimoto currents;
- pool up to $10^8$ or more feature samples on a GPU;
- evaluate high-dimensional screening integrals with correlated covariance errors;
- represent changing worldsheet geometries through their spectral data;
- test KZB equations and factorization on held-out moduli.

The rational WZW information does not arise from Gaussianity alone. It enters through compact zero modes, integrable charge lattices, contour homology, and BRST projection. These should be encoded transparently, not described as learned emergent phenomena when they are supplied as part of the construction.

## 10. Files and reproducibility

The new implementation is in `nn_wzw_global.py`; the reusable exact KZ path was added to `level_rank.py`.

Run:

```bash
python nn_wzw_global.py
```

Outputs:

```text
data/global_nn_wzw/
  global_nn_wzw_summary.json
  plane_kz_random_feature.npz
  su2_3_one_screening_contour.npz
  su2_3_random_feature_screening.npz
  screening_chiral_completion_sensitivity.npz
  torus_spectral_random_features.npz
  torus_geometry_spectral_cutoff.npz

figures/global_nn_wzw/
  plane_kz_random_feature.pdf/.jpg
  su2_3_one_screening_contour.pdf/.jpg
  su2_3_random_feature_screening.pdf/.jpg
  screening_chiral_completion_sensitivity.pdf/.jpg
  torus_spectral_random_features.pdf/.jpg
  torus_geometry_spectral_cutoff.pdf/.jpg
```

[Machine-readable summary](data/global_nn_wzw/global_nn_wzw_summary.json)

## 11. Proof boundaries

- The RF KZ result is end-to-end for propagation by the projected derivative kernel, but the exact representation matrices and a shared leading-channel seed are external inputs. The seed omits finite-$x_0$ regular Frobenius corrections and is not presented as an absolutely OPE-normalized block.
- The continuum one-screen result isolates the exact Wakimoto contour machinery. The additional RF-screen result uses a measured projected kernel and a regulator-extrapolatable chiral path functional, but its harmonic-conjugate sheet and reference path are supplied explicitly because a real radial covariance cannot determine them.
- The torus result validates oscillator/current kernels and their global automorphy, not affine characters or physical WZW correlators.
- A non-integral holonomy lifts the $\beta\gamma$ zero mode. The untwisted limit requires explicit zero-mode saturation or gauge fixing.
- No KZB block, modular-invariant torus correlator, BRST complex, or genus-two random-feature model is yet implemented.
- Spin structures are not intrinsic to the integer-weight $(1,0)$ bosonic $\beta\gamma$ system. They become necessary only after a fermionic/bosonized half-form construction and must not be inserted gratuitously.

## 12. Verified primary references

1. M. Wakimoto, “Fock Representations of the Affine Lie Algebra $A_1^{(1)}$,” *Communications in Mathematical Physics* **104** (1986) 605–609. [DOI](https://doi.org/10.1007/BF01211068).
2. V. G. Knizhnik and A. B. Zamolodchikov, “Current Algebra and Wess–Zumino Model in Two Dimensions,” *Nuclear Physics B* **247** (1984) 83–103. [DOI](https://doi.org/10.1016/0550-3213%2884%2990374-2).
3. D. Bernard and G. Felder, “Fock Representations and BRST Cohomology in $SL(2)$ Current Algebra,” *Communications in Mathematical Physics* **127** (1990) 145–168. [DOI](https://doi.org/10.1007/BF02096498).
4. V. S. Dotsenko, “The Free Field Representation of the $SU(2)$ Conformal Field Theory,” *Nuclear Physics B* **338** (1990) 747–758. [DOI](https://doi.org/10.1016/0550-3213%2890%2990649-X).
5. V. S. Dotsenko, “Solving the $SU(2)$ Conformal Field Theory Using the Wakimoto Free Field Representation,” *Nuclear Physics B* **358** (1991) 547–570. [DOI](https://doi.org/10.1016/0550-3213%2891%2990424-V).
6. H. Awata, A. Tsuchiya, and Y. Yamada, “Integral Formulas for the WZNW Correlation Functions,” *Nuclear Physics B* **365** (1991) 680–696. [DOI](https://doi.org/10.1016/0550-3213%2891%2990515-Y).
7. H. Awata, “Screening Currents Ward Identity and Integral Formulas for the WZNW Correlation Functions,” *Progress of Theoretical Physics Supplement* **110** (1992) 303–320. [arXiv](https://arxiv.org/abs/hep-th/9202032); [DOI](https://doi.org/10.1143/PTPS.110.303).
8. V. Schechtman and A. Varchenko, “Hypergeometric Solutions of Knizhnik–Zamolodchikov Equations,” *Letters in Mathematical Physics* **20** (1990) 279–283. [DOI](https://doi.org/10.1007/BF00626523).
9. D. Bernard, “On the Wess–Zumino–Witten Models on the Torus,” *Nuclear Physics B* **303** (1988) 77–93. [DOI](https://doi.org/10.1016/0550-3213%2888%2990217-9).
10. D. Bernard, “On the Wess–Zumino–Witten Models on Riemann Surfaces,” *Nuclear Physics B* **309** (1988) 145–174. [DOI](https://doi.org/10.1016/0550-3213%2888%2990236-2).
11. M. Frau, A. Lerda, J. G. McCarthy, S. Sciuto, and J. R. Sidenius, “Free Field Representation for $SU(2)_k$ WZNW Models on Riemann Surfaces,” *Physics Letters B* **245** (1990) 453–464. [DOI](https://doi.org/10.1016/0370-2693%2890%2990673-T).
12. G. Felder and C. Wieczerkowski, “Conformal Blocks on Elliptic Curves and the Knizhnik–Zamolodchikov–Bernard Equations,” *Communications in Mathematical Physics* **176** (1996) 133–162. [arXiv](https://arxiv.org/abs/hep-th/9411004); [DOI](https://doi.org/10.1007/BF02099366).
13. G. Felder and A. Varchenko, “Integral Representation of Solutions of the Elliptic Knizhnik–Zamolodchikov–Bernard Equations,” *International Mathematics Research Notices* **1995** (1995) 221–233. [arXiv](https://arxiv.org/abs/hep-th/9502165); [DOI](https://doi.org/10.1155/S1073792895000171).
14. K. Gawędzki, “$SU(2)$ WZW Theory at Higher Genera,” *Communications in Mathematical Physics* **169** (1995) 329–372. [arXiv](https://arxiv.org/abs/hep-th/9402091); [DOI](https://doi.org/10.1007/BF02099476).
15. K. Gawędzki, “Coulomb Gas Representation of the $SU(2)$ WZW Correlators at Higher Genera,” *Letters in Mathematical Physics* **33** (1995) 335–345. [arXiv](https://arxiv.org/abs/hep-th/9404012); [DOI](https://doi.org/10.1007/BF00749687).
16. I. Kirsch and P. Kucharski, “Spin-$k/2$–Spin-$k/2$ $SU(2)$ Two-Point Functions on the Torus,” *Nuclear Physics B* **869** (2013) 315–328. [arXiv](https://arxiv.org/abs/1211.0121); [DOI](https://doi.org/10.1016/j.nuclphysb.2012.12.013).
