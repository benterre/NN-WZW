# Derivatives of currents and stress: atlas extension

This addition provides **288 new matched comparisons across all 29 ordered rank/level pairs**, linked from the same [HTML index](../index.html#derivative-correlators). Every direct and parent panel contains **301 independently evaluated alpha values by 301 distinct integer widths**, or **90,601 cells**. Together with the unchanged 797 earlier comparisons, the gallery contains **1,085 matched comparison sets**.

## Included observables

In the table, $\partial$ is the endpoint Wirtinger derivative, $H_0=\operatorname{diag}(1/2,-1/2,0,\ldots)$, and $E_{ij}$ is the matrix unit with one in row $i$, column $j$. The current in direction $t$ is $J[t]$. Each observable is evaluated at both existing position configurations.

| Observable | Pairs | Matched maps |
|---|---:|---:|
| $\langle\partial J[H_0](z_1)\partial J[H_0](z_2)\rangle$ | 29 | 58 |
| $\langle\partial^2J[H_0](z_1)\partial^2J[H_0](z_2)\rangle$ | 29 | 58 |
| $\langle\partial T(z_1)\partial T(z_2)\rangle$ | 29 | 58 |
| $\langle\partial^2T(z_1)\partial^2T(z_2)\rangle$ | 29 | 58 |
| $\langle\partial J[E_{01}](z_1)\partial J[E_{10}](z_2)\rangle$ | 14 original core/control pairs | 28 |
| $\langle\partial^2J[E_{01}](z_1)\partial^2J[E_{10}](z_2)\rangle$ | 14 original core/control pairs | 28 |

Each map has standalone square direct/parent panels, a side-by-side comparison, and a bias-dominance panel, all as PNG and PDF. The axes are physically square and the colorbars lie outside. The common width coordinates span $m=1$ through $m=262144$, include every power of two, and have no duplicates. The parameter $m$ is width per independent frequency pool, not total parameter count. The alpha grid is uniform on $[-2,2]$ with exact zero and step $1/75$. The alpha parameter changes the radial frequency law with compensating feature amplitudes, as in the original atlas.

## What is differentiated and plotted

At fixed finite cutoff the correlators depend on both $z_i=x_i+i y_i$ and its conjugate. The derivative is therefore specified explicitly:

```math
\partial_{z_i}=\frac12(\partial_{x_i}-i\partial_{y_i}).
```

Here $x_i,y_i$ are real coordinates at insertion $i$. We differentiate the raw neural correlator and its own Gaussian-elementary reference. We then apply the engineering and generator scales; we do not differentiate an already normalized plot. The [derivation](DERIVATION.md) gives the exact Bessel-product rule and the finite-law justification for commuting derivatives and expectations.

Write the raw finite-width correlator as $F_R(m,\alpha;\boldsymbol z)=\sum_{j=0}^{D}c_{R,j}(\alpha;\boldsymbol z)m^{-j}$, where $R=A$ denotes the direct representation, $R=B$ the parent/coset representation, $\boldsymbol z$ the insertion coordinates, and $D$ the largest retained inverse-width degree. For derivative orders $d_1,d_2$, the plotted error is

```math
E_R(m,\alpha)=\left|\frac{(z_1-z_2)^{h_1+h_2+d_1+d_2}}{\nu_1\nu_2}
\sum_{j=1}^{D}\frac{\partial_{z_1}^{d_1}\partial_{z_2}^{d_2}c_{R,j}(\alpha;\boldsymbol z)}{m^j}\right|.
```

The engineering weight is $h_i=1$ for a current and $h_i=2$ for stress. A current has $\nu_i=\sqrt{2\operatorname{Tr}(t_i t_i^\dagger)}$, with $t_i^\dagger$ its Hermitian conjugate, and stress has $\nu_i=1$. Thus $\nu_1\nu_2=1$ for the stated Cartan direction, $2$ for the root pair, and $1$ for stress. The differentiated $c_{R,0}$ is retained in the coefficient files but excluded from the bias. The reference remains representation-specific and at the same finite regulator.

The complete derivative banks need powers $j=0,1,2,3$. Their coefficients are integrated once at every alpha, then reused for every width. No interpolation or new Monte Carlo realization supplies any cell. These are analytic means of the specified finite neural ensembles; they are not Gaussian replacements for finite networks. Their limiting reference is Gaussian-elementary. The arrays do not measure sampling variance, training error, common continuum error, or computational speedup.

The unchanged finite law has $p_{\rm IR}=0.03$, $p_{\rm UV}=24$, momentum damping $\epsilon_p=0.3$, and reference momentum $p_0=1$. Exact finite normalization and independent scalar/ghost frequency pools are retained. All wave vectors, including repeated-feature terms depending on absolute positions, remain in the differentiated recipes. The two-point positions are $(z_1,z_2)=(1.3+0.1i,0.8+0.2i)$ and $(1.55+0.3i,0.91-0.1i)$. These are the first two insertions of the original four-position configurations.

## Stress coverage was extended exactly

The 15 larger pairs previously had Cartan-only plotted banks. For this addition, their canonical two-point stress recipes were constructed explicitly. The direct stress is the recursive Wakimoto stress. The parent stress is

```math
T_B=T_{SU(Nk)_1}-T_{SU(k)_N}.
```

Here $N$ is the physical rank parameter and $k$ its level. The denominator stress uses the full affine current normal product, with the same finite-regulator prescription as the original 14 core/control pairs. It has not been replaced by a Cartan stress or by the alternative physical-current Sugawara expression.

Only the parent matrix entries required by the denominator are constructed. Contractions are omitted only when the **complete finite-width** one-position moment of an unmatched species is exactly zero. This preserves non-Gaussian terms such as the finite-width moments of $p^2q^2$ and $q^4$, where $p,q$ denote elementary ghost fields. The [construction report](stress_work/README.md) explains the exact reduction. All 28 direct/parent recipes from the original 14 pairs match their frozen counterparts as rational dictionaries. The largest case, $(N,k)=(3,8)$, constructs 903,847 coset-stress monomials before exact reduction. All 29 stress pairs took 392.16 seconds on CPU.

This extension establishes the stated stress two-point descendants for the larger pairs. It does not establish a larger full non-Cartan color-tensor bank, higher-point stress bank, or raw-observable covariance matrix.

## Numerical observations

The Cartan derivative biases retain the exact parent/direct factor $k^2$ at matched alpha and width. Their inverse-width bias is proportional to $1/m$, so their alpha minima do not move with width. Differentiation changes the alpha dependence of the coefficient itself. For the 14 supported root-current pairs, the complete descendant bias instead equals $k$ times the direct bias, and also contains only $1/m$. These are exact rational identities of the evaluated finite bank, not an arbitrary-rank theorem. The [86 exact checks and configuration-dependent minima](current_scaling/results.json) record both current orders.

For example, the following grid minima use $(N,k)=(3,4)$ and the first position configuration. They are minima of each panel on its own 301-point alpha grid, not a certificate of a continuous or universal optimum.

| Observable | Direct alpha, all widths | Parent alpha at $m=1$ | Parent alpha at $m=262144$ |
|---|---:|---:|---:|
| $\partial J[H_0]\,\partial J[H_0]$ | 0.25333 | 0.25333 | 0.25333 |
| $\partial^2J[H_0]\,\partial^2J[H_0]$ | 0.84000 | 0.84000 | 0.84000 |
| $\partial T\,\partial T$ | 0.84000 | 0.64000 | 0.82667 |
| $\partial^2T\,\partial^2T$ | 1.44000 | 1.18667 | 1.25333 |
| $\partial J[E_{01}]\,\partial J[E_{10}]$ | 0.88000 | 0.88000 | 0.88000 |
| $\partial^2J[E_{01}]\,\partial^2J[E_{10}]$ | 1.18667 | 1.18667 | 1.18667 |

Parent stress biases retain higher inverse-width powers. Their interference can move the alpha minimum, and a small-width cancellation need not persist at larger width. In this example the optimized parent $\partial T\partial T$ error is about $3.378$ at $m=1$, compared with the direct error $18.204$; at $m=262144$, the respective errors are $5.352\times10^{-4}$ and $6.944\times10^{-5}$. This is an observable-specific comparison of deterministic mean biases, not a stochastic cost result.

The derivative order also changes sensitivity to high momenta. Consequently these plots should not be read as a universal architecture ranking. Alpha and width choices depend on the physical observables and on the finite regulator. All earlier atlas panels and their data remain unchanged.

## Two examples

![First root-current derivatives for N=4, k=2](rendered/figures/N4_k2_dJE_dJF_config1_comparison.png)

First root-current derivatives for $(N,k)=(4,2)$, configuration 1. Each A/B panel contains an evaluated 301Ã—301 array with common physical normalization and color scale. The two mean biases differ by the exact factor $k=2$ for this observable.

![Second stress derivatives for N=3, k=8](rendered/figures/N3_k8_d2T_d2T_config1_comparison.png)

Second stress derivatives for $(N,k)=(3,8)$, configuration 1, including the new $SU(24)$ parent construction. Each panel is an evaluated 301Ã—301 array. White curves show the grid minima; the surrounding tolerance band includes the local empirical numerical floor. This example shows a width-dependent parent minimum and a different preferred alpha from the direct representation.

## Verification and uncertainty

The immutable [protocol](PROTOCOL.json) was written and hashed before numerical assembly. Its source hashes identify the original recipes, finite law, exact derivative transformation, and coefficient engine.

- Twelve exact small-rank checks differentiate the elementary field polynomials before compilation and recover exactly the same rational descendant recipes. They cover SU(2)/SU(3), Cartan/root currents, stress, and both derivative orders.
- Twenty-four independent real-coordinate finite-difference checks of complete coefficient vectors pass; the maximum scaled discrepancy is $1.128\times10^{-7}$. Seven radial checks, including high harmonics and zero waves, have maximum discrepancy $2.495\times10^{-8}$. These are finite-difference checks, not the integration error estimates.
- Eleven stress-construction tests pass, including all-core exact matching, non-Gaussian single-position support, identity controls, and large-denominator tracelessness.
- An independent array evaluator reproduces **all 52,186,176 direct/parent error cells** across the 288 maps, using all retained powers and independent summation. Every minimum, numerical floor, and near-optimal mask matches. The largest scaled coefficient replay difference is $2.329\times10^{-13}$; the largest scaled map difference is $8.448\times10^{-15}$.
- Every array has exactly 301 distinct alpha values and 301 distinct integer widths. All 29 exact Cartan controls and both $k=1$ identity controls pass. No integration cell or alpha minimum is marked failed or unresolved.

Coefficient integration compares Gauss orders 32 and 40 on intervals no longer than 0.35, then order 48 with half that interval length. The finest result is saved. The maximum scaled discrepancies are $1.669\times10^{-12}$ and $1.749\times10^{-12}$; the maximum scaled floor including cancellation/summation allowance is $1.952\times10^{-11}$. A scaled coefficient quantity uses denominator $\max(1,|c|)$, with $c$ the relevant coefficient. Floors combine refinement discrepancies with floating-point term-sum allowances. They are empirical numerical indicators, not rigorous integration intervals or statistical confidence intervals. All reported grid minima lie inside the tested alpha domain, but the finite grid does not locate a continuous optimum exactly.

[Mathematical checks](verification_math/results.json), [complete array checks](verification_arrays/results.json), and [stress source hashes](stress_work/MANIFEST.json) provide the numerical details. The main 29-pair coefficient-and-grid run took 89.11 seconds on CPU. Live Progress Relay connection and bounded final flush were verified for the actual pilot, full numerical run, and verification commands. Eleven offline lifecycle checks passed. Viewer display has not been confirmed on the user's behalf.

## Files and reproduction

The gallery embeds previews and links standalone PNG/PDF panels, comparisons, saved arrays, and separate per-pair figure/data downloads. Numerical archives retain coefficient files and every evaluated cell. Figure archives retain all four figure layouts and the plotted minima/dominance arrays. Extract derivative archives alongside the existing index; their entries already include the `derivatives/` directory.

Run the following from the repository root, with the existing CPU virtual environment and Progress Relay environment variables. Reproduction uses a fresh output directory so completed data are not overwritten.

```powershell
$atlas = 'level-rank-metric/same_theory/multirank/width_alpha_atlas'
$derivatives = "$atlas/derivatives"
.venv/Scripts/python.exe "$derivatives/stress_work/stress_recipes.py" --pairs all --output "$derivatives/stress_reproduced"
.venv/Scripts/python.exe "$derivatives/run_derivatives.py" --stress-bank "$derivatives/stress_reproduced/recipes.pkl" --output "$derivatives/reproduced"
.venv/Scripts/python.exe "$atlas/plot_atlas.py" --input "$derivatives/reproduced/data" --output "$derivatives/reproduced/rendered" --workers 8
.venv/Scripts/python.exe "$derivatives/verification_arrays.py" --input "$derivatives/reproduced" --output "$derivatives/verification_reproduced"
.venv/Scripts/python.exe "$derivatives/verification_math.py" --output "$derivatives/verification_math_reproduced"
```

The gallery and bundle commands for the saved production calculation are:

```powershell
.venv/Scripts/python.exe "$derivatives/package_derivatives.py" --kind data
.venv/Scripts/python.exe "$derivatives/package_derivatives.py" --kind figures
.venv/Scripts/python.exe "$derivatives/gallery_extension.py" --catalogue "$derivatives/bundles/catalogue_data.json" --catalogue "$derivatives/bundles/catalogue_figures.json"
.venv/Scripts/python.exe "$derivatives/browser_verify.py" --output "$derivatives/browser_verification"
.venv/Scripts/python.exe "$derivatives/verify_figures.py" --gallery "$atlas/index.html" --output "$derivatives/verification_figures"
.venv/Scripts/python.exe "$derivatives/package_gallery.py" --output "$derivatives/gallery_bundles_final" --max-mb 120
```

Existing bundle names and completed verification directories are protected from replacement. Choose fresh output paths for repeated packaging/verification; the gallery extension itself replaces only its two marked additions and preserves the previous gallery outside them.


## Final figure and gallery checks

All 2,304 new PNG/PDF exports passed file-integrity and square-axis checks. The verifier checked 9,159 local links in the combined gallery and the saved plot minima, masks and dominance arrays. An isolated CPU browser decoded all 294 new preview uses (288 map cards plus six featured examples), exercised the pair/current/stress filters and direct anchors, and confirmed the 797 original maps remain present. The gallery is 63,066,152 bytes; [COMPLETION.json](COMPLETION.json) records its hash. Rendering all derivative figures took 753.47 seconds using eight CPU workers. The 29 numerical and 29 figure archives total 1,497,763,289 bytes and passed ZIP integrity checks.

See [figure verification](verification_figures/checks.json), [browser verification](browser_verification/results.json), and [gallery coverage](gallery_coverage.json). These final commands also verified live relay connection and bounded flush.

The combined offline gallery and reproduction ZIP is approximately 103 MB. Its first packaging attempt exceeded the initial 100 MB convenience limit after passing integrity checks; the final command uses a 120 MB limit and retains the complete content. This ZIP is a release download, not an ordinary Git blob.
