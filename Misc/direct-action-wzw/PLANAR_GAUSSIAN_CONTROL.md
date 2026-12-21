# Planar Gaussian controls and metric-stress repair

This calculation isolates regulator and estimator errors before interpreting interacting SU(2) samples. It is a direct tangent-network control. It does not establish a finite-level WZW central charge.

The main result is that a wrong pole coefficient can persist with the Gaussian measure integrated exactly. The dominant defect in the coarse diagnostic is the derivative footprint. A subsequent operator audit distinguished two finite-cutoff composites. The true metric stress is noisier, which motivated an executed integration-by-parts variance remedy.

## Ensemble and normalization

The worldsheet is a square of side $L$, triangulated with spacing $h=L/n$. There are $d=3$ real coordinate networks with interior nodal features and zero Dirichlet boundary values:

```math
u^a(x)=\sum_i\theta_i^a\phi_i(x),\qquad
S_0=\frac{k}{4\pi}\sum_a(\theta^a)^T K_D\theta^a,\qquad
C=\langle\theta^a(\theta^a)^T\rangle_0=\frac{2\pi}{k}K_D^{-1}.
```

The coefficient measure is therefore fixed by the quadratic action. Independent samples draw standard Gaussian coefficients and multiply them by a Cholesky factor of $C$. In the legacy convention $-\operatorname{tr}(t_at_b)=\delta_{ab}/2$, the algebra coordinate $w^a$ is related by $u^a=w^a/2$. This reproduces the legacy quadratic action and stress normalization; no missing factor was found in that limit.

Let $D_f=(\partial_x-i\partial_y)/2$ denote the derivative on face $f$ in the common plane frame. A traceless metric source with $\delta g^{xx}=\epsilon$, $\delta g^{yy}=-\epsilon$, and $\delta g^{xy}=-i\epsilon$ gives

```math
T_f=-\frac{\pi}{\operatorname{Area}(f)}
\frac{\partial S_0}{\partial\epsilon_f}
=-k\sum_a(D_fu^a)^2.
```

The independent test determines gradients by solving affine interpolation problems in physical coordinates. It then differentiates the sourced action numerically. This fixes the factor $1/2$ in the complex derivative without a central-charge benchmark.

## Operator audit and executed repair

The first two runs averaged derivatives before squaring them. This is a separate shrinking-footprint composite. It is not the exact finite-element metric stress. An independent agent identified this distinction, which was also found during implementation review. The earlier interpretation is invalidated; its raw data and frozen protocols are preserved.

The corrected operator first squares each face derivative and then smears the stress. The weights $W_{pf}$ average each cell's two equal-area faces and interpolate cell-centre values at fixed physical probe positions:

```math
T_p=\sum_fW_{pf}T_f,\qquad \sum_fW_{pf}=1.
```

Both operator prescriptions have the same smeared current. Their stress correlators differ at finite cutoff. For the corrected operator, Wick's identity gives

```math
F_{fg}=D_f C D_g^T,\qquad
\langle T_pT_q\rangle_{0,\mathrm{conn}}
=2k^2d\sum_{f,g}W_{pf}W_{qg}F_{fg}^{\,2}.
```

The transpose is ordinary, without complex conjugation. The formula is evaluated from the inverse stiffness matrix. No exact CFT correlator enters it.

The helper probe_face_weights(surface, points) returns $W$. The helper smear_local_face_stress rotates legacy local-frame face stresses and then applies $W$. New SU2Plane HMC stresses are already expressed in the global frame and must instead be multiplied by W.T directly. Applying the rotation helper to them would rotate the frames twice.

## Frozen tests and measured coefficients

Every experiment writes and hashes its configuration before evaluating its observables. The prescribed separations are $r=0.75,1,1.5$, with angles $0,\pi/4,\pi/2,3\pi/4$ and five fixed bulk centres. The complex coefficient $A$ is fitted without a prior:

```math
\langle T(z)T(0)\rangle_{\mathrm{conn}}\simeq\frac{A}{2z^4}.
```

Geometric eligibility requires $r/h\geq4$ and distance to the boundary at least $2r$. Angular spread and pole residual must be below 10%; cutoff changes must be below 5%. Comparisons use common eligible physical pairs. Geometric eligibility is a screening condition, not sufficient evidence for scaling.

The initial derivative-first composite at $L=8$ gave all-pair coefficients $0.57515$, $3.20525$, and $2.86849$ for $n=12,24,36$, with relative pole residuals $0.689$, $0.0662$, and $0.0290$. These are exact Gaussian integrals. At fixed $h=1/3$, increasing $L$ from 8 to 12 and 16 changed the coefficient by less than $7.2\times10^{-6}$ relatively. This separates the dominant ultraviolet defect from a box-size effect in that diagnostic.

Two independent 8192-sample Gaussian ensembles at $n=12$ gave real coefficients $0.58986\pm0.01394$ and $0.57287\pm0.01224$. They recover the wrong finite-cutoff value $0.57515$. Increasing the sample count would not repair its pole shape.

![Gaussian cutoff and current-angle diagnostics](output/direct_wzw/planar_gaussian_control_v1/gaussian_planar_control.png)

For the corrected metric stress, the common $r=1.5$ window gives:

| Mesh at $L=8$ | Coefficient $A$ | Relative angular spread |
|---|---:|---:|
| $n=24$ | 2.95619 | 8.43% |
| $n=36$ | 2.90863 | 3.47% |
| $n=48$ | 3.07686 | 5.49% |

These deterministic coefficients have a cutoff spread, not a Monte Carlo error. On this identical window shared by all three meshes, the $n=36$ to $n=48$ change is 5.47%, which fails the frozen 5% cutoff-stability tolerance. A separate pairwise comparison using $r=1,1.5$ gives a smaller 3.07% change, but it is a different fit range and cannot replace the all-mesh result. The additional all_mesh_common_window_audit.json records this correction explicitly.

The shortest $n=48$ separation has $r/h=4.5$ but still fails the angular gate, with 18.3% spread. It was not discarded after comparison to a preferred coefficient. No accepted all-pair central charge is reported.

![Metric stress and the alternative composite](output/direct_wzw/planar_metric_control_v3/metric_stress_comparison.png)

The near-three controlled coefficients have a separate Gaussian explanation. Integrating the defining inverse-Laplacian equation around a small circle gives the local singularity $C(x,y)\sim-k^{-1}\log|x-y|$. Differentiating its two arguments and applying Wick's identity gives pole coefficient $d$, the number of independent coordinate networks. This conclusion follows after fixing the estimator and from the Gaussian action alone. It supplies no finite-level WZW result.

The corrected direct-sample metric stress has substantial variance. In the eligible $n=24$, $r=1.5$ window, independent 8192-sample estimates have real parts $11.45\pm6.55$ and $-2.99\pm5.99$, while the exact finite-regulator coefficient is $2.95619$. The imaginary parts are also noisy. This diagnoses estimator variance under a known, independently sampled measure. It does not justify fitting the shorter ultraviolet-contaminated points instead.

## Mesh-origin diagnosis

A further frozen experiment changes one assumption: the five sparse centres are replaced by a fixed $5\times5$ grid of 25 equally weighted physical centres in the same square. The separation remains $r=1.5$ and all four angles are retained. Meshes $n=24,36,48$ are followed by a held-out $n=32$ calculation, with no coefficient target.

| Mesh | Origin-averaged metric coefficient $A$ | Angular spread |
|---|---:|---:|
| $n=24$ | 3.05068 | 11.39% |
| $n=36$ | 3.00594 | 5.90% |
| $n=48$ | 3.02859 | 4.24% |
| held-out $n=32$ | 3.03395 | 7.66% |

Every pairwise coefficient change is now below 1.5%, including the held-out mesh. This supports the phase of sparse probe footprints relative to the mesh as the source of the earlier cutoff oscillation. It does not remove all discretization effects: the $n=24$ angular spread still fails the frozen 10% tolerance. The other three angular checks pass. The whole grid is therefore not declared successful, and neither threshold was relaxed.

![Fixed physical origin averaging](output/direct_wzw/planar_origin_control_v4/origin_average_control.png)

The new direct_wzw_origin_control.py uses the existing exact action covariances and independently inverts the held-out mesh stiffness. Protocol, raw arrays and results are saved in output/direct_wzw/planar_origin_control_v4. Reproduce with a fresh output:

```powershell
python direct_wzw_origin_control.py --source output/direct_wzw/planar_gaussian_refinement_new --output output/direct_wzw/planar_origin_control_new
```

## Gaussian-Poisson variance remedy

For whitened real coefficients $q$ and the full complex action $S$, define $L_0=\Delta-q\cdot\nabla$ and $L_S=\Delta-\nabla S\cdot\nabla$. For ordinary complex-symmetric matrices $A,B$, let

```math
O_0=(q^TAq)(q^TBq),\qquad
C_4=2\operatorname{tr}(A)B+2\operatorname{tr}(B)A+4(AB+BA),
```

```math
f=-\frac14O_0-\frac18q^TC_4q,\qquad
E_0=\operatorname{tr}(A)\operatorname{tr}(B)+2\operatorname{tr}(AB).
```

Direct differentiation gives $L_0f=O_0-E_0$. Under vanishing weighted boundary flux, $\langle L_Sf\rangle_S=0$, so

```math
O_{\mathrm{cv}}=O_{\mathrm{full}}-O_0+E_0
+(\nabla S-q)\cdot\nabla f
```

has the same expectation as $O_{\mathrm{full}}$. For one-point quadratic observables, use $f=-q^TAq/2$ and $E_0=\operatorname{tr}(A)$. Connected subtraction must still be performed jointly with phase reweighting in every jackknife replicate.

The auxiliary Gaussian moments are derived from the regulated quadratic action. They are not exact WZW inputs. The full action score, including the WZ phase and Haar measure, completes the identity. Omitting it would bias the estimator toward the auxiliary theory.

For an ideal full-rank exponential-coordinate network restricted to principal SU(2) node balls, the parameter domain is compact and the Haar density vanishes quadratically at a generic cut-locus face. Polynomial control functions have zero weighted boundary flux under the stated smooth-interior assumptions. This does not automatically apply to flat coordinate measure, another target chart, or arbitrary clipping boundaries.

The initial new SU2 code used a wall at $\pi-10^{-8}$ and excluded interpolation norms below $10^{-8}$. Those artificial walls have nonzero density, so exact zero-flux claims do not apply to that clipped numerical prescription. The production audit reported the issue to the main implementation, which is removing those cutoffs for independent validation. Earlier pilot data must retain their actual cutoff provenance and measured distance-to-boundary scope. Pointwise quadrature distances do not certify the entire interpolated face.

A separate compact toy used

```math
J(sq)=\left(\frac{\sin(sq)}{sq}\right)^2,\qquad |q|<\frac{\pi}{s},
\qquad S=\frac{q^2}{2}+\frac{\lambda q^4}{4}-\log J(sq)+i\eta q^3.
```

For the observable $q^4+0.025q^6$, the frozen grid used $s=0.15,0.35$, $\lambda=0,0.01$, and $\eta=0,0.02$. Independent 128- and 256-node Gauss-Legendre calculations agree. Original and controlled means differ by at most $8.9\times10^{-16}$ in the finer quadrature. The iid variance of the complex reweighted ratio, including denominator fluctuations, decreases by factors 12.76–257.69. This supports the identity and variance remedy in the tested toy; interacting WZW performance is a separate experiment.

An additional audit compares the optimized production MetricStein implementation to dense quadratic forms assembled from independent physical-coordinate affine derivatives. It verifies the factor of three from the coordinate networks, global frames, ordinary complex contractions, and the full score correction. The Gaussian limit has zero variance to roundoff. A deliberately omitted imaginary score in an independent complex-phase quadrature changes the mean by more than one, while the complete correction agrees within $10^{-11}$. This negative control demonstrates that replacing WZW data with a Gaussian moment would be detectable.

## Files, evidence and commands

The three control modules are direct_wzw_planar_control.py, direct_wzw_metric_control.py, and direct_wzw_stein_control.py. The derivative-first diagnostic remains available as an explicitly different composite. Production code direct_wzw_stein.py was written by the main implementation and independently audited here. The four corresponding test modules contain 24 checks; all passed. The PNG figures from the Gaussian and origin-average runs were visually inspected. PDF companions were saved from the same plotting calls. Runtime versions and CPU device records are in each saved summary.

Original protocols and raw evidence are preserved in output/direct_wzw/planar_gaussian_control_v1, planar_gaussian_refinement_v2, planar_metric_control_v3, and stein_control_toy_v1. In the first two directories, the frozen operator descriptions retain the audited wording so provenance is not rewritten; the interpretation is corrected in this note and current source documentation.

Reproduce in new output directories:

```powershell
python -m unittest test_direct_wzw_planar_control test_direct_wzw_metric_control test_direct_wzw_stein_control test_direct_wzw_stein -v
python direct_wzw_planar_control.py --output output/direct_wzw/planar_gaussian_control_new
python direct_wzw_planar_control.py --output output/direct_wzw/planar_gaussian_refinement_new --protocol planar_gaussian_refinement_protocol.json
python direct_wzw_metric_control.py --source output/direct_wzw/planar_gaussian_refinement_new --output output/direct_wzw/planar_metric_control_new
python direct_wzw_stein_control.py --output output/direct_wzw/stein_control_toy_new
```

The finite Gaussian identities and the compact integration-by-parts toy are DERIVED_UNDER_STATED_ASSUMPTIONS and NUMERICALLY_SUPPORTED_IN_TESTED_REGIME. The finite-level WZW central-charge extraction remains UNRESOLVED. The next experiment is the independent interacting test of the audited full-score control variate, preserving the fixed physical probes and common-window checks.
