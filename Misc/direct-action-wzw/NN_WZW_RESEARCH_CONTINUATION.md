# Direct NN-WZW: continuation and diagnostics

## Resumed geometric-action repair (10 September 2026)

The direct normalized-matrix NN now has an adaptive geometric kinetic integral and a WZ phase evaluated in two safe target charts. The field itself is unchanged by spatial subdivision. Fifteen targeted tests pass, including independent matrix and phase variations, the kinetic gradient, an odd-level pole crossing, and two conditioning failures found during review. The numerical convergence checks are error indicators, not rigorous global integration bounds. See [the derivation and audit](GEOMETRIC_ACTION_REPAIR.md).

The frozen [fourteen-field replay](output/direct_wzw_followup/geometric_wz_validation_v1/summary.json) passes on six pole-family configurations and eight predetermined saved configurations. At the exact pole crossing, the geometric kinetic action is $467.4380526$, while the old order-five value tends to $547.8115280$. The WZ representative is $\Gamma=\pi$ and its curvature derivative is finite. Changing only the phase would miss the kinetic-action discrepancy.

A separate [256-field diagnostic](output/direct_wzw_followup/su2_hmc_validation_k32_n8_q5/geometric_reweight_v1/summary.json) uses the middle state of each of 64 equal temporal bins in each of four chains. Its source and selection were frozen before evaluation. Every selected geometric integral converged. The measured kinetic difference lies between $-5.2242\times10^{-4}$ and $-1.4450\times10^{-6}$, and the largest phase change is $9.8415\times10^{-6}$. The importance weight includes both changes:

```math
w=\exp[-(S_{\mathrm{kin}}^{\mathrm{geo}}-S_{\mathrm{kin}}^{Q})]\,
\exp[-ik\Gamma^{\mathrm{geo}}].
```

At separation $1.5$, the geometric-minus-old unpaired complex matrix correlator is $-2.5365\times10^{-7}-4.8890\times10^{-8}i$. The observed paired real block errors are $1.3220$, $1.3447$ and $1.5280$, in units of $10^{-7}$, at retained-sample block lengths 4, 8 and 16. These small changes describe the selected archive. They do not bound unobserved tails: the order-five proposal can give importance weights with an unbounded second moment near an old quadrature point. Direct sampling of the geometric positive action is required for an independent ensemble comparison; the one-node control below now passes. No central charge or continuum normalization follows from this diagnostic. Independent explicit-matrix and literal-block replay passes: correlators agree within $1.7\times10^{-15}$ and covariance entries within $2.0\times10^{-18}$. Alternate order-25/37 quadrature on the largest kinetic correction agrees with the new integral within $1.2\times10^{-13}$.

A new [direct geometric sampler](GEOMETRIC_METROPOLIS.md) passes its independent one-free-node control. Four chains retain 8192 fields after 512 warmup sweeps each. The three measured moments agree with the radial integral derived from the same NN kinetic action within $0.78$ standard errors; split $\widehat R$ is $1.0098$--$1.0108$ and ESS is $555$--$563$. Independent replay verifies every one of the 10240 proposals and acceptance decisions. A separate $n=4$, $k=8$ smoke run retains 128 fields, with every geometric WZ phase converged. Its short chains do not establish equilibrium or an interacting observable estimate.

The cache audit repaired a history-dependent numerical action before sampling: every face must keep its own first converged value. A later arithmetic guard detects nonfinite total actions before a transition is counted. All previous transitions satisfy the guard, and a new short run reproduces its earlier arrays bitwise. All original source snapshots remain preserved. The final relevant regression suite passes 69 tests on CPU.

The representation audit also identifies an analytical advantage of principal exponential interpolation: convexity keeps the whole affine logarithm inside $|u|<\pi$, and its north-potential pullback is regular, with coefficient $(2r-\sin2r)/(4\pi r^3)$. This avoids normalized-affine raw zeros within that field space, while the previously measured finite left/right symmetry defect remains. See [the explicit derivation and endpoint audit](GEOMETRIC_ACTION_REPAIR.md).

Resumed work uses the project virtual environment and runs on CPU.


**New audit qualification.** Fixed quadrature of the north-chart WZ potential introduces sensitivity near its omitted point; the code also contains a $10^{-12}$ numerical floor there. The reported score-control gains are empirical block variances of the saved regulated ensembles. Global, floor-independent WZ and Stein claims require the geometric repair currently recorded in [RESEARCH_STATE.md](RESEARCH_STATE.md). Bounded field correlators remain results of the stated quadrature-regulated phase. The earlier raw evidence is retained.

This report continues [the first implementation report](NN_WZW_DIRECT.md) under the [research specification](DIRECT_NN_WZW_SPEC.md). The archived calculations are retained. Their rejected pole coefficients are not measurements of a WZW central charge. The current work isolates those failures, compares two direct field regulators, reduces estimator variance, and derives the interpolation term missing from the finite current Ward comparison. The full research program remains open.

The conventions and restart commands are maintained in [RESEARCH_STATE.md](RESEARCH_STATE.md). The interacting SU(2) archives retain frozen protocols, source snapshots, raw coefficients and observables. The Gaussian controls retain their protocols and finite-regulator arrays. [RESEARCH_EVIDENCE.jsonl](RESEARCH_EVIDENCE.jsonl) records the scope of each claim. A [LaTeX working report](paper_direct_working/nn_wzw_direct_working.tex) collects the mathematical exposition; it is not a final certification.

## What failed in the earlier calculation

`reproduce_direct_wzw_prior.py` recomputes the connected correlator with explicit loops, deletes blocks independently, and solves the fit normal equations independently. It reproduces the archived long-run pole coefficient as $0.7820846\pm0.0112053$, with reduced $\chi^2=64.2747$. The fit is rejected. Its covariance has rank 15 for 16 real data components. Changing the block length from 128 to 64 gives $0.4082830\pm0.0383136$ from the same samples. This change measures estimator instability, not a change in the theory.

The eight separations had lengths from one to $2\sqrt{2}$ lattice spacings on a very small torus. They did not separate the cutoff from the volume. An independently assembled finite Gaussian theory already fails the planar quartic-pole fit, with no Monte Carlo error. A second calculation using the torus Fourier eigenvectors reproduces that finite Gaussian result to $3\times10^{-13}$. Increasing the sample count cannot remove this regulator effect.

![Independent reproduction of the earlier failure](output/direct_wzw_followup/prior_failure_diagnosis.png)

The old noncompact negative-action family was also reproduced. For the compact-continuation sign of the trace form and $H=\operatorname{diag}(1/2,-1/2)$, the direct matrix network $g=\exp(sfH)$ has vanishing WZ term and

```math
S_{\mathrm{kin}}=-\frac{k s^2}{16\pi}\int_\Sigma |df|^2.
```

This falsifies that real positive-weight sampling prescription. It does not rule out other integration cycles or the noncompact WZW theory. The infinite target zero-mode volume is a separate issue: its factorization requires an invariant action and measure. A constant-field submanifold alone does not prove divergence.

## Direct compact field and measure

Use $g=q_0\mathbf 1+i q_a\sigma_a$, with $q_0^2+q_aq_a=1$. The domain is a square of side $L$, with identity Dirichlet data as an infrared regulator. This boundary condition specifies the current numerical variational problem; it does not establish a general boundary WZW construction.

Let $\lambda_v(x)$ be the piecewise affine nodal features. Two field spaces are available:

```math
g_{\exp}(x)=\exp\!\left(i\sum_v\lambda_v(x)u_v^a\sigma_a\right),
\qquad
q_{\mathrm{norm}}(x)=
\frac{\sum_v\lambda_v(x)q_v}{|\sum_v\lambda_v(x)q_v|}.
```

The normalized quaternion network is equivariant under constant left and right multiplication because these act orthogonally on $\mathbb R^4$. The fixed-boundary ensemble itself retains only transformations preserving its boundary values. The exponential interpolation does not have this finite-resolution equivariance. These are distinct field regulators. Exponential and Cayley coordinates for the same nodal quaternion are, instead, changes of sampling coordinates.

For the exponential chart, $q_v=(\cos r_v,\operatorname{sinc}(r_v)u_v)$, where $\operatorname{sinc}(r)=\sin r/r$ and $r_v=|u_v|<\pi$. Its Haar pullback is

```math
d\mu(q_v)=\frac{1}{2\pi^2}
\left(\frac{\sin r_v}{r_v}\right)^2d^3u_v.
```

For Cayley coordinates $v$, $q=((1-|v|^2)/(1+|v|^2),2v/(1+|v|^2))$ and the Haar density is $4/[\pi^2(1+|v|^2)^3]$. Flat measure on the unbounded Cayley chart is rejected. It need not define a normalizable ensemble. A bounded exponential chart with flat density is available only as an explicitly altered measure.

The coefficient network is $u_v=B_{vm}\theta_m$. All interior modes are retained. The matrix $B$ is square and invertible on those nodes, so its constant Jacobian cancels in normalized expectations. There are no unaccounted coefficient fibres in this construction. With $K_D$ the Dirichlet stiffness matrix, $B B^T=(2\pi/k)K_D^{-1}$ in exponential coordinates. The quadratic action is then $\theta^T\theta/2$. This choice preconditions sampling; it does not supply a WZW correlation function.


## Deterministic comparison of the two field spaces

`direct_wzw_interpolation_benchmark.py` compares the exponential and normalized-quaternion networks at $n=8,16,32$, with $L=8$, matched nodal group matrices and the same triangle quadrature of order five. The reference is a smooth directly differentiated matrix field $g=\exp(iu_a\sigma_a)$, where

```math
u=0.45\cos\frac{\pi x}{L}\cos\frac{\pi y}{L}
\left(\sin\frac{2\pi x}{L},\ \sin\frac{2\pi y}{L},
0.7+0.2\cos\frac{2\pi(x+y)}{L}\right).
```

It has identity boundary values and a nonzero local WZ density. At $k=8$, reference tensor quadratures of orders 64 and 96 give $S_{\mathrm{kin}}=2.26386909$ and $\Gamma=0.02705381$; their complex actions differ by $6.7\times10^{-15}$. This is a deterministic approximation test, not an ensemble or correlator measurement.

| Mesh $n$ | Exponential relative $L^2$ error | Quaternion relative $L^2$ error | Exponential relative $H^1$ seminorm error | Quaternion relative $H^1$ seminorm error |
| --- | ---: | ---: | ---: | ---: |
| 8 | 0.024363 | 0.023711 | 0.34523 | 0.33977 |
| 16 | 0.006302 | 0.006112 | 0.17676 | 0.17370 |
| 32 | 0.001589 | 0.001540 | 0.08891 | 0.08734 |

The norms use the matrix Frobenius norm and both Cartesian derivatives. Both networks converge on this field. At $n=32$, their absolute complex-action errors are 0.01090 and 0.01051. The normalized-quaternion network is slightly more accurate here.

A separate test transforms generic values on every node, including the boundary. Normalized-quaternion interpolation preserves global left/right multiplication to $5\times10^{-16}$ in both fields and derivatives. Exponential interpolation has maximum matrix-field defects 0.03965 and 0.03602. This tests the interpolation map; it does not assert a symmetry of the identity-boundary ensemble.

There is also a useful counterexample to universal superiority. For the affine commuting field $u_3=0.07(x+2y+0.3)$, the exponential network agrees with the independent diagonal matrix formula to $3.2\times10^{-16}$. The normalized-quaternion field has error $1.46\times10^{-4}$. Choosing a representation therefore involves its symmetries and the fields being approximated, as well as evaluation cost. The complete benchmark took about two seconds on CPU; its local timings are descriptive and were not measured under controlled hardware load.

The [v2 archive](output/direct_wzw_followup/interpolation_benchmark_v2/summary.json) contains the frozen protocol, source snapshots and raw field/derivative arrays. Five independent tests compare matrix exponentials, spatial finite differences, the radial matrix three-form, and the production NN field spaces. The v1 archive is retained: its same-node diagnostic was tautological and was replaced in v2 by actual vertex evaluation against an independent scalar matrix exponential. The field, action and error formulas did not change.

## Action, WZ term and observables

Write $g^{-1}dg=i a_a\sigma_a$. Direct matrix multiplication gives $a=q_0\,dq-q\,dq_0+q\times dq$. We use $z=x+iy$, $\partial=(\partial_x-i\partial_y)/2$, and

```math
S_E=\frac{k}{4\pi}\int_\Sigma d^2x\,(a_x^2+a_y^2)+ik\Gamma,
\qquad
\Gamma=\frac{1}{12\pi}\int_B\operatorname{Tr}(g^{-1}dg)^3.
```

For $u=rn$ in the exponential chart, radial integration gives

```math
\Gamma=\int_\Sigma
\frac{2r-\sin 2r}{4\pi r^3}
u\cdot(\partial_xu\times\partial_yu).
```

The coefficient is regular at the identity. It is computed from the group geometry. The WZ phase is included by reweighting the positive Haar/kinetic ensemble; it is never dropped from production expectations.

The target curvature is $H=(\sin^2r/\pi)dr\wedge\Omega_2$. North and south potentials differ by $\Omega_2/2$, whose integral is $2\pi$. An explicit fixed-radius sphere gives extensions differing by $2\pi$ and identical phases at integer $k$. Arbitrary facewise switching between target charts also requires overlap data; the existing single-chart integration is not a full numerical gerbe implementation.

The nonzero Polyakov-Wiegmann check uses independently differentiated matrix fields on a periodic square. It finds $\Gamma[g]=0.04714018$, $\Gamma[h]=-0.00747483$, $\Gamma[gh]=0.06536993$, and cross term $0.02570457$. The residual decreases from $9.5\times10^{-12}$ to machine precision. This checks the sign in

```math
\Gamma[gh]-\Gamma[g]-\Gamma[h]
=-\frac{1}{4\pi}\int_\Sigma
\operatorname{Tr}(g^{-1}dg\wedge dh\,h^{-1})\pmod{2\pi}.
```

Charge variation fixes $J^a=k\operatorname{Tr}((\sigma_a/2)g^{-1}\partial g)=ik a_z^a$. Metric variation fixes the bare tensor $T=-k\,a_z\cdot a_z$. These normalizations use neither a current two-point coefficient nor a central charge. They do not by themselves establish a renormalized conformal tensor. A translation Ward normalization with independent insertions and contour radii is still required for that claim.

## Independent planar Gaussian control

`direct_wzw_planar_control.py` obtains the covariance from the quadratic NN action, $C=(2\pi/k)K_D^{-1}$. It also draws independent Gaussian coefficients and evaluates their network observables. No WZW result is imported.

The first control averaged derivatives before squaring them. Audit found that this is a different composite from the finite-element metric response. `direct_wzw_metric_control.py` implements the corrected order: square the derivative on each face, then smear the face stress to fixed physical probes. For a face derivative matrix $D$ and probe weights $W$,

```math
\langle T_p T_q\rangle_c
=2k^2d\,\big[W\{(DCD^T)\odot(DCD^T)\}W^T\big]_{pq}.
```

Here $d=3$ counts the independently sampled coordinate networks; it is not an input central charge. The transpose and elementwise product are bilinear, without complex conjugation. An independent metric-source variation fixes the derivative factor $1/2$, and direct Gaussian quadrature checks the formula.

The frozen geometric window requires separation at least four mesh spacings and boundary distance at least twice the separation. Angular and refinement tests are additional requirements. On the common physical separation $r=1.5$, the corrected exact Gaussian pole diagnostics are:

| Mesh $n$ | $L$ | Pole diagnostic | Angular spread |
| --- | --- | --- | --- |
| 24 | 8 | 2.95619 | 8.43% |
| 36 | 8 | 2.90863 | 3.47% |
| 48 | 8 | 3.07686 | 5.49% |

The last two differ by 5.47%, exceeding the frozen 5% refinement tolerance. Pairwise fits on different eligible windows must not be substituted for this common-window comparison. This failed common-window test is retained. An explicit ledger amendment corrects the earlier 3.92% maximum and the metric-sampling seeds; the actual seeds were `510619` and `720913`. No tolerance is changed to force agreement.

![Metric-response stress and the alternative composite](output/direct_wzw/planar_metric_control_v3/metric_stress_comparison.png)

With the true metric stress, two independent runs of 8,192 Gaussian networks give very noisy retained-window coefficients, $11.45\pm6.55$ and $-2.99\pm5.99$. Their agreement with the exact finite value is a sampling check, not a precise measurement. This motivates a change of estimator before a large interacting run.

A separately frozen remedy replaces the five sparse centres by 25 equally weighted fixed physical centres on a $5\times5$ grid. The separation stays at $r=1.5$, the volume at $L=8$, and the four angles are unchanged. An additional $n=32$ mesh was held out when choosing this rule:

| Mesh $n$ | Origin-averaged pole diagnostic | Angular spread |
| --- | --- | --- |
| 24 | 3.05068 | 11.39% |
| 36 | 3.00594 | 5.90% |
| 48 | 3.02859 | 4.24% |
| 32, held out | 3.03395 | 7.66% |

All pairwise coefficient changes are below 1.5%, including the held-out mesh. This supports sparse probe positions relative to the mesh as a cause of the earlier oscillation. The $n=24$ angular spread still exceeds the frozen 10% tolerance, so the whole grid remains rejected. These are exact finite Gaussian integrals, without Monte Carlo uncertainty. The protocol, raw arrays and held-out result are in [the origin-control archive](output/direct_wzw/planar_origin_control_v4/summary.json); further details are in [the Gaussian control report](PLANAR_GAUSSIAN_CONTROL.md).


## Variance reduction from the full NN measure

Let $S(\theta)=U(\theta)+ik\Gamma(\theta)$ include the negative log Haar density. For a vector field with vanishing weighted boundary flux,

```math
\langle\mathcal L_S f\rangle=0,
\qquad
\mathcal L_S f=\Delta f-\nabla S\cdot\nabla f.
```

The auxiliary Gaussian operator is $\mathcal L_0=\Delta-\theta\cdot\nabla$. For $O_0=(\theta^TA\theta)(\theta^TB\theta)$, define

```math
C_{AB}=2\operatorname{tr}(A)B+2\operatorname{tr}(B)A+4(AB+BA),
\qquad
f=-\frac14 O_0-\frac18\theta^TC_{AB}\theta.
```

Then $\mathcal L_0f=O_0-E_0$, with $E_0=\operatorname{tr}(A)\operatorname{tr}(B)+2\operatorname{tr}(AB)$. The improved estimator is

```math
O_{\mathrm{imp}}=O-O_0+E_0+
(\nabla S-\theta)\cdot\nabla f.
```

This has the same expectation as $O$. The auxiliary expectation is derived from the finite NN covariance, and the full interacting score supplies the correction. Dropping the imaginary score is biased: an independent complex Gaussian quadrature test detects that error. One-point stress expectations receive their own quadratic control, and connected subtraction is repeated in every jackknife replicate.

The polynomial identity is justified on the principal exponential Haar domain. It is not assumed on a flat-density chart or on the Cayley tail, where polynomial moments can diverge. Early numerical runs used tiny positive chart cutoffs; their samples remain far from those cutoffs, but the ideal zero-flux proof is not literally a proof for a nonzero-density hard wall. The current implementation removes those arbitrary positive cutoffs. Source snapshots distinguish these versions.

`direct_wzw_stein_control.py` tests the identity by independent finite quadrature in a compact complex non-Gaussian toy. Eight cases preserve the mean to $9\times10^{-16}$ and reduce the complex-ratio variance by factors between 12.8 and 258. `direct_wzw_stein.py` applies the same identity to the interacting matrix network. Dense-matrix and independent metric checks audit its optimized quadratic forms.

## Historical order-three sampler checks

`direct_wzw_su2.py` uses Metropolis-corrected HMC in the whitened coefficients. Independent checks include an exact one-free-node radial integral, reversible leapfrog proposals, matrix derivatives, Haar pullbacks and nonzero WZ identities. Numerical acceptance alone is not a physics test.

The first $n=8$, $L=8$, $k=32$ pilot retained 1,024 configurations. Its kinetic autocorrelation time was about 7.8 trajectories. Warmup had lengthened the approximately harmonic trajectory towards a resonance. Capping its whitened duration at 1.8 reduced that time to 1.72 in an independent run of 8,192 configurations, with kinetic ESS 4,775 and split $\widehat R=1.00094$.

The independent run has mean phase $0.80775+0.00832i$. At block length 32, the coarse all-pair pole diagnostic changes from $0.02904\pm0.00152$ with the raw estimator to $0.03094\pm0.00024$ with the control. A paired jackknife gives the controlled-minus-raw real difference as $0.00190\pm0.00168$; these estimates use the same samples. The real variance falls by a factor of 41.7. Block length 64 gives comparable errors. These coarse coefficients are not central charges: there are no geometrically eligible planar pairs on this mesh.

The finite Haar Ward test rotates nodes by $g_v\mapsto g_v\exp(i\alpha f_v\sigma_a/2)$ and evaluates $\langle\delta O-O\delta S_E\rangle$. Independent matrix finite differences reproduce both terms. On the independent run, the broad and local profiles give real Ward residuals $0.0203\pm0.0158$ and $0.0240\pm0.0171$, consistent with zero. Replacing the exact finite action variation by the continuum current expression gives $0.0638\pm0.0153$ and $0.0771\pm0.0165$. The finite nodal residuals are consistent with zero at this precision, while the continuum-current residuals remain significant. At this stage, spatial and quadrature refinement were needed to identify the difference. The completed tests and the derived correction are described below; the finite test alone does not establish continuum restoration.

An independent matrix-quadrature audit replays the first and last retained configuration in each chain using the archived NN features and verified source bytes. It finds order-three errors beyond the declared kinetic and stress tolerances in both the pilot and validation runs. In the validation replay, order three versus independent order seven changes the kinetic action by up to $3.59\times10^{-4}$ relatively and the face-stress vector by $1.74\times10^{-3}$. Independent orders five and seven differ by only $2.31\times10^{-6}$ and $1.30\times10^{-5}$, respectively. Old order-three data are retained. The order-five and spatial-refinement runs proposed at this stage have since completed, as recorded below. These representative checks do not bound every sampled configuration.



![Sampler efficiency, Ward identities, paired variance reduction and fixed-origin Gaussian repair](output/direct_wzw_followup/continuation_diagnostics.png)

The interacting panels use the saved $n=8$, $k=32$, order-three ensembles. Error bars are one block-jackknife standard error. The efficiency ratio accounts for their different retained sample counts. The coarse pole panel has no geometrically eligible planar pairs. The figure is regenerated from saved arrays by `plot_direct_wzw_continuation.py`; [its data record](output/direct_wzw_followup/continuation_figure_data.json) includes source hashes and the paired estimator covariance.


## Completed quadrature and current-variation repair

The following independent ensembles are complete. Their raw coefficients, metadata and audits are saved in the named directories under `output/direct_wzw_followup`.

| Archive | $n$ | $k$ | Triangle order | Retained configurations | Seed | Mean phase |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `su2_hmc_validation_k32_n8_q5` | 8 | 32 | 5 | 8192 | 2026091211 | $0.80091-0.00023i$ |
| `su2_hmc_refinement_k32_n16_q5` | 16 | 32 | 5 | 4096 | 2026091212 | $0.21845+0.00613i$ |
| `su2_hmc_pilot_k128_n24` | 24 | 128 | 3 | 4096 | 2026091203 | $0.40227+0.00803i$ |

At fixed $k=32$ and $L=8$, both order-five runs pass the declared representative quadrature gates. Comparing their production rule with an independent order-seven rule gives maximum relative kinetic/stress changes $6.18\times10^{-7}/4.21\times10^{-6}$ at $n=8$, and $2.47\times10^{-6}/4.14\times10^{-5}$ at $n=16$. These checks use the first and last retained field of each chain. They do not bound all configurations. The decrease of the mean phase under refinement also remains relevant to subsequent correlator estimates.

Finer quadrature alone does not remove the original current discrepancy. The missing term comes from rotating nodes before normalizing their affine interpolation. Put $r=\sum_v\lambda_v q_v$, $N=|r|$, $q=r/N$, and $P_q=I-qq^T$. Let $R_a$ generate right multiplication by $\exp(i\alpha\sigma_a/2)$. For an affine source $f$ on a face,

```math
\delta_a q=fR_aq+\Xi_{a\mu}\,\partial_\mu f,
\qquad
\Xi_{a\mu}=\frac{P_qR_a}{N}
\sum_v\lambda_v(x)(x_v-x)_\mu q_v.
```

`direct_wzw_current_improvement.py` differentiates this spatial moment directly. Its additional action variation is

```math
\Delta_a[f]=\int_\Sigma d^2x\,
\left[\frac{k}{2\pi}\,\partial_\nu q\cdot\partial_\nu\Xi_{a\mu}
+\frac{ik}{\pi}\,\operatorname{vol}_{S^3}
\big(\Xi_{a\mu},\partial_xq,\partial_yq\big)\right]
\partial_\mu f.
```

The orientation in the second term is the one used for $\Gamma$. The source vanishes on the identity boundary. This correction follows from the finite field map and the action; no coefficient is fitted to Ward data. Independent matrix variations check the kinetic and WZ terms separately.

On all 8192 configurations of the order-five $n=8$ run, compare the two Ward residuals with the same insertion. Their difference is $W_{\mathrm{current}}-W_{\mathrm{Haar}}=O(\delta S_{\mathrm{finite}}-\delta S_{\mathrm{current}})$. At block length 32, its real phase-reweighted mean is:

| Source profile | Original paired difference | After the derived interpolation correction |
| --- | ---: | ---: |
| broad | $0.04561850\pm0.00083395$ | $(1.44\pm1.44)\times10^{-8}$ |
| local | $0.05579652\pm0.00113421$ | $(1.84\pm1.95)\times10^{-8}$ |

The errors are joint delete-block errors of the phase-reweighted means. They must not be confused with uniform bounds on individual fields: the largest remaining configuration variation is $3.60\times10^{-4}$. The [saved ensemble analysis](output/direct_wzw_followup/su2_hmc_validation_k32_n8_q5/current_improvement_ensemble/summary.json) retains both measures of error and the paired arrays. A [statistics-only reanalysis](output/direct_wzw_followup/su2_hmc_validation_k32_n8_q5/current_improvement_ensemble/statistics_v2/summary.json) separates phase validity from contact-ratio validity and retains their joint covariance and influence traces. Independent masked-block sums agree within $4.9\times10^{-15}$; all denominator gates pass for these data. The original arrays and protocol are retained.

A separate replay selects the actual worst order-five configurations for the broad and local profiles, rather than another convenient subset. An independent NumPy calculation differentiates the normalized nodal variation directly, without the spatial-moment kernel or action autograd. The maximum corrected differences for the broad/local profiles fall from $3.60\times10^{-4}/3.05\times10^{-4}$ at order five, to $2.11\times10^{-5}/1.34\times10^{-5}$ at order seven, $1.29\times10^{-6}/8.41\times10^{-7}$ at order nine, and $8.10\times10^{-8}/4.83\times10^{-8}$ at order eleven. The [worst-configuration archive](output/direct_wzw_followup/su2_hmc_validation_k32_n8_q5/worst_configuration_quadrature_v2/summary.json) supports quadrature error as the remaining effect on those fields. Its selection and source copies were fixed before reevaluation; it is a deterministic replay, not a new ensemble.

An independent eight-configuration replay at $n=16$ gives an original maximum variation difference about 0.6125. The correction reduces it to $2.55\times10^{-5}$ at order five and $5.59\times10^{-7}$ at order seven. The [refinement replay](output/direct_wzw_followup/su2_hmc_refinement_k32_n16_q5/current_improvement/summary.json) therefore identifies the interpolation term and resolves the remaining quadrature dependence in the tested fields. This establishes the finite action response. Charge action, holomorphicity and a renormalized continuum current remain independent tests.

## Higher-resolution variance test

The completed $n=24$, $k=128$ ensemble has mean phase about 0.402 and passes its representative action/stress quadrature audit even with the archived order-three rule. This does not reverse the order-three failure at $k=32$: quadrature accuracy depends on the fields being integrated.

The first full-score Stein control reduces the real variance of the geometrically selected stress-pole diagnostic by a factor of 304.7 at block length 32. The real standard error falls from 24.28 to 1.391. The controlled coefficient is

```math
A=(2.066\pm1.391)-i(2.009\pm1.186),
```

where the displayed errors refer separately to real and imaginary components. This remains a poor pole description: the relative residual is 0.925, and the mesh-24 Gaussian angular test already fails. The [saved variance analysis](output/direct_wzw_followup/su2_hmc_pilot_k128_n24/stein_analysis/summary.json) supports estimator improvement, not a central-charge determination. Larger nominal sample counts alone would not resolve these shape and normalization problems.

## Further estimator tests

A second Gaussian Poisson control was derived from the cubic action term and tested on a finite complex Gaussian toy. The harmonic trilinear assumptions are explicit. Independent conditional integration verifies the means at stronger couplings, where the second control performs worse: at cubic coupling $\eta=4$, its complex-ratio variance is about 118 times the first control's variance. It was therefore not added to production. The derivation, weak-coupling improvement and strong-coupling failure are retained in [SECOND_STEIN_CONTROL.md](SECOND_STEIN_CONTROL.md).

An exact symmetry gives a smaller production improvement. In the exponential coefficient network, $\theta\mapsto-\theta$ inverts the group field. The Haar/kinetic sampling measure is even and $\Gamma$ is odd. Pairing the two evaluations gives

```math
N_O(\theta)=\frac{e^{-ik\Gamma(\theta)}O(\theta)
+e^{ik\Gamma(\theta)}O(-\theta)}{2},
\qquad D(\theta)=\cos(k\Gamma(\theta)).
```

The denominator stays signed. The complex spatial stress is not conjugated under target inversion, and reflected fields are not extra independent samples. On the same 4096 $n=24$, $k=128$ configurations, pairing the first Stein estimator gives the geometric pole diagnostic $2.990-1.701i$, with real/imaginary block-32 errors 1.008/0.818. The real variance improves by a further factor of about 1.90. The relative shape residual remains 0.785, so this is still not a central-charge result. The paired difference from the unpaired first control is $0.923\pm0.954$ in the real part and $0.308\pm0.919$ in the imaginary part.

The signed-cosine denominator has effective sample size 2471 and split $\widehat R=1.000775$. Independent masked-block connected ratios reproduce the saved covariance, and finite-input overflow now invalidates an estimate explicitly. The original protocol omitted two dependency hashes; a dated supplement records them without rewriting the frozen protocol. [INVERSION_CONTROL.md](INVERSION_CONTROL.md) gives the complete data and provenance correction.

## Direct matrix-field correlations and a WZ-removed control

The field itself provides a bounded observable independent of the stress fit. Evaluate the normalized quaternion network at each point, then form

```math
F(x,y)=\frac12\operatorname{Tr}\big[g(x)g(y)^\dagger\big]
=q(x)\cdot q(y),
\qquad -1\leq F\leq1.
```

At each separation, $F_r$ averages four angles and five fixed physical centres in the square with $L=8$. No connected subtraction is imposed. Exact target inversion makes this observable even, so the full WZ expectation and the deliberately altered theory without the WZ term are

```math
G_{\mathrm{WZ}}(r)=
\frac{\mathbb E_+[\cos(k\Gamma)F_r]}{\mathbb E_+[\cos(k\Gamma)]},
\qquad G_{\mathrm{removed}}(r)=\mathbb E_+[F_r],
\qquad \Delta G(r)=G_{\mathrm{WZ}}(r)-G_{\mathrm{removed}}(r).
```

Here $\mathbb E_+$ uses the same Haar/kinetic ensemble in both expressions. The change in the action is confined to the negative control. Full and removed estimates are correlated; each delete-block replicate recomputes their paired difference and signed ratio. The table gives $10^3\Delta G$ with one joint block-32 standard error:

| $k$ | Mesh $n$ | Triangle order | Seed | $r=0.75$ | $r=1$ | $r=1.5$ |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 32 | 8 | 3 | 2026091202 | $0.690\pm0.087$ | $1.130\pm0.127$ | $2.245\pm0.219$ |
| 32 | 8 | 5 | 2026091211 | $0.773\pm0.093$ | $1.213\pm0.133$ | $2.278\pm0.225$ |
| 32 | 16 | 5 | 2026091212 | $4.287\pm2.687$ | $4.610\pm2.908$ | $3.780\pm3.444$ |
| 128 | 24 | 3 | 2026091203 | $-0.149\pm0.325$ | $-0.025\pm0.367$ | $0.518\pm0.445$ |

![Paired change in the direct matrix-field correlation after removing the WZ term](output/direct_wzw_followup/field_wz_response.png)

Both independent $n=8$ runs resolve a finite WZ effect, with differences between about eight and ten individual jackknife errors. The three radial values are correlated and are not three independent detections. The $n=16$ and $n=24$ effects remain unresolved at this precision. The $k=128$ panel changes the theory as well as the mesh and is not a refinement test of the $k=32$ theory. These bounded finite-field correlations do not identify a continuum primary or determine a central charge.

All four field archives pass a separate audit using explicit Pauli-matrix products on eight saved configurations and all 120 probe points, agreeing within $6.7\times10^{-16}$. Independent literal-mask means and replicas agree within $1.1\times10^{-14}$, and covariance entries within $1.9\times10^{-17}$, at block lengths 16, 32 and 64. Their `field_correlators_stats_v2` directories record source copies, denominator statistics and the audit results. The [figure data](output/direct_wzw_followup/field_wz_response_data.json) retain raw-array hashes and a further independent block-32 replay. The figure uses separate vertical scales so the unresolved errors remain visible.

## Running and auditing the calculation

All commands below use CPU. The scripts also keep tensor kernels compatible with later acceleration; no discrete GPU is enabled or probed.

```text
python reproduce_direct_wzw_prior.py --output output/direct_wzw_followup/prior_reproduction.json
python direct_wzw_su2.py --output output/direct_wzw_followup/NEW_RUN --n 8 --length 8 --level 32 --triangle-order 5 --samples 2048 --warmup 512 --chains 4 --leapfrog-steps 6 --step-size .25 --seed 2026091211
python direct_wzw_su2_ward.py output/direct_wzw_followup/NEW_RUN --block-size 32
python direct_wzw_stein.py output/direct_wzw_followup/NEW_RUN --block-sizes 32 64
python audit_direct_wzw_su2.py output/direct_wzw_followup/NEW_RUN
python direct_wzw_current_improvement.py output/direct_wzw_followup/NEW_RUN --ensemble
python direct_wzw_field_correlators.py output/direct_wzw_followup/NEW_RUN
python plot_direct_wzw_fields.py
python direct_wzw_interpolation_benchmark.py --output output/direct_wzw_followup/NEW_INTERPOLATION_RUN
python -m unittest test_nn_wzw_direct test_direct_wzw_surfaces test_direct_wzw_statistics test_direct_wzw_experiments test_direct_wzw_representations test_audit_direct_wzw test_direct_wzw_planar_control test_direct_wzw_metric_control test_direct_wzw_stein_control test_direct_wzw_stein test_direct_wzw_su2_theory test_direct_wzw_ward_summary test_audit_direct_wzw_su2 test_direct_wzw_checkpoints test_direct_wzw_interpolation_benchmark test_direct_wzw_current_improvement test_direct_wzw_second_stein_control test_direct_wzw_second_stein_strong_phase test_direct_wzw_antithetic test_direct_wzw_field_correlators test_audit_direct_wzw_worst_current -v
```

The test command lists completed test modules explicitly; a test inventory is not a substitute for the archived execution results. The [source audit catalogue](tmp/continuation_source_audit_catalogue.json) distinguishes syntax checks, independent numerical checks and historical dependencies. Current code also supports deterministic checkpoints; see [HMC_CHECKPOINTS.md](HMC_CHECKPOINTS.md).

Use a fresh output directory for each frozen protocol. The raw archive stores NN weights, features, fields, currents, stress and WZ phases. Replay uses the saved feature matrix; regenerating a degenerate eigenspace is not a portable reconstruction of the sampled network. The statistical analysis never inverts an underdetermined covariance to fit the pole. It uses a fixed unweighted complex fit and block jackknife errors, with blocking and observable-specific mixing checks.

## Remaining claims and dependencies

The planar interacting central charge is unresolved. It needs a stable physical window, adequate phase and autocorrelation statistics, quadrature convergence, independent Ward normalization of the continuum stress, and rejection of altered-theory controls. Agreement of a single coefficient would not suffice.

The additional-group, level-rank, higher-genus, puncture and boundary investigations remain dependent on that benchmark. A valid level-rank test must specify mapped sectors and observables; equality of bare central charges is not a general formulation. A genus-labelled mesh is not by itself a global CFT test. The noncompact continuation also needs an explicit integration cycle and treatment of target zero modes. The $H_3^+$ and Lorentzian $SL(2,\mathbb R)$ models must be kept distinct, and a worldsheet central charge alone is not an AdS/CFT test.

Primary-source convention checks and their equation numbers are recorded in [the derivation review](tmp/compact_derivation_review.txt). They include [Gawedzki, Todorov and Tran-Ngoc-Bich](https://arxiv.org/abs/hep-th/0101170), [Gawedzki and Reis](https://arxiv.org/abs/math/0307010), and [Gawedzki and Waldorf](https://arxiv.org/abs/0908.1130). Their global WZ and boundary constructions guide the formulation; exact CFT outputs are not inserted into the production estimators.
