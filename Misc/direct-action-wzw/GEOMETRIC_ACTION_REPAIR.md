# Geometric action repair

The saved interacting ensembles use a specified finite quadrature regulator. They do not yet provide a globally controlled geometric WZW measure. The distinction matters for score observables and importance sampling. The bounded matrix correlations and the recorded block statistics remain measurements of their stated regulators; the new analysis does not establish a numerical bias in those samples.

This note records the local derivations, an explicit finite-action counterexample, the proposed geometric action, and the limits of its validation. No exact WZW correlator, central charge or quantum level shift enters these calculations.

## What the archived actions actually compute

The source copies distinguish two versions. All four runs use a floor of $10^{-12}$ for $s=|\mathbf Q|$ in the north-potential coefficient.

| Saved runs | Raw normalization denominator | Accepted quadrature norm | Accepted exponential radius | Haar-density code |
| --- | --- | --- | --- | --- |
| $n=8$, order three; $n=24$, $k=128$, order three | $\max(\rho,10^{-12})$ | $\rho>10^{-8}$ | $r<\pi-10^{-8}$ | $\max(\lvert\operatorname{sinc}r\rvert,10^{-14})^2$ |
| $n=8,16$, order five | $\rho$ | $\rho>0$ | $r<\pi$ | $\lvert\operatorname{sinc}r\rvert^2$ |

The older raw and Haar floors lie below the accepted support. They must not be described as active distortions of retained configurations. The older proposal instead has explicit finite exclusions. The order-five version removes those exclusions. Here $\operatorname{sinc}r=\sin r/r$.

The two archived source hashes are `ed834632bee4f236fa61fc511a3ae2d91abf82f27ea5c64028f83c8501ff22b7` and `800d8d23570fd68f9bf54b2d4ae5cc0d5b8d5da2935cd4c34e0cc46d2866e1c9`, respectively. These statements refer to the archived sources, independently of later changes to [direct_wzw_su2.py](direct_wzw_su2.py).

## A pole of the potential, without a singular field

Write $Q=(Q_0,\mathbf Q)\in S^3$ and $s=|\mathbf Q|$. With the established orientation, the uncapped north density is

```math
B_N(Q_x,Q_y)=\frac{2r-\sin 2r}{4\pi s^3}
\mathbf Q\cdot(\partial_x\mathbf Q\times\partial_y\mathbf Q),
\qquad r=\operatorname{atan2}(s,Q_0).
```

Near $Q=-I$, its coefficient is

```math
\frac{2r-\sin 2r}{4\pi s^3}
=\frac{1}{2s^3}-\frac{1}{3\pi}+O(s^2).
```

The matrix field need not be singular there. Choose an interior triangle and a quadrature point with barycentric coordinates $\lambda_i>0$. Its nodal vectors are

```math
\mathbf q_1=(a,0,\epsilon),\qquad
\mathbf q_2=(0,a,\epsilon),\qquad
\mathbf q_3=(-a\lambda_1/\lambda_3,-a\lambda_2/\lambda_3,\epsilon),
\qquad (q_i)_0=-\sqrt{1-|\mathbf q_i|^2}.
```

All other nodes are $I$. At $\epsilon=0$, the chosen point has $Q=-I$ and nonzero raw norm. Each pair of south-node vectors is noncollinear. A triangle containing two of them and a north node therefore cannot contain a raw zero. The all-south triangle has a strictly negative raw scalar component. Single-south triangles are also regular.

A common three-vector displacement of the south nodes changes the target vector at the selected point with Jacobian $I_3/|\sum_i\lambda_i(q_i)_0|$. Reaching the omitted point is consequently a codimension-three condition in this family and its neighborhood.

For $n=4$, $L=4$, $k=32$, order five, the chosen face is 10, its nodes are $(6,7,12)$ and the quadrature index is 17. The barycentric coordinates are $(0.230765344947,0.384617327526,0.384617327526)$ and $a=0.3$. The exact minimum over all closed affine faces at zero displacement is numerically $0.0442521247169$. A uniform bound follows from

```math
\min_{f,\lambda}|R_f(\lambda,\epsilon)|
\geq \min_{f,\lambda}|R_f(\lambda,0)|
-\max_i|q_i(\epsilon)-q_i(0)|.
```

The node displacement is monotone for $0\leq\epsilon\leq0.03$. The resulting lower bound is $0.0142482772810$ throughout this interval. This certifies regularity of the entire interpolated field, rather than only its quadrature points, up to the displayed floating-point precision.

The [frozen pole audit](output/direct_wzw_followup/south_pole_quadrature_v2/summary.json) gives

| $\epsilon$ | Kinetic action | $\epsilon^2\Gamma_Q$ | $\epsilon^3\partial_\epsilon\Gamma_Q$ |
| --- | --- | --- | --- |
| $10^{-3}$ | $547.8067563$ | $0.006126473199$ | $-0.01225286776$ |
| $10^{-5}$ | $547.8115275$ | $0.006126446982$ | $-0.01225289396$ |
| $10^{-6}$ | $547.8115280$ | $0.006126446982$ | $-0.01225289396$ |

The logarithm of the Haar density approaches $-13.135115434$. Thus the positive density has no vanishing power of $\epsilon$ that could remove this singularity. Its small absolute value does not prove that the same region is important in the studied ensembles.

Version one used an unjustified norm threshold of $0.05$ and failed that threshold. It is preserved. Version two replaces it with the derived positive bound above and records this amendment. Independent NumPy evaluation, matrix-coordinate reconstruction and all six frozen checks pass. The five targeted tests in [test_direct_wzw_south_pole_audit.py](test_direct_wzw_south_pole_audit.py) also pass with the project Python environment.

For a generic contraction of the uncapped score, $|\nabla\Gamma_Q|\sim s^{-3}$. The local transverse measure is $s^2\,ds\,d\Omega$. Its absolute first moment contains $\int ds/s$ and its second moment contains $\int ds/s^4$. Multiplication by a unit phase does not repair absolute integrability. A conditionally defined oscillatory derivative is not automatically an ordinary Monte Carlo expectation. Particular insertions can cancel a leading term; that requires a separate proof.

The literal code floors $s$ at $\delta=10^{-12}$. Below that floor the density changes from order $s^{-2}$ to order $s/\delta^3$. The diagnostic resolves the derivative changing sign across this regime. The uncapped argument therefore does **not** prove infinite moments for this specific finite-floor kernel. It instead exposes uncontrolled floor dependence: the generic absolute score contribution grows logarithmically and its second-moment contribution as $\delta^{-3}$ when the floor is removed. No floor-independent variance is inferred from a finite archive.

## A geometric phase and its variation

A constant target anchor $p\in S^3$ gives the field $p^{-1}Q$. If its image avoids $-I$, integrate the ordinary, uncapped $B_N$ in that chart. The omitted original point is $-p$. Anchor selection must examine each whole face, not a finite set of samples.

For normalized affine triangles, positive affine combinations and positive conical rays have the same normalized image. An interior negative minimum of $p\cdot Q$ is the normalized projection of $-p$ onto an active span. Edges and vertices complete the active-set search. Two numerical conditioning defects were exposed during independent review. Dropping a small singular direction could overstate the anchor margin. Solving affine minima through a Gram matrix could miss an actual raw zero by squaring the condition number. The latter calculation must use the original four-dimensional affine matrix, with explicit edge and vertex candidates. The repaired implementation uses a conservative face bound for unresolved spans: if $m=\min_i p\cdot q_i$, then $p\cdot Q\geq m$ for $m\geq0$, and $p\cdot Q\geq\max(-1,m/\rho_{\min})$ otherwise. These are geometric lower bounds for unit nodes, with numerical conditioning checks required in their evaluation.

The boundary is constant, so it can be collapsed to give a map from $S^2$. Left multiplication preserves the orientation and volume form of $S^3$. Left-multiplying an entire filling therefore leaves its WZ integral unchanged. Two fillings differ by an integer degree, and

```math
H=\frac{\operatorname{vol}_{S^3}}{\pi},\qquad
\int_{S^3}H=2\pi,\qquad
\Gamma_p-\Gamma_{p'}\in2\pi\mathbb Z.
```

Hence two safe anchors must give the same $\exp(-ik\Gamma)$ at integer $k$. Constant boundary values need not remain $I$ after the left multiplication. Their constancy is sufficient. At finite integration accuracy, agreement modulo $2\pi$ is a numerical test rather than a topological proof of the numerical result. The global construction is consistent with the local-potential description in [Gawedzki and Reis](https://arxiv.org/abs/math/0307010); its normalization here follows from the displayed volume integral.

Subdivision is performed in the original triangle's barycentric coordinates. Values at new cell vertices are not renormalized and reinterpolated as a different field. A cell is refined until its raw affine diameter is small compared with its whole-cell minimum norm. Increasing integration order then checks the phase, kinetic action and gradients. Consecutive agreement remains an error indicator, not a rigorous bound on the integrals.

For a continuous tangent variation $V$ that vanishes on the pinned boundary,

```math
\delta\Gamma=\frac1\pi\int_\Sigma
\det(Q,V,\partial_xQ,\partial_yQ)\,d^2x.
```

This curvature formula is regular at either target pole. It differentiates the geometric WZ functional. It is not the exact derivative of the older fixed quadrature of $B_N$, and it also differs from the curvature of its artificial south-pole cap. A discrete anchor choice or refinement decision is not differentiated.

## The kinetic action must be integrated consistently

Let $R=\sum_i\lambda_iq_i$, $\rho=|R|$ and $Q=R/\rho$. The geometric kinetic action is $k(4\pi)^{-1}\int|dQ|^2$. Set $t_\mu=(Q\cdot R_\mu)/\rho$. Its ambient nodal derivative is

```math
\frac{\partial S_{\rm kin}}{\partial q_i}
=\frac{k}{2\pi}\int
\frac{\sum_\mu(\partial_\mu\lambda_i)Q_\mu
-\lambda_i\left(|dQ|^2Q+\sum_\mu t_\mu Q_\mu\right)}{\rho}\,d^2x.
```

Project this derivative onto the tangent space of the nodal $S^3$ and set pinned-node variations to zero. It follows directly by differentiating $\delta Q=\lambda_i(1-QQ^T)\delta q_i/\rho$. Both this gradient and the curvature derivative are then pulled through the explicit exponential map and the full-rank coefficient matrix. No current or stress normalization is fitted here.

A separate field-space issue occurs when an affine face itself approaches a raw zero. Generically, allowing the zero to move within the face makes this a codimension-two condition. Local coordinates give

```math
R\simeq A\xi+\eta_1n_1+\eta_2n_2,\qquad
\eta=\sqrt{\eta_1^2+\eta_2^2},
```

where $A$ has rank two. The geometric WZ score is of order $1/\eta$. A fixed kinetic quadrature can miss the narrow feature and tend to a finite action. The transverse measure $\eta\,d\eta$ then permits a logarithmically divergent second score moment in the ideal unguarded model.

The integrated kinetic action supplies a logarithmic penalty. If $a,b>0$ are the singular values of $A$ in orthonormal worldsheet coordinates,

```math
S_{\rm kin}=\alpha\log(1/\eta)+O(1),\qquad
\alpha=\frac{k}{4}\left(\frac ab+\frac ba\right)\geq\frac{k}{2}.
```

This weights the generic transverse neighborhood by $\eta^\alpha$. It removes that particular second-moment obstruction for $k>0$. It is not a proof for nongeneric intersections, higher moments, every insertion or Monte Carlo mixing.

## What old-ensemble reweighting can establish

The formal full-action importance weight under an old kinetic proposal is

```math
w=\exp[-(S_{\rm kin}^{\rm geo}-S_{\rm kin}^{Q})]\,
\exp[-ik\Gamma^{\rm geo}].
```

It is useful for a bounded observed-overlap diagnostic. It is not automatically a finite-variance estimator. When a raw zero approaches an old quadrature point, the ideal unguarded old action behaves as $C/\eta^2$, with $C>0$, while the geometric action grows logarithmically. The first weight moment gives the geometric target, but the second contains

```math
\exp\left(S_{\rm kin}^{Q}-2S_{\rm kin}^{\rm geo}\right).
```

The exponential growth can defeat the codimension-four volume of that neighborhood. This mechanism applies to the mathematical raw-normalization kernel archived in the order-five runs. For the older order-three runs, finite support exclusions cut it off but also remove regions of positive geometric-target measure. Those proposals cannot recover the unrestricted target exactly without further coverage or a stated support restriction.

Observed ratios, phase overlap and block errors must therefore be reported with their archive and support. Direct sampling of the geometric positive action is the subsequent controlled route. Neither a finite successful reweighting calculation nor the removal of the north-potential pole proves all global moment bounds.

## Completed geometric diagnostic

The [frozen geometric replay](output/direct_wzw_followup/geometric_wz_validation_v1/summary.json) evaluates six prescribed pole-family fields and the first and last saved fields of each of the four order-five chains. All 14 pass two successive order-refinement checks at orders seven, eleven and seventeen. The largest final two-anchor phase difference is $1.35\times10^{-13}$. The whole-face, matrix, curvature and kinetic-gradient suite passes 15 checks. The [independent theory audit](output/direct_wzw_followup/geometric_wz_validation_v1/independent_theory_audit.json) verifies the exact source copies and reproduces the original pole nodes and saved phase arithmetic without discrepancy.

| $\epsilon$ | $\Gamma_{\rm geo}$ in the selected chart | $S_{\rm kin}^{\rm geo}$ |
| --- | --- | --- |
| $0.03$ | $2.55786408085$ | $463.277178021$ |
| $0.003$ | $3.08163275630$ | $467.395201719$ |
| $0$ | $3.14159265359$ | $467.438052623$ |
| $-0.001$ | $-3.12160097648$ | $467.433290092$ |

The chart representative at negative displacement differs by a $2\pi$ branch choice. The phase and curvature variation remain smooth. A separate odd-level test gives phase $-1$ at the pole, so a phase comparison at even level cannot hide an erroneous zero WZ integral. At $\epsilon=0$, the geometric kinetic action differs by about $80.37$ from the fixed-rule limiting value. Both parts of the action require consistent integration in this explicit family.

![Fixed and geometric actions on the regular south-pole family](output/direct_wzw_followup/geometric_action_figure_v1/geometric_action_repair.png)

The eight archived fields have whole-face minimum raw norms between $0.8227$ and $0.9004$. Their maximum changes are $|S_{\rm kin}^{\rm geo}-S_{\rm kin}^{Q}|=4.397\times10^{-5}$ and $|e^{-ik\Gamma_{\rm geo}}-e^{-ik\Gamma_Q}|=5.722\times10^{-7}$. Each requires about $0.19$--$0.27$ seconds on the CPU. These fields test numerical implementation and local agreement; they do not sample the rare family or establish global importance moments. The plot has a [source and visual audit](output/direct_wzw_followup/geometric_action_figure_v1/visual_audit.json).

The completed [256-field reweighting audit](output/direct_wzw_followup/su2_hmc_validation_k32_n8_q5/geometric_reweight_v1/independent_audit_v1/summary.json) uses fixed midpoint bins from each old order-five chain. All integrations converge. Its amplitude Kish ratio is $255.9999993$ out of 256, and its phase signal-to-noise ratios are $19.4$--$22.1$ over the recorded block choices. At separation $1.5$, the geometric-full minus old-full correlator is $-2.5365\times10^{-7}-i\,4.8890\times10^{-8}$, with paired real errors $1.34\times10^{-7}$ and $1.53\times10^{-7}$ at blocks eight and sixteen. The independent matrix and literal block calculations pass. An independent order-25/37 integral of the worst kinetic-change field agrees within $1.14\times10^{-13}$ in action and $2.75\times10^{-15}$ in phase. These are observed-archive statements; the global second-moment caveat above remains.

## A direct positive-action sampler

The next controlled sampler works in nodal Haar variables. Choose a free node independently of the state and propose $q'_v=hq_v$, where the increment distribution obeys $p(h)=p(h^{-1})$. Haar invariance makes this proposal symmetric. For resolved proposals, acceptance with $\min(1,e^{-\Delta S_{\rm kin}^{\rm num}})$ obeys detailed balance with respect to the deterministic numerical kinetic action. The implementation halts and preserves an unresolved proposal; it never turns an integration failure into a Metropolis rejection. Successful finite trajectories test the numerical action in the resolved region; they do not define a completed global kernel at unresolved states.

The principal logarithms of the retained nodes and the inverse full-rank feature matrix reconstruct their NN coefficients. This changes how the sampled field is stored, without adding a coordinate Jacobian to Haar sampling. With a single free node, $q=(\cos\theta,\sin\theta\,\mathbf n)$, and all other nodes fixed to $I$, every face image is a commuting curve. Its WZ integral vanishes. Direct integration of the kinetic term gives

```math
S_{\rm kin}^{\rm geo}(\theta)
=\frac{kK}{4\pi}\left(1-\cos\theta+\theta\tan\frac\theta2\right),
\qquad K=\sum_{f\ni v}A_f|\nabla\lambda_v|^2,
\qquad p(\theta)\,d\theta\propto\sin^2\theta\,e^{-S_{\rm kin}^{\rm geo}(\theta)}d\theta.
```

This follows from $|\partial_\lambda Q|^2=\sin^2\theta/[1-2\lambda(1-\lambda)(1-\cos\theta)]^2$ and the triangle measure $2A(1-\lambda)d\lambda$. On the regular square triangulation, $K=4$. The endpoint action grows as $kK/[2(\pi-\theta)]$, a stronger suppression than the generic raw-zero logarithm. The one-node law supplies an independent sampling control without an exact CFT input.

The completed $k=8$ control has four chains with 512 warmup updates and 2048 retained fields each. All 10240 proposals resolve; acceptance is $0.707$--$0.719$. The [independent radial audit](output/direct_wzw_followup/geometric_metropolis_n2_validation_v1/radial_audit_v2/summary.json) gives

| Observable | Independent NN radial integral | Sample mean, block-64 error |
| --- | --- | --- |
| $q_0$ | $0.7626778811$ | $0.7577295\pm0.0071679$ |
| $q_0^2$ | $0.6132451200$ | $0.6063954\pm0.0093970$ |
| $\theta^2$ | $0.5087052669$ | $0.5197880\pm0.0164242$ |

All three moments lie within $0.78$ standard errors at both prescribed block sizes. Classical split $\widehat R$ is $1.0098$--$1.0108$, and the stated pooled initial-monotone ESS is $555$--$563$. Every saved kinetic action agrees with the radial integral within $1.11\times10^{-14}$. The direct scalar-face integral checks the formula within $5.33\times10^{-15}$. The WZ integral vanishes because each face image has rank one; the phase is unity. The phase was not numerically evaluated for this control. These checks establish a bounded positive-action sampling control, without a continuum claim.

![One-node NN radial sampling control](output/direct_wzw_followup/geometric_metropolis_n2_validation_v1/radial_audit_v2/radial_validation.png)

A subsequent $n=4$ smoke run retains two chains of 64 fields, evaluates all 128 geometric phases and has no integration failure. Its matrix reconstruction error is $7.01\times10^{-16}$. It is too short for a mixing or interacting-observable claim. Its independent transition and phase audit is recorded separately.

## An analytical tradeoff between the interpolations

The principal exponential interpolation has a useful advantage. If $|\mathbf u_i|<\pi$ at every node, convexity gives $|\mathbf u(x)|<\pi$ throughout each affine face. It has no raw-normalization zero and never reaches the omitted point. Writing $\mathbf Q=(\sin r/r)\mathbf u$, the triple product transforms as

```math
\mathbf Q\cdot(\mathbf Q_x\times\mathbf Q_y)
=\left(\frac{\sin r}{r}\right)^3\mathbf u\cdot(\mathbf u_x\times\mathbf u_y),
\qquad
B_N=\frac{2r-\sin2r}{4\pi r^3}\mathbf u\cdot(\mathbf u_x\times\mathbf u_y).
```

The coefficient tends to $1/(3\pi)$ at zero and $1/(2\pi^3)$ at $r=\pi$. Thus the potential pullback is regular in this finite field space. The [independent endpoint audit](tmp/exponential_interpolation_tradeoff_audit.json) verifies the identity, including a high-precision near-endpoint check. The earlier numerical comparison still finds a loss of exact left/right equivariance for interpolated principal logarithms. This regularity advantage and that symmetry cost must both enter a representation comparison; normalized quaternions are not declared universally best.

## Status and reproducibility

The current evaluator is [direct_wzw_geometric_wz.py](direct_wzw_geometric_wz.py), with independent matrix, cone, subdivision and variation checks in [test_direct_wzw_geometric_wz.py](test_direct_wzw_geometric_wz.py). The evaluator returns unresolved results when its convergence tests fail. The deterministic 14-field replay, the 256-field observed-overlap diagnostic and the one-node positive-action comparison are complete. Their separate audits retain distinct scientific scopes; no existing ensemble is relabelled as a geometric-action ensemble.

Use the project environment and CPU only. The short pole checks are

```powershell
.\.venv\Scripts\python.exe -m unittest test_direct_wzw_south_pole_audit -v
.\.venv\Scripts\python.exe -m unittest test_direct_wzw_geometric_wz -v
.\.venv\Scripts\python.exe plot_direct_wzw_geometric_repair.py --output output/direct_wzw_followup/geometric_action_figure_new
```

The actual geometric smoke and full diagnostic confirm connection and final flush. Credentials are not written to the archives. No CUDA capability was probed.

New long runs must freeze their inputs and source copies, use the project progress reporter, preserve previous output directories, and keep the raw quantities needed for independent replay. The working report incorporates completed results after their separate audits.
