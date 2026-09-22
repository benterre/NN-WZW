# Finite neural response learning

This is an executed four-parameter finite-network learning experiment. It is a coupled response inverse problem: teacher and student receive the same randomly drawn amplitudes, frequencies and phases. This supervision is stronger than access to quantum expectation values. Its results do not establish cross-representation learning superiority or learning a WZW theory from correlator labels.

The separate population-mean experiment is documented in [the noise report](../noise/REPORT.md). The original one-gain failure remains valid for its original task.

## Positive trainable architecture

Each independent real standard Gaussian amplitude $a$ is replaced by

```math
a_\vartheta=\frac{a+\vartheta_1 h_1(a)+\vartheta_2 h_2(a)}
{\sqrt{1+\vartheta_1^2+\vartheta_2^2}}.
```

The functions $a,h_1,h_2$ are an orthonormal odd basis under the standard Gaussian measure. Explicitly define $c_1=e^{-1/2}$, $c_2=2e^{-2}$, $v_1=(1-e^{-2})/2-c_1^2$, $b=(e^{-1/2}-e^{-9/2})/2-c_1c_2$, and $v_2=(1-e^{-8})/2-c_2^2-b^2/v_1$. Then

```math
h_1(a)=\frac{\sin a-c_1a}{\sqrt{v_1}},\qquad
h_2(a)=\frac{\sin(2a)-c_2a-(b/v_1)(\sin a-c_1a)}{\sqrt{v_2}}.
```

Thus $\mathbb E a_\vartheta=0$ and $\mathbb E a_\vartheta^2=1$ exactly. Independent amplitudes remain independent. Applying the same transform independently to the two ghost amplitudes retains their joint second moments. All elementary joint chiral and Hermitian covariances remain fixed, at finite width as well as in the limit. Higher amplitude moments change; Gaussian Wick rules cannot be applied to them unchanged. These functions grow at most linearly, so all required finite-annulus moments exist.

There are two shape parameters shared across scalar species and two shared across ghost species. The four-vector $\theta$ collects them. At inference, fresh base draws are transformed by the fitted $\theta$ and passed through the unchanged three current polynomials and full stress polynomial. There is no free output regressor. Width is 16 per pool: 32 A features and 320 B features, with respectively 128 and 1280 random real network parameters, plus four learned distribution parameters.

## Frozen task and independent repetitions

The teacher has $\theta_*=(0.06,-0.03,0.05,0.02)$; training starts at zero with bounds $[-0.15,0.15]^4$. Each fit uses 128 independent finite networks at three positions and validates on 512 fresh networks at four fresh positions. Five predeclared spectral arms are zero, original bank-bias choice (A 1.046; B 1.04), conditional Cartan MSE choice 0.48, positive-derivative robust choice 0.3443316611, and species-positive choice $(\alpha_s,\alpha_g)=(1,0.5)$.

The robust arm minimizes the worst normalized positive scalar fourth-feature moment for derivative orders zero and one at two finite laws. It is **not** the full-bank regulator minimax choice 0.18. The species-positive arm is a theorem-motivated baseline; the separately optimized species allocations are a different experiment.

Twelve complete independent repetitions for each model, arm and optimizer give 240 fits. Ordinary optimization uses 40 steps, with initial step size $0.3/\lambda_{\max}(H_0)$, physical step-norm cap 0.08 and the stated bounds. Preconditioned optimization uses six damped Gauss–Newton steps with the same cap and bounds. Here $H_0$ is the initial empirical parameter Gram defined below. Neither step counts nor arms are tuned on final validation.

The metric is the equally weighted real and imaginary current/stress squared loss. Absolute field scales are retained. Finite teacher response laws differ between alpha arms and between A/B. A small loss means recovery of that response law, not accuracy against a common CFT target.

[Protocol](production_v2/protocol.json), [all fits](production_v2/results.json), and [conservative analysis](analysis_v2/summary.json) record selections and results. Production v1 was stopped after 138 completed fits to release a recursive temporary-array cache. Its completed arrays remain in [production_v1](production_v1); v2 resumed the identical sine-basis task. The protocol hash matches. A subsequent deterministic replay of all 240 initial gradient covariance matrices verifies the retained draws and basis against the current implementation, beyond that protocol-only check.

## Results and confidence statements

| Spectral arm | A ordinary median fresh/initial loss | B ordinary median fresh/initial loss |
|---|---:|---:|
| Zero | 0.00307935 | 0.02692555 |
| Bank bias | 0.00073197 | 0.02415789 |
| Conditional MSE | 0.00021206 | 0.02285985 |
| Positive-derivative robust | 0.00180036 | 0.03488104 |
| Species-positive | 0.00033915 | 0.02072260 |

Every group passes the predeclared empirical improvement gate (fresh squared loss at most 80% of initial) in all 12 repetitions. An exact one-sided 95% binomial lower bound is 0.77908 for a group's probability of passing that **complete randomized training-and-finite-validation procedure**. Bonferroni control across all 20 groups gives simultaneous lower bounds 0.60696. These are not confidence bounds on the population expected loss of every fitted network: the fresh validation set is finite and the physical outputs are unbounded.

Preconditioning recovers the four teacher parameters to norm error at most $2.65\times10^{-17}$ for A and $8.01\times10^{-17}$ for B in floating-point arithmetic. Fresh residual ratios are around $10^{-31}$–$10^{-30}$ or zero at machine precision. Alpha rankings at that floor have no scientific meaning.

For ordinary training, the strongest predeclared comparison is A at alpha 0.48: 11 of 12 seed-indexed paired fits have at least 20% lower final fresh loss than alpha zero. Its exact one-sided sign-test probability is 0.00317383. The conservative Holm correction over all 16 comparisons gives 0.05078125, so it does not pass the 5% family threshold. Floor-level preconditioned comparisons are assigned probability one for that correction; meaningless rounding comparisons cannot improve another arm's significance. The other ordinary comparisons also fail that threshold. A median improvement is descriptive evidence, not a certified general alpha advantage.

![Finite neural response training](analysis_v2/response_learning.png)

This distinction matters: parameter learning works in the stipulated low-dimensional identifiable family; the experiments do not certify a universal architectural learning advantage.

## From parameter recovery to a population response bound

The subsequent [population-response supplement](../mechanisms/POPULATION_RESPONSE_BOUNDS.md) evaluates analytic moment and gradient envelopes for all 120 preconditioned fits. Gaussian concentration conditional on legal finite frequencies, followed by Hölder bounds through the unchanged physical polynomials, bounds fresh population response loss by squared parameter error times an explicit Lipschitz-moment constant.

Assuming an additional parameter enclosure of $10^{-14}$, the largest evaluated population squared-loss bound among all A arms is $2.38\times10^{-14}$. For B the conditional-MSE, derivative-robust and species-positive arms have bounds below $1.38\times10^{-9}$; the zero arm has bound 0.003178. The B bank-bias bound is 77.99 and is inconclusive at stringent error. A loose upper bound does not demonstrate a large actual loss. The inequalities are rigorous, but the numerical enclosure assumption and floating evaluation are explicit; this is not interval-certified optimization or a comparison of learned-alpha superiority. These bounds strengthen the response-recovery conclusion without relabelling the binomial empirical-gate intervals.

## Response geometry and independent corrections

Let $J$ be the real Jacobian with one row per real output coordinate and one column per trained parameter, and let $n$ be its number of rows. Define the output response kernel $\Theta=JJ^T/n$, the parameter Gram $H=J^TJ/n$, and initial matrices $J_0,H_0$. Their nonzero eigenvalues agree, but their drifts need not agree. The target accessibility is the squared norm of the orthogonal projection of the initial target residual onto the column space of $J_0$, divided by residual squared norm.

Initial accessibility ranges are 0.99330–0.99977 for A and 0.98964–0.99546 for B. Parameter-Gram condition numbers range from 2.51 to 473.19 for A and 11.08 to 61.08 for B. High accessibility helps explain why this four-parameter inverse problem is learnable.

The exact small-matrix identity used for output-kernel drift is

```math
\frac{\|\Theta-\Theta_0\|_F}{\|\Theta_0\|_F}
=
\frac{\sqrt{\|J^TJ\|_F^2+\|J_0^TJ_0\|_F^2
-2\|J^TJ_0\|_F^2}}{\|J_0^TJ_0\|_F}.
```

Here $\|\cdot\|_F$ is the Frobenius norm. Median true kernel drift is 0.1264/0.1294 for A ordinary/preconditioned and 0.1950/0.1984 for B. The finite response kernel is therefore not assumed fixed.

Independent review found that the original named drift was actually the parameter-Gram drift. It also found a factor-two mismatch between the saved per-example gradient and the optimizer gradient, making the saved covariance four times the optimizer-gradient covariance. The [diagnostic replay](diagnostics_v1/results.json) corrects both for all 240 fits. Original artifacts are preserved. No training trajectory or reported loss changed. Analysis v1 is superseded by v2; the earlier positive Holm outcome depended on interpreting floating-floor comparisons and is not used.

The local kernel interpretation follows the definition in [Jacot, Gabriel and Hongler](https://arxiv.org/abs/1806.07572). Their infinite-width constant-kernel theorem is not imported into this shared-distribution-parameter experiment.

## Coordinates, cost and scope

[Complete coordinate controls](coordinate_results/results.json) rerun physical parameter trajectories under $\theta=Cu$, where $C=\operatorname{diag}(1,10,0.1,2)$. Transporting the step metric, damping and physical constraints preserves trajectories within numerical precision for both optimizers. Leaving those quantities in their original coordinate form changes the algorithm. This prevents a coordinate rescaling from being called an architectural improvement.

[Repeated post-repair cost measurements](cost_production/results.json) include feature generation, repeated complete forward/Jacobian evaluation, and all phases of fitting, including teacher labels, initial response geometry and the final diagnostic evaluation. They retain loop-only timings separately. Three repetitions of every model/arm/optimizer combination were measured. Readout loading is counted once. Earlier production timings span the cache repair and concurrent machine load, and must not support a speed comparison. Even the controlled timing table compares tasks with different finite response labels across A/B; it is not a matched-CFT-error compression result.

There is no separate non-neural quadrature algorithm solving this *coupled response* task: its direct reference is the known teacher parameter vector and exact field polynomial. For the expectation task, finite one-dimensional quadrature is a genuine competing reference and is treated separately.

Five tests check Gaussian-measure orthogonality, exact agreement of the zero-parameter forward pass with the preserved literal sampler, finite-difference Jacobians, transported coordinates, actual output-kernel drift and gradient units. An independent reviewer used unused small batches and a separate finite-difference check. The depth, finite-law learning, mean estimation and quotient-algebra statements remain separate claims.

## Commands

From the repository root, use new output directories:

```powershell
.venv/Scripts/python.exe level-rank-metric/same_theory/multirank/learning/run_learning.py --output level-rank-metric/same_theory/multirank/learning/reproduced
.venv/Scripts/python.exe level-rank-metric/same_theory/multirank/learning/analyze.py --input level-rank-metric/same_theory/multirank/learning/production_v2 --output level-rank-metric/same_theory/multirank/learning/reproduced_analysis
.venv/Scripts/python.exe level-rank-metric/same_theory/multirank/learning/replay_diagnostics.py --input level-rank-metric/same_theory/multirank/learning/production_v2 --output level-rank-metric/same_theory/multirank/learning/reproduced_diagnostics
.venv/Scripts/python.exe level-rank-metric/same_theory/multirank/learning/benchmark_cost.py --output level-rank-metric/same_theory/multirank/learning/reproduced_cost
.venv/Scripts/python.exe level-rank-metric/same_theory/multirank/learning/coordinate_control.py --output level-rank-metric/same_theory/multirank/learning/reproduced_coordinates
.venv/Scripts/python.exe -m pytest level-rank-metric/same_theory/multirank/learning -q
```

Current run_learning writes corrected diagnostics. The historical diagnostic-replay command is specifically for the preserved pre-correction production_v2 artifact. It must not divide the already-corrected covariance of a newly generated run by four. Numerical completion and confirmed terminal flush are recorded separately; production_v2, diagnostics, cost and coordinate controls completed, with their relay flags saved. Viewer display is not claimed.
