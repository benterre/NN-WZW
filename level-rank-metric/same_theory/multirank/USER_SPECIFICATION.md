# Physics for AI: multirank WZW architecture selection, finite-width
# mechanisms, and statistically certified learning

## Mission and working authorization

Continue the NN-WZW project from commit
293b780715a00465b19d1909d7e1b0c6908d928d, or the current descendant
working state. Do not reset the repository to that commit.

This is an extended research campaign, not a short feasibility pilot.
Use the time, context, CPU computation, and repeated analysis needed
to make substantial progress. Work through the stages below without
asking routine permission to continue. Checkpoint code, derivations,
numerical arrays, and unresolved questions.

Do not stop merely because a first approach is expensive, a standard
formula is absent, or a proof requires original work. Replace failed
approaches with better algorithms or a precise mathematical reduction.

The scientific objective is Physics for AI: derive quantitative rules
for choosing finite neural architectures, spectral distributions,
finite readouts, and training procedures.

The central object is:

  optimal design = function of physical task, derivative content,
                   readout composition, N, k, width, regulator,
                   estimator, optimizer, and resource budget.

Produce general mechanisms and testable scaling laws, not just more
heatmaps. Extend the exact finite-width machinery across many (N,k).
Substantively investigate EVERY outstanding issue in the latest report:
full raw-bank covariance/MSE, alpha-two uncertainty, global alpha
optimization, regulator dependence, actual neural-parameter learning,
effective-field-theory interpretation, and level-rank compression.

Preserve CPU-only constraints unless the user changes them. Do not
query disabled accelerators, import legacy GPU-initializing modules,
expose credentials, edit the manuscript, or overwrite frozen objects.
Reuse the progress wrapper and repair terminal flushing locally.
Numerical completion, terminal flush, and viewer confirmation are
separate facts.

## 1. Recover and reproduce the baseline

Read the complete current alpha_finite_width report, collaborator
summary, derivations, numerical tables, protocols, coefficient
catalogues, and source. Read the preceding same_theory and
finite_annulus reports and convention ledger.

Read WZW.tex READ ONLY and preserve its hash. Locate any newly
supplied collaborator implementation, but do not block on absent code.

Reproduce focused anchors:

- Alpha-independent elementary chiral AND Hermitian covariances.
- The scalar alpha-zero and directional-derivative alpha=d theorems.
- Width-8192 main-bank minima near 1.046/1.040 for direct/parent,
  with biases 0.00272510/0.00866797 versus 0.0547445/0.311807 at zero.
- Exact correction degrees, especially direct TT degree one versus
  full-parent TT degree three.
- The all-alpha Cartan coefficient factor nine.
- The regulator-path reversal and alpha-two missing-tail diagnosis.
- The distinction between full-bank bias optimum, conditional Cartan
  MSE optimum near 0.48, and the unsuccessful gain-calibration claim.

Preserve baseline readouts and metrics. Width bias improvements at
the deliberately finite main regulator are not comparable improvements
in total continuum error.

Terminology is a scientific gate: derivative order d, neural depth D,
width m, polynomial degree, cumulant order, and Wakimoto recursion
depth are distinct. The proved alpha=d result is NOT a neural-depth
theorem.

## 2. Many-pair physical atlas

For each ordered pair (N,k), compare:

A_(N,k): direct SU(N)_k Wakimoto realization.

B_(N,k): SU(N)_k currents embedded in the full SU(Nk)_1 Wakimoto
         parent, with its same-parent SU(k)_N denominator and
         appropriate coset stress.

Use the simple-vacuum/physical-quotient identification

  Com(L_N(su(k)), L_1(su(Nk))) = L_k(su(N)),

with its precise hypotheses checked.

Bare SU(N)_k and SU(k)_N are different current theories. Swapping
N,k gives a SECOND within-theory comparison, not equality of their
untransported current banks. The two commuting factors form a
conformal subalgebra; the whole parent may require extension data.

Core full-current/stress atlas:

  (2,2)
  (2,3), (3,2)
  (2,4), (4,2)
  (2,5), (5,2)
  (3,3)
  (2,6), (6,2), (3,4), (4,3)

The last four share SU(12)_1 and are particularly valuable controls.

Include k=1 controls such as (2,1), (3,1). Their degenerate identity
comparison is not an independent nontrivial duality result.

Larger-rank/level extension:

  (2,7), (7,2)
  (2,8), (8,2), (4,4)
  (3,5), (5,3)
  (3,6), (6,3), (2,9), (9,2)
  (4,6), (6,4), (3,8), (8,3)

Prioritize the core atlas, then execute the extension using profiled
exact algorithms. Larger pairs are execution targets, not decorative
future work. Distinguish full exact banks, exact selected sectors,
rigorously bounded reductions, and Monte Carlo.

Do not relabel a small embedded SU(2) sector as a full SU(N) result.

Reuse a compiled parent for equal Nk. Separate effects of rank,
level, N+k, Nk, and k/N. Validate scaling predictions on whole
withheld pairs, not just new points from fitted pairs.

For every pair derive/check embedded generators t tensor I_k and
I_N tensor T, central terms, mixed regular OPEs, denominator stress,
and Gaussian references. At N>2 test generators involving several
simple-root directions, not only one SU(2) subalgebra.

## 3. Generic exact compiler and fair physical probes

Generalize the exact feature-partition compiler and algebraic
readout reconstruction; do not fit coefficients from simulations.

Use sparse expression graphs, common-subexpression reuse, cached
integral signatures, exact cancellations, and algebraic-number
support where rational coefficients alone do not suffice.

Keep finite-width repeated-feature and same-insertion terms.
Gaussian selection rules, physical quotient identities, and
conditional normal ordering must not silently erase them.

Compute

  mu_R(m,alpha;rho) = mu_R(infinity;rho)
                     + sum_j c_R,j(alpha;rho)/m^j.

Derive the actual degree for every new readout. Do not assume the
SU(2)_3 degree table generalizes unchanged.

Produce coefficient recipes for JJ, JJJ, JJJJ, connected JJJJ,
TJ, TT, and TJJ. Include derivative/mode/smeared probes where useful.
Distinguish population connected correlators from their nonlinear
sample estimators.

Build a rank-aware bank before alpha optimization: several Cartans,
different roots, mixed root-Cartan triples, and higher-rank tensor
directions. Use continuum color symmetries to compress finite
tensors only where those symmetries remain valid. Include fresh
generator directions fixed independently of optimization.

Retain an extensive fixed-component metric and an intensive,
sector-balanced metric. Fix all scales analytically. Preserve
absolute level information. Do not independently whiten A and B
or let the number of enumerated four-current entries silently
determine the objective.

Keep sector constraints and worst-component errors beside RMS.

Use the established normalized family:

  L_alpha = integral (p/p0)^(2 alpha) exp(-epsilon p) dp/p,

  P_alpha(p,theta) =
    (p/p0)^(2 alpha) exp(-epsilon p)/(2*pi*L_alpha*p),

on fixed positive endpoints, with feature multiplier

  sqrt(L_alpha)*(p/p0)^(-alpha),

and the canonical scalar factor 2 and complex ghost normalization.

Retain phases, Gaussian amplitudes, exact normalizers, derivative
conventions, and the specified frequency-sharing law.

SU(r) uses r-1 scalar pools and r(r-1)/2 ghost-pair pools here.
A ghost pair has two outputs but one coupled feature law. Count
actual features, parameters, active work, and memory. Equal per-pool
width is not equal resources.

## 4. Derive mechanisms and general theorems

### A. Derivative content and spectral importance

Re-derive alpha=d for the stipulated coincident real directional
derivative. Extend to higher even moments and weighted derivative
tasks, distinguishing positive moments from connected cumulants.

Verify the proposed radial reduction

  M_(2q,d)(alpha) proportional to
  L_alpha^(q-1) * L_(q*d-(q-1)*alpha),

up to alpha-independent angular/amplitude/reference-momentum
factors. Investigate strict log-convexity/Hölder consequences.

Do not infer that minimizing even raw feature moments also
minimizes every higher cumulant or separated complex composite.

Test the role of the ghosts' half-power momentum weight, but
do not assume alpha=d+1/2 without checking angular, phase, and
position dependence.

Factor physical correction vectors into spectral integrals and
group/readout coefficients where possible. Explain which terms
move the optimum away from zero.

### B. Width-dependent minima

At literal infinite width every alpha has zero width bias.
Define a large-width optimum through the leading coefficient norm.

For Delta=c1/m+c2/m^2+..., analyze

  m^2 E_FW^2 =
    ||c1||_W^2 + (2/m)<c1,c2>_W + O(m^-2).

For a nondegenerate minimizer a0 of F0=||c1||_W^2, derive/test

  alpha_star(m) = a0
    - 2*[d_alpha<c1,c2>_W at a0]/[m*F0''(a0)]
    + O(m^-2).

Treat leading-vector zeros, degeneracies, multiple minima, and
boundary optima separately. Predict withheld widths rather than
merely interpolate the measured minimum curve.

### C. Group-theoretic amplification

Generalize the factor nine. Test whether it is a k^2 law for
normalized Cartan finite-width corrections in the replicated
embedding under identical independent species laws.

Derive ghost coefficient sums from roots and embedding multiplicities;
do not fit this law or assume its validity. State exceptions.

Investigate a related k^4 cost law ONLY for the previously used
conditional independent-ghost estimator. Identify where it fails
for raw banks, shared pools, alternative estimators, or allocations.

For higher moments extract root-coefficient power sums and invariant
or basis-dependent contributions. Test dependence on Nk, k/N,
quantum shifts, derivative content, and cancellations.

### D. Continuum-equivalent finite readouts

Keep the full-parent coset stress as baseline. Construct a separately
labelled physical Sugawara stress from the SAME embedded currents
using proper affine normal products.

Establish their continuum quotient equivalence and compute their
auxiliary difference Q. Zero norm in an indefinite auxiliary space
alone is not proof of physical nullness.

Compare finite correction degrees, coefficient vectors, noise,
and alpha optima. Study a bounded family of continuum-equivalent
improvements only after proving its limiting equivalence.

Determine whether parent TT degree three is unavoidable or
removable by another admissible finite lift.

This changes the FINITE READOUT; it is not an unchanged-law
coordinate transformation or a free simplification of baseline B.
Count its construction and application costs.

### E. Actual neural depth

Construct a controlled depth family with a proved common limiting
joint elementary covariance. A tractable deep-linear random-mixing
family can be the first genuine depth control.

Add nonlinear depth only when its limiting kernel is genuinely
matched. Include an exactly function-law-preserving refactorization:
pure computational graph depth must not change finite statistics.

Derive cumulant propagation for genuinely different random-depth
families. Check all ghost/chiral/Hermitian covariances jointly.
Distinguish a new depth result from the derivative-order theorem.

## 5. Full raw-bank covariance and alpha-two tails

This is a priority calculation, not a request for another
inadequately powered brute-force simulation.

For the actual realified finite-network observable vector Y derive

  Sigma_raw = E[Y Y^T] - mu mu^T.

Extend the exact compiler to conjugated moments. A chiral moment
is not a Hermitian variance. Handle the increased degree of products
of bank entries and the proper estimator for connected correlators.

Make a substantive attempt at the ENTIRE original SU(6) parent-bank
covariance, then selected larger parents. If dense storage is
unnecessary, supply an exact matrix-vector interface, trace,
principal subspace, and controlled spectral bounds.

A heuristic diagonal approximation is not a full-covariance result.

Use

  Sigma_raw = E[Cov(Y|Z)] + Cov(E[Y|Z])

to account for variance removed by conditional integration. Derive
the omitted first term instead of calling conditional covariance raw.

Compute, for the specified unbiased sample mean,

  MSE = ||mu_m-mu_infinity||_W^2 + tr(W*Sigma_est)/S.

Derive changes for nonlinear estimators. Optimize alpha, width,
and sample count at fixed work. Determine Gaussian-limit noise
floors and whether they differ across physical realizations.

Resolve alpha-two uncertainty through exact positive moment
integrals, radial stratification, proposal mixtures, conditional
higher-moment integration, and/or rigorous moment bounds.

Finite positive endpoints imply finite moments here; the problem
is rare-event coverage, not automatically infinite variance.
Revisit integrability during regulator removal.

Quantify a rare band's probability, contributions to mean/variance,
and miss probability over the actual number of independent
features. Account for sharing. Robust mean estimators alone do
not certify a virtually unseen tail without additional information.

Preserve the TARGET architecture when importance sampling E[Y]:
derive correct likelihood ratios. Changing the feature distribution
without compensation creates a new finite architecture.

Weights for repeated-index and multi-feature moment integrals
must be derived separately. Stratified non-i.i.d. features also
define a different architecture unless used only as a correctly
weighted integration procedure.

Validate uncertainty with fresh batches, expected tail counts,
and justified finite-sample bounds. Gaussian polynomial observables
are unbounded; do not apply bounded-variable inequalities blindly.
Retain failed coverage checks and charge proposal/pilot costs.

## 6. Global alpha optimization and improved spectral families

Analyze alpha approaching both infinities at finite endpoints.
Determine whether each objective is coercive, attains a finite
minimum, or approaches an infimum at infinity. Oscillatory bias
cancellations can defeat positive-moment arguments.

Where possible, enclose all minimizers in a finite interval and
certify them using derivative bounds, adaptive interval integration,
and subdivision. High precision alone is not global certification.

Give distinct optima for positive moments, full-bank bias,
sector-constrained/minimax bias, raw MSE, conditional MSE, and cost.
Never redefine the objective using final validation data.

After the one-parameter study, investigate low-complexity positive
radial mixtures/density families with architectural compensation
preserving elementary covariance exactly.

Derive variational bounds for suitable positive-moment/vector-integral
objectives and measure the power-law family's gap. Nonlinear current
bias need not share the optimum of linear importance sampling.

Optimize scalar/ghost alpha and unequal widths using the multivariate
finite-width expansion. Use principled constrained optimization,
not a tiny grid labelled optimal. Freeze selections before validation.

## 7. Regulator robustness and joint limits

Maintain same-regulator Gaussian targets for clean width-bias
comparisons. Separately require a meaningful common continuum-error
budget for practical WZW claims.

The existing main cutoff dominates total continuum error. Include
settings where continuum error is actually controlled. Preserve
and explain the ranking reversal rather than tuning it away.

Study dependence on

  N,k,representation,m,p_-,p_+,epsilon,r_min,objective.

Use the previous p_-=t, p_+=t^(-2), epsilon=t path and at least one
genuinely different path. Track dimensionless scales and verify
reference-momentum invariance.

Derive sufficient and, where possible, necessary width growth
from actual coefficient and raw-variance asymptotics. Identify
crossovers, logarithms, noncommuting limits, and path dependence.

Determine whether optimized alpha approaches zero, a derivative-
weighted value, another limit, or no universal limit.

Construct robust/minimax designs over a predeclared regulator/
separation domain. Successful transfer to a few settings is not
regulator-independent optimality.

Seek explicit counterexamples or proofs when one alpha cannot
optimize competing derivative/observable tasks.

## 8. Actual finite-network learning

The one-gain calibration is not a full neural-weight experiment.
Execute a nontrivial task using finite Fourier fields and fixed
physical current maps once noise analysis supports the budget.

Train an ensemble of finite networks or a shared parameterization
of amplitudes, phases, and/or frequency transport. Define what is
trainable, what remains random, and the inference-time object.

At least one main experiment must train more than a scalar gain
or elementary covariance multiplier. A deterministic field product
is not a quantum expectation. Training fixed integration atoms
is an empirical quadrature problem, not automatically learning
a population distribution.

Do not append a free physical-output regressor bypassing the
fields. Use analytic machinery for independent labels and checks,
not as a substitute for the sampled training forward pass.

Compare alpha zero, bias-optimal, MSE-optimal, robust, and validated
layer/species-aware rules. Match information and resource budgets.

Cross-A/B learning needs a COMMON physical target with controlled
cutoff error. Their same-regulator Gaussian targets are not
automatically identical. Keep within-representation alpha
comparisons distinct from cross-representation claims.

Measure target-aligned response kernels, finite-width kernel drift,
gradient noise, conditioning, accessibility, held-out current/stress
loss, and work to tolerance.

Use transported optimizer/constraint controls for pure coordinate
changes. Ordinary and preconditioned/natural-gradient training are
different algorithms.

Run multiple complete independent trainings with predeclared
improvement/equivalence thresholds. Freeze hyperparameters before
final validation. Test whether the predicted bias/noise/response
mechanism explains observed learning.

A well-supported null or disadvantage is a useful result. Do not
change the task after inspection to manufacture an advantage.

Include a non-neural/exact-quadrature reference when it solves the
same task. Report selection, pilots, compilation, training, and
inference separately, including one-execution and amortized costs.

## 9. Effective interactions, locality, and positivity

Investigate these questions rather than repeating “not claimed”.

Start with the finite-dimensional realified characteristic
functional and its cumulant expansion. Derive leading elementary
connected kernels and propagate them through composite readouts.

Use effective actions or amputated vertices only with covariance
inversion, source, zero-mode, and regulator assumptions explicit.
A formal cumulant expansion is not automatically a global positive
density; polynomial Gaussian observables can lack real-source
moment-generating functions.

Test momentum support, translation/rotation symmetry, permutation
identities, scaling, and cluster behavior.

Determine whether corrections admit a finite local operator basis,
a controlled derivative expansion, nonlocal interactions, or
explicit symmetry-breaking couplings. Require predictions for
unused observables, not just a fit to the original bank.

Origin dependence through sums of positions may obstruct a
translation-invariant local interpretation. Prove the relevant
statement under explicit hypotheses.

Positive auxiliary sampling does not imply physical reflection
positivity. Test the appropriate physical radial/reflection Gram
conditions and distinguish them from auxiliary positivity and
continuum quotient unitarity.

Investigate positive-architecture conditions for cancelling a
whole leading correction sector. Signed estimator subtraction,
null-lift improvement, and a new positive architecture are
different interventions and must remain separately labelled.

## 10. Cost and the scope of compression

Construct cost-error-noise Pareto frontiers per pair and objective.
Compare equal width, equal total features, and optimized allocations.

Determine whether direct realizations still dominate after BOTH
sides receive comparable spectral/readout/estimator optimization,
or whether particular tasks/pairs favor the parent.

Explain crossovers through group factors, derivative spectra,
finite lifts, conditioning, or variance—not field count alone.

Universal optimality requires an admissible architecture class,
task family, regulator regime, and cost model. Within tractable
classes derive attainable designs, lower bounds, or counterexamples.

If no universal ordering exists, demonstrate this with explicit
reversals or a precise argument, not a slogan. Level-rank
equivalence alone does not define computational cost.

## 11. Required outputs

Produce:

- A pair registry with algebra checks, readout hashes, completed
  sectors, feature/parameter counts, and measured costs.
- Exact coefficient catalogues and derivations of spectral,
  group-theoretic, width-optimum, finite-lift, and depth results.
- Per-pair width/alpha and sector heatmaps, alpha-star curves,
  equal-budget plots, regulator crossovers, and Pareto frontiers.
- A substantive original-full-parent raw covariance/MSE result,
  or certified bounds sufficient to resolve a specified design.
- A tail-resolved alpha-two benchmark with justified uncertainty.
- Global/interval optimality certificates and precise open cases.
- Actual finite-network training results and informative nulls.
- Effective-interaction/locality/positivity results or sharpened
  obstructions with explicit evidence.
- A comprehensive report, collaborator handoff, Physics-for-AI
  conclusions, manifests, numerical arrays, and runnable commands.

Shared color scales require comparable metrics. Distinguish
exact/integrated, bounded, and sampled cells. Huge widths evaluated
analytically are not simulated networks.

Triangulate delicate results with exact combinatorics, independent
integration, high precision plus error control, and fresh sampling.
Software tests do not prove every scientific interpretation.

## 12. Execution and acceptance

Work through durable milestones:

M1: reproduce baseline; generalize compiler and algebra; execute
    the core many-pair coefficient atlas.

M2: derive spectral/group/width mechanisms; test shared parents,
    finite lifts, and larger pairs.

M3: resolve original-full-parent raw noise and alpha-two tails;
    optimize bias-noise-cost and certify alpha intervals/tails.

M4: establish joint-limit/robust designs; execute actual neural
    training and depth controls.

M5: complete effective-interaction, lower-bound/counterexample,
    and cross-pair synthesis; independent end-to-end audit.

Parallelize independent workstreams when supported. Do not stop
at M1 or turn M3–M5 into generic future-work paragraphs.

Every initially unresolved direction requires a substantive
derivation, experiment, or sharpened obstruction. A negative
scientific result is acceptable; an unattempted question is not
a completed milestone.

If a real session limit intervenes, preserve the completed
evidence, exact remaining steps, and next runnable command.
Do not invent background continuation or completed cells.

Conclude explicitly:

- What determines alpha: derivatives, group data, readout, depth,
  noise, or their interaction?
- Which laws generalize to unseen pairs?
- What is invariant under same-theory replacement, and what
  changes in finite realizations?
- Does analytical design improve estimation, learning, both,
  or neither?
- Can improved finite architectures remove leading errors or
  improve uniform scaling, and at what cost?
- What is proved about optimality or impossibility within a
  declared class?

Check relevant primary references without importing their
hypotheses uncritically: de Boer–Feher (hep-th/9611083),
Ostrik–Sun (1208.5131), Halverson–Maiti–Stoner (2008.08601),
Bach (JMLR 18(21), 2017; 1502.06800),
Jacot–Gabriel–Hongler (1806.07572), and Zhang (2604.27050).

Zhang’s alpha convention is opposite to the project’s massless
power-law specialization. Scalar positive-moment/noise results
are not automatically theorems about Wakimoto composites.
Use additional literature to resolve concrete methodological
gaps, not as a replacement for executed new analysis.