# Independent review of regulator and finite-field learning calculations

Reviewed `regulators.py`, `check_regulators.py`, `analyze_regulators.py`, `learning/finite_fields.py`, `learning/run_learning.py`, and `learning/production_v2/results.json`. No files outside the mechanisms folder were edited. Small independent executed checks are in [results/root_review/results.json](results/root_review/results.json), reproduced by:

```powershell
./.venv/Scripts/python.exe level-rank-metric/same_theory/multirank/mechanisms/review_checks.py --output level-rank-metric/same_theory/multirank/mechanisms/results/new_root_review
```

## Regulator conclusions

The finite normalizer is retained. The extra reference-momentum factor in each repeated radial term cancels the reference-momentum dependence of $L_\alpha^{r-1}$ correctly. The multiplication rule used to propagate omitted-UV errors is valid. It controls UV truncation, not all floating-point special-function and infrared quadrature error; the independent finite quadrature and high-precision comparisons are correctly separate checks.

For $p_-=t^h$, $\epsilon=t$, and $p_+=t^{-s}$ with $s>1$, the sufficient repeated-feature exponent is

```math
b_{r,n}(\alpha)=2(r-1)\max(\alpha,-h\alpha)
+\max(n-2\alpha(r-1),-h[n-2\alpha(r-1)],0).
```

Here $2r$ is feature-block size and $n$ its momentum power. At zero exponents there are additional logarithms. Separated chiral two-point jets, with $r=1$, use bounded Abel limits separately; this exception must not be extended to coincident or Hermitian raw moments.

Each expression above is convex in alpha. Consequently the finite maximum of sums of such exponents divided by inverse-width degree is convex, and its supremum over $[-1/5,6/5]$ lies at an endpoint. Independent **exact rational** checks give maximum thresholds $24/5$ on path I and $26/5$ on path II for both original representations. Thus width growth $t^{-25/4}$ has positive slack on the entire declared alpha interval, including the logarithms. It is a sufficient bias bound, not a necessary-width law or raw-variance bound.

The six-cell robust objective and the intermediate-regulator holdout are well defined and separate. The selected robust alpha is a finite-domain/grid design; neither three decreasing regulator values nor this exponent argument establishes a continuum-wide limiting optimum.

One issue was identified in the inherited binary64 tail return: tiny positive upper bounds can underflow to zero. The new `analyze_regulators.py` keeps multiprecision positive tails through error propagation and records their logarithms. This addresses the underflow interpretation. Its stated bound scope appropriately does not claim a universal floating-point interval enclosure.

## Literal neural fields and parameter learning

The scalar derivative signs and orders agree with $s=-i\partial\phi$, and the complex ghost prefactor and derivative phase shifts agree with the fixed finite architecture. The new normalized odd sine basis is orthonormal under the standard Gaussian law. Independent 100-node Gaussian quadrature gives a maximum basis-Gram error $2.22\times10^{-15}$. Centeredness, variance one, independent species, and ghost sign symmetry therefore preserve every elementary chiral and Hermitian covariance for every parameter setting.

Independent finite differences of the complete current and stress forward passes give relative Jacobian errors $1.29\times10^{-10}$ for A and $1.08\times10^{-10}$ for B on unused small batches. The four trainable parameters change amplitude shape, not only a common gain. This is a real finite-network parameter-family experiment with fixed physical polynomial outputs.

Its statistical task is nevertheless stronger supervision than learning quantum expectations: student and teacher see the same random input realization, and labels are complete current/stress responses. Each alpha gives a different finite response target, even though elementary covariance agrees. The code states these distinctions. Results should not be used as evidence of learning a common cross-representation continuum correlator bank or extracting quantum means from noisy network draws.

### Three diagnostic issues identified and sent to the root task

1. The historical optimizer gradient divides the realified residual by twice the number of complex coordinates, but the recorded per-example gradient contributions lacked that factor two. Their mean equals twice the optimizer gradient; their covariance is four times the corresponding optimizer-gradient covariance. The identity was independently checked to roundoff. Training updates are unaffected. The root task is preserving the historical records and producing a corrected diagnostic replay.

2. The historical field named `response_kernel_relative_drift` measures the parameter Gram $J^TJ$, not the output response kernel $JJ^T$. Their nonzero eigenvalues agree, but their drifts differ. On independent small batches, A's actual output-kernel drift is 0.06790 versus parameter-Gram drift 0.03779; B's values are 0.11243 versus 0.03207. With $J_0$ and $J$ the initial/final real Jacobians, the memory-efficient correct expression is

```math
\frac{\|JJ^T-J_0J_0^T\|_F}{\|J_0J_0^T\|_F}
=\frac{\sqrt{\|J^TJ\|_F^2+\|J_0^TJ_0\|_F^2-2\|J^TJ_0\|_F^2}}
{\|J_0^TJ_0\|_F}.
```

The Frobenius norm is denoted $\|\cdot\|_F$. Independent explicit output-kernel construction agrees with this small-Gram expression below $5\times10^{-15}$.

3. Historical training-loop timing excludes teacher and initial-student forwards, initial Jacobian/Gram diagnostics, and fresh teacher/initial evaluations. Those are valid loop timings but not complete per-training cost. The omitted phases matter particularly for the six-step preconditioned solver. The root task is adding an enclosing cost benchmark and retaining the old timing interpretation.

### Confidence and provenance

The exact binomial confidence bound across twelve independent complete runs applies to the probability of passing the **finite-validation-batch improvement gate**. It is not by itself a confidence bound for population expected-loss improvement under unbounded composite outputs. This distinction is required even when all twelve runs pass. Near-roundoff preconditioned losses are also unsuitable for meaningful alpha rankings.

The root task confirmed that all 138 retained production-v1 fits already used the sine basis; the earlier Hermite proposal was abandoned before execution. A full diagnostic replay is being used to verify the initial-gradient records and thereby training-draw/basis identity. The resume code checked the protocol hash only, so recording this additional provenance is appropriate.

The planned sixteen-comparison Holm family is conservative when roundoff-floor preconditioned comparisons are assigned p-value one. The strongest reported ordinary comparison has eleven wins in twelve trials, one-sided exact p-value 0.0031738, and corrected p-value 0.05078125. It therefore does **not** support a 5% familywise alpha-advantage claim.

The independent review's live Progress Relay connection and bounded terminal flush both succeeded. These software checks do not imply viewer confirmation or prove additional scientific claims.

### Population response bound after the review

The executed supplement [POPULATION_RESPONSE_BOUNDS.md](POPULATION_RESPONSE_BOUNDS.md) now bounds population response loss directly from the recovered parameters, under an explicit 1e-14 parameter-rounding enclosure assumption. It supplies small bounds for all A arms and three B arms, a weaker bound for B zero, and an inconclusive bound for B bank-bias. It uses exact finite-law envelopes and unchanged polynomials, not sample-loss concentration. The proof is analytic; numerical evaluations and training are not interval-certified. This supplements, but does not reinterpret, the empirical-gate binomial statements above.

Independent paired-ghost review: the direct Minkowski envelope remains correct because each neuron pairs real amplitudes with relative complex phase ±i. Applying Minkowski to the squared modulus before summing neurons avoids an unnecessary square-root-of-two factor. Eight additional mixed-phase tests passed; all fifteen population tests pass, and the full 120-fit replay reproduced every saved bound exactly with connection and flush verified. See the explicit proof and review section in POPULATION_RESPONSE_BOUNDS.md.
