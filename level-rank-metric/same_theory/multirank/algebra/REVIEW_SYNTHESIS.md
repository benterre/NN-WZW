# Independent review of the multirank synthesis

The reviewed main, regulator, noise, and literal-response reports are consistent with the completed algebra calculation. No contradiction or unqualified stochastic speedup remains in the reviewed conclusions. This was a derivation, implementation, and saved-array review, not a repeated numerical sweep. The reviewed file hashes and local-link checks are in [synthesis_review_checks.json](synthesis_review_checks.json). The main report remains under final assembly; its collaborator-summary link did not yet resolve when checked.

## Scope and fixed physical metric

The distinction between a full polynomial construction and a selected physical bank is retained. Core pairs have complete current and stress readouts with selected rank-aware observables; extension pairs have exact Cartan reductions. Neither implies exhaustive color-tensor enumeration. The all-rank root replication law is exact. The complete cubic stress-recipe identity remains checked on specified finite catalogues, with arbitrary-rank proof explicitly unresolved.

The original bank uses thirteen complex patterns at four configurations, with real metric $I_{104}/104$. The enlarged fresh bank has sixteen patterns and metric $I_{128}/128$. To avoid conflating those metrics, a saved-array supplement now evaluates the first thirteen patterns at fresh configurations in the unchanged original metric. At alpha 1.04 and width 8192, coset, midpoint, and physical Sugawara width RMS values are respectively 0.00950278142805, 0.00963179660310, and 0.01001512588946. The midpoint's full-metric disadvantage survives. Added probes are separately reported; no new objective was selected. See [fresh_fixed_metric.json](lift_full_bank_results/fresh_fixed_metric.json) and the algebra report.

The physical equality of stress lifts is restricted to the simple continuum quotient. Nonzero auxiliary polynomials, finite-cutoff Ward residuals, finite-width bias, and raw Hermitian noise remain distinct. Improvement of one stress sector is not described as improvement of the full bank.

## Three different rank-and-level statements

For a diagonal physical generator, let $w_e$ be its active ghost-pool weights. Tensor embedding repeats each active root $k^2$ times. Thus the root power tensors and equal-width Cartan correction carry a factor $k^2$. At fixed active feature budget, the attainable allocation bound involves $(\sum_e|w_e|)^2$, giving a $k^4$ deterministic bias coefficient. A separate conditional-estimator work law gives $k^4$ only under its stated leading-variance and matched-bias hypotheses.

Neither statement fixes raw variance. For the normalized first simple-root Cartan, let $S_2$ be the sum of squared scalar coefficients and $G_2$ the sum of squared root weights. Their direct values are $(N+k)/2$ and $N/2$; their parent values are $k(Nk+1)/2$ and $Nk^2/2$. The separated-point leading Gaussian raw variance is proportional to $(2S_2+4G_2)^2$. Substitution gives

```math
\frac{V_B}{V_A}\longrightarrow
\left[\frac{k(3Nk+1)}{3N+k}\right]^2.
```

Here $V_A,V_B$ are the raw variances under the two positive sampling laws at Gaussian width, with fixed nondegenerate insertion positions and the controlled cutoff limit stated in the noise report. This derivation independently confirms the report's ratio and its distinction from either $k^4$ statement. The notation $S_q$ for root tensors in the algebra report and $S_2$ for scalar coefficients in the noise report has different local definitions; they must not be substituted across reports without that dictionary.

## Alpha-two raw-variance powers

The positive repeated-feature constants in the noise report are consistent with independent low-momentum counting. For clarity, the following intermediate counts use reference momentum one. At four, six, and eight ghost fields, the relevant Gaussian amplitude products give respectively coefficients 4, 24, and 144 before radial integration. At alpha two their leading infrared integrals are consequently $2L_2p_-^{-2}$, $(24/5)L_2^2p_-^{-5}$, and $18L_2^3p_-^{-8}$, with the appropriate conjugated field counts.

For the one-inverse-width variance term, the four-field block and surviving local Hermitian pairs contribute $16+48+16=80$ times $L_2p_-^{-2}\epsilon^{-2}$. Removing the one-pool covariance product subtracts 16, leaving 64. The full-current covariance product adds the separately stated term involving $G_2$ and $S_2$. For the two-inverse-width term, four surviving Hermitian-pair choices each contribute $2/\epsilon$, multiplying the six-field coefficient. For the three-inverse-width term the eight-field block alone supplies the leading power. These calculations give the reported constants 6912/5 and 3888 after inserting $L_2\sim6\epsilon^{-4}$.

Here $L_2$ is the exact alpha-two radial normalizer, $p_-$ the infrared endpoint, and $\epsilon$ momentum damping. For reference momentum $p_0\ne1$, the intermediate four-, six-, and eight-field expressions contain additional factors $p_0^4,p_0^8,p_0^{12}$; these cancel against the corresponding normalizer powers. The final coefficients are reference-momentum independent. This clarification was sent to the noise author.

Along $p_-=c\epsilon$, with fixed positive $c$, the four coefficient powers are therefore $\epsilon^{-4},\epsilon^{-8},\epsilon^{-14},\epsilon^{-20}$. Positivity of their leading constants gives the stated relative-width requirement $m\epsilon^{16/3}\to\infty$ and absolute variance-excess requirement $m\epsilon^8\to\infty$. They concern the specified raw Cartan sector, not full-bank sufficiency. The exact conjugated partition implementation and saved six-regulator convergence ratios support the calculation; no enormous finite-width interpolation was used.

## Regulator and learning interpretations

The regulator report retains exact finite normalizers, separates ultraviolet-tail underflow from zero error, and distinguishes numerical precision comparisons from outward-rounded interval bounds. Its width exponent is a sufficient bound for the specified chiral recipe catalogue and alpha interval. It is not a bound for coincident Hermitian noise. The common continuum error budget is mathematically attained at analytically evaluated enormous widths; the report correctly avoids presenting it as a practical sampled-network result.

The literal response experiment trains actual finite-network amplitude laws while keeping elementary covariance fixed. Its targets depend on the chosen realization and spectral arm, and teacher and student share the underlying randomness. It consequently supports recovery of this stipulated family, not a matched-common-CFT compression claim. The binomial intervals correctly refer to success of the complete finite-validation procedure. The conservative multiple-comparison conclusion, output-kernel drift identity, and distinction between parameter and output geometry are internally consistent.

The new population-response supplement is explicitly conditional on a parameter enclosure and ordinary floating evaluation. A potential factor-of-two concern in its direct ghost moment envelope was resolved: within each ghost neuron the two real transformed amplitudes have relative imaginary phase. Their pointwise squared modulus has no cross term. Minkowski in the $L^{q/2}$ norm then bounds the paired neuron's $L^q$ norm by the common amplitude bound without an extra square-root-of-two factor. The same argument applies to each parameter derivative. The author is adding this explicit derivation and independent off-axis checks. The reported population bounds remain upper bounds under the declared assumptions, not comparative lower bounds or certified optimizer convergence.

The separate population-mean experiment is still being finalized at the time of this review. Its final result table and optimization claims are outside this review's completion statement. The synthesis's current distinction between estimator-based means and literal single-network responses is appropriate.
