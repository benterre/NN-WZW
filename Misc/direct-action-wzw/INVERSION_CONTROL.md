# Exact inversion pairing of the direct NN fields

Exact target inversion gives a modest further variance reduction on the saved $SU(2)$ ensemble. The remaining stress-fit error and shape residual are too large for a continuum central-charge claim.

This is the production follow-up to [the second Poisson-control study](SECOND_STEIN_CONTROL.md). The second control passed its identities but became less efficient at stronger cubic coupling. The present calculation uses the first control and an exact symmetry of the finite NN measure.

## Finite-measure identity

For the exponential NN coordinates, changing all weights as $\theta\mapsto-\theta$ gives $g\mapsto g^{-1}$. The kinetic action and Haar density are even, while $W=k\Gamma$ is odd. The metric stress is even, including its finite face quadrature. Target inversion acts on the group field; it does not assume a reflection symmetry of the triangular mesh or its quadrature.

Let $\phi(\theta)=e^{-iW(\theta)}$ and let $O_+(\theta),O_-(\theta)$ denote any estimator evaluated at $\theta,-\theta$. Averaging the two contributions gives

```math
N_O(\theta)=\frac{\phi(\theta)O_+(\theta)+\phi(\theta)^*O_-(\theta)}{2},
\qquad
D(\theta)=\frac{\phi(\theta)+\phi(\theta)^*}{2}=\cos W(\theta),
\qquad
\langle O\rangle=\frac{\mathbb E_+[N_O]}{\mathbb E_+[D]}.
```

The cosine remains signed. Replacing it by its absolute value, dropping it, or treating the reflected configuration as another independent sample would change the calculation.

For the first Gaussian-Poisson control, write $O_\pm=E\pm iH$, with $E$ and $H$ allowed to be complex because the stress is a complex spatial component. Then

```math
N_O=\cos W\,E+\sin W\,H.
```

The code evaluates both controls using the exact score transformation

```math
\delta(\theta)=\nabla S(\theta)-\theta,\qquad
\delta(-\theta)=-\operatorname{Re}\delta(\theta)+i\operatorname{Im}\delta(\theta).
```

The spatial stress and its quadratic products are never conjugated. The fitted pole coefficient remains complex. The inversion identity itself does not require an integration-by-parts boundary assumption; a paired Stein estimator still inherits the boundary assumptions of its underlying Stein control.

One-point and pair numerators share the same signed denominator. The connected correlator is

```math
G_{pq}=
\frac{\overline N_{T_pT_q}}{\overline D}
-\frac{\overline N_{T_p}\,\overline N_{T_q}}{\overline D^{\,2}}.
```

Every delete-block replicate recomputes both ratios and the disconnected subtraction. Denominator signal-to-noise must exceed five, and zero full or delete-block denominators are rejected.

## Saved ensemble and actual results

The calculation used the existing $n=24$, $k=128$ ensemble, with four chains and 4096 total retained configurations. It generated no new Monte Carlo samples. It kept the previous fixed physical probes, geometric window, and unweighted complex pole fit. The cutoff and angular limitations of that window remain in force.

All recomputed positive first-control observations are bitwise identical to the saved source. Four predetermined configurations tested target inversion directly: the largest error among the potential, Haar factor, Wess-Zumino term, stress, matrix inverse, and score relations was $1.14\times10^{-13}$. Separate tests cover random NN fields in both algebra and normalized-quaternion interpolation.

At block size 32, the geometric window gives:

| Estimator | Real pole coefficient | Imaginary pole coefficient | Relative shape residual |
|---|---:|---:|---:|
| Raw complex phase | $18.84\pm24.28$ | $24.91\pm25.65$ | 0.982 |
| Raw inversion paired | $-2.03\pm19.65$ | $4.88\pm17.19$ | 0.999 |
| First Stein, complex phase | $2.066\pm1.391$ | $-2.009\pm1.186$ | 0.925 |
| First Stein, inversion paired | $2.990\pm1.008$ | $-1.701\pm0.818$ | 0.785 |

The inversion-paired first-control errors at block size 16 are 0.913 and 0.849. The difference from the unpaired first-control coefficient is $0.923\pm0.954$ in the real part and $0.308\pm0.919$ in the imaginary part, using their paired block-32 covariance. The real standard error improves from 1.391 to 1.008; this does not settle the pole amplitude or the shape.

![Measured errors on the same fixed geometric window](output/direct_wzw_followup/su2_hmc_pilot_k128_n24/antithetic_analysis/variance_comparison.png)

The signed cosine is negative for 23.27% of samples. Its mean is 0.402265, and its block-32 signal-to-noise ratio is 36.63. Its estimated integrated autocorrelation time is 1.657, effective sample size is 2471, and split $\widehat R$ is 1.000775. The actual connected-fit influence has effective sample sizes 2472 and 2851 for its real and imaginary parts. These diagnostics describe the sampled finite ensemble.

Using all probe separations gives the more precise diagnostic coefficient $3.8542+0.0074i$, with errors 0.0513 and 0.0451. Those additional probes include unresolved ultraviolet separations. Their relative shape residual is 0.536, and this fit is not accepted as a continuum measurement.

## Implementation and audit

`direct_wzw_antithetic.py` computes the full complex score in small CPU batches, checks the saved first-control observations, constructs inversion-paired numerators, and saves the raw controls, full block covariance, denominator diagnostics, and fit influences. CPU execution of this saved-data analysis took about 605 seconds.

```text
python direct_wzw_antithetic.py output/direct_wzw_followup/su2_hmc_pilot_k128_n24 --output output/direct_wzw_followup/su2_hmc_pilot_k128_n24/antithetic_analysis_new
python -m unittest test_direct_wzw_antithetic -v
```

The five independent tests cover actual group-field inversion, an analytically integrated complex toy, literal signed connected subtraction, unstable full/delete-block denominators, and finite-input arithmetic overflow. An independent agent also checked the connected covariance with boolean deletion masks and checked the influence by perturbing sample weights.

The original run froze its protocol and six local source hashes. During the run, review identified two missing fit/serialization dependency hashes. The unchanged sources were archived and those two hashes were added in a separately dated `supplemental_source_manifest.json`. The initial protocol was preserved. Future runs freeze and copy all eight dependencies before evaluation.

Review also found that extreme finite inputs could overflow after connected subtraction while retaining a valid flag. The source now rejects that arithmetic. A separate `post_run_guarded_audit.json` replays all eight actual block analyses with the corrected guard: estimates, replicas and covariance are bitwise unchanged, and all 61 saved numerical arrays are finite. The original and corrected source copies are both retained.

The matrix-field observable provides a separate test of the interaction. `direct_wzw_field_audit.py` independently replays its saved full-Wess-Zumino and Wess-Zumino-removed estimates and their paired difference. All four available archives pass at block sizes 16, 32 and 64. Literal-mask covariance agrees within $1.9\times10^{-17}$; representative explicit Pauli-matrix products agree within $6.7\times10^{-16}$. These checks are saved under each run's `field_correlators_stats_v2` directory. They establish the finite-estimator calculation, not a continuum primary identification.
