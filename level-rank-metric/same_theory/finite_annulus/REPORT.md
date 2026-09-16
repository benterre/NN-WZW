# Same-theory currents: manuscript reconciliation and finite neural ensembles

Completed 16 September 2026. CPU only. This continues the existing direct $SU(2)_3$ versus parent $SU(6)_1$ current-sector comparison. The earlier algebra results are retained; no charged-block or generic metric campaign was started.

**The continuum same-theory interpretation survives. Identifying the literal manuscript ensemble with the report's implementation does not survive without qualifications.** They differ in field normalization, stress-tensor prescription and frequency sharing. Finite cutoffs also leave measurable current differences. The new experiments retain and resolve finite-width terms, while separating their expectation from the infinite-width Gaussian expectation.

## Quantities and conventions used

The detailed [convention ledger](CONVENTION_LEDGER.md) is part of this report. It gives the complete probability law, all normalization factors, the current map, stress derivation, derivative kernels, repeated-feature contractions and source discrepancies. The read-only manuscript hash is recorded in [SOURCE_MANIFEST.json](SOURCE_MANIFEST.json).

| Quantity | Construction and meaning |
|---|---|
| Finite normalization | Integrate the damped log-uniform radial law exactly; retain both endpoints in $L=E_1(\epsilon_p p_-)-E_1(\epsilon_p p_+)$ |
| Physical current distance | Use the previously fixed engineering-scaled current/stress coordinates, split into real and imaginary parts; the original 104-dimensional metric remains $W=I/104$ |
| Fresh relative error | Euclidean norm of the residual on four new configurations divided by the target vector norm; an analogous fixed metric is used, without fitting a whitening transform |
| Excluded-component error | RMS residual on current patterns $(1,1),(1,0,2),(0,1,0,2)$, removed from both discovery and calibration |
| Ward residuals | Compare new three-current, four-current and stress–current–current correlators to the appropriate Ward combinations of their own lower correlators; evaluate derivatives by Wirtinger finite differences |
| Finite Cartan mean | The expectation of the specified finite-network two-point readout, retaining repeated indices; distinct from its Gaussian limit |
| Sampling uncertainty | Independent-ensemble standard errors, real/imaginary covariance, 16 batch means and descriptive confidence margins |
| Cost at matched precision | CPU time to meet a prespecified physical-error threshold and a prespecified standard-error threshold, including feature generation, two cutoffs and variance reduction |

The fixed physical coordinates, target and current readout are not recalibrated on the new test positions. The target is the previously established continuum current-sector expectation. These quantities compare correlators; they do not equate the probability laws of complex neural outputs with a chiral Wick functional.

## 1. What the manuscript reconciliation establishes

The manuscript was read in full and left unchanged. Its SHA256 is `88905fdab37128aa4c4dde48e0ea8fed6f21a7dfc730ad7ccbf6577e6333e91b`. Both original Python implementations were inspected as text, without importing modules that initialize CUDA.

The manuscript's damped radial law is correct when its annulus factor means an indicator. The exact polar density is $e^{-\epsilon_p p}/(2\pi Lp)$ and the area-density normalizer is $2\pi L$. Momentum damping and Bessel damping are different parameters. For separation radius $r$ and harmonic $h$, the Bessel damping is $\epsilon_p/(2hr)$, including the factors of four and eight in repeated-feature terms.

The raw scalar and ghosts need different, cutoff-dependent rescalings. Both ghosts receive the same complex square-root prefactor. With those factors in place the existing canonical current map is consistent with the original Wakimoto construction. The literal raw manuscript readout is retained separately; it is not silently called the normalized model.

The stress discrepancy is substantive. Centering a commuting Sugawara polynomial does not give the affine normal product. The canonical result contains the background charge and a different ghost coefficient. At level three, the normalized literal polynomial has twice its fourth-pole coefficient equal to 1.72, whereas the canonical stress has central charge 1.8. The former number is not a different WZW central charge. A focused executable regular-product calculation checks the complete correction.

The ledger also identifies the scalar–derivative sign error, the missing ghost variance factor, the factor-of-two error in the coincident ghost fourth moment, the stress-expansion coefficient error, and implementation-specific regulator/width/denominator inconsistencies. It does not patch the working manuscript.

The original rank-two construction shares scalar and ghost frequencies. The report's construction uses independent species. Their elementary covariances agree after normalization, but a mixed scalar–ghost connected fourth moment is $D/m$ for shared pools and zero for independent pools. At the independent-check positions, $D=-66.3934014-106.9819640i$. Direct angle integration and the derived finite-Bessel expression differ by $2.9\times10^{-12}$. This establishes a finite-width distinction without restarting the higher-current program.

## 2. Finite-annulus kernels and the Cartan benchmark

The independent checks reproduce the requested coefficients from the actual A and B current polynomials. Using the normalized finite kernels $K_1,K_2$ defined in the ledger,

```math
C_A=\frac52K_2-K_1^2,\qquad
C_B=\frac{21}2K_2-9K_1^2,\qquad
C_B-C_A=8(K_2-K_1^2).
```

These are dimensionless Gaussian means of $(z-w)^2J^3(z)J^3(w)$. The continuum value is 1.5 for both. They need not agree at finite cutoff: products of regulated elementary contractions retain different scalar and ghost contributions.

The following values use $z=1.3+0.1i$, $w=0.3+0.05i$. The lower endpoint is 0.001 except for the controlled fine row, which uses $10^{-5}$.

| Upper endpoint | Momentum damping | K1 | K2 | K4 | A Gaussian Cartan | B Gaussian Cartan |
| --- | --- | --- | --- | --- | --- | --- |
| 80 | 0.1 | 0.95013735 | 0.923986639 | 2.18027424 | 1.40720561 | 1.57701086 |
| 1000 | 0.1 | 0.950123531 | 0.925248834 | 0.891168411 | 1.41038736 | 1.59050024 |
| 80 | 0.000125 | 1.043078 | -2.55869962 | 3615.24832 | -7.48476078 | -36.6584515 |
| 1600000 | 0.000125 | 0.999937578 | 0.999906367 | 0.999863452 | 1.49989076 | 1.50014042 |
| 1000 | 0.075 | 0.962572026 | 0.943885756 | 0.918243087 | 1.43316948 | 1.57189629 |
| 1000 | 0.0375 | 0.981275674 | 0.971918296 | 0.959057085 | 1.46689379 | 1.53902458 |

The old finite-annulus Cartan values 1.4072056144 and 1.5770108582 are reproduced. This does **not** make upper cutoff 80 an infinite annulus. Even at damping 0.1, its fourth derivative kernel is 2.18027 instead of approximately 0.89117 with upper cutoff 1000. High derivative orders expose the endpoint more strongly than the first kernel.

At damping 0.000125, upper cutoff 80 gives $\epsilon_p p_+=0.01$, $K_2=-2.55870$, and Cartan means about -7.48 and -36.66. These are actual finite oscillatory integrals, not numerical evidence against the continuum embedding. An extrapolation that halves damping while keeping this endpoint cannot repair the missing tail.

For controlled fine validation, the upper endpoint is 1,600,000. The two damping values give UV products 200 and 100. The calculation uses the Abel integral minus an independently evaluated IR interval, with an explicit upper incomplete-gamma tail bound. Finite moderate-cutoff integrals are also evaluated directly in both momentum and Bessel variables. The error fields distinguish this endpoint control from numerical rounding; the tiny endpoint bounds must not be read as machine-precision guarantees.

All actual derivative orders, including the fourth-order stress kernels, were checked. Direct angular identities agree through approximately $2.4\times10^{-15}$ in the tested configurations. The independently integrated Cartan diagonal agrees to $9.4\times10^{-14}$; repeated stress terms agree to $1.7\times10^{-11}$. The raw ghost fourth-moment factor-of-two correction agrees to $2.6\times10^{-15}$.

A high-order direct quadrature issued a roundoff warning. Its independent-variable check and the angular checks were retained rather than discarding the warning. Finite-quadrature tolerances are numerical estimates; endpoint bounds alone are rigorous truncation bounds. The high-precision supplement in the evidence checks the Abel formula's rounding separately.

## 3. Calibration and extrapolation have different effects

Five arms were evaluated for every model and endpoint setting: canonical untrained, perturbed initial, raw trained, untrained extrapolated, and trained through extrapolation. The covariance parameters have the same bounded log-variance interpretation as before. Current coefficients, normalization prescription, physical metric and extrapolation coefficients are fixed.

For an observable expectation $F$ and momentum damping $\epsilon_p$, the extrapolated estimator is

```math
F_{\rm ext}(\epsilon_p)=2F(\epsilon_p/2)-F(\epsilon_p).
```

Each expectation comes from a positive finite law. Their signed combination is an estimator, not another positive neural prior. Training through it uses this combination in both the prediction and its derivative with respect to covariance parameters.

The final run removes every occurrence of the excluded component patterns from calibration as well as discovery. Four entirely fresh position configurations and three new complex Ward separations were fixed before this rerun. The original metric remains unchanged. Initial perturbations use the same bounded random log-covariance prescription, not a claim of matched initial physical error across differently sized parameter spaces.

The controlled-endpoint results are:

| Model | Arm | Fresh relative error | Excluded component RMS | Maximum TJJ Ward residual |
| --- | --- | --- | --- | --- |
| A | canonical_untrained | 0.000193731 | 0.000145709 | 0.0533171 |
| A | perturbed_initial | 0.0320093 | 0.0204882 | 0.318615 |
| A | raw_trained | 6.93231e-05 | 3.98226e-05 | 0.0520507 |
| A | untrained_extrapolated | 5.97201e-09 | 2.13926e-09 | 0.000268985 |
| A | trained_through_extrapolation | 4.25676e-09 | 4.69546e-09 | 0.000268855 |
| B | canonical_untrained | 0.000394481 | 0.000154056 | 0.421652 |
| B | perturbed_initial | 0.188175 | 0.111675 | 2.85962 |
| B | raw_trained | 0.000104871 | 5.45195e-05 | 0.406884 |
| B | untrained_extrapolated | 6.43243e-08 | 5.11446e-08 | 0.00240839 |
| B | trained_through_extrapolation | 2.55179e-08 | 1.65555e-08 | 0.00240567 |

![Five distinct arms at controlled endpoints](figures/five_arms.png)

**Most of the improvement is already present without training.** Untrained extrapolation reduces the fresh relative errors to about $6.0\times10^{-9}$ for A and $6.4\times10^{-8}$ for B. Training through it yields about $4.3\times10^{-9}$ and $2.6\times10^{-8}$. It does not materially improve the tight stress Ward test: residuals remain approximately 0.0269% for A and 0.2406% for B. For A, the separately excluded component RMS is slightly worse after this training. There is no uniform improvement theorem here.

Raw calibration reduces the ordinary bank error but leaves stress Ward residuals around 5.21% and 40.7%. A small average prediction error therefore does not establish restored local current/stress identities. This conclusion survives the stricter component split.

Matched manuscript endpoints at damping 0.1 behave differently from the controlled fine setting. With upper cutoff 80, extrapolation can amplify the endpoint contamination severely; the complete five-arm results for all four settings are in [NUMERICAL_TABLES.md](NUMERICAL_TABLES.md). The saved first validation run used the old calibration set and is retained as exploratory evidence. All reported held-out-component claims use `validation_v2`.

These are training experiments on regulated **Gaussian expectations** with covariance parameters. They are not evidence that finite networks trained on individual draws discover the physical subspace, or that a full finite-width learning problem has been solved. The subsequent sampling experiments test finite-network expectations separately.

## 4. Finite-network estimators: what is sampled and what is integrated

The first variance pilot used widths 2,048 and 8,192, already larger than the earlier width-512 calculation. At width 2,048 with 512 independent ensembles, the angle-averaged real standard errors were about 0.257 for A and 0.641 for B. Retaining random angles was noisier still: approximately 1.69 and 4.61. Increasing sample count alone was an inefficient repair.

Let $p_j$ be the sampled radial features, $d=z-w$, $s_+=z+w$, and $L$ the exact finite normalizer. Define

```math
f_j=2Lp_j e^{-i\arg d}J_1(2p_j|d|),\qquad
t_j=2L^2p_j^2\left[e^{-2i\arg s_+}J_2(4p_j|s_+|)
                         -e^{-2i\arg d}J_2(4p_j|d|)\right].
```

After exact integration of amplitudes and angles, the finite ghost-current estimator is

```math
G_m=\frac{-\left(\sum_j f_j\right)^2+\sum_j f_j^2+\sum_j t_j}{m^2}.
```

The last term is essential. The earlier U-statistic instead removed it and divided the off-diagonal sum by $m(m-1)$. That earlier statistic targets the infinite-width Gaussian mean, not the unchanged finite-network observable.

The new production repair integrates the **independent scalar pools** exactly and samples every radial feature of each active ghost pool. Gaussian amplitudes, scalar phases and angles are integrated conditionally. This is a variance-reduced estimator of the expectation of the specified finite-network readout. Its individual samples are conditional expectations, not samples of the raw current-output distribution. For shared pools, separately integrating the scalar pool would be invalid; the manuscript confirmation therefore samples the common radial pool and retains both contributions together.

Finite Gaussian amplitudes still matter: they fix the conditional contractions. We do not replace them by constants or call the conditional estimator an empirical MMD sample. No exact WZW correlator is used to produce its stochastic values. The continuum value 1.5 is used only for physical-error validation; deterministic finite integrals are used for normalization, legitimate conditional integration and independent reference checks.

### Larger independent production

The repaired variance pilot used fresh seeds. Counts were chosen from its measured variance with a 20% allocation allowance, then frozen before production. Production uses $p_-=0.001$, $p_+=1000$, damping 0.075 and 0.0375, and independent draws for the two cutoffs. Both finite normalizers are retained. B's nine ghost pools remain independent; their coefficients are taken from the actual parent Cartan.

| Model | Width | Independent ensembles | Estimate, real | Real SE | Cutoff bias, real | Width bias, real | Seconds |
| --- | --- | --- | --- | --- | --- | --- | --- |
| A | 2048 | 8192 | 1.491892793 | 0.013122 | +0.0006181 | -0.0002819 | 20.428 |
| B | 2048 | 16384 | 1.486364853 | 0.028038 | +0.0061529 | -0.0025370 | 363.299 |
| A | 8192 | 8192 | 1.500626110 | 0.006392 | +0.0006181 | -0.0000705 | 85.646 |

The real cutoff bias is the Gaussian extrapolated mean minus 1.5; the width bias is the exact finite mean minus that Gaussian mean. Sampling uncertainty is the reported independent-ensemble SE. For example, B's finite expected result is approximately $1.50361582-0.00038166i$: its real cutoff bias is +0.00615286 and its real width bias is -0.00253704. The measured real value differs from this finite expectation by about 0.62 standard errors. The three production real estimates are within 0.65 standard errors of their finite expectations.

The accepted radial feature counts are about 33.6 million, 604.0 million and 134.2 million for the three rows. Rejected proposals also contribute to the measured generation time. Arrays are streamed in batches of 32 independent ensembles; complete per-ensemble output arrays are saved. Production real excess kurtoses range from 0.074 to 0.678. Batch-mean checks are included; no production samples were reused for fitting or for the variance pilot.

### Fresh manuscript settings and resolved width dependence

A separate confirmation uses the manuscript endpoints 0.001 and 1000, damping 0.1, and fresh positions $z=0.97+0.17i$, $w=0.16-0.08i$. It samples all radial features at both widths and keeps shared and independent pools explicit. Each case has 8,192 independent ensembles. Raw and normalized readouts are evaluated on the same samples.

| Pools | Width | Readout | Mean, real | Real SE | Mean, imaginary | Imaginary SE |
| --- | --- | --- | --- | --- | --- | --- |
| shared | 2048 | canonical | 1.38610681 | 0.0498695 | 0.0002303439 | 2.18e-05 |
| shared | 2048 | literal_raw | 0.07773383 | 0.00145229 | -3.0905134e-06 | 2.93e-07 |
| shared | 8192 | canonical | 1.38104251 | 0.0250892 | 6.1059733e-05 | 2.74e-06 |
| shared | 8192 | literal_raw | 0.07759303 | 0.000730635 | -8.1923558e-07 | 3.67e-08 |
| independent | 2048 | canonical | 1.32301515 | 0.0497955 | 0.00023284234 | 2.19e-05 |
| independent | 2048 | literal_raw | 0.07599463 | 0.00144186 | -3.1240348e-06 | 2.93e-07 |
| independent | 8192 | canonical | 1.36715798 | 0.0249403 | 6.7111603e-05 | 2.73e-06 |
| independent | 8192 | literal_raw | 0.07722187 | 0.000720941 | -9.0043325e-07 | 3.66e-08 |

![Measured finite-width contribution](figures/finite_width_signal.png)

The canonical Gaussian mean of the imaginary coordinate is zero. The exact finite means are $2.42608\times10^{-4}$ at width 2,048 and $6.06519\times10^{-5}$ at width 8,192. The shared-pool estimates are $2.30344\times10^{-4}\pm2.18297\times10^{-5}$ and $6.10597\times10^{-5}\pm2.73656\times10^{-6}$, where the uncertainties are one SE. This resolves a finite-network contribution rather than merely reproducing deterministic Gaussian expectations.

The independent-pool width-8,192 imaginary estimate is 2.37 SE above the exact finite prediction; one nominal 95% interval misses. We retain this fluctuation and do not rerun or discard it. Both pool conventions strongly resolve the finite term against zero, and the observed width dependence is compatible with the derived inverse-width law. The Cartan mean itself does not distinguish shared from independent pools; the mixed moment in the ledger does.

The literal raw readout has a real expectation near 0.07789, while its canonical rescaling has a finite-cutoff expectation near 1.3937 at these positions. This is the predicted change of physical readout, not evidence that the underlying probability law changed under a relabeling.

## 5. Wrong-current control and matched cost

The existing wrong-current mixture at angle 0.1 was retained. All nine continuum two-point entries match to $9.5\times10^{-16}$, while the scaled mixed three-current discrepancy is 0.0223691. At the controlled finite annulus, the two-point mismatch is $3.8\times10^{-6}$ and the three-current discrepancy is 0.0223722. It is exactly covariance matched in the continuum, **not exactly covariance matched at arbitrary finite cutoff**. The small finite covariance change is reported rather than hidden. This still separates agreement of covariance from agreement of the current structure.

For the scalar Cartan task, the predeclared matched criteria were real/imaginary SE at most 0.03 and absolute physical error plus a descriptive 1.96-SE margin at most 0.1. The latter is a 6.7% tolerance relative to the continuum Cartan value; it is not a per-mille stochastic test. A's comparison uses its prespecified 2,048-draw checkpoint, not an adaptively selected prefix. B uses its full 16,384-draw allocation.

| Model | Width | Draws | Seconds | Real SE | Error plus margin | Pass |
| --- | --- | --- | --- | --- | --- | --- |
| A | 2048 | 2048 | 4.4547 | 0.026129 | 0.051593 | True |
| B | 2048 | 16384 | 363.2995 | 0.028038 | 0.068594 | True |

![CPU cost at matched physical error and uncertainty](figures/matched_cost.png)

The observed ratio is approximately **81.6** for this implementation, observable and pair of allocations. The measured intervals include both finite-cutoff evaluations, exact feature generation, repeated-feature evaluation and conditional scalar integration. The comparison also passes a 16-batch Student-margin check. Connection wait, report writing and independent reference validation are excluded from estimator time. This is one host timing, not a hardware-independent complexity constant.

The result has a simple estimator-specific explanation: after scalar integration B has nine independent ghost contributions. Their variance is nine times that of one contribution, and each ensemble evaluates nine times as many active ghost pools. Comparable standard error therefore costs roughly nine times as many ensembles as well. This gives an order-81 expectation for this particular calculation. Unused parent fields are omitted symmetrically when servicing the selected observable; the full parent has not been replaced in the physical model.

The earlier deterministic **3.12** ratio concerned a different workload of compiled Gaussian expectations. It survives as that historical timing only. It is neither this stochastic ratio nor a general compression factor. The current two-point mean can also be integrated completely by one-dimensional quadrature; for that narrow task deterministic integration is preferable to Monte Carlo. That observation prevents treating either timing as evidence of universal learning efficiency or optimal network architecture.

## 6. Which conclusions survive

| Earlier conclusion | Status after reconciliation |
|---|---|
| The direct and parent constructions represent the same continuum current sector | Retained; no new algebra claim is needed |
| Finite normalized covariance can differ between representations | Reproduced exactly from finite-annulus kernels; explained by regulator terms |
| Good average bank error guarantees the correct local stress response | Rejected; raw calibration still leaves large Ward residuals |
| Training explains the refined estimator's improvement | Too strong; untrained extrapolation supplies most of it |
| A covariance-matched wrong current can be rejected by higher current probes | Retained, with finite-cutoff covariance mismatch explicitly quantified |
| Matching elementary fields identifies the finite neural ensemble | Rejected for shared versus independent pools and for altered amplitude laws |
| The previous U-statistic measured the unchanged finite-network observable | Rejected; it targeted its Gaussian limit |
| Width corrections are only formal deterministic terms | Strengthened: a nonzero finite contribution is resolved using independent neural frequency draws at larger widths |
| The deterministic 3.12 ratio predicts stochastic savings | Rejected as an interpretation; separate matched-precision timings are now available |
| General finite-network learning equivalence or optimality has been established | Not established |

The central remaining distinction is between **representing the same limiting current sector**, **estimating its physical observables**, and **learning from finite neural draws**. This work establishes the distribution/readout dictionary and finite Cartan expectation results. It does not establish equality of full finite prior laws, finite-network Ward identities across all components, or end-to-end trained-network performance. The finite separated $ef$ correction and shared-pool mixed moment in the ledger show why those claims cannot be inferred from the Cartan result alone.

The natural computational result of this continuation is therefore a controlled current-sector benchmark with explicit finite-network corrections, rather than another search through algebraic diagnostics. For this observable, analytic integration is already available and should be used. A subsequent learning claim would need a specified finite-network training problem and loss that actually uses the unresolved current information.

## Evidence and reproduction

See [REPRODUCING.md](REPRODUCING.md) for every numerical command, frozen protocols, software versions and progress checks; [NUMERICAL_TABLES.md](NUMERICAL_TABLES.md) for all arms and components; and [COLLABORATOR_SUMMARY.md](COLLABORATOR_SUMMARY.md) for a shorter handoff. Three figures are available as PNG and PDF.

The focused tests and offline Progress Relay lifecycle tests passed. Live connection, known/unknown totals, failure, cancellation and bounded shutdown were checked. The actual numerical scripts connected and flushed successfully. These results verify producer behavior; viewer display is not claimed. All computations used CPU and no CUDA device was queried.

The primary physics references are the supplied manuscript, the two hashed source implementations, [de Boer and Fehér's explicit Wakimoto construction](https://arxiv.org/html/hep-th/9611083), and the [DLMF Bessel integral identities](https://dlmf.nist.gov/10.22). Previous study references remain in the preserved parent report; no unrelated literature campaign was added.
