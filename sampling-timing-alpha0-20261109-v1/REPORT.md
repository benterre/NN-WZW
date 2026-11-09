# Fresh R3, alpha=0 sampling uncertainty and computational cost

This report contains only newly computed moments, means, variances and timings from the 2026-11-09 calculation. It imports no archived means, covariances or timing measurements. The saved 255-width grid and frozen physical/readout/workload settings are reused as inputs. Manuscript and LaTeX sources were not edited.

## Exact setup and definitions

W is the direct bosonic SU(2)_3 presentation (one scalar and one ghost pair). C is bosonic SU(6)_1/SU(3)_2 (five scalars, fifteen ghost pairs), with the existing retained-current projections and unchanged same-parent affine stress T_P-T_D. The current shared-frequency/shared-scalar-phase law, independent species amplitudes, internally coupled asymmetric ghosts, normalizers and readout coefficients remain fixed. This is equal-L comparison: 3L versus 35L Gaussian output amplitudes and 3L shared spectral/phase coordinates, not an equal-amplitude comparison.

Both calculations use R3(p)=exp[-epsilon_B*(p+1/p)], epsilon_B=0.019802957858766932, alpha=0, and p in [0.01,1000]. No regulator or alpha search was performed. The radial law is proportional to R3(p)*p^(2alpha-1)dp, with uniform angle and its prescribed compensators. The canonical normalizers remain C_phi=2*sqrt(Z)/sigma, C_beta=-i*sqrt(Z)/sigma and C_gamma=sqrt(Z)/sigma. The 255 widths are the distinct rounded values of 10^(j/50), j=0,...,300; no gaps are filled and no other widths are appended. PROTOCOL.json contains the exact integer list and its source hash.

Sampling uses canonical theta=0 and U_X=(z-w)^2 J3_X(z)J3_X(w), at z=1.3+0.1i and w=0.3+0.05i. The continuum reference is 3/2+0i. Complex components are kept. The observable metric is I_2/2 on (real,imag), so Difference from continuum is B=|mu_X-3/2|/sqrt(2), Sampling uncertainty is the RMS standard error SE=sqrt(tr(Sigma_X)/(2*N_samp)), and total RMSE=sqrt(B^2+SE^2). N_samp=4096 independent complete estimates is held fixed at every width. S is not a sample-count symbol.

The reported mean is the finite-law population mean, not a realized Monte Carlo average. We newly integrate the estimator covariance and evaluate the exact finite-L formulas for an average of 4096 independent estimates. We did not simulate 4096 full networks at every width, especially at L=10^6. Scrambled integration replicates below measure uncertainty in the numerical moment integration, not finite-network sampling error.

## Estimators, repeated indices, and variance identity

1. Amplitude conditional: integrate Gaussian amplitudes, retaining jointly random radii, angles and shared scalar phases. The resulting shared s,g,h kernels are jointly distributed; parent ghost terms are not treated as independent.
2. Radius conditional: additionally integrate angles and phases, conditioning on the L independent radii. With q_i=E_angle,phase[g_i^2+h_i^2|p_i], it retains the correction sum(q_i-g_i^2-h_i^2)/L^2. Squared angular means do not replace angular second moments.
3. Residual radial: use the same radius-conditioned expression and replace its scalar sample average by the exact finite scalar mean. This is the fixed scalar control variate, not use of the continuum current answer. Its mean is unchanged, including every repeated-neuron term.

The finite mean has exact form mu_X(L)=c0_X+c1_X/L. These newly computed coefficients are:

| X | Re c0 | Im c0 | Re c1 | Im c1 |
| --- | --- | --- | --- | --- |
| W | 1.507145 | -4.163336e-17 | -0.07686623 | -0.05234317 |
| C | 1.973259 | 2.220446e-16 | -0.6917961 | -0.4710886 |

All three estimators have that same mean within each presentation. They do not equalize W and C. At fixed regulator the Gaussian c0 values differ; increasing width or sample count cannot remove that regulator bias.

The existing joint Hoeffding formula gives the Hermitian variance and pseudovariance as exact polynomials in 1/L through 1/L^3. The new driver collects their coefficients analytically from newly integrated one-neuron moments; it does not fit widths or drop diagonals. The scalar control uses the finite elementary scalar-kernel mean recorded in sampling_checks.json. The current readout coefficients newly give b_C/b_W=9; consequently the centered residual estimators are related pointwise by a factor 9 under paired radii and their full real/imaginary covariance matrices by 81. The largest relative full-covariance identity residual over 255 widths is 1.43e-15. This identity concerns this residual estimator and shared law; it is not a raw-network variance or runtime ratio.

## Sampling results and plot key

The sampling PDF/PNG uses the residual-radial estimator with its scalar contribution averaged analytically. Blue=W; vermilion=C. Solid=Difference from continuum; dashed=Sampling uncertainty. Both axes are logarithmic, with L on the horizontal axis. Every curve contains all 255 widths. There are no internal titles, legends or panel letters. Total RMSE and all three estimators are retained in the data, even though total RMSE is not a separate plotted curve.

The common estimator means and complex differences are:

| X | L | Mean real | Mean imag | Difference real | Difference imag |
| --- | --- | --- | --- | --- | --- |
| W | 1 | 1.430278 | -0.05234317 | -0.06972171 | -0.05234317 |
| C | 1 | 1.281463 | -0.4710886 | -0.2185371 | -0.4710886 |
| W | 1000 | 1.507068 | -5.234317e-05 | 0.007067658 | -5.234317e-05 |
| C | 1000 | 1.972567 | -0.0004710886 | 0.4725672 | -0.0004710886 |
| W | 1000000 | 1.507144 | -5.234317e-08 | 0.007144447 | -5.234317e-08 |
| C | 1000000 | 1.973258 | -4.710886e-07 | 0.4732583 | -4.710886e-07 |

Representative normalized errors for N_samp=4096 are:

| X | L | Estimator | Difference RMS | Sampling RMS SE | Total RMSE |
| --- | --- | --- | --- | --- | --- |
| W | 1 | amplitude conditional | 0.06164789 | 5364.902 | 5364.902 |
| W | 1 | radius conditional | 0.06164789 | 74.9087 | 74.90872 |
| W | 1 | residual radial | 0.06164789 | 69.11864 | 69.11867 |
| C | 1 | amplitude conditional | 0.3672076 | 47762.51 | 47762.51 |
| C | 1 | radius conditional | 0.3672076 | 633.7814 | 633.7815 |
| C | 1 | residual radial | 0.3672076 | 622.0678 | 622.0679 |
| W | 1000 | amplitude conditional | 0.004997726 | 28.27778 | 28.27778 |
| W | 1000 | radius conditional | 0.004997726 | 0.9131541 | 0.9131678 |
| W | 1000 | residual radial | 0.004997726 | 0.01047671 | 0.0116077 |
| C | 1000 | amplitude conditional | 0.3341556 | 118.9271 | 118.9276 |
| C | 1000 | radius conditional | 0.3341556 | 3.835668 | 3.850196 |
| C | 1000 | residual radial | 0.3341556 | 0.0942904 | 0.3472041 |
| W | 1000000 | amplitude conditional | 0.005051887 | 0.8938989 | 0.8939132 |
| W | 1000000 | radius conditional | 0.005051887 | 0.02887619 | 0.02931478 |
| W | 1000000 | residual radial | 0.005051887 | 0.0003068774 | 0.005061199 |
| C | 1000000 | amplitude conditional | 0.3346442 | 3.754511 | 3.769395 |
| C | 1000000 | radius conditional | 0.3346442 | 0.1212892 | 0.3559463 |
| C | 1000000 | residual radial | 0.3346442 | 0.002761897 | 0.3346556 |

Extrema over the actual sampled widths are:

| X | Estimator | Quantity | Minimum at L | Maximum at L |
| --- | --- | --- | --- | --- |
| W | amplitude conditional | sampling_uncertainty_RMS | 0.8938989 at 1000000 | 5364.902 at 1 |
| W | amplitude conditional | total_RMSE | 0.8939132 at 1000000 | 5364.902 at 1 |
| W | radius conditional | sampling_uncertainty_RMS | 0.02887619 at 1000000 | 74.9087 at 1 |
| W | radius conditional | total_RMSE | 0.02931478 at 1000000 | 74.90872 at 1 |
| W | residual radial | difference_from_continuum_RMS | 0.002844272 at 16 | 0.06164789 at 1 |
| W | residual radial | sampling_uncertainty_RMS | 0.0003068774 at 1000000 | 69.11864 at 1 |
| W | residual radial | total_RMSE | 0.005061199 at 1000000 | 69.11867 at 1 |
| C | amplitude conditional | sampling_uncertainty_RMS | 3.754511 at 1000000 | 47762.51 at 1 |
| C | amplitude conditional | total_RMSE | 3.769395 at 1000000 | 47762.51 at 1 |
| C | radius conditional | sampling_uncertainty_RMS | 0.1212892 at 1000000 | 633.7814 at 1 |
| C | radius conditional | total_RMSE | 0.3559463 at 1000000 | 633.7815 at 1 |
| C | residual radial | difference_from_continuum_RMS | 0.1893435 at 2 | 0.3672076 at 1 |
| C | residual radial | sampling_uncertainty_RMS | 0.002761897 at 1000000 | 622.0678 at 1 |
| C | residual radial | total_RMSE | 0.3346556 at 1000000 | 622.0679 at 1 |

Removing the scalar fluctuation gives no larger SE than the radius-conditional estimator at 255/255 W widths and 255/255 C widths in this calculation. The finite bias is identical across estimators, while their uncertainty can differ greatly. Small SE alone therefore does not certify closeness to the continuum target. The exact mean and covariance formulas apply at L=1 as well as large L; no large-width Gaussian replacement is made.

The auxiliary gates retained in the CSV/JSON are SE<=0.03 and B+1.96*SE<=0.1. The latter is a descriptive population-bias proxy, not guaranteed heavy-tail coverage or an executed observed-sample confidence statement. For the plotted residual estimator the new pass counts are:

| X | SE gate | Descriptive continuum gate |
| --- | --- | --- |
| W | 181/255 | 191/255 |
| C | 104/255 | 0/255 |


## Numerical checks and uncertainty

The full current compiler and independently conditioned finite mean agree across all 255 widths to at most5.6e-12 relative error. Collected variance polynomials agree with direct evaluation of the established formula at L=1,1000,10^6 to 6.32e-15 relative error. Every delivered row passes the mean/SE/RMSE decomposition check; its maximum relative error is 3.07e-16.

Amplitude-conditional moments use four independently scrambled 3D Sobol integrations at 2^16 and 2^18 points, with seeds 2026110901,...,2026110904. Each seed is nested between resolutions; scrambles are independent of each other. Importance integration is log-uniform across the entire fixed annulus, with the correct alpha=0 density weight (no extra p factor). The largest relative covariance change between resolution means is 1.3678%; the frozen 2% refinement trigger was not reached. The per-seed SE spread and all moment coefficients are exported. Radius/residual moments use current radial quadrature orders 24,40,56; the greatest order 40/56 covariance change is 7.65e-15. These spreads/order changes are sensitivity diagnostics, not rigorous tail bounds or statistical confidence intervals. No full raw-network covariance or 104-coordinate covariance is claimed.

## New timing measurements and precise workload meanings

There are three sequential fresh workers per presentation at each of L=1,1000,10^6: 18 workers total. Each worker uses one math thread and the same machine/environment: Windows-11-10.0.26300-SP0; Intel64 Family 6 Model 197 Stepping 2, GenuineIntel; 16 logical CPUs; Python 3.14.3; NumPy 2.4.3. Floating-point precision is 53 mantissa bits. Sampling and plotting computations are idle during production timings. Process-local models, compiled gain graphs and integrated coefficients start cold in each worker. The OS file cache is not flushed; affinity, processor boost and unrelated OS services are not controlled. Three-run ranges are observed variability, not confidence intervals.

Full calculation is one construction of the requested presentation, C denominator/affine preprocessing, compilation of the 13-pattern gain-dependent finite-moment bank, integration at four original configurations, the established canonical-start bounded calibration, and integration/evaluation at four fresh configurations. Numerical integration uses the established radial order 40 and a 32 MiB evaluator cache per configuration; programs and components are reused within the worker. Its plotted clock is the sum of those named phases. The common continuum labels are freshly generated outside that clock. This task includes calibration, whereas the sampling study stays at theta=0.

Changing parameters means 1000 calls of the gain-dependent 104-real-coordinate population-bank evaluator after three warmup calls, with integrated radial components and compiled programs reused. Matching the established workload, each timed call is at the final fitted gains; the gains are not numerically changed within this timed loop. Every call nevertheless recomputes the gain contractions. The name describes the parameter-capable computation path, not a measured parameter trajectory.

Fixed parameters means 1000 Horner contractions of the 52-complex-coordinate canonical inverse-width polynomial, after theta=0 is frozen and the coefficient bank has been collected. Collection is outside this short loop; there is no remaining gain freedom or reintegration. No separate warmup is added beyond the established coefficient-collection step. It is a different computational task from the gain-dependent evaluator. None of these workloads is a literal individual-network forward pass, and their arithmetic need not grow linearly with L.

All three timings concern deterministic population-bank computation. They do not measure the runtime of drawing N_samp Cartan estimates, and no matched-precision sampled-estimation time is inferred from them. The physical regulator/alpha setup is common, while the computational tasks and observable banks remain distinct.

The 13 ordered patterns are J1J1,J2J2,J3J3,J1J2,J1J3,J1J2J3,J2J1J3,J1J1J3J3,J1J2J1J3,J3J3J3J3,TT,TJ3,TJ1J1. Each uses the first m positions of its four-point configuration for a pattern of length m. Engineering factors are(z1-z2)^2 for JJ; (z1-z2)(z2-z3)(z3-z1) for JJJ; (z1-z2)^2(z3-z4)^2 for JJJJ; (z1-z2)^4 for TT; (z1-z2)^3 for TJ; and(z1-z2)^2(z1-z3)^2 for TJJ. Ordering is pattern-major/configuration-minor, all 52 real parts followed by all 52 imaginary parts.

Original configurations:
```
(1.3+.1i, .8+.2i, .3+.05i, -.1+.1i)
(1.55+.3i, .91-.1i, .42+.12i, -.13-.07i)
(1.6+.15i, .61+.21i, .53+.23i, -.11+.02i)
(1.42-.23i, .67+.08i, .18-.09i, -.12+.03i)
```
Fresh configurations:
```
(1.67+.22i, .83-.19i, .77-.21i, -.04+.02i)
(1.33-.14i, .79+.24i, .36+.08i, -.11-.05i)
(1.51+.13i, 1.02-.16i, .25-.13i, .19-.12i)
(1.28-.27i, .68+.18i, .21+.04i, -.08+.07i)
```
The unchanged calibration starts at zero, allows24 iterations, |theta_i|<=0.3, physical coordinate step cap0.02, penalty1e-6 and gradient tolerance1e-11, using the existing bounded solve and actual-loss backtracking. Fitting uses patterns other than zero-based1,6,8 at configurations0,1, both real and imaginary parts (40 coordinates); its loss is sum_F residual_i^2/(2*104)+1e-6||theta||^2/2. The other original coordinates and fresh positions do not determine fitted steps or selection. There is no restart/optimizer search.

Timing medians and[min,max] ranges in seconds; the two warm workloads each comprise1000 calls:

| L | Workload | W median [range] | C median [range] | C/W medians |
| --- | --- | --- | --- | --- |
| 1 | Full calculation | 24.78476 [22.75942, 32.85042] | 253.3907 [244.3071, 311.9543] | 10.22365 |
| 1 | Changing parameters | 0.1390166 [0.1374835, 0.2052699] | 10.06078 [9.999187, 11.8174] | 72.37109 |
| 1 | Fixed parameters | 0.0043693 [0.0043605, 0.0058261] | 0.0076268 [0.0053671, 0.0088384] | 1.745543 |
| 1000 | Full calculation | 24.55274 [23.35684, 29.14769] | 280.7079 [230.5498, 288.9558] | 11.43286 |
| 1000 | Changing parameters | 0.1434278 [0.1390185, 0.1469756] | 10.35504 [9.277333, 10.4156] | 72.19691 |
| 1000 | Fixed parameters | 0.0040783 [0.0040445, 0.0048785] | 0.0055397 [0.005483, 0.0063458] | 1.358336 |
| 1000000 | Full calculation | 25.38677 [22.27316, 35.12917] | 255.9241 [248.6243, 377.8655] | 10.081 |
| 1000000 | Changing parameters | 0.1368819 [0.1222359, 0.2077369] | 10.3494 [10.34317, 15.27522] | 75.60822 |
| 1000000 | Fixed parameters | 0.0044108 [0.0037342, 0.0050285] | 0.0086876 [0.0076795, 0.0109386] | 1.96962 |

The timing plot shows ratios of C and W medians, not the median of paired ratios. Blue solid circles=Full calculation; vermilion dashed diamonds=Changing parameters; gray dash-dot squares=Fixed parameters. The gray dotted horizontal reference is one. Log axes are used. Lines join only the three measured widths; they do not supply intermediate-width measurements. Paired per-repeat ratios and their extrema are available separately in the data.

For completeness, median Full calculation including interpreter/import startup, label loading and worker input/output is:

| L | W seconds | C seconds |
| --- | --- | --- |
| 1 | 25.85814 | 255.659 |
| 1000 | 26.04615 | 283.2549 |
| 1000000 | 26.79772 | 257.9946 |

The primary cold phase sum excludes those startup/IO costs, relay setup/shutdown, warm benchmark loops, cache-size serialization, common reference generation, hyperparameter search and separate symmetry/scientific validation. Per-phase times, cache sizes, graph sizes, parameter counts, fit outcomes and memory are retained per worker. The earlier harness's extra 200-Jacobian and supplementary-width benchmark loops are not part of the requested three workloads and were not executed here.

The retained fresh-bank 1% relative-error gate is reached in the following workers:

| L | W passes | C passes |
| --- | --- | --- |
| 1 | 0/3 | 0/3 |
| 1000 | 0/3 | 0/3 |
| 1000000 | 0/3 | 0/3 |

These are execution costs of named computations, not automatically times to successful accuracy. Fixed-parameter contractions amortize a different setup and retain less parameter freedom. No universal architecture complexity or raw-network runtime ratio follows from this comparison.

## Supported conclusions, provenance, and reproduction

At this fixed regulator and alpha, the two canonical presentations have different finite means and different conditional-estimator fluctuations. Analytically averaging the scalar contribution changes uncertainty without changing the finite mean. The residual estimator's 81-fold C/W variance identity survives this newly checked alpha=0 comparison. It does not remove C's unequal bias. Width-dependent SE and total RMSE must therefore be kept separate from continuum difference.

The newly computed Gaussian mean coefficients imply fixed-regulator bias floors of 0.005051941 for W and 0.3346446 for C in the declared metric. These are finite-regulator floors, not a claim about the removed-regulator continuum. Increasing N_samp cannot change them.

The new timing tables resolve how costs depend on the workload at the requested widths. Most cold work is compilation/integration, while the frozen-canonical contractions reuse precollected coefficients. These results compare this implementation and environment at equal feature width, not all possible ways to compute the same observable. No manuscript, continuum-limit, alpha-optimum, regulator-search or raw-network-variance conclusion is established by this run.

Across the three measured widths the C/W median ratios span: Full calculation: 10.081 to 11.43286; Changing parameters: 72.19691 to 75.60822; Fixed parameters: 1.358336 to 1.96962. Comparing these three computational paths gives a different picture from assigning one universal presentation cost ratio.

One preflight adapter error (passing all four positions to a shorter reference pattern) was corrected by slicing to the pattern length before any benchmark measurement was accepted. No physical setting or established evaluator was changed. All measurements in the tables are from the corrected driver. One initial W worker verified the actual production path; the remaining 17 workers resumed the same frozen job list. Nothing was selected for favorable timing. Progress Relay producer completion/failure/cancellation and bounded shutdown checks passed; actual scripts connected/flushed. Viewer display is not claimed.

Reproduction from the repository root, using its existing environment:
```powershell
.\.venv\Scripts\python.exe sampling-timing-alpha0-20261109-v1/run.py --fresh
```
This recomputes moments, the full sequential timing schedule and exports. Without --fresh it resumes saved timing workers. The frozen physical/readout/workload definitions and documented 255-width grid are inputs; old means, covariances and timings are not imported. PROTOCOL.json freezes settings/dependencies; SOURCE_MANIFEST.json identifies delivered sources and result files. Full outputs are sampling.csv/json (all 1530 estimator/model/width records), sampling_moments.json, sampling_integration_checks.csv, timing_workers.csv/json (all 18 workers), timing_summary.csv/json, timing_ratios.csv/json, sampling_extrema.csv/json, and results.json containing the complete comparison. Numerical checks and protected-source hashes are separate. PDFs and 350 dpi PNGs are in figures/. No LaTeX file is generated. Disposable status/cache files are removed after numerical and visual verification; CSV/JSON findings requested here are retained.

Protected-source verification: all 601 LaTeX/bibliography source hashes match the pre-run snapshot. No manuscript or LaTeX source was generated, built or edited.
