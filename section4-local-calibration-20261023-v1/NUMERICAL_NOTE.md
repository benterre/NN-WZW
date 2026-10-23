# Findings and provenance

The common tested canonical continuum current sector does not fix finite
population response, calibration transfer, estimator variance or evaluation
cost. The regenerated representative cells reproduce the campaign's substantive
findings. More coset directions improve neither every observable nor every
validation task; efficient estimation can leave a large finite-law bias.

| Question | Executed or reused evidence | Result and precise scope |
|---|---|---|
| Common canonical continuum bank | Newly recomputed independent contractions and gain-resolved continuum evaluator | Residual RMS below 1.1e-13 on 13 patterns × four configurations; canonical response ranks W=2/C=8. This tests the stated bank, not complete-theory equivalence. |
| Finite local response | Newly recomputed D, order24/40 sensitivity, SVD and selected finite differences, R3 alpha=0 L=256 | Ranks 2/20, cond(H) 731.029/7.76521e12; principal angles 4.89668/0.149194 degrees. Finite tangent ranges are non-nested at unequal canonical outputs. |
| Bounded calibration transfer | Four newly executed canonical-start 24-step fits, unchanged optimizer/splits | C L=4096 validation rises 1432.99→2053.56 while fitted RMS falls 116.523→63.2760. This is transfer failure under this deterministic-probe procedure, not a universal learning result. |
| Conditional estimator precision | Newly integrated covariance at R3 alpha=.5 L=S=4096 | RMS SE W/C: amplitude 3.10994/13.0646, radius .123578/.519455, residual .00404147/.0363732. Finite means remain unequal. |
| Resource dependence | Reused three-worker measured timing summaries, compatible final source at 9c70ca0 | C/W medians 10.2481 cold task, 72.0258 for 1000 warm gain banks, 1.2743 for 1000 frozen-canonical contractions. Both full-bank 1% gates fail; these are not times to accuracy. |
| Gaussian stress mechanism / full TT grid | Preserved preceding reconstruction and its figure | No new grid or Gaussian decomposition here; those results keep their original provenance. |

## Geometry and calibration

Frozen R3 damping is 0.019802957858766932 with endpoints [.01,1000].
The shared-frequency/shared-scalar-phase ensemble, species-independent
Gaussian amplitudes, internally coupled asymmetric ghosts, normalizers and
same-parent affine C stress are unchanged. Deformed gains include input
derivatives and the compiler's prescribed ensemble-subtraction dependence.
They change covariances and generally break the canonical algebra; alpha
instead preserves elementary covariance. Neither is an exact WZW modulus.

PROTOCOL.json exports pattern ordering, all configurations, complex engineering
factors, realification and split indices. Omega is I104/104 and M is identity in
log-covariance coordinates. No whitening or zero-target normalization is used.
response_summary.json retains absolute singular spectra, thresholds,
eigenvalues, target projections, coordinate controls, finite differences and
shrinking checks. The threshold remains max(1e-9,1e-9*smax,
10*norm((D40-D24)/sqrt(104),2)). Continuum W→C containment residual is 4.12e-15;
finite directional Frobenius residuals are .085399 and 4.24350. Their different
column counts matter. Nearby continuum C rank is 10 at the six frozen deformed
points: canonical rank 8 is not a global family dimension.

An extra C direction has unit weighted-observable norm, squared component
outside W's tangent range one to roundoff, and parameter preimage norm 2.03041.
Forward linearization error falls with shrinking displacement until subtraction
roundoff dominates. This is local accessibility, not global exclusion by W.
Target projected squared parameter costs .506727/3491.83 omit perpendicular
residuals and nonlinear bounds. Most target weight lies in the first two modes;
conditioning alone does not establish that every C task is slower.

Metric transport preserves kernels to <1.4e-16 relative error and physical
centered-control trajectories to machine precision. Resetting the new metric
to identity changes the optimizer. Centered-control kernel drift is
.001773/.000699950; these are small-displacement controls, not frozen dynamics
of production fits.

calibration_summary.json and symmetry_summary.json retain fitted, held,
original validation, family contributions and one-component Ward/translation
diagnostics. All canonical-start fits use 24 iterations, coordinate bound .3,
step cap .02, penalty 1e-6 and actual-loss backtracking. Restricted training loss
keeps denominator 104; displayed subset RMS divides by its subset count.
The same continuum target is used without matching unequal initial errors.
Original validation configurations remain outside the fit; their repeated
evaluation is not newly independent evidence. No revised fit or validation-based
selection was introduced. Aggregate improvements coexist with worsened JJ/TT/TJ
families; C4096 also worsens held-coordinate and symmetry residuals.

## Fluctuations, uncertainty and gates

The normalized Cartan observable uses positions 1.3+.1i and .3+.05i in metric
I2/2. Means are W=1.5050727533-.0003109662i and
C=1.9546130575-.0027986959i versus continuum 1.5. The independent compiled
finite-law cross-check differs by at most 1.2e-11. Conditional estimators retain
repeated-index terms and angular second moments; the scalar control uses its
finite numerical mean. The current coefficient relation bC=9*bW yields
residual centered-amplitude ratio 9 and variance ratio 81, specific to this
estimator under the shared law. It is neither raw-network variance nor runtime.

Amplitude covariance uses four independent scrambled Sobol integrations at
2^16 and 2^18, over the full annulus with log-radius importance weights.
Frozen seeds are 2026104681–2026104684 (original alpha index 4,
regulator index 2). An initial adaptation used index 1, was diagnosed and
discarded; the corrected integration uses the archived formula with unchanged
law and estimator. Final SE differs by about .1% from the earlier rounded
campaign table, within replicate spread and .57% covariance resolution
sensitivity. No settings were adjusted to force the old number. Radius/residual
integration uses orders 24/40/56, with 40→56 covariance changes below 7e-15 in
this cell. Order agreement is numerical sensitivity, not a rigorous tail bound.

Finite bias RMS .00359371/.321466, sampling SE, and moment-integration
uncertainty are separate quantities. Population bias+1.96*SE for residuals is
.011515/.392758. It is a population proxy, not an observed sampling experiment.
The earlier observed W pass / C fail of separate SE≤.03 and observed
continuum RMS+1.96*SE≤.1 gates is explicitly reused; no new raw-network or
sampled-estimator repeats were needed. The latter descriptive rule does not
guarantee heavy-tail coverage. More samples cannot fix C's bias here.
Only these narrow estimator covariances are measured, not raw-network or
104-coordinate covariance.

A small origin check at R3 alpha=.5 L4096 gives elementary distinct-scalar
connected fourth cumulant 3.15578, versus 2.08949 with independent scalar phases
but common frequencies; the shared-phase contribution is 1.06629. Orders40/56
agree. These are elementary-field cumulants; composite current correlators need
not be Gaussian even at Gaussian elementary fields.

## Workloads and source compatibility

timing_reuse.json gives exact reported medians/ranges, call counts, phases,
environment, exclusions and gates. Eleven selected driver files match both
the final campaign source manifest and 9c70ca0 byte for byte; all six current
numerical-core hashes also match. Old stage protocols can precede final driver
repairs; compatibility is checked against the final manifest/commit.
No benchmark was rerun.

Cold tasks include construction, C denominator/affine preprocessing, compilation,
radial setup, bounded optimization and fresh positions. Warm gain banks amortize
integration and retain gain freedom; canonical contractions first freeze all
gains. They are population computations, not individual-network forwards.
The three-worker ranges are observed variation, not confidence intervals.
OS cache, affinity, boost and unrelated services were not fully controlled.
Equal width means 3L versus 35L Gaussian amplitudes, with 3L shared spectral/phase
coordinates and 2 versus 20 gains. Deleted raw worker memory/cache records are
not invented. Deterministic Cartan evaluation remains a separate alternative;
its cost is not added to sampled estimation.

## Execution, manuscript and cleanup

The bounded CPU jobs ran in project Python3.14.3, one math thread per worker,
four parent-observed integration workers. Stage durations in execution records
are operational diagnostics, not benchmark replacements. Recorded driver hashes
differ across stages because the corrected seed lookup and roundoff-target
annotation were added after integration, and centered-control trace summaries
were added later. Retained code reproduces final results with unchanged
numerical modules.

The actual current draft differs from the earlier installation only by an
inspected comment environment around a superseded manuscript block. That edit,
all author lines and draft.tex itself are preserved. Included wrapper replacements
and exact backup hashes are recorded in manuscript_installation.json.
Two compact figures were added; the prior mechanism figure is unchanged.
The final synthesis remains exact and occurs once at the end.
Build and print-size page review are in DELIVERY_VERIFICATION.json;
existing provisional references/citations are not repaired by this task.

Progress Relay's guide and installed trusted wheel were checked.
Known/unknown totals, worker failure, cancellation and bounded shutdown passed
separate live checks; actual reproduction stages connected and flushed within
the documented lifecycle. The relay files, SMOKE.json and execution records
supply evidence. Viewer display is not asserted on the user's behalf.
After numerical and visual checks, scoped deletion removes dense arrays,
direction vectors, trajectories and compiled/integration caches. The deletion
manifest retains paths, byte counts and hashes, not numerical data.
Only source, frozen inputs, compact findings/provenance and final figures are
retained for GitHub.
