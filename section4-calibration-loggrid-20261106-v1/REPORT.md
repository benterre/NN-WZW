# Bounded amplitude calibration on the new 255-width grid

All 510 W/C fits were newly executed, independently from zero, using only the
255 distinct integer widths obtained by rounding the nominal 301 logarithmic
nodes from 1 to 1,000,000. There is no gap filling, imported fit result, or
additional 256/4096 anchor in this RMS comparison. The original response-spectrum
panel at L=256 is preserved byte for byte.

The denser sampling changes the seven-width picture: fitted RMS improves at
every sampled width, while validation deterioration occurs for both models.
The largest validation after/before ratios are 1.040337 for W at L=218776 and
1.554804 for C at L=2188. These concern the same previously inspected fixed
validation bank, not a new independent validation sample.

| Presentation | Error set | Smallest ratio (width) | Largest ratio (width) | Improved | Worsened |
|---|---|---:|---:|---:|---:|
| W | F, fitted | 0.398214 (1) | 0.994654 (144544) | 255 | 0 |
| W | H, held coordinates | 0.418142 (1) | 1.049563 (263027) | 220 | 35 |
| W | V, fresh-position validation | 0.473206 (1) | 1.040337 (218776) | 226 | 29 |
| C | F, fitted | 0.229583 (1) | 0.548762 (21878) | 255 | 0 |
| C | H, held coordinates | 0.170406 (7) | 1.365613 (2188) | 225 | 30 |
| C | V, fresh-position validation | 0.152453 (7) | 1.554804 (2188) | 220 | 35 |

Improved/worsened counts classify changes outside `1e-9 + 10 * order24/40
ratio change`. This is a reporting tolerance only, never an optimization or
selection rule. No cases are unresolved by it. The counts describe the sampled
integer widths, not a continuous interval or a statistical population frequency.

Ratios are nonmonotone with width. At L=1,000,000, validation RMS is
2.28936 -> 2.10865 for W (ratio 0.921068), versus 9.50771 -> 2.45236 for C
(0.257934). A larger fractional improvement therefore need not give a smaller
absolute residual. W has the smaller final absolute validation RMS at all
255 widths in this fixed comparison. This is not a universal architecture
ranking, a continuum-accuracy certification, or evidence that conditioning
alone causes the validation deterioration.

## What is unchanged

The current finite-width evaluator, full-ensemble Wick prescription,
shared frequencies/shared scalar phases, asymmetric internally coupled ghosts,
normalizers, fixed field/readout coefficients and same-parent affine P-D stress
are unchanged. Both presentations use R3, epsilon_B=0.019802957858766932,
alpha=0, and endpoints [0.01,1000]. W has two species log-covariance gains;
C has twenty. These are calibrations of ensemble correlators, not exact WZW
moduli or training of arbitrary neural weights.

The original optimizer is imported without edits: a maximum of 24 iterations,
|theta_i|<=0.3, physical coordinate step cap 0.02, penalty 1e-6, original
gradient tolerance 1e-11, original bounded least-squares solve and actual-loss
backtracking. Each fit creates its own zero vector. Seventy W fits stop by the
original gradient tolerance; the other 185 W and all 255 C fits use the iteration
budget. All outcomes are retained. There is no restart search or validation-based
parameter selection.

F is the original 40-real-coordinate fitting mask; H is its 64-coordinate
complement, sharing some original insertion positions but no complete fitted
operator/position entries. V contains all 104 real coordinates at the original
four frozen fresh configurations. It shares no insertion positions with F/H.
Exact patterns, positions, prefactors, masks and realification are exported in
PROTOCOL.json. Displayed RMS is sqrt(sum of squared residuals / 40,64,104).
The fitted data loss instead divides the restricted squared sum by 2*104;
its penalty is 1e-6*||theta||^2/2. H is masked out of the loss, gradient, bounded
solve, acceptance and stopping. V is evaluated after optimization.

## Executed verification and provenance

The six numerical-core and six retained-driver hashes match the original
current-law protocol. Width-independent radial coefficients were integrated
once at orders 24/40, and then shared across width evaluations. Twelve cached
versus newly loaded evaluator checks give bitwise-equal values and Jacobians
for both presentations and banks at L=1,1000,1000000. Reusing coefficients
does not reuse fitted gains or replace finite-width moments by Gaussian ones.

All 3060 endpoint RMS values and 1530 ratios were recomputed from saved full
residual vectors, with maximum relative scalar-summary difference
6.661338147750939e-16. At fixed initial/final gains, the greatest order24/40
ratio change is 1.7002177443714572e-10. This is a sensitivity check, not a
rigorous bound on all numerical errors. There was no low-order refit.

The user corrected the nominal grid to the 255 rounded unique widths after
width-independent coefficient preparation, before any fit completed. That
preparation remains applicable. A driver name-shadowing error was corrected
before the first fit; it changed no settings or numerical module. The source
hashes and this distinction are recorded in PREPARATION_PROVENANCE.json,
DRIVER_CORRECTION.json and execution records.

The three uncommented pasted manuscript variants now use the same new grid,
claims and figure caption. The old mixed-width RMS tables are replaced by a
six-row grid summary and a twelve-row endpoint table. Full-precision values at
every width are in RESULTS.json and ALL_WIDTH_VALUES.md, not inferred from a
graphic. The latest figure uses only blue/vermilion and solid/dashed lines,
without circles or diamonds; it draws all 255 values in each of four curves.
Titles, keys and panel labels remain in LaTeX.

The full actual manuscript builds to 113 pages (the pre-edit current baseline
has 114). Changed pages and all three figure placements were inspected at
print size. No new duplicate-label, unresolved-reference/citation, or overfull
dimension warning sets were introduced. Existing provisional duplicates and
warnings remain; this task does not reconcile the manuscript's pasted drafts.
Author text and the exact concluding paragraph are unchanged.

The Gaussian stress/grid results, response spectrum, estimator comparisons,
timings and original Ward/translation probes retain their previous provenance.
They were not rerun on this width grid. No new alpha/regulator search, training
protocol, independent validation bank or spectrum calculation was introduced.

Progress Relay completion, failure, cancellation, known/unknown totals and
bounded shutdown smoke checks passed. The actual small CPU workload and
production stages connected and flushed. This verifies the producer, not the
user's viewer display. Reported stage durations are operational records, not
controlled benchmarks.

After residual-level and visual verification, the scoped cleanup removes this
run's generated arrays, trajectories, compiled programs and integration caches.
RAW_DATA_DELETION.json records every removed file/hash. Source, frozen protocol,
seeds inherited from it, compact scalar findings, final gains and final figures
remain. Original campaigns and unrelated files are preserved.

Cleanup completed: 669 scoped files totaling 22,370,889 bytes were removed.
Post-cleanup verification passed; no raw numerical arrays or caches remain in
this study directory. The full manuscript PDF and build/visual previews stay
local in the ignored build directory and the actual manuscript folder.
