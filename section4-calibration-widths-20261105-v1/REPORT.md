# Canonical-start amplitude calibration across feature widths

Both presentations were fitted independently at L=1,10,100,1000,10000,
100000,1000000, always starting from theta=0. All fourteen new fits completed
with the unchanged R3, alpha=0 law and bounded fitting routine. Fitted (F),
held-coordinate (H), and fresh-position (V) aggregate RMS decreased at each
new width. The after/before ratios are not monotone in width.

| L | W fitted ratio | W validation ratio | C fitted ratio | C validation ratio |
|---:|---:|---:|---:|---:|
| 1 | 0.398214 | 0.473206 | 0.229583 | 0.212165 |
| 10 | 0.533021 | 0.600824 | 0.290490 | 0.319022 |
| 100 | 0.546734 | 0.553317 | 0.299819 | 0.335134 |
| 1000 | 0.548143 | 0.549194 | 0.545088 | 0.348576 |
| 10000 | 0.565812 | 0.549890 | 0.545864 | 0.748289 |
| 100000 | 0.976385 | 0.975399 | 0.548420 | 0.637262 |
| 1000000 | 0.458596 | 0.921068 | 0.470212 | 0.257934 |

The original L=256 and 4096 points are retained in the extended logarithmic
width curve, with their reused provenance stated in LaTeX. Their saved
parameters were re-evaluated with the regenerated integrals; their optimization
was not rerun. In particular, C's earlier V ratio 1.43306 at L=4096 remains
between the new 1000 and 10000 cells. Improvement at the seven decade samples
therefore does not imply improvement at every intervening width.

W has little relative fitted or validation improvement at 100000. At 1000000,
the two fitted ratios are similar, while C reduces its validation error more
strongly relative to its own start. The final validation RMS is nevertheless
2.10865325 for W versus 2.45236125 for C. W has smaller absolute validation
RMS at all seven new widths. These are unequal starting biases under the
fixed protocol, not matched-error or globally optimized tasks. Large absolute
errors remain at small widths, even when ratios are substantially below one.

Aggregate improvement does not imply that each observable improves. For
example, W at 1000000 has validation TJJ RMS 3.79921374 before and
4.13041919 after, despite lower aggregate V RMS. No new Ward/translation
campaign was run; the manuscript's earlier symmetry diagnostics remain
labelled with their original widths.

## What was fixed

The original shared-frequency/shared-scalar-phase ensemble, independent
species amplitudes, internally coupled asymmetric ghosts, compensating
features and normalizers remain unchanged. C retains the same-parent affine
parent-minus-denominator stress. R3 epsilon_B=0.019802957858766932,
alpha=0 and endpoints [.01,1000] are frozen.

The original PopulationBank, gain compiler, finite inverse-width coefficients,
radial evaluator and calibration_study.bounded_fit are reused without numerical
source edits. Coefficients are compiled/integrated once for the historical
and fresh banks, then reused for every width. This is deterministic finite-law
population evaluation, not a sampled forward pass through L explicit neurons.
The source checks in PROTOCOL.json confirm compatibility with the previous
campaign.

F/H/V retain 40/64/104 real coordinates, original ordering, engineering
factors, masks and positions. The restricted loss still uses denominator 104,
the 1/2 convention, penalty 1e-6, bounds abs(theta)<=.3, coordinate step cap .02,
actual-loss backtracking and the original gradient tolerance. Twenty-four is
the maximum iteration budget: W at 100000 and 1000000 meets the existing
gradient stopping condition after seven and five steps. The other twelve new
fits use all 24. Every start is separately constructed as a zero vector.
No alpha/regulator search, favorable restart, new validation bank or changed
observable metric was introduced. The reused fresh bank is not new independent
validation evidence.

## Saved values and checks

RESULTS.json contains the fourteen new fits, full-precision F/H/V before/after
RMS values and ratios, final gains, stopping information, integration sensitivity
and per-family contributions. COMBINED_SUMMARY.json adds the four explicitly
labelled reused fits. WIDTH_RESULTS.md and APPENDIX_WIDTH_TABLE.tex contain
all F/H/V endpoint values and ratios, including the reused anchors.
PLOT_PROTOCOL.json records both sets of widths and their source hashes.

All 84 new endpoint RMS values and 42 ratios were independently aggregated from
the saved residual vectors by verify_results.py, with maximum relative
summary difference 4.44e-16. Zero starts, parameter bounds, original loss
normalization, output/trajectory endpoints and monotone accepted penalized
losses were checked. OLD_PARAMETER_CHECK.json checks all 24 earlier F/H/V
endpoint RMS values at the retained parameter vectors, without training.
At fixed fitted gains, changing radial order 24 to 40 changes the new ratios
by at most 1.701e-10. This is the original numerical-resolution control, not
a rigorous integration-error bound or a claim about nonlinear refitting at
another quadrature order.

The L=256 response-spectrum PDF is preserved byte for byte, including its
rank thresholds. The ratio panel keeps blue circles for W, vermillion
diamonds for C, filled solid F curves, hollow dashed V curves and the dotted
reference at one. Its horizontal axis is logarithmic. No title, legend or
panel letter is embedded in the graphics; LaTeX supplies the labels and key.

The actual manuscript now holds the current section inline in draft.tex;
the old coset-calibration-section4.tex is empty. The update therefore edits
the current inline discussion and reconciled appendix table. Both pasted
main-text figure captions were updated because they use the same ratio
asset. Earlier pasted alternatives, their duplicate-label warnings and
unrelated material remain; the older two-width tables are identified as
earlier records. No author text or spectrum/stress/estimator/cost figure
was changed. The exact source backup, scoped patch and figure hashes are
recorded in manuscript_installation.json. Build and visual checks are in
DELIVERY_VERIFICATION.json.

Progress Relay uses the guide-specified local wheel already installed in
the actual Python3.14.3 project environment; its wheel URL and SHA match.
Separate known/unknown-total, worker-exception, cancellation and shutdown
checks passed live. The actual small CPU driver check, integrations, fits,
residual verifier and plotting run connected and flushed with bounded
shutdown. Only the user can confirm viewer display. Execution durations
are operational diagnostics, not new computational benchmarks.

After numerical and visual verification, generated residual arrays,
trajectories and compiled/integration caches are deleted only from this
study's scoped raw directory under the standing cleanup instruction.
The deletion manifest preserves hashes and counts; full-precision compact
findings, frozen inputs, source and final figure assets remain.
