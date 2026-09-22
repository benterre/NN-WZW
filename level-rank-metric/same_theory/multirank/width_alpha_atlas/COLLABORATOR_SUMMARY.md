# Collaborator handoff: the missing 301 × 301 heatmaps

The requested deliverable is now a dense numerical atlas, not a table of selected exponents. See the [full report](README.md), [embedded-preview gallery](index.html), and [coverage matrix](COVERAGE.md). See [completion evidence](COMPLETION.json) and the [repository downloads](https://github.com/benterre/NN-WZW/releases/tag/width-alpha-atlas-301-2026-09-22).

There are **797 matched A/B comparison sets** across all **29 ordered pairs**: 610 individual-correlator/configuration maps, 158 sector maps and 29 aggregate maps. Every A/B error array is genuinely **301 × 301**: 301 independently integrated alpha nodes on [-2,2], including zero, and 301 distinct integer widths from 1 through 262,144, including every power of two. This gives 1,594 error panels and 144,417,994 evaluated complex-magnitude/RMS cells. No five-width interpolation or alpha upsampling is used.

All finite inverse-width powers are retained. The reference is each realization's own Gaussian-elementary expectation at the same finite annulus: infrared endpoint 0.03, ultraviolet endpoint 24, momentum damping 0.3 and reference momentum 1. The independent-pool law, generator/engineering scales and baseline parent coset stress are unchanged. Component maps use complex magnitude; sector maps retain the realified factor and average both configurations; aggregate maps weight sectors equally. These are deterministic finite-width biases, not continuum errors or sampling costs.

The core pairs and identity controls retain their available current/stress components. The fifteen extensions remain explicitly Cartan-sector only. Exact Cartan three-current zeros are displayed as exact zeros. Missing root/stress sectors are unavailable, never zero-filled. Connected fourth moments were checked by subtracting products of finite-width lower moments before subtracting the Gaussian-composite reference.

Independent verification checked all 797 saved datasets and directly recomputed 3,838,352 pixels. Both identity controls agree bitwise. The Cartan level-squared law, connected recipes, original SU(2) level 3 overlapping components, numerical floors, minima and masks pass. Three quadrature resolutions cover every alpha; five 60-digit checks cover delicate cancellations and the extended negative-alpha endpoint. The indicators are empirical numerical-resolution estimates, not rigorous intervals. The focused suite passed 31 tests.

The maps show observable-specific preferences. At width 8,192 for SU(3) level 4, direct/parent sector minima occur near alpha 0.307/0.200 for JJ, 0.627/0.520 for JJJ, 1.173/1.173 for connected JJJJ, 0.400/0.400 for TT, and 1.000/0.840 for TJJ. Width-dependent higher powers cause substantial movement and sometimes branch changes at small width. All reported minima are restricted to the evaluated grid.

Direct aggregate bias is smaller at every evaluated cell for all 27 nonidentity pairs, with differences exceeding the propagated numerical floors. This ordering is not universal across observables: the optimized SU(3) level 4 TJJ sector at width 8,192 has bias 0.007893 for A and 0.003589 for B. Dominance maps retain these reversals. The equal-total-feature supplement charges the actual independent pool counts and makes no CPU-speedup or matched-noise claim.

The full gallery includes standalone square A/B panels, matched comparisons, dominance maps, global family color scales, local 5%-plus-floor regions, and fixed-error contours. Forty-two supporting figures provide cross-pair alpha curves and equal-feature comparisons. The shared SU(12) parent cases are highlighted; core and Cartan-only aggregate curves remain separate. High-resolution PNGs, PDFs with vector heatmap cells, all arrays and source hashes are downloadable as independent ZIP parts.

Six representative comparisons follow. Every displayed A/B pair uses configuration 1, fixed engineering/generator scaling and its own same-regulator Gaussian reference; all 90,601 cells per panel were evaluated.

**JJ — SU(4) level 2, matrix-unit currents E01 and E10.**

![JJ](rendered/figures/N4_k2_EF_config1_comparison.png)

**Mixed JJJ — SU(3) level 4, H0, E01 and E10.**

![JJJ](rendered/figures/N3_k4_HEF_config1_comparison.png)

**JJJJ — SU(2) level 5, E01, E10, E01 and E10.**

![JJJJ](rendered/figures/N2_k5_EFEF_config1_comparison.png)

**Connected JJJJ — SU(5) level 2, H0, H0, H4 and H4.**

![Connected JJJJ](rendered/figures/N5_k2_connected_HHHH_7_config1_comparison.png)

**TT — SU(4) level 3, baseline coset stress for B.**

![TT](rendered/figures/N4_k3_TT_config1_comparison.png)

**TJJ — SU(2) level 4, stress, E01 and E10.**

![TJJ](rendered/figures/N2_k4_TEF_config1_comparison.png)

The report defines the generator convention, both position configurations, exact normalization and reproduction commands. WZW.tex remains unchanged at SHA256 88905fdab37128aa4c4dde48e0ea8fed6f21a7dfc730ad7ccbf6577e6333e91b. All computations used CPU; no new Monte Carlo, training, depth or global-optimality campaign was started.

The final artifact verification passed all 6,376 full exports and 6,511 local gallery links. Browser checks passed the 29 pair groups, 797 map cards, six featured cards, 42 supporting figures and pair/correlator filtering. The inspected gallery pages render correctly. Normal final-run Progress Relay sessions connected and flushed within the wrapper's bounded shutdown; viewer display is not independently confirmed.


## Non-Cartan gallery navigation update

The same index now identifies all 128 existing non-Cartan component comparisons: EF, HEF, EFEF and TEF for all 14 core/control pairs, plus root cycles for the eight pairs with N at least 3. Both configurations have 301 × 301 A/B arrays and full PNG/PDF exports. The new section, example links and insertion filter expose these existing results directly. No additional integration or figure rendering was needed. The 15 extension pairs and connected-four-current recipes remain Cartan-only; missing sectors are not inferred. Use the updated gallery archive `gallery_and_reproduction_noncartan.zip`.

## Derivative extension

A further 288 matched maps are now in the same HTML index, all genuinely 301×301. The 29 pairs have first/second Cartan-current and canonical stress descendants at two configurations; 14 core/control pairs additionally have root-current descendants. Exact stress construction extends the 15 larger pairs specifically to TT and these descendants. The earlier 797 maps are unchanged. Details and the current scientific limits are in [the derivative handoff](derivatives/COLLABORATOR_SUMMARY.md) and [report](derivatives/REPORT.md).
