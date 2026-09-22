# Collaborator handoff: current and stress derivatives

The same atlas now has **288 additional comparisons**, taking the total from 797 to **1,085**. Every individual A/B heatmap is an independently evaluated **301×301** array, with 301 distinct alpha values in [-2,2] and 301 distinct integer widths from 1 through 262144.

All 29 ordered rank/level pairs have first- and second-derivative two-point functions for the fixed Cartan current and canonical stress. The 14 original core/control pairs additionally have first- and second-derivative root-current two-point functions. Every observable is evaluated at both original position configurations. See [the shared gallery](../index.html#derivative-correlators) and [the detailed report](REPORT.md).

The derivatives are endpoint Wirtinger derivatives of raw finite-annulus correlators, applied before the fixed physical normalization. Exact frequency normalization, independent scalar/ghost pools, and absolute-position dependence of repeated-feature terms are preserved. Derivatives of the Gaussian reference are retained. Every finite-width power is kept, through 1/m³ where present.

The 15 larger pairs required a new exact TT construction. It uses the same full affine parent-minus-denominator stress as the original core; all 28 original A/B TT recipes match exactly. A lazy parent-current construction plus exact finite-law support matching makes the largest 903,847-monomial case feasible. Non-Gaussian p²q² and q⁴ single-position moments are preserved. The enlarged coverage is specific to TT and its stated descendants, not the entire current/stress tensor bank.

Independent checks reproduce all 52,186,176 A/B error cells and every saved optimum/floor mask. Twelve exact field-jet identities, 24 coefficient finite differences, all 29 Cartan k² controls, both identity pairs, and 11 stress tests pass. The maximum scaled integration/summation indicator is 1.952e-11; this is an empirical numerical floor, not a rigorous interval or sampling uncertainty.

Exact rational checks also show that root-current derivative bias is k times direct bias across the 14 supported pairs; Cartan derivative bias is k² times direct bias across all 29. Both current derivative orders contain only 1/m bias in this bank. These are finite-bank identities, not arbitrary-rank theorems.

Derivative order changes the preferred alpha. At (N,k)=(3,4), configuration 1, direct Cartan first/second descendants prefer grid alpha 0.25333/0.84000; direct stress first/second descendants prefer 0.84000/1.44000. Parent stress optima move with width because higher inverse-width terms interfere. These plots compare exact finite-network mean biases against each representation's own finite-regulator Gaussian reference. They do not establish a Monte Carlo speedup, training advantage, or a common continuum error ranking.

All work used CPU. Actual pilot/full runs and independent checks verified Progress Relay connection and bounded flush; viewer display remains for the user to confirm. Saved recipes, coefficients, protocols, numerical grids, PNG/PDF exports, archive catalogues and reproduction commands accompany the gallery.

