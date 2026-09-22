# Produce the missing multirank network-width / alpha heatmaps

Continue from commit 671252bd236793386a2ecef44887a0e0238328f4
or its current descendant. Do not reset the repository.

The requested deliverable is the actual TWO-DIMENSIONAL
network-width/alpha error landscape for different correlators and
rank/level pairs, like the earlier SU(2)_3 versus
SU(6)_1/SU(3)_2 width_alpha and sector figures.

An atlas of selected alpha values, a table, or another research
report without these heatmaps is not sufficient.

This is a focused numerical-evaluation, plotting, and packaging
task. Reuse the existing exact coefficient machinery and saved
results. Do not start another training, raw-covariance, depth, or
global-optimality campaign.

## 1. Recover the data and original plotting conventions

Read the multirank report, algebra report, pair registry, coefficient
arrays, and plotting scripts. Locate the earlier alpha_finite_width
width_alpha.png and sectors.png and reproduce their scientific
meaning and presentation.

The report states that all 29 pairs have 61 alpha values, two
position configurations, and analytic width evaluations. Establish
which coefficients and sectors actually exist.

Locate any already-generated width/alpha heatmaps, validate them,
and include them rather than unnecessarily repeating calculations.
Compute additional coefficient integrals only where needed to
complete or resolve the requested figures.

Preserve WZW.tex, frozen readouts, existing results, and conventions.
Use the existing CPU-safe environment.

## 2. Pair and correlator coverage

For each ordered (N,k), compare:

A: direct SU(N)_k Wakimoto.
B: the physical SU(N)_k sector of SU(Nk)_1 / SU(k)_N,
   using the existing parent construction and baseline coset stress.

Do not substitute bare SU(k)_N for B. Swapped pairs are separate
within-theory comparisons.

Core current/stress pairs:
  (2,2), (2,3), (3,2), (2,4), (4,2), (2,5), (5,2),
  (3,3), (2,6), (6,2), (3,4), (4,3).

Include the identity controls (2,1), (3,1).

For these pairs, produce figures for the available:
  Cartan and non-Cartan JJ;
  mixed JJJ;
  JJJJ;
  connected JJJJ;
  TJ;
  TT;
  TJJ;
  aggregate selected-bank RMS.

Include individual-correlator maps, not only sector averages.
Name the actual generators/components in captions. Show at least
one nonzero representative from each available family, and retain
the other supported component maps in the gallery.

For all 15 extension pairs in the registry, produce maps for every
available Cartan family through connected fourth order. Label them
"Cartan-sector only". Do not infer missing higher sectors from the
two-current k^2 law or fill unavailable entries with zero.

Create a coverage matrix of pairs, correlators, configurations,
numerical status, and actual image filenames.

## 3. Plot finite-width bias, with the correct reference

Evaluate the complete exact expansion:

  Delta_R,O(m,alpha;rho)
    = G_R,O(m,alpha;rho) - G_R,O(infinity;rho)
    = sum_j c_R,O,j(alpha;rho) / m^j.

Retain every inverse-width power. Do not plot only the leading
coefficient when the objective is the finite-width error.

Here rho fixes the regulator, positions, feature-sharing law,
and readout. The reference is each representation's OWN
Gaussian-elementary-field expectation at the SAME finite regulator.

For individual complex correlators, use the engineering-scaled
complex error magnitude. For sector and aggregate maps, retain
the established realified metric:

  E_R,sector^2 = Delta_real^T W_sector Delta_real.

Preserve the exact normalization and RMS factors. Do not independently
whiten A and B or divide by vanishing Gaussian targets.

Construct connected correlators using finite-width lower moments
before subtracting the Gaussian composite-current reference.

These are finite-width BIAS maps—not continuum-error, sampling-noise,
training-loss, or speedup maps. No Richardson extrapolation,
neuron-index debiasing, or Gaussian-target U-statistic belongs in
the headline quantity.

Use the inherited main regulator, explicitly stated numerically.
Keep the same regulator, positions, and physical readout across
matched panels. Additional existing regulator results can appear
in a separate appendix.

## 4. Required plot format

For every pair/correlator combination, make a matched A/B comparison:

  Horizontal axis: network width m on a logarithmic scale.
  Vertical axis: spectral exponent alpha.
  Color: log10 of the nonnegative finite-width error E.

Label ticks with actual integer widths. Title panels with the
actual theories, for example:

  SU(3)_4 — direct Wakimoto
  SU(12)_1 / SU(4)_3 — parent/coset realization of SU(3)_4

Use a shared color scale between A and B. Across pairs, share
scales within a correlator family wherever the normalization is
comparable. Captions must specify components, position configuration
or averaging rule, regulator, metric, and readout.

Overlay:
- alpha=0;
- the minimizing alpha_star(m) for THAT observable;
- a near-optimal region within 5% of the minimum plus the local
  numerical integration error floor;
- fixed-error contours at 1e-2, 1e-3, and 1e-4 when those values
  occur in the plotted range.

Do not draw the full-bank optimum as the optimum of every sector.
Mark boundary, flat, or unresolved minima. Describe numerical
optima as restricted-domain minima, not global theorems.

Use the complete complex error. Cancellation of one real projection
must not appear as vanishing physical bias.

Distinguish exact zeros, below-resolution values, failed integrations,
and unavailable sectors. Do not create artificial valleys by
clipping numerical errors before taking logarithms.

## 5. Evaluate a resolved two-dimensional grid

Cover widths from 1 through at least 2^18, including all powers
of two and additional log-spaced integer widths where useful.

Evaluate these widths from the exact polynomial. Large analytic
widths are not simulated networks and must be labelled accordingly.

Start from the saved alpha domain, including zero. Aim for [-2,2]
where the evaluator is validated. Record any extension beyond the
existing domain.

Generate an initial complete atlas from the saved alpha nodes,
then evaluate extra coefficient integrals to resolve narrow valleys
and minima. Adaptive refinement or a denser 201–401-point grid is
acceptable. Do not portray interpolated pixels as newly evaluated
coefficients.

Reuse integrals across widths and shared parent constructions.
Check delicate cancellations with stable summation or higher
precision. Save integration diagnostics.

Do not delay these deterministic maps for a new large Monte Carlo
campaign. Raw alpha-two sampling problems do not invalidate
controlled coefficient-based expectation maps.

## 6. Supporting comparisons

After the main maps, produce:

A. Bias-dominance maps of log10(E_B/E_A), with zero contour.
   Positive values mean smaller direct error.
   Treat exact zeros safely.

B. Cross-pair alpha_star(m) curves, separated by correlator family.
   Keep full selected banks distinct from Cartan-only extensions.
   Highlight the shared-parent SU(12)_1 cases:
   (2,6), (6,2), (3,4), (4,3).

Where existing data permit, add a separately labelled
equal-total-feature comparison using the actual pool counts.
Do not call equal width equal cost.

Keep the baseline coset stress in the main atlas. Alternative
stress readouts belong only in a clearly labelled supplement.

## 7. Deliver viewable figures, not just a report path

Place everything in a dedicated width_alpha_atlas directory.

Deliver:
- high-resolution PNG and vector PDF or SVG figures;
- an HTML gallery with embedded previews, organized by pair
  and correlator;
- a Markdown index linked from the main multirank report;
- downloadable figure and numerical-data bundles;
- grids, coefficients, errors, optima, near-optimal bands,
  diagnostics, conventions, and source hashes;
- scripts and tested commands to regenerate one plot or all plots.

Use descriptive filenames such as:
  N3_k4_TJJ_main_comparison.png

Display at least six representative comparison figures prominently
in the report and final handoff, covering JJ, JJJ, JJJJ, connected
JJJJ, TT, and TJJ across several nonbaseline pairs. Show both
realisations in each comparison.

Visually inspect axes, labels, color scales, contour legends,
zero masks, and gallery links. Check selected pixels against direct
coefficient evaluation, the original SU(2)_3 results, and the
Cartan k^2 identity where applicable. Identity controls must agree.

Finish with a brief interpretation of the observed landscapes:
which observables prefer different alpha, how the preferred alpha
moves with width and pair, and which representation has smaller
bias under the specified comparison.

Do not reopen the broader research programme. The task is complete
when the requested per-correlator width/alpha heatmaps are generated,
verified, indexed, and directly viewable for all supported sectors.
## Additional mandatory grid instruction

The user subsequently required n_width = n_alpha = Q, default Q=301. Every headline A/B error array must have shape (301,301), with301 genuinely evaluated distinct alpha coefficients including zero and301 distinct positive integer widths spanning1 toatleast2^18, including every poweroftwo. Duplicate rounded widths must be removed and filled with unused integers. Every cell uses the complete finite-width polynomial. Each physical plotting area is square, with an external colorbar. Standalone square panels and matched comparisons are required. No interpolation of sparse widths or alpha nodes is permitted.
