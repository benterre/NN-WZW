# Held coordinates versus fresh-position validation

The numbers concern **different subsets and positions**, with different
displayed RMS denominators. There is no arithmetic conflict between 679.176 →
840.428 and 1432.99 → 2053.56. Their after/before ratios are respectively
**1.2374231889332243** and **1.4330606610184538**. The latter remains the
recorded full fresh-position validation deterioration for C, R3, alpha=0,
L=4096, canonical start. The appendix's “validation ratio” column was correctly
named, but placed beside held-coordinate endpoints without displaying validation
endpoints. Its definition/table needed clarification, not replacement of the
ratio by the held-coordinate ratio. The Section 4 plot uses fitted and
fresh-position ratios, not held-coordinate ratios.

No training, numerical integration, parameter selection, settings change,
manuscript edit or deletion was performed in this audit. Original files in both
study directories were hash-checked before and after.

**What can and cannot be recomputed now.** The initial gains are the canonical
zero vectors; the final gains remain in the four matching (name,L) entries'
theta fields in calibration_summary.json. But the four raw/*_fit.npz archives,
response_arrays.npz, integrated components and historical reference arrays were
deleted after the prior numerical/visual checks. RAW_DATA_DELETION.json records
their hashes, not their contents. The older campaign's fits.json,
trajectories.npz and fresh_validation/arrays.npz are also absent. No numerical
archive remains in either directory. Therefore this audit **cannot re-evaluate
the residual vectors or independently recompute any endpoint RMS from them**.
It does not regenerate the missing data.

All ratios below were newly divided from the retained, unrounded scalar
findings, not the rounded manuscript values. The endpoint RMS values are
retained findings, not fresh residual-level recomputations. Internal checks
also reconstruct historical full-bank RMS from fitted/held squared contributions
and fresh-bank RMS from retained family squared contributions. These checks
pass to floating-point precision, but are not independent residual checks.
The saved pre-cleanup DELIVERY_VERIFICATION.json and verify_delivery.py record
re-evaluation of final historical output vectors and final fresh104 RMS.
That is reused execution evidence. Its C endpoint RMS differs from the summary
by at most 5.82e-11 absolute / 7.86e-16 relative, consistent with last-bit
evaluation differences; no displayed value changes. The available records give
no evidence of stale displayed numbers or mixed canonical-start cells, but
missing residuals prevent a new exhaustive per-coordinate exclusion of either.

The single reconciled numeric table is [RECONCILED_TABLE.md](RECONCILED_TABLE.md).
Its full-precision fields and aggregation checks are in
[RECONCILED_SUMMARIES.json](RECONCILED_SUMMARIES.json).

**Exact bank definitions.** Use zero-based pattern index p and configuration
index c. The complex index is k=4p+c. The ordered pattern list is:

~~~text
p= 0: J1 J1          p= 1: J2 J2          p= 2: J3 J3
p= 3: J1 J2          p= 4: J1 J3          p= 5: J1 J2 J3
p= 6: J2 J1 J3       p= 7: J1 J1 J3 J3   p= 8: J1 J2 J1 J3
p= 9: J3 J3 J3 J3    p=10: T T           p=11: T J3
p=12: T J1 J1
~~~

Each length-m pattern uses the first m entries of its four-point configuration.
Original configurations (source POSITIONS) are:

~~~text
h0 = (1.30+0.10i, 0.80+0.20i, 0.30+0.05i, -0.10+0.10i)
h1 = (1.55+0.30i, 0.91-0.10i, 0.42+0.12i, -0.13-0.07i)
h2 = (1.60+0.15i, 0.61+0.21i, 0.53+0.23i, -0.11+0.02i)
h3 = (1.42-0.23i, 0.67+0.08i, 0.18-0.09i, -0.12+0.03i)
~~~

Full validation configurations (source FRESH) are:

~~~text
v0 = (1.67+0.22i, 0.83-0.19i, 0.77-0.21i, -0.04+0.02i)
v1 = (1.33-0.14i, 0.79+0.24i, 0.36+0.08i, -0.11-0.05i)
v2 = (1.51+0.13i, 1.02-0.16i, 0.25-0.13i,  0.19-0.12i)
v3 = (1.28-0.27i, 0.68+0.18i, 0.21+0.04i, -0.08+0.07i)
~~~

Fitted entries use c=0,1 and every p except 1,6,8: 20 complex / 40 real.
Their complex mask, in order, is
[0,1,8,9,12,13,16,17,20,21,28,29,36,37,40,41,44,45,48,49].
Held entries are its complement within the original 52 complex entries:
[2,3,4,5,6,7,10,11,14,15,18,19,22,23,24,25,26,27,30,31,32,33,34,35,38,39,42,43,46,47,50,51].
Equivalently, held includes all 13 patterns at h2,h3 and patterns 1,6,8
at h0,h1: 32 complex / 64 real. Full fresh-position validation uses all
13 patterns at v0,...,v3: 52 complex / 104 real.

Realification is Re coordinates k=0,...,51, followed by Im coordinates k+52.
The fitted real mask is its complex mask concatenated with that mask+52;
the held real mask is constructed the same way. Validation uses 0,...,103.
[MEMBERSHIP.json](MEMBERSHIP.json) exports both real masks explicitly and
every complete operator/position entry and engineering factor.

Write z_ab=z_a-z_b with insertion numbers 1,...,m. The factors are z12^2
for JJ; z12*z23*z31 for JJJ (including its sign); z12^2*z34^2 for JJJJ;
z12^4 for TT; z12^3 for TJ; z12^2*z13^2 for TJJ.
Both predictions and continuum references receive the same factor, evaluated
at their own bank's positions, before realification and subtraction.
There is no division by a reference component and no learned whitening.

For either bank B, r^B=y^B(theta)-y_ref^B after those factors. For a real
mask I the displayed RMS is sqrt(sum_{i in I}(r_i^B)^2 / |I|).
Thus denominators are 40 for fitted F, 64 for held H and 104 for fresh V.
Because masks include both parts of each selected complex entry, the equivalent
complex formula has denominator 2*m for m entries, not m. This is not the
disk64 relative TT RMS and not a percentage.

The optimizer retains the full metric restriction:
loss = sum_{i in F}(r_i^historical)^2/(2*104) + 1e-6*||theta||^2/2.
Its residual denominator is 104, **not the displayed fitted-RMS denominator
40**. In particular the data loss is (40/(2*104))*R_F^2.
The reconciliation is not explained by normalization alone: H and V also
contain different complete entries and positions.

**Membership and fitting use.** F and H have no identical ordered
operator/position entry, but share h0,h1 and all eight individual positions
in those two configurations. For example J1J1 at h0 is fitted while J2J2 at
the same first two positions is held. H also contains the other original
configurations. V shares the pattern labels, but none of its 16 individual
positions with any of the original 16; it has no identical complete entry
with either F or H. Explicit intersections are recorded in MEMBERSHIP.json.
Disjoint entries or positions do not establish statistical independence of
these deterministic correlator probes, which can obey algebraic relations.
V is a previously inspected bank reused in the reproduction, not a newly
independent validation sample.

For these four canonical-start fits, full-bank outputs and Jacobians include H
during evaluation, but masks exclude H's residuals and derivatives from the
loss, gradient, bounded local solve, actual-loss acceptance and gradient stopping
test. The iteration budget/box/cap/penalty are frozen. V is not passed to
bounded_fit. A fresh bank object is constructed before fitting, but its values
are used only for subsequent reporting. Zero starts and all four reported cells
are fixed; there is no best-start, held-error or validation-based selection in
this reproduction. Evaluation is not the same as use in fitting.

Do not generalize this claim to every auxiliary experiment in the older
campaign: calibration_study.main also searches for a separate matched-error
initial gain using full historical 104-coordinate RMS, which includes H.
Those matched-start controls use held error in start selection. They are not
the canonical-start cells reported here. Original validate_fits evaluates all
starts afterward; write_report explicitly selects start=0 for its main table.

**Source and field trace.**

- run_study.py: PATTERNS, POSITIONS, FRESH and freeze's train_complex,
  held_complex, train_real, held_real. The saved protocol.json and local
  PROTOCOL.json masks/positions agree exactly with the source constants.
- ensemble_adapter.py: engineering_factor and realify.
- population.py: PopulationBank.__init__ selects historical/fresh positions,
  loads references and applies factors; evaluate preserves ordering;
  sector_errors uses the full denominator 104 for squared family contributions.
- calibration_study.py: bounded_fit implements the mask, loss, backtracking and
  stopping; main contains the distinct auxiliary matched-start selection.
- local reproduce.py: bank, norm, subset_error and calibrate write
  initial_fit_RMS/fit_RMS, initial_held_RMS/held_RMS,
  initial_validation_RMS/validation_RMS and fit_ratio/validation_ratio.
  Its raw archives originally stored theta, trajectory, outputs,
  validation_before, validation_after and reference; outputs includes the
  initial/final full historical vectors. Historical references were in the
  integrated components and response_arrays.npz.
- original calibration/fits.json used initial_train_RMS/train_RMS and
  initial_held_RMS/held_RMS; validate_fits.py wrote fresh_validation/results.json
  canonical_RMS/calibrated_RMS and arrays.npz canonical/calibrated/reference.
  Those original result files are now absent.
- local render_figures.py plots fit_ratio and validation_ratio directly,
  with no held-coordinate ratio. The local prior verify_delivery.py and
  DELIVERY_VERIFICATION.json record the pre-deletion verification.

[APPENDIX_REPLACEMENT.tex](APPENDIX_REPLACEMENT.tex) supplies minimal definitions
and a reconciled table; [SECTION4_REPLACEMENT.tex](SECTION4_REPLACEMENT.tex)
supplies the caption/conclusion clarification. These are proposed text
replacements, not edits to the original manuscript or records.
Run audit.py with the existing project interpreter to reproduce this offline
reporting audit. It uses standard-library parsing, checksums and scalar
arithmetic only; it does not import or invoke study drivers or report progress.
No Progress Relay integration or numerical run is needed for it.
