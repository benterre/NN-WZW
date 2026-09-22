# Multirank width/alpha atlas: actual 301 × 301 error landscapes

Numerical evaluation, independent array checks, and all 797 matched figure sets are complete. Every headline error panel is a genuinely evaluated 301 × 301 grid.

[Open the self-contained HTML gallery](index.html) · [Coverage matrix](COVERAGE.md) · [Detailed coverage and filenames](coverage.json) · [Collaborator handoff](COLLABORATOR_SUMMARY.md) · [Download gallery, figures and data](https://github.com/benterre/NN-WZW/releases/tag/width-alpha-atlas-301-2026-09-22)

This atlas contains **797 matched A/B comparisons**, representing 305 supported components in each realization, two position configurations, and their sector/aggregate summaries across all 29 requested ordered pairs. Every individual error panel has **301 independently evaluated alpha values  × 301 distinct integer widths = 90,601 evaluated combinations**. Images are not interpolations of the old five-width tables.

A is direct $SU(N)_k $ Wakimoto. B is the physical $SU(N)_k $ current sector in $SU(Nk)_1/SU(k)_N $, with the inherited baseline coset stress. B is never replaced by bare $SU(k)_N $. The 12 core pairs and 2 identity controls have selected current/stress banks. All 15 extensions are explicitly **Cartan-sector only**; unavailable root/stress components are listed as unavailable, not assigned zero.

## Non-Cartan correlators

The [same HTML gallery](index.html#non-cartan) now has a **Beyond the Cartan subsector** section, direct example links, and a **Non-Cartan currents** filter. The existing atlas already contains **128 individual matched non-Cartan comparisons across the 12 core pairs and two identity controls**, all with the same genuinely evaluated 301 × 301 grids and both position configurations. No supported non-Cartan component plot was missing.

| Component | Current/stress insertions | Matched maps |
|---|---|---:|
| EF | $J[E_{01}], J[E_{10}]$ | 28 |
| HEF | $J[H_0], J[E_{01}], J[E_{10}]$ | 28 |
| EFEF | $J[E_{01}], J[E_{10}], J[E_{01}], J[E_{10}]$ | 28 |
| Root cycle | $J[E_{01}], J[E_{12}], J[E_{20}]$ | 16 |
| TEF | $T, J[E_{01}], J[E_{10}]$ | 28 |

Here $E_{ij}$ is an off-diagonal matrix unit for $i \ne j$, $H_0$ is the first diagonal Cartan generator, and $T$ is the frozen stress readout. Root cycles require $N \ge 3$. HEF has both diagonal and off-diagonal currents. The filter selects individual components with off-diagonal current insertions; sector/aggregate summaries and stress-only TT remain separately labelled.

The 15 larger extension pairs remain Cartan-sector only. The existing connected-four-current maps also contain only Cartan insertions; EFEF above is the full fourth moment. The current update improves access to existing validated results and does not claim new non-Cartan recipes for those missing sectors. All numerical arrays, coefficients and full-resolution figures are unchanged. The updated downloadable gallery is `gallery_and_reproduction_noncartan.zip`; the original gallery archive remains available.

## Six representative comparisons

Every figure below has a genuinely evaluated 301 × 301 array behind each square A/B panel. Full-resolution PNGs and PDFs, standalone A/B panels, dominance maps, and all remaining supported components are in the gallery and downloads. The color scale is shared between A/B and across comparably normalized maps in the same family.

### JJ: SU(4) at level 2

The component is $\langle J [E_{01}](z_1)J [E_{10}](z_2)\rangle $, configuration 1.

![JJ matched comparison](rendered/figures/N4_k2_EF_config1_comparison.png)

### Mixed JJJ: SU(3) at level 4

The component is $\langle J [H_0](z_1)J [E_{01}](z_2)J [E_{10}](z_3)\rangle $, configuration 1.

![JJJ matched comparison](rendered/figures/N3_k4_HEF_config1_comparison.png)

### JJJJ: SU(2) at level 5

The component uses $J [E_{01}],J [E_{10}],J [E_{01}],J [E_{10}]$ at the four configuration 1 positions.

![JJJJ matched comparison](rendered/figures/N2_k5_EFEF_config1_comparison.png)

### Connected JJJJ: SU(5) at level 2

The component uses $J [H_0],J [H_0],J [H_4],J [H_4]$, configuration 1; $H_4=\operatorname{diag}(2,1,0,-1,-2)$ is the saved dense direction. Connected subtraction uses the finite-width lower moments.

![Connected JJJJ matched comparison](rendered/figures/N5_k2_connected_HHHH_7_config1_comparison.png)

### TT: SU(4) at level 3

This is $\langle T(z_1)T(z_2)\rangle $, configuration 1, with the baseline coset readout in B.

![TT matched comparison](rendered/figures/N4_k3_TT_config1_comparison.png)

### TJJ: SU(2) at level 4

The component is $\langle T(z_1)J [E_{01}](z_2)J [E_{10}](z_3)\rangle $, configuration 1.

![TJJ matched comparison](rendered/figures/N2_k4_TEF_config1_comparison.png)

Here $E_{ij}$ is the elementary matrix with its nonzero entry at row $i $, column $j $, and $H_i=(E_{ii}-E_{i+1,i+1})/2$ for the simple Cartans. The current convention is $J [t]=\operatorname{Tr}(t\mathcal J)$, with $\mathcal J $ the saved current matrix; therefore a matrix-unit label $E_{ij}$ selects matrix entry $\mathcal J_{ji}$. All inserted generators receive the inherited factor $1/\sqrt{2\operatorname{Tr}(tt^\dagger)}$.

## What each cell measures

The main annulus remains $p_-=0.03$, $p_+=24$, momentum damping $\epsilon_p=0.3$, and reference momentum $p_0=1$. The radial density is proportional to $(p/p_0)^{2\alpha}\exp(-\epsilon_p p)/p $, with its exact finite normalizer and compensating feature amplitude. Distinct elementary pools are independent. The two ghosts within a ghost pair retain their specified coupling. No manuscript, readout, or sampling-law change is introduced.

For realization $R\in\{A,B\}$ and observable $O $, the plotted residual is

```math
\Delta_{R,O}(m,\alpha;\rho)
=G_{R,O}(m,\alpha;\rho)-G_{R,O}(\infty,\alpha;\rho)
=\sum_{j=1}^{d_{R,O}}\frac{c_{R,O,j}(\alpha;\rho)}{m^j}.
```

Here $m $ is width per elementary pool, $\alpha $ the spectral exponent, $\rho $ the fixed regulator/positions/pool-sharing/readout, $G $ the finite-ensemble expectation, $c_j $ its exact-combinatorial numerically integrated coefficients, and $d $ the largest nonzero inverse-width degree. All powers are retained; degree 0 is the realization's **own Gaussian-elementary expectation at the same finite regulator**. Large $m $ values are analytic evaluations, not simulated networks. A Gaussian elementary field does not make its composite currents Gaussian.

For a component with complex engineering/generator factor $s_O(z)$, the color quantity is $E_{R,O}=|s_O(z)\Delta_{R,O}|$. For a sector $\mathcal S $ with $P=2$ position configurations and $n_{\mathcal S}$ included components, the inherited realified metric gives

```math
E_{R,\mathcal S}^2
=\frac{1}{2P n_{\mathcal S}}
\sum_{p=1}^{P}\sum_{O\in\mathcal S}|s_O(z^{(p)})\Delta_{R,O}(m,\alpha;z^{(p)})|^2,
\qquad
E_{R,\mathrm{aggregate}}^2
=\frac{1}{S}\sum_{\mathcal S}E_{R,\mathcal S}^2.
```

$S $ is the number of included sectors. Thus individual magnitudes and sector RMS values differ by a deliberate real/imaginary factor; aggregate errors weight sectors equally, not every component equally. The exact engineering factors come from unchanged `same_theory/physical.py:probe_scale`; generator scales come from unchanged `algebra/analyze_atlas.py`. No target division or independent A/B whitening is used. Color groups separate component magnitudes, sector RMS, and core versus Cartan-only aggregates.

The two configurations are:

| Configuration | $z_1$ | $z_2$ | $z_3$ | $z_4$ |
|---|---|---|---|---|
|1|$1.3+0.1i $|$0.8+0.2i $|$0.3+0.05i $|$-0.1+0.1i $|
|2|$1.55+0.3i $|$0.91-0.1i $|$0.42+0.12i $|$-0.13-0.07i $|

Two- and three-point observables use the first two or three entries. Connected fourth currents subtract products of **finite-width** two-current moments before subtracting their Gaussian-composite reference. Independent rational-recipe checks verify this operation for all 29 pairs.

## Grid, numerical precision, and visual conventions

- Alpha has 301 distinct equally spaced nodes on [-2,2], including zero exactly. The old saved domain [-1,2] has been extended by actual integrations. No alpha coefficient was interpolated.
- Width has 301 distinct positive integers from 1 through 262,144. Every power of two is included. Rounded logarithmic nodes are deduplicated; the largest remaining logarithmic gaps are filled with unused integers. Coordinates are saved with every error map.
- The calculation reuses 215 radial factors and 522 products across all 29 pairs. All 301 alpha nodes are checked at quadrature orders 24 and 32 and independently at order 40 with halved integration intervals. The maximum coefficient discrepancy divided by $\max(1,|c|)$ is $3.75\times10^{-12}$. Five independent 60-digit checks cover delicate cancellations and the alpha−2 endpoint, all within the stored error indicators.
- Each finite polynomial is summed with compensation, without subtracting two nearly equal full expectations. Per-cell floors propagate the coefficient refinement differences and floating summation estimate. These are empirical numerical-resolution indicators, **not rigorous integration confidence intervals**.
- Color is $\log_{10}E $ only for resolved positive values. Exact rational-recipe zeros are white; values at or below their floor are grey; failed/nonfinite cells are magenta. Missing sectors have no map. There is no artificial positive clipping before taking logarithms.
- The white curve minimizes that map's own error over the 301 evaluated alpha nodes. Boundary, flat and unresolved cases have explicit statuses; all production minima are either resolved interior nodes or the exactly zero families. No grid minimum is called a global theorem.
- The yellow boundary encloses the complete possibly disconnected region satisfying $E(\alpha,m)\le1.05 E_{\min}(m)+f(\alpha,m)+f(\alpha_*(m),m)$, where $f $ is the local numerical floor and $\alpha_*$ the selected node. Fixed-error contours are $10^{-2}$,$10^{-3}$,$10^{-4}$ when attained. Alpha 0 is dashed red.
- Every A/B physical plotting area is square; its colorbar is outside. PNGs are exported at 240 DPI. PDF heatmap cells and axes/text are vector; Matplotlib's narrow colorbar strip is an embedded bitmap. Identically colored neighboring cells are merged only in the vector drawing, with no numerical interpolation. Gallery thumbnails are previews of these full-resolution figures.

## What the landscapes show

The preferred exponent depends strongly on the observable. In the position-averaged SU(3) level 4 sectors, at $m=8192$, direct/parent minima are approximately 0.307/0.200 for $JJ $, 0.627/0.520 for mixed $JJJ $, 1.173/1.173 for connected $JJJJ $, 0.400/0.400 for $TT $, and 1.000/0.840 for $TJJ $. These are nodes of the declared grid, not fitted continuous optima.

Terms beyond $1/m $ produce substantial motion or branch changes at small width. For direct SU(2) level 5 connected $JJJJ $, the preferred exponent moves from 0.653 at $m=1$ to 1.173 at $m=8192$. Its $TJJ $ minimum instead follows 0.973, 1.307, 0.960, 0.947 at widths 1, 32, 256, 8192. A single full-bank optimum would hide this behavior.

The aggregate selected banks have smaller direct bias at every evaluated $(\alpha,m)$ grid cell for all 27 nonidentity pairs; both identity controls agree bitwise. The differences exceed the propagated numerical floors. This is a grid-specific result, not a proof between nodes. This does **not** mean every component favors A. At SU(3) level 4, $m=8192$, the optimized $TJJ $ sector bias is approximately 0.007893 for A versus 0.003589 for B. The dominance maps display such reversals explicitly. Dominance means lower deterministic finite-width bias, not lower stochastic uncertainty or computational cost.

The shared-parent SU(12) cases (2,6), (6,2), (3,4), (4,3) are highlighted in the cross-pair curves. Their shared parent does not force their physical-task minima to coincide. Core selected-bank curves remain separate from Cartan-only extension curves.

The 29 equal-total-feature comparisons use the actual pool counts $F(N)=(N-1)(N+2)/2$ and $F(Nk)$, with widths $\lfloor M/F\rfloor $ under feature budget $M $. These are separately labelled bias curves, not equal-width maps, CPU timings, sampling-cost or speedup claims.

The earlier SU(2) level 3 figures used a different original 52-complex-output bank and four positions. Overlapping individual Cartan and stress recipes are checked exactly, including the Cartan sign convention; whole-bank minima are not falsely equated across the two metrics.

## Existing figures retained

The [historical figure appendix](legacy_figures/README.md) preserves all 29 existing coarse multirank images and the original SU(2) level 3 width/alpha and sector figures, with source hashes. Their limited grids were checked and are not counted as 301 × 301 results. Sixteen overlapping alpha nodes agree with the newly integrated coefficients within $6.56 \times 10^{-13}$ under the stated scaled discrepancy.

## Files and reproduction

The self-contained [index.html](index.html) embeds every preview. Its full-resolution links resolve after extracting the selected figure ZIPs next to it. The numerical ZIPs contain the evaluated error arrays, coefficients, floors, optima and near-optimal masks. Figure ZIPs additionally contain the saved dominance arrays and rendering diagnostics. All archive parts are independent standard ZIPs with SHA 256 hashes. The lightweight gallery, scripts, coefficient catalogue and representative figures are versioned in the repository; the multi-gigabyte full figure/data collections are attached to the repository release.

- [Coefficient conventions and integration checks](coefficients/README.md)
- [Dense data manifest](data/manifest.json)
- [Landscape summaries](landscape_summary.json)
- [Cross-pair and equal-feature figures](supporting/results.json)
- [Independent 60-digit checks](precision_checks/results.json)
- [Independent source and array checks](verification_full/checks.json)

Run from the repository root in its existing CPU `.venv`. Use new output directories for independent reproduction:

```powershell
.venv/Scripts/python.exe level-rank-metric/same_theory/multirank/width_alpha_atlas/coefficient_engine.py --q 301 --output level-rank-metric/same_theory/multirank/width_alpha_atlas/reproduced_coefficients
.venv/Scripts/python.exe level-rank-metric/same_theory/multirank/width_alpha_atlas/evaluate_atlas.py --coefficients level-rank-metric/same_theory/multirank/width_alpha_atlas/reproduced_coefficients --output level-rank-metric/same_theory/multirank/width_alpha_atlas/reproduced_data
.venv/Scripts/python.exe level-rank-metric/same_theory/multirank/width_alpha_atlas/plot_atlas.py --input level-rank-metric/same_theory/multirank/width_alpha_atlas/reproduced_data --output level-rank-metric/same_theory/multirank/width_alpha_atlas/reproduced_figures --workers 8
```

To regenerate one actual 301 × 301 comparison and its standalone panels from downloaded numerical data:

```powershell
.venv/Scripts/python.exe level-rank-metric/same_theory/multirank/width_alpha_atlas/regenerate_one.py --data level-rank-metric/same_theory/multirank/width_alpha_atlas/data --styles level-rank-metric/same_theory/multirank/width_alpha_atlas/styles.json --output level-rank-metric/same_theory/multirank/width_alpha_atlas/reproduced_one --id N3_k4_HEF_config1
```

The single-map command uses the saved global color ranges in styles.json. It needs only the requested map data and the small repository manifests, so downloading every pair is unnecessary. Resume rendering with `--resume` only when source, data, resolution, palette and export settings match the saved protocol. Progress Relay is reused from the guide-installed local package; credentials stay in environment variables. Connection, terminal flush and viewer display are distinct facts.

All scientific calculations are CPU-only. WZW.tex, source readouts and the previous coefficient evidence remain unchanged. This task adds figures and deterministic evaluations; it does not reopen training, raw-covariance, depth or optimality research.

## Verification and packaging commands

The focused suite passed 31 tests: grid construction, complete complex polynomial evaluation, plotting masks, disconnected near-optimal regions, physical normalization, and the shared progress lifecycle. The independent array verification checked every saved map and recomputed 3,838,352 selected pixels. These checks are distinct from inspecting figure labels and gallery behavior.

```powershell
.venv/Scripts/python.exe -m pytest -q level-rank-metric/same_theory/multirank/width_alpha_atlas/test_grid.py level-rank-metric/same_theory/multirank/width_alpha_atlas/test_plot_atlas.py level-rank-metric/same_theory/multirank/width_alpha_atlas/test_verification.py test_direct_wzw_progress.py
.venv/Scripts/python.exe level-rank-metric/same_theory/multirank/width_alpha_atlas/verify_atlas.py --coefficients level-rank-metric/same_theory/multirank/width_alpha_atlas/coefficients --data level-rank-metric/same_theory/multirank/width_alpha_atlas/data --output level-rank-metric/same_theory/multirank/width_alpha_atlas/reproduced_verification
.venv/Scripts/python.exe level-rank-metric/same_theory/multirank/width_alpha_atlas/verify_artifacts.py --rendered level-rank-metric/same_theory/multirank/width_alpha_atlas/rendered --data level-rank-metric/same_theory/multirank/width_alpha_atlas/data --gallery level-rank-metric/same_theory/multirank/width_alpha_atlas/index.html --output level-rank-metric/same_theory/multirank/width_alpha_atlas/reproduced_artifact_checks
.venv/Scripts/python.exe level-rank-metric/same_theory/multirank/width_alpha_atlas/package_atlas.py --kind data --output level-rank-metric/same_theory/multirank/width_alpha_atlas/reproduced_bundles
.venv/Scripts/python.exe level-rank-metric/same_theory/multirank/width_alpha_atlas/package_atlas.py --kind figures --output level-rank-metric/same_theory/multirank/width_alpha_atlas/reproduced_bundles
```

The production gallery is made with `build_gallery.py`, using the two catalogues in `bundles/` and the stable release download base. `package_gallery.py` creates `gallery_and_reproduction.zip`; this opens offline without Python. Running the reproduction scripts requires the matching repository checkout and CPU virtual environment because the scripts reuse the upstream exact coefficient machinery. Python 3.14.3, NumPy 2.4.3, SciPy 1.17.1 and Matplotlib 3.10.8 were used. The required Progress Relay 0.1.0 wheel was installed in this project's environment from the user-specified trusted local path, with adapter extras.

Each command creates one progress session and retains local progress. Actual coefficient, grid, rendering, supporting-figure and one-map reproduction runs confirmed live connection and bounded successful terminal flush. Eleven offline lifecycle tests cover known and unknown totals, worker failure and cancellation. The interrupted preliminary four-worker render is preserved separately; its terminal flush is not claimed. Viewer display remains for the user to confirm.

## Final completion checks

All 6,376 full PNG/PDF exports and 797 map previews passed the independent artifact checks. All 6,511 local gallery links resolve. The gallery contains 797 matched comparisons, six featured comparisons, and 42 supporting figures; an isolated CPU-only Chrome session verified its structure, decoded the featured/supporting previews and filtered examples, and exercised the pair/correlator filters. The rendered pages were visually inspected. The in-app browser helper was unavailable because of a Windows sandbox ACL error; the successful isolated browser check is recorded separately.

See [completion counts](COMPLETION.json), [artifact checks](verification_artifacts/checks.json), [browser checks](browser_verification/results.json), and [environment versions](ENVIRONMENT.json). The manuscript SHA256 remains `88905fdab37128aa4c4dde48e0ea8fed6f21a7dfc730ad7ccbf6577e6333e91b`. Archive CRC checks and SHA256 manifests accompany 37 numerical and 37 figure ZIP parts; the separate gallery ZIP includes the documentation and compact reproduction materials. The upload records compare GitHub's asset digests with local archive hashes.


The non-Cartan navigation update is recorded in [GALLERY_UPDATE.json](GALLERY_UPDATE.json), with [final browser checks](browser_verification_noncartan_v2/results.json). All original arrays and figure manifests are unchanged. The updated link check passed all 6,511 local links; the final navigation adjustment only changes the scroll offset and preserves every embedded preview. Build the current index with `build_gallery.py --release-base https://github.com/benterre/NN-WZW/releases/download/width-alpha-atlas-301-2026-09-22 --gallery-bundle gallery_and_reproduction_noncartan.zip`. Package it with `package_gallery.py --archive-name gallery_and_reproduction_noncartan.zip --output <new-output-directory>`.

## Current and stress derivative extension — 2026-09-22

The same [HTML gallery](index.html#derivative-correlators) now adds 288 matched derivative comparisons, bringing the total to 1,085. Every new A/B panel contains an independently evaluated 301×301 array. All 29 pairs have first- and second-derivative two-point functions of the fixed Cartan current and canonical stress; the 14 original core/control pairs also have the corresponding root-current derivatives. Both original position configurations are included. Derivatives are endpoint Wirtinger derivatives of raw finite-annulus correlators before physical normalization.

The larger pairs now have an exact canonical TT/descendant extension, documented separately; their earlier 797-map bank remains unchanged. Read [the derivative report](derivatives/REPORT.md), [collaborator handoff](derivatives/COLLABORATOR_SUMMARY.md), and [independent array verification](derivatives/verification_arrays/results.json). The earlier Cartan-only scope statements describe the original bank; the new stress coverage does not imply that a complete non-Cartan or higher-point bank was constructed for the larger pairs.
