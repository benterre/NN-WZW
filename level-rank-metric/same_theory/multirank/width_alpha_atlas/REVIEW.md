# Independent verification of the width/alpha atlas

The numerical atlas passes independent checks of its exact source recipes, observable conventions, all dense coefficient arrays, and all 797 saved maps. The check recomputes 3,838,352 selected complex-error pixels, using every inverse-width power, and checks every saved minimum, near-optimal mask, numerical-status array, and source hash. The completed figure and gallery catalogue also passes strict independent verification: 6,376 PNG/PDF files, 797 rendered previews, 6,511 local gallery links, and all 845 embedded previews were checked. The six featured previews are duplicates, leaving 839 unique embedded images. Evidence is in [verification_artifacts/checks.json](verification_artifacts/checks.json) and [embedded_previews.json](verification_artifacts/embedded_previews.json).

## What is available

The fourteen core/control pairs support 179 component identities across seven families: two, three, and four currents, connected four currents, one stress and one current, two stresses, and one stress with two currents. The fifteen extension pairs support 126 Cartan component identities across the four current families. Each component has two position configurations, giving 610 individual-correlator maps. There are another 158 sector maps and 29 equal-sector-weight aggregate maps, for 797 matched A/B datasets.

The extensions remain Cartan-sector only. An unavailable root or stress component is not replaced by a zero. The selected Cartan three-current component is an exact zero in every pair, so its zero maps are retained and labelled. The tested stress–Cartan component has nonzero finite-width corrections.

All 301 alpha nodes are genuinely evaluated and distinct, spanning [-2,2] and including zero. All 301 widths are distinct integers, spanning 1 through 262144 and containing every power of two in that interval. Every map has shape 301 by 301. These are deterministic finite-network expectations evaluated from exact coefficient formulas, not ensembles of simulated networks at each width.

## Component and normalization dictionary

Write $E_{ij}$ for the matrix unit with a one in row $i$, column $j$, using indices beginning at zero. The simple Cartan generators are $H_i=(E_{ii}-E_{i+1,i+1})/2$ for $i=0,\ldots,N-2$. For $N>2$, the additional generator $H_{N-1}$ has diagonal entries $(N-1-2i)/2$. The physical current associated with a generator $t$ is the trace of $t$ times the matrix current. Consequently the label $E_{ij}$ corresponds to the matrix-current entry with reversed indices, $J_{ji}$.

Every current insertion is divided by $\sqrt{2\operatorname{tr}(tt^\dagger)}$. The simple Cartan divisor is one; the matrix-unit divisor is $\sqrt2$; the dense Cartan divisor is $\sqrt{N(N^2-1)/6}$. There is no representation-dependent whitening or division by a possibly zero expectation.

The component definitions reconstructed independently from the source are:

| Source component | Insertions |
|---|---|
| `HH_i` | $H_i,H_i$ |
| `HHH` | $H_0,H_{\min(1,l)},H_l$ |
| `HHHH`, `connected_HHHH` | $H_0,H_0,H_l,H_l$ |
| `mixed_HH` | $H_0,H_l$ |
| `EF` | $E_{01},E_{10}$ |
| `HEF` | $H_0,E_{01},E_{10}$ |
| `EFEF` | $E_{01},E_{10},E_{01},E_{10}$ |
| `root_cycle` | $E_{01},E_{12},E_{20}$, when available |
| `TT`, `TH`, `TEF` | $T,T$; $T,H_0$; $T,E_{01},E_{10}$ |

Here $l$ is the index of the last saved Cartan generator. The suffixes on source keys count the ordered pattern list; the complete mapping, including actual rational diagonal vectors, is saved in [verification_source/checks.json](verification_source/checks.json). For example, the dense generator is `H2` at rank three, while the connected source key is `connected_HHHH_5`.

Individual maps use the magnitude of the full complex engineering-scaled bias. Sector maps average squared magnitudes over their positions and components and divide by two for the realified RMS. The aggregate averages the sector RMS squares with equal sector weights. It is not a flat average over all components and is not a complete color-tensor metric. Both direct and parent panels use the same declared metric.

## Exact physical and finite-width checks

Every saved connected fourth recipe was reconstructed by subtracting the three products of finite-width two-current recipes from its finite-width fourth moment. This verifies that repeated-feature contributions in the lower moments remain present. The reference is subsequently the connected Gaussian-elementary expectation at the same finite regulator, rather than a Gaussian law for the composite currents.

All Cartan two-current first corrections obey the exact parent/direct factor $k^2$ as rational recipes. Both identity controls have bitwise-identical A/B coefficients and error maps. The finite-annulus law remains $p_{\rm IR}=0.03$, $p_{\rm UV}=24$, momentum damping $\epsilon_p=0.3$, and reference momentum $p_0=1$, with independent scalar and ghost frequency pools and baseline coset stress.

The original $SU(2)_3$ comparison has a different current basis and a larger bank. In the overlapping components, this atlas's $H_0$ is the negative of its Cartesian current with index two. Therefore `HH_0`, `HHHH`, and `TT` coincide exactly with the original `(2,2)`, `(2,2,2,2)`, and `(T,T)` recipes; `TH` is the negative of `(T,2)` and has the same magnitude. These four statements were checked as exact recipe identities for A and B. They do not identify the full aggregate metrics: the old bank has different components and four configurations, while this atlas has two configurations and sector-balanced weights.

## Numerical accuracy and zero handling

All dense coefficients are finite. The independently checked error indicator is the larger of the 24-versus-32-point and 32-versus-40-point half-interval discrepancies, plus a coefficient-term rounding allowance. Numerical refinement is an empirical integration diagnostic, not an outward-rounded bound. Sixteen old alpha nodes coincide with the new grid. Their maximum difference divided by one plus the absolute coefficient-term sum is $2.641\times10^{-13}$.

Selected-pixel checking uses an independently assembled polynomial sum and engineering scale. On this Windows interpreter, NumPy's `longdouble` has 53 significant binary bits, so this check is not described as extended-precision integration. The separate [60-digit checks](precision_checks/results.json) independently integrate delicate coefficients with finite endpoints and exact rational recipe weights. All five selected checks, including the negative-alpha endpoint and a connected fourth coefficient, fall within the saved numerical indicators. The largest relative-or-unit discrepancy is approximately $1.153\times10^{-13}$.

Structural zero masks come from the absence of all positive inverse-width degrees in exact recipes. No magnitude threshold creates an exact zero. Values at or below a numerical indicator remain separately classified. The 5% near-optimal sets use the saved error itself plus numerical indicators at the candidate and selected minimum. Flat or exact-zero cases have no preferred alpha. All minima are restricted to the declared evaluated domain.

## Figures, tests, and commands

Independent visual inspection of the $SU(4)_3$ stress comparison and the $SU(2)_1$ exact-zero Cartan three-current comparison confirmed readable logarithmic integer-width axes, alpha orientation, legends, shared scales, captions, contours, and zero masks. The PDF scientific heatmap cells are vector polygons. A representative PDF contains a 25 by 548 pixel colorbar bitmap; it is not correct to describe every PDF element as vector-only. This colorbar does not replace the heatmap by a raster image.

Eight independent offline tests passed, covering genuine grids, rejected duplicate widths, exact rational polynomial evaluation, imaginary bias, real cancellation, exact-zero and unresolved-minimum distinctions, and generator norms. The actual source, coefficient, full-map, artifact-smoke, supporting-gallery, and final complete-artifact commands verified live relay connection and bounded flush. Viewer display was not claimed. Verification is CPU only.

```powershell
.venv/Scripts/python.exe -m pytest level-rank-metric/same_theory/multirank/width_alpha_atlas/test_verification.py -q
.venv/Scripts/python.exe level-rank-metric/same_theory/multirank/width_alpha_atlas/verify_atlas.py --coefficients level-rank-metric/same_theory/multirank/width_alpha_atlas/coefficients --data level-rank-metric/same_theory/multirank/width_alpha_atlas/data --output level-rank-metric/same_theory/multirank/width_alpha_atlas/new_array_verification
.venv/Scripts/python.exe level-rank-metric/same_theory/multirank/width_alpha_atlas/verify_artifacts.py --rendered level-rank-metric/same_theory/multirank/width_alpha_atlas/rendered --data level-rank-metric/same_theory/multirank/width_alpha_atlas/data --output level-rank-metric/same_theory/multirank/width_alpha_atlas/new_artifact_verification
```

The gallery additionally embeds all 42 supporting comparisons outside the 797-map pair groups, with PNG/PDF links and a stable gallery-and-reproduction download. Independent source review repaired the browser check to wait for the actual gallery URL and completed DOM, reject image-decoding errors, and verify the six featured plus 42 supporting previews. The shared `direct_wzw_progress.py` wrapper and `requirements-progress.txt` are tracked and unchanged. The numerical packages are listed in the repository requirements; the browser check additionally uses its installed Chrome/Edge in an isolated profile with the GPU disabled. The guide-supplied Progress Relay wheel remains a machine-local prerequisite rather than an invented public package.

Verification output folders must be new. The artifact command requires the full figure catalogue to be complete; `--limit 1` is explicitly only a smoke test. Add `--gallery` followed by the final HTML path to check all its local image and download links.
