# Original numerical campaigns recovered on December 21, 2026

The final numerical archive **was present locally outside the Git repository**.
The two primary source ZIPs imported here contain the original frozen executions,
drivers, inputs, seeds, checkpoints and result records. Their original archive
hashes, extraction verification and release-manifest counts are recorded in
[ORIGINAL_RELEASES.json](ORIGINAL_RELEASES.json). Imported files retain their
original bytes. No new training was performed during this recovery.
The earlier small capstone release is included as an original helper dependency
of the physical grade-convergence generator.

## Where to look

| Published item | Original campaign | Evidence root |
| --- | --- | --- |
| Table 2; Appendix E compression protocol | S5-C2 | `section5_compression_and_fusion/NNWZW_Section5_Upgrade_20261104/` |
| Table 3; Appendix E fusion protocol | S5-T2 | same upgrade release |
| Table 14, physical errors against KZ | S5-C2 | same upgrade release |
| Table 4, physical grade refinement | Crown | `charged_response/section5_crown_20261104/continuum/` |
| Table 5, transfer without refitting | Crown | `charged_response/section5_crown_20261104/learning/` |
| Table 6, nonlinear pure charged preparations | Crown | `charged_response/section5_crown_20261104/learning/pure/` |
| Figures 4 and 7 | Crown figure generator | `charged_response/section5_crown_20261104/figures/`; `published_figures/` |

Numbering above follows the locally recovered November 16 arXiv source, whose
hash is supplied with the crosswalk. Numbers differ from the November 4 full
manuscript draft. Stable LaTeX labels and the actual numerical values are used
to disambiguate the experiments; see
[the compression/fusion crosswalk](recovery_audit/COMPRESSION_FUSION_LINEAGE.txt)
and [source identity](published_source/SOURCE_IDENTITY.json).
The [charged-response crosswalk](recovery_audit/charged_response/CROWN_LINEAGE.json)
identifies the original input arrays, selected states, seeds and drivers for
Figures 4/7 and Tables 4–6. Its companion recorded-value check matches their
printed precision. The exact later source ZIP and figure PDFs are included.
All 47 displayed metric cells in Tables 2, 3 and 14 match the locally preserved
November 16 arXiv and December 17 PRD sources. The included independent NumPy
check also reproduces all 105 saved compression cases, including their physical
errors, with a maximum stored-metric difference of about 3.6e-15.

## The compression discrepancy is resolved

The historical branch's Phase 2f results belong to an earlier protocol. The
revised S5-C2 results in this archive are:

| SU(2)3 condition | Earlier held-out Hardy error | Final S5-C2 Hardy RRMS | Published rounding |
| --- | ---: | ---: | ---: |
| (6,6) | 0.15426461263552038 | 0.04579181621998 | 0.0458 |
| (8,6) | 0.6880699331932404 | 0.5792329094391787 | 0.5792 |
| (10,6) | 0.5114255985041182 | 0.3871485737441149 | 0.3871 |

These values come from the original `UNROUNDED_TABLES.csv`, with the prediction
and target arrays in `scoring/compression/<condition>/`. They were not inferred
from the paper or from figure pixels. The reference quotient and regularized
inverse belong to the revised experiment. Retain both protocols when discussing
their different numerical outcomes.

## Verify before replaying

Run `python verify_recovery.py` from this directory. The standard-library check
verifies the four original top-level SHA256SUMS manifests (8,873 + 188 + 536
primary entries and 119 helper entries), plus the added recovery files.
NumPy is needed only for the optional
saved-array metric verification:

```sh
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  python recovery_audit/verify_saved_compression_arrays.py
```

This additional checker reads the frozen arrays and prints its results. It
does not import production runners, construct replacement targets, train or
write inside the release. Its archived results are in
`recovery_audit/VERIFIED_RECOVERY_METRICS.json`.

The original releases preserve historical working copies and stage snapshots.
Their embedded old manifests describe earlier states; the authoritative import
checks are the four **top-level release manifests**, which cover those nested
files as historical artifacts. Do not recursively execute every old verifier.

Use disposable working copies for replay: some original drivers write derived
scores and reports even when they perform no training. The upgrade release's
`START_HERE.md` explains `src/replay.py compression`, `src/replay.py transfer`
and the full zero-training replay suite. The crown's `START_HERE.txt` explains
`verify_release.py` and its preserved sibling
`charged_response/section5_finite_neural_20261104`. Keep that sibling in place.
Original environment and numerical tolerances are documented in each release.

The original Figure-A grade-convergence driver additionally imports
`section5_capstone_20261104/design_probe/paired_covector.py`. Its original
119-entry capstone release is preserved as a third sibling. For that specific
driver, supply `../section5_finite_neural_20261104/inputs/vendor` in `PYTHONPATH`
while working from a disposable copy of the crown directory; that supplies
the archived `nnwzw` backend without requiring the historical Jupyter path.
The plotting script `figures/make_crown_figure.py` itself reads frozen JSON.

The archived campaign outcomes and limitations remain in their original reports.
Recovering the execution records does not change a failed transfer gate, remove
the affine Ward/sewing input, establish neural superiority or constitute an
independent collaborator reproduction. The separate legacy heatmap raw-grid
and TTT-seed archival question is outside this Section 5 recovery.
