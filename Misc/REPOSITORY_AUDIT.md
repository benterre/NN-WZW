# Repository audit for arXiv:2611.21503v1

## Branches and publication inputs

| Branch | Inspected revision | Evidence |
| --- | --- | --- |
| `codex/same-theory-wakimoto` | `6fd89fe92731acbfbca6f8d527b82ac55f4f4fd1` | Original Section 5 and Appendix E campaigns. Parent `115a999` contains the calibration and sampling drivers. |
| `main` | `16542bc83c8df88db3ba0ebc66d37f3561cce3d3` | Earlier multirank derivative gallery and numerical methods. |
| `integration/pre-discovery-levelrank-verifiers` | `cbf98f4a2f50329903e19b8ce0662120d00e0279` | Exact affine sewing and the earlier compression protocol, frozen on 17 September 2026. |

The three local Phase 1/2 branches and local `main` resolve within this history. The working tree was audited separately because it contains uncommitted calculations. The recovered archive was moved whole into Section 5. After that move, its four original manifests and the recovery manifest verified 9,716 and 33 entries, respectively. All 9,752 files imported at `6fd89fe` match the original Git blobs and are visible at their new paths. Twenty-two PDFs for Figures 1–7 were verified against the arXiv figure assets before the generated Section 4 exports were removed. [arXiv v1 source](https://arxiv.org/src/2611.21503v1)

## Scientific reproduction

| Published result | CPU replay |
| --- | --- |
| §2.1 and Appendix A | Nine sign and contraction checks passed. The independent angular moment validator matched the scalar integrations within 1.47e-11 relative. The production compiler uses the Appendix A recursion and the shared, asymmetric ghost law. |
| §3 and Appendix F | All five independent sewing and monodromy verdicts and twenty affine, CAR and KZ checks passed. The comparison uses rank, singular values and horizontality to handle the arbitrary SVD basis. The other two test cases passed with original integration-branch fixtures in a separate directory. All 252 recorded upstream SHA-256 checks matched the Git blobs. |
| Table 1 | All 64 pairs, three Gaussian damping rows and the all-alpha invariance check were recomputed. Every displayed number matches. |
| Figure 1 | All three 301 × 301 grids and six panels were regenerated from 64 pairs. The publication displays the restricted range −1.5 to 1.5. The rendered panels match approximately 99.1% of pixels at the audit resolution. |
| Figure 2 and Tables 8–12 | All 510 independent zero-start fits were rerun. The 3,060 RMS endpoints and 1,530 ratios agree with the saved results within a scaled difference of `1.05e-10`. |
| Figure 3, left | The means, bias RMS, uncertainty RMS and total RMSE agree exactly across all 1,530 records. The regenerated figure uses all 255 widths. |
| Figure 3, right, and Table 13 | All 18 fresh single-thread timing workers completed. The numerical outputs and gate outcomes agree within a scaled difference of `6.44e-13`. The fresh median C/W ranges are 10.08–10.52 for the full calculation, 47.25–49.50 with changing parameters and 1.10–1.36 with fixed parameters. Both Figure 3 panels were regenerated. |
| Figure 5 | Fresh quadrature covered all 64 position triples, 91 exponents and 301 widths for each of six panels. After restoring the historical R1 arithmetic reduction order, all six numerical grids agree within `3.4e-11` relative. Every panel recovered the published counts of masked cells and resolved minima. The six PDFs were regenerated. |
| Figure 6 | Panel (a) reuses the R1 comparison from Figure 1. Panels (b,c) were rerun at all 91 exponents and 301 widths on the original 64 pairs. The shared scales match, and endpoint minimum errors differ by at most `8.3e-11` relative. |
| Table 7 | Fresh R3 search and reserved-bank validation recovered the published sharing parameters and errors at `L=4096`. The study retains the 64-pair selection bank and the 16 independent validation pairs. |
| Table 2 and Table 14 | All 105 saved compression cases passed the independent Gram, frame and score replay in the archived invariant coordinates. The scores were also recomputed directly from the saved prediction arrays. Fresh optimization sealed all 75 fits and ran 4,800 gradient evaluations. Every displayed value matches and the two passing compression conditions are unchanged. |
| Table 3 | The independent calculation recovered the 27 and 125 labels and the transpose correspondence. All 300 saved jobs and 4,500 checkpoints passed the replay. Fresh fitting sealed all 300 jobs and 4,500 states with the original label isolation. Eleven of twelve displayed values agree. The three-orbit Blind MAE changes from 0.6640 to 0.6643. The two transfer gates give the same verdicts as the original study. |
| Table 4 and Figure 7 | The grade-two to grade-four precision cell and all 40 grade-three regulator and width cells were recomputed. Table 4 differs by less than `8e-15` absolute. The original plotter regenerated the regulator ladder. |
| Table 5 and Figure 4 | All 200 no-refit cells and the ten supplementary grade-four cells were reevaluated. The reported values differ by less than `8e-15` absolute. The original plotter regenerated the grade and family comparisons. |
| Table 6 | The verifier recovered the saved results from 40 model states and re-integrated all 34 pure charged designs. Two fresh runs in the Windows CPU environment gave the same summaries and passed all 20 cases. Four source fits selected different validation checkpoints, and the means for A→B without and with noise and B→A without and with noise were `1.35, 2.67, 2.48, 3.54%`. The published means are `1.35, 2.65, 2.49, 3.46%`. |

The Section 5 charged-response verifier passed its public KZ, physical determinant, grade-three CAR, selected-prediction and original TeX patch checks. The largest absolute CAR rebuild discrepancy after basis alignment was `5.33e-15`. The v1 PDF layout is preserved in the [figure crosswalk](../05-finite-resource-geometry-compression-and-transfer/paper_numerical_archive/2026-11-04/published_figures/).

## Section 4 layout

| Previous folder | Disposition |
| --- | --- |
| `cleanup-20261022-v1` and `finite-width-figure-export-20261028-v1` | Deleted. The drivers use the frozen position checksums, damping values, heatmap axes and the Figure 6 color scales carried forward as inputs. |
| `finite-width-higher-correlators-20261028-v1` | Local history. The active Figure 5 compiler, renderer and historical R1 reduction order are in `stress/`. |
| `width-alpha-analysis`, `level-rank-metric` and `current-direct-coset-20261022-v1` | The shared numerical engine, exact readouts and current-gain methods are in `methods/`. The exploratory sweeps and atlas are in local history. |
| `section4-coset-mechanism-20261023-v1` | The stress-decomposition driver and comparison protocols are in `stress/`. |
| `section4-local-calibration-20261023-v1` and `section4-calibration-loggrid-20261106-v1` | Consolidated in `calibration/`, with the published fits and support code. |
| `section4-calibration-reporting-audit-20261030-v1` | Local history. It reconciled an earlier calibration layout. |
| `sharing-choices-20261031-v1` and `sampling-timing-alpha0-20261109-v1` | Replay drivers and compact references are in `parameter-sharing/` and `sampling-and-timing/`. |
| Previous replay directories and bytecode | Local history. |

The previous Section 4 tree, except the two deleted folders, is under the ignored local path `tmp/section4-history/`. The folder disposition and source mapping are in `tmp/section4-layout-directory-disposition.csv` and `tmp/section4-layout-copy-map.csv`. Sections 2 and 3 each have a single parent README and their original source files are now at section level.

The reorganized paths passed 9 sign-audit, 20 affine-sewing and 69 Section 4 regression tests. All five sewing verdicts matched. A new full Table 1 run differed from the prior CPU replay by at most 2.97e-12 in damping and 9.36e-12 in relative RMS. The cleaned Figure 5 smoke reproduced all six prior numerical grids and masks exactly. Figures 1 and 6 rendered their six- and four-panel smoke outputs.

## Local files

The audit inventory and move ledger are under the ignored local path `tmp/cleanup-audit/`. The initial inventory contained 13,777 files. Generated bytecode, the pytest cache, 100 TeX build files with matching sources and an empty smoke directory were removed. Original release manifests, source snapshots, compact results and checkpoints with unresolved dependencies were retained. Every preexisting tracked file moved by this cleanup remains visible at its new path. Local-only raw arrays, progress histories and caches are covered by targeted ignore rules.

The [direct-action program](direct-action-wzw/) retains its estimator, benchmark conditions and research state. The [older Wakimoto machine](legacy-wakimoto-and-duality/) retains the historical feature law and outputs. The paper's finite-width calculations use the compiled moments and radial quadrature.

The prospective Git contents passed small Table 1, Figure 1 and Figure 6 runs without the original grids or compiled caches. The charged-response wrapper also completed a saved full replay.
