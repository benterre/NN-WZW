# Level-rank architecture metrics: reports and reproducible results

## Same observable theory: direct versus actual parent Wakimoto

Read the [focused same-theory report](same_theory/REPORT.md), [collaborator handoff](same_theory/COLLABORATOR_SUMMARY.md) and [CPU reproduction commands](same_theory/REPRODUCING.md). The direct SU(2) level-three construction and the physical commutant of a fully implemented SU(6) level-one Wakimoto parent agree on current/stress data and grade-four null reduction. Their covariance approximation families have different accessible responses. After an executed cutoff repair, both meet the declared physical checks, and the tested direct implementation is cheaper. Finite-width sampling remains noisy; newer charged sewing awaits its source. Earlier reports and failures are preserved.

## Phase 2c: physical training and higher current measurements

Read the [comprehensive Phase 2c report](phase2c/REPORT.md), [collaborator handoff](phase2c/COLLABORATOR_SUMMARY.md), and [labelled working note](phase2c/WORKING_NOTE.pdf). Fresh-seed geometry-assisted O9 fitting succeeds in all 48 comparisons for a defined neutral CAR task; ordinary parameter training and the earlier charged block remain distinct. Actual positive neural-prior measurements reveal shared-initialization fourth-cumulant terms and a small learned fourth-feature benefit. All failed pilots, independent tests and reproducible results are preserved.

## Phase 2b: target directions and transported predictors

The follow-up to the collaborator's Tests One and Three is complete. Read the [Phase 2b report](phase2b/REPORT.md) and [collaborator summary](phase2b/COLLABORATOR_SUMMARY.md). It distinguishes the automatic four-output rank ceiling from physical coefficient geometry, tests all frozen held-out intervals, and provides an equation-informed repair with explicit limits. All 45 regression and independent mathematical checks pass. Original Phase 1 and AG6 results remain preserved below.


This directory contains the complete Phase 1 metric study and the subsequent AG6 consistency review. Read the AG6 review alongside the earlier report: it corrects several interpretations of the collaborator's finite current construction.

## Reports

- [Phase 1 literature and feasibility report](PHASE1_REPORT.md): 24 metric families, 36 references, derivations, limitations, and four numerical demonstrations.
- [Original collaborator report](Level-Rank%20Architecture%20Geometry%20and%20ML%20Diagnostics.md), preserved as supplied.
- [AG6 comprehensive review](ag6_review/REPORT.md): current cumulants, covariance and tangent consistency, representation dependence, and auxiliary learning experiments.
- [AG6 collaborator summary](ag6_review/COLLABORATOR_SUMMARY.md): a self-contained handoff describing the results and corrections.
- [Three-page AG6 working note](ag6_review/working_note.pdf) and [LaTeX source](ag6_review/working_note.tex).

## Phase 1 computations

The [experiment source](metric_demonstrations.py), [frozen protocol](phase1_protocol.json), and [six mathematical tests](test_metric_demonstrations.py) accompany all three saved runs:

| Run | Results and source snapshots | Figures and numerical arrays |
|---|---|---|
| Main experiment | [main_v1](results/main_v1) | Equal-spectrum kernels, higher-moment control, orbit-kernel repair, and finite-width learning |
| First small verification | [smoke_v1](results/smoke_v1) | All four demonstrations |
| Second small verification | [smoke_v2](results/smoke_v2) | All four demonstrations |

Each run includes PNG/PDF figures, compressed numerical arrays, configuration, source snapshot, and a numerical summary. [Provenance](provenance) contains the collaborator source excerpts and hashes used in the review. [Phase 1 state](PHASE1_STATE.json) and [document checks](DOCUMENT_CHECKS.json) preserve the original completion record.

## AG6 computations

[AG6 review files](ag6_review) contain independent derivations, frozen protocols, exact characteristic functions, fresh block estimates, polynomial learning controls, the single-cubic regression follow-up, figures, tests, and evidence manifests. The [original input archive](NN-WZW-integration-pre-discovery-levelrank-verifiers.zip) is included. The review runner extracts and hash-checks that archive; generated extraction directories are intentionally not duplicated in Git.

## Reproduction

Detailed CPU commands are in the reproduction sections of the two reports. The shared Phase 1 progress dependency [direct_wzw_progress.py](../direct_wzw_progress.py), its [live smoke command](../direct_wzw_progress_smoke.py), [offline tests](../test_direct_wzw_progress.py), and [dependency specification](../requirements-progress.txt) are published at the repository root because the experiment imports them from there.

Progress Relay is installed from the trusted local wheel described in the reports; the wheel and private credentials are not included. Configure the existing relay environment variables privately when reproducing monitored runs. Offline mathematical and lifecycle tests do not require a live relay connection.

All saved evidence retains its original bytes through scoped Git attributes, so recorded hashes survive checkout on different platforms. [Publication checks](PUBLICATION_CHECKS.json) record the files added in the complete-results publication and verification of their stored hashes.

The studies establish metric properties and results for explicitly defined finite constructions. They do not establish positive-level continuum WZW neural-network equivalence, physical level-rank compression, or general training equivalence.
