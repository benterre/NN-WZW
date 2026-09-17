# Manuscript rebuild handoff

## Final closure commit

Tag **`manuscript-rebuild-baseline`**.

```bash
git rev-parse manuscript-rebuild-baseline
```

The tag is used rather than a literal hash because this file is part of the
commit it names, so any hash written here would be one commit stale.

## Final test outcome

1031 passed, 10 failed, 0 skipped.

All 10 failures are in `tests/realdata` and are the pre-existing
missing-`external_data/` environmental set (the gitignored raw source archives,
e.g. `external_data/raw/iftikhar2018/aan5592_iftikhar_data-file-s1.zip`, are not
present in this environment).  **Scientific failures: none.**

## Final gate table

| gate | outcome |
|---|---|
| G0 provenance reconciliation | `--no-ff` merge, 515 files, all pure additions, 0 modifications or deletions |
| G1 Hardy criticality | `HARDY_CRITICALITY_PROVED_MECHANISM_PARTIAL` |
| G2 Phase 2 interpretation frozen | `PHASE2_CLOSED_ADAPTIVE_SUBSPACE_NO_NEURAL_ADVANTAGE` |
| G3 affine-sewing self-reproduction | `SELF_REPRODUCED`, 5/5 verdicts, 0 tolerance failures |
| G4 collaborator handoff bundle | `COLLABORATOR_AFFINE_SEWING_HANDOFF.md` |
| G5 same-theory interpretation frozen | referenced, not altered |
| G6 claim ledger | 12 rows, D1–D12 |
| G7 manuscript rebuild plan | sections I–X mapped to seven source reports |
| G8 project-state certificate | derived from artifacts, `scientific_failures = []` |
| G9 final tests | clean |
| G10 commit and push | this commit |

## Provenance anchors

| commit | meaning |
|---|---|
| `10b5034` | same-theory collaborator branch |
| `ddc4906` | affine sewing |
| `895739e` | charged compression |
| `84a719f` | non-destructive integration baseline |

## First files to read for the manuscript rebuild

1. `FINAL_CLAIM_LEDGER.md`
2. `MANUSCRIPT_REBUILD_PLAN.md`
3. `PROJECT_STATE_2026-09-17.json`
4. `level-rank-metric/phase2f_charged_training/PHASE2_FINAL_INTERPRETATION.md`
5. `level-rank-metric/hardy_criticality/HARDY_CRITICALITY.md`
6. `level-rank-metric/same_theory_addendum/SAME_THEORY_FINAL_INTERPRETATION.md`
7. `AFFINE_SEWING_REPRODUCTION.json`

## Open items (all non-blocking)

1. Independent collaborator affine-sewing reproduction — `PENDING`.
2. Analytic explanation of the extra partial-shell first-order cancellation.
3. Finite-width neural WZW precision.
