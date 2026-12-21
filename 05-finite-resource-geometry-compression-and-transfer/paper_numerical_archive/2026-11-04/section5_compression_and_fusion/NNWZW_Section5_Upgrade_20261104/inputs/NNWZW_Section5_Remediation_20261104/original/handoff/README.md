# NNWZW Section 5 remediation handoff
Prepared 4 November 2026.

## Use
Unpack this directory in the existing Section 5 experimental workspace.
Read `SECTION5_REMEDIATION_PROMPT.txt` as the task instruction. Supply that
file to the code session that developed the compression and transfer experiments.

The bundle contains the manuscript and reviewer record, **not** the experimental
repository, datasets, checkpoints, splits or original run logs. The receiving
session must recover those from its actual workspace and records. No access to
them is implied by this handoff.

## Contents
- `SECTION5_REMEDIATION_PROMPT.txt`: complete execution/remediation instruction.
- `CANONICAL_DRAFT_20261104.tex`: byte-identical copy of the user's
  `Pasted text(20261104-082256).txt`; the editorial baseline.
- `SECTION5_BASELINE.tex`: original lines 1488–1706, unchanged, for convenience.
  This is a fragment, not a standalone TeX document.
- `NNWZW_Full_Manuscript_Audit_20261104.md`: the preceding complete audit.
  Findings outside Section 5 and its dependent claims are context, not additional
  execution scope for this session.
- `Verification_Record.json`: the preceding reviewer's bounded verification record.
  It is not an independent certification of the experimental code or splits.
- `SHA256SUMS`: file hashes, excluding this manifest itself.

## Baseline identity
Canonical manuscript SHA256:
`2b5e542c2e650aa00b748e60a80e7fa8b0a897dad09501ce2094ec0c4bfd7219`

Source length: 2959 lines.
Audit report SHA256:
`53f6401ff38b1dfd1c6e05441efa75174e62a68e25e0d784db0e0d59d5ea7167`

## Finding-to-task crosswalk
| Review item | Prompt section | Required disposition |
|---|---:|---|
| A6: feature Casimir/index convention | 3 | Check the executed inputs; document the convention without silently rescaling them. |
| B1: ordered splits versus symmetric inputs | 4–5 | Inspect saved partitions; separate original results from any grouped-split correction. |
| B2: source/target splits and checkpoint selection | 2, 4–5 | Recover exact masks, teacher access and model-selection labels. |
| B3: nonsymmetric fusion target | 3, 5 | Verify the mismatch; keep the original target and any alternative experiment distinct. |
| B4: eligibility and uncertainty | 6 | Recover chronology and thresholds; correct paired uncertainty and equivalence language. |
| B5: scoring-mask mismatch in constant baselines | 6 | Recompute on identical masks; distinguish permitted baselines from oracle floors. |
| B6: alignment queries and random identification | 7 | Reproduce exact enumeration and specify query information/budgets. |
| B7: compression reproducibility | 8 | Recover the actual modes, observables, algorithms, proxy and evaluation protocol. |
| B8: projector norms and gap scores | 8, 10 | Identify the recorded norm; recompute unrounded scores and harmonize notation. |
| B9: grading-shell scan | 9 | Define the action, directions and curvature test; preserve the supported scope. |
| B10–B11: narrative and terminology | 10 | Group the two experiments and make only justified local edits. |
| A12: commutator versus affine central term | 8, 10 | Treat the central-term diagnostic separately; align the Discussion. |
| C4 and dependent overview claims | 10 | Use defined orbit terminology and propagate verified claim changes. |
| E6/E7, Section 5 | 10 | Remove the duplicate table label, define D/N_max and repair local notation/grammar. |

## Scope and execution
The receiving code session is asked to execute evidence recovery, checks,
necessary rescoring, and minimal repairs. One conditional grouped-split
correction is specified, subject to existing local resource limits. No broader
experiment campaign or architecture search is authorized by this prompt.

All benchmark values in the prompt are reported manuscript values for locating
and reconciling records; they are not required outcomes. Missing evidence,
negative results and unsupported claims must remain visible.

## Package checks performed here
The canonical source hash matches the prior verification record. The Section 5
fragment was extracted from the stated line range. All bundle member hashes
were generated and checked. No Section 5 training, model evaluation, numerical
campaign, or full manuscript compilation was performed to create this handoff.
