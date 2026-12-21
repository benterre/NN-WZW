# `level_rank_gauge_transfer_confirmation_v1`

The final learning experiment for the manuscript. A fixed small MLP replaces the
ridge student of `5d025dc` on the two pairs that passed the frozen source-
learnability gate, under the same gauge-randomized semantic alignment. Nothing
here is a new conceptual claim; this is robustness only.

All four predeclared hypotheses pass on both pairs, and the verdict is
**PROMOTE_GAUGE_RANDOMIZED_LEARNING_RESULT**. Per the stopping rule, no further
architecture or model sweep will be run.

## A. Frozen quantities, reconfirmed

| pair | Q | m* | classes | \|Aut\| | Θ | Θ covariance failures | exact transport MAE at m = 0 |
|---|---|---|---|---|---|---|---|
| SU(5)₂ → SU(2)₅ | **3** | **2** | 6 | 1 | (0,1,2) | **0** / 36 gauges | **0.000** |
| SU(4)₃ → SU(3)₄ | **5** | **3** | 60 | 2 | (0,1,3,2,4) | **0** / 20 gauges | **0.000** |

`Θ^σ = σ_R Θ σ_L⁻¹` is verified as a formula *and* as an intertwiner of the
relabelled tensors, separately, on every gauge. Atlas invariants match
`level_rank_alignment_atlas_v1` exactly; the gauge-invariance certificates from
`5d025dc` are carried through and re-checked. Artifact hashes are pinned in
`frozen_interface.json` and re-verified by the test suite.

## B. Model

The mission's sketch (encoder → 16, head → 24) differs from the architecture the
prior MLP gate actually used, and the mission permits taking the frozen one in
that case. So: **local primary encoder → 24, symmetric triple polynomial map,
head → 32 → scalar**, Adam, 500 epochs, lr 0.02 — every constant imported from
`run_level_rank_triple_learning_v1`, none chosen here. `full_local` only. No
learned adapter. **No hyperparameter search of any kind.**

The one addition the mission requires is model selection, and it never sees a
target label: parameters are checkpointed every 25 epochs on a held-out 30% of
semantic units, scored against the *same labels the model is trained on* —
exact SOURCE labels for the teacher, transported pseudo-labels for the student.

The symmetric construction is confirmed empirically, not assumed: the
permutation-symmetry residual is **< 2.6 × 10⁻¹⁷** for every method on both pairs.

## C. Repetitions

Declared before training and printed at the head of the run log: 5 split seeds
× 5 initialization seeds; **36 gauges** for `Q = 3` (the entire gauge group) and
**20** for `Q = 5`, taken as the first 20 of the frozen `5d025dc` ensemble so no
new gauge distribution was introduced. That is 900 and 500 paired cells per
method. The canonical labelling is never forced into the ensemble.

## D–E. Results

Evaluation is on the semantic units **excluding the calibration triples** — 25 of
27 and 122 of 125 — the same eval set for every method within a gauge.

### SU(5)₂ → SU(2)₅ (constant baseline 0.4815)

| method | target MAE | RMSE | exact-rounded acc | support acc | pseudo MAE | rep. variance | target obs | identified |
|---|---|---|---|---|---|---|---|---|
| **CERTIFIED** | **0.2641 ± 0.0068** | 0.3514 | 0.8216 | 0.8216 | 0.2537 | 1.1e-3 | **0** | **1.00** |
| **GREEDY_MSTAR** | **0.2641 ± 0.0068** | 0.3514 | 0.8216 | 0.8216 | 0.2537 | 1.1e-3 | **2** | **1.00** |
| BLIND_IDENTITY | 0.4345 ± 0.0091 | 0.5266 | 0.5853 | 0.5853 | 0.4319 | 2.6e-3 | 0 | 0.17 |
| WRONG_RANDOM | 0.4952 ± 0.0062 | 0.5892 | 0.4951 | 0.4951 | 0.4970 | 2.9e-3 | 0 | 0.00 |

### SU(4)₃ → SU(3)₄ (constant baseline 0.4320)

| method | target MAE | RMSE | exact-rounded acc | support acc | pseudo MAE | rep. variance | target obs | identified |
|---|---|---|---|---|---|---|---|---|
| **CERTIFIED** | **0.3422 ± 0.0057** | 0.4013 | 0.7679 | 0.7679 | 0.3233 | 1.0e-3 | **0** | **1.00** |
| **GREEDY_MSTAR** | **0.3444 ± 0.0059** | 0.4029 | 0.7626 | 0.7626 | 0.3233 | 1.0e-3 | **3** | **1.00** |
| BLIND_IDENTITY | 0.4816 ± 0.0063 | 0.5343 | 0.5518 | 0.5519 | 0.4863 | 4.4e-3 | 0 | 0.00 |
| WRONG_RANDOM | 0.4852 ± 0.0057 | 0.5390 | 0.5490 | 0.5490 | 0.4858 | 4.1e-3 | 0 | 0.00 |

Certified transport beats the constant baseline by 0.217 and 0.090; every
gauge-blind or wrong alignment is at or worse than it.

## F. Predeclared hypotheses

| | contrast | pair | mean difference | CI95 | verdict |
|---|---|---|---|---|---|
| **F1** | BLIND − CERTIFIED | SU(5)₂ → SU(2)₅ | **0.1704** | [0.1611, 0.1798] | **PASS** |
| | | SU(4)₃ → SU(3)₄ | **0.1394** | [0.1313, 0.1478] | **PASS** |
| **F2** | WRONG − CERTIFIED | SU(5)₂ → SU(2)₅ | **0.2311** | [0.2231, 0.2391] | **PASS** |
| | | SU(4)₃ → SU(3)₄ | **0.1430** | [0.1352, 0.1509] | **PASS** |
| **F3** | GREEDY_m* − CERTIFIED | SU(5)₂ → SU(2)₅ | **0.0000** | [0.0000, 0.0000] | **PASS** |
| | | SU(4)₃ → SU(3)₄ | **0.0023** | [0.0007, 0.0040] | **PASS** |

**F1 and F2 PASS** on both pairs: every mean difference is 7–12× the 0.02
materiality bar and every CI lower bound is far above zero — indeed above 0.02.

**F3 PASS** on both pairs: the equivalence margin was declared before running,
and both CIs sit entirely inside [−0.02, 0.02]. On `SU(5)₂ → SU(2)₅` the
difference is *identically* zero: with trivial `Aut(M)` the calibrated alignment
is literally the same permutation as Θ^σ. On `SU(4)₃ → SU(3)₄`, |Aut| = 2, and
calibration returns the class — the representative it hands back can be the
Aut-conjugate of Θ^σ rather than Θ^σ itself. That costs **0.0023 MAE**, an
eighth of the margin. It is a real effect and it is recorded rather than
smoothed away: an alignment class is not quite a sufficient description of a
*learned* transport, even though it is an exact description of the semantic one.

**F4 PASS.** Both pairs realise `CERTIFIED ≈ GREEDY_m* < BLIND < WRONG` — the
same ordering, with effect sizes that differ as expected (0.170 vs 0.139 for
F1) and are not required to match.

## G. Controls

All nine pass.

1. **Exact transformed Θ on every gauge** — 0 covariance failures across 56
   gauges; exact transport MAE 0.000 at m = 0 on both pairs.
2. **No target labels in training, selection, or alignment** — the teacher sees
   exact source labels, the student sees transported pseudo-labels, model
   selection scores the same non-target labels, and the *only* target reads are
   the declared m\* calibration triples through a logging oracle that refuses to
   exceed its budget. Evaluation excludes those triples.
3. **BLIND_IDENTITY stays convention-blind** — it lands on Θ's class at
   0.167 = 1/6 and 0.000 (chance 0.0167), matching the gauge-randomization
   prediction.
4. **WRONG_RANDOM never enters the Θ class** — 0 occurrences on both pairs.
5. **GREEDY_MSTAR spends exactly m\*** — observed budgets are exactly {2} and
   {3}, with exactly 1 surviving class every time.
6. **Source learner beats its frozen constant baseline** — 0.2529 vs 0.4815 and
   0.3313 vs 0.4320, margins 0.229 and 0.101, both far past 0.02.
7. **Same splits and gauges across paired methods** — 900 and 500 paired cells,
   equal to gauges × 5 × 5 exactly.
8. **No reverse or canonical-label analysis introduced** — exactly the four
   declared methods, one direction per pair, canonical gauge never forced.
9. **Class lookup verified by explicit relabelled rerun** — the cached
   per-permutation lookup is re-derived by running the entire pipeline in
   relabelled coordinates, agreeing to 10⁻⁹ on 4 gauge/method combinations per
   pair.

Control 9 earned its place. A first run of this campaign passed F1–F4 but
**failed** control 9 on `SU(4)₃ → SU(3)₄`, because the student cache was keyed by
alignment *class*: Aut-conjugate permutations have identical exact distortion but
the learned teacher is not Aut-invariant, so their students genuinely differ. The
same defect meant CERTIFIED was using a class representative rather than Θ^σ
itself. Both were fixed — every method now carries a concrete permutation — and
the run was redone from scratch. The corrected run needs **37** distinct
permutations on that pair where the first trained 31 classes; the first run's
numbers are discarded and appear nowhere in this campaign.

## H. Stopping rule

F1 and F2 pass on **both** pairs, so the gauge-randomized learning result is
promoted. This experiment ends the learning campaign. No further architecture or
model sweep will be run regardless of what follows.

## Claim boundary

Two pairs, `Q ∈ {3, 5}`, the only two that pass the frozen source-learnability
gate — the other two certified pairs are excluded and their exact results stand
untouched. One architecture, one feature set, one target quantity, no adapter,
no search: this is a robustness check on a frozen model, not a search for the
best attainable error. The gauge ensemble is exhaustive only for `Q = 3`; for
`Q = 5` it is 20 of 14 400, reused from `5d025dc` rather than resampled.
Evaluation excludes calibration triples, so the numbers are not directly
comparable to campaigns that evaluated on all units. `GREEDY_MSTAR` is the
frozen greedy calibration procedure, not an optimal-design search. No duality is
claimed, nothing is called compression, and no scaling law is claimed.

## Final paper-level interpretation

The claim the manuscript can carry is now confirmed under a stronger learner and
a randomized semantic gauge, and it has three parts.

**The bridge is gauge covariant and exact.** Relabel the semantic sectors of the
two theories independently and Θ transforms by conjugation, still intertwines
every tensor entry, and still transports every semantic label with zero error at
zero target calibration. That was exact combinatorics before and it survives
being embedded in a learning pipeline unchanged.

**Under randomized gauges the certified alignment buys real downstream
accuracy.** With a fixed small MLP the gap to a convention-blind baseline is
0.170 and 0.139 MAE, seven to twelve times the predeclared materiality bar, with
CI lower bounds above the bar itself. The earlier campaigns' nulls were measuring
the backend's labelling convention; with the convention gauged away, the effect
is unambiguous and it holds under both learners tested.

**What the bridge is worth is exactly m\* target observations, and no more.**
GREEDY_MSTAR — a generic procedure paying the atlas calibration cost — recovers
certified performance to within 0.0000 and 0.0023 MAE, inside a margin declared
before the run. So the certified bridge is not a better predictor than a
correctly calibrated generic one; it is the same predictor obtained for free.
That equivalence, together with the material gap to uncalibrated baselines, is
the whole result: the value of the certificate is a **label cost**, it is
exactly the exactly-computed m\*, and it is now demonstrated rather than argued.

The one qualification worth carrying into the text is the F3 residual on the
`Q = 5` pair. Calibration identifies an alignment *class*; when `Aut(M)` is
nontrivial the class does not pin down which representative gets used, and the
learned transport is mildly sensitive to that choice where the exact transport is
not. 0.0023 MAE is small and inside the margin, but it is the precise sense in
which a certified bridge is slightly more than a calibrated one.
