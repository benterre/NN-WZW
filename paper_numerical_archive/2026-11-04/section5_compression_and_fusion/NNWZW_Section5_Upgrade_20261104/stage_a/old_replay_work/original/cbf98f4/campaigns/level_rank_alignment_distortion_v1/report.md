# `level_rank_alignment_distortion_v1`

Why the exact bridge, the identity map and a shuffled map have very different
downstream consequences, when only the first is the certified alignment.
Frozen pair `SU(3)₄ ↔ SU(4)₃`, Θ = (0,1,3,2,4), Q = 5, |Aut| = 2, **60**
alignment classes. Baseline `MAE_const = 0.432`; predeclared effect 0.02 MAE.

The campaign separates two things the previous one conflated: **exact semantic
distortion**, which is pure combinatorics of the fusion tensor, and
**learner-induced smoothing**, which is a property of the student.

## A. Corrected hypothesis ledger

| hypothesis | verdict |
|---|---|
| `EXACT_LABEL_TRANSPORT` | **PASS** |
| `EXACT_ALIGNMENT_CALIBRATION_0v3` | **PASS** |
| `WRONG_ALIGNMENT_CAN_HURT` | **PASS** |
| `CERTIFIED_BEATS_NO_ALIGNMENT` | **NOT_SUPPORTED** |
| `GENERIC_NEEDS_CALIBRATION_FOR_MAE` | **NOT_SUPPORTED** |
| `MATCHED_ERROR_LOWER_LOCAL_COST` | **PASS_WITH_SCOPE** |

The previous campaign's **H3 PASS is not retained**. It was stated as a
*predictive-error* claim ("certified transfer reaches certified error with zero
labels"), and that framing is wrong: the error it reaches is not distinguishable
from what the identity map reaches. What survives is the label-cost statement
alone, which is `EXACT_ALIGNMENT_CALIBRATION_0v3`, and that is combinatorics,
not a learning result.

**Source supervision.** Certified transfer uses **zero TARGET labels**. It does
not use zero labels. It consumes the full SOURCE supervision needed to fit the
source teacher, and it consumes the certificate itself. The only quantity that
is zero is target-side semantic observations. Every ledger line above should be
read with that qualifier attached.

## B. The distortion spectrum — the headline result

All 60 classes mod Aut(M), scored on the 125 semantic triples.

| class | d0 | d1 | d2 | rank (d1) |
|---|---|---|---|---|
| **Θ = (0,1,3,2,4)** | **0.0000** | **0.0000** | **0.0000** | **1 / 60** |
| **identity** | 0.2080 | **0.2080** | 0.4561 | **2 / 60** |
| SHUFFLED = (1,2,0,4,3) | 0.5200 | 0.5280 | 0.7376 | 25 / 60 |
| median wrong (2,1,4,3,0) | 0.5360 | 0.5440 | 0.7376 | 31 / 60 |
| worst wrong (3,1,4,0,2) | 0.6000 | 0.6080 | 0.7842 | 60 / 60 |

Θ is the unique zero. All 59 others are strictly nonzero. Ranking under d0, d1
and d2 agrees at the top and bottom and reorders only in the middle; every
statement below holds under all three.

**The identity map is the single lowest-distortion wrong alignment in the entire
group.** Wrong-class d1 spans 0.208 → 0.608, and identity sits at the very
bottom of that range, 0.32 below the median. It is not a typical wrong
alignment; it is the best available one, by a wide margin, and nothing in its
construction was chosen to make it so.

This is the whole explanation of the previous campaign's null. `NO_ALIGNMENT`
was never a fair control for "wrong alignment". Comparing Θ against identity
compares the certified alignment against its nearest competitor out of 60, and
finding no material gap there says almost nothing about whether alignment
matters. Comparing Θ against SHUFFLED — a rank-25, near-median class — is the
comparison that carries information, and it separates decisively.

Error composition confirms the same picture: identity's disagreements are
overwhelmingly the mild `0↔1` kind, while the high-distortion classes accumulate
`0↔2` errors, which are the expensive ones for MAE. Distortion is invariant
under relabelling by Aut representatives (control verified), so the ranking is a
property of the classes, not of chosen representatives.

## C. Approximate alignment complexity

`m_ε` = the minimum number of calibration triples whose observation leaves every
surviving class within worst-case distortion ε.

| ε | 0 | 0.02 | 0.05 | 0.10 | 0.20 |
|---|---|---|---|---|---|
| **m_ε** | **3** | **3** | **3** | **3** | **3** |

`m_0 = 3` reproduces the frozen exact-identification result, as required.

The flat row is the second real finding. Tolerance buys **nothing**. The reason
is structural and follows directly from Part B: the best wrong class already
sits at d1 = 0.208, above every tolerance tested, so any C that admits more than
one survivor immediately fails the ε bound. There is no cheap approximate
alignment for this pair — you either identify Θ exactly, at cost 3, or you carry
at least 0.208 mean semantic distortion. Approximate alignment complexity and
exact identification complexity coincide across the whole tested range.

Greedy and random calibration curves are in
`calibration_distortion_curves.csv`; greedy drops the survivor set 60 → 12 → 2 →
1, and worst-case surviving distortion falls to zero only at the final step.

## D. Exact pseudo-label distortion

Exact source labels transported through every class. Θ gives **exactly zero**
pseudo-label error and 125/125 exact agreement. For every other class the
pseudo-label MAE equals d1 and pseudo-label RMSE equals d2 **identically**, to
machine precision, on all 59 — the transport errors are the tensor distortion
and nothing else. That is the clean separation the mission asked for: at this
stage there is no learner, so the entire error is semantic.

## E–F. Learned source, and what the student does to that distortion

Frozen source-teacher predictions from `90b53e5` pushed through each class, then
a target student fitted on the resulting pseudo-labels.

| alignment | pseudo MAE | student MAE | attenuation A(π) |
|---|---|---|---|
| THETA | 0.3806 | 0.3874 | **+0.0029** |
| IDENTITY | 0.3945 | 0.3910 | −0.0035 |
| SHUFFLED | 0.4901 | 0.4754 | **−0.0147** |
| BEST_WRONG | 0.3945 | 0.3910 | −0.0035 |
| MEDIAN_WRONG | 0.5944 | 0.5825 | −0.0119 |
| WORST_WRONG | 0.6045 | 0.5994 | −0.0051 |

Ridge **attenuates**, and it attenuates more the worse the alignment: the
certified alignment is the only one where the student is slightly *worse* than
its own pseudo-labels, and the badly wrong alignments are smoothed by up to
0.0147. So learning does absorb some semantic distortion. But the largest
attenuation is **below the predeclared 0.02 threshold**, so the smoothing is
real and directional yet not material on its own terms — it reorders nothing.

Distortion predicts downstream error strongly and monotonically:

| | Pearson | Spearman |
|---|---|---|
| d1 vs student MAE | **0.789** | **0.795** |
| d0 vs student MAE | 0.771 | 0.795 |
| d2 vs student MAE | 0.756 | 0.795 |
| pseudo MAE vs student MAE | 0.998 | 1.000 |

The last row is the important one: the student's ranking of alignments is
*identical* to the pseudo-labels' ranking. The learner rescales the penalty for
misalignment; it does not reorder alignments.

## G. MLP gate — opened, and why

The gate condition was "run only if ridge materially attenuates **or** identity
is anomalously low-distortion." Ridge attenuation did **not** clear 0.02, so the
first clause failed. The second clause fired hard: identity is rank 2 of 60.
The MLP was run on Θ, identity, SHUFFLED and the median wrong class, frozen
symmetric triple architecture, `full_local`, 5 split × 3 init seeds, three
fractions, early stopping on source-side validation only.

| alignment | MLP MAE | ridge MAE |
|---|---|---|
| THETA | **0.3605 ± 0.0175** | 0.3874 |
| IDENTITY | 0.3878 ± 0.0169 | 0.3910 |
| SHUFFLED | 0.4777 ± 0.0119 | 0.4754 |
| MEDIAN_WRONG | 0.5513 ± 0.0131 | 0.5825 |

Paired over matched seed/fraction cells:

| contrast | learner | mean diff | bootstrap CI95 | material at 0.02 |
|---|---|---|---|---|
| IDENTITY − THETA | MLP | **0.0273** | [0.0166, 0.0393] | **no** |
| IDENTITY − THETA | ridge | 0.0036 | [0.0022, 0.0047] | no |
| SHUFFLED − THETA | MLP | 0.1172 | [0.0959, 0.1371] | yes |
| SHUFFLED − THETA | ridge | 0.0879 | [0.0791, 0.0952] | yes |

**The MLP is more sensitive to the exact alignment than ridge**, by 7.6× on the
Θ-vs-identity contrast — the only contrast where the two learners could
disagree. But it still does **not** clear the predeclared bar: the point
estimate 0.0273 is above 0.02 while the bootstrap lower bound 0.0166 is below
it, and the rule was declared in advance as the full interval. So
`CERTIFIED_BEATS_NO_ALIGNMENT` stays **NOT_SUPPORTED** — now with a sharper
reason than before. It is not that the certified alignment gives no advantage
over the best wrong one; it is that the advantage is real, larger under a more
capable student, and still too small to certify at this scale.

The naive summary statistic points the other way and should not be used: the
spread across all four alignments is 0.1908 for the MLP against 0.1950 for
ridge, i.e. "ridge is more sensitive". That number is dominated by the badly
wrong alignments, where both learners are far from the baseline and the
comparison is uninformative. The paired near-miss contrast is the discriminating
one, and it says the opposite. Both are recorded in `correlations.json`.

## H. Controls

All eight pass. Θ has exactly zero distortion and is the unique zero; all 59
other classes are strictly nonzero; identity is confirmed not Θ-equivalent mod
Aut; SHUFFLED is confirmed not Θ-equivalent mod Aut; distortion is invariant
under relabelling by automorphism representatives; `m_0 = 3` reproduces the
frozen alignment-complexity campaign; exact pseudo-label errors equal the tensor
distortion formulas on all 60 classes; and no target evaluation label was used
to select an alignment or any MLP hyperparameter — the alignment set is
predeclared and early stopping reads source-side validation only.

## Claim boundary

One pair, one target, 125 semantic units, one architecture family. The MLP arm
is 4 alignments, not 60 — the full spectrum is scored exactly, but only exactly.
`minimal_local` remains a declared, unrun ablation. **No duality is claimed.**
Neither procedure is called compression; the resource statement remains "matched
error at lower presentation cost", and it carries scope. The distortion metrics
are unweighted over triples; a task that weights rare high-multiplicity triples
would rank the classes differently, and that is not tested.

## Paper-level interpretation

The previous campaign asked whether a certified alignment helps, got no, and
recorded a null. That null was an artifact of the control. The identity map is
the closest wrong alignment out of sixty, so "certified ≈ no-alignment" was
measuring the gap between first and second place and calling it the gap between
right and wrong.

Scoring the whole group fixes the picture and produces a cleaner statement than
the original hypothesis. Semantic distortion under misalignment is exactly
computable, spans 0.208 to 0.608, and predicts downstream student error with
Spearman 0.795 — and *perfectly*, ρ = 1.000, through the pseudo-labels. The
learner contributes only a mild, uniformly attenuating smoothing that never
reorders alignments and never reaches materiality. So the downstream
consequences of an alignment are, to a very good approximation, a property of
the fusion tensor rather than of the model.

What the certified bridge buys is therefore best stated in the currency where it
is unambiguous: it supplies the exact alignment for zero target observations,
where any generic procedure must pay three — and, per Part C, must pay all three
even if it only wants to be approximately right. There is no discount for
tolerance. That is the durable claim. The accuracy claim remains unsupported,
though the MLP arm shows the gap widening with student capacity, which is the
natural place for a larger-scale campaign to look next.
