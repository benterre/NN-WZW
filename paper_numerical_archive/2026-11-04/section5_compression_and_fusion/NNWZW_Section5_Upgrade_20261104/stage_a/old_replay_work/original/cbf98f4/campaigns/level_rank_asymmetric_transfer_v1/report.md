# `level_rank_asymmetric_transfer_v1`

Asymmetric label transport `SU(4)₃ → SU(3)₄`, reverse as control. Frozen
Θ = (0,1,3,2,4), Q = 5, |Aut| = 2, 60 alignment classes, m* = 3.

The two stages are kept apart. Stage 1 is a **certificate**, not a learning
result. Stage 2 is a learned teacher–student transfer. Neither is called
compression: the resource accounting supports "matched error at lower
presentation cost", which is a weaker and more accurate claim.

## A. Frozen interface — all gates pass

Affine PASS both theories, both alcoves CERTIFIED, cominimal PASS, and the
triple relation exact at **125/125**. Θ is an involution. |Aut| = 2, 60
alignment classes, minimum calibration 3. Baseline is the corrected
**MAE_const = 0.432** (the median), not the old 0.4977 mean-predictor. All
artifact hashes pinned. Predeclared practical effect threshold: **0.02 MAE**.

## C. Exact transport certificate

`M_L(Θ⁻¹t) = M_R(t)` for all 125 triples in both directions — **0 mismatches,
0 target labels needed**. For every frozen split the transported training
labels are identical to the oracle target-supervised labels after canonical
ordering. This is exact backend bookkeeping; nothing is learned.

## C1. Calibration survivors reproduce the frozen combinatorics

| m | greedy survivors | identified | random identification rate |
|---|---|---|---|
| 0 | 60 | no | 0.00 |
| 1 | 12 | no | 0.00 |
| 2 | 2 | no | 0.00 |
| **3** | **1** | **yes** | 0.03 |
| 16 | 1 | yes | **1.00** |

Gate C **PASSES** — the transfer campaign reproduces the alignment-complexity
campaign exactly before any training is interpreted.

## D–G. Results (ridge teacher and student; reduced pilot)

Target semantic MAE, primary direction, 5 split seeds × 4 fractions:

| regime | MAE | target labels used |
|---|---|---|
| CONST | 0.4315 ± 0.0240 | 0 |
| SOURCE_TEACHER (source-side, pre-transport) | 0.3806 ± 0.0102 | — |
| **CERTIFIED_TRANSFER** | **0.3874 ± 0.0120** | **0** |
| NO_ALIGNMENT_TRANSFER | 0.3910 ± 0.0122 | 0 |
| **SHUFFLED_TRANSFER** | **0.4754 ± 0.0070** | 0 |
| ORACLE_TARGET | 0.3812 ± 0.0093 | 25–100 semantic units |
| reverse CERTIFIED | 0.3871 ± 0.0117 | 0 |

Greedy curve (MAP over survivors): 0.391 at m = 0 and 1, **0.3874 from m = 2
onward** — i.e. it reaches certified performance one observation *before* the
alignment is uniquely identified at m = 3.

## Gates

- **Gate A: `SOURCE_TASK_NOT_LEARNABLE` fires on 4 of 40 runs**, all at the
  20% and 80% fractions. The gate is per-run, and those runs' transfer results
  are marked and not interpreted. On the mean the teacher clears the bar
  (0.3806 vs 0.432).
- **Gate B: `TRANSPORT_SIGNAL_IDENTIFIED`.** SHUFFLED (0.4754) is materially
  worse than CERTIFIED (0.3874). This is the first campaign in this line where
  the wrong-bridge control actually bites — in the pair and triple experiments
  it did not, and that is why no positive claim was admissible there.
- **Gate C: PASS.**

## J. Hypotheses

| | verdict | why |
|---|---|---|
| **H1** zero-calibration transport | **NOT_SUPPORTED** | CERTIFIED beats SHUFFLED decisively, but not NO_ALIGNMENT (0.3874 vs 0.3910, well inside the 0.02 threshold). H1 requires both. |
| **H2** calibration advantage | **NOT_SUPPORTED** | Greedy already matches certified at m = 0, before identifying the alignment. The task is not sensitive enough for partial alignment error to cost anything. |
| **H3** label efficiency | **PASS** | CERTIFIED reaches 0.3874 with **0** target labels; generic alignment needs 3 calibration observations to identify Θ, and ORACLE_TARGET consumes 25–100 semantic labels for comparable error. |
| **H4** presentation cost | **PASS** | Primary 0.3874 vs reverse 0.3871 — matched error (difference far inside threshold) — at width 8 vs 15 and 36 vs 48 multiplications. |

## The honest reading of H1/H2

The identity permutation is *not* Θ-equivalent (control confirms it), and it
misroutes at least 26 of 125 triples. Yet the student barely notices. The
shuffled permutation, which misroutes far more, does hurt badly. So alignment
error is not free — it is just **highly nonlinear**: a near-miss alignment costs
almost nothing on this target, while a badly wrong one costs 0.09 MAE.

That is why H1 and H2 fail while Gate B passes, and it is a more interesting
outcome than a clean sweep would have been. The certified bridge's real value
here is not accuracy — it is that it supplies the alignment at **zero label
cost**, which is exactly what H3 measures and what H3 confirms.

## L. Controls

All pass: Θ transports all 125 labels; the bridge is non-identity; the shuffled
bridge is not Θ-equivalent modulo Aut; survivor counts reproduce the frozen
campaign; the alignment code never reads target evaluation labels; feature
leakage audit PASS; reverse direction reported; the teacher gate is evaluated
per run and does fire.

## Claim boundary

Ridge is used for both teacher and student throughout — **an explicitly
recorded reduced pilot**. The prior campaign's MLP sweep was not affordable and
the decisive comparisons here have not been repeated with it, so the MAE values
are not the best attainable, only internally comparable. `minimal_local` is a
declared ablation and was not run. One pair, one target, 125 semantic units. No
duality is claimed. Nothing is called compression.

## Paper-level interpretation

The result that survives is H3, and it is the one the mission's theoretical
statement actually predicted: a certified bridge supplies a semantic alignment
for **zero** target-side observations, where a generic procedure must pay 3
exact calibration observations to identify the same alignment (or ~16 if it
samples them at random). That gap is exact combinatorics, independently
established, and the transfer experiment reproduces it end to end.

What the experiment does *not* support is that this alignment advantage
translates into accuracy. On this target it does not: getting the alignment
merely close is nearly as good as getting it right. Whether that is a property
of the fusion tensor, of the ridge student, or of the 125-unit scale is not
settled here, and the reduced-pilot caveat means the MLP comparison should be
run before anyone leans on the null halves.
