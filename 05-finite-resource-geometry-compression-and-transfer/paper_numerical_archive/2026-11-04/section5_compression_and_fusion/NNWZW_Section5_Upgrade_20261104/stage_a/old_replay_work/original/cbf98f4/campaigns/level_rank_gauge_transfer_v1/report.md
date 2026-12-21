# `level_rank_gauge_transfer_v1`

The atlas found that the identity permutation *is* the certified bridge on three
of four certified pairs — an artifact of the backend's canonical orbit
labelling, which made "no alignment" useless as a control. This campaign
removes the convention: the semantic sectors on the two sides are relabelled
**independently**, and the whole alignment experiment is re-run in the
randomized gauge. No new duality claim.

The result is the one the previous three campaigns could not obtain. Once the
labelling is gauged away, the certified bridge beats the convention-blind
baseline by **0.10–0.11 MAE**, five times the predeclared threshold, on every
learnable pair — where under canonical labels the same comparison was
`NOT_SUPPORTED`.

## A. The gauge action, and covariance

For each pair, `σ_L, σ_R ∈ S_Q` independently, `M^σ(a,b,c) = M(σ⁻¹a, σ⁻¹b, σ⁻¹c)`
on each side, and the bridge transforms as `Θ^σ = σ_R Θ σ_L⁻¹`.

`M_L^σ(t) = M_R^σ(Θ^σ t)` was checked on **every tensor entry of every trial**:
8 / 27 / 27 / 125 entries × 4 / 36 / 36 / 200 trials = **27 972 exact equalities,
zero failures.** Both the intertwining and the conjugation formula are verified
separately, so a covariant-looking `Θ^σ` cannot pass by being recomputed.

## B. Gauge invariance of the atlas

Every trial recomputes `Aut(M)`, the alignment classes, the full distortion
multiset and `m*` **from scratch** in the relabelled coordinates; the ε phase
diagram is recomputed from scratch on all trials for `Q ≤ 3` and on 25 of 200
for `Q = 5`.

| pair | \|Aut\| | classes | H_align | m* | greedy survivor trace | failures |
|---|---|---|---|---|---|---|
| SU(2)₃ ↔ SU(3)₂ | 1 | 2 | 1.000 | 1 | 2 → 1 | 0 / 4 |
| SU(2)₄ ↔ SU(4)₂ | 1 | 6 | 2.585 | 1 | 6 → 1 | 0 / 36 |
| SU(2)₅ ↔ SU(5)₂ | 1 | 6 | 2.585 | 2 | 6 → 2 → 1 | 0 / 36 |
| SU(3)₄ ↔ SU(4)₃ | 2 | 60 | 5.907 | 3 | 60 → 12 → 3 → 1 | 0 / 200 |

Exactly equal to the atlas on every quantity, in every gauge. The individual
permutation representing Θ changes; nothing about its class does.

## C. The ensemble

`Q ≤ 3`: the gauge group is enumerated exhaustively (4 and 36 pairs). `Q = 5`:
200 deterministic independent trials from a universe of 14 400, seed recorded.
The canonical labelling is **not** forced in anywhere; it appears in the
exhaustive enumerations as one ordinary member and is absent from the sampled
`Q = 5` ensemble.

## D–E. Exact transport, before any learner

Gauge-averaged exact-label transport. `CERTIFIED` uses **0** target calibration
observations; `GREEDY_m` and `RANDOM_m` use exactly `m`, drawn through a logging
oracle that refuses to exceed its budget.

| pair | CERTIFIED | BLIND_IDENTITY | WRONG_RANDOM | uniform over classes |
|---|---|---|---|---|
| SU(2)₃ ↔ SU(3)₂ | **0.000** | 0.375 | 0.750 | 0.375 |
| SU(2)₄ ↔ SU(4)₂ | **0.000** | 0.5679 | 0.6852 | 0.5679 |
| SU(2)₅ ↔ SU(5)₂ | **0.000** | 0.3457 | 0.3909 | 0.3457 |
| SU(3)₄ ↔ SU(4)₃ | **0.000** | 0.4710 | 0.4822 | 0.4853 |

CERTIFIED is exact — MAE 0, transported-label accuracy 1.000, support accuracy
1.000 — in **every one of the 276 gauges**, at zero target calibration.

The mission's last structural expectation was stated as a test, and it passes
sharply. On the three exhaustively-gauged pairs, BLIND_IDENTITY's induced class
distribution is **exactly uniform** over the alignment classes: total variation
from uniform **0.000**, mean `d1` equal to the uniform mean to machine
precision, and it coincides with Θ at exactly the chance rate `1/B`
(0.500, 0.1667, 0.1667). On the sampled `Q = 5` pair the coincidence rate is
0.020 against a chance rate of 0.0167, and the mean `d1` is 0.471 against 0.485.

There is a clean reason: under independent gauges the blind-identity alignment
is `σ_R⁻¹σ_L`, which is uniform on `S_Q`. Randomizing the labels does not merely
weaken the identity baseline — it turns it into an exactly uniform draw from the
wrong-alignment distribution. That is what the atlas's caveat demanded.

## F. Pair-specific learnability gate

The frozen architecture-native **source** task must beat its own MAE-optimal
constant predictor by more than 0.02.

| pair | source theory | source MAE | constant baseline | margin | verdict |
|---|---|---|---|---|---|
| SU(2)₃ ↔ SU(3)₂ | SU(3)₂ | 0.3760 | 0.3750 | −0.0010 | **PAIR_NOT_LEARNABLE** |
| SU(2)₄ ↔ SU(4)₂ | SU(4)₂ | 0.5928 | 0.5185 | −0.0742 | **PAIR_NOT_LEARNABLE** |
| SU(2)₅ ↔ SU(5)₂ | SU(5)₂ | 0.3869 | 0.4815 | +0.0946 | LEARNABLE |
| SU(3)₄ ↔ SU(4)₃ | SU(4)₃ | 0.3819 | 0.4320 | +0.0501 | LEARNABLE |

Neural failure changes nothing exact: both skipped pairs keep their full exact
transport, calibration and distortion results.

## G–H. Hypotheses

### G1 — gauge covariance: **PASS**

An exact certificate. 27 972 tensor-entry equalities across 276 gauges, zero
failures; `Θ^σ = σ_R Θ σ_L⁻¹` verified separately on every trial.

### G2 — canonical-label artifact removed: **PASS**

Gauge-averaged BLIND_IDENTITY is not merely no-longer-special; it is *exactly*
the uniform wrong-alignment draw, with TV = 0 under the exhaustive gauge group.
The atlas's "identity is Θ on three of four pairs" collapses to "identity is Θ
with probability 1/B", which is the correct baseline behaviour.

### G3 — zero-calibration semantic advantage: **PASS**

CERTIFIED (0.000) beats BLIND_IDENTITY and WRONG_RANDOM on all four pairs at
zero target calibration. This is an exact semantic-label result; no learner is
involved, and it holds on the two pairs the neural gate excludes.

### G4 — learned transfer advantage: **PASS**

Ridge only, no MLP, gauge-averaged, paired per gauge.

| pair | CERTIFIED | BLIND_IDENTITY | GREEDY_0 | GREEDY_m* | WRONG_RANDOM | blind − certified | CI95 | material |
|---|---|---|---|---|---|---|---|---|
| SU(2)₅ ↔ SU(5)₂ | **0.3869** | 0.5003 | 0.5003 | 0.3869 | 0.5208 | **0.1134** | [0.0865, 0.1395] | **yes** |
| SU(3)₄ ↔ SU(4)₃ | **0.3835** | 0.4838 | 0.4838 | 0.3835 | 0.4948 | **0.1002** | [0.0787, 0.1230] | **yes** |

Both lower CI bounds sit roughly four times above the 0.02 threshold. This is
the comparison that returned `NOT_SUPPORTED` in `30e5caf` with a gap of 0.0036;
under randomized gauges it is 0.100, a 28-fold change. Nothing about the learner
changed — only the removal of the labelling convention.

`GREEDY_0` reproduces BLIND_IDENTITY exactly (zero calibration leaves the whole
class set, and the deterministic survivor pick is convention-blind), and
`GREEDY_m*` reproduces CERTIFIED exactly. Both are consistency checks that pass
to machine precision.

### G5 — designed calibration advantage: **PASS**

| pair | m* | greedy identifies at m* | random unique-ID rate at m* | random 95% (this run) | atlas |
|---|---|---|---|---|---|
| SU(2)₃ ↔ SU(3)₂ | 1 | **1.000** | 0.770 | 2 | 2 |
| SU(2)₄ ↔ SU(4)₂ | 1 | **1.000** | 0.110 | 8 | 7 |
| SU(2)₅ ↔ SU(5)₂ | 2 | **1.000** | 0.049 | 22 | 21 |
| SU(3)₄ ↔ SU(4)₃ | 3 | **1.000** | 0.004 | 16 | 17 |

The random unique-identification curves reproduce the atlas curves: 61 points
compared by two-sample z, largest |z| = 3.01 against a Bonferroni-corrected 5%
critical value of 3.35.

Two notions are kept apart throughout, because conflating them inflates every
random curve: an alignment is **uniquely identified** when calibration leaves
one surviving class (the atlas quantity), whereas the *selected* class can be Θ
by luck among several survivors. Both curves are recorded; only the former is
compared with the atlas.

## I. Distortion-controlled comparison

Equal `d1` does not imply equal downstream error, so wrong alignments are also
compared within matched distortion.

| pair | low-d1 wrong | median | high | Θ | band ordering holds | max spread at identical d1 |
|---|---|---|---|---|---|---|
| SU(2)₃ ↔ SU(3)₂ | 0.75 → 0.5706 | same | same | 0.3749 | ✓ (one class) | — |
| SU(2)₄ ↔ SU(4)₂ | 0.444 → 0.6398 | 0.741 → 0.6354 | 0.963 → 0.6157 | 0.5928 | **✗** | 0.0119 |
| SU(2)₅ ↔ SU(5)₂ | 0.074 → 0.4093 | 0.519 → 0.4858 | 0.519 → 0.5610 | 0.3869 | ✓ | **0.0751** |
| SU(3)₄ ↔ SU(4)₃ | 0.208 → 0.3883 | 0.544 → 0.5747 | 0.608 → 0.5081 | 0.3835 | **✗** | **0.1333** |

Scoring **every** class rather than only the top tie group sharpens the atlas
finding: on `SU(3)₄ ↔ SU(4)₃` two inequivalent classes with *identical* exact
`d1` differ downstream by **0.133**, more than the entire certified-versus-blind
gap. The band ordering fails outright on two pairs. `d1` remains a good coarse
predictor and is not a sufficient statistic for learner error; no conclusion in
this campaign rests on it.

## J. Controls

All ten required controls pass, plus one extra. Transformed Θ intertwines every
relabelled tensor (0 failures / 276 gauges); `Θ^σ = σ_R Θ σ_L⁻¹` verified
directly; every atlas invariant unchanged under every gauge; BLIND_IDENTITY
coincides with Θ at exactly the chance rate and is never substituted by it;
WRONG_RANDOM landed on the Θ class 0 times; the calibration oracle logs every
read, all reads are within budget and equal to the declared calibration set, and
CERTIFIED and BLIND_IDENTITY read zero — survivor selection is by
lexicographically smallest class key and never consults an error; survivor
counts reproduce the atlas after relabelling on every gauge; exact transport
metrics equal the tensor distortion identically; the learnability gate is
pair-specific and splits the family 2–2; and both skipped pairs remain fully
present in the exact results.

The extra control: the gauge-averaged neural numbers are looked up by induced
original alignment class, and that lookup is **re-derived** by running the whole
pipeline in relabelled coordinates on 6 gauge/method combinations per learnable
pair — agreement to 10⁻⁹. Training rows are ordered by primary index rather
than orbit label, so a semantic relabelling permutes labels without reshuffling
the splits.

## Claim boundary

Four pairs, `Q ≤ 5`; the gauge group is exhausted only for `Q ≤ 3`, and sampled
200 of 14 400 for `Q = 5`. Two of four pairs fail the source learnability gate,
so G4 rests on two pairs. The neural arm is one ridge configuration on one
feature set with one target and no MLP; the gauge-averaged neural comparison
uses 36 and 40 gauges. `H_align` is a class count in bits, not information
transmitted. The gauge group used is `S_Q × S_Q` on semantic sector labels only
— it does not touch the local primary features, the architecture, or the
backend certification. No duality is claimed; nothing is called compression; no
scaling law is claimed from four pairs.

## Paper-level interpretation

The certified bridge is a **gauge-covariant object**. Relabel the semantic
sectors on the two sides however you like, independently, and `Θ` transforms by
conjugation and stays exactly correct at zero target calibration — verified on
every tensor entry of every trial. Nothing else in the experiment has that
property: every generic method must pay calibration observations to find the
relabelled correspondence, and the price is exactly the atlas's `m*`.

This also repairs the negative control that three earlier campaigns were missing.
Under canonical labels, "no alignment" was the right answer on three of four
pairs and the best wrong answer on the fourth, so the certified bridge appeared
to buy nothing in accuracy. Under randomized gauges the same baseline becomes an
exactly uniform draw from the wrong-alignment distribution — proved for the
exhaustive gauge group, not assumed — and the certified bridge's downstream
advantage appears at 0.100–0.113 MAE, four to five times the predeclared
threshold. The earlier nulls were measuring a labelling convention, and this is
the measurement they should have been.

What remains unchanged is the shape of the claim. The advantage is still bought
by an exact certificate rather than by learning: `GREEDY_m*` matches CERTIFIED
downstream to machine precision, so the certified bridge is worth exactly `m*`
target observations and not more. And the distortion-controlled comparison keeps
a lid on how far the semantic tensor explains learner behaviour — two alignments
with identical exact distortion can differ downstream by more than the entire
certified-versus-blind gap, so `d1` orders alignments coarsely and does not
determine what a wrong alignment costs.
