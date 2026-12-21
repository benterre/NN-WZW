# `level_rank_alignment_complexity_v1`

Exact alignment complexity for `SU(3)₄ ↔ SU(4)₃`, `Θ = (0,1,3,2,4)`, `Q = 5`,
on the frozen 125-entry orbit-fusion tensors. Two corrections to the previous
campaign and one new exact result.

## A. Repaired learnability baseline — and a retracted claim

The previous campaign used the **mean** as the constant baseline. For MAE that
is the wrong statistic:

| statistic | value | MAE | RMSE |
|---|---|---|---|
| median (MAE-optimal) | **0** | **0.4320** | — |
| mean (MSE-optimal) | 0.432 | 0.4977 | 0.5112 |

So the real bar is **0.432**, not 0.4981. `LOCAL_TASK_LEARNABLE` still holds —
LOCAL MLP 0.3407 clears it by 0.091 — but the previously reported margin was
inflated by about 70%.

**The bigger correction.** The previous campaign reported that LOCAL beat
ORBIT_ID (0.3407 vs 0.3900) and read that as local features carrying structure
the semantic label discards. That was a **model-class confound**: LOCAL had an
MLP, ORBIT_ID only ridge. Running ORBIT_ID through the *same* MLP and symmetric
triple map:

| input | MAE (matched MLP) |
|---|---|
| LOCAL | 0.3407 ± 0.019 |
| **ORBIT_ID** | **0.2795 ± 0.019** |

Paired difference `LOCAL − ORBIT_ID = +0.0612 ± 0.0187`, significant. With the
model class matched, **exact orbit identities are substantially better than the
architecture-native local features** — the reverse of what was reported. That
earlier reading is withdrawn, and no claim is made that LOCAL carries more
target information than orbit identities.

## B. Fusion-tensor automorphisms

Over all `5! = 120` permutations:

```
Aut(M_L) = { (0,1,2,3,4), (0,2,1,3,4) }          |Aut| = 2
Aut(M_R) = { (0,1,2,3,4), (0,3,2,1,4) }          |Aut| = 2
```

The two groups are **conjugate through Θ**, as they must be. The nontrivial
automorphism swaps orbits 1↔2 on the left and 1↔3 on the right — and `Θ` maps
2↦3, so these are the same element seen from either side.

| | |
|---|---|
| distinguishable alignments | `120 / 2` = **60** |
| alignment entropy | `log₂ 60` = **5.907 bits** |

## C. Exact bridge identification

60 alignment classes, 59 of them wrong, every one with a non-empty disagreement
set (smallest has 26 of 125 triples). So every wrong alignment is falsifiable,
and the question is only how few observations suffice.

**Minimum calibration size = 3**, found by exact enumeration over increasing
cardinality. No pair of triples suffices. Lexicographically canonical minimum
set:

```
(0,0,0), (1,1,2), (1,2,3)      wrong classes surviving: 59 -> 23 -> 7 -> 0
```

There are **4937** distinct minimum hitting sets of size 3, out of
`C(125,3) = 317750` — about 1.6%.

## D. Random calibration

10,000 deterministic random subsets per size:

| m | P(unique) | median surviving | mean surviving |
|---|---|---|---|
| 1 | 0.000 | — | — |
| 2 | 0.000 | — | — |
| 3 | 0.015 | — | — |
| 4 | 0.078 | — | — |
| 5 | 0.186 | — | — |
| 16 | ≥ 0.95 | 1 | ~1 |

Three *random* triples identify the alignment only 1.5% of the time. Reaching
95% confidence takes **16** random observations.

## E. Greedy versus random

| strategy | observations to identify Θ modulo `Aut(M)` |
|---|---|
| optimal | **3** |
| greedy | **3** |
| random (95%) | **16** |

Greedy attains the optimum here. Its first pick `(1,3,4)` eliminates 48 of 59
wrong classes in one observation; `(2,2,4)` leaves one; `(1,1,0)` closes it.

The gap is the result worth stating: **choosing which semantic triples to
observe is worth roughly 5× over sampling them at random.** This is alignment
*sample complexity* — how many exact observations pin the bridge — and is not a
neural learning claim.

## F. Controls

| control | result |
|---|---|
| certified Θ satisfies all 125 equations | ✓ |
| identity fails, and is not Θ-equivalent | ✓ |
| three shuffled non-equivalent permutations all fail | ✓ |
| `Aut` groups conjugate through Θ | ✓ |
| exact vs sampled survivor counts agree at m = 1, 2 | ✓ |
| invariant under simultaneous relabelling of all five sectors | ✓ |

## Claim boundary

Everything in B–E is exact integer combinatorics on the frozen tensors — no
model, no training, no duality claim. Part A is a correction to an earlier
comparison, not a new learning result. The alignment entropy and calibration
sizes describe *this* pair at `Q = 5`; nothing is claimed about scaling.

## Paper-level interpretation

Two things are worth carrying forward. First, the earlier "local features beat
orbit identities" reading was an artifact of comparing an MLP against ridge, and
under a matched model the ordering reverses — a reminder that this kind of
comparison is only informative when the model class is held fixed.

Second, and independent of any learning question: the certified bridge is
pinned by **3 exact observations** out of 125, against 5.9 bits of prior
alignment entropy, and greedy selection achieves that optimum while random
sampling needs 16. That is a clean statement about how much information the
level-rank correspondence actually carries per semantic observation, and it
holds whether or not any network can exploit it.
