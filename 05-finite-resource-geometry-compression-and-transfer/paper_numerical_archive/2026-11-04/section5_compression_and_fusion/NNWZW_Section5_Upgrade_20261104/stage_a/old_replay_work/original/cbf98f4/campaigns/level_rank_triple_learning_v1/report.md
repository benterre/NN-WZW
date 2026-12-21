# `level_rank_triple_learning_v1` — PARTIAL

Parts A–C are complete. **Parts D–H were not run**: the five-regime sweep
(300 trainings × 500 epochs over 3375 + 8000 examples) exceeded the session
budget. No bridge interpretation is made, and H1/H2/H3 are `NOT_EVALUATED`.

## A. Exact triple target

All 125 semantic triples constructed from the frozen backend. The certified
relation holds **exactly**:

```
M_L(a,b,c) = M_R(Θa, Θb, Θc)   for all 125,   Θ = (0,1,3,2,4)
```

| | |
|---|---|
| semantic triples | 125 |
| distinct target values | {0, 1, 2} |
| value counts | 0 → 72, 1 → 52, 2 → 1 |
| sparsity (zero fraction) | 0.576 |
| max Verlinde rounding residual | 1.3 × 10⁻¹⁵ |

Ground truth is exact integers. Note the target is a **scalar** per triple, not
a 5-vector — the triple index already carries the third orbit label.

## B. Local triple datasets

| side | examples | expected | per unit |
|---|---|---|---|
| SU(3)₄ | **3375** | 125 × 3³ | 27 |
| SU(4)₃ | **8000** | 125 × 4³ | 64 |

Split by semantic triple only, 20/40/60/80% × 5 deterministic seeds, with every
orbit label required to appear in training. Mean-predictor MAE on the left is
**0.4977** — the bar the learnability gate has to clear.

## C. Learnability gate — `LOCAL_TASK_LEARNABLE`

Held-out semantic triples, SU(3)₄, ridge unless noted:

| input | MAE |
|---|---|
| CONSTANT (train mean) | 0.4981 |
| ORBIT_ID (exact 5-way orbit identities) | 0.3900 |
| PRIMARY_ID (one-hot local primaries) | 0.3902 |
| LOCAL (architecture-native), ridge | 0.3793 |
| **LOCAL, MLP** | **0.3407** |

Rule declared in advance: LOCAL must beat CONSTANT by more than 0.02 MAE, below
its lower confidence bound. It does, by a wide margin — **the gate passes.**

The interesting detail is that LOCAL beats ORBIT_ID. Handing the model the exact
orbit identities is *worse* than giving it the architecture-native local
features, which carry graded information the one-hots discard. That is a real
result about the feature construction and it did not require the bridge.

Contrast with the pair experiment, where the same gate would have failed: there,
MAE 0.41 against a 0.48 mean-predictor was not a material margin. Moving from 25
units to 125 is what made the local task learnable — which was the stated reason
for this mission.

## D–H. Not run

The regime sweep, the bridge-sensitivity gate, and the hypotheses were not
reached. Per the mission's own rule, H1/H2/H3 may not be evaluated until the
shuffled-Θ gate passes, so nothing is inferred. The stage-2 driver
(`scripts/run_triple_bridge_stage2.py`) is committed and complete — including
the corrected bridge backpropagation through both towers, the certified Θ, the
fixed wrong permutation for `SHUFFLED_DUAL`, and all eight controls — it simply
needs a longer run.

## Claim boundary

Established: the Θ relation on all 125 triples, the dataset construction, and
that the local task is learnable at this scale. Not established: anything about
whether the bridge helps. The previous campaign's null stands unrevised.

## Resuming

Run `scripts/run_triple_bridge_stage2.py` to completion — roughly 1–2 hours as
written. The first thing to read is the bridge-sensitivity gate: if shuffled Θ
does not beat honest Θ, the answer is `BRIDGE_SIGNAL_NOT_IDENTIFIED` again and
the hypotheses stay unevaluated, exactly as in the pair experiment.
