# `level_rank_bridge_learning_v1`

Does the certified level-rank bridge help a network learn the orbit-fusion
computation? **On this pair, at this scale: no.** All three hypotheses are
`NOT_SUPPORTED`. No duality is claimed.

## A. Target audit

25 ordered orbit pairs per side → **15 distinct exact integer vectors**, values
in `{0,1,2}`, row sums in `{1,2,3,4,6}`, mean 1.8 nonzero components.

**The targets are not one-hot**, so this is multi-output regression and never
five-class classification. Rounding residual from the Verlinde floats `< 9e-16`.

L1 normalisation is **injective** (0 collisions), but the unnormalised vector
also carries the row sum, so it is the primary target.

The two sides' targets are **not** index-aligned. They agree exactly under the
certified bijection **Θ = (0,1,3,2,4)**:

```
f_L(u)_c = f_R(Θu)_{Θc}
```

That matters: an early version of this experiment used `identity` for the
bridge, which is a *wrong* alignment, and its EXACT_DUAL was consequently not
using the certified bridge at all. Fixed before the reported run.

## B. Pair datasets

| side | examples | units | local pairs/unit | minimal / full dim |
|---|---|---|---|---|
| SU(3)₄ | 225 | 25 | 9 | 3 / 7 |
| SU(4)₃ | 400 | 25 | 16 | 4 / 8 |

Splits stay frozen at the semantic orbit-pair level; standardisation is fit on
training rows only.

## C–F. Models and sweep

Ridge on the symmetric pair map, and a small MLP (side-specific encoders
`d→16`, symmetric pair map `p(z₁,z₂) = [z₁+z₂, z₁⊙z₂, |z₁−z₂|]`, head
`48→24→5`) with the architecture fixed before the sweep. 2 feature sets × 5
fractions × 5 split seeds × 5 init seeds × 5 regimes = 2250 MLP rows, 100 ridge
rows.

## G. Results — held-out semantic units, SU(3)₄, `full_local`

| regime | MAE (95% CI) | exact-vector acc | support acc |
|---|---|---|---|
| IND_L | 0.4146 ± 0.0132 | 0.260 | 0.262 |
| QUOT_L | 0.4208 ± 0.0121 | 0.234 | 0.236 |
| GEN_DUAL | 0.4171 ± 0.0132 | 0.246 | 0.251 |
| **EXACT_DUAL** | **0.4190 ± 0.0131** | 0.243 | 0.245 |
| IND_R (right) | 0.4140 ± 0.0111 | — | — |

Ridge: exact-vector accuracy 0.126 (left) and 0.076 (right), MAE ≈ 0.40.

**Every regime is within noise of every other.** The intervals overlap
substantially, and the ordering is not even consistent — `QUOT_L` and
`EXACT_DUAL` are marginally *worse* than plain `IND_L`.

For scale: mean target component is ≈ 0.48, so MAE ≈ 0.41 is only modestly
better than predicting the training mean. With 25 semantic units and genuinely
unseen held-out orbit pairs, no model here learns the fusion rule.

## H. Controls

| control | outcome |
|---|---|
| symmetric map ablation | ✓ residual 0.000 → 0.105 when symmetry removed |
| representative-level split | ✓ MAE 0.359 vs 0.396 — artificially optimistic, `LEAKAGE_CONTROL` only |
| feature-leakage test | ✓ still PASS |
| minimal vs full features | ✓ full 0.415 ± 0.013 beats minimal 0.433 ± 0.021 |
| adapter parameter budget | ✓ difference exactly 25, reported not hidden |
| both transfer directions | ✓ reported |
| **shuffled bridge permutation** | ✗ **does not degrade** (0.380 vs 0.397 honest) |

The last one is the informative failure. If the bridge carried signal, scrambling
Θ should hurt. It does not — which is exactly consistent with H3 being
unsupported, and it is the reason to read the null as a genuine null rather than
as a masked positive.

## I. Decision table

| hypothesis | verdict |
|---|---|
| H1 — bridge-aware training improves held-out SU(3)₄ error | **NOT_SUPPORTED** |
| H2 — SU(3)₄ reaches a fixed error at lower resource cost | **NOT_SUPPORTED** |
| H3 — certified bridge beats learned generic alignment | **NOT_SUPPORTED** |

Rule declared in advance: PASS requires the 95% intervals across all
(split seed, init seed) pairs to be disjoint in the stated direction. A single
split never decides. H2 additionally fails on its own terms: SU(3)₄ does not
reach lower error than SU(4)₃ (0.419 vs 0.414), so the cheaper side is not
buying accuracy even though it is genuinely cheaper (36 vs 48 multiplications).

## Claim boundary

One certified pair, 25 semantic units, one small fixed architecture, one
optimiser budget. A null here is evidence about *this* regime, not about
level-rank structure in general. The most likely explanation is simply that 25
units with 15 distinct targets is too little supervision for any of these
regimes to separate — the experiment is underpowered by construction, and the
honest reading is that it cannot currently distinguish the hypotheses rather
than that the bridge is useless.

## What would make this decisive

The binding constraint is semantic units, not model capacity. Either move to a
pair with more orbits, or change the target to something with more units per
theory — orbit *triples* would give 125 units from the same certified data.
Until the shuffled-bridge control actually degrades performance, no positive
bridge claim can be supported.
