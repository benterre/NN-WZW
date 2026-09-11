# AG5 — Breaking the Primitive-Budget Confound

**Purpose.** AG4 left one binding limitation: within the eight-theory atlas the
certified level-rank pairs were **exactly** the equal-`2NK` pairs, so duality
could not be disentangled from equal primitive budget. AG5 adds the smallest
possible controlled extension — SU(2)_6 and SU(6)_2 — and nothing else.

**Verdicts (independent):**

| Question | Verdict |
|---|---|
| Equal-budget separation (AG5.4) | **`EQUAL_BUDGET_SEPARATION_PASS`** |
| Primitive-budget confound | **`PRIMITIVE_BUDGET_CONFOUND_BROKEN`** |
| Two-axis architecture picture | **`TWO_AXIS_ARCHITECTURE_PICTURE_SUPPORTED`** |

`Delta_budget = 0.19725`. No new metric, no training, no manuscript change.
AG0–AG4 artifacts are untouched; AG5 writes only inside `ag5/`.

---

## AG5.1 — The two new theories

Both load from the existing frozen backend with no new machinery.

| | SU(2)_6 | SU(6)_2 |
|---|---|---|
| primaries | 7 | 21 |
| semantic sectors Q | 4 | 4 |
| orbit sizes | `[2,2,2,1]` | `[6,6,6,3]` |
| simple-current order | 2 | 6 |
| action free? | **no** (fixed point) | **no** (stabilised orbit) |
| screening rank | 1 | 5 |
| `2NK` | 24 | 24 |

Verified: `S` unitary and symmetric; `|S_ab|^2` non-negative with rows summing to
1 (max deviation `2.2e-16`); phase invariance under `S -> D_r S D_c` (deviation
`0` across 5 seeds while `S` itself changes); orbit rows normalised despite
unequal orbit sizes; quantum dimensions matching the backend convention.

Both theories have a **non-free** simple-current action. The orbit-size measures
nevertheless coincide, `[2,2,2,1]/7 = [6,6,6,3]/21 = [2/7,2/7,2/7,1/7]`, which is
what makes the measured GW comparison meaningful without any padding.

**Transpose bridge.** `Theta = (0,1,2,3)` for SU(2)_6 ↔ SU(6)_2, obtained from the
backend's own transpose canonicalisation of the weights. It **intertwines the
orbit-fusion tensor exactly** (max Verlinde rounding residual `6.7e-15`). A test
asserts the bridge is not inferred from any semantic distance.

**Neural primary certification (reported separately, not required).** Extending
it was cheap: the frozen script exposes a generic `_certify_theory(N, K)`, called
directly without invoking `run_experiment`, so no frozen backend CSV was
rewritten (verified by hashing the backend outputs directory before and after).

| | final label | weights | max current-primary residual |
|---|---|---|---|
| SU(2)_6 | `SUN_NEURAL_PRIMARY_SECTOR_CERTIFIED` | 7 | `1.41e-14` |
| SU(6)_2 | `SUN_NEURAL_PRIMARY_SECTOR_CERTIFIED` | 21 | `1.28e-14` |

Both with `simple_current_primary_action_status = PASS` and
`negative_controls_status = PASS_NEGATIVE_CONTROL`. No new assumptions were
introduced. AG5's claims do not depend on this result.

## AG5.2 — Frozen block B12

`B12 = { SU(2)_6, SU(6)_2, SU(3)_4, SU(4)_3 }`, all with `2NK = 24` (verified).
Six unordered edges, membership and labelling **declared in the runner before any
distance is computed**:

* dual: `SU(2)_6|SU(6)_2`, `SU(3)_4|SU(4)_3`
* equal-budget non-dual controls: `SU(2)_6|SU(3)_4`, `SU(2)_6|SU(4)_3`,
  `SU(6)_2|SU(3)_4`, `SU(6)_2|SU(4)_3`

Tolerance `1e-10` is the value the frozen AG4 test suite already uses, declared
before results and not tuned afterwards.

## AG5.3 / AG5.4 — The six equal-budget edges

| edge | relation | Δbudget | scr FULL | scr SHAPE | scr SCALE | **D_sem** | Q |
|---|---|---|---|---|---|---|---|
| SU(2)_6 \| SU(6)_2 | **DUAL** | 0 | 0.8660 | 4.0000 | 1.0000 | **5.6e-16** | 4,4 |
| SU(3)_4 \| SU(4)_3 | **DUAL** | 0 | 0.2020 | 0.7500 | 0.2857 | **2.8e-17** | 5,5 |
| SU(2)_6 \| SU(3)_4 | control | 0 | 0.1071 | 1.0000 | 0.3214 | 0.19725 | 4,5 |
| SU(2)_6 \| SU(4)_3 | control | 0 | 0.3683 | 2.0000 | 0.6071 | 0.19725 | 4,5 |
| SU(6)_2 \| SU(4)_3 | control | 0 | 0.5826 | 1.1381 | 0.3929 | 0.19725 | 4,5 |
| SU(6)_2 \| SU(3)_4 | control | 0 | 0.7209 | 2.2500 | 0.6786 | 0.19725 | 4,5 |

All distances use the frozen AG4 definitions. Solvers: exact permutation
enumeration for the equal-marginal cases, exact transport-polytope vertex
enumeration otherwise. **No padding anywhere**, and no interior coupling beat the
vertex optimum on any edge.

**Primary falsifiable test — all three predeclared conditions hold:**

1. both dual edges have `D_sem <= 1e-10` ✓
2. every equal-budget non-dual edge has `D_sem > 1e-10` ✓
3. `Delta_budget = min(control) - max(dual) = 0.19725 - 5.6e-16 = 0.19725 > 0` ✓

→ **`EQUAL_BUDGET_SEPARATION_PASS`**

At fixed primitive budget, semantic distance vanishes **only** on the certified
level-rank edges. Primitive budget is therefore no longer a sufficient
explanation, and the AG4 confound is broken.

## AG5.5 — Local inequivalence

Both dual edges have `D_screening > 0`: they are genuinely locally distinct.
Screening ranks match the predeclared values exactly — SU(2)_6: 1, SU(6)_2: 5,
SU(3)_4: 2, SU(4)_3: 3.

Descriptive only, `E_LR(A,B) = D_screening(A,B)` on dual edges:
`E_LR(SU(2)_6, SU(6)_2) = 0.8660`, `E_LR(SU(3)_4, SU(4)_3) = 0.2020`.

**Local distance is not a duality classifier, and is not expected to be.** The
ordering interleaves: the control `SU(6)_2|SU(3)_4` at `0.7209` sits strictly
between the two dual edges at `0.2020` and `0.8660`, and the control
`SU(2)_6|SU(3)_4` at `0.1071` is closer than either. A test asserts this
interleaving, so any future change that made local distance separate dual from
non-dual would fail loudly.

## AG5.6 — Two-axis classification

x = local screening distance, y = semantic modular distance:

* **local ≈ 0, semantic ≈ 0** — reparameterization-like: *none observed*;
* **local > 0, semantic ≈ 0** — semantically equivalent / dual-like: **exactly the
  four certified level-rank edges** across both blocks;
* **local > 0, semantic > 0** — ordinarily distinct: **all eight non-dual
  controls** across both blocks.

No edge fell in the unexpected quadrant (local ≈ 0 with semantic > 0). The
classification is exactly aligned with certified-dual membership and required no
composite scalar → **`TWO_AXIS_ARCHITECTURE_PICTURE_SUPPORTED`**.

## AG5.7 — The frozen `N+K = 7` block (interpretation only)

Read from frozen AG4 outputs; **AG4 was not re-run**. Block
`{ SU(2)_5, SU(5)_2, SU(3)_4, SU(4)_3 }`, every theory with `N+K = 7`:

| edge | relation | D_local | D_sem |
|---|---|---|---|
| SU(2)_5 \| SU(5)_2 | DUAL | 0.6934 | **0** |
| SU(3)_4 \| SU(4)_3 | DUAL | 0.2020 | **0** |
| SU(2)_5 \| SU(3)_4 | control | 0.1429 | 0.1722 |
| SU(4)_3 \| SU(5)_2 | control | 0.2311 | 0.1722 |
| SU(2)_5 \| SU(4)_3 | control | 0.4041 | 0.1722 |
| SU(3)_4 \| SU(5)_2 | control | 0.4623 | 0.1722 |

Both dual edges are semantically zero; all four same-`N+K` controls are
semantically positive. Local distances again interleave (controls span
`0.143–0.462`, duals sit at `0.202` and `0.693`), so **local-distance ordering is
not a duality classifier** in this block either.

This also explains the AG4 `N+K`-matched stratum failure narrowly: that stratum
failed on *rank-contraction magnitude*, a `C_rank` statistic, while the semantic
distance itself separates duals from controls perfectly in the same block. The
AG4 `DUALITY_CONTRACTION_MIXED` verdict should be read as "contraction magnitude
is not exceptional in every matched stratum", not as failure of local-to-semantic
contraction.

## AG5.8 — Verdicts

**`PRIMITIVE_BUDGET_CONFOUND_BROKEN`** — at fixed `2NK = 24`, semantic distance
vanishes only on certified level-rank edges, with `Delta_budget = 0.19725`.

**`TWO_AXIS_ARCHITECTURE_PICTURE_SUPPORTED`** — every edge across both blocks
falls into the dual-like or ordinarily-distinct quadrant, with dual-like
membership exactly the certified level-rank edges.

`DUALITY_CONTRACTION_PRESENT` is **not** revived as the main criterion.

## Scope and limits

* Four theories, six edges, two of them dual. This is a controlled block, not a
  census, and no scaling law is claimed.
* `D_sem = 0` on dual edges verifies level-rank duality of the quotient modular
  data. That is a known theorem; the contribution here is that it now holds at
  **fixed primitive budget**, where equal-`2NK` non-dual controls exist and are
  all semantically positive.
* All four controls share the same `D_sem = 0.19725` because SU(2)_6 ≅ SU(6)_2 and
  SU(3)_4 ≅ SU(4)_3 semantically, so every cross edge measures the same distance
  between two isometry classes. This is a consequence of the structure, not an
  independent four-fold confirmation.

## Artifacts

`equal_budget_block.json`, `equal_budget_distances.csv`, `budget_separation.json`,
`two_axis_atlas.csv`, `SUMMARY.json`, `two_axis_local_vs_semantic.png`.

Runner: `scripts/run_architecture_geometry_ag5.py` (`--certify` to re-run the
neural primary certification, ~4 min).

## Stop condition

AG5 stops after this four-theory block. No SU(2)_9 / SU(3)_6 extension, no broad
census, no new distance metric, no ML training, no manuscript change.
