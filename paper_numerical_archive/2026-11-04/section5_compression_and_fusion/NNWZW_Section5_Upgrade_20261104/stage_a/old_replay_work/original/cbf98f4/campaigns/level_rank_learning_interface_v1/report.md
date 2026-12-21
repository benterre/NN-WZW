# `level_rank_learning_interface_v1`

A frozen, leakage-free dataset for a later bridge-distillation experiment on the
certified pair **SU(3)₄ ↔ SU(4)₃**. No learner is trained here and no duality is
claimed — this is dataset construction only.

## 1. Certification reconfirmed

| gate | result |
|---|---|
| affine currents | **PASS** — 170 rows across both theories, all `PASS` or `PASS_NEGATIVE_CONTROL` |
| full primary alcove | **PASS** — 15/15 and 20/20 readouts implemented, both `CERTIFIED` |
| cominimal orbit map | **PASS** — well-defined and bijective |
| orbit fusion | **PASS** — 125 triples, 0 mismatches |

Backend label `SUN_LEVEL_RANK_COMINIMAL_FUSION_CERTIFIED`. Four source artifacts
pinned by sha256 in `manifest.json`.

Negative controls are certified by *failing* their target and the backend
records that as `PASS_NEGATIVE_CONTROL`; treating those as failures is what a
naive `status == "PASS"` check does, so the gate accepts both explicitly.

## 2. Capacity profile — derived, not hard-coded

| quantity | SU(3)₄ | SU(4)₃ | source |
|---|---|---|---|
| primitive channels | **24** | **24** | `2NK` |
| current width | **8** | **15** | `N²−1` |
| tensorized multiplications | **36** | **48** | `N²K` |
| local primary counts | **15** | **20** | backend alcove |
| cominimal orbit counts | **5** | **5** | backend orbit decomposition |
| representatives per orbit | **3** | **4** | orbit sizes, uniform |

All six match the declared values. The first three come from the capacity
module; the last three from the frozen backend's own orbit decomposition.

## 3. Architecture-native features — local only

Built in `nnwzw/interface/level_rank_features.py` from a primary's own Dynkin
labels. A test parses that module and asserts that no import or identifier
mentions fusion, orbits, modular data, quantum dimensions, the level-rank map,
or any target — the constructor is structurally unable to see a label.

| set | contents | SU(3)₄ dim | SU(4)₃ dim |
|---|---|---|---|
| `minimal_local` | Cartan eigenvalues, conformal weight | **3** | **4** |
| `full_local` | + affine label, rep dimension, `C₂`, Dynkin index | **7** | **8** |

Provenance: Cartan eigenvalues are the Dynkin labels; the affine label
`λ₀ = K − Σλᵢ` is the simple-root/affine-node datum; dimension, `C₂` and the
Dynkin index are traces of the certified `t_λ` matrices; `h = C₂/(2(K+N))` is
the current-primary conformal weight. Spot-checked against known values —
su(3) adjoint `dim 8, C₂ = 6, h = 3/7`; su(4) fundamental `dim 4`.

**Collapse audit: no accidental collapse.** All four (side × set) matrices are
injective on the certified primaries — 15 distinct rows on the left, 20 on the
right, in both feature sets. Nothing is reported as collapsed because nothing
is.

## 4. Semantic targets — backend only, kept separate

Constructed in the runner, never in the feature module:

* **orbit id** per primary, from the backend's simple-current orbit decomposition;
* **5-component normalized orbit-fusion vector** for each of the 25 ordered
  orbit pairs, per side;
* **exact level-rank map**, a bijection on the 5 orbits, derived through the
  backend's own `_canonicalize_transpose_to_su_weight` and reduced to the dual
  simple-current orbit.

The Verlinde formula returns floats, so a genuinely zero coefficient can come
back as `−10⁻¹⁶`. The vectors are rounded to the integer multiplicities and the
rounding residual is recorded and asserted below `10⁻⁶` rather than assumed.

## 5. Leakage-safe splits

The split unit is the **ordered semantic orbit pair** `(a,b)` — 25 units — never
a local representative. 5 seeds × 5 fractions (20/40/60/80/100%) = 25
deterministic assignments.

Audited: every assignment is train/test disjoint, and **zero representatives of
a held-out orbit pair enter training**. At 100% the test set is empty by
construction; at 20% training sees 5 of 25 units.

## Dataset

```
left  (SU(3)_4):  15 primaries   minimal 15x3   full 15x7
right (SU(4)_3):  20 primaries   minimal 20x4   full 20x8
targets:          5 orbits/side, 25 ordered pairs/side, bijective 5<->5 map
splits:           25 assignments
```

## Claim boundary

Dataset construction only. Nothing is trained, no duality is claimed, and no
statement is made about learnability. The features are local by construction and
by test; the targets are backend semantics. The audit reads the unversioned
`nnwzw_experiments` tree, pinned by sha256 — those sources are not themselves
under version control.
