# Phase 2 final interpretation (frozen)

17 September 2026.  Read from the leak-free results committed at `895739e`.
**No training was rerun and no number here was recomputed.**  Model selection was
by training error only; nothing below re-selects using held-out data.

**Principal verdict: `PHASE2_CLOSED_ADAPTIVE_SUBSPACE_NO_NEURAL_ADVANTAGE`.**

## 1. What the finite compression is, exactly

Two properties must never be conflated.

**CAR remains exact.**  `Gamma(Q_theta)` is induced by an isometry, so the
canonical anticommutation relations hold identically in the compressed Fock space
at every parameter value.  Recorded at every rank:

| check | value |
|---|---|
| `\|\|Q^T Q - I\|\|` | `0.0` |
| gauge-null, projector deviation under `O(m_-) x O(m_+)` | `1.9e-15` … `5.8e-15` |
| gauge-null, block relative deviation | `2.7e-15` … `5.2e-14` |

**The affine algebra does not survive.**  Scored on the mixed-mode relations that
carry the central term (same-sign relations are vacuous at these window sizes and
are counted separately, not scored):

| check | value, every rank |
|---|---|
| relative affine structure-constant residual | `1.0` |
| relative Schwinger/central residual | `1.0` |

Therefore the canonical wording, to be used verbatim in the manuscript:

> **Finite projectors define reduced-order approximations to observables of the
> exact affine CAR/Fock theory.  They are not finite exact WZW realizations.**

## 2. Adaptive-subspace result

Direct Grassmann adaptation improves the charged-block approximation at the
asymmetric tested ranks:

| configuration | Hardy | direct Grassmann | global oracle | `eta_direct` |
|---|---|---|---|---|
| su(2)_3, `m = 14` `(8,6)` | `0.6881` | `0.3278` | `0.1123` | **`0.626`** |
| su(2)_3, `m = 16` `(10,6)` | `0.5114` | `0.3098` | `0.2973` | **`0.942`** |

Random rank-`m` projectors at the same budget score `15.7`–`62.4`, so the task is
not trivially solvable.  At the flavour-symmetric ranks `(6,6)` every method,
including the global oracle, returns the Hardy value to four decimals — see the
Hardy grading-shell analysis for why.

## 3. Neural result

| configuration | O9 | `eta_O9` |
|---|---|---|
| su(2)_3, `m = 14` | `0.4372` | `0.436` |
| su(2)_3, `m = 16` | `0.2972` | `1.001` |

The `m = 16` figure is an **oracle-level match, not a neural advantage**, and must
not be reported as one.  Everything that stands alongside it:

* O9 carries `14544`–`17184` parameters against direct Grassmann's `576`–`768`,
  i.e. roughly **24x**;
* O9 never beats direct Grassmann by the preregistered 10% margin at any
  configuration (`0.2972` against `0.3098` at `m = 16` is a 4% difference);
* O9 **diverges on some seeds** — held-out `46.4` at `m = 12` and `16.6` at
  `m = 16` — where direct Grassmann never diverged on any seed;
* geometry-assisted O9 is worse than plain O9 at every configuration and
  catastrophic at the symmetric ranks (`23.47`, `57.96`);
* the O9 solution at `m = 16` reaches the oracle error from a geometrically
  distinct subspace (`|P_O9 - P_oracle| = 3.35` against
  `|P_direct - P_oracle| = 0.65`), so **functional equivalence can occur for
  geometrically distinct projectors** — an interesting fact about the loss
  landscape, not a property of the parameterisation.

Direct Grassmann is the more robust adaptive-subspace baseline.

## 4. Dual finite approximation

**`DUAL_TRAINING_DIFFERENT`.**  su(3)_2 moves only from `0.6538` to `0.6417`, and
its own global oracle reaches only `0.6216`: that side is *capacity* limited.
su(2)_3 moves from `0.6881` to `0.3278` against an oracle of `0.1123`: that side
is *optimisation* limited.

Interpretation, frozen:

> Exact duality of the target conformal blocks does not imply equivalence of the
> chosen finite compression families.

## 5. Cost

**`COST_ADVANTAGE_NOT_ESTABLISHED`.**  No compression claim is made.  The earlier
33–60% partial-cost figure is not reproduced by complete accounting and is not
revived.

## 6. Scope limits carried forward

* The reference observable is the exact affine-sewn block at the frozen
  descendant cutoff, read through the same regularised contraction as the
  compressed model, so every arm shares one target.  Its distance from the
  *certified* KZ block is the descendant truncation tail: `0.0019` on the first
  cross-ratio block rising to `0.3319` on the last, plus a readout bias of
  `4.3%`/`3.2%` (su(2)_3) and `0.12%`/`0.05%` (su(3)_2).
* Two ranks per side, one loss, one descendant cutoff per side (`N = 3` / `N = 2`),
  real Grassmannian chart.
* `eta` is meaningless where the denominator is degenerate: at su(3)_2 `(6,6)` the
  reported `1.034` sits on a denominator of `1.2e-4` and carries no information.
