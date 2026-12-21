# Phase 2 closure — affine-sewn charged block and finite-resource training

## Principal verdict

`PHASE2_CLOSED_ADAPTIVE_SUBSPACE_NO_NEURAL_ADVANTAGE`

## Closure conditions

| condition | met |
|---|---|
| 1 affine channel exponents | yes |
| 2 descendant sewing converges | yes |
| 3 frozen pairing recovered | yes |
| 4 compression by second quantisation | yes |
| 5 adaptive method optimised and held out | yes |
| 6 direct vs o9 distinction explicit | yes |
| 7 complete resource accounting | yes |

## Gate verdicts

| gate | verdict |
|---|---|
| S0 | `FINITE_L_LOCAL_WEDGE_BACKGROUND_NO_GO` |
| S5 | `AFFINE_CHANNEL_EXPONENTS_CERTIFIED` |
| S6 | `AFFINE_SEWN_SU2_3_BLOCK_CERTIFIED` |
| S7 | `AFFINE_SEWN_SU3_2_BLOCK_CERTIFIED` |
| S8 | `AFFINE_SEWN_LEVEL_RANK_BLOCK_CERTIFIED` |
| S9 | `MONODROMY_HARDENED` |
| charged_direct_grassmann | `CHARGED_DIRECT_GRASSMANN_LEARNS` |
| charged_o9_geometry_assisted | `CHARGED_O9_GEOMETRY_ASSISTED_LEARNS` |
| charged_o9_parameter_training | `CHARGED_O9_PARAMETER_TRAINING_LEARNS` |
| cost | `COST_ADVANTAGE_NOT_ESTABLISHED` |
| dual_training | `DUAL_TRAINING_DIFFERENT` |
| equation_informed_arm | `NOT_RUN` |
| neural_value | `ADAPTIVE_SUBSPACE_ONLY_NO_NEURAL_ADVANTAGE` |

## Trainability per configuration

| config | rank m | Hardy held-out | direct | O9 | O9+geometry | global oracle | eta(direct) | eta(O9) |
|---|---|---|---|---|---|---|---|---|
| su2_3_m10+6 | 16 | 0.5114 | 0.3098 | 0.2972 | 0.4457 | 0.2973 | 0.9419 | 1.0006 |
| su2_3_m6+6 | 12 | 0.1543 | 0.1543 | 0.1543 | 23.4696 | 0.1543 | n/a | n/a |
| su2_3_m8+6 | 14 | 0.6881 | 0.3278 | 0.4372 | 0.6222 | 0.1123 | 0.6258 | 0.4357 |
| su3_2_m6+6 | 12 | 0.4886 | 0.4885 | 0.4886 | 57.9614 | 0.4885 | 1.0343 | 0.0000 |
| su3_2_m8+6 | 14 | 0.6538 | 0.6417 | 0.6538 | 0.7077 | 0.6216 | 0.3775 | -0.0002 |

## Resources

| config | direct parameters | O9 parameters | accessible tangent rank | Fock states | setup s |
|---|---|---|---|---|---|
| su2_3_m10+6 | 768 | 17184 | 380 | 1610 | 1.9 |
| su2_3_m6+6 | 576 | 14544 | 252 | 480 | 0.5 |
| su2_3_m8+6 | 672 | 15996 | 320 | 931 | 0.6 |
| su3_2_m6+6 | 576 | 14544 | 252 | 360 | 0.3 |
| su3_2_m8+6 | 672 | 15996 | 320 | 595 | 0.3 |

## Preserved trainability record (do not restate more strongly)

Adaptive gain, asymmetric SU(2)_3 ranks:

* `eta_direct = 0.626` (m = 14) and `0.942` (m = 16);
* `eta_O9 = 0.436` (m = 14) and `1.001` (m = 16).

Negative neural conclusion, all of which stand together:

* O9 uses roughly 24x more parameters than direct Grassmann (14544-17184 against 576-768);
* O9 is less stable, and diverges on some seeds (held-out 46.4 at m = 12 and 16.6 at m = 16) where direct Grassmann never did;
* geometry-assisted O9 does not improve the overall picture and is worse than plain O9 at every configuration;
* direct Grassmann is the more robust adaptive-subspace baseline.

The `m = 16` result that O9 reaches `0.2972` against a global-oracle `0.2973` is an oracle *match*, reached from a geometrically distinct subspace (`|P_O9 - P_oracle| = 3.35` against `|P_direct - P_oracle| = 0.65`).  It must not be restated as a neural advantage: direct Grassmann reaches `0.3098` at the same rank, which is within the preregistered 10% margin, and O9 pays ~24x the parameters and loses two of three seeds to divergence.

No compression claim is made and no cost advantage is asserted; the earlier 33-60% partial-cost figure is not revived.

## Readings that must not be taken at face value

* `CHARGED_O9_GEOMETRY_ASSISTED_LEARNS` is what the preregistered criterion
  returns, but only because one configuration (su(2)_3, `m = 16`) lands at
  `0.4457` against a Hardy value of `0.5114`.  Geometry-assisted O9 is **worse
  than plain O9 at every configuration** and is catastrophic at the
  flavour-symmetric ranks (`23.47` and `57.96`), where lifting a perturbed chart
  back into O9 parameters cannot return to the critical point.  The label is
  reported because the criterion was fixed in advance; it is not evidence that
  the geometry-assisted route helps.
* `eta_direct = 1.034` for su(3)_2 at `m = 12` is computed on a denominator of
  `1.2e-4` (Hardy `0.48858` versus oracle `0.48846`).  It carries no information;
  at the flavour-symmetric ranks the canonical truncation and the global oracle
  are the same point, so `eta` is undefined in substance even where it is
  numerically finite.
* The reference observable is the exact affine-sewn block at the frozen
  descendant cutoff, read through the same regularised contraction as the
  compressed model.  Its distance from the *certified* KZ block is the descendant
  truncation tail: `0.0019` on the first cross-ratio block rising to `0.3319` on
  the last, plus a readout bias of `4.3%` / `3.2%` (su(2)_3) and `0.12%` / `0.05%`
  (su(3)_2).  The suggested `E_ref < 1e-7` was not attainable at a Fock window
  that also admits a compressed model, so the declared fallback was used and the
  per-block figures are reported instead of a single summary number.

## Status of the compressed object (frozen interpretation)

Two things must not be conflated.

* **CAR after compression: exact.**  ``Gamma(Q_theta)`` is induced by an isometry,
  so the canonical anticommutation relations hold identically in the compressed
  Fock space for every parameter value.  Measured: ``||Q^T Q - I|| = 0.0`` at every
  rank, and the ``O(m_-) x O(m_+)`` gauge-null certificate holds to ``3e-15`` on the
  projector and ``5e-14`` on the block.
* **Affine/WZW algebra after compression: destroyed.**  The compressed current
  modes have relative affine structure-constant residual ``1`` and relative
  Schwinger/central residual ``1`` at every rank, scored on the mixed-mode
  relations that carry the central term.

Therefore, stated explicitly and without qualification:

> **Finite-rank projectors are reduced-order approximations to observables of the
> exact affine CAR/Fock theory; they are not finite exact WZW realizations.**

Every trainability number below is a statement about approximation quality of a
reduced-order model, not about a finite exact conformal field theory.

## What compression destroys

At every rank the compressed current modes fail the affine relations completely:
structure-constant residual `1.000` and Schwinger-term residual `1.000`, scored
over the mixed-mode relations that actually carry the central term (same-sign
relations are vacuous at these window sizes and are counted, not scored).  CAR
itself stays exact — `||Q^T Q - I|| = 0.0` — and the gauge-null certificate holds
to `3e-15` on the projector and `5e-14` on the block.  So the compressed theory
is an exact free-fermion theory that is *not* an affine one, and the block it
produces is an approximation whose quality is measured, not assumed.
