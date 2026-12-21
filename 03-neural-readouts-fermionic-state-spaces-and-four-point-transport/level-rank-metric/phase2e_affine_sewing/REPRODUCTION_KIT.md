# Affine-sewing reproduction kit (for the same-theory collaborator)

17 September 2026.  CPU only, no network, nothing outside this repository.

## Why this exists

The same-theory handoff (`10b5034`) records:

> Its implementation was not found in the supplied files or fetched integration
> branch (`b97ae7a`), so those results have not been independently reproduced
> here.  The exact missing input is the newer affine module/Gram/Ward/$L_0$ source
> and frozen objects.

`b97ae7a` is Phase 2d and predates the affine-sewing implementation, which is why
it was not there.  The implementation is on the integration branch at **`ddc4906`**
(and unchanged at `895739e`).  That handoff also records frozen-pairing and
monodromy validation as *pending*; both are now certified, so the two
corresponding verdicts below are new relative to what you read.

## Exactly what was missing, and where it is

| requested input | file | what it provides |
|---|---|---|
| affine-module engine | `nnwzw/affine/algebra.py` | `sl(N)` matrix-unit basis, integer structure constants, trace form, reps, Casimir/conformal weights |
| | `nnwzw/affine/module.py` | PBW words, creators/annihilators, generalised Verma modules |
| Gram / null machinery | `nnwzw/affine/module.py` | `gram`, `normalised_gram`, `grade_projector`, `exact_gram_entry`, `singular_submodule_dimensions` |
| Ward recursion | `nnwzw/affine/sewing.py` | `primary_ket_coupling`, `primary_bra_coupling`, `ket_covectors`, `bra_covectors` |
| `L_0` propagation | `nnwzw/affine/module.py` | `sugawara_l0` (and `Representation.conformal_weight` for the primaries) |
| CAR/Fock cross-check | `nnwzw/affine/fock.py` | explicit six-fermion window; the Shapovalov Gram is checked against it |
| frozen KZ objects | `nnwzw/blocks/kz.py` (unmodified, `06aacac`) | `kz_system`, `integrate`, `su2_generators`, `su3_generators`, `KZ_SCALE` |
| frozen level-rank pairing | `nnwzw/blocks/transport.py` (unmodified, `06aacac`) | `solve_pairing`, `u1_factor`, `U1_EXPONENT_0/1`, `monodromy` |
| | `campaigns/phase2_test1_common_observable_v1/block_transport_map.json` | the frozen pairing matrix and its recorded residuals |
| monodromy / horizontality | `nnwzw/affine/monodromy.py` | `monodromy_arc`, `analytic_intertwining`, `eigenvalue_check` |
| frozen cross-ratio protocol | `campaigns/phase2_test1_common_observable_v1/cross_ratio_protocol.json` | interval `[0.1, 0.9]`, 161 nodes, five contiguous blocks |

Nothing in `nnwzw/blocks/`, `nnwzw/operator/` or `nnwzw/positivity/` was modified
by Phase 2e or 2f; the affine work is additive and lives in `nnwzw/affine/`.

## How to reproduce the five verdicts

```bash
git fetch origin integration/pre-discovery-levelrank-verifiers
git checkout ddc4906          # or 895739e; the affine package is identical
PYTHONPATH=. python3 scripts/reproduce_affine_sewing.py --compare --json repro.json
```

This recomputes, from the library alone:

* `AFFINE_CHANNEL_EXPONENTS_CERTIFIED`
* `AFFINE_SEWN_SU2_3_BLOCK_CERTIFIED`
* `AFFINE_SEWN_SU3_2_BLOCK_CERTIFIED`
* `AFFINE_SEWN_LEVEL_RANK_BLOCK_CERTIFIED`
* `MONODROMY_HARDENED`

It runs **no training and no cost measurement**, and writes nothing into any
frozen artifact.  `--compare` additionally checks the recomputed residuals
against the recorded ones in this directory.

`PYTHONPATH=. python3 -m pytest tests/test_phase2e_affine_sewing.py -q` runs the
22 independent tests, which recompute from the library rather than reading back
campaign artifacts.

## What you should see

| quantity | expected |
|---|---|
| channel exponents, su(2)_3 | `-3/10`, `+1/10`, from the Casimir alone |
| channel exponents, su(3)_2 | `-4/15`, `+2/15` |
| max KZ series residual, su(2)_3 (N = 8) | `5.5e-15` |
| max KZ series residual, su(3)_2 (N = 4) | `1.2e-15` |
| singlet projection residual | `< 1e-14` |
| null states vs integrability singular submodule | equal at every grade |
| pairing solution space dimension / deviation from frozen `P` | 1 / `0.0` |
| pairing invariant series tail on `j=1↔3bar`, `j=0↔6` | `1.8e-16`, `1.5e-16` |
| exponent sums on the two non-pairs | `+2/5`, `-2/5` (non-zero) |
| analytic monodromy intertwining residual | `6.1e-16` |
| arc-parameterised monodromy residual (1500 steps) | `2.7e-14` |
| frozen chord integrator residual | falls as exactly `1/n_steps`, ratio `1.99` per doubling |

## Two conventions worth flagging before you start

1. **Generator normalisation.**  The certified basis uses `tr(T^aT^b) = delta/2`
   while the KZ connection is written for `delta`; `KZ_SCALE = 2` in
   `nnwzw/blocks/kz.py` absorbs this and is fixed separately on each side by that
   side's own `h_p - h_1 - h_2`.  No duality input is used to set it.
2. **External index placement.**  Every external index is the *source* basis of
   an intertwiner and so carries the transposed action; `SewnBlock.to_basis`
   transforms external legs with `M^{-T}`, and the sewn tensors are returned in
   `(mu3, mu4, mu1, mu2)` order while the frozen singlet basis is built on
   `(mu1, mu2, mu3, mu4)`.  Getting either of these wrong produces a block that
   is nonzero but fails the KZ recursion at grade 1 and above; both cost me a
   debugging cycle and are asserted in the tests.

## What this kit does *not* contain

No same-theory protocol, script or artifact is touched.  Nothing here asks you to
rerun same-theory training or the CPU cost measurement, and no bridge is refitted
from target block values.  The charged-training results of `895739e` are a
separate campaign and are not part of this reproduction request.
