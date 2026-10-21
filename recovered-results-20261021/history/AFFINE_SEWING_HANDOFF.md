# Collaborator handoff: reproducing the affine-sewing closure

17 September 2026.  Self-contained.  **CPU only, no GPU, no network, no training,
no write access to any frozen artifact.**

## Your report remains historically correct

`level-rank-metric/same_theory/` (commit `10b5034`) records:

> Its implementation was not found in the supplied files or fetched integration
> branch (`b97ae7a`), so those results have not been independently reproduced
> here.

That is accurate and should not be edited.  `b97ae7a` is Phase 2d and **predates**
the affine-sewing implementation, so it genuinely was not there.  The
implementation landed at `ddc4906`.  Nothing in your report is being revised by
this handoff; if your reproduction succeeds, the correct response is a **dated
addendum**, not an in-place change to any existing claim.

Two validations your report lists as pending have since closed at `ddc4906`:
frozen-pairing and monodromy.  They are two of the five verdicts below.

## One command

```bash
git fetch origin integration/pre-discovery-levelrank-verifiers
git checkout ddc4906          # or any later commit on that line; nnwzw/affine/ is unchanged
PYTHONPATH=. python3 scripts/reproduce_affine_sewing.py --compare --json repro.json
```

Dependencies: `numpy`, `scipy`.  No `torch` is needed for this script.
**Runtime class: minutes** (a few minutes single-core; the dominant cost is the
`N = 8` su(2)_3 Gram).  Peak memory is well under 1 GB.

Expected final line: `ALL FIVE REPRODUCED`.

## The five verdicts

* `AFFINE_CHANNEL_EXPONENTS_CERTIFIED`
* `AFFINE_SEWN_SU2_3_BLOCK_CERTIFIED`
* `AFFINE_SEWN_SU3_2_BLOCK_CERTIFIED`
* `AFFINE_SEWN_LEVEL_RANK_BLOCK_CERTIFIED`
* `MONODROMY_HARDENED`

## Exact source paths and expected hashes

`sha256`, first 16 hex characters, at `ddc4906`/`895739e` (identical at both):

| path | sha256[:16] |
|---|---|
| `nnwzw/affine/__init__.py` | `fdbda7e82734b015` |
| `nnwzw/affine/algebra.py` | `8c4d8e67770b12d6` |
| `nnwzw/affine/module.py` | `ea281cce465f99d1` |
| `nnwzw/affine/sewing.py` | `986cbbdff106b392` |
| `nnwzw/affine/fock.py` | `0847d38c7b7d5436` |
| `nnwzw/affine/monodromy.py` | `0149b0e96d752908` |
| `nnwzw/affine/skew_howe.py` | `7e280ea0f0974ca2` |
| `nnwzw/blocks/kz.py` | `6fadbbfd02867e17` |
| `nnwzw/blocks/transport.py` | `834d08e5f8684dcd` |
| `nnwzw/capacity/level_rank_capacity.py` | `f4c6ef4ef09f1db8` |
| `scripts/reproduce_affine_sewing.py` | `4c5c2b6d84c042d3` |
| `campaigns/phase2_test1_common_observable_v1/cross_ratio_protocol.json` | `aa537c7f33768cf5` |
| `campaigns/phase2_test1_common_observable_v1/block_transport_map.json` | `ce7015ce836aaa23` |
| `campaigns/phase2_test1_common_observable_v1/kz_su2_3.json` | `df43e3efc4147e5d` |
| `campaigns/phase2_test1_common_observable_v1/kz_su3_2.json` | `67ad3fbfb8bd61a9` |
| `level-rank-metric/phase2e_affine_sewing/AFFINE_SEWING_VERDICTS.json` | `a0e0d6fb95bd1e64` |
| `level-rank-metric/phase2e_affine_sewing/level_rank_sewing.json` | `68fd342a057e7396` |

The first ten rows are the sources you asked for: affine module engine
(`algebra.py`, `module.py`), Gram/null machinery (`module.py`: `gram`,
`normalised_gram`, `grade_projector`, `exact_gram_entry`,
`singular_submodule_dimensions`), Ward recursion (`sewing.py`), `L_0`
propagation (`module.py`: `sugawara_l0`), the CAR/Fock cross-check (`fock.py`),
the monodromy/horizontality objects (`monodromy.py`), and the two **unmodified**
frozen modules `blocks/kz.py` and `blocks/transport.py` (both at `06aacac`).

The remaining rows are frozen inputs the script reads and never writes.

## What you should see

| quantity | expected |
|---|---|
| su(2)_3 channel exponents | `-3/10`, `+1/10` (from the Casimir alone) |
| su(3)_2 channel exponents | `-4/15`, `+2/15` |
| relative channel exponent | `2/5` on both sides |
| su(2)_3 max KZ series residual (`N = 8`) | `~5.5e-15` |
| su(3)_2 max KZ series residual (`N = 4`) | `~1.2e-15` |
| singlet projection residual | `< 1e-14` |
| Gram kernel vs integrability singular submodule | equal at every grade |
| pairing solution-space dimension / deviation from the frozen `P` | `1` / `0.0` |
| pairing invariant series tail, `j=1↔3bar` and `j=0↔6` | `~1.8e-16`, `~1.5e-16` |
| exponent sums on the two non-pairs | `+2/5`, `-2/5` (non-zero) |
| analytic monodromy/horizontality residual | `~6.07e-16` |
| arc-parameterised monodromy residual (1500 steps) | `~2.7e-14` |
| frozen chord integrator | residual falls as exactly `1/n_steps`, ratio `1.99` per doubling |

`--compare` checks the recomputed residuals against the recorded artifacts in
`level-rank-metric/phase2e_affine_sewing/` and reports
`matches_recorded_verdicts`.

## Two conventions to read before you start

Both cost me a debugging cycle and are now asserted in
`tests/test_phase2e_affine_sewing.py`:

1. **Generator normalisation.**  The certified basis uses `tr(T^aT^b) = delta/2`
   while KZ is written for `delta`.  `KZ_SCALE = 2` in `nnwzw/blocks/kz.py`
   absorbs it, fixed separately on each side by that side's own
   `h_p - h_1 - h_2`.  No duality input sets it.
2. **External index placement.**  Every external index is the *source* basis of an
   intertwiner and carries the transposed action.  `SewnBlock.to_basis`
   transforms external legs with `M^{-T}`, and the sewn tensors come back in
   `(mu3, mu4, mu1, mu2)` order while the frozen singlet basis is built on
   `(mu1, mu2, mu3, mu4)`.  Getting either wrong gives a block that is nonzero but
   fails the KZ recursion from grade one — it looks like a physics failure and is
   not.

## Scope of this request

This is reproduction, not a new experiment.  **Do not** rerun same-theory training
or the CPU cost measurement; nothing here asks for it and nothing here depends on
it.  The Phase 2f charged-training results (`895739e`) are a separate campaign and
are explicitly **not** part of this request.  No bridge is to be refitted from
target block values.

If reproduction succeeds, please reply with `repro.json` and we will add a dated
addendum recording independent confirmation.  Until then the project state
records `INDEPENDENT_AFFINE_SEWING_REPRODUCTION = PENDING`, and no document
claims independent verification.
