# Addendum to the same-theory WZW comparison report

**17 September 2026.**  This is an addendum, not a revision.  Nothing in
`level-rank-metric/same_theory/` (commit `10b5034`) is altered, and none of its
conclusions, numbers or protocols are restated here in changed form.

## What this addendum is about

The same-theory report closes with an open dependency:

> Your newer affine-sewing report was read and supersedes the earlier finite
> local-wedge obstruction.  It reports successful independently sewn KZ checks
> after the transpose correction, while frozen-pairing/monodromy validation
> remains pending in that report.  Its implementation was not found in the
> supplied files or fetched integration branch (`b97ae7a`), so those results have
> not been independently reproduced here.  The exact missing input is the newer
> affine module/Gram/Ward/$L_0$ source and frozen objects.

Two things have changed since that was written.

### 1. The implementation has been supplied

`b97ae7a` is Phase 2d and predates the affine-sewing implementation, which is why
it was not in the fetched branch.  The implementation is on the integration
branch at **`ddc4906`** (unchanged at `895739e`), in `nnwzw/affine/`:
module engine, Gram/null machinery, Ward recursion, `L_0` propagation and the
monodromy/horizontality objects, together with the frozen KZ and level-rank
objects they consume.  `level-rank-metric/phase2e_affine_sewing/REPRODUCTION_KIT.md`
maps each requested input to its file and gives a single command that recomputes
the five verdicts without running any training or cost measurement.

### 2. The two pending validations have closed

At the time of the same-theory reading, frozen-pairing and monodromy validation
were pending.  Both are now certified at `ddc4906`:

* `AFFINE_SEWN_LEVEL_RANK_BLOCK_CERTIFIED` — the frozen pairing `P` is re-solved
  from horizontality alone and reproduces the Test One matrix to `0.0`; exponents
  cancel on exactly `j=1 ↔ 3bar` and `j=0 ↔ 6`; the pairing invariant
  `f(x) b_A^T P b_B` is constant order by order in `x` to `1.8e-16` on those two
  pairs and on no other combination.
* `MONODROMY_HARDENED` — the `3.742e-04` residual is explained twice: analytically
  as an exact consequence of the `x = 0` horizontality equation (residual
  `6.07e-16`), and numerically as a chord-versus-arc parameterisation error in the
  frozen contour integrator, whose residual falls as exactly `1/n_steps`
  (ratio `1.99` per doubling).  An arc-parameterised integrator on the same
  contour gives `2.7e-14` at 1500 steps.

## Reproduction status

| check | status |
|---|---|
| affine-sewing dependency supplied to the collaborator | **DONE** (`ddc4906`, reproduction kit dated 17 September 2026) |
| five verdicts recomputed from the library by the author | **DONE** — `scripts/reproduce_affine_sewing.py` returns all five, matching the recorded residuals |
| **independent** reproduction by the same-theory collaborator | **PENDING** |

The middle row is *not* independent verification: it is the same author running
the same code, and it establishes only that the recorded artifacts follow from
the committed library.  The claim that the dependency has been *independently*
checked is therefore **not** made in this addendum and must not be inferred from
it.  When the collaborator has run the kit, this table should be updated and
dated again; until then the same-theory report's own statement that these results
"have not been independently reproduced here" remains accurate.

## What is explicitly *not* changed

* No same-theory conclusion is revised.  The current-sector results stand as
  published: physical current/stress bank distance `3.86e-14`, descendant Gram
  agreement through grade four, response ranks 2 versus 8, covariance-matched
  wrong-current discrimination, and the declared deterministic CPU task cost
  `0.349 s` versus `1.087 s`.
* No same-theory training or cost measurement is rerun, and none should be.
* The same-theory report's own scope limits stand unchanged, in particular that
  it is restricted to the tested current-sector observable quotient and that
  finite-width sampling is too noisy for the deterministic precision claim.
* No architecture-optimality theorem is claimed by either report.

## One thing the collaborator should know before running the kit

Two conventions cost a debugging cycle each and are now asserted in the tests, so
they are worth reading first: the generator normalisation factor `KZ_SCALE = 2`
(certified basis `tr(TT) = delta/2` against KZ's `delta`, fixed separately on each
side by that side's own exponents), and the external index placement (every
external index is the source basis of an intertwiner and carries the transposed
action; sewn tensors are returned in `(mu3, mu4, mu1, mu2)` order while the
frozen singlet basis is built on `(mu1, mu2, mu3, mu4)`).  Getting either wrong
produces a block that is nonzero but fails the KZ recursion from grade one.
