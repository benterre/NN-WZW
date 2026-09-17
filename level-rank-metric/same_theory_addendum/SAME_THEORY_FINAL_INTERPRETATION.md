# Same-theory comparison: final interpretation (frozen)

17 September 2026.  This document **references** the collaborator report at
`level-rank-metric/same_theory/` (commit `10b5034`) and alters nothing in it.
That branch is treated as a completed independent result line.  Its training and
CPU-cost campaign was **not** rerun.

## Established results, as recorded by the collaborator

| quantity | value |
|---|---|
| physical current/stress bank distance (A vs B) | `3.86e-14` |
| descendant Gram agreement | grades one to four; dimensions/ranks `3/3`, `9/9`, `22/22`, `51/42`; grade-four entries within `1.42e-13` |
| local response ranks (A, B) | `2` and `8`, with A's range contained in B's |
| covariance-matched wrong-readout control | all nine current two-point entries remain correct at mixing angle `0.1`; full distance `0.01465`, mixed third/fourth sector `0.01582`/`0.02402`; the mixed currents fail affine closure |
| declared deterministic CPU task | `0.349 s` (A) versus `1.087 s` (B), factor `3.12` |
| finite-width neural sampling | real standard errors `1.20` (A) and `3.14` (B) at width 512 — too noisy for the deterministic precision claim |

## Canonical interpretation

> Equivalent exact WZW realizations can have different finite-resource
> approximation geometry and measured task cost.

The covariance-matched control is what gives this teeth: a wrong readout can be
built that reproduces every two-point datum and is still separated by the higher
correlators, so the agreement at `3.86e-14` is not an artifact of matching only
low moments.

## Forbidden interpretation

> ~~Equivalent CFTs universally have different computational complexity.~~

One task, two implementations, one machine.  The collaborator report says this
itself — "a task-specific advantage of the tested direct implementation, not an
optimality theorem or a saving implied by level-rank duality" — and that wording
is the one to carry into the manuscript.

## Scope limits carried forward verbatim

* Restricted to the tested current-sector observable quotient.
* The stress equality holds in the simple physical quotient; an unreduced
  auxiliary polynomial difference remains and **must not** be called identically
  zero in Fock space.
* No end-to-end finite-neural learning over the full bank, no all-grade numerical
  quotient construction, and no universal architecture superiority is
  demonstrated.
* The angular U-statistic that reduces the sampling variance changes the target
  from the finite-width law to its Gaussian limit.

## Relation to the affine-sewing line

The same-theory report records the affine-sewing implementation as unavailable at
the time it was written, and that record is **historically correct**: it was
fetched at `b97ae7a`, which is Phase 2d and predates the implementation.  The
dependency has since been supplied (see
`COLLABORATOR_AFFINE_SEWING_HANDOFF.md`), and the two validations that report
lists as pending — frozen pairing and monodromy — are now certified at `ddc4906`.
Independent reproduction by the collaborator has **not** yet occurred and is not
claimed anywhere.
