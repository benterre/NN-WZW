# Phase 2 closure attempt — status

**Verdict: `CHARGED_BACKGROUND_AMBIGUOUS`.** Phase 2 is **not** closed.

## Against the seven closure conditions (§F)

| # | condition | status |
|---|---|---|
| 1 | charged bra/background and normalization explicit | **FAILS** — the only SU(6)-covariant background forces channel collapse |
| 2 | projector-dependent CAR charged-block matrix derived | formula implemented and exact, but it is not a map onto the block |
| 3 | canonical Hardy convergence recovers the certified KZ block | **not reached** (would fail by construction) |
| 4 | frozen level-rank map intertwines the physical readout | not reached |
| 5 | an optimization arm fits the charged task on held-out intervals | **not run** — training is forbidden without condition 3 |
| 6 | neural / direct-Grassmann distinction reported honestly | nothing to report; no charged training occurred |
| 7 | cost accounting complete enough to prevent a false compression claim | not applicable; **no compression is claimed** |

## The finding, stated precisely

`Lambda^6(C^6)` is one-dimensional, so the internal part of the charge-6
background is canonical. By Schur, `E = C^6` irreducible forces any
6-dimensional SU(6)-invariant subspace of `H_L (x) E` to be `psi_bg (x) E`. For
such a background the charge-6 Slater amplitude factorises as

    ( prod_b <psi_bg, P phi(z_b)> ) * epsilon(flavours)

so all channel structure sits in an `x`-independent `epsilon` contraction and
`F_P(x) = s(x) C`. Measured at `L=24, m=8`: the amplitude is exactly proportional
to `x` and the two branches are exactly equal (ratio `1.00000000` at every `x`),
where the certified KZ block demands a channel ratio scaling as `x^{0.4}`
(factor `1.7411` across `x = 0.2 -> 0.8`).

Two escapes exist and neither is admissible here: a non-covariant background is a
fitted output coefficient, forbidden by C5; and the bosonized/background-charge
prescription is a different object that the protocol explicitly forbids
conflating with a finite-CAR Fock matrix element.

## What is preserved

* Phase 2 Test One's `FIRST_LEVEL_RANK_BLOCK_MAP_CERTIFIED` stands — the KZ
  transport, pairing rank 2, and fidelity `1.000000000000` were certified
  independently of any CAR projector readout.
* Phase 2b's conclusions are untouched, including that a four-output rank ceiling
  is not evidence of intrinsic rank four, that sample-space whitening and
  coefficient geometry are distinct, and that earlier partial operation counts are
  not total architecture costs.
* Phase 2c's neutral CAR result stands and is **not** reused as a charged oracle.
* **No compression claim is made**, and the earlier 33–60% partial-cost figure is
  not revived.

## What would close it

A derivation of the bosonized / background-charge prescription **together with a
proof that it is an equivalent finite-`L` CAR matrix element**. That is the
missing mathematics, and it is now isolated to a single object rather than spread
across the whole charged construction.
