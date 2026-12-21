# C3 — The compensating charge/bra, and why it does not close

**Certificate NOT issued.** `CHARGED_BACKGROUND_AND_NORMALIZATION_CERTIFIED`
is **withheld**. Verdict: **`CHARGED_BACKGROUND_AMBIGUOUS`**.

## What had to be constructed

The four external sectors carry fermion numbers `(1,1,2,2)`, total `6`. A vacuum
expectation of six same-charge insertions vanishes, so a charge-6 bra/background
is required. The mission allows either an explicit charge-sector Fock bra **or**
an equivalent bosonized/background-charge prescription, and forbids conflating
them.

## The internal structure is canonical; the spatial structure is not

`Lambda^6(C^6)` is one-dimensional, so the SU(6) singlet `epsilon` is unique up to
scale: the **internal** part of the background is forced.

The remaining freedom is the spatial factor, and representation theory pins it
down completely:

> **Lemma.** `E = C^6` is irreducible under SU(6), so by Schur any 6-dimensional
> SU(6)-invariant subspace `W` of `H_L (x) E` is of the form `psi_bg (x) E` for a
> single spatial vector `psi_bg`.

Verified numerically: a product subspace `psi (x) E` commutes with every SU(6)
generator to `0.00e+00`, while a random 6-dimensional subspace fails by `0.26`.

## The consequence, which is fatal

For a background `psi_bg (x) E`, the charge-6 Slater amplitude is

    A = det( <psi_bg (x) e_a , P phi(z_b) (x) f_b> )
      = ( prod_b <psi_bg, P phi(z_b)> ) * epsilon(f_1, ..., f_6)

so the amplitude **factorises** into a spatial scalar times a flavour constant.
The channel labels live entirely in the `epsilon` contraction, which carries no
`x` dependence, so **every channel inherits one and the same `x` dependence**:

    F_P(x) = s(x) * C ,   C constant.

Measured directly at `L = 24`, `m = 8`, canonical Hardy projector:

| `x` | `|A|` triplet branch `(3,3bar)` | `|A|` singlet branch `(1,6)` | ratio |
|---|---|---|---|
| 0.20 | 2.679184e-03 | 2.679184e-03 | 1.00000000 |
| 0.40 | 5.358368e-03 | 5.358368e-03 | 1.00000000 |
| 0.60 | 8.037551e-03 | 8.037551e-03 | 1.00000000 |
| 0.80 | 1.071674e-02 | 1.071674e-02 | 1.00000000 |

The amplitude is exactly proportional to `x` and the two channels are exactly
equal. The certified KZ block requires channel exponents `x^{+0.1}` and
`x^{-0.3}`, i.e. a channel ratio scaling as `x^{0.4}` — a factor `1.7411` across
`x = 0.2 -> 0.8`. Measured: `1.00000000`.

**So no SU(6)-covariant charge-sector Fock bra can reproduce the certified block.**

## Why the escape routes are not admissible

* **A non-covariant background.** A general 6-dimensional `W` would *not*
  factorise and could produce channel-dependent `x` dependence. But no principle
  selects one, and choosing `W` to reproduce the target is precisely the fitted
  output coefficient that C5 forbids. It would also break SU(6) covariance, which
  the ambient construction relies on.
* **The bosonized / background-charge prescription.** This is a genuinely
  different object — a lattice/vertex-operator construction, not a finite-CAR
  Slater matrix element. It may well work, but importing it and calling it the
  CAR projector readout is exactly the conflation the protocol prohibits. Its
  derivation, and a proof that it is an equivalent finite-`L` CAR matrix element,
  is the missing mathematics.

## What this does and does not say

It does **not** say the charged block is unphysical or that level-rank transport
fails — Phase 2 Test One certified the KZ transport independently
(`FIRST_LEVEL_RANK_BLOCK_MAP_CERTIFIED`, fidelity `1.000000000000`). It says the
**bridge from a finite CAR projector `P` to that block** cannot be completed with
an SU(6)-covariant charge-sector Fock bra, and that the alternative prescription
has not been derived. That is a sharper statement of the dependency Phase 2c
identified, not a restatement of it.
