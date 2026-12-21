# Hardy symmetry-criticality: analytic account

17 September 2026.  Analysis of the objects frozen at `ddc4906` and `895739e`.
No campaign is reopened and no artifact of either commit is modified.

**Verdict: `HARDY_CRITICALITY_PROVED_MECHANISM_PARTIAL`.**

## A1D — Methodological corrections, recorded explicitly

1. The earlier autograd result came from a **superseded normalization** that was
   singular on exact null words: it divided PBW words by `sqrt(G_II)`, which is
   exactly zero for words null at the Hardy point.  That value is not used as
   evidence anywhere below.
2. The final result uses **exact manifold curves** `exp(t Omega) Q_H` and central
   differences, with the final committed readout as the only readout.
3. 60 random tangent directions falsely suggested minima in **all four** cases.
4. The complete coordinate scan exposed the low-dimensional negative-curvature
   sector, which lives in the partially retained grading shell.

## A correction to the earlier reporting

The figure `||grad L(P_H)|| = 2.3e-33` was measured on a readout that was
subsequently replaced.  That readout divided the PBW words by `sqrt(G_II)`, which
is exactly zero for words that are null at the Hardy point; the resulting
`1/0`-type amplification made the whole contraction singular there and drove the
autograd gradient to underflow.  With the final committed readout the correct
statements are the ones below, and two of the earlier ones were wrong:

* criticality is **not** confined to flavour-symmetric truncations — it holds at
  every tested rank;
* the symmetric/asymmetric distinction is **minimum versus saddle**, not
  critical versus non-critical.

## A1 — The symmetry, defined rather than inferred

The reference one-particle space is

```
H_Lref  =  C^{2W}_mode  (x)  C^6_flavour ,      C^6 = C^2_{su(2)} (x) C^3_{su(3)} ,
```

with `W = 4`, half-integer NS modes `n = -7/2 ... +7/2` and Dirac sea `n < 0`.
Current symbols are `A^g_p = Shift(p) (x) (t^g (x) 1_3)`.

Let `h = diag(n) (x) 1_6` be the mode-number operator.  It satisfies

```
[h, A^g_p] = -p A^g_p ,
```

so every current symbol is an `h`-eigenvector, and the construction is graded.
Define the one-parameter unitary group

```
U(1)_h :   U_alpha = exp(i alpha h) .
```

**The group preserved by all four required structures.**

* *Reference theory*: `U_alpha^dagger A^g_p U_alpha = e^{i alpha p} A^g_p`.  Each
  symbol is rescaled by a phase; the set is preserved.
* *Hardy projector*: for a rank allocation `(m_-, m_+) = 6(r_-, r_+)` the Hardy
  isometry retains **complete flavour shells**,
  `ran(Q_H) = (+)_{n in S} ( C|n> (x) C^6 )`, with `S` the contiguous window
  `{-r_-+1/2, ..., r_+-1/2}` and `P_H` the spectral projector of `h` onto `n < 0`
  inside `S`.  Both are `h`-graded, so `U_alpha` fixes `Q_H` up to a diagonal
  element of the gauge group.
* *Rank constraint*: `U_alpha` preserves each shell, hence the allocation.
* *Loss*: this is the non-trivial one and is proved in A2.

Note what is **not** a symmetry.  `SU(3)_spectator` commutes with every current
symbol but is broken by the primaries, which use a fixed antisymmetric pair
`e_0 ∧ e_1` (channel `j = 1`) and a fixed symmetric pair `e_0 ⊙ e_0` (channel
`j = 0`); their joint stabiliser in `SU(3)` is only a `U(1)`.  The global `SU(2)`
is broken because the reference block is held fixed while a rotation would move
it.  The name "flavour symmetry" used in the earlier reporting was therefore
wrong: the operative group is the **mode grading**, and what the rank allocation
controls is whether the retained shells are complete.

## A2 — First variation

Write the Stiefel tangent at `Q_H` as `Z` with `Q_H^T Z + Z^T Q_H = 0`, and the
corresponding Grassmann generator `delta P = [X, P_H]`, `X^dagger = -X`.  Then

```
delta L = 2 Re < R_H , DF_{P_H}[delta P] >_phys ,     R_H = F_{P_H} - F_ref .
```

Neither factor vanishes.  Measured at `Q_H`:

| quantity | su(2)_3 (6,6) | su(2)_3 (8,6) | su(3)_2 (6,6) |
|---|---|---|---|
| `\|R_H\|` | `1.35` | `6.10` | `2.94` |
| `\|DF\|_max` | `1.47` | `9.36` | `2.45` |
| `rank DF` | 6 / 16 | 11 / 16 | 8 / 12 |
| `\|proj_{ran DF} R_H\|` | `1.18` | `6.10` | `2.94` |

So **neither** a vanishing residual, **nor** a vanishing block differential, **nor**
orthogonality of the residual to the tangent image explains the stationarity.  A
Galerkin/projection identity is ruled out by the fourth row.

The mechanism is the grading.  Each grade-`n` Gram entry is

```
G_n[I,J] = < lambda | (Ahat)^dagger ... (Ahat)^dagger  Ahat ... Ahat | lambda >
```

with exactly `n` units of creation and `n` of annihilation, plus a primary and
its conjugate.  Under `Q -> U_alpha Q` every creator carries `e^{+i alpha m}`,
every annihilator `e^{-i alpha m}` and the primary a fixed charge phase, so each
grade-`n` Gram is **invariant**; the coupling covectors `C_n, D_n` are
representation-theoretic and carry no `Q`; the channel prefactor
`x^{alpha_lambda}` carries no `Q`.  Hence `L` is exactly `U(1)_h`-invariant.

`Q_H` is a fixed point of this action modulo gauge, so `grad L` is an invariant
tangent vector and therefore lies in the **weight-zero** part of the tangent
space.  Decompose the tangent directions by the mode shells they connect:

* `k != 0` (they connect two different shells): not weight zero, so
  `grad L` has no component there — `delta L = 0` **by the symmetry**;
* `k = 0` and the shell is **completely** retained: the rotation stays inside
  `ran(Q_H)` and lies in `o(m_-) (+) o(m_+)`, i.e. it is gauge, and `delta L = 0`
  by the gauge-null certificate (verified to `3e-15` on `P` and `5e-14` on the
  block);
* `k = 0` and the shell is only **partially** retained: weight zero and **not**
  gauge.  The symmetry argument says nothing here.

**Theorem (complete-shell ranks).**  If every retained mode shell is complete,
every weight-zero tangent direction is gauge, so `grad L(Q_H) = 0` exactly.

**Measured (partial-shell ranks).**  At `(8,6)` there are 8 weight-zero non-gauge
directions and the first variation along them is still `0`, but this is not
derived.  Coordinate-basis scan over every direction `a in ran(Q_H)`,
`b not in ran(Q_H)`, using exact manifold curves `exp(t Omega) Q_H`:

| side | rank | directions | partial-shell directions | max \|first derivative\| |
|---|---|---|---|---|
| su(2)_3 | (6,6) | 432 | 0 | `0.000e+00` |
| su(2)_3 | (8,6) | 476 | 8 | `0.000e+00` |
| su(3)_2 | (6,6) | 432 | 0 | `0.000e+00` |
| su(3)_2 | (8,6) | 476 | 8 | `8.33e-14` |

The `k != 0` prediction is confirmed on 432 and 468 directions respectively; the
8 unconstrained directions vanish as well, for a reason not established here.

## A3 — Classification of the critical point

Second variation `H(Z,Z) = d^2/dt^2 L(exp(t Omega) Q_H)`, computed by central
differences on the same exact manifold curves (legitimate because the gradient
vanishes, so all retractions agree at second order):

| side | rank | min curvature | max curvature | negative directions | classification |
|---|---|---|---|---|---|
| su(2)_3 | (6,6) | `+2.44e-03` | `+2.21e+00` | 0 / 432 | **strict local minimum** |
| su(2)_3 | (8,6) | `-2.41e-01` | `+2.51e+00` | 13 / 476 | **saddle** |
| su(3)_2 | (6,6) | `+2.71e-02` | `+7.98e+01` | 0 / 432 | **strict local minimum** |
| su(3)_2 | (8,6) | `-4.88e-04` | `+6.03e+01` | 1 / 476, all in partial shells | **saddle** |

**Methodological correction, recorded because it would have been a false
negative.**  A first pass using 60 *random* tangent directions found no negative
curvature in **any** of the four cases and would therefore have reported a strict
local minimum everywhere:

| side | rank | random-direction minimum curvature | random pass would report | exhaustive scan finds |
|---|---|---|---|---|
| su(2)_3 | (6,6) | `+4.781e-02` | strict local minimum | strict local minimum |
| su(2)_3 | (8,6) | `+6.588e-02` | strict local minimum | **saddle** |
| su(3)_2 | (6,6) | `+9.959e-01` | strict local minimum | strict local minimum |
| su(3)_2 | (8,6) | `+7.574e-01` | strict local minimum | **saddle** |

The negative sector is low-dimensional — 13 directions out of 476 on su(2)_3 and
1 out of 476 on su(3)_2 — so a random direction has a vanishingly small component
along it and the positive curvature elsewhere dominates.  Only the complete
coordinate scan exposes it.  The random control is kept in
`scripts/reproduce_hardy_criticality.py` so this is reproducible rather than
anecdotal.

**Separately from the Hessian**: at the complete-shell ranks the global oracle —
direct Grassmann optimised on all five cross-ratio blocks from three starts —
returns exactly the Hardy value (`0.1543` on su(2)_3, `0.4885` on su(3)_2, to
four decimals).  Within the tested finite family this is evidence of **global**
optimality, and it is logically independent of the local Hessian result: the
Hessian says the point is a strict local minimum; the oracle equality says no
better point was found by the declared search.  Neither implies the other and
neither is a proof of global optimality over the full Grassmannian.

## A4 — What changes at asymmetric rank

The hypothesis that fails is **completeness of the retained shells**, not the
symmetry itself.  `U(1)_h` is still an exact symmetry at `(8,6)` and the Hardy
point is still `h`-graded; what changes is that the `n = -3/2` shell retains only
2 of its 6 flavours (specifically `e_0^{su(2)} (x) span(e_0, e_1)^{su(3)}`, both
of su(2) weight `+1/2`).  That opens `2 x 4 = 8` weight-zero, non-gauge tangent
directions — rotations of a retained flavour in that shell into a dropped one.

Those are exactly the directions along which negative curvature appears.  On
su(3)_2 at `(8,6)` the single negative direction lies in the partial shell,
confirming the mechanism cleanly.  On su(2)_3 at `(8,6)` there are 13 negative
directions, of which the 8 partial-shell ones are a subset: the partial shell also
destabilises some cross-shell directions, so the correspondence is not exact and
**no universal theorem for all asymmetric ranks is claimed**.

This also explains the training behaviour without appealing to optimiser noise.
At a saddle any descent along a negative direction lowers the loss, and Adam's
per-coordinate normalisation converts a roundoff-level gradient into a finite
step that leaves the exact saddle; the subsequent descent is genuine.  At the
complete-shell ranks the tangential gradient is `4.2e-32`, far below Adam's
`epsilon = 1e-8`, no step is taken, and every arm reports the Hardy value.

## A5 — Verdict

`HARDY_CRITICALITY_PROVED_MECHANISM_PARTIAL`

Proved: the loss is exactly `U(1)_h`-invariant; the Hardy point is a graded fixed
point; at complete-shell ranks every weight-zero tangent direction is gauge and
therefore `grad L(Q_H) = 0` exactly.  Measured but not proved: the same vanishing
at partially retained shells, where 8 weight-zero non-gauge directions exist and
the symmetry argument is silent.  Classification is settled numerically in both
regimes: strict local minimum with complete shells, saddle with a partial shell.
