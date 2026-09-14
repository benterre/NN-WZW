# P0 — Status

| gate | verdict |
|---|---|
| A0 certified convention | `sigma_k = +1`, `sigma_f = +1`; **certificate sign mismatch REAL** |
| A2 classical sign theorem | **`CLASSICAL_SIGN_NO_GO_PROVED`** |
| A3 trivial convention repair | **none works** (9 transformations tested) |
| A4 positive Gaussian bilinear | **`POSITIVE_GAUSSIAN_BILINEAR_NO_GO`** |
| B3 star structure | **`STAR_STRUCTURE_INCOMPATIBLE_WITH_POSITIVE_METRIC`** |
| B4 nested probes | **`PROJECTIVE_CONSISTENCY_FAIL`** |
| **P0C** | **`NO_POSITIVE_STOCHASTIC_COMPLETION_IN_TESTED_CLASS`** |

## A0 — The certified convention, and the mismatch

Read from `run_sun_neural_affine_current_certification.py`:
propagator `<psi_i(z) chi_j(w)> = delta_ij/(z-w)`, double-pole target
`+K tr(AB)/(z-w)^2`, simple-pole target the **commutator** `J_[A,B]`. So
`sigma_k = +1`, `sigma_f = +1`.

**The mismatch is real, and it is in the certification code.** The certificate
forms the double pole as

    values = K * tr(A B) * cvals**2      i.e.   K tr(AB) H(z,w)^2

— the *same orientation of the propagator twice*. The Wick double contraction of
two bilinear currents is instead `K tr(AB) H(z,w) H(w,z)`, and since `H` is
antisymmetric these differ by exactly `-1`. The certification never contracts two
currents from a sampler; it asserts the double-pole form and then checks that a
Laurent fit recovers it, so its double-pole sign is a property of the asserted
expression, not of any stochastic realization.

Confirmed numerically (A1): the AG6 sampler's realised double-pole sign is `-1`
against the certified `+1`, for SU(2)_3 and SU(3)_2, with Monte-Carlo agreement
to `<1%` on both the holomorphic and the Hermitian two-current moments.

## A2 — The theorem

For **commuting** complex fields with bilinear current `chi M psi`, a single
chiral cross-contraction `H` with a first-order pole, and affine closure:

    sigma_f = c,   sigma_k = -c^2   =>   **sigma_k / sigma_f^2 = -1**

whereas the certified convention requires `+1`. Commutativity is what does the
work: it forces `E[chi(w) psi(z)] = E[psi(z) chi(w)]`, so the two contraction
orientations are the *same function* at swapped arguments, and affine closure then
forces `H` antisymmetric.

**Positivity is not used. Gaussianity is not used.** This is a commutativity
obstruction, so no search over positive non-Gaussian commuting laws is warranted.

`psi-psi` contractions cannot rescue it: fundamental ⊗ fundamental has `0`
SU(N)-invariants for `N >= 3` (verified for N = 3,4,5,6) and `1` for `N = 2`, and
in the `N = 2` case the corresponding single contraction leaves a non-current
bilinear, breaking affine closure.

## A3 — No trivial repair

All nine transformations leave the invariant at `-1`:
`J -> -J`, `J -> iJ`, `T -> -T`, anti-Hermitian generators, transpose generators,
conjugate generators, `chi <-> psi`, `A -> -A`, reversed radial ordering.
`J -> iJ` does flip the double pole to `+1` — but it makes `sigma_f` imaginary and
the current anti-Hermitian, so it repairs the central term only, not the algebra.

## A5 — Which assumption must be abandoned

**Commutativity of the auxiliary variables.**

* **Grassmann/fermionic** auxiliaries reverse the reordering sign in the double
  contraction and do reach `sigma_k/sigma_f^2 = +1`. This is an algebraic /
  path-integral representation, **not a positive probability law**.
* **Signed or complex-weight measures** can carry `c = i` and hence `sigma_k = +1`,
  but the weight is not a probability measure and is **not an ML prior**.
* **Non-Gaussian positive commuting fields** were deliberately **not** searched:
  A2's obstruction uses commutativity alone, so no such law escapes it.

## B1/B2 — Holomorphic moments do not identify the law

For quadratic readouts `X_a = eta^dagger B_a eta`, every holomorphic joint moment
is a sum of cyclic traces and is invariant under `B_a -> S^-1 B_a S` for any
invertible `S`; the conjugated moments are not. Verified: holomorphic deviation
`3e-16` under non-unitary `S` while conjugated moments move by `17.2`; under
unitary `S` both are invariant to `2e-16` (null control).

Absorbing the freedom into a positive Hermitian metric `G = S S^dagger`, the
completions with identical holomorphic moments are parametrised by positive
Hermitian `G` modulo scale and the unitary commutant — proved here only for the
finite-dimensional quadratic model.

## B3 — The star structure admits no positive metric

Reflection `J(z)^dagger = zbar^{-2} J(1/zbar)`, i.e. `J^dagger = z^2 J` on the
unit circle, gives the linear system `B^dagger G = z^2 G B`. Solved exactly
(column-major vectorisation; residuals `~1e-16`):

| N | probes | latent dim | solution-space dim | Hermitian solutions | positive-definite |
|---|---|---|---|---|---|
| 2 | 3 | 6 | 1 | 0 | no |
| 2 | 4 | 8 | 1 | 0 | no |
| 3 | 3 | 9 | 1 | 0 | no |
| 3 | 4 | 12 | 1 | 0 | no |

**The metric moduli have dimension 1, and the unique solution is not even
Hermitian**, let alone positive. The `*`-structure is therefore incompatible with
a positive metric on this latent space — an independent confirmation of the no-go.

## B4 — Not a stochastic field

`E[J^a_m conj(J^b_n)] ∝ delta_mn (A A^dagger)_mm`, and `(A A^dagger)_mm` sums over
**every** probe in the set. Marginalising a larger probe set onto a smaller one:

* holomorphic moments are projectively consistent — deviation exactly `0`;
* conjugated moments are **not** — deviation `1.33`, e.g. the diagonal moves from
  `[1.333, 2.000, 1.333]` to `[1.917, 2.583, 2.667]` when two probes are added.

Adding probes changes the law of the currents already present, so this family of
finite-grid distributions is **not** a stochastic field.

## P0C

**`NO_POSITIVE_STOCHASTIC_COMPLETION_IN_TESTED_CLASS`.** A positive, projectively
consistent commuting realization of the certified positive-level affine algebra
does not exist in the tested class, and the obstruction is commutativity. No
physical ML prior may be defined on this basis.
