# Holomorphic moments do not identify the stochastic law

## Setting

Latent circular complex Gaussian `eta`, `E[eta eta^dagger] = I`,
`E[eta eta^T] = 0`; quadratic readouts `X_alpha = eta^dagger B_alpha eta`.

## Theorem (B1)

Every holomorphic joint moment of the `X_alpha` is a sum of cyclic traces
`tr(B_s1 ... B_sn)`. For any invertible `S`,

    tr(S^-1 B_s1 S · S^-1 B_s2 S · ...) = tr(B_s1 ... B_sn) ,

so `B_alpha -> S^-1 B_alpha S` preserves **every** holomorphic moment. The mixed
star-moments are not preserved: `E[X_a conj(X_b)]` involves
`tr(B_a B_b^dagger)`, and `(S^-1 B S)^dagger = S^dagger B^dagger S^-dagger`,
which equals `S^-1 B^dagger S` only when `S` is unitary.

**Hypotheses**: finite-dimensional latent space; centred circular complex Gaussian
with unit covariance and vanishing pseudo-covariance; quadratic readouts; `S`
invertible. No claim is made for infinite-dimensional fields.

## Numerical confirmation

| | result |
|---|---|
| holomorphic moments invariant under non-unitary `S` | True |
| conjugated moments change under non-unitary `S` | True |
| both invariant under unitary `S` (null control) | True |

## Consequence (B2)

Absorbing the freedom into a positive Hermitian metric `G = S S^dagger`, the
adjoint becomes `B^dagger_G = G^-1 B^dagger G` and the conjugated moments depend
on the completion only through `G`. Stochastic laws with identical holomorphic
moment functionals are therefore parametrised by positive-definite Hermitian `G`
modulo global scale and any unitary commuting with every `B_alpha`.

This classification is proved here **only for the finite-dimensional quadratic
model**; it is not claimed globally.

**Therefore the chiral correlator data alone do not specify an ML prior.**
