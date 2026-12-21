# Compression by second quantisation (gate T2)

## Reference theory (T1)

One-particle space `H_Lref = C^6 (x) C^{2W}` with `W = 4`, so `L_ref = 48`:
six flavours `A = 1..6 = C^2 (x) C^3` and half-integer NS modes
`n = -7/2, ..., +7/2`, Dirac sea `n < 0`.  Current symbols are the certified
fermion bilinears of `nnwzw/operator/car.py`,

```
A^g_p = t^g (x) Shift(p) ,     Shift(p) : n -> n - p .
```

The *reference observable* is the exact affine-sewn block of Phase 2e truncated
at descendant cutoff `N_ref`, read out through the regularised contraction below.
It is a well-defined finite computational WZW observable; its distance from the
certified KZ block is reported separately as `readout_bias_vs_certified` and as
`reference_error_*` in `reference_theory.json`.

## Compression

`Q_theta : C^m -> H_Lref` is an isometry, written in two blocks

```
Q = [ Q_-  |  Q_+ ] ,     Q^dagger Q = I_m ,     P_theta = Q_- Q_-^dagger ,
```

so `P_theta` is exactly the rank-`m_-` one-particle projector of the declared O9
family and `Q_+` is the retained particle space.  Second quantisation
`Gamma(Q_theta)` acts on symbols and states by

```
Ahat = Q^dagger A Q ,      psi^dagger_v  ->  psi^dagger_{Q^dagger v} ,
```

and the compressed Fock space is `Lambda^*(C^m)` truncated at excitation level
`N_ref` in the charge-2 sector.  Because `Q` is an isometry, **CAR is exact in the
compressed Fock space** for every parameter value; this is a property of the
construction, not something that is fitted or checked after the fact.

Compressed objects built this way: the one-particle Hamiltonian/`L_0`, the
fermion modes, the current modes, the external affine primary operators (the
charge-2 multiplets), the intermediate descendant spaces, the Gram matrices, and
the sewing coefficients.  The block is

```
F^{(N,m)}_theta(x) = x^{alpha_lambda} sum_{n<=N} x^n  D_n Ghat_{lambda,n}^+ C_n .
```

## What is *not* compressed, and why (declared before training)

* `C_n` and `D_n` are the Ward-identity coupling covectors.  They are built from
  the finite representation data alone and carry no `theta` dependence.
* The channel prefactor `x^{alpha_lambda}` is fixed by the declared external and
  channel labels.  Letting it float would make the loss a fit to one scalar
  exponent and would hide the subspace question that gates T8 and T10 ask.  The
  compressed Sugawara weight deviation is reported separately as one of the
  quantified affine violations.
* There is **no output layer**: the only trainable object is `Q_theta`, and the
  block is read off the compressed Gram matrices.

## Readout regularisation

`Ghat^+` is taken as `Ghat (Ghat^2 + eps^2)^{-1}` with `eps = TAU_READOUT * max_I Ghat_II`.
This is needed, not cosmetic: the canonical Hardy truncation lies exactly on the
boundary where several descendant words become null, so the Moore-Penrose
contraction is singular there — a perturbation of size `eps` changes the block by
`~ eps^-2`.  `TAU_READOUT = 1e-2` is the smallest value on the pre-training scan
`{1e-8, 1e-6, 1e-4, 1e-2}` for which the readout is Lipschitz in `theta` and the
gauge-null certificate (T3) holds to machine precision.  The **same** readout is
applied to the reference, so every arm is compared against one common target.

## Affine violations at finite m (quantified, not assumed)

`hardy_baseline.csv` records, for each rank:

* `structure_relative_residual` — failure of `[Ahat^g_p, Ahat^h_q] = [X^g,X^h]^hat_{p+q}`;
* `central_relative_residual` — failure of the compressed Schwinger term to equal
  `k p tr(X^g X^h)`;
* `isometry_residual` — `||Q^T Q - I||`, which is machine zero by construction.

## Gauge (T3)

The declared gauge group is `O(m_-) x O(m_+)`: internal rotations of the sea and
of the particle block leave `P_theta` and every block prediction invariant.  A
rotation mixing the two blocks is *not* a gauge transformation — it changes
`P_theta` — so it is excluded by construction rather than by a tolerance.
