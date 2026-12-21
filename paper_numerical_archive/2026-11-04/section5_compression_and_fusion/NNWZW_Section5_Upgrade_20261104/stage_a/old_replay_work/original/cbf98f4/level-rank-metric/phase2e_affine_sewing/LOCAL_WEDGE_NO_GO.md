# S0 — `FINITE_L_LOCAL_WEDGE_BACKGROUND_NO_GO`

## Statement

Let `H_L` be any finite spatial one-particle space and `E = C^6` the internal
space of the `NK = 6` level-rank fermions.  Skew Howe (skew Cauchy) duality gives

```
Lambda^6(H_L (x) E) = (+)_{lambda |- 6}  S^lambda H_L  (x)  S^{lambda^T} E .
```

`S^{lambda^T} C^6` is `SL(6)`-trivial exactly when `lambda^T = (1^6)`, that is
`lambda = (6)`.  Therefore

```
[ Lambda^6(H_L (x) C^6) ]^{SU(6)}  =  Sym^6 H_L  (x)  det(C^6) ,
```

so **every** SU(6)-invariant charge-6 background is `B (x) epsilon` with
`B` a symmetric six-linear form on `H_L` and `epsilon` the unique internal volume
form.

## Why this is strictly stronger than Phase 2d

Phase 2d used Schur's lemma to show that an invariant six-*dimensional subspace*
of `H_L (x) E` must be a product `psi (x) E`.  That left open a background that is
not built from a single subspace.  The skew Howe decomposition closes that gap:
the entire invariant sector is `Sym^6 H_L (x) det`, decomposable or not.

## Corollary for the declared local wedge vertices

The `(1,1,2,2)` local wedge vertices contribute six one-particle factors
`v_b = phi_b (x) f_b`, where the channel enters only through the flavour vectors
`f_b`.  Contracting with `B (x) epsilon` separates completely:

```
A_c(x) = s_B(x) . C_c ,    s_B(x) = B(phi_1, ..., phi_6),   C_c = epsilon(f_1, ..., f_6) ,
```

so every channel ratio `A_c(x) / A_c'(x)` is a constant.  The certified KZ
channels require `F_1(x)/F_0(x) ~ x^{2/5}`.  The ansatz is excluded.

## Verification (`local_wedge_no_go.json`)

| L | weight-zero dim | invariant dim | `C(L+5,6)` | explicit family invariant | family spans |
|---|---|---|---|---|---|
| 1 | 1 | 1 | 1 | 0.0 | yes |
| 2 | 64 | 7 | 7 | 0.0 | yes |
| 3 | 729 | 28 | 28 | 0.0 | yes |
| 4 | 4096 | 84 | 84 | 0.0 | yes |

The corollary is checked directly as a rank statement: the amplitude matrix
`A[spatial configuration, flavour configuration]` has second singular value
`6.8e-16` (L=2) and `2.3e-16` (L=3) relative to the first — exact rank one, which
is precisely `A_c(x) = s_B(x) C_c`.

## Scope

This is a theorem about the declared local-wedge ansatz with an SU(6)-invariant
charge-6 background inside a finite one-particle space.  It says nothing against
affine free-fermion conformal blocks in general: the affine-sewn construction of
this same phase reproduces `x^{2/5}` and the full KZ block.  The correct reading
is that the local wedge was the wrong object, not that CAR cannot carry the
charged block.
