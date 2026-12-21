# Test One — status

| gate | verdict |
|---|---|
| O1 stress tensor | **`FULL_STRESS_TENSOR_EMBEDDING_CERTIFIED`** |
| O2 block dimensions | 2 and 2, verified independently |
| O5 transport | **`FIRST_LEVEL_RANK_BLOCK_MAP_CERTIFIED`** |
| O8 existing isometry | **`EXISTING_NEURAL_LIFT_GAUGE_ONLY`** |
| O9 trainable family | **`GENUINE_SUBSPACE_MOVING_FAMILY`** |
| **O10** | **`COMMON_OBSERVABLE_AND_NEURAL_ARCHITECTURE_CERTIFIED`** |

## O1 — full operator embedding

`c_coset = 0` (exact rational identity, R2) and the CAR Fock inner product is
positive definite (R1). Then
`<0| L^coset_2 L^coset_{-2} |0> = c_coset/2 = 0`, and in a positive-definite space
a zero-norm vector **is** zero, so `L^coset_{-2}|0> = 0` and `T_coset = 0`.
**Scope:** this establishes vanishing on the *vacuum module*; extension to every
superselection sector needs the same argument sector by sector and is not claimed.

## O2/O3 — two independent KZ systems

Both block spaces have dimension **2**, obtained by counting invariants in the
finite tensor products (`2x2x3x3` and `3x3x3bx3b`) — not by a dimension match.

| | SU(2)_3 `(1/2,1/2,1,1)` | SU(3)_2 `(3,3,3b,3b)` |
|---|---|---|
| channels at `x=0` | `j=0, j=1` | `3bar, 6` |
| residue-0 eigenvalues | `-0.3, +0.1` | `-4/15, +2/15` |
| predicted `h_p - h_1 - h_2` | `-0.3, +0.1` | `-4/15, +2/15` |
| residue-1 eigenvalues | `-0.4, +0.2` | `-8/15, +1/15` |
| residue at infinity | `-0.1, +0.5` | `0, +0.6` |
| KZ residual on `[0.10,0.90]` | `6.5e-08` | `1.8e-07` |

Residues reproduce each side's own exponents exactly. Regular singular points at
`0, 1, infinity` confirmed.

## O4 — ambient block and derived pairing

External fermion numbers `(1,1,2,2)` with free-fermion weights `|lambda|/2`; the
unique ambient intermediate has fermion number 2 and **zero exponent at both `0`
and `1`**, so the ambient block is constant. The U(1) factor is
`f(x) = x^{1/6}(1-x)^{1/3}`.

Channel pairing derived from branching: `j=1 <-> 3bar`, `j=0 <-> 6` in the
s-channel; `j=1/2 <-> 8`, `j=3/2 <-> 1` in the t-channel. Independent check: the
su(2), su(3) and U(1) exponents sum to **exactly 0** on all four pairs.

`P` is then solved from the horizontality equations
`(1/6)P + R_0^{A,T}P + P R_0^B = 0` and `(1/3)P + R_1^{A,T}P + P R_1^B = 0`.

## O5 — certification

| test | result |
|---|---|
| solution-space dimension of `P` | **1** (unique up to scale) |
| `rank P` | **2** |
| horizontality residual at `0` / `1` | `1.3e-16` / `1.4e-16` |
| KZ intertwining (drift of `f B_A^T P B_B`) | **`2.0e-12`** |
| max relative block error over the interval | **`2.0e-12`** |
| minimum fidelity | **`0.999999999999999`** |
| amplitude error | `<= 2.0e-12` |
| phase error | `<= 4e-15` |
| monodromy intertwining `M_A^T P M_B e^{2pi i/6} = P` | `3.7e-04` |

**This is more than projective**: amplitude and phase both match. One correction
recorded: an initial fidelity test compared `P B_B` against `B_A`, which is wrong
because `P` is a *bilinear pairing* and `P B_B` lands in the dual space. The
canonical test transports the solution matrix via
`B_A(x) = (f(x) P B_B(x))^{-T} C^T` with `C` fixed **once** at the base point;
because the two systems are integrated independently, agreement across the whole
interval is a genuine test rather than an algebraic identity.

## O7/O8/O9 — architecture family

The physical family is **CAR/Fock operator algebra + finite one-particle feature
subspace**; the old commuting CK sampler is auxiliary only.

**O8: the existing learned isometry is gauge-only.** It acts *inside* the fixed
`m`-dimensional span, so `|P_theta - P_0| <= 8.9e-16` for every configuration
tested. No physical prediction can change.

**O9: a genuine subspace-moving family exists.** With `A=[[0,-B^dag],[B,0]]`,
`U=exp(A)`, `P=U P_0 U^dag`, the projector stays Hermitian, idempotent and
rank-`m` for every parameter value, so CAR remains exact. `B_theta` is generated
by a declared tanh MLP — not a free matrix.

| ambient `L` | rank `m` | hidden | trainable params | `max ||dP/dtheta||_F` | Grassmann dim `2m(L-m)` | accessible tangent rank |
|---|---|---|---|---|---|---|
| 24 | 4 | 12 | 1640 | 3.6 | 160 | 160 |
| 24 | 8 | 16 | 4496 | 5.6 | 256 | 256 |
| 32 | 8 | 12 | 5100 | 4.0 | 384 | 384 |

The accessible tangent rank **equals** the full Grassmannian dimension in every
case: the network explores the whole Grassmannian, not a lower-dimensional
submanifold.
