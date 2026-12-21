# `level_rank_capacity_v1`

Architecture-native resource and capacity profiles for the level-rank pairs
already certified in this repository. **No duality is claimed anywhere** — every
number below is a cost or a capacity of a construction that was certified
elsewhere.

## Scope correction: U(3)₇ ↔ U(7)₃ is not certified here

The mission singles out `U(3)_7 ↔ U(7)_3`. That pair is **not** in this
repository's certified set. The frozen affine-current certification
(`outputs/sun_neural_affine_current_certification.csv`) covers

```
SU(2)_3  SU(2)_4  SU(2)_5  SU(3)_2  SU(3)_4  SU(4)_2  SU(4)_3  SU(5)_2
```

which gives four level-rank pairs with **both sides present**:

```
SU(2)_3 <-> SU(3)_2      SU(2)_4 <-> SU(4)_2
SU(2)_5 <-> SU(5)_2      SU(3)_4 <-> SU(4)_3
```

The U-side shadow certified here is `U(2)_3 ↔ U(3)_2`. The certified set tops
out at rank+level 7; `(3,7)` is well outside it. Its profile is computed from
the same analytic cost laws and is labelled **EXTRAPOLATED, not certified** in
every output file. I did not promote it.

## A. Primitive and local costs

From the production readout
`J_M(z) = Σ_{r=1}^K :χ_{r,i}(z) M^i_j ψ^j_r(z):`:

| quantity | law | under `N ↔ K` |
|---|---|---|
| primitive scalar channels / regulator mode | `2NK` | **invariant** |
| current output dimension | `N²−1` (su), `N²` (u) | **not invariant** |
| tensorized current multiplications | `N²K` | ratio **`N/K`** |
| tensorized current additions | `N²(K−1)` | — |
| current-output memory | `2(N²−1)` real words | not invariant |

Architectural versus implementational: the counts above follow from `(N,K)` and
the readout alone. The linear projection onto a basis of `su(N)` is a fixed
matrix of `N²(N²−1)` entries and is reported separately, never folded in.

**Control:** an actual loop-counted contraction reproduces the analytic
multiply/add counts on 10/10 cases, and agrees with `einsum` numerically.

## B. Current-kernel capacity

Wick on the implemented constructor — not the formal OPE — gives, with
`⟨ψ_i(z)χ_j(w)⟩ = δ_ij/(z−w)`, a double contraction and hence

```
<J^A(z_i) J^B(z_j)>  =  K · κ^{AB} · H_ε(i,j),      H_ε(i,j) = 1/((z_i−z_j)² + ε²)
```

This holds **exactly** for the implemented regulator: on all 40 (pair, grid)
combinations the directly Wick-contracted Gram equals `K(κ ⊗ H_ε)` to
`≤ 7×10⁻¹⁵`. With the basis normalised to `tr(T^AT^B) = ½δ^{AB}`, `κ = ½I`, so
the factorization is clean.

Everything then follows from the factorization, and each was checked against
the directly built matrix:

```
rank         = rank(κ) · rank(H)          = (N²−1) · P        (P = sample points)
spectrum     = { K κ_a μ_p }              (N²−1)-fold degenerate over spec(H)
trace        = K · tr(κ) · tr(H)
‖Gram‖       = K · ‖κ‖ · ‖H‖
d_eff(λ)     = Σ_p (N²−1) · (Kμ_p/2) / ((Kμ_p/2) + λ)
```

All exact on the declared grid `λ ∈ {10⁻³, 10⁻², 10⁻¹, 1, 10}` and sample
grids `(P,ε) ∈ {(6,.30), (8,.30), (8,.10), (12,.05)}`.

The structure worth naming: **`K` sets the amplitude, `N²−1` sets the
multiplicity.** They enter `d_eff` in completely different ways, which is why
the two sides of a level-rank pair have different kernel capacity even though
their primitive counts agree exactly.

## C. Semantic-interface invariants

Read only from frozen artifacts; hashes recorded. These are **backend**
semantics — they originate in the target CFT, not in the network, and are not
called neural quantities.

| quantity | law |
|---|---|
| U-primary count | `C(N+K, N)` — **invariant** under swap |
| SU-primary count | partitions in `(N−1)×K` box — not invariant |
| SU orbit quotient order | `N` |
| fusion tensor size | `C(N+K,N)³` |
| nonzero fusion count | **not available** from any frozen artifact — not computed rather than guessed |
| bridge-map cardinality (`U(2)_3↔U(3)_2`) | 10, all PASS, transpose a bijection |

## D. Capacity profiles

| pair | `C_primitive` | `C_current_width` | `C_current_compute` | `d_eff(1.0)` | `C_semantic_backend` |
|---|---|---|---|---|---|
| (2,3) vs (3,2) | 12 / 12 | 3 / 8 | 12 / 18 | 22.6 / 58.6 | 10 / 10 |
| (2,4) vs (4,2) | 16 / 16 | 3 / 15 | 16 / 32 | 22.9 / 109.9 | 15 / 15 |
| (2,5) vs (5,2) | 20 / 20 | 3 / 24 | 20 / 50 | 23.1 / 175.8 | 21 / 21 |
| (3,4) vs (4,3) | 24 / 24 | 8 / 15 | 36 / 48 | 61.2 / 113.0 | 35 / 35 |
| **(3,7) vs (7,3)** *(extrapolated)* | 42 / 42 | 8 / 48 | 63 / 147 | 62.4 / 361.8 | 120 / 120 |

Two of the five quantities are exactly swap-invariant — `C_primitive` and
`C_semantic_backend` — and three are not. The measured profiles say the same
thing in every pair: **the small-`N` side is cheaper on every non-invariant
axis**, by `N/K` in compute and by roughly `(N²−1)/(K²−1)` in kernel capacity.

For 3×7 versus 7×3 the direction is therefore `(3,7)`: same 42 primitive
channels and same 120 backend primaries, but 8 currents against 48, 63
multiplications against 147 (ratio 3/7), and `d_eff(1) ≈ 62` against `≈ 362`.
That is the measurement, not an assumption — the profile was computed both ways
and the ratio reported.

## E. Controls

| control | result |
|---|---|
| direct tensor contraction vs analytic counts | ✓ 10/10 |
| direct Gram spectrum vs Kronecker formula | ✓ 40/40 grids |
| wrong copy multiplicity breaks level scaling | ✓ `K→2K` doubles the trace |
| shuffled generator basis preserves spectrum | ✓ to `10⁻⁸` |
| `J/√K` removes amplitude, not multiplicity | ✓ norms equal, ranks 64 vs 120 |
| semantic counts reproduce frozen hashes | ✓ recorded for all sources |

## Claim boundary

These are operational costs and capacities of an already-certified
construction, on a declared `λ` grid and declared sample grids. No duality is
claimed, no statement is made about learnability, and `(3,7)` is extrapolated
from the analytic laws rather than certified. The `nonzero fusion count` is
left empty because no frozen artifact supplies it.
