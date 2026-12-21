# WZW operator rebuild — status

| gate | verdict |
|---|---|
| R1 | **`FERMIONIC_AFFINE_SUN_K_CERTIFIED`** |
| R2 | **`LEVEL_RANK_CONFORMAL_EMBEDDING_CERTIFIED`** |
| R3 | **`NEURAL_CAR_LIFT_CERTIFIED`** (with a vacuity caveat) |
| R5 | **`FERMIONIC_LEVEL_RANK_BRANCHING_CERTIFIED`** |
| R6 | **`NOT_RUN`** — now well-posed, but not built |

## R1 — the sign, derived

`NK` complex chiral fermions, exact CAR (Jordan–Wigner, anticommutators exact to
`0.0`), Fock inner product positive definite, vacuum annihilated. Current modes
are normal-ordered bilinears `J^a_m = :Q_{A}:` with
`A^a_m = T^a ⊗ I_K ⊗ Shift(m)`, and the exact algebra of such bilinears is

    [:Q_A:, :Q_B:] = :Q_{[A,B]}: + tr(P A (1-P) B) - tr(P B (1-P) A)

The Schwinger term is **computed, not inserted**, and comes out exactly
`K (delta^{ab}/2) m delta_{m+p,0}` — level `K`, `kappa = delta/2` — with deviation
`0.0`–`8.9e-16` for every atlas theory. The structure-constant part is exact on
the interior of the mode grid; the residual is supported **only** on the outermost
`|m|` modes at each edge and is exactly zero inside, i.e. a pure truncation
artifact, verified directly.

    J^a(z) J^b(w) ~ K delta^{ab}/2 /(z-w)^2 + i f^{abc} J^c(w)/(z-w)

**Why the sign flips.** The closed fermion loop contributes an extra `-1` which,
combined with the antisymmetry of `1/(z-w)`, makes the central term **positive**.
Commuting bilinears lack that loop sign and give `sigma_k/sigma_f^2 = -1` — the
P0 no-go. One Wick sign is the entire difference.

## R2 — both algebras in one Fock space

Flavour currents `Jtilde^A_m` with symbol `I_N ⊗ S^A ⊗ Shift(m)` realise
`su(K)_N` at level exactly `N` (deviation `<1e-9`). Mutual commutant is exact:
`[T^a ⊗ I_K, I_N ⊗ S^A] = 0` and the Schwinger term vanishes because
`tr(T^a) = tr(S^A) = 0`; both checked numerically for every atlas pair.

`J_U(1) = sum_{i,r} :psibar psi:` has level exactly `NK`.

Central charges in exact rational arithmetic, every atlas pair:
`c_{N,K} + c_{K,N} + 1 = NK` — e.g. SU(2)_3: `3/5 + 16/5 + 1 = 6`. The
stress-tensor identity `T_fermion = T_{SU(N)_K} + T_{SU(K)_N} + T_{U(1)}` is
certified **via** that identity together with the exactly realised levels and the
vanishing commutant; a complete operator proof is **not** attempted and **not**
claimed.

## R3/R4 — the lift works; the network is the weak part

The existing feature layer, read from `kernels.finite_radial_bg_kernel`, is

    K_Lambda(z,w) = sum_{n=0}^{Lambda} z^{-n-1} w^n = (1 - (w/z)^{Lambda+1})/(z-w)

— exactly the radially ordered expansion of the chiral propagator, i.e. the
positive-mode **Hardy basis** `z^{-n-1/2}`. It is therefore a valid one-particle
CAR architecture: features orthonormal to `2.3e-16`, and the contraction converges
geometrically,

| width | max error | geometric bound |
|---|---|---|
| 8 | 1.21e-03 | 1.49e-03 |
| 16 | 1.62e-06 | 2.00e-06 |
| 32 | 2.92e-12 | 3.61e-12 |
| 64 | 4.97e-16 | — |

**Positivity, stated precisely.** What is required is Hilbert-space positivity of
the CAR representation, **not** pointwise positive-definiteness of `1/(z-w)` as a
classical covariance. The latter is false: `[1/(z_i - z_j)]` is antisymmetric with
hermitised minimum eigenvalue `-1.92`. The Szegő kernel `1/(1 - z conj(w))` is the
positive-definite object (minimum eigenvalue `+0.17`). Conflating the two is the
error that produced the falsified classical construction.

**What the network contributes — honestly, almost nothing.**

* *Deterministic Hardy truncation*: mathematically valid, but a **fixed basis**.
  The network plays no role beyond relabelling modes. This meets hard stop 5: with
  the fixed basis alone the neural contribution **is** vacuous, and the operator
  reconstruction does not depend on it.
* *Random neural features*: each draw is a valid CAR algebra with the **wrong**
  contraction (per-draw error `0.69` at width 32); only the ensemble average
  approaches the propagator (`0.046`). Averaging over draws is a classical average
  over operator algebras — not a single fermionic Fock space.
* *Learned isometry*: the one non-vacuous role found. A parameterised isometry `U`
  on mode space preserves CAR exactly and leaves the contraction unchanged
  (deviation `2.9e-12`), so a network can carry genuine parameters without
  breaking the algebra.

## R5 — branching

For every integrable weight of every atlas theory, exactly:

    h^{SU(N)_K}_lambda + h^{SU(K)_N}_{lambda^T} + |lambda|^2/(2NK) - |lambda|/2 = 0

The transpose map is **injective but not surjective** on weights (4→6, 5→10,
6→15, 15→20, 7→21), so **no primary-level bijection exists**. The frozen AG4/AG5
bridge pairs simple-current **orbits**, and those counts agree exactly (2↔2, 3↔3,
3↔3, 5↔5, 4↔4). The two maps are consistent; the U(1) charge `|lambda|` is the
missing bookkeeping. Neither map was modified.

## R6 — not run, but no longer ill-posed

P1 was blocked because there was no ambient object in which to define the
transport. R2 now supplies exactly that: `SU(2)_3 × SU(3)_2 × U(1)` inside the
`NK = 6` fermion Fock space, i.e. the ambient `SU(6)_1`. R6 is therefore
**unbuilt rather than blocked**. Remaining: the two `2×2` KZ connections, the
`SU(6)_1` correlator, its channel decomposition, the pairing rank, and
braid/monodromy compatibility.

## Theorem hierarchy (R7), restricted to what the gates support

* **Theorem A** (classical no-go) — established in P0; unchanged.
* **Theorem B** (operator reconstruction) — **supported**: CAR lift realises
  `su(N)_K` with level and signs derived.
* **Theorem C** (simultaneous dual realization) — **supported**: one Fock space
  carries `su(N)_K × su(K)_N × u(1)`, mutually commuting, with the exact
  central-charge identity. The full stress-tensor operator identity is *not*
  claimed.
* **Theorem D** (neural approximation) — **supported only in a weak form**: the
  declared feature architecture converges geometrically to the one-particle
  chiral kernel; but with the fixed Hardy basis the network's mathematical role is
  vacuous, so this is a statement about a basis truncation, not about learning.
* **Theorem E** (block transport) — **not supported**; R6 not run.
