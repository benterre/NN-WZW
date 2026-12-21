# P1 — Status: `COMMON_OBSERVABLE_NOT_YET_READY`

Chosen pair: **SU(2)_3 <-> SU(3)_2**.

## Block spaces (computed exactly from the frozen fusion tensor)

s-channel four-point dimension `sum_p N_ab^p N_pc^d`. For four external
fundamentals:

| side | external | block-space dimension |
|---|---|---|
| SU(2)_3 | four `j = 1/2` | **2** |
| SU(3)_2 | four fundamentals (naive transpose) | **0** |

## KZ benchmark — PASS

The su(2)_3 four-point block space was integrated directly from the
Knizhnik–Zamolodchikov equation

    (k+2) d/dz Psi = [ Omega_12/z + Omega_13/(z-1) ] Psi

on the 2-dimensional singlet subspace of `(1/2)^{(x)4}`, by RK4 with 20000 steps
and identity initial normalisation. Maximum residual of `D_KZ b = 0` across
sampled interior points: **9.3e-11**. The block space is confirmed 2-dimensional
by an independent route (singlet counting in the tensor product) agreeing with
the fusion computation.

## Blocker — the transport map is not constructed

The naive Young-transposition transport **fails**, and this is the substantive
finding. The su(2)_3 fundamental (one box) transposes to the su(3)_2 fundamental
(one box), but four su(3) fundamentals contain **no singlet** — `3^{(x)4}` has no
invariant, since SU(3) singlets need a multiple of three boxes. So the left block
space is 2-dimensional while the transported right block space is empty.

What is missing: level-rank duality for `SU(N)_K x SU(K)_N` is a statement about
the coset **including the U(1) factor**, and it acts on simple-current **orbits**,
not on individual primaries. A block-level transport therefore needs the U(1)
charge bookkeeping and the orbit-resolved correspondence. Neither is present in
the frozen backend, and neither may be invented here.

Consequently the projective fidelity, amplitude error, phase-sensitive error and
monodromy residual are all recorded as `NOT_AVAILABLE_transport_map_undefined`
rather than filled with numbers from an unjustified map.
