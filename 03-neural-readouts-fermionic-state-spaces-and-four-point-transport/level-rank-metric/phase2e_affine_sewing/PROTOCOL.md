# Phase 2e protocol — affine-sewn CAR conformal blocks

Everything below was fixed before any block value was computed.

## Frozen inputs (read only, never modified)

| input | source |
|---|---|
| KZ systems, cross-ratio interval `[0.1, 0.9]`, 161 nodes, 5 contiguous blocks | `campaigns/phase2_test1_common_observable_v1/` (commit `06aacac`) |
| level-rank pairing `P`, U(1) factor `x^{1/6}(1-x)^{1/3}` | `block_transport_map.json` (same commit) |
| CAR mode algebra, Schwinger term, certified generators | `nnwzw/operator/car.py` (R1–R5, commit `188cad6`) |
| classical sign theorem | `nnwzw/positivity/` (P0, commit `df16e07`) |
| charged local-wedge readout and its verdict | `level-rank-metric/phase2d/` (commit `b97ae7a`) |

## Preregistered numerical parameters

| parameter | value |
|---|---|
| descendant cutoff, su(2)_3 | `N_MAX_SU2 = 8` |
| descendant cutoff, su(3)_2 | `N_MAX_SU3 = 4` |
| Gram rank threshold (relative) | `1e-9`, frozen in `nnwzw/affine/module.py` |
| KZ reference Frobenius order | 80 |
| KZ integration | frozen RK4, 80000 steps, frozen interval |
| Sugawara `L_0` verification grade | `<= 3` (cost cap; the identity is exact where checked) |
| CAR/Fock window widths | 4 and 5 (result accepted only where window-independent) |

## Conventions

* Algebra basis: `sl(N)` matrix units `{E_ij} u {H_a}`, integer structure constants,
  invariant form `tr(XY)` in the defining representation.  Affine bracket
  `[X_m, Y_n] = [X,Y]_{m+n} + k m delta_{m+n,0} tr(XY)`; the central term is the
  Schwinger term of `nnwzw/operator/car.py`, derived from the Dirac sea.
* Compact real form for the adjoint: `E_ij^dagger = E_ji`, so the grade Gram is
  the Shapovalov form and is positive definite on the integrable quotient.
* Conformal weights come from the quadratic Casimir of that basis alone.  No KZ
  solution, and no duality input, enters any module or coupling.
* Frame `(z_1, z_2, z_3, z_4) = (0, x, 1, infinity)`; the moving point is `z_2`,
  so the residue at `x = 1` is `Omega_23`.
* PBW words are basis-normalised by `d_I = sqrt(G_II)` before the rank cut.  This
  is a similarity of the basis under which `D_n^T G_n^+ C_n` is *exactly*
  invariant; it is applied so that the frozen relative threshold is not swamped
  by the `45^n` growth of the raw Gram entries.  It is not a tolerance change.

## Gate order and stop rule

S0 (no-go) -> S1 (modules) -> S2 (Gram/null/projector) -> S3 (Ward couplings)
-> S4 (sewing) -> S5 (leading exponents, first hard stop) -> S6 (su(2)_3
convergence) -> S7 (su(3)_2, independent) -> S8 (frozen pairing) -> S9
(monodromy).  S5 had to produce `x^{2/5}` before any comparison with the frozen
KZ solution; if the channel ratio had stayed `x^0` the campaign stops there.

## What would have falsified each gate

* S5: a channel ratio with exponent other than `2/5` (su(2)_3) or `2/5` (su(3)_2
  in the form `h_6 - h_3bar`), or a vanishing leading coefficient.
* S6/S7: a sewn series coefficient disagreeing with the KZ recursion built from
  the frozen residue matrices.
* S8: a non-zero exponent sum on a frozen pair, a non-constant pairing invariant,
  or a pairing matrix differing from the frozen one.
* S9: a monodromy residual that does not fall under refinement and has no
  analytic counterpart.
