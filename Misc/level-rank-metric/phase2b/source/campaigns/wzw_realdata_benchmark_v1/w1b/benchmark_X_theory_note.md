# Benchmark X theory map (no fitting performed)

Benchmark X is the asymmetric Fig. 6 grid `(T, tau_13, tau_2) -> G_13`, 182
tunings on a 14 x 14 x 6 grid. **Nothing was fitted in W1B.** This note only
identifies the perturbation and scaling variables a future campaign would use.

## Which perturbation drives the crossover

In the Affleck-Ludwig conformal embedding

    su(2)_k  x  su(k)_2  x  u(1)

the spin sector carries the Kondo physics and the **channel sector** `su(k)_2`
carries channel-symmetry breaking. Opening QPC2 (`tau_2 > 0`) away from the
symmetric point is precisely a channel-anisotropy perturbation, so the operator
that drives the crossover is the **adjoint primary of `su(k)_2`**, not anything
in the `su(2)_k` spin sector.

Its boundary dimension follows from the same Sugawara formula used in gate T0,

    Delta_chan = C_2(adj) / (2 (2 + k)) = 2k / (2 (2 + k)) = k / (k + 2)

    k = 2 -> Delta = 1/2       k = 3 -> Delta = 3/5

Both are **relevant** (`Delta < 1`), which is the CFT statement that the
overscreened fixed point is unstable to channel anisotropy — exactly the
instability the Fig. 6 grid sweeps.

## Scaling variables

A relevant coupling `g` of dimension `1 - Delta` generates a crossover scale

    T*  ~  |g|^{1 / (1 - Delta)}

    k = 2 -> exponent 2        k = 3 -> exponent 5/2

so the natural scaling variable is `T / T*(g)`, and the conductance should
collapse onto

    G(T, g)  =  G*  +  F( T / T*(g) )

with `F` a universal crossover function of one variable and `G*` the symmetric
fixed-point value.

## What can and cannot be derived without fitted experimental scales

Derivable from BCFT alone, no experimental input:

* the identity of the driving operator (`su(k)_2` adjoint);
* its dimension `k/(k+2)`;
* the crossover exponent `1/(1 - Delta)` = 2 and 5/2;
* the one-variable collapse form above.

NOT derivable, and therefore a fitted nuisance quantity:

* the non-universal amplitude relating the microscopic detuning (some function
  of `tau_2 - tau_13`, or of `tau_2` itself near the 2CK end) to the boundary
  coupling `g`. Only the *exponent* is universal.

The no-leakage discipline carries over unchanged: that amplitude must be
estimated from **warm rows of training configurations only**, and the published
fitted crossover temperatures `T_co` in DataFig5D/5E — which were inferred using
low-temperature measurements — are forbidden as features or normalisations, for
the same reason `T_K` is forbidden in W1B.

## Status

`BENCHMARK_X_THEORY_MAP_DRAFTED_NOT_FITTED`. No X model was trained in W1B.
