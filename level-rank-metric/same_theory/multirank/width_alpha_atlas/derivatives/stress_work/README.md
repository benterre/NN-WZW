# Exact stress extension for derivative correlators

This extends the existing baseline coset stress to all 29 rank-level pairs. The implementation does not substitute a Cartan stress or the alternative physical Sugawara polynomial. The latter differs from the baseline at finite width.

The direct realization has rank $N$ and level $k$. Its free-field stress is the same recursive expression used by `exact_readout.py`. Writing $\xi_i$ for its scalar field, $p_{ij}$ and $q_{ij}$ for its ghost fields, and $\lambda_i=(k+N)/[(N-i)(N-i-1)]$, the direct stress is

```math
T_A=\sum_{i=0}^{N-2}\frac{\xi_i^2+\partial\xi_i}{2\lambda_i}-\sum_{0\leq i<j<N}p_{ij}\partial q_{ij}.
```

Here $\partial$ is the same chiral derivative as in the original readout. The parent has rank $R=Nk$ and level 1. Its denominator current matrix, with indices $a,b\in\{0,\ldots,k-1\}$, is

```math
D_{ab}=\sum_{u=0}^{N-1}J^{\mathrm{parent}}_{uk+a,uk+b}.
```

The transported stress is

```math
T_B=T_{\mathrm{parent}}-\frac{1}{2(N+k)}\left[\sum_{a,b=0}^{k-1}:D_{ab}D_{ba}:_{\mathrm{aff}}-\frac1k:\!\left(\operatorname{Tr}D\right)^2\!:\!_{\mathrm{aff}}\right].
```

The affine normal products include all derivative contraction terms from the original exact Wick construction. The trace vanishes exactly, but the original implementation retains its subtraction to make the convention explicit. The level 1 parent stress uses the same free-field expression with $N$ replaced by $R$ and $k$ by1.

Only entries of the full parent current matrix required for $D$ are constructed. This is an exact evaluation of the original recurrence on demand, not an approximation: denominator entries connect indices in the same block of size $k$, so their lower-triangular separation is at most $k-1$. The original full matrix unnecessarily constructs much longer separations for this calculation.

For the subsequent finite-width TT moment, two polynomial monomials can be joined only when their scalar parity and ghost charge modulo 4 are opposite, as in the frozen compiler. The new speed improvement applies one additional exact condition. For each species appearing in only one monomial, its full finite-width, single-position moment must be nonzero. A species whose exact rational `moment_recipe` is empty cannot contribute unless it appears in both monomials. This permits an indexed join of the two monomial sets.

This condition is stronger than merely sharing charge, but it is **not Gaussian pruning**. For example, at one position the exact $pq$ and $\xi^2$ recipes vanish, whereas $p^2q^2$ and $q^4$ have nonzero terms of order $1/m$, where $m$ is neural width. The implementation retains the latter. The regression test includes both counterexamples and compares the full resulting rational recipe with the unpruned compiler.

The output `production/recipes.pkl` has the mapping `pair_label -> {A: TT_recipe, B: TT_recipe}`. Each recipe maps `(inverse_width_power, radial_factor_tuple)` to a pair of exact rational real and imaginary coefficients. It is compatible with the existing coefficient integrator and can be differentiated algebraically with respect to insertion positions before integration.

Validation already executed:

- Every entry, scalar variance and stress expression of the lazy recurrence equals the original full recursive construction for ranks 2, 3, 6 and 8, including nontrivial levels.
- The finite-law support join preserves non-Gaussian single-position terms and exactly matches the unpruned symbolic compiler on an independent mixed polynomial.
- Every one of the 14 frozen core-pair A/B TT recipes matches exactly as rational data.
- Eleven tests passed. The actual small workload connected to Progress Relay and confirmed bounded final flushing; the production run records its own connection and flush outcome.

Reproduce from the repository root using the project interpreter:

```powershell
.venv/Scripts/python.exe level-rank-metric/same_theory/multirank/width_alpha_atlas/derivatives/stress_work/stress_recipes.py --output level-rank-metric/same_theory/multirank/width_alpha_atlas/derivatives/stress_work/reproduced --pairs all
.venv/Scripts/python.exe -m pytest level-rank-metric/same_theory/multirank/width_alpha_atlas/derivatives/stress_work/test_stress.py -q
```

The complete production timings, term counts, exact overlap checks and source hashes are in `production/results.json`. The renderer and derivative coefficient campaign supply their separate quadrature and grid checks. These exact TT expressions extend support for stress derivatives; they do not establish missing higher non-Cartan current components or a complete current-tensor bank on the 15 extension pairs.

Production completed all 29 pairs in 392.163 seconds. The largest case, $N=3$, $k=8$, constructed 903,847 exact parent-coset monomials and completed in 136.057 seconds. Every nonidentity parent TT recipe has 68 radial terms with powers $m^0,m^{-1},m^{-2},m^{-3}$; every direct recipe has 5 terms with powers $m^0,m^{-1}$. Both identity controls agree as exact rational dictionaries. Progress Relay connection and bounded final flushing were verified for the full run. `MANIFEST.json` records the implementation, original source, recipe-bank and test-result hashes. No GPU was imported or queried.
