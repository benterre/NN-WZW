# Multirank algebra handoff

The workstream is complete within its explicitly recorded selected-sector scope. No original manuscript or frozen alpha-study file was edited, and no GPU was used.

**Read first:** `REPORT.md`, `results/registry.json`, `analysis/summary.json`, `group_tensor_results.json`, and `lift_full_bank_results/results.json`. `REVIEW_NOISE.md` records an independent mathematical review of the covariance work.

## Established results

1. All 29 requested ordered pairs were executed. All 14 core/control pairs have complete current matrix and stress readouts, literal affine checks, and rank-aware selected current/stress moment banks. The 15 extension pairs have exact full-Cartan-span reductions and selected Cartan moments, not completed full root/stress banks. Shared parents are reused. Counts and hashes are explicit.
2. Every root tensor of diagonal generators scales by $k^2$ under the replicated embedding. This proves the all-alpha two-current finite-width coefficient factor and recovers nine at level three. Total higher cumulants additionally contain different scalar power sums.
3. Direct $TT$ has degree one in every core pair. Every nontrivial baseline-parent core $TT$ has degree three. Opposite-root $JJ$, root-Cartan $JJJ$, $JJJJ$, $TJ$, and $TJJ$ have degrees one, two, three, one, and two respectively in the tested banks. The higher-rank three-root cycle has degree one.
4. The midpoint of coset and physical Sugawara stress removes every cubic $TT$ radial coefficient in eight separately computed pairs. It leaves degree two. The exact common factor is $(1-2\eta)^2$, with $\eta$ the stress interpolation parameter. The pure physical Sugawara endpoint does not remove the degree-three term. The all-core coset cubic recipe factors through a crossed-root count. Arbitrary-rank exhaustiveness of the midpoint recipe identity is not yet proved.
5. In the unchanged original 104-real metric at alpha 1.04 and width 8192, coset/midpoint/physical full width errors are 0.0086679702, 0.0087121503, and 0.0092623314. On the 128-real fresh bank they are 0.0086851713, 0.0089359160, and 0.0095718095. Thus the midpoint's better isolated $TT$ result does not improve the full width-bias metric. It worsens $TJJ$ while changing finite-cutoff Ward residuals differently.
6. With independent ghost pools, one common spectral law, one real Cartan, and an active-feature budget, the exact continuous bias lower bound is attained by widths proportional to absolute root weights. Replication increases the optimum fixed-budget bias coefficient by $k^4$. This is a declared-class deterministic lower bound, not a measured speedup or a theorem for arbitrary spectral allocations.
7. Executed 232 exact-conditional-MSE allocation cases, with feasible integer allocations and continuous supporting-plane gaps below $4.3\times10^{-6}$ relative. Their positive curvature checks use numerically integrated coefficients; they are not outward interval quadrature certificates. Raw covariance is a different quantity.

The noise author's paired raw experiment at alpha 0.48, width 64, and 2048 shared-feature draws found empirical $TT$ trace ratios about 9.72 for midpoint/coset and 125.3 for physical/coset. The positive envelopes are too loose to certify these population ratios. This is further evidence against inferring noise improvement from cancellation of a chiral coefficient; see `../noise/results/lift_noise_v1/`.

## Verification and limits

Forty-two tests pass. They include exact Cartan reduction versus generic feature partitions, root sums on every pair, proper affine normal products, a separate finite-annulus kernel check, diagonal reduction versus full recursion, insertion-reversal canonicalization, and the original full-bank anchor. Quadrature orders 24 and 32 agree within $2.87\times10^{-14}$ under the documented per-recipe relative-or-unit scale.

Expanded off-diagonal readouts above SU(12) were replaced by a proved diagonal reduction after profiling. Inherited cache retention was repaired locally in the new modules; existing baseline modules were not modified. Interrupted attempts retain their completed cells and have no claimed terminal flush. The successful resumed atlas, final checks, allocation, plots, and full-bank lift runs record their relay states. No viewer confirmation is claimed.

A failed stress polynomial-GCD diagnostic arose from leaving reversed harmonic signatures noncanonical, not from a physical counterexample. Its invalid file is preserved; the repaired operation uses the exact parity identity before symbolic comparison. All eight midpoint identities then pass.

The primary-source hypothesis check uses Ostrik-Sun's simple integrable vacuum branching theorem and its unique vacuum-factor consequence. It does not assert the commutant identity in an unrestricted auxiliary Fock space. The physical quotient, finite regulator, finite readout, and finite neural ensemble remain separate throughout.

## Interfaces

- `atlas.build_pair(N,k)` returns rational current matrices, parent denominator, coset stress, physical Sugawara stress, and their difference.
- `atlas.generator_specs(N)` returns rational Cartan and root directions; `atlas.cartan_moment(...)` produces exact radial recipes from root/scalar tensors.
- `large_cartan.build_large_pair(N,k)` returns only diagonal matrices; absent off-diagonal entries are deliberate and must not be interpreted as full currents.
- Scalar polynomial variables are $\xi_i=\sqrt{\lambda_i}s_i$. Multiply a monomial by the product of its scalar square-root factors before using a sampler expecting unit-contraction $s_i$ fields.
- `allocations.noise_coefficients(...)` and `optimize_allocation(...)` concern the one-Cartan radial conditional estimator and active ghost features only.

No commits were made by this subtask. The parent task owns the final repository commit and publication.
