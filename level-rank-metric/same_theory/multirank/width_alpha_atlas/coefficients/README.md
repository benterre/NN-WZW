# Dense coefficient data

These files contain independently evaluated coefficients at **301 distinct alpha values**, equally spaced on $[-2,2]$ and including zero exactly. They supply the horizontal-width polynomial for the heatmaps; no alpha or width interpolation is involved.

The source is the frozen exact rational recipe bank in `algebra/results/recipes.pkl`, with the baseline parent-minus-denominator coset stress readout. All 29 ordered pairs are included: fourteen current/stress or identity cases and fifteen Cartan-only extensions. Across the pairs there are 305 supported components per representation, each at two inherited position configurations. An absent sector is absent from the component list; it is not replaced by a zero array.

## Reference and law

The regulator is $p_{\mathrm{IR}}=0.03$, $p_{\mathrm{UV}}=24$, $\epsilon_p=0.3$, and $p_0=1$. The scalar and ghost frequency pools follow the inherited canonical independent-pool prescription. The spectral exponent $\alpha$ changes the positive frequency law and compensating feature factors together. The frequency magnitude is $p$ and its angle is $\theta$:

```math
P_\alpha(p,\theta)=\frac{e^{-\epsilon_p p}(p/p_0)^{2\alpha}}{2\pi L_\alpha p},\qquad
L_\alpha=\int_{p_{\mathrm{IR}}}^{p_{\mathrm{UV}}}e^{-\epsilon_p p}(p/p_0)^{2\alpha}\frac{dp}{p}.
```

The exact finite normalizer is evaluated at every alpha node. The positions, regulator, recipe hashes and source-code hashes are recorded in `metadata.json` and each pair's JSON file. Nothing is changed in the manuscript or frozen readouts.

For representation $R$, component $O$ and fixed regulator/positions $\rho$, the stored coefficients $c_{R,O,j}$ give the raw complex correlator $G_{R,O}$ at positive integer width $m$:

```math
G_{R,O}(m,\alpha;\rho)=\sum_{j=0}^{4}c_{R,O,j}(\alpha;\rho)m^{-j},\qquad
\Delta_{R,O}(m,\alpha;\rho)=\sum_{j=1}^{4}c_{R,O,j}(\alpha;\rho)m^{-j}.
```

The Gaussian-elementary reference at the same finite regulator is the representation's own $c_{R,O,0}$. The fifth coefficient slot is padding: the actual maximum degree of this frozen bank is three. Plotting must retain all nonzero powers, apply the inherited engineering and generator scales, and use the appropriate realified metric. The coefficient files themselves contain **unscaled** complex moments. Connected-current recipes already subtract finite-width lower moments before their own Gaussian reference is taken.

## File schema

Each `N{N}_k{k}.npz` has the following arrays. Its corresponding JSON gives the ordered `component_keys` and positions. Here $C$ denotes that pair's number of supported components.

| Array | Shape | Meaning |
|---|---|---|
| `alpha` | `(301,)` | Independently integrated coordinates |
| `coeff_A`, `coeff_B` | `(2,C,301,5)` | Position, component, alpha, inverse-width power |
| `coeff_error_A`, `coeff_error_B` | `(2,C,301,5)` | Empirical numerical error indicator |
| `absolute_term_sum_A`, `absolute_term_sum_B` | `(2,C,301,5)` | Sum of moduli of the exact-recipe terms after numerical evaluation |
| `quadrature_delta_24_32_A/B` | `(2,C,301,5)` | Absolute difference between two quadrature orders |
| `quadrature_delta_32_40_halfstep_A/B` | `(2,C,301,5)` | Absolute difference with finer, higher-order quadrature |
| `exact_zero_A`, `exact_zero_B` | `(C,5)` | Degree absent from the exact rational recipe |

An entire component's finite-width bias is structurally zero only when every positive-degree slot of its exact-zero mask is true. Numerical cancellation below the error indicator is a separate status. Degree-zero masks describe the reference, not the bias. Unavailable correlators must not be inferred from either kind of zero.

## Integration and numerical resolution

The production run shares 215 distinct radial integrals and 522 products across all pairs. Each of the 301 alpha values and both position configurations is evaluated with all three rules:

| Rule | Maximum interval length | Nodes per position |
|---|---:|---:|
| Composite Gauss, order 24 | 0.35 | 1,968 |
| Composite Gauss, order 32 (stored value) | 0.35 | 2,624 |
| Composite Gauss, order 40 | 0.175 | 5,920 |

The recipe sums use compensated complex summation. If $c_{24}$, $c_{32}$ and $c_{40}$ denote the three coefficient estimates, $S_{32}$ the sum of absolute recipe terms at order 32, and $u$ the machine epsilon, the stored numerical indicator is

```math
e_c=\max\bigl(|c_{32}-c_{24}|,|c_{40}-c_{32}|\bigr)+16uS_{32}.
```

This is a convergence and roundoff indicator, **not a rigorous interval bound**. At a width $m$, the component-level indicator can be propagated as $\sum_{j\ge1}e_{c,j}/m^j$ before engineering scaling. It should inform below-resolution masks and near-optimal regions rather than replace small computed errors by clipped values.

Over the full bank, the largest discrepancies divided by $\max(1,|c_{32}|)$ are $1.6712\times10^{-12}$ for orders 24/32 and $3.7500\times10^{-12}$ for order 32/finer order 40. The largest similarly scaled indicator is $9.2874\times10^{-12}$. The extended alpha interval $[-2,-1)$ was directly checked by all three rules; it was not extrapolated from the old table.

The saved 61-node bank is preserved. Sixteen of its alpha nodes coincide with this grid and are checked directly. Additional independent 60-digit finite-annulus integrals target the largest coefficient cancellations, a negative-alpha endpoint, and a connected fourth moment. Detailed locations, discrepancies, exact-zero tests and identity comparisons are in [`../precision_checks/results.json`](../precision_checks/results.json). Hashes of the delivered coefficient files are in [`../precision_checks/coefficient_sha256.json`](../precision_checks/coefficient_sha256.json).

The 16-node overlap has maximum scaled discrepancy $6.5567\times10^{-13}$. Both identity controls agree bitwise between A and B, and every exact recipe-zero slot is bitwise zero. All five 60-digit checks lie inside their stored indicators; the largest scaled discrepancy is $1.1526\times10^{-13}$. These checks include the most cancellation-sensitive degree-one, degree-two and degree-three coefficients in the evaluated bank. The maximum ratio of absolute term sum to coefficient magnitude among the positive-degree coefficients is about 2,423. The alpha $-2$ endpoint TJJ check has scaled discrepancy $1.5638\times10^{-15}$.

## Reproduction and progress

From the project root, create a new output directory:

```powershell
.venv/Scripts/python.exe level-rank-metric/same_theory/multirank/width_alpha_atlas/coefficient_engine.py --output level-rank-metric/same_theory/multirank/width_alpha_atlas/coefficients_reproduced
.venv/Scripts/python.exe level-rank-metric/same_theory/multirank/width_alpha_atlas/precision_checks.py --coefficients level-rank-metric/same_theory/multirank/width_alpha_atlas/coefficients_reproduced --output level-rank-metric/same_theory/multirank/width_alpha_atlas/precision_checks_reproduced
```

The production coefficient run used 39.64 CPU seconds and 69.71 elapsed seconds. No Monte Carlo draws or GPU operations were used. The short actual-script pilot and full coefficient run both confirmed a live Progress Relay connection and bounded terminal flush. Eleven offline wrapper lifecycle tests passed, including failure, cancellation and unknown-total behavior. These checks do not claim that the user's viewer displayed the updates.
