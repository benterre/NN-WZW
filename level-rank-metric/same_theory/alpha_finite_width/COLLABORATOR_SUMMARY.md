# Alpha-dependent finite-width WZW representations: collaborator summary

The requested alpha extension is implemented and executed on CPU for A, direct $SU(2)_3$, and B, the physical $SU(2)_3$ sector of the full $SU(6)_1$ parent with its same-parent denominator and all 575 coset-stress terms. The manuscript remains unchanged, with SHA256 `88905fdab37128aa4c4dde48e0ea8fed6f21a7dfc730ad7ccbf6577e6333e91b`.

Your fourth report was recovered, but the claimed polynomial source was absent from both the repository and supplied verifier archive. A new feature-partition engine and independent rational reconstruction therefore supply the formulas. The normalized chiral and Hermitian elementary covariances are exactly alpha-independent for every width. Distinct elementary species remain independent; the manuscript's shared scalar/ghost pool is a separate control.

The results have exact finite polynomials

```math
G_R(m,\alpha)=G_R(\infty)+\sum_{j=1}^{J_R}c_{R,j}(\alpha)m^{-j}.
```

Here $R$ labels A or B, $m$ is feature width, and each coefficient is an explicit finite radial integral with exact combinatorics. There is no Monte Carlo coefficient fit or width-dependent renormalization. Current two-point corrections have degree one, mixed three-point corrections degree two, and the tested four-point/connected corrections degree three. Both $TJJ$ corrections have degree two. **The added $TT$ comparison differs: A has degree one, B degree three.** A spurious floating degree-two $TJ^3$ term cancels exactly. Exact-zero controls remain zero.

The Cartan coefficient factor nine holds for every alpha, not only zero. The scalar theorem also survives: alpha zero uniquely minimizes the stipulated coincident real-scalar fourth cumulant. For a coincident real directional scalar derivative of order $d$, the corresponding proved optimum is alpha $d$. Neither statement supplies an optimum for complex chiral composites. Alpha zero does not minimize the full physical bank. Differentiated coefficient integrals give negative squared-objective slopes at zero, about -0.04119 for A and -1.28534 for B at width 8192.

At the fixed main regulator and width 8192:

| Model | Selected alpha | Alpha-zero width bias | Selected width bias | Reduction |
|---|---:|---:|---:|---:|
| A | 1.046 | 0.0547445 | 0.00272510 | 20.09 |
| B | 1.040 | 0.311807 | 0.00866797 | 35.97 |

These are numerical minima with alpha resolution 0.002 on the declared interval. They trade worse two-current and TT errors for much better four-current and TJJ errors under the fixed metric. At physical width-bias tolerance 0.01, the first accepted power-of-two width falls from 65536 to 4096 for A and from 262144 to 8192 for B. Total feature counts are twice width in A and twenty times width in B. The improvement transfers without retuning to new positions/components and two other regulators, including an undamped finite annulus. That transfer is not uniform in regulator removal: an explicitly endpoint-controlled path, checked at 65-digit precision, eventually favors alpha zero over the fixed choice 1.04 in both models. This does not prove zero globally optimal there. Nor does the finite-regulator gain imply a comparable improvement in continuum error: main-regulator cutoff RMS remains approximately 4.92 and 4.17.

No tested alpha cancels the entire leading correction vector. The full bank retains inverse-width convergence. Cancelling one real three-current projection produces the next power only for that projection; its imaginary part and held-out configurations retain leading corrections. Translation defects can increase despite reduced aggregate bias, while the tested rotation relation remains satisfied to numerical precision.

Bias and statistical efficiency select different alphas. For the finite-law conditional Cartan estimator, the MSE optimum is near 0.48. Fresh matched-bias/matched-uncertainty measurements show approximately 2.30-fold and 2.18-fold lower **production CPU cost** at alpha 0.48 than at zero. Including the width-selection pilots reduces those factors to 1.04 and 1.67, respectively; A has little one-execution cost advantage. This is estimator-specific, not the old deterministic timing ratio or a raw full-parent sampling speedup.

Raw full-bank draws remain too noisy for precise mean certification at the executed budgets. The exact mean formulas remain valid independently of that limitation. The completed sampling campaign contains 98304 raw networks and 112544 independent conditional estimates. Large-width conditional draws support the finite means and Hermitian variances in the ordinary tested range; alpha two demonstrably misses rare infrared-weight tails and is labelled unresolved. Conditional outputs preserve the finite mean and are not raw network-law samples. A bounded gain-calibration experiment gives no learning advantage to the full-bank alpha choice.

The architecture conclusion is therefore conditional on the task: preserving the limiting covariance leaves substantial freedom to reduce finite composite bias, but optimizing a positive scalar cumulant, a physical bank, statistical MSE and learned prediction leads to different choices. The finite corrections need not define a local or unitary CFT deformation.

See [REPORT.md](REPORT.md), [DERIVATIONS.md](DERIVATIONS.md), [NUMERICAL_TABLES.md](NUMERICAL_TABLES.md), and [REPRODUCING.md](REPRODUCING.md) for formulas, exact catalogues, plots, commands and limitations.
