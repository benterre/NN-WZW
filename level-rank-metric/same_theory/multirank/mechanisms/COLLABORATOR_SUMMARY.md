# Mechanism handoff

The full derivations, qualifications and commands are in [REPORT.md](REPORT.md). Existing baseline files and the manuscript were not edited. The work uses CPU only. Here $L_0$ is the finite annulus integral of $e^{-\epsilon p}dp/p$, and $m$ is per-pool Fourier width.

1. **Global derivative theorem.** Every positive scalar feature moment of order $2q$ for a real directional derivative of order $d$ is proportional to $L_\alpha^{q-1}L_{qd-(q-1)\alpha}$. Strict convexity proves the unique global optimum $\alpha=d$. Twelve independent angular/radial checks cover $d=0,1,2,3$ and $q=2,3,4$. An absolute eighth-cumulant counterexample has zeros near -0.102181 and 0.124574, although positive moments select zero.

2. **Ghost half-power has a position restriction.** At the origin, a real ghost projection selects $\alpha=d+1/2$. Away from the origin its conditional variance couples angle and radius; an executed undifferentiated example selects 0.487406 rather than 0.5.

3. **Power laws leave useful design freedom.** For the declared positive two-derivative task, best power law gives 343.2303; a positive mixture of alpha-zero and alpha-one laws gives 200.2978; the exact variational lower bound is 198.7291. The mixture is only 0.789% above it. The power minimizer has a genuine interval-arithmetic global enclosure [0.497,0.502]. These are changed compensated architectures, not estimators of an unchanged finite law.

4. **Width drift is predicted, not fitted.** The original full-bank large-width selections obey

```math
\alpha_A(m)=1.0462542756269-0.8652897454553/m+O(m^{-2}),
```

```math
\alpha_B(m)=1.0397923410565-2.6529063093659/m+O(m^{-2}).
```

Here $m$ is the common per-pool Fourier width. Six withheld widths through 131072 verify the $m^{-2}$ residual; independent coefficient replay agrees below $7\times10^{-16}$ relative scale. These are coefficient evaluations, not huge sampled networks.

5. **Full-bank finite attainment is proved.** The included Cartan bias grows exponentially in both alpha tails. Exact-rational Bessel-series remainder bounds certify its nonzero IR and UV endpoint coefficients. Therefore the fixed-width objective is coercive and attains a finite minimum. All interior minima and global uniqueness are still unclassified.

6. **Actual random neural depth changes finite statistics.** Independent Gaussian matrix layers preserve all joint elementary chiral/Hermitian covariances but multiply each one-pool $2q$ moment by a product of chi-squared moments. At hidden widths $m$, the fourth multiplier is $(1+2/m)^D$, with $D$ the number of added linear layers. There are 98,304 literal matrix-network draws across depths 0,1,3. Scalar fourth moments agree within 1.64 exact standard errors. The exactly function-law-preserving signed-permutation/inverse control has zero discrepancy. Additional matrix work and parameter costs are counted; no depth advantage is claimed.

7. **Nonlinear graph maps differ from nonlinear spatial activations.** Radius-dependent rotation of Gaussian amplitude pairs preserves their full law exactly. The same map applied pointwise to correlated Gaussian fields changes their cross-position kernel. With rotation parameter 0.2 and original correlation 0.5, the new kernel is exactly 0.39859694; 262144 draws give a Chebyshev 95% interval [0.39081434,0.40369002], excluding 0.5. This negative control prevents a false kernel-matched nonlinear-depth claim.

8. **Locality and positivity have concrete obstructions.** The finite scalar connected fourth kernel fails clustering by at least $8L_0^2/m$ at distant squared-field insertions. Its repeated-feature Fourier support has additional momentum delta constraints incompatible with a regular finite local derivative vertex. Ghost origin dependence separately excludes a jointly translation-invariant action, measure and state for the literal readout. Canonical physical radial Gram matrices fail Hermiticity already at the finite Gaussian cutoff; alpha 1.04 and width 256 also produce negative eigenvalues of their Hermitian parts. Auxiliary Hermitian Gram positivity remains intact. None of this contradicts continuum quotient unitarity.

9. **A positive class-specific minimax bound.** In the iid cosine/uniform-phase/independent-amplitude class, no positive radial/amplitude redesign cancels both the coincident and distant-cluster leading scalar fourth cumulants. Their exact best worst magnitude is $12L_0^2/(5m)$, attained with amplitude fourth moment $8/5$ and alpha zero. A three-point positive amplitude distribution attains it. The Gaussian-amplitude subclass instead has best worst magnitude $8L_0^2/m$. This establishes an attainable improvement and an impossibility within explicit hypotheses.

10. **Principled species/width allocation beats the prior coarse search.** Direct finite-integral optimization in the declared bounded three-parameter domain gives:

| Model | Scalar/ghost exponents | Scalar/ghost widths | Features | Discovery RMS | Holdout RMS |
|---|---|---|---:|---:|---:|
| A, common optimum | 1.040764 / 1.040764 | 256 / 256 | 512 | 0.08648972 | 0.08691507 |
| A, species allocation | 1.296209 / 0.903762 | 201 / 311 | 512 | 0.07314181 | 0.08507998 |
| B, common optimum | 1.028628 / 1.028628 | 256 / 256 | 5120 | 0.28064083 | 0.29998491 |
| B, species allocation | 1.299382 / 0.708157 | 415 / 203 | 5120 | 0.16008488 | 0.19701264 |

The selection hash was frozen before the predeclared holdout. Both local constrained optimizers terminated successfully. This is an attained numerical design, not a global certificate; A and B have different budgets. Some sectors worsen, especially B's $TJJ$. Noise and learning conclusions must be assessed separately. Selection CPU cost was 20.70 seconds for A and 25.86 seconds for B, excluding holdout and earlier development.

Evidence: [main results](results/production/results.json), [exact obstructions](results/obstructions/results.json), [allocation](results/allocation_production/results.json), [nonlinear controls](results/nonlinear_production/results.json), and [24 passing offline tests](results/tests.xml).

Progress Relay connection and terminal flush succeeded for main production, allocation production and nonlinear smoke/production. The obstruction follow-up and repaired allocation smoke retain their incomplete remote status. Viewer confirmation is not claimed. One initial allocation smoke failed before selection due to a legacy seed argument and is preserved with its repair note.

Population-response addendum: the recovered four amplitude parameters permit a direct analytic population-loss bound on the actual finite-width current/full-stress response task. The proof propagates Gaussian-amplitude Lipschitz and absolute-moment envelopes through the unchanged polynomials; no Gaussian-field replacement is used. With an explicitly assumed 1e-14 parameter enclosure, all A arms have upper-bound evaluations below 2.38e-14. Three B arms are below 1.38e-9; zero alpha is below 0.003178, and B bank-bias remains inconclusive at stringent tolerance with bound 77.99. These are conditional analytic bounds evaluated in floating arithmetic, not interval training certificates or alpha performance rankings. See POPULATION_RESPONSE_BOUNDS.md and results/population_bounds/results.json. All seven new offline checks and the live reporting connection/flush passed.

Independent paired-ghost review: the direct Minkowski envelope remains correct because each neuron pairs real amplitudes with relative complex phase ±i. Applying Minkowski to the squared modulus before summing neurons avoids an unnecessary square-root-of-two factor. Eight additional mixed-phase tests passed; all fifteen population tests pass, and the full 120-fit replay reproduced every saved bound exactly with connection and flush verified. See the explicit proof and review section in POPULATION_RESPONSE_BOUNDS.md.
