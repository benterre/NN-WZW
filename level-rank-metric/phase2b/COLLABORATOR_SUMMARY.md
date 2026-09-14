# Phase 2b summary for the collaborator

**14 September 2026.** Test Two is complete for checkpoint `06aacac`, using its unchanged sector, pairing, 161-point cross-ratio grid, five blocked intervals, and ambient dimension 24. See [REPORT.md](REPORT.md) for constructions, proofs, references, figures, commands, and limitations. Final results: `results/main_v2` and `results/followup_final`.

## What changes in the interpretation of Test Three

**The rank-four ceiling is automatic for this target.** Your script flattens a $2\times2$ fundamental matrix into four output columns. If $F=QR$ is the ambient design factorization and $Y$ the sampled target matrix, the oracle applies an SVD to $Q^TY$. Therefore

```math
\operatorname{rank}(Q^TY)\le4.
```

Here $Q$ is the orthonormal sample-space basis and $Y$ has shape $161\times4$. Every rank of at least four returns the full ambient least-squares projection, for any four-column target. This supports supervised compression of the fitted functions, but does not by itself identify a special physical effective rank.

The approximation advantage over the first four Hardy coordinates survives. For side A, their relative error is $1.485\times10^{-2}$; stable rank-four approximation within the degree-23 polynomial space gives $5.407\times10^{-9}$. First-16 Hardy coordinates give $1.813\times10^{-6}$. The rank-three oracle gives $1.763\times10^{-3}$, which is a more informative target-dependent threshold than the automatic rank-four ceiling.

**The reported error floor is partly numerical.** The monomial design has condition number about $7\times10^{17}$ and numerical rank 19. Legendre evaluation of the same polynomial space has condition number 6.81. Thus the original approximately $1.85\times10^{-8}$ floor should not be called an intrinsic saturation scale.

**Complete evaluation-cost savings remain unestablished.** The recorded $4m$ counts the final readout, omitting generic dense $24m$ feature mixing. The transport count also mixes a whole-grid cost with a per-query count. The 33%–60% reductions should be restricted to their stated partial accounting, rather than retained as full architecture savings.

## The target-geometry result we were looking for

The sample-space oracle projector and the physical coefficient-space CAR projector are different metrics on the same prediction span. We constructed the actual rank-four coefficient projector in high precision.

For A, its trace-normalized kernel eigenvalues are approximately

```math
(0.975206,
0.0247936,
1.83388\times10^{-11},
7.88304\times10^{-15}).
```

About 1.0104% of the **fitted polynomial target's** squared norm lies in the last two modes. At ridge strength $\alpha=10^{-8}$, the effective dimension is 2.00183 and relative squared training bias is 0.0100694. For the whitened sample projector, the four eigenvalues are all $1/4$ and the corresponding squared bias is $1.60\times10^{-15}$.

The comparison is uncentered, uses the same fitted polynomial target and trace normalization, and has no free intercept. Its negligible inaccessible fraction concerns that fitted target, not the exact KZ block, which retains the finite polynomial approximation error. A second calculation using exact combinatorial coefficients and 110-digit Cholesky orthonormalization reproduced the tiny eigenvalues independently.

This is a strong answer to Test Two: **an adapted span can contain the target while its coefficient metric still assigns weak weight to relevant directions.** Replacing the CAR metric by a whitened sample projector hides that difficulty.

## What failed, and the repair that worked

Training-only stable polynomial fits have nearly zero inaccessible target fraction on training points, but endpoint-interval errors are large: 0.874 and 0.194 for A. Training-only KZ residual constraints still leave errors 0.696 and 0.155.

The successful repair preserves the degree-23 span and fits training labels while enforcing the known KZ equation at all 161 frozen input positions. It never uses held-out labels. The equation information across the held-out domain is an explicitly additional assumption, with fixed weight one and no parameter search.

All original held-out errors are below $9.43\times10^{-9}$ for A and $1.77\times10^{-8}$ for B. On 160 fresh midpoint queries, the ranges are $5.83\times10^{-9}$–$9.33\times10^{-9}$ and $1.25\times10^{-8}$–$1.75\times10^{-8}$ respectively. The label-to-prediction operator norm drops from as much as $9.01\times10^8$ to at most 1.51. Eight independent label perturbations per side and fold at relative scale $10^{-7}$ keep all corrected errors below $3.75\times10^{-8}$. A wrong-residue control has errors 0.0206–0.339.

This is a stable equation-informed approximation baseline, not discovery of the KZ equation and not training of O9.

## Orbit baselines and transport

The linear orbit kernel loses the distinction between the two channel rows and has centered inaccessible fraction about 0.984–0.994. Quadratic invariant features restore it. On two orbits, removing the constant component and fixing the single contrast variance makes every nondegenerate balanced orbit Gram equal to $2I_2$, where $I_2$ is the identity. Quadratic and Gaussian orbit kernels then have identical predictions. This is a two-point normalization theorem, not evidence for physical NTK equivalence. Raw Gram results are also preserved.

The frozen block transport is nonlinear: it involves an inverse transpose. Consequently, fitting transported exact labels and transporting fitted predictions are different learners. The report derives an M6 predictor bound including test-to-training cross-kernels, an inverse-perturbation bound for the physical map, and its Jacobian pushforward for vector-valued kernels. All 40 numerical M6 checks and all 90 fitted transport configurations satisfy their bounds. The Jacobian is evaluated at exact blocks and remains an oracle sensitivity diagnostic.

## Handoff details to improve

The export omits numerical residue matrices in the channel basis of the frozen pairing. Platform-dependent SVD bases caused the first smoke run to fail. We kept the pairing unchanged and solved simultaneous unitary residue conjugacy without using target values; the resulting alignment residual is below $10^{-15}$. Numerical residues and the basis change are now saved. Export these matrices and the basis convention with future handoffs.

The exported files also do not define wrong-bridge/random-label controls or their seeds. We froze new Phase 2b definitions before evaluation and explicitly distinguish them from inherited preregistration.

The next neural comparison should supply the missing projector-to-block observable readout and its parameter metric, then compare it against ordinary ambient regression, genuine coefficient-space ridge, and the equation-informed reference. This phase does not establish that neural training discovers the oracle, or that level-rank duality reduces total computation.
