# AG6 follow-up: corrections, new results, and recommended interpretation

14 September 2026. This note is self-contained and intended for the collaborator who produced AG6. The comprehensive derivations, reproducible calculations, source hashes, figures, and independent reviews accompany it in `ag6_review/REPORT.md`.

## Main conclusion

The reduced cubic invariant survives independent review. The finite AG6 sampler reproduces the reported holomorphic third tensor, and its mean real Gaussian-coordinate tangent matrix equals twice its real covariance. Those are useful results.

Two conclusions need correction. The sampler's affine double pole has the negative sign, contrary to the positive-level convention asserted in AG6. Also, its connected fourth tensor at distinct Cauchy probes reduces entirely to products of antisymmetric structure constants; nonzero coefficients of symmetric tensors in a redundant fit do not establish extra symmetric-tensor information.

The strongest new finding is that all holomorphic current moments can remain unchanged while the positive probability law changes, even after covariance whitening. Thus the stochastic representation needs to be part of the ML problem specification.

## What was checked

We read the supplied archive, including `higher_moments.py`, the runner, tests, specifications, controls, and summaries. The archive SHA-256 is `f6ba0c229998d02688417ac365cf4e032435fba2f7bca068c2f1f7fe2352b473`. Its contents were preserved. The referenced positive affine-certification runner is absent from this archive, but the convention asserted in AG6 is explicit.

All 97 original tests pass. Seventeen additional checks pass. Two independent mathematical reviews and an implementation review agree on the corrections. Fresh validation used 1,048,576 CPU draws across two models and two seeds each. The largest standardized discrepancy among the recorded moments, covariance entries, and mean tangents was 3.524. Original tests passing therefore does not settle the missing convention and interpretation checks.

## 1. Keep the cubic result, but correct the level convention

Let $N$ be the fundamental matrix dimension, $K$ the number of independent channels, and $T^a$ Hermitian generators with $\operatorname{tr}(T^aT^b)=\delta^{ab}/2$. The structure constants are defined by $[T^a,T^b]=if^{abc}T^c$, with repeated Lie indices summed. Define $A_{mn}=1/(z_m-z_n)$ at distinct probes and $A_{mm}=0$.

Your sampler is a valid positive Gaussian construction:

```math
\chi=\overline\eta,\qquad\psi=A\eta,
\qquad\widehat J=J/\sqrt K.
```

$\eta$ denotes standard circular complex Gaussian coordinates and $J$ the bilinear current summed over channels. However, the two different complex second moments are

```math
\mathbb E[\widehat J^a_m\widehat J^b_n]
=-\frac12\delta^{ab}A_{mn}^2,
\qquad
\mathbb E[\widehat J^a_m\overline{\widehat J^b_n}]
=\frac12\delta^{ab}\delta_{mn}\sum_p|A_{mp}|^2.
```

This is already present in your projected-covariance code. It gives the negative bosonic affine double pole. Agreement of the simple-pole commutator does not establish agreement of the level sign. At probes $1$ and $i$, the actual normalized two-point value is $-i/4$, whereas the stated positive-level convention requires $+i/4$. Independent sampling confirms the former.

The holomorphic cubic and its reduced color norm are correct:

```math
\mathbb E[J^a_1J^b_2J^c_3]_{\mathrm{connected}}
=\frac{iK}{2}f^{abc}A_{12}A_{23}A_{31},
\qquad \widetilde I_3=\frac{2N}{K}.
```

$\widetilde I_3$ is the squared color-normalized tensor norm per generator, with the spatial factor removed. It should not be identified with every full real-whitened tensor norm. The five reported dual ratios follow algebraically; fresh stochastic cubic coefficients were additionally checked for $(N,K)=(2,3)$ and $(3,2)$.

## 2. The fourth tensor simplifies more than reported

Set $p=A_{12}A_{23}A_{34}A_{41}$ and $r=A_{13}A_{32}A_{24}A_{41}$. The Cauchy identity between the three cycle orientations yields

```math
Q_4^{abcd}=-\frac K2
\left(p f^{abe}f^{cde}+r f^{ace}f^{bde}\right).
```

$Q_4$ is the connected unnormalized fourth tensor; $e$ is summed. This equality was verified against the original cyclic implementation for $N=2$ through $6$, at square and irregular probes, with maximum discrepancy below $1.8\times10^{-16}$.

The scalar ratio is

```math
\frac{\widetilde I_4}{\widetilde I_3^2}
=|p|^2+|r|^2+\operatorname{Re}(p\overline r).
```

Here $\widetilde I_4$ is your squared color-normalized fourth norm per generator. At the square, $p=1/4$ and $r=-1/8$, so the ratio is indeed $3/64$. Keep the scalar redundancy claim at fixed probes. Remove the claim that the separated-point connected fourth tensor contains independent extra $dd$ information: your overcomplete fit can assign nonzero $dd$ coefficients to a tensor already in the $ff$ span.

## 3. Repair covariance and tangent controls using one ensemble

The old AG3 sampler differs from AG6. Recomputing its saved tangent identity does not check the AG6 tangent. Nevertheless, a direct derivation succeeds: write the real outputs as normalized Hermitian quadratic forms in standard real Gaussian coordinates. Then the ensemble-mean Jacobian Gram equals twice the real covariance. This identity was also measured on the same fresh AG6 draws.

The complete real square-probe covariance has one exact null direction per color: rank $7(N^2-1)$ in dimension $8(N^2-1)$. Your particular six-real-dimensional mixed projection can still have invertible covariance. Distinguish full-field whitening from projected whitening and reduced color normalization.

## 4. Chiral data do not uniquely specify the positive prior

Write the readouts as $\eta^\dagger B_\alpha\eta$, where $\alpha$ labels a current and probe. For any invertible nonunitary matrix $S$, replace every readout matrix by $S^{-1}B_\alpha S$ while retaining standard Gaussian inputs. All cyclic traces, hence all holomorphic moments, stay unchanged. Conjugated moments generally change.

This remains detectable after full real whitening. With three real probes $0,1,2$, orthogonal Pauli color directions, and probe-scale matrix $S=\operatorname{diag}(r,1,1)$, the complete six-dimensional real cubic tensor has whitened squared norm $V_3$:

```math
V_3(1)=1.92/K,
\qquad V_3(4)=0.9035294117647059/K.
```

The raw holomorphic mixed cubic is identical in both cases. These full real tensor norms were independently computed entry by entry. The difference cannot be removed by an orthogonal identification of whitened coordinates.

Also, adding a probe to the finite AG6 construction changes old Hermitian variances while preserving old holomorphic correlators. Thus the supplied finite prescriptions are not consistent marginals of one positive random field under arbitrary enlargement of the data points.

## 5. Generic projected distances and learning

Exact determinant characteristic functions confirm that the archived six-dimensional projected laws differ: for $(2,3)$ versus $(3,2)$, mean absolute discrepancy over the archived Fourier grid is 0.00729668, maximum 0.01762988. This removes sampling noise from that comparison.

Your MMD experiment needs independent random streams across compared models and a calibrated null before significance language is appropriate. The current maximum-of-seed-nulls threshold is descriptive; declared permutations are not executed. The experiment compares projected laws, not complete fields. Split-sample products remove a variance floor but are not exactly unbiased when the cumulant estimates are sample-centered; square roots introduce further bias.

We also constructed a common observable by embedding Pauli generators in every rank. Its law is exactly rank-independent at fixed $K$, illustrating why the observable map matters. This embedding is not claimed to be a level-rank conformal-block map.

An auxiliary learning task labels the channel count of these finite projected priors. Generic polynomial logistic fits of degrees one through three did not improve held-out log loss. A subsequent single symmetry-defined cubic regression has an exact small advantage. For the close $K=2$ versus $3$ comparison, its exact population squared-error reduction is 0.000305528, but the trained reduction at 6,000 observations per class is unresolved: 0.000103986 ± 0.000184864 standard error over four seeds. For $K=1$ versus $8$, the trained reduction is 0.006005542 ± 0.000132537, consistent with the exact optimum 0.005976246. Held-out validation used 100,000 observations per class per seed.

This is a concrete learning consequence of a higher moment, with an explicit target and loss. It does not establish conformal-block performance or compression.

## Recommended changes to the AG6 conclusions

Retain: nonzero antisymmetric cubic tensor, channel cumulant scaling, reduced $2N/K$ statistic, fixed-probe fourth scalar redundancy, and a same-ensemble mean real tangent identity.

Correct: the positive-level claim, the independent $dd$ interpretation, the blanket full-rank whitening claim, exact unbiasedness language, and the description of a projected descriptive comparison as a full-law statistical test.

Add: the stochastic representation and conjugated moments must be specified for ML questions; holomorphic correlators alone do not determine them. The next physical step is a consistent positive-level NN representation and a defined common conformal-block observable, rather than more fifth/sixth-order current invariants.

No original AG6 files were edited. The accompanying scripts, frozen protocols, block results, exact calculations, three figures, and independent review notes make each correction reproducible. This note and the full report are ready for discussion; no external message or publication was sent.
